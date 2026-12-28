"""
lock_test.py - the device lock with every program that controls the real devices, each as its own process.

Only stand-ins: every child gets a stand-in box on 127.0.0.1 that counts as a real one, objects in place of the real SLM
and camera, and temporary folders for its results, database and lock file; any other network address fails. Checked: while
an agent run works, no second program starts or touches a device, and the logger is not blocked; a killed run frees the
devices; a run that starts the MCP server is not blocked by itself; the lock is free after each program's end.

python -m real_lab.lock_test
"""

from __future__ import annotations

import asyncio
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

RUN = ["agents.map_agent.real_run", "--brain", "rules", "--duration_s"]
PROGRAMS = [[*RUN, "15"], ["agents.core.cooler_controller", "--run", "--target", "20", "--duration", "10", "--lab", "real"],
            ["mcp_server.server"], ["real_lab.drift", "--duration_s", "1", "--interval_s", "0.5"],
            ["real_lab.focus_test", "--quick"], ["real_lab.hardware_test"], ["real_lab.box_check", "--set-target", "20"]]


def stand_in_program(tmp: Path, box_url: str, argv: list[str]) -> None:
    """In a child process: run module argv[0] as its __main__ with stand-in devices. Each opened device adds a line to
    tmp/opened."""
    import socket

    import config
    print(f"process {os.getpid()}", file=sys.stderr, flush=True)      # stdout may carry MCP messages
    real_connect = socket.socket.connect

    def connect(self, address):
        if address[0] != "127.0.0.1":
            raise AssertionError(f"the lock test must not use the network ({address[0]})")
        return real_connect(self, address)
    socket.socket.connect = connect
    config.REAL_BOX.update(url=box_url, room_url=box_url.replace("/api/status", "/room"), read_only=False, out_dir=str(tmp / "logger"))
    config.MCP["lab"] = "real"
    config.STATE.update(db_path=str(tmp / "lab.sqlite"), temperature_every_s=1)      # a short run also has thermometer rows
    for settings in (config.HARDWARE, config.REAL_AGENT_RUN, config.DRIFT_RUN, config.CONTROLLER):
        settings.update({k: str(tmp / k) for k in settings if k.endswith("_dir")})
    config.REAL_AGENT_RUN.update(step_s=2, check_every_s=2, grid=4)
    from real_lab import device_lock, hardware
    device_lock.real_box = bool                         # the stand-in box counts as the real one

    class Device:
        """A stand-in that the programs take for a real device; it opens under the lock, as RealSLM / RealCamera do."""

        def __init__(self, inner):
            self.inner, self.held = inner, None

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def __enter__(self):
            return self.open()

        def __exit__(self, *exc):
            self.close()

        def open(self):
            self.held = device_lock.acquire()
            with (tmp / "opened").open("a") as f:
                f.write(f"{argv[0]}\n")
            self.inner.open()
            return self

        def close(self):
            self.inner.close()
            if self.held:
                self.held.release()
    hardware.use_fake = bool                            # None: the real devices, as on the lab PC
    hardware.SLM = lambda fake=None, s=config.HARDWARE: Device(hardware.FakeSLM(s))
    hardware.Camera = lambda fake=None, slm=None, s=config.HARDWARE: Device(hardware.FakeCamera(slm.inner, s))
    sys.argv = argv
    if argv[0] == "parent":                             # a run that holds the lock and starts the MCP server
        device_lock.start()
        asyncio.run(use_mcp(tmp, box_url))
        return
    runpy.run_module(argv[0], run_name="__main__", alter_sys=True)


def command(tmp: Path, box_url: str, argv: list[str]) -> list[str]:
    """The command line of a stand_in_program child."""
    return ["-c", f"from real_lab.lock_test import stand_in_program as p; from pathlib import Path; p(Path({str(tmp)!r}), {box_url!r}, {argv!r})"]


async def use_mcp(tmp: Path, box_url: str) -> None:
    """Start the MCP server (real lab, stand-ins) as an MCP client does and use it."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    server = StdioServerParameters(command=sys.executable, args=command(tmp, box_url, ["mcp_server.server"]), env=dict(os.environ))
    async with stdio_client(server) as streams, ClientSession(*streams) as session:
        await session.initialize()
        for name, args in [("get_temperature", {}), ("measure_map", {}), ("set_target", {"T": 20.5})]:
            result = await session.call_tool(name, args)
            text = result.content[0].text
            print(f"MCP server under a run: {name} -> {text[:90]!r}", flush=True)
            assert not getattr(result, "is_error", getattr(result, "isError", False)), text


def main() -> None:
    """The checks above."""
    from real_lab import device_lock, stand_in
    server, box_url, _ = stand_in.start(20.4, 20.0, 21.2, 21.8, writable=True)
    children = []
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        device_lock.FILE = tmp / "devices.lock"
        env = {**{k: v for k, v in os.environ.items() if k != device_lock.TOKEN}, "DEVICE_LOCK_FILE": str(device_lock.FILE),
               "PYTHONUNBUFFERED": "1"}
        opened = lambda: (tmp / "opened").read_text().split() if (tmp / "opened").exists() else []

        def child(argv: list[str], name: str = "") -> subprocess.Popen:
            """argv as a stand-in program; its output goes to tmp/<name>.txt."""
            path = tmp / f"{name or argv[0]}.txt"
            process = subprocess.Popen([sys.executable, *command(tmp, box_url, argv)], env=env, stdin=subprocess.PIPE,
                                       stdout=path.open("w"), stderr=subprocess.STDOUT, text=True)
            process.path = path
            children.append(process)
            return process

        def end(process: subprocess.Popen, text: str = "", timeout: float = 90) -> str:
            """Answer its questions with text, wait for its end; its output."""
            process.communicate(text, timeout=timeout)
            return process.path.read_text()

        def until(check, what: str, timeout: float = 60) -> None:
            stop = time.monotonic() + timeout
            while not check():
                assert time.monotonic() < stop, f"timeout: {what}\n" + "\n".join(c.path.read_text()[-800:] for c in children)
                time.sleep(0.05)
        try:
            run = child([*RUN, "600"], "run")
            until(lambda: "eta" in run.path.read_text(), "the first step of the run")
            devices, posts = opened(), list(server.posts)
            holder = device_lock.holder()
            # Its own word: with a Windows .venv, Popen.pid is only the starter of the real Python.
            run_pid = int(run.path.read_text().split(maxsplit=2)[1])
            assert holder["pid"] == run_pid and holder["program"] == RUN[0], holder
            logger = child(["real_lab.logger"])
            others = [child(argv, argv[0] + "_second") for argv in PROGRAMS]
            for argv, other in zip(PROGRAMS, others):
                out = end(other, "y\ny\n")
                print(f"during the run, {argv[0]}: exit {other.returncode}, {out.strip().splitlines()[-1]}")
                assert other.returncode == 1 and f"in use by {RUN[0]} (process {run_pid}) since {holder['since']}" in out, out
            assert opened() == devices and server.posts == posts, "a refused program touched a device"
            rows = lambda: sum(len(f.read_text().splitlines()) - 1 for f in (tmp / "logger").glob("*.csv"))
            until(lambda: rows() >= 2, "two logger rows during the run")
            assert run.poll() is None and logger.poll() is None
            print(f"during the run, real_lab.logger: {rows()} rows, not blocked")
            os.kill(run_pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            run.communicate()
            assert device_lock.holder() is None and logger.poll() is None, "a killed run frees the devices, the logger holds nothing"
            print("run killed: the devices are free")
            logger.kill()
            logger.communicate()

            parent = child(["parent"])
            print(end(parent).strip())
            assert parent.returncode == 0 and device_lock.holder() is None, parent.path.read_text()

            # Each program alone: it starts, is not blocked by its own parts, and frees the lock.
            for argv in PROGRAMS:
                before = len(opened()), len(server.posts)
                process = child(argv)
                out = end(process, "" if argv[0] == "mcp_server.server" else "y\ny\n", 120)
                assert process.returncode == 0 and "in use" not in out and device_lock.holder() is None, (argv, out[-3000:])
                print(f"alone, {argv[0]}: exit 0, {len(opened()) - before[0]} devices opened, {len(server.posts) - before[1]} box writes")
        finally:
            for process in children:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            server.shutdown()
            server.server_close()
    print("lock_test.py passed (stand-ins only)")


if __name__ == "__main__":
    main()
