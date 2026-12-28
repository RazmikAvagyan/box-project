"""
device_lock.py - only one program at a time controls the real SLM, camera and box.

A lock of the operating system on one file (config DEVICE_LOCK "file", in the user's home folder, so every copy of the
project uses the same one). The system frees it when the process ends in any way, also after a crash or a kill; the file
itself stays and means nothing without the lock. In the file: which program holds the lock, its process id and since when.

start(controls) at the start of a program: takes the lock until the process ends (also through its exit hooks, e.g. the
one that ends a cooler hold); if another program has it, says so and ends with exit code 1, before any device is touched.
acquire() for a part of a program (the chatbot's real lab, and as a safety net the real SLM, the real camera and box writes
in hardware.py / lab.py); several parts of one process share the lock.
A child process does not block its parent: the holder puts a random token in its environment, and a child with the
holder's token goes on beside it (if the parent ends first, the child takes the lock over). A child started with an own
environment needs it: mcp's stdio_client passes only a few variables, so give it env=dict(os.environ).
Simulations, fake devices, a stand-in box on 127.0.0.1 and programs that only read the box (logger) never come here.
The lock is per computer and user: a program on another computer does not see it.

python -m real_lab.device_lock    self-test with child processes and a temporary lock file, no device
(every real program with stand-in devices: python -m real_lab.lock_test)
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from agents.core.lab_api import LabError
from config import DEVICE_LOCK as SETTINGS

FILE = Path(SETTINGS["file"])
TOKEN = "BOX_LAB_LOCK_TOKEN"              # environment variable: the holder's token, for its child processes
LOCK_BYTE = 1 << 20                       # Windows locks this byte, far behind the text, which stays readable
_guard = threading.RLock()
_fd, _users, _shared = None, 0, False     # the open locked file, the parts of this process using it, a parent has it


class DevicesInUse(LabError):
    """Another program controls the real devices."""


def _try_lock(fd: int) -> bool:
    """The lock on the open file, without waiting; False if another process has it."""
    try:
        if sys.platform == "win32":
            import msvcrt
            os.lseek(fd, LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _open() -> int:
    """The lock file, made if it is missing."""
    FILE.parent.mkdir(parents=True, exist_ok=True)
    return os.open(FILE, os.O_RDWR | os.O_CREAT, 0o600)


def _info() -> dict:
    """What the holder wrote ({} if nothing readable)."""
    try:
        info = json.loads(FILE.read_text())
        return info if isinstance(info, dict) else {}
    except (OSError, ValueError):
        return {}


def program_name() -> str:
    """This program, e.g. "agents.map_agent.real_run"."""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return spec.name if spec else Path(sys.argv[0] or "python").name


def _take(fd: int) -> None:
    """Write who holds the lock and give the token to later child processes. Under _guard, with the lock on fd."""
    global _fd, _shared
    token = secrets.token_hex(8)
    text = json.dumps({"program": program_name(), "pid": os.getpid(), "since": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "token": token})
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, text.encode())
    _fd, _shared, os.environ[TOKEN] = fd, False, token


def _follow_parent() -> None:
    """Daemon thread of a child that works under its parent's lock: takes the lock over once the parent has ended."""
    while True:
        time.sleep(SETTINGS["retry_s"])
        with _guard:
            if not _users or not _shared:
                return
            fd = _open()
            if _try_lock(fd):
                _take(fd)
                return
            os.close(fd)


def in_use_text(info: dict) -> str:
    """Which program holds the lock and since when."""
    if not info:
        return "the real devices are in use by another program"
    return f"the real devices are in use by {info.get('program')} (process {info.get('pid')}) since {info.get('since')}"


class Held:
    """One part's use of the lock; release() may be called twice."""

    def __init__(self):
        self._open = True

    def release(self) -> None:
        """Give it back; the last part of the process frees the lock."""
        global _fd, _users, _shared
        with _guard:
            if not self._open:
                return
            self._open = False
            _users -= 1
            if _users == 0:
                if _fd is not None:
                    os.close(_fd)                  # frees the lock
                    os.environ.pop(TOKEN, None)
                _fd, _shared = None, False


def acquire() -> Held:
    """The lock for a part of this program; DevicesInUse if another program (not a parent of this one) has it. Waits at
    most wait_s, because holder() of another program has the lock for a moment."""
    global _users, _shared
    with _guard:
        if _users == 0:
            fd, end = _open(), time.monotonic() + SETTINGS["wait_s"]
            while not _try_lock(fd):
                info = _info()
                if info.get("token") and info["token"] == os.environ.get(TOKEN):
                    os.close(fd)
                    _shared = True
                    threading.Thread(target=_follow_parent, daemon=True).start()
                    break
                if time.monotonic() > end:
                    os.close(fd)
                    raise DevicesInUse(in_use_text(info))
                time.sleep(SETTINGS["retry_s"])
            else:
                _take(fd)
        _users += 1
        return Held()


def holder() -> dict | None:
    """Who else holds the lock now (program, pid, since; {} if not readable), None if nobody or this program itself."""
    with _guard:
        if _users:
            return None
        fd = _open()
        try:
            if _try_lock(fd):
                return None
        finally:
            os.close(fd)
        info = _info()
        return None if info.get("token") and info["token"] == os.environ.get(TOKEN) else info


def controls(optics_fake: bool, box_url: str = "", read_only: bool = True) -> bool:
    """Does a program with these devices control a real one: the real SLM and camera, or a real box it may write to?"""
    return not optics_fake or not read_only and real_box(box_url)


def real_box(box_url: str) -> bool:
    """A box address that is no stand-in on this computer."""
    return bool(box_url) and urlparse(box_url).hostname not in ("127.0.0.1", "localhost", "::1")


def start(controls: bool = True) -> None:
    """At the start of a program: take the lock until the process ends, if it controls real devices; exit code 1 with a
    message on stderr if another program has them."""
    if not controls:
        return
    try:
        acquire()
    except DevicesInUse as error:
        print(f"not started: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    import signal
    import subprocess
    import tempfile

    assert controls(False) and controls(True, "http://10.0.0.5/api", False)
    assert not controls(True, "http://10.0.0.5/api", True) and not controls(True, "http://127.0.0.1:80/api", False) and not controls(True)

    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "devices.lock"
        from real_lab import device_lock as lock
        lock.FILE = file
        clean = {**{k: v for k, v in os.environ.items() if k != TOKEN}, "DEVICE_LOCK_FILE": str(file)}
        # Every child tells its own process id: with a Windows .venv, Popen.pid is only the starter of the real Python.
        HOLD = "import os, sys; from real_lab import device_lock as d; d.start(); print(os.getpid(), flush=True); sys.stdin.read()"

        def child(code: str = HOLD, env: dict = clean) -> subprocess.Popen:
            return subprocess.Popen([sys.executable, "-c", code], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True)

        # Two programs at once: the second one says who and since when; a crash of the first one frees the lock.
        first = child()
        first_pid = int(first.stdout.readline())
        second = child()
        out, err = second.communicate(timeout=30)
        print(f"second program: exit {second.returncode}, {err.strip()}")
        assert second.returncode == 1 and not out and f"(process {first_pid}) since 20" in err
        assert lock.holder()["pid"] == first_pid
        os.kill(first_pid, getattr(signal, "SIGKILL", signal.SIGTERM))
        first.communicate()
        assert lock.holder() is None and file.exists(), "a killed program frees the lock"

        # Parts of one process share it; the last release frees it; a child process with the token is not blocked.
        a, b = lock.acquire(), lock.acquire()
        a.release()
        a.release()
        stranger = child()
        assert stranger.wait(30) == 1, "still held by the second part"
        stranger.communicate()
        ours = child(env={**os.environ, "DEVICE_LOCK_FILE": str(file)})
        ours_pid = int(ours.stdout.readline() or 0)
        assert ours_pid, "a child of the holder must not be blocked"
        assert lock._info()["pid"] == os.getpid()
        b.release()                                   # the parent is done, the child still works: it takes the lock over
        end = time.monotonic() + 10
        while (lock.holder() or {}).get("pid") != ours_pid and time.monotonic() < end:
            time.sleep(0.05)
        assert lock.holder()["pid"] == ours_pid and TOKEN not in os.environ
        try:
            lock.acquire()
            raise AssertionError("the child's lock must block a later program")
        except lock.DevicesInUse as error:
            print(f"child took over: {error}")
        ours.communicate("")
        assert lock.holder() is None
        # Looking (holder) in a loop never makes a starting program fail.
        stop = threading.Event()

        def look():
            while not stop.is_set():
                lock.holder()
        looker = threading.Thread(target=look)
        looker.start()
        codes = [child("from real_lab import device_lock as d; d.start()").wait(30) for _ in range(5)]
        stop.set()
        looker.join()
        assert codes == [0] * 5, codes
    print("device_lock.py self-test passed (temporary lock file, no device)")
