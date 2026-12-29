"""
labs.py - the two labs of the page's switch: makes them, and checks the real one without touching it.

The check only reads: one GET of the box status, the list of connected devices that Windows keeps (Get-PnpDevice), and
whether the SLM and camera software is installed. It never opens the SLM or the camera: opening loads the SLM's lookup
table and starts the camera (real_lab/hardware.py). They are opened by the first approved map, check or focus.
The real lab always gets the real SLM and camera (fake_hardware=False), never the fake ones.

Refused too: the box in manual cooler power (someone controls it), another program of this project with the device lock
(real_lab/device_lock.py) and a running program of DEVICE_LOCK other_programs. The real lab holds the lock until close().

python -m chatbot.labs    self-test (stand-in device lists, no device and no network)
"""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys

from config import CHATBOT as SETTINGS
from config import DEVICE_LOCK, HARDWARE, MCP, REAL_AGENT_RUN, REAL_BOX
from real_lab import device_lock

LIST_DEVICES = ('Get-PnpDevice -PresentOnly -Status OK | ForEach-Object '
                '{ "$($_.FriendlyName) | $($_.Manufacturer) | $($_.InstanceId)" }')
LIST_PROGRAMS = 'Get-CimInstance Win32_Process | ForEach-Object { "$($_.Name) | $($_.CommandLine)" }'


def lines_of(command: list[str], timeout_s: float) -> list[str]:
    """The lines that a command prints."""
    done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout_s, check=True)
    return [line.strip() for line in done.stdout.splitlines() if line.strip()]


def windows_devices() -> list[str]:
    """One line per connected, working device of this Windows computer (name | manufacturer | id). Only reads the list."""
    return lines_of(["powershell", "-NoProfile", "-NonInteractive", "-Command", LIST_DEVICES], SETTINGS["device_list_timeout_s"])


def running_programs() -> list[str]:
    """One line per running program of this computer: its name and command line."""
    command = (["powershell", "-NoProfile", "-NonInteractive", "-Command", LIST_PROGRAMS] if sys.platform == "win32" else
               ["ps", "-axww", "-o", "command="])
    return lines_of(command, DEVICE_LOCK["program_list_timeout_s"])


def used_by(programs=running_programs) -> str | None:
    """Who uses the devices now, a sentence part; None if nobody is found."""
    holder = device_lock.holder()
    if holder is not None:
        return device_lock.in_use_text(holder)
    names = DEVICE_LOCK["other_programs"]
    if not names:                                  # nothing to look for
        return None
    try:
        found = programs()
    except (OSError, subprocess.SubprocessError):
        return "the list of running programs can't be read, so other lab software can't be ruled out"
    running = [n for n, pattern in names.items() if any(re.search(pattern, line, re.IGNORECASE) for line in found)]
    return f"{' and '.join(running)} {'are' if len(running) > 1 else 'is'} running. Close {'them' if len(running) > 1 else 'it'} first" if running else None


def installed() -> dict[str, bool]:
    """Is the software of each device on this computer? Nothing is loaded."""
    return {"camera": importlib.util.find_spec("alkusb3") is not None,
            "SLM": os.path.isfile(HARDWARE["slm_wrapper"]) and os.path.isfile(HARDWARE["slm_lut"])}


def optics_problems(platform: str = sys.platform, devices=windows_devices, software=installed) -> list[str]:
    """What is missing of the camera and the SLM, in plain words ([]: both are there)."""
    names = ("camera", "SLM")
    if platform != "win32":                        # the lab PC is a Windows computer; the devices' software exists only there
        return ["the camera and SLM are not connected to this computer"]
    try:
        found = devices()
    except (OSError, subprocess.SubprocessError):
        return ["Windows did not give the list of connected devices, so the camera and SLM can't be checked"]
    lost = [n for n in names if not any(re.search(SETTINGS["device_names"][n], line, re.IGNORECASE) for line in found)]
    there = software()
    bare = [n for n in names if n not in lost and not there[n]]
    return ([f"the {' and '.join(lost)} {'are' if len(lost) > 1 else 'is'} not connected to this computer"] if lost else []) \
        + ([f"the software of the {' and '.join(bare)} is not installed on this computer"] if bare else [])


class Labs:
    """Makes the simulated or the real lab, and says what the real one is missing."""

    def __init__(self, state, box_url: str | None = None, room_url: str | None = None, optics=optics_problems,
                 in_use=used_by, real: dict | None = None):
        """state: the lab database; box_url / room_url: default BOX_URL / ROOM_URL; optics: () -> list of problems;
        in_use: () -> None (free) or the reason, a sentence part; real: more RealLab arguments (tests)."""
        self.state, self.optics, self.in_use, self.real = state, optics, in_use, real or {}
        self.box_url, self.room_url = box_url or REAL_BOX["url"], room_url

    def make(self, lab: str):
        """A new lab, "sim" (warm_lab with the PID MCP pid) or "real": nothing of an earlier one is in it. The real one opens no device,
        but takes the device lock until its close() (DevicesInUse if another program has it)."""
        if lab == "sim":
            from agents.core.lab_api import warm_lab
            from box_simulation.thermostat import pid_gains
            return warm_lab(SETTINGS["sim_seed"], SETTINGS["sim_variant"], state=self.state, run_name=SETTINGS["run_name"],
                            box_settings=pid_gains(MCP["pid"]) or None)
        held = device_lock.acquire()               # before the lab writes its run into the lab database
        try:
            raw = self._real(self.state)
            raw.take_devices()
            return raw
        finally:
            held.release()

    def _real(self, state):
        """RealLab with the real SLM and camera and the SLM squares of the real runs (REAL_AGENT_RUN grid); state None: no
        line in the lab database."""
        from real_lab.lab import RealLab
        given = {"fake_hardware": False, "hardware_settings": {"slm_macro_grid": REAL_AGENT_RUN["grid"]}, **self.real}
        return RealLab(state, SETTINGS["real_run_name"], self.box_url, self.room_url, **given)

    def problems(self) -> list[str]:
        """Why the real lab can't be used now, in plain words ([]: it can). Reads only."""
        return self.box_problems() + self.optics() or [why for why in [self.in_use()] if why]

    def box_problems(self) -> list[str]:
        """The box, with one read of its status."""
        if not self.box_url:
            return ["the address of the box (BOX_URL) is not in the .env file"]
        status = self._real(None).read_status()
        if status["reading_error"]:
            return ["the box does not answer"]
        if status["manual"]:
            return ["the box is in manual cooler power, so another program or a person may be controlling it"]
        return [] if status["kalman"] is not None else ["the box sends no valid temperature"]


if __name__ == "__main__":
    both = ["Alkeria Celera camera | Alkeria | USB\\1", "Meadowlark PCIe SLM | Meadowlark Optics | PCI\\2", "Keyboard | x | HID\\3"]
    yes = lambda: {"camera": True, "SLM": True}

    def broken():
        raise subprocess.TimeoutExpired("powershell", 1)
    for platform, devices, software, expected in [
            ("win32", lambda: both, yes, []),
            ("darwin", broken, yes, ["the camera and SLM are not connected to this computer"]),
            ("win32", lambda: both[2:], yes, ["the camera and SLM are not connected to this computer"]),
            ("win32", lambda: both[:1], yes, ["the SLM is not connected to this computer"]),
            ("win32", lambda: both[1:], yes, ["the camera is not connected to this computer"]),
            ("win32", lambda: both, lambda: {"camera": True, "SLM": False}, ["the software of the SLM is not installed on this computer"])]:
        assert optics_problems(platform, devices, software) == expected, (expected, optics_problems(platform, devices, software))
    assert "can't be checked" in optics_problems("win32", broken, yes)[0]
    # The names Windows gives the devices of the lab PC: each is found by its own pattern only.
    for name, device in [("Celera C5S-MP Master SuperSpeed Camera", "camera"), ("Celera C5S-MP Slave SuperSpeed Camera", "camera"),
                         ("Meadowlark Device (SLMP1024)", "SLM")]:
        assert [n for n, p in SETTINGS["device_names"].items() if re.search(p, name, re.IGNORECASE)] == [device], name
    # Other lab software: only looked for when its names are in config.py.
    import tempfile
    from pathlib import Path
    running, names = ["C:\\Blink Plus\\BlinkPlus.exe | x", "python.exe | python tm_engineering\\main.py"], DEVICE_LOCK["other_programs"]
    with tempfile.TemporaryDirectory() as tmp:
        device_lock.FILE = Path(tmp) / "devices.lock"
        for given, programs, expected in [({}, broken, None), ({"blink": "blink"}, lambda: running, "blink is running. Close it first"),
                                          (names, lambda: running, "Blink and tm_engineering are running. Close them first"),
                                          ({"other": "other"}, lambda: running, None)]:
            DEVICE_LOCK["other_programs"] = given
            assert used_by(programs) == expected, used_by(programs)
        assert "can't be read" in used_by(broken) and running_programs()
        DEVICE_LOCK["other_programs"] = names
        # The names in config.py: the lab's programs are found, a browser or an editor with the same words is not.
        python, project = "C:\\Python312\\python.exe", "C:\\Users\\lab\\Desktop\\tm_engineering"
        chrome, code = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files\\Microsoft VS Code\\Code.exe"
        meadowlark = "C:\\Program Files\\Meadowlark Optics\\Blink Plus"
        for line, expected in [
                ("Blink.exe | ", "Blink"),                       # Windows hides the command line of an administrator's program
                ("BlinkPlus.exe | \"D:\\SLM\\BlinkPlus.exe\"", "Blink"),
                (f"SLMControl.exe | \"{meadowlark}\\SLMControl.exe\" -x", "Blink"),
                (f"SLMControl.exe | {meadowlark}\\SLMControl.exe", "Blink"),
                (f"python.exe | {python} {project}\\main.py", "tm_engineering"),
                (f"python.exe | \"{python}\" -u \"{project}\\scans\\run 1.py\" --n 3", "tm_engineering"),
                (f"pythonw.exe | \"{project}\\.venv\\Scripts\\pythonw.exe\" {project}/gui.pyw", "tm_engineering"),
                (f"python.exe | {python} c:\\debugpy\\launcher 5000 -- {project}\\main.py", "tm_engineering"),
                (f"chrome.exe | \"{chrome}\" --type=renderer --enable-blink-features=X --blink-settings=y=1", None),
                ("msedge.exe | \"C:\\Edge\\msedge.exe\" --type=renderer --blink-settings=y=1", None),
                (f"Code.exe | \"{code}\" --type=renderer --enable-blink-features=X", None),
                ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome --blink-settings=y=1", None),    # a Mac: no name first
                ("AnyDesk.exe | \"C:\\AnyDesk\\AnyDesk.exe\" --enable-blink-features=X --blink-settings=y=1", None),
                (f"Code.exe | \"{code}\" {project}", None),
                (f"Code.exe | \"{code}\" \"{project}\\main.py\"", None),
                (f"pycharm64.exe | C:\\PyCharm\\pycharm64.exe {project}\\main.py", None),
                (f"explorer.exe | C:\\Windows\\explorer.exe {project}", None),
                (f"explorer.exe | C:\\Windows\\explorer.exe {meadowlark}\\", None),
                (f"python.exe | {project}\\.venv\\Scripts\\python.exe c:\\.vscode\\extensions\\lsp_server.py", None),
                (f"python.exe | {project}\\.venv\\Scripts\\python.exe -m chatbot.server", None)]:
            assert used_by(lambda: [line]) == (expected and f"{expected} is running. Close it first"), (line, used_by(lambda: [line]))
    # The real lab of the page measures with the squares of the real runs; a setting of the tests still wins.
    squares = lambda **real: Labs(None, "http://127.0.0.1:1/api/status", "", real=real)._real(None).N
    assert squares() == REAL_AGENT_RUN["grid"] ** 2 and squares(hardware_settings={"slm_macro_grid": 4}) == 16
    print(f"SLM squares of the real lab: {squares()}")
    print("labs.py self-test passed")
