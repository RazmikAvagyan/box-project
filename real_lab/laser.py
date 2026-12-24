"""
laser.py - a person switches the lab laser on and off from the lab PC. Class 4 laser, 532 nm: wear goggles.

Only for a person at the keyboard: agents, the chatbot and the run programs must never import or call it (the self-test
checks every Python file of the project). "on" always asks first and there is no option to skip the question. "off" works
at once. Neither uses the device lock: "off" must always work, and the laser is switched on while a run has the lock.
The laser's state cannot be read, so the program only says that the command was sent. Settings in LASER.

python -m real_lab.laser on
python -m real_lab.laser off
python -m real_lab.laser --test    self-test with a fake serial port, no hardware
"""

from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

from config import LASER as SETTINGS

QUESTION = "Goggles on, everyone in the room told, beam path free? Type yes: "
MAY_BE_ON = "WARNING: THE LASER MAY STILL BE ON. Switch it off by hand now, at the laser itself. Keep your goggles on."
COMMANDS = {"on": b"1", "off": b"0"}


def open_port():
    """The laser's serial port, opened."""
    import serial
    return serial.Serial(SETTINGS["port"], SETTINGS["baud"], timeout=SETTINGS["timeout_s"], write_timeout=SETTINGS["timeout_s"])


def confirmed() -> bool:
    """True only after a typed "yes" at a real terminal."""
    if not sys.stdin.isatty():
        print("refused: \"on\" needs a person at the keyboard (the input is not a terminal). Nothing was sent.")
        return False
    try:
        answer = input(QUESTION)
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer.strip() != "yes":
        print("not confirmed. Nothing was sent.")
        return False
    return True


def send(command: str, connect=open_port, wait=time.sleep) -> int:
    """Send "on" or "off" to the laser; the exit code (0: sent). Any failure or Ctrl+C: the warning, exit code 1."""
    try:
        port = connect()
        try:
            wait(SETTINGS["open_wait_s"])
            if port.write(COMMANDS[command]) != 1:
                raise OSError("the byte was not written")
            wait(SETTINGS["sent_wait_s"])
        finally:
            port.close()
    except ImportError:
        print("pyserial is missing. Install it with: python -m pip install pyserial")
    except KeyboardInterrupt:
        print("stopped before the end")
    except Exception as error:               # whatever went wrong, the person must get the warning
        print(f"sending \"{command}\" failed: {error}")
    else:
        print(f"command sent: {command}. The laser's real state can't be read: check it yourself.")
        return 0
    print(MAY_BE_ON)
    return 1


def main(command: str, connect=open_port, wait=time.sleep) -> int:
    """Run one command; the exit code."""
    if command == "on" and not confirmed():
        return 1
    return send(command, connect, wait)


def uses_laser(source: str) -> bool:
    """Does this Python code import laser.py, name it in a text (a command to start it) or use its settings?"""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module or ''}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        elif isinstance(node, ast.Attribute):
            names = [f".{node.attr}"]
        else:
            continue
        if any("real_lab.laser" in n or "laser.py" in n or n in (".laser", "config.LASER", ".LASER") for n in names):
            return True
    return False


def self_test() -> None:
    """The question, the bytes and waiting times, failures, and that no other file uses this program. Fake port only."""
    import contextlib
    import io
    from unittest import mock

    steps = []

    class FakePort:
        fail = None                          # "write" or "close": this step fails

        def write(self, data):
            steps.append(data)
            if self.fail == "write":
                raise OSError("write timeout")
            return len(data)

        def close(self):
            steps.append("close")
            if self.fail == "close":
                raise OSError("port gone")

    def connect():
        steps.append("open")
        return FakePort()

    def broken():
        raise OSError("could not open port 'COM3'")

    def no_pyserial():
        raise ImportError("No module named 'serial'")

    def run(command, typed="", terminal=True, connect=connect, wait=steps.append):
        """(exit code, printed text, steps) of one command with typed as the keyboard input."""
        steps.clear()
        keyboard, out = io.StringIO(typed), io.StringIO()
        keyboard.isatty = lambda: terminal
        with mock.patch.object(sys, "stdin", keyboard), contextlib.redirect_stdout(out):
            code = main(command, connect, wait)
        text = out.getvalue()
        assert "laser is on" not in text.lower() and "laser is off" not in text.lower(), text
        return code, text, list(steps)

    sent = lambda byte: ["open", SETTINGS["open_wait_s"], byte, SETTINGS["sent_wait_s"], "close"]
    code, text, done = run("on", "yes\n")
    assert code == 0 and done == sent(b"1") and QUESTION in text and "command sent: on" in text and MAY_BE_ON not in text
    for typed in ("", "\n", "y\n", "no\n", "YES\n", "yes please\n"):
        code, text, done = run("on", typed)
        assert code == 1 and done == [] and "Nothing was sent" in text, typed
    code, text, done = run("on", "yes\n", terminal=False)
    assert code == 1 and done == [] and "not a terminal" in text and QUESTION not in text
    print("on: only after a typed yes at a terminal")

    for terminal in (True, False):
        code, text, done = run("off", terminal=terminal)
        assert code == 0 and done == sent(b"0") and QUESTION not in text and "command sent: off" in text
    print("off: at once, without a question, also without a terminal")

    def ctrl_c(seconds):
        raise KeyboardInterrupt
    for command in COMMANDS:
        for what in ({"connect": broken}, {"connect": no_pyserial}, {"wait": ctrl_c}):
            code, text, done = run(command, "yes\n", **what)
            assert code == 1 and MAY_BE_ON in text and "command sent" not in text, (command, what, text)
            assert not done or done == ["open", "close"], done
        assert "pip install pyserial" in run(command, "yes\n", connect=no_pyserial)[1]
        for FakePort.fail in ("write", "close"):
            code, text, done = run(command, "yes\n")
            assert code == 1 and MAY_BE_ON in text and "command sent" not in text and done[-1] == "close"
        FakePort.fail = None
    print("every failure: \"may still be on, switch it off by hand\", exit code 1, never \"command sent\"")

    for code in ("from real_lab import laser", "import real_lab.laser as x", "from real_lab.laser import send", "from . import laser",
                 "import_module('real_lab.laser')", "run(['python', '-m', 'real_lab.laser', 'on'])", "run('python real_lab/laser.py on')",
                 "from config import LASER", "import config\nconfig.LASER['port']"):
        assert uses_laser(code), code
    assert not uses_laser("laser = 1  # real_lab.laser\nprint('the laser is switched by hand')")
    root = Path(__file__).resolve().parent.parent
    folders = ("agents", "analysis", "box_simulation", "chatbot", "experiments", "mcp_server", "optics_simulation", "real_lab")
    files = [f for f in [*root.glob("*.py"), *(f for d in folders for f in (root / d).rglob("*.py"))] if f != Path(__file__).resolve()]
    assert {"agents", "chatbot", "mcp_server", "real_lab"} <= {f.relative_to(root).parts[0] for f in files}
    users = [str(f.relative_to(root)) for f in files if uses_laser(f.read_text(encoding="utf-8"))]
    assert not users, f"only a person may use the laser program, but these files do: {users}"
    print(f"no other program uses it ({len(files)} files checked)")
    print("laser.py self-test passed (fake serial port, no hardware)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Switch the lab laser (Class 4, 532 nm) on or off", allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("command", nargs="?", choices=list(COMMANDS), help="on asks for a typed yes first; off works at once")
    choice.add_argument("--test", action="store_true", help="self-test with a fake serial port, no hardware")
    options = parser.parse_args()
    if options.test:
        self_test()
    else:
        sys.exit(main(options.command))
