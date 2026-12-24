"""
box_usb.py - the box status over the USB (Type-C) cable, served as the same web address as over Wi-Fi.

The box firmware (box_v7 or newer) prints "BOX_STATUS <the JSON of GET /api/status>" on its USB port every 2 s. This program
reads these lines and answers GET http://127.0.0.1:8090/api/status with the last JSON, unchanged. Read only: nothing is ever
sent to the box, so its target and cooler cannot be set through this address (501).

It runs alone: only Python 3.8+ and pyserial, nothing from the project.

pip install pyserial
python box_usb.py            start (stop with Ctrl+C); then set BOX_URL=http://127.0.0.1:8090/api/status
python box_usb.py --test     self-test with a fake serial port; needs neither pyserial nor hardware
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USB_VENDOR = 0x303A          # Espressif; the only kind of port that is ever opened (COM3 on the lab PC is the laser)
HOST, PORT = "127.0.0.1", 8090
MAX_AGE_S = 6.0              # an older line is never shown (the box sends one every 2 s)
PRINT_EVERY_S = 10.0
RETRY_S = 1.0                # after an unplugged cable, look for the port this often
READ_TIMEOUT_S = 0.5
MAX_LINE = 4096              # bytes; longer text without a line end is thrown away
PREFIX = b"BOX_STATUS "


class PortError(Exception):
    """No Espressif port, or more than one; the text lists the ports. found: how many there are."""

    def __init__(self, text: str, found: int):
        super().__init__(text)
        self.found = found


def find_port(ports) -> str:
    """The name of the only Espressif port among ports (pyserial's list_ports entries). Opens nothing."""
    ports = list(ports)
    boxes = [p for p in ports if p.vid == USB_VENDOR]
    if len(boxes) == 1:
        return boxes[0].device
    listed = "\n".join(f"  {p.device}: {p.description}, USB vendor id {'none' if p.vid is None else f'0x{p.vid:04X}'}"
                       for p in ports) or "  (no serial ports)"
    what = "No box found" if not boxes else f"{len(boxes)} Espressif boards found, only the box may be connected"
    raise PortError(f"{what} (USB vendor id 0x{USB_VENDOR:04X}). Ports of this computer:\n{listed}", len(boxes))


def parse(line: bytes) -> bytes | None:
    """The JSON of one BOX_STATUS line, exactly as sent; None for any other text or a broken line."""
    if not line.startswith(PREFIX):
        return None
    text = line[len(PREFIX):].strip()
    try:
        status = json.loads(text)
    except ValueError:                       # also bytes that are no text
        return None
    if not isinstance(status, dict) or "temperature" not in status:
        return None
    return text


class Reader:
    """Reads the box port in a thread and keeps the last good JSON with its time."""

    def __init__(self, list_ports, make_serial, say=print, retry_s: float = RETRY_S):
        """list_ports: () -> pyserial port entries; make_serial: () -> a closed serial.Serial; say: prints a message."""
        self.list_ports, self.make_serial, self.say, self.retry_s = list_ports, make_serial, say, retry_s
        self.stop, self.lock = threading.Event(), threading.Lock()
        self.last, self.last_t = None, None
        self.failure = None                  # why the reader gave up
        self.told = None                     # the last message, not repeated

    def tell(self, text: str) -> None:
        if text != self.told:
            self.say(text)
        self.told = text

    def status(self) -> tuple[bytes | None, float | None]:
        """(JSON, its age in s); JSON None if there is no line of the last MAX_AGE_S, age None if there never was one."""
        with self.lock:
            last, last_t = self.last, self.last_t
        if last_t is None:
            return None, None
        age = time.monotonic() - last_t
        return (last if age <= MAX_AGE_S else None), age

    def open(self):
        """The box port, opened. dtr and rts are False before opening, so that opening does not restart the board."""
        port = self.make_serial()
        port.port, port.baudrate, port.timeout = find_port(self.list_ports()), 115200, READ_TIMEOUT_S
        port.dtr = port.rts = False
        port.open()
        return port

    def run(self) -> None:
        """Read until stop; after an error (cable unplugged) look for the port again. Two boards: give up."""
        while not self.stop.is_set():
            port = None
            try:
                port = self.open()
                self.tell(f"connected to {port.port}")
                self.read_lines(port)
            except PortError as error:
                if error.found > 1:
                    self.failure = str(error)
                    self.stop.set()
                    return
                self.tell("the box is not connected, waiting for the USB cable")
            except Exception as error:       # pyserial raises several kinds of errors when the cable is pulled
                self.tell(f"USB connection lost or not opened ({error}), trying again")
            finally:
                if port is not None:
                    try:
                        port.close()
                    except Exception:        # the port is already gone
                        pass
            self.stop.wait(self.retry_s)

    def read_lines(self, port) -> None:
        """Read until stop or an error of the port."""
        port.reset_input_buffer()            # lines that waited in the computer have an unknown age
        rest, before = b"", time.time()
        while not self.stop.is_set():
            data = port.read(port.in_waiting or 1)
            now = time.time()
            if now - before > MAX_AGE_S:     # the computer slept: what waited is old
                port.reset_input_buffer()
                rest, before = b"", now
                continue
            before = now
            *lines, rest = (rest + data).split(b"\n")
            if len(rest) > MAX_LINE:
                rest = b"-"                  # the rest of this line then never looks like a good line
            for line in lines:
                status = parse(line)
                if status is not None:
                    with self.lock:
                        self.last, self.last_t = status, time.monotonic()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"    # on Windows this would let two programs share the address


def make_server(reader: Reader, port: int = PORT) -> Server:
    """The web server on 127.0.0.1: GET /api/status only."""

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def answer(self, code: int, body: bytes, kind: str = "text/plain; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/api/status":
                self.answer(501, b"Not available over USB: only GET /api/status")
                return
            status, _ = reader.status()
            if status is None:
                self.answer(503, b"No current reading from the box over USB")
            else:
                self.answer(200, status, "application/json")

        def do_POST(self) -> None:
            try:                             # read the body first, else Windows may cut the answer off
                self.rfile.read(min(max(int(self.headers.get("Content-Length", 0)), 0), 65536))
            except ValueError:
                pass
            self.answer(501, b"Read only over USB: nothing can be set, use the Wi-Fi address")

        def log_message(self, *args) -> None:
            pass

    return Server((HOST, port), Handler)


def report(reader: Reader) -> str:
    """The short line for the screen: time, temperature, age of the reading."""
    status, age = reader.status()
    now = time.strftime("%H:%M:%S")
    if status is not None:
        return f"{now}  {json.loads(status)['temperature']} C  age {age:.1f} s"
    return f"{now}  no current reading  " + ("(no BOX_STATUS line yet; the box needs firmware box_v7 or newer)" if age is None
                                             else f"(last one {age:.0f} s ago)")


def main() -> None:
    try:
        import serial
        from serial.tools.list_ports import comports
    except ImportError:
        sys.exit("pyserial is missing. Install it with: python -m pip install pyserial")
    try:
        find_port(comports())
    except PortError as error:
        sys.exit(str(error))
    reader = Reader(comports, serial.Serial, lambda text: print(text, flush=True))
    try:
        server = make_server(reader)
    except OSError as error:
        sys.exit(f"Cannot use {HOST}:{PORT} ({error}). Is box_usb.py already running?")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    thread = threading.Thread(target=reader.run, daemon=True)
    thread.start()
    print(f"box status: http://{HOST}:{PORT}/api/status  (Ctrl+C stops)", flush=True)
    try:
        while not reader.stop.wait(PRINT_EVERY_S):
            print(report(reader), flush=True)
    except KeyboardInterrupt:
        print("stopped")
    reader.stop.set()
    thread.join(3)
    server.shutdown()
    if reader.failure:
        sys.exit(reader.failure)


def self_test() -> None:
    """A fake serial port and a real web server on a free local port; no pyserial, no hardware."""
    import urllib.error
    import urllib.request
    from types import SimpleNamespace
    global MAX_AGE_S

    entry = lambda device, vid, text: SimpleNamespace(device=device, vid=vid, description=text)
    laser = entry("COM3", 0x0403, "USB Serial Port (laser)")
    old = entry("COM1", None, "Communications Port")
    box, second = entry("COM7", USB_VENDOR, "USB Serial Device"), entry("COM9", USB_VENDOR, "USB Serial Device")

    opened = []                              # (port, dtr, rts) at every open
    wire = SimpleNamespace(data=b"", plugged=True, ports=[old, laser, box])

    class FakeSerial:
        """Behaves like serial.Serial: dtr and rts are True unless changed; errors when the cable is pulled."""
        port, dtr, rts, baudrate, timeout, is_open = None, True, True, 9600, None, False

        def open(self):
            opened.append((self.port, self.dtr, self.rts))
            if not wire.plugged:
                raise OSError("could not open port")
            self.is_open = True

        @property
        def in_waiting(self):
            if not wire.plugged:
                raise OSError("ClearCommError failed")
            return len(wire.data)

        def read(self, n):
            if not wire.data:
                time.sleep(0.01)
            data, wire.data = wire.data[:n], wire.data[n:]
            return data

        def reset_input_buffer(self):
            wire.data = b""

        def write(self, data):
            raise AssertionError("nothing may be sent to the box")

        def close(self):
            self.is_open = False

    # Which port
    assert find_port([old, laser, box]) == "COM7"
    for ports, found in [([old, laser], 0), ([], 0), ([laser, box, second], 2)]:
        try:
            find_port(ports)
            raise AssertionError("find_port must refuse")
        except PortError as error:
            assert error.found == found and all(p.device in str(error) for p in ports), error
    print("port: only the Espressif one; none or two: a message with the list of ports")

    # Which lines
    status = lambda T: json.dumps({"temperature": T, "filtered": T, "target": 20.0, "mode": "pid"}).encode()
    good = PREFIX + status(20.41)
    assert parse(good + b"\r") == status(20.41)
    for bad in (b"", b"I (512) wifi: connected", good[:40], good[5:], b"I (9) x: " + good, PREFIX, PREFIX + b"[1]", PREFIX + b"{}",
                PREFIX + b"\xff\xfe{", good[:30] + b"I (77) main: log" + good[30:]):
        assert parse(bad) is None, bad

    messages = []
    reader = Reader(lambda: list(wire.ports), FakeSerial, messages.append, retry_s=0.05)
    server = make_server(reader, 0)
    url = f"http://{HOST}:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(path: str = "/api/status", body: bytes | None = None, method: str | None = None) -> tuple[int, bytes]:
        try:
            with urllib.request.urlopen(urllib.request.Request(url + path, data=body, method=method), timeout=3) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def until(check, what: str) -> None:
        end = time.monotonic() + 5
        while not check():
            assert time.monotonic() < end, f"timeout: {what}"
            time.sleep(0.01)

    normal_age, MAX_AGE_S = MAX_AGE_S, 0.6
    assert normal_age == 6.0
    thread = threading.Thread(target=reader.run, daemon=True)
    try:
        assert ask()[0] == 503 and "no BOX_STATUS line yet" in report(reader)
        thread.start()
        until(lambda: messages == ["connected to COM7"], "connected")
        time.sleep(0.05)

        wire.data += b"I (512) wifi: connected\r\n" + PREFIX + status(20.41) + b"\r\nTEST 99 ms text\r\n"
        until(lambda: ask() == (200, status(20.41)), "a good line between log text")
        assert "  20.41 C  age 0." in report(reader)
        print(f"good line between log text: 200, the same JSON; screen: {report(reader)}")

        line = PREFIX + status(20.52) + b"\r\n"
        wire.data += line[:25]
        time.sleep(0.05)
        assert ask()[1] == status(20.41)
        wire.data += line[25:]
        until(lambda: ask()[1] == status(20.52), "a line in two parts")
        broken = PREFIX + status(99.9)
        wire.data += broken[:50] + b"\r\n" + broken[:30] + b"I (77) main: log" + broken[30:] + b"\r\n" + b"x" * 9000 + broken + b"\r\n"
        until(lambda: not wire.data, "broken lines read")
        time.sleep(0.05)
        assert ask()[1] in (status(20.52), b"No current reading from the box over USB")
        print("a line in two parts is joined; broken lines and long text are ignored")

        time.sleep(MAX_AGE_S + 0.1)
        assert ask()[0] == 503 and b"20.52" not in ask()[1] and "no current reading" in report(reader)
        wire.data += PREFIX + status(20.6) + b"\r\n"
        until(lambda: ask() == (200, status(20.6)), "back after silence")
        print("silence: 503 without the old value, then the new value")

        for path, body, method in [("/", None, None), ("/api/history", None, None), ("/api/status/", None, None),
                                   ("/api/set", b'{"target": 19}', None), ("/api/output", b'{"duty": 100}', None),
                                   ("/api/status", b"{}", None), ("/api/status", b"{}", "PUT")]:
            code, text = ask(path, body, method)
            assert code == 501 and text, (path, code)
        print("every other path and every POST: 501")

        n = len(opened)
        wire.plugged, wire.ports, wire.data = False, [old, laser], b""
        until(lambda: messages[-1].startswith("the box is not connected"), "unplugged")
        time.sleep(MAX_AGE_S + 0.1)
        assert ask()[0] == 503 and len(opened) == n and len(messages) == 3, messages
        box.device = "COM8"                  # Windows may give another name
        wire.data = PREFIX + status(11.1) + b"\r\n"       # waited in the computer: must not count
        wire.plugged, wire.ports = True, [old, laser, box]
        until(lambda: messages[-1] == "connected to COM8", "plugged in again")
        time.sleep(0.05)
        assert ask()[0] == 503
        wire.data += PREFIX + status(20.7) + b"\r\n"
        until(lambda: ask() == (200, status(20.7)), "values after the replug")
        print("unplugged: 503, no other port tried; plugged in again (other name): new values")

        wire.plugged, wire.ports = False, [laser, box, second]
        until(lambda: reader.failure is not None, "two boards")
        assert "2 Espressif boards" in reader.failure and "COM3" in reader.failure
        print("two boards after a replug: stopped with a message")

        assert {name for name, _, _ in opened} == {"COM7", "COM8"}, opened
        assert all(dtr is False and rts is False for _, dtr, rts in opened)
        print(f"opened {[name for name, _, _ in opened]}, each with dtr and rts False; the laser port COM3 never")
    finally:
        MAX_AGE_S = normal_age
        reader.stop.set()
        server.shutdown()
        server.server_close()
    print("box_usb.py self-test passed (fake serial port, no hardware)")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv[1:] else main()
