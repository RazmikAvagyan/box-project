"""
stand_in.py - a read-only stand-in for the box web API and the room server on 127.0.0.1, for runs at home.

GET <base>/api/status gives box JSON (temperature, filtered, target, duty 0: the cooler is off) and GET <base>/room the
room server JSON with the configured channel; every other request (any POST) gets 405. With server.box_down set, a
box GET is closed without an answer (the box gone from the Wi-Fi; tests). Never contacts a real address.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from config import REAL_BOX


def start(box_C: float, target_C: float, room_C: float, probe_C: float) -> tuple[HTTPServer, str, str]:
    """Start the stand-in in a background thread; returns (server, box status URL, room URL). Stop with
    server.shutdown() and server.server_close()."""
    box = {"temperature": box_C, "filtered": box_C, "target": target_C, "duty": 0}
    room = {"channels": [{"name": REAL_BOX["room_channel"], "latest": {
        "temperature": room_C, "external_temperature": probe_C, "humidity": 40.0, "at": "2026-11-27T10:00:00Z"}}]}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/status" and self.server.box_down:
                return                                   # closed without an answer
            body = {"/api/status": box, "/room": room}.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self.send_response(405)                      # read-only
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.box_down = False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    return server, f"{base}/api/status", f"{base}/room"


if __name__ == "__main__":
    import urllib.request
    server, box_url, room_url = start(22.4, 20.0, 20.6, 21.3)
    status = json.load(urllib.request.urlopen(box_url, timeout=2))
    channels = json.load(urllib.request.urlopen(room_url, timeout=2))["channels"]
    try:
        urllib.request.urlopen(urllib.request.Request(box_url, data=b"{}"), timeout=2)
        raise AssertionError("a POST must be refused")
    except urllib.error.HTTPError as error:
        assert error.code == 405
    server.box_down = True
    try:
        urllib.request.urlopen(box_url, timeout=2)
        raise AssertionError("a box that is down must not answer")
    except OSError as error:
        print(f"box down: {error!r}")
    server.shutdown()
    server.server_close()
    print(f"stand-in box {status}, room channel {channels[0]['name']}: ok")
    print("stand_in.py self-test passed (127.0.0.1 only)")
