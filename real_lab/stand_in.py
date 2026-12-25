"""
stand_in.py - a read-only stand-in for the box web API and the room server on 127.0.0.1, for runs at home.

GET <base>/api/status gives box JSON (temperature, filtered, target, duty 0: the cooler is off) and GET <base>/room the
room server JSON with the configured channel (room_C: its internal sensor, probe_C: the external probe; None: no value); every other request (any POST) gets 405. With writable=True, POSTs to
REAL_BOX target_path ({"target": T}, changes the status target), pid_path ({"kp", "ki", "kd"}) and output_path
({"duty", "timeout_s"}: sets the status "manual" flag and duty, -1 cancels; answered with the new state) are accepted and
recorded in server.posts as (path, body); the status then also says "manual" (false at the start). With server.box_down set, a box GET is closed without an answer (the box gone
from the Wi-Fi; tests). Never contacts a real address.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from config import REAL_BOX


def start(box_C: float, target_C: float, room_C: float | None, probe_C: float | None,
          writable: bool = False) -> tuple[HTTPServer, str, str]:
    """Start the stand-in in a background thread; returns (server, box status URL, room URL). writable: accept the
    target, PID and output POSTs (else every POST gets 405). Stop with server.shutdown() and server.server_close()."""
    box = {"temperature": box_C, "filtered": box_C, "target": target_C, "duty": 0}
    if writable:
        box["manual"] = False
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
            if not writable or self.path not in (REAL_BOX["target_path"], REAL_BOX["pid_path"], REAL_BOX["output_path"]):
                self.send_response(405)                  # read-only
                self.end_headers()
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.posts.append((self.path, body))
            if self.path == REAL_BOX["target_path"]:
                box["target"] = body["target"]
            answer = b""
            if self.path == REAL_BOX["output_path"]:            # manual cooler power; -1 gives the box's PID back
                box["manual"] = body["duty"] != -1
                box["duty"] = body["duty"] if box["manual"] else 0
                answer = json.dumps({"ok": True, "manual": box["manual"], "duty": box["duty"]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.box_down, server.posts = False, []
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
    # writable: the target POST changes the status, both POSTs are recorded.
    server, box_url, _ = start(22.4, 20.0, 20.6, 21.3, writable=True)
    base = box_url.rsplit("/api/", 1)[0]
    for path, body in [(REAL_BOX["target_path"], {"target": 21.5}), (REAL_BOX["pid_path"], {"kp": 1, "ki": 2, "kd": 3})]:
        urllib.request.urlopen(urllib.request.Request(base + path, data=json.dumps(body).encode()), timeout=2)
    assert json.load(urllib.request.urlopen(box_url, timeout=2))["target"] == 21.5
    assert [p for p, _ in server.posts] == [REAL_BOX["target_path"], REAL_BOX["pid_path"]]
    request = urllib.request.Request(base + REAL_BOX["output_path"], data=json.dumps({"duty": 300, "timeout_s": 10}).encode())
    assert json.load(urllib.request.urlopen(request, timeout=2)) == {"ok": True, "manual": True, "duty": 300}
    assert json.load(urllib.request.urlopen(box_url, timeout=2))["manual"] is True
    assert "manual" not in status, "the read-only stand-in's status is unchanged"
    server.shutdown()
    server.server_close()
    print(f"stand-in box {status}, room channel {channels[0]['name']}: ok")
    print("stand_in.py self-test passed (127.0.0.1 only)")
