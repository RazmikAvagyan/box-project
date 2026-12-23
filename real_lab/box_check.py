"""
box_check.py - look at the box from the command line, and write a target or PID gains by hand.

Prints the box status (temperature, filtered, target, duty, and manual if the box says) from BOX_URL. With --set-target
T, --set-pid KP KI KD or --set-duty DUTY [--timeout-s S] it writes through SafeLab(RealLab) as the operator (the same
hard limits and the same POSTs as the agents), but only with BOX_WRITE=1 in .env, and only after printing what it will
send and a "y" to the y/N question. A write to the real box needs the device lock (real_lab/device_lock.py): not sent while
another program controls the devices. A write is never retried. --set-duty -1 cancels manual mode.

python -m real_lab.box_check                          status only
python -m real_lab.box_check --set-target 20          new target (C)
python -m real_lab.box_check --set-pid 200 4 40       new PID gains Kp Ki Kd
python -m real_lab.box_check --set-duty 300 --timeout-s 10   cooler duty 300 for 10 s, then the box's PID again
python -m real_lab.box_check --test                   self-test on the stand-in box (127.0.0.1, never the box)
"""

from __future__ import annotations

import argparse
from urllib.parse import urljoin

from agents.core.lab_api import LabError
from agents.core.safe_lab import SafeLab, duty_outside, pid_outside
from config import LAB_LIMITS, REAL_BOX
from real_lab import device_lock
from real_lab.lab import RealLab
from real_lab.logger import get_json


def status_line(box: dict) -> str:
    """One line of the box status JSON."""
    return (f"box: temperature {box['temperature']:.3f} C, filtered {box['filtered']:.3f} C, target "
            f"{box['target']:g} C, duty {box['duty']} / {REAL_BOX['duty_max']}"
            + ("" if "manual" not in box else f", manual {'yes' if box['manual'] else 'no'}"))


def main(argv: list[str] | None = None, settings: dict | None = None, box_url: str | None = None, ask=input) -> int:
    """The CLI; settings: REAL_BOX overrides, box_url: default BOX_URL, ask: (question) -> answer. Returns the exit
    code: 0 done (or nothing sent after "N"), 1 refused or failed."""
    parser = argparse.ArgumentParser(description="Box status; --set-target / --set-pid / --set-duty write "
                                                 "(BOX_WRITE=1 only)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--set-target", type=float, metavar="T", help="new box target in C")
    group.add_argument("--set-pid", type=float, nargs=3, metavar=("KP", "KI", "KD"), help="new PID gains")
    group.add_argument("--set-duty", type=int, metavar="DUTY", help="manual cooler duty (-1 cancels manual mode)")
    parser.add_argument("--timeout-s", type=int, default=10, help="s, how long --set-duty holds (default 10)")
    args = parser.parse_args(argv)
    s = {**REAL_BOX, **(settings or {})}
    box_url = box_url or s["url"]
    if not box_url:
        print("no box URL: set BOX_URL in .env (see .env.example)")
        return 1
    try:
        print(status_line(get_json(box_url, s["timeout_s"])))
    except (OSError, ValueError) as error:
        print(f"box read failed: {error}")
        return 1
    if args.set_target is None and args.set_pid is None and args.set_duty is None:
        return 0

    if args.set_target is not None:
        path, body = s["target_path"], {"target": args.set_target}
        low, high = LAB_LIMITS["target_min_C"], LAB_LIMITS["target_max_C"]
        problem = None if low <= args.set_target <= high else f"target outside {low:g} .. {high:g} C"
    elif args.set_pid is not None:
        path, body = s["pid_path"], dict(zip(("kp", "ki", "kd"), args.set_pid))
        problem = pid_outside(*args.set_pid)
    else:
        path, body = s["output_path"], {"duty": args.set_duty, "timeout_s": args.timeout_s}
        problem = duty_outside(args.set_duty, args.timeout_s)
    if s["read_only"]:
        print("not sent: the box is read-only (set BOX_WRITE=1 in .env to write)")
        return 1
    if problem:
        print(f"not sent: {problem}")
        return 1
    held = None
    if device_lock.real_box(box_url):
        try:
            held = device_lock.acquire()
        except device_lock.DevicesInUse as error:
            print(f"not sent: {error}")
            return 1
    try:
        return send(args, s, box_url, path, body, ask)
    finally:
        if held is not None:
            held.release()


def send(args: argparse.Namespace, s: dict, box_url: str, path: str, body: dict, ask) -> int:
    """Show the write, ask, and send it through SafeLab; returns the exit code of main()."""
    print(f"will send: POST {urljoin(box_url, path)} {body}")
    if ask("Send? [y/N] ").strip().lower() != "y":
        print("nothing sent")
        return 0
    door = SafeLab(RealLab(None, "box_check", box_url=box_url, room_url="", settings=s), "box_check", "operator")
    try:
        if args.set_target is not None:
            door.set_target(args.set_target)
        elif args.set_pid is not None:
            door.set_pid(*args.set_pid)
        else:
            print(f"box answer: {door.set_duty(args.set_duty, args.timeout_s)}")
    except (LabError, PermissionError) as error:
        print(f"write failed: {error}")
        return 1
    print("sent")
    print(status_line(get_json(box_url, s["timeout_s"])))
    return 0


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--test"]:
        sys.exit(main())
    import contextlib
    import io

    from real_lab import stand_in

    # The stand-in box (read-only: every POST gets 405), so a sent write shows up as a failed request.
    server, url, _ = stand_in.start(20.4, 20.0, 21.2, 21.8)
    asked = []

    def answer(reply: str):
        """An ask() that records the question and answers reply."""
        return lambda question: asked.append(question) or reply

    try:
        assert main([], box_url=url) == 0
        # BOX_WRITE unset: refused before asking, nothing sent.
        assert main(["--set-pid", "200", "4", "40"], {"read_only": True}, url, answer("y")) == 1 and not asked
        # Out of range: refused before asking.
        assert main(["--set-pid", "200", "11", "40"], {"read_only": False}, url, answer("y")) == 1 and not asked
        assert main(["--set-target", "40"], {"read_only": False}, url, answer("y")) == 1 and not asked
        assert main(["--set-duty", "300"], {"read_only": True}, url, answer("y")) == 1 and not asked
        assert main(["--set-duty", "1023"], {"read_only": False}, url, answer("y")) == 1 and not asked
        assert main(["--set-duty", "300", "--timeout-s", "60"], {"read_only": False}, url, answer("y")) == 1 and not asked
        # Writable, answer N (or just Enter): asked once, nothing sent.
        assert main(["--set-target", "20"], {"read_only": False}, url, answer("")) == 0 and len(asked) == 1
        # Answer y: the POST goes out (the stand-in answers 405, so the write fails cleanly with exit code 1).
        assert main(["--set-pid", "200", "4", "40"], {"read_only": False}, url, answer("y")) == 1 and len(asked) == 2
    finally:
        server.shutdown()
        server.server_close()

    # A writable stand-in (target 25 C at the start): answer y sends exactly one POST and the new status shows it;
    # answer N sends nothing.
    server, url, _ = stand_in.start(20.4, 25.0, 21.2, 21.8, writable=True)
    try:
        def run(argv: list[str], reply: str) -> tuple[int, str]:
            """main() on the writable stand-in with answer reply: (exit code, printed text)."""
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(argv, {"read_only": False}, url, answer(reply))
            print(out.getvalue(), end="")
            return code, out.getvalue()

        code, text = run(["--set-target", "20"], "N")
        assert code == 0 and "nothing sent" in text and server.posts == []
        code, text = run(["--set-target", "20"], "y")
        assert code == 0 and server.posts == [(REAL_BOX["target_path"], {"target": 20.0})]
        assert text.splitlines()[-1].startswith("box:") and "target 20 C" in text.splitlines()[-1]
        code, text = run(["--set-pid", "200", "4", "40"], "N")
        assert code == 0 and len(server.posts) == 1
        code, text = run(["--set-pid", "200", "4", "40"], "y")
        assert code == 0 and server.posts[1:] == [(REAL_BOX["pid_path"], {"kp": 200.0, "ki": 4.0, "kd": 40.0})]
        assert text.splitlines()[-2] == "sent" and text.splitlines()[-1].startswith("box:")

        # Manual duty: the status says manual no at the start; y sends one POST {"duty", "timeout_s"}, the box's answer
        # is printed and the status says manual yes with the new duty; -1 cancels (manual no); N sends nothing.
        code, text = run(["--set-duty", "300"], "N")
        assert code == 0 and len(server.posts) == 2 and text.splitlines()[0].endswith("manual no")
        code, text = run(["--set-duty", "300", "--timeout-s", "15"], "y")
        assert code == 0 and server.posts[2:] == [(REAL_BOX["output_path"], {"duty": 300, "timeout_s": 15})]
        assert "box answer: {'ok': True, 'manual': True, 'duty': 300}" in text
        assert text.splitlines()[-1].endswith("duty 300 / 1023, manual yes")
        code, text = run(["--set-duty", "-1"], "y")
        assert code == 0 and server.posts[3:] == [(REAL_BOX["output_path"], {"duty": -1, "timeout_s": 10})]
        assert text.splitlines()[-1].endswith("manual no")
    finally:
        server.shutdown()
        server.server_close()

    # A box warmer than duty_box_range_C: SafeLab cancels manual mode (one POST of duty -1) and refuses, exit code 1.
    server, url, _ = stand_in.start(LAB_LIMITS["duty_box_range_C"][1] + 1, 25.0, 21.2, 21.8, writable=True)
    try:
        code, text = run(["--set-duty", "300"], "y")
        assert code == 1 and "manual mode cancelled" in text
        assert server.posts == [(REAL_BOX["output_path"], {"duty": -1, "timeout_s": 10})]
    finally:
        server.shutdown()
        server.server_close()
    print("box_check.py self-test passed (stand-in box only)")
