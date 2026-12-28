"""
drift.py - stability of the real setup: the same reference SLM image (the bias grating) every interval_s for duration_s.

For each frame: its Pearson correlation to the first frame (all raw camera pixels), its mean, and the SLM, box and room
temperatures (room: always both sensors, room_C = the internal one, room_probe_C = the external probe; the printed line has
the main one, REAL_BOX room_sensor, first). The box is only read (GET requests); nothing is set,
through lab.BoxReader as in RealLab: a missed read is retried once, then that frame's box values are NaN (the last good
reading is not written twice) with a warning. The box never stops a drift run: also without any good reading or after
max_box_misses misses in a row the box values are NaN (one warning per frame) and the frames go on. Ctrl+C or an error
stops the run and saves what was recorded. With the fake devices nothing is read from the network (box and room
temperatures NaN), unless the self-test passes its stand-in box.
Saves frames, the table and its column names as results/real_box/stability/<date_time>.npz (fake devices:
results/hardware_test_fake/stability/, not committed), then its plot and summary (real_lab/plot_drift.py:
<date_time>_drift.png beside it; not in the self-test). Settings in config.py DRIFT_RUN. Based on the lab PC's probe
script of 2026-11-27 (results/real_box/lab_scripts/probe4.py).

python -m real_lab.drift                                         on the lab PC (laser by hand, goggles)
python -m real_lab.drift --fake --duration_s 3 --interval_s 1    a short run with the fake devices (any machine)
python -m real_lab.drift --test                                  self-test: box down, Ctrl+C and an error still save
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from config import DRIFT_RUN as SETTINGS
from config import HARDWARE, REAL_BOX
from agents.core.lab_api import LabError
from real_lab.hardware import FakeSLM, Camera, SLM, measure, reference_frame, warm_up
from real_lab import device_lock, hardware, plot_drift
from real_lab import room as rooms
from real_lab.lab import OFF_AT_START, BoxReader, mode_at_start
from real_lab.logger import get_json, read_room

COLUMNS = ["t_s", "slm_C", "box_C", "box_duty", "room_C", "room_probe_C", "mean", "corr"]


def box_and_room(box_reader: BoxReader | None, room_url: str, timeout_s: float,
                 noted: set | None = None) -> tuple[float, float, float, float]:
    """(box temperature, box duty, room internal sensor, room probe); NaN for anything not readable or not configured
    (box: no reader, a missed read, or the reader's LabError (no good reading yet, max_box_misses), with one warning:
    the box never stops a drift run). noted: the run's set for read_room, so that a false room value is reported once."""
    box_C = box_duty = room_C = probe_C = np.nan
    if box_reader is not None:
        try:
            box, fresh = box_reader.read()
            if fresh:
                box_C, box_duty = float(box["temperature"]), float(box.get("duty", np.nan))
        except LabError as error:
            print(f"WARNING {error}; box values NaN, the drift run goes on")
    if room_url:
        try:
            room = read_room(room_url, REAL_BOX["room_channel"], timeout_s, noted=noted)
            room_C, probe_C = (np.nan if (T := rooms.number(room[key])) is None else T
                               for key in ("room_temp", "room_probe_temp"))
        except Exception:
            pass
    return box_C, box_duty, room_C, probe_C


def run(duration_s: float, interval_s: float, fake: bool | None = None,
        box_url: str | None = None) -> tuple[Path | None, str]:
    """One drift run; returns (the saved .npz, None if no frame was taken; how it stopped: "completed", "ctrl_c" or
    "error: ..."). Ctrl+C or an error stops the run and saves the frames so far. box_url: the box status URL (default:
    REAL_BOX url with the real devices, none with the fake ones; the room is read with the real devices only)."""
    frames, rows, kind, stopped_by, noted = [], [], "real", "completed", set()
    try:
        with SLM(fake, HARDWARE) as slm, Camera(fake, slm, HARDWARE) as camera:
            kind = "fake" if isinstance(slm, FakeSLM) else "real"
            url = box_url if box_url is not None else ("" if kind == "fake" else REAL_BOX["url"])
            room_url = "" if kind == "fake" else REAL_BOX["room_url"]
            box_reader = None if not url else BoxReader(
                lambda: get_json(url, SETTINGS["read_timeout_s"]), REAL_BOX["max_box_misses"],
                lambda text: print(f"WARNING {text}"))
            warm_up(slm, camera)
            if url and mode_at_start(url) == "off":       # the drift run does not need the cooler
                print(f"note: {OFF_AT_START}")
            reference = reference_frame(HARDWARE)
            t0 = time.monotonic()
            while time.monotonic() - t0 < duration_s:
                t_frame = time.monotonic()
                frame = measure(slm, camera, reference)
                box_C, box_duty, room_C, probe_C = box_and_room(box_reader, room_url, SETTINGS["read_timeout_s"],
                                                                 noted)
                frames.append(frame)
                corr = float(np.corrcoef(frames[0].ravel(), frame.ravel())[0, 1])
                rows.append([t_frame - t0, slm.temperature(), box_C, box_duty, room_C, probe_C, float(frame.mean()),
                             corr])
                print(f"{rows[-1][0]:6.0f} s  corr {corr:.4f}  SLM {rows[-1][1]:.2f}  box {box_C:.2f}  "
                      f"room {rooms.text(room_C, probe_C)}  mean {frame.mean():.1f}")
                time.sleep(max(0.0, interval_s - (time.monotonic() - t_frame)))
    except KeyboardInterrupt:
        stopped_by = "ctrl_c"
        print("\nstopped by Ctrl+C: saving what was recorded")
    except Exception as error:                           # e.g. LabError: the box missed max_box_misses reads in a row
        stopped_by = f"error: {type(error).__name__}: {error}"
        traceback.print_exc()
        print(f"\nrun stopped by error: {type(error).__name__}: {error}; saving what was recorded")
    if not frames:
        print("no frame was taken: nothing to save")
        return None, stopped_by
    out = Path(SETTINGS["fake_out_dir" if kind == "fake" else "out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.npz"
    np.savez(path, frames=np.array(frames), table=np.array(rows), columns=np.array(COLUMNS))
    print(f"saved {path} ({len(frames)} frames)")
    return path, stopped_by


def self_test() -> None:
    """The stand-in box down for a whole fake run (more reads than max_box_misses): the run completes, a full .npz
    with NaN box columns. The box down from the middle of a run: box values first, NaN after (also past
    max_box_misses), the run completes. Ctrl+C and an error at the 4th frame: the 3 frames before are saved in the
    usual .npz.
    Temporary folder, never results/; the stand-in box on 127.0.0.1, never the real box or room."""
    import tempfile
    import threading
    from real_lab import stand_in
    global SETTINGS, measure
    real_measure = measure
    for internal, probe in [(23.8, 21.3), (23.8, None), (None, 21.3)]:       # both sensors saved, a missing one as NaN
        server, _, room_url = stand_in.start(22.4, 20.0, internal, probe)
        try:
            values = box_and_room(None, room_url, 2)[2:]
        finally:
            server.shutdown()
            server.server_close()
        assert np.array_equal(values, np.array([internal, probe], dtype=float), equal_nan=True), values
        print(f"room {rooms.text(*values)}")
    with tempfile.TemporaryDirectory() as tmp:
        SETTINGS = {**SETTINGS, "fake_out_dir": tmp}
        server, box_url, _ = stand_in.start(22.4, 20.0, 20.6, 21.3)
        server.box_down = True
        try:
            path, stopped_by = run(1.5, 0.05, True, box_url=box_url)
        finally:
            server.shutdown()
            server.server_close()
        saved = np.load(path)
        box_columns = saved["table"][:, [COLUMNS.index("box_C"), COLUMNS.index("box_duty")]]
        print(f"box down all run: stopped_by {stopped_by!r}, {len(saved['frames'])} frames saved, box columns all NaN: "
              f"{bool(np.isnan(box_columns).all())}")
        assert stopped_by == "completed" and len(saved["frames"]) == len(saved["table"]) > REAL_BOX["max_box_misses"]
        assert np.isnan(box_columns).all() and np.isfinite(saved["table"][:, COLUMNS.index("corr")]).all()
        server, box_url, _ = stand_in.start(22.4, 20.0, 20.6, 21.3)
        threading.Timer(0.5, lambda: setattr(server, "box_down", True)).start()
        try:
            path, stopped_by = run(2.0, 0.05, True, box_url=box_url)
        finally:
            server.shutdown()
            server.server_close()
        box_C = np.load(path)["table"][:, COLUMNS.index("box_C")]
        good, missed = int(np.isfinite(box_C).sum()), int(np.isnan(box_C).sum())
        print(f"box down mid-run: stopped_by {stopped_by!r}, {good} frames with box values, then {missed} with NaN")
        assert stopped_by == "completed" and good >= 1 and missed > REAL_BOX["max_box_misses"]
        assert np.isfinite(box_C[:good]).all() and np.isnan(box_C[good:]).all()
        for stop in (KeyboardInterrupt, RuntimeError("camera gone")):
            calls = [0]

            def measure(slm, camera, phase, stop=stop):
                calls[0] += 1
                if calls[0] == 4:
                    raise stop
                return real_measure(slm, camera, phase)

            path, stopped_by = run(60, 0.05, True)
            saved = np.load(path)
            print(f"stop by {stop!r}: stopped_by {stopped_by!r}, {len(saved['frames'])} frames saved")
            assert list(saved["columns"]) == COLUMNS and len(saved["frames"]) == len(saved["table"]) == 3
            assert stopped_by == ("ctrl_c" if stop is KeyboardInterrupt else "error: RuntimeError: camera gone")
        measure = real_measure
    print("drift.py self-test passed (fake devices, temporary folder)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
        sys.exit(0)
    parser = argparse.ArgumentParser(description="Reference-frame drift of the real setup")
    parser.add_argument("--fake", action="store_true", help="the fake devices (any machine)")
    parser.add_argument("--duration_s", type=float, default=SETTINGS["duration_s"])
    parser.add_argument("--interval_s", type=float, default=SETTINGS["interval_s"])
    args = parser.parse_args()
    device_lock.start(not hardware.use_fake(True if args.fake else None))
    print("Laser is switched by hand. Wear goggles.")
    path, stopped_by = run(args.duration_s, args.interval_s, True if args.fake else None)
    if path is not None:
        saved = np.load(path)
        assert list(saved["columns"]) == COLUMNS and len(saved["frames"]) == len(saved["table"]) >= 1
        assert np.isclose(saved["table"][0, COLUMNS.index("corr")], 1.0)
        print(f"saved {plot_drift.plot(path)}")
    sys.exit(1 if stopped_by.startswith("error") else 0)
