"""
plot_drift.py - the plot and a short text summary of one stability run of real_lab/drift.py, from its .npz (table and
columns t_s, slm_C, box_C, box_duty, room_C, room_probe_C, mean, corr; box and room may be NaN). The .npz is only read.

Top: the correlation of each frame to the first, with the times it first drops below DRIFT_RUN corr_levels; bottom:
SLM, box air (the box sensor, not its filtered value) and room temperatures (room_C = internal sensor, room_probe_C =
external probe; the main one, REAL_BOX room_sensor, first), and the SLM rise since the start.
drift.py calls plot() after every run.

python -m real_lab.plot_drift <run.npz> [--out <png>] [--note "box closed"]   default: <npz stem>_drift.png beside it
python -m real_lab.plot_drift --test                                          self-test (a made-up run, temp folder)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from analysis import plots
from config import DRIFT_RUN as SETTINGS
from real_lab import room as rooms


def load(path: str | Path) -> dict[str, np.ndarray]:
    """The run's table as a dict of (n,) arrays by column name, time from the first frame. Older runs (the lab PC's
    probe script, 2026-11-27) have no corr column: it is computed from the saved frames (Pearson, all raw pixels, as
    drift.py does)."""
    saved = np.load(path)
    run = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
    run["t_s"] = run["t_s"] - run["t_s"][0]
    if "corr" not in run:
        frames = saved["frames"].reshape(len(saved["frames"]), -1).astype(float)
        run["corr"] = np.array([np.corrcoef(frames[0], f)[0, 1] for f in frames])
    return run


def crossing_min(run: dict[str, np.ndarray], level: float) -> float | None:
    """Time (min) of the first frame whose correlation is below level; None if it never drops below."""
    below = np.flatnonzero(run["corr"] < level)
    return None if below.size == 0 else float(run["t_s"][below[0]] / 60.0)


def summary(run: dict[str, np.ndarray], levels: list[float]) -> str:
    """Duration, start and end temperatures (first and last measured value), and the crossing times of levels."""
    lines = [f"duration {run['t_s'][-1] / 60:.1f} min ({len(run['t_s'])} frames)"]
    def change(values: np.ndarray) -> str:
        ok = values[np.isfinite(values)]
        return "not measured" if ok.size == 0 else f"{ok[0]:.2f} -> {ok[-1]:.2f} C ({ok[-1] - ok[0]:+.2f} C)"
    lines += [f"SLM: {change(run['slm_C'])}", f"box air (sensor): {change(run['box_C'])}"]
    (name, main), *other = rooms.curves(run["room_C"], run.get("room_probe_C"))
    lines.append(f"{name}: {change(main)}" + "".join(f" [{label}: {change(values)}]" for label, values in other))
    for level in levels:
        t = crossing_min(run, level)
        lines.append(f"corr below {level:g}: " + ("never" if t is None else f"at {t:.1f} min"))
    return "\n".join(lines)


def plot(npz: str | Path, out: str | Path | None = None, note: str = "box closed") -> Path:
    """Print the summary and save the plot of one run (default: <npz stem>_drift.png beside it); returns the png path.
    note: the run's conditions, in the title."""
    npz = Path(npz)
    run = load(npz)
    print(summary(run, SETTINGS["corr_levels"] + [0.0]))
    try:
        start = f"{datetime.strptime(npz.stem[:19], '%Y-%m-%d_%H-%M-%S'):%Y-%m-%d %H:%M:%S}"
    except ValueError:
        start = npz.stem
    title = (f"Reference-frame drift: correlation to the first frame and temperatures\n"
             f"run {start}, {run['t_s'][-1] / 60:.0f} min" + (f", {note}" if note else ""))
    return plots.plot_drift_run(run, {level: crossing_min(run, level) for level in SETTINGS["corr_levels"]},
                                Path(out) if out else npz.with_name(f"{npz.stem}_drift.png"), title,
                                SETTINGS["plot_dpi"], rooms.curves(run["room_C"], run.get("room_probe_C")))


def self_test() -> None:
    """A made-up 20 min run (correlation falling, a NaN room row) in a temporary folder: summary and png."""
    import tempfile
    t = np.arange(0.0, 1201.0, 10.0)
    columns = ["t_s", "slm_C", "box_C", "box_duty", "room_C", "room_probe_C", "mean", "corr"]
    table = np.column_stack([t, 24 + t / 1200, np.full_like(t, 21.5), np.zeros_like(t), np.full_like(t, 20.5),
                             np.full_like(t, 20.9), np.full_like(t, 63.0), np.exp(-t / 300)])
    table[3, columns.index("room_C")] = np.nan
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "2026-12-02_14-08-57.npz"
        np.savez(npz, frames=np.zeros((len(t), 2, 2)), table=table, columns=np.array(columns))
        png = plot(npz)
        print(f"saved {png.name}")
        assert png == Path(tmp) / "2026-12-02_14-08-57_drift.png" and png.stat().st_size > 0
        text = summary(load(npz), [])
        assert "room (probe): 20.90 -> 20.90 C" in text and "room (internal): 20.50 -> 20.50 C" in text
        assert (text.index("(probe)") < text.index("(internal)")) == (rooms.main_sensor() == "probe")
        old = {k: v for k, v in load(npz).items() if k != "room_probe_C"}
        assert "room (internal): 20.50" in summary(old, []) and "probe" not in summary(old, [])
        assert abs(crossing_min(load(npz), 0.5) - 3.5) < 1e-9 and crossing_min(load(npz), 0.0) is None
    print("plot_drift.py self-test passed (temporary folder)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
        sys.exit(0)
    parser = argparse.ArgumentParser(description="Plot one drift (stability) run")
    parser.add_argument("npz", help="the run's .npz from real_lab/drift.py")
    parser.add_argument("--out", default=None, help="png path (default: <npz stem>_drift.png beside the .npz)")
    parser.add_argument("--note", default="box closed", help="the run's conditions, in the title")
    args = parser.parse_args()
    print(f"saved {plot(args.npz, args.out, args.note)}")
