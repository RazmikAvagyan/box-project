"""
focus_test.py - does the real setup focus as well as the maps promise? Optics only: the box is never written to.

For grid 4 with map_L_ratio 8, 16, 24 and grid 8 with 8, 16 (and 24 with --long), each with RealLab (real_lab/lab.py):
measure_map, check_map, focus at points 0, 27 and 63 (the unclipped eta: a clipped focus pixel is retaken at a
shorter shutter; and the clipped eta, as before), check_map again, and the timings. --phase-scale 0.95 repeats the
grid-4 runs with the SLM phase scaled (HARDWARE slm_phase_scale). Prints a table and saves results.npz and
01_eta_and_check.png (eta vs N with pi/4 N + 1, check_map vs map_L_ratio) in results/real_box/maps/focus_test/<date_time>/
(fake devices: results/hardware_test_fake/focus_test/).

python -m real_lab.focus_test                         on the lab PC (laser by hand, goggles)
python -m real_lab.focus_test --long --phase-scale 0.95
python -m real_lab.focus_test --fake --quick           the fake devices, grid 4 with map_L_ratio 8 only (any machine)
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from analysis import plots
from config import HARDWARE
from optics_simulation import metrics
from real_lab import device_lock, hardware
from real_lab.hardware import FakeSLM
from real_lab.lab import RealLab

# RealLab needs a box address, but this script never talks to the box: a local placeholder that is never contacted.
REAL_BOX_PLACEHOLDER = "http://127.0.0.1:9/never-used"
POINTS = [0, 27, 63]
COLUMNS = ["grid", "N", "L_ratio", "phase_scale", "check", "check_again", "point", "eta", "eta_clipped", "divisor",
           "lower_bound", "map_s", "focus_s", "count", "eta_unclipped", "linearity"]


def runs(long: bool, phase_scale: float | None, quick: bool) -> list[tuple[int, int, float]]:
    """(grid, map_L_ratio, phase scale) of every run."""
    if quick:
        return [(4, 8, 1.0)]
    out = [(4, r, 1.0) for r in (8, 16, 24)] + [(8, r, 1.0) for r in ((8, 16, 24) if long else (8, 16))]
    if phase_scale is not None:
        out += [(4, r, phase_scale) for r in (8, 16, 24)]
    return out


def one_run(grid: int, L_ratio: int, phase_scale: float, fake: bool | None) -> tuple[list[list], str]:
    """One map and its focus test; rows (one per point) of COLUMNS, and the device kind."""
    settings = {"slm_macro_grid": grid, "map_L_ratio": L_ratio, "slm_phase_scale": phase_scale}
    with RealLab(box_url=REAL_BOX_PLACEHOLDER, room_url="", hardware_settings=settings, fake_hardware=fake) as lab:
        t0 = time.monotonic()
        lab.measure_map()
        map_s = time.monotonic() - t0
        check = lab.check_map()
        rows = []
        for point in POINTS:
            t1 = time.monotonic()
            eta = lab.focus(point)
            f = lab.last_focus
            rows.append([grid, lab.N, L_ratio, phase_scale, check, None, point, eta, f["eta_clipped"], f["divisor"],
                         f["lower_bound"], map_s, time.monotonic() - t1, f["count"], f["eta_unclipped"],
                         f["linearity"]])
        check_again = lab.check_map()
        for row in rows:
            row[COLUMNS.index("check_again")] = check_again
        kind = "fake" if isinstance(lab._slm, FakeSLM) else "real"
    return rows, kind


def main() -> Path:
    parser = argparse.ArgumentParser(description="Focus test of the real maps (optics only)")
    parser.add_argument("--fake", action="store_true", help="the fake devices (any machine)")
    parser.add_argument("--long", action="store_true", help="also grid 8 with map_L_ratio 24")
    parser.add_argument("--phase-scale", type=float, default=None, help="repeat grid 4 with this SLM phase scale")
    parser.add_argument("--quick", action="store_true", help="only grid 4 with map_L_ratio 8 (a short check)")
    args = parser.parse_args()
    device_lock.start(not hardware.use_fake(True if args.fake else None))
    print("Laser is switched by hand. Wear goggles. The box is not touched.")
    table, kind, start = [], "real", time.monotonic()
    for grid, L_ratio, scale in runs(args.long, args.phase_scale, args.quick):
        rows, kind = one_run(grid, L_ratio, scale, True if args.fake else None)
        table += rows
        r = rows[0]
        print(f"grid {grid:2} (N {r[1]:3}), L_ratio {L_ratio:2}, phase x{scale:.2f}: check {r[4]:.3f} -> {r[5]:.3f}, "
              f"map {r[11]:.0f} s; theory eta {metrics.theoretical_enhancement(r[1]):.1f}; " +
              "; ".join(f"point {row[6]}: eta {row[7]:.1f}{' (lower bound)' if row[10] else ''} (clipped "
                        f"{row[8]:.1f}, shutter / {row[9]}, count {row[13]:.0f}, unclipped {row[14]:.1f}, linearity "
                        f"{'-' if row[15] is None else f'{row[15]:.3f}'})" for row in rows))
    print(f"total {(time.monotonic() - start) / 60:.1f} min")
    out = Path(HARDWARE["fake_focus_test_dir" if kind == "fake" else "focus_test_dir"]) / \
        f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    out.mkdir(parents=True, exist_ok=True)
    data = np.array([[np.nan if v is None else float(v) for v in row] for row in table])
    np.savez(out / "results.npz", table=data, columns=np.array(COLUMNS))
    png = plots.plot_focus_test(dict(zip(COLUMNS, data.T)), out / "01_eta_and_check.png",
                                f"Focus test ({kind} devices): unclipped and clipped η vs N, check_map vs patterns "
                                f"per input\n{out.name}")
    print(f"saved {out / 'results.npz'}")
    print(f"saved {png}")
    return out


if __name__ == "__main__":
    main()
