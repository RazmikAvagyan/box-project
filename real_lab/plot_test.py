"""
plot_test.py - plot one real box CSV from real_lab.logger; the PNG is saved next to the CSV.

Both room sensors are drawn, the main one (REAL_BOX room_sensor) first: room_temp = internal, room_probe_temp = probe.

Usage: python -m real_lab.plot_test results/real_box/test_<date>_<time>.csv
       python -m real_lab.plot_test --test    self-test (a made-up log, temp folder)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from analysis import plots
from real_lab import room as rooms


def load(path: str | Path) -> dict[str, np.ndarray]:
    """CSV columns as float arrays (n,); empty cells become NaN, text columns are left out."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    keys = ["time_s", "filtered", "target", "power_pct", "room_temp", "room_probe_temp"]
    return {k: np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in keys}


def main(path: str | Path) -> Path:
    """Save the plot of the CSV at path as <same name>.png and return the PNG path."""
    path = Path(path)
    d = load(path)
    return plots.plot_real_box_test(d["time_s"], d["filtered"], d["target"],
                                    rooms.curves(d["room_temp"], d["room_probe_temp"]), d["power_pct"], path.with_suffix(".png"),
                                    title=f"Real box test {path.stem.removeprefix('test_')}")


def self_test() -> None:
    """A made-up log, once with both room sensors and once with an empty probe column: a PNG each."""
    import tempfile
    from real_lab.logger import COLUMNS
    with tempfile.TemporaryDirectory() as tmp:
        for name, probe in [("both", 21.3), ("no_probe", "")]:
            path = Path(tmp) / f"test_{name}.csv"
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
                writer.writeheader()
                writer.writerows({"time_s": 2 * k, "filtered": 20 + k / 100, "target": 20, "power_pct": 10, "room_temp": 23.8,
                                  "room_probe_temp": probe} for k in range(30))
            assert np.isnan(load(path)["room_probe_temp"]).all() == (probe == "")
            assert main(path).stat().st_size > 0
    print("plot_test.py self-test passed (temporary folder)")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    print(f"saved {main(sys.argv[1])}")
