"""
report_plots.py - plots for the progress report: PID tests on the real box, focus with and without new maps, the error of
the temperature reading in the simulation, and two small plots of the runs with the box closed, half open and open.

Read only: saved files and one simulated hold (box_simulation/thermostat.py); no device is used.
Writes 01_pid_tests.png, 02_with_and_without_new_maps.png, 03_kalman_error.png, 04_correlation_three_runs.png and
05_slm_temperature_three_runs.png to results/report_2026-12-30/ and prints the numbers to check.

python -m analysis.report_plots          all plots
python -m analysis.report_plots 04 05    only these
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from analysis import plots
from analysis.correlation_runs import correlations, lag_curve, load_run
from analysis.real_runs import DARK, GREY, MAP_KEY, SETTINGS as STYLE, legend, panels
from box_simulation.thermostat import simulate
from config import CORRELATION_RUNS, TARGET_C

plt = plots.plt
BLUE, LIGHT_GREY = STYLE["colors"][0], "#b8b8b8"
OUT = Path("results/report_2026-12-30")
BOX, LAB = Path("results/real_box"), Path("results/from_lab_2026-12-02")
# name: (file, colour, end in min or None)
PID_TESTS = {
    "Kp 200, Ki 4, Kd 40": (BOX / "test2_hold_20C_2026-11-18/test2_hold_20C_2026-11-18.csv", "#6a4ce2", None),
    "Kp 800, Ki 0.5, Kd 40": (BOX / "test3_hold_20C_new_pid_2026-11-18/test3_hold_20C_new_pid_2026-11-18.csv", "#00b894", 8.2),
}
MAP_RUNS = {
    "No new map after 2.5 min": LAB / "real_box/agent_runs/real_agent_rules_2026-12-02_14-45/steps.csv",
    "A new map when the check is too low": LAB / "real_agent_rules_2026-12-07_13-52/steps.csv",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a CSV file."""
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows: list[dict[str, str]], key: str) -> np.ndarray:
    """One column as numbers (n,)."""
    return np.array([float(row[key]) for row in rows])


def plot_pid_tests(path: Path) -> Path:
    """Plot 1: box temperature and cooler power of both PID tests; time 0 is the first row with the target."""
    fig, axes = panels(2, 9.5, sharey=False)
    fig.suptitle("PID tests at 20 °C (real box)")
    for name, (file, color, end) in PID_TESTS.items():
        rows = read_rows(file)
        first = int(np.flatnonzero(column(rows, "target") == TARGET_C)[0])
        rows = rows[first:]
        t = (column(rows, "time_s") - float(rows[0]["time_s"])) / 60
        used = t <= (end or t[-1])
        t, T, power = t[used], column(rows, "filtered")[used], column(rows, "power_pct")[used]
        print(f"{name}: lowest temperature {T.min():.2f} °C, {t[0]:.1f} to {t[-1]:.2f} min")
        axes[0].plot(t, T, color=color, linewidth=3)
        axes[1].plot(t, power, color=color, linewidth=3)
        if end:
            axes[0].plot(t[-1], T[-1], "o", color=color, markersize=10)
            axes[1].plot(t[-1], power[-1], "o", color=color, markersize=10)
            axes[1].annotate("a cooler cable\ncame loose", (t[-1], power[-1]), xytext=(t[-1], power[-1] + 24),
                             color=DARK, ha="center", va="center", arrowprops={"arrowstyle": "-", "color": GREY, "linewidth": 1.5})
    axes[0].axhline(TARGET_C, color=DARK, linestyle="--", linewidth=1.8, zorder=1)
    axes[0].set_ylabel("box temperature (°C)")
    axes[1].set_ylabel("cooler power (%)")
    axes[1].set_xlabel("time (min)")
    axes[1].set_xlim(left=0)
    legend(fig, [Line2D([], [], color=color, linewidth=3, label=name) for name, (_, color, _) in PID_TESTS.items()]
           + [Line2D([], [], color=DARK, linestyle="--", linewidth=1.8, label="target")])
    return plots._save(fig, path, STYLE["dpi"])


def plot_new_maps(path: Path) -> Path:
    """Plot 2: focus over time, one panel per run, a dashed line at every new map (the first one at time 0)."""
    fig, axes = panels(2, 9.5)
    fig.suptitle("Focus with and without new maps (real lab)")
    for ax, (name, file) in zip(axes, MAP_RUNS.items()):
        rows = read_rows(file)
        t, eta = column(rows, "t_s") / 60, column(rows, "eta")
        new = np.array([k for k, row in enumerate(rows) if "measure_map" in row["action"]])
        ax.plot(t, eta, "-o", color=BLUE, linewidth=2, markersize=5)
        for t_map in [0.0, *t[new]]:
            ax.axvline(t_map, color=GREY, linestyle="--", linewidth=1.8, zorder=1)
        ax.set_title(name, loc="left")
        ax.set_ylabel("focus η")
        # A row's photo is taken before its map, so the first photo with the new map is in the next row.
        after = eta[new + 1]
        print(f"{name}: {len(new) + 1} maps with the first one, first photo after each new map {np.round(after, 1)}, "
              f"median {np.median(after):.1f}, last photo {eta[-1]:.1f}")
    axes[1].set_xlabel("time (min)")
    legend(fig, [Line2D([], [], color=BLUE, marker="o", linewidth=2, markersize=5, label="focus η"), MAP_KEY])
    return plots._save(fig, path, STYLE["dpi"])


def plot_reading_error(path: Path) -> Path:
    """Plot 3: reading minus true temperature, the "hold" run of the self-test of box_simulation/thermostat.py."""
    hold = simulate(1800, control=True, T_start=TARGET_C, target=TARGET_C, seed=0, warmup_s=300)
    fig, axes = panels(1, 6.5)
    ax = axes[0]
    fig.suptitle("Error of the temperature reading (simulation)")
    for name, key, color, width in [("raw sensor", "T_raw", LIGHT_GREY, 1), ("Kalman filter", "T_filtered", BLUE, 2.5)]:
        error = hold[key] - hold["T_true"]
        print(f"{name}: standard deviation {error.std():.4f} °C, largest error {np.abs(error).max():.3f} °C")
        ax.plot(hold["t_s"] / 60, error, color=color, linewidth=width)
    # The scale of results/thermostat/02_kalman_error_vs_raw_error.png: the few sensor spikes are marked on the edge.
    raw = hold["T_raw"] - hold["T_true"]
    lim = 4 * raw.std()
    spikes = np.flatnonzero(np.abs(raw) > lim)
    print(f"{len(spikes)} raw readings beyond ±{lim:.3f} °C, drawn on the edge")
    for sign, marker in [(1, "^"), (-1, "v")]:
        k = spikes[np.sign(raw[spikes]) == sign]
        ax.plot(hold["t_s"][k] / 60, np.full(len(k), 0.94 * sign * lim), marker, color=GREY, markersize=11)
    ax.set_ylim(-lim, lim)
    ax.set_xlim(0, 30)
    ax.set_xlabel("time (min)")
    ax.set_ylabel("reading minus true\ntemperature (°C)")
    legend(fig, [Line2D([], [], color=LIGHT_GREY, linewidth=4, label="raw sensor"),
                 Line2D([], [], color=BLUE, linewidth=4, label="Kalman filter"),
                 Line2D([], [], color=GREY, marker="^", linestyle="none", markersize=11,
                        label="raw spike outside the scale (up to 1 °C)")])
    return plots._save(fig, path, STYLE["dpi"])


def three_runs() -> dict[str, dict[str, np.ndarray]]:
    """The runs with the box closed, half open and open (load_run of each)."""
    return {name: load_run(Path(CORRELATION_RUNS["data_dir"]) / file) for name, file in CORRELATION_RUNS["runs"].items()}


def plot_correlation(path: Path) -> Path:
    """Plot 4: mean correlation of all photo pairs of the whole run against the time between the two photos."""
    curves = {}
    for name, run in three_runs().items():
        dt = float(np.median(np.diff(run["t_s"])))
        curve = lag_curve(correlations(run["frames"]), dt)
        curves[name] = (curve["lags_s"] / 60, curve["corr"])
        print(f"{name}: correlation " + ", ".join(f"{curve['corr'][round(60 * m / dt)]:.3f} at {m} min" for m in (5, 10)))
    return plots.plot_runs_small(curves, path, "time between the two photos (min)", "correlation", (0, 15), (0, 1.03),
                                 "lower left")


def plot_slm_temperature(path: Path) -> Path:
    """Plot 5: the saved SLM temperature over the run."""
    runs = three_runs()
    for name, run in runs.items():
        print(f"{name}: SLM {run['slm_C'][0]:.2f} to {run['slm_C'][-1]:.2f} °C")
    return plots.plot_runs_small({name: (run["t_s"] / 60, run["slm_C"]) for name, run in runs.items()}, path,
                                 "time in the run (min)", "SLM temperature (°C)", (0, 30))


PLOTS = {"01_pid_tests.png": plot_pid_tests, "02_with_and_without_new_maps.png": plot_new_maps,
         "03_kalman_error.png": plot_reading_error, "04_correlation_three_runs.png": plot_correlation,
         "05_slm_temperature_three_runs.png": plot_slm_temperature}

if __name__ == "__main__":
    with plt.rc_context({"font.size": STYLE["font_size"]}):
        for name, draw in PLOTS.items():
            if len(sys.argv) == 1 or name[:2] in sys.argv[1:]:
                print(f"saved {draw(OUT / name)}")
