"""
drift_vs_slm_warming.py - the sample drift is set by how fast the SLM warms, not by the time alone (data read only).

60 min reference-frame run of 2026-12-02 (REAL_WARM_OLD drift_npz, a frame every 10 s, SLM 24.1 -> 27.8 C): the
correlation of every frame pair at each lag (analysis.real_warm.lagged_correlation), in consecutive windows. The SLM
warms more slowly in later windows and the frames decorrelate more slowly. Per warming_table_window_min window: the
SLM warming rate (C/min, linear fit), tau_I (fit exp(-lag / tau_I), lags up to warming_table_max_lag_min) and
tau_I x rate = the SLM warming (C) per factor 1/e of the correlation; it stays about constant if the SLM temperature
change sets the drift.
Agent run real_agent_rules_2026-12-02_14-45, its single long map (analysis.real_warm.per_map): eta / eta at the map
time with the fit exp(-t / T), against the lag curve of the first (fastest-warming) window.

Writes REAL_DRIFT out_dir/drift_vs_slm_warming.png.

python -m analysis.drift_vs_slm_warming
python -m analysis.drift_vs_slm_warming --test   # synthetic frames with a known C per 1/e; the real files if present
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import plots, real_warm
from config import REAL_DRIFT as SETTINGS, REAL_WARM_OLD


def load_drift(path: Path) -> dict[str, np.ndarray]:
    """frames (n, h, w), t_s (n,) from the first frame, slm_C (n,) of a stability run with a table."""
    saved = np.load(path)
    table = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
    return {"frames": saved["frames"], "t_s": table["t_s"] - table["t_s"][0], "slm_C": table["slm_C"]}


def windows(run: dict[str, np.ndarray], length_min: float, max_lag_min: float) -> list[dict]:
    """Consecutive windows of length_min over the run: lagged_correlation() up to max_lag_min, the SLM range (C),
    the SLM warming rate (C/min, linear fit) and tau_I x rate (C per factor 1/e)."""
    out = []
    n = int(round(run["t_s"][-1] / (60.0 * length_min)))
    for k in range(n):
        start, end = k * length_min, (k + 1) * length_min
        w = real_warm.lagged_correlation(run["frames"], run["t_s"], start, end, max_lag_min)
        sel = (run["t_s"] >= 60.0 * start) & (run["t_s"] < 60.0 * end)
        rate = float(np.polyfit(run["t_s"][sel] / 60.0, run["slm_C"][sel], 1)[0])
        out.append({**w, "end_min": end, "slm_C": (float(run["slm_C"][sel][0]), float(run["slm_C"][sel][-1])),
                    "rate_C_per_min": rate, "C_per_1e": w["tau_I_min"] * rate})
    return out


def single_map(data_dir: Path) -> dict:
    """The warming_eta_map of the warming_eta_run (real_warm.per_map): age_s, eta (n,), eta_peak, T_min, T_se_min."""
    steps = real_warm.read_steps(data_dir / REAL_WARM_OLD["agent_runs"][SETTINGS["warming_eta_run"]] / "steps.csv")
    return next(m for m in real_warm.per_map(steps, []) if m["map"] == SETTINGS["warming_eta_map"])


def print_table(table: list[dict]) -> None:
    """Per window: time, SLM range, warming rate, tau_I and tau_I x rate."""
    print(f"{'window (min)':>12} {'SLM (C)':>15} {'rate C/min':>10} {'tau_I min':>9} {'tau_I x rate (C)':>16}")
    for w in table:
        print(f"{w['start_min']:5.0f}-{w['end_min']:<6.0f} {w['slm_C'][0]:6.2f} -> {w['slm_C'][1]:5.2f} "
              f"{w['rate_C_per_min']:10.4f} {w['tau_I_min']:9.2f} {w['C_per_1e']:16.3f}")
    c = np.array([w["C_per_1e"] for w in table])
    print(f"tau_I x rate: mean {c.mean():.3f} C, spread {c.min():.3f} .. {c.max():.3f} C (rates "
          f"{table[0]['rate_C_per_min']:.4f} .. {table[-1]['rate_C_per_min']:.4f} C/min)")


def plot(curves: list[dict], m: dict, path: Path) -> Path:
    """The two-panel figure (plots.plot_drift_vs_slm_warming)."""
    label = lambda w: (f"{w['start_min']:.0f}-{w['end_min']:.0f} min, SLM {w['slm_C'][0]:.2f}-{w['slm_C'][1]:.2f} °C, "
                       f"{w['rate_C_per_min']:.3f} °C/min")
    title = ("Real sample drift follows the SLM warming: frame correlation by lag in 15 min windows of the 2 Dec "
             "14:08 run\nright: η after the single long map of the 2 Dec 14:45 rules run vs. the fastest-warming window")
    return plots.plot_drift_vs_slm_warming({label(w): (w["lags_s"], w["corr"]) for w in curves},
                                           (m["age_s"], m["eta"] / m["eta_peak"]), 60.0 * m["T_min"],
                                           (label(curves[0]), curves[0]["lags_s"], curves[0]["corr"]), path, title,
                                           SETTINGS["plot_dpi"])


def main() -> dict:
    """Load, print the table and the eta fit, save the plot."""
    data_dir = Path(REAL_WARM_OLD["data_dir"])
    run = load_drift(data_dir / REAL_WARM_OLD["drift_npz"])
    table = windows(run, SETTINGS["warming_table_window_min"], SETTINGS["warming_table_max_lag_min"])
    print_table(table)
    curves = windows(run, SETTINGS["warming_plot_window_min"], SETTINGS["warming_plot_max_lag_min"])
    m = single_map(data_dir)
    print(f"eta after the single map ({SETTINGS['warming_eta_run']}, map {m['map']}, {m['n']} photos over "
          f"{m['span_s'] / 60:.1f} min, SLM {m['slm_rate_C_per_min']:.4f} C/min): T {m['T_min']:.1f} ± {m['T_se_min']:.1f} "
          f"min, eta at the map time {m['eta_peak']:.1f}; tau_I of the first 15 min window {curves[0]['tau_I_min']:.2f} min "
          f"({curves[0]['rate_C_per_min']:.4f} C/min)")
    out = Path(SETTINGS["out_dir"])
    print(f"saved {plot(curves, m, out / 'drift_vs_slm_warming.png')}")
    return {"table": table, "curves": curves, "map": m}


def self_test() -> None:
    """Synthetic frames whose speckle decorrelates by exp(-dT / c_true) for an SLM warming dT that slows down:
    tau_I x rate must give c_true in every window and later windows must decay more slowly; the real files if present."""
    rng = np.random.default_rng(0)
    c_true = 0.45
    t_s = np.arange(360) * 10.0
    slm = 24.1 + 4.6 * (1 - np.exp(-t_s / 2400.0))        # C, warms fast first, then more slowly
    gauss = lambda: (rng.standard_normal((32, 32)) + 1j * rng.standard_normal((32, 32))) / np.sqrt(2)
    field, frames = gauss(), []
    for k in range(len(t_s)):
        frames.append(np.abs(field) ** 2)
        if k + 1 < len(t_s):
            # field corr exp(-dT / (2 c)) per step, so the intensity correlation is exp(-dT / c)
            rho = np.exp(-(slm[k + 1] - slm[k]) / (2 * c_true))
            field = rho * field + np.sqrt(1 - rho ** 2) * gauss()
    run = {"frames": np.array(frames), "t_s": t_s, "slm_C": slm}
    table = windows(run, SETTINGS["warming_table_window_min"], SETTINGS["warming_table_max_lag_min"])
    print_table(table)
    taus = [w["tau_I_min"] for w in table]
    assert all(abs(w["C_per_1e"] / c_true - 1) < 0.25 for w in table), "tau_I x rate does not give c_true"
    assert taus == sorted(taus), "later windows must decay more slowly"
    curves = windows(run, SETTINGS["warming_plot_window_min"], SETTINGS["warming_plot_max_lag_min"])
    assert len(curves) == 4 and len(curves[0]["corr"]) == 90
    data_dir = Path(REAL_WARM_OLD["data_dir"])
    with tempfile.TemporaryDirectory() as folder:
        if (data_dir / REAL_WARM_OLD["drift_npz"]).exists():
            real = load_drift(data_dir / REAL_WARM_OLD["drift_npz"])
            real_table = windows(real, SETTINGS["warming_table_window_min"], SETTINGS["warming_table_max_lag_min"])
            print("real run:")
            print_table(real_table)
            m = single_map(data_dir)
            print(f"real single map: T {m['T_min']:.1f} ± {m['T_se_min']:.1f} min")
            assert [w["tau_I_min"] for w in real_table] == sorted(w["tau_I_min"] for w in real_table)
            assert plot(windows(real, SETTINGS["warming_plot_window_min"], SETTINGS["warming_plot_max_lag_min"]), m,
                        Path(folder) / "drift_vs_slm_warming.png").exists()
        else:
            print("real files not found: synthetic checks only")
    print("self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main()
