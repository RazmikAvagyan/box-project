"""
map_quality.py - what limits the focus enhancement eta of the real maps (offline, from saved maps only).

The maps of 2026-11-27 (results/real_box/maps/, single 0-degree camera pixels as outputs, grids 4, 8 and 16) reached
check_map 0.82 / 0.84 / 0.78 and eta 4.4 / 5.0 / 6.9 at point 27, against about pi/4 N = 13 / 50 / 200 for phase-only
focusing. For each map this script uses only its saved patterns E_in (L x N) and outputs I (L x M):
  1. holdout: GGS on 50 % and 75 % of the patterns, prediction correlation on the rest (does more data help?);
  2. constant light: the same with an extra input column of ones (light the SLM does not control, e.g. zero order or the
     gaps), and that term's share of the output power;
  3. predicted eta: from the map alone, the eta its focus pattern promises at every output (RealLab's focus_pattern and
     background definition), with and without the uncontrolled light, vs the measured eta at point 27;
  4. phase scale: refit with the gray -> phase mapping scaled by 0.8 .. 1.2 (are 256 gray levels 2 pi at our laser?);
  5. per output: the holdout correlation of each output vs its mean intensity, and the share of saturated outputs;
and the saturation limit of the measured eta: 255 / mean output (a focus pixel cannot read more than 255 counts).
GGS (ggs.recover) and the checks (metrics) are the simulation's. Prints a table per grid and saves
results/real_box/maps/analysis/01_map_quality.png.

python -m analysis.map_quality
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agents.core.lab_api import SETTINGS as SIM
from analysis import plots
from config import HARDWARE, OPTICS
from optics_simulation import ggs, metrics
from optics_simulation import lab as optics

MAPS = {4: "2026-11-27_12-40-26.npz", 8: "2026-11-27_12-40-43.npz", 16: "2026-11-27_12-41-58.npz"}
MEASURED = {4: (0.817, 4.42), 8: (0.844, 5.03), 16: (0.784, 6.85)}     # check_map and eta at point 27 on the lab PC
POINT = 27
SCALES = np.round(np.arange(0.80, 1.201, 0.05), 2)
LEVELS = HARDWARE["slm_phase_levels"]


def fit(E: np.ndarray, I: np.ndarray, seed: int = 1) -> np.ndarray:
    """X (N x M) by GGS from patterns E (L x N) and intensities I (L x M), with the simulation's settings."""
    X, _ = ggs.recover(E, optics.amplitude(I), np.random.default_rng(seed), max_iter=SIM["max_iter"], tol=SIM["tol"],
                       n_restarts=SIM["n_restarts"], restart_threshold=SIM["restart_threshold"])
    return X


def holdout(E: np.ndarray, I: np.ndarray, share: float, rng: np.random.Generator, constant: bool = False):
    """Fit on `share` of the patterns, test on the rest: (correlation, X, test rows, per-output correlations (M,))."""
    order = rng.permutation(len(E))
    n_fit = int(round(share * len(E)))
    train, test = order[:n_fit], order[n_fit:]
    E_used = np.column_stack([E, np.ones(len(E))]) if constant else E
    X = fit(E_used[train], I[train])
    I_pred = np.abs(E_used[test] @ X) ** 2                                  # (L_test x M)
    per_output = np.array([metrics.pearson(I_pred[:, m], I[test, m]) for m in range(I.shape[1])])
    return metrics.prediction_correlation(E_used[test], X, I[test]), X, test, per_output


def predicted_eta(X: np.ndarray, N: int, rng: np.random.Generator, constant: bool = False) -> np.ndarray:
    """The eta (M,) the map promises at each output: focus_pattern on the SLM inputs (the constant input, if any,
    stays 1), divided by the mean output over focus_n_background random patterns (as RealLab.focus)."""
    extra = lambda E: np.column_stack([E, np.ones(len(E))]) if constant else E
    random = optics.make_slm_patterns(OPTICS["focus_n_background"], N, rng, quantize=True, levels=LEVELS)
    background = (np.abs(extra(random) @ X) ** 2).mean()
    eta = np.empty(X.shape[1])
    for m in range(X.shape[1]):
        E_f = metrics.focus_pattern(X[:N], m, quantize=True, levels=LEVELS)
        eta[m] = (np.abs(extra(E_f) @ X) ** 2)[0, m] / background
    return eta


def rescaled(E: np.ndarray, scale: float) -> np.ndarray:
    """The patterns with the gray -> phase mapping scaled: phase = scale * 2 pi g / LEVELS."""
    gray = optics.phase_to_gray(np.angle(E), LEVELS)
    return np.exp(1j * scale * optics.gray_to_phase(gray, LEVELS))


def analyse(grid: int, path: Path) -> dict:
    """All five checks for one map file; returns the numbers for the table and the plot."""
    saved = np.load(path)
    E, I, N = saved["E_in"], saved["I"].astype(float), int(saved["N"])
    rng = np.random.default_rng(0)
    r = {"grid": grid, "N": N, "L": len(E), "saturated_outputs_pct": 100 * float(np.mean(I >= 255)),
         "dark_outputs_pct": 100 * float(np.mean(I <= 5))}
    for share in (0.5, 0.75):
        r[f"check_{share}"], X, test, per_output = holdout(E, I, share, np.random.default_rng(10))
        if share == 0.75:
            r["per_output"], r["mean_I"] = per_output, I.mean(axis=0)
    r["check_const"], X_c, _, _ = holdout(E, I, 0.75, np.random.default_rng(10), constant=True)
    power = np.abs(X_c) ** 2
    r["const_share_pct"] = 100 * float(power[N].sum() / power.sum())
    X_full = saved["X_est"]
    r["eta_pred"] = predicted_eta(X_full, N, rng)
    r["eta_pred_const"] = predicted_eta(fit(np.column_stack([E, np.ones(len(E))]), I), N, rng, constant=True)
    r["eta_theory"] = metrics.theoretical_enhancement(N)
    r["check_meas"], r["eta_meas"] = MEASURED[grid]
    r["eta_saturation"] = 255.0 / I.mean()              # the most an 8-bit focus pixel can show over the mean output
    r["scale_checks"] = np.array([holdout(rescaled(E, s), I, 0.75, np.random.default_rng(10))[0] for s in SCALES])
    low = r["mean_I"] < np.median(r["mean_I"])
    r["per_output_low"], r["per_output_high"] = float(np.median(per_output[low])), float(np.median(per_output[~low]))
    r["corr_quality_vs_intensity"] = metrics.pearson(np.log(r["mean_I"]), r["per_output"])
    return r


def main() -> Path:
    """Analyse the three maps, print the tables, save the figure."""
    folder = Path(HARDWARE["maps_dir"])
    results = {grid: analyse(grid, folder / name) for grid, name in MAPS.items()}
    for grid, r in results.items():
        best = SCALES[int(np.argmax(r["scale_checks"]))]
        print(f"\ngrid {grid} x {grid} (N {r['N']}, L {r['L']}; {MAPS[grid]})")
        print(f"  holdout check: fit on 50 % {r['check_0.5']:.3f}, on 75 % {r['check_0.75']:.3f} "
              f"(measured check_map {r['check_meas']:.3f})")
        print(f"  constant light: check {r['check_const']:.3f} with the extra term (without {r['check_0.75']:.3f}); "
              f"its share of the output power {r['const_share_pct']:.1f} %")
        print(f"  eta: theory {r['eta_theory']:.1f}; the map promises median {np.median(r['eta_pred']):.1f} "
              f"(at point {POINT}: {r['eta_pred'][POINT]:.1f}); with the uncontrolled light median "
              f"{np.median(r['eta_pred_const']):.1f} (point {POINT}: {r['eta_pred_const'][POINT]:.1f}); measured "
              f"{r['eta_meas']:.2f}; saturation limit 255 / mean output {r['eta_saturation']:.2f}")
        print("  phase scale: " + ", ".join(f"{s:.2f}: {c:.3f}" for s, c in zip(SCALES, r["scale_checks"]))
              + f"  (best {best:.2f})")
        print(f"  per output: holdout correlation median {np.median(r['per_output']):.3f} (quartiles "
              f"{np.percentile(r['per_output'], 25):.3f} .. {np.percentile(r['per_output'], 75):.3f}); dimmer half "
              f"{r['per_output_low']:.3f}, brighter half {r['per_output_high']:.3f}; corr(log mean I, quality) "
              f"{r['corr_quality_vs_intensity']:.2f}; outputs at 255: {r['saturated_outputs_pct']:.1f} %, "
              f"at <= 5: {r['dark_outputs_pct']:.1f} %")
    out = folder / "analysis" / "01_map_quality.png"
    path = plots.plot_map_quality(results, SCALES, POINT, out,
                                  "Real maps of 2026-11-27 (single 0° pixels, M 64): holdout check, phase scale, "
                                  "predicted vs measured eta,\nand per-output quality")
    print(f"\nsaved {path}")
    return path


if __name__ == "__main__":
    main()
