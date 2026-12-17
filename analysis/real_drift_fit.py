"""
real_drift_fit.py - how fast the real sample drifts, and which simulated time drift gives the same measurement.

Real: the four stability runs (REAL_DRIFT runs; one fixed SLM image every 10 s). The correlation is the Pearson
correlation of the raw pixels of each frame with the first frame (analysis.drift_runs.load_run). Per run and pooled
(all t > 0 points of all runs): least-squares fit corr(t) = exp(-t / tau_I), the time to fall below 0.5, the
correlation at 5 and 10 min; noise (first noise_window_min of each run): the std of the residual to a centred moving
average, the correlation of the first frame after the reference (1 - it = the frame-to-frame noise floor), and sudden
drops (a frame-to-frame fall larger than drop_factor x the median |step|; the first step, from the reference's
self-correlation 1, is not counted).

Simulated: the MAIN lab (FakeLab with its noise settings) and lab.TemperatureSample at the fixed temperature T_ref_C
with time drift tau_field, one fixed pattern every 10 s, the same Pearson correlation of the M camera points to the first
photo. The camera measures INTENSITY, the model's tau is a FIELD constant (E[exp(i dphi)] = exp(-dt / tau_field)); for
developed speckle corr_I ~ |corr_field|^2 = exp(-2 dt / tau_field). The ratio tau_field / tau_I is measured here with
and without the lab noise, and tau_field is matched (bisection, fixed seeds) so that the simulated pooled tau_I equals
the real pooled tau_I.

Writes REAL_DRIFT out_dir/numbers.json and plot_dir/correlation_real_vs_sim.png (the cold-start comparison). Never changes the data or any setting.

python -m analysis.real_drift_fit           # analysis on the real files
python -m analysis.real_drift_fit --test    # self-test (real files if present, else synthetic frames)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import plots
from analysis.drift_runs import load_run
from config import DRIFT_TEST, MAIN, OPTICS, REAL_DRIFT as SETTINGS
from optics_simulation import lab

NOISE_KEYS = ["noise_level", "bit_depth", "full_scale", "phase_error", "flicker"]


def fit_tau(t_s: np.ndarray, corr: np.ndarray) -> float:
    """Least-squares tau (s) of corr = exp(-t / tau) over the points t > 0; t_s, corr (n,)."""
    m = t_s > 0
    t, c = t_s[m], corr[m]
    sse = lambda log_tau: float(np.sum((c - np.exp(-t / np.exp(log_tau))) ** 2))
    grid = np.linspace(np.log(1.0), np.log(1e8), 2000)
    k = int(np.argmin([sse(x) for x in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    g = (np.sqrt(5) - 1) / 2                    # golden section between the grid neighbours of the best point
    while hi - lo > 1e-9:
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        lo, hi = (lo, b) if sse(a) < sse(b) else (a, hi)
    return float(np.exp((lo + hi) / 2))


def time_below(t_s: np.ndarray, corr: np.ndarray, level: float) -> float | None:
    """First time (s) the correlation (n,) is below level; None if never."""
    below = np.nonzero(corr < level)[0]
    return float(t_s[below[0]]) if len(below) else None


def corr_at(t_s: np.ndarray, corr: np.ndarray, t: float) -> float | None:
    """Measured correlation at time t (s), linear between frames; None past the end of the run."""
    return float(np.interp(t, t_s, corr)) if t <= t_s[-1] else None


def noise(t_s: np.ndarray, corr: np.ndarray) -> dict:
    """Noise of one correlation curve (n,) over its first noise_window_min (the window every run has; later the
    60 min run sits at zero with steps ~10x smaller, which would set the drop limit below the plain decay steps):
    residual std to the centred moving average, first-step correlation, and the sudden drops (count, sizes) among
    the frame-to-frame steps after the first. n_drops_whole_run: the same drop rule over the whole run."""
    w = SETTINGS["smooth_frames"]
    kernel = np.ones(w)
    c = corr[t_s <= 60.0 * SETTINGS["noise_window_min"]]
    # Centred moving average; at the ends the window is shorter (divide by the number of frames really used).
    smooth = np.convolve(c, kernel, "same") / np.convolve(np.ones(len(c)), kernel, "same")
    drops_of = lambda steps: -steps[steps < -SETTINGS["drop_factor"] * np.median(np.abs(steps))]
    steps = np.diff(c)[1:]
    drops = drops_of(steps)
    return {"residual_std": float(np.std(c[1:] - smooth[1:])), "first_step_corr": float(corr[1]),
            "median_abs_step": float(np.median(np.abs(steps))),
            "drop_limit": float(SETTINGS["drop_factor"] * np.median(np.abs(steps))),
            "n_drops": int(len(drops)), "drop_sizes": [round(float(d), 4) for d in np.sort(drops)[::-1]],
            "max_drop": float(drops.max()) if len(drops) else 0.0,
            "n_drops_whole_run": int(len(drops_of(np.diff(corr)[1:])))}


def describe(t_s: np.ndarray, corr: np.ndarray, one_curve: bool = True) -> dict:
    """Fit and the numbers of one curve, or (one_curve False) of the pooled points of several runs, which are no
    single curve: then only the fit values, the measured ones None. t_s, corr (n,), t in s from the first frame."""
    tau = fit_tau(t_s, corr)
    t_cross = time_below(t_s, corr, SETTINGS["level"]) if one_curve else None
    out = {"tau_I_min": tau / 60.0, "fit_time_below_level_min": tau * np.log(1.0 / SETTINGS["level"]) / 60.0,
           "time_below_level_min": None if t_cross is None else t_cross / 60.0,
           "duration_min": float(t_s.max()) / 60.0, "n_frames": int(len(t_s))}
    for t_min in SETTINGS["at_min"]:
        out[f"fit_corr_at_{t_min:g}_min"] = float(np.exp(-60.0 * t_min / tau))
        out[f"corr_at_{t_min:g}_min"] = corr_at(t_s, corr, 60.0 * t_min) if one_curve else None
    return out


def load_runs(data_dir: Path) -> dict[str, dict]:
    """label -> load_run() dict with t_s shifted to start at 0; only the REAL_DRIFT runs whose file exists."""
    runs = {}
    for label, name in SETTINGS["runs"].items():
        if (data_dir / name).exists():
            run = load_run(data_dir / name)
            runs[label] = {**run, "t_s": run["t_s"] - run["t_s"][0]}
    return runs


def analyse_real(runs: dict[str, dict]) -> dict:
    """Per run and pooled fit numbers, and per run noise numbers."""
    per_run = {label: {**describe(r["t_s"], r["corr"]), "noise": noise(r["t_s"], r["corr"])} for label, r in runs.items()}
    t_all = np.concatenate([r["t_s"] for r in runs.values()])
    c_all = np.concatenate([r["corr"] for r in runs.values()])
    pooled = describe(t_all, c_all, one_curve=False)
    pooled["n_runs"] = len(runs)
    return {"runs": per_run, "pooled": pooled}


def simulate(tau_field_min: float, seed: int, with_noise: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """The drift measurement in the simulated lab at the fixed temperature T_ref_C: one fixed pattern every sim_dt_s
    for sim_duration_min. Returns t_s (n,) and the Pearson correlation (n,) of the M camera points to the first photo."""
    N, M = MAIN["N"], MAIN["M"]
    fake = lab.FakeLab(N, M, seed=MAIN["seed"] + seed, **({k: MAIN[k] for k in NOISE_KEYS} if with_noise else {}))
    sample = lab.TemperatureSample(fake.X_true.copy(), OPTICS["T_ref_C"], DRIFT_TEST["T_c"], OPTICS["T_step_C"],
                                   DRIFT_TEST["y_seed"] + seed, 60.0 * tau_field_min, OPTICS["time_drift_step_s"])
    E_in = lab.make_slm_patterns(1, N, np.random.default_rng(MAIN["test_seed"] + seed))      # (1, N)
    t_s = np.arange(0.0, 60.0 * SETTINGS["sim_duration_min"] + 1e-9, SETTINGS["sim_dt_s"])
    photos = np.empty((len(t_s), M))
    for k, t in enumerate(t_s):
        fake.X_true = sample.at(OPTICS["T_ref_C"], t)
        photos[k] = fake.measure(E_in)[0]
    corr = np.array([np.corrcoef(photos[0], p)[0, 1] for p in photos])
    return t_s, corr


def simulate_seeds(tau_field_min: float, with_noise: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """simulate() for every sim seed: t_s (n,), corr (n_seeds, n) and the pooled tau_I (min) of all seeds' points."""
    curves = [simulate(tau_field_min, seed, with_noise) for seed in SETTINGS["sim_seeds"]]
    t_s = curves[0][0]
    corr = np.array([c for _, c in curves])
    tau_I = fit_tau(np.tile(t_s, len(corr)), corr.ravel()) / 60.0
    return t_s, corr, tau_I


def match_tau_field(tau_I_target_min: float) -> float:
    """Field tau (min) whose simulated pooled intensity tau_I (with the lab noise) equals tau_I_target_min; bisection
    on log tau_field between tau_I and 6 tau_I (fixed seeds, so the simulated tau_I grows smoothly with tau_field)."""
    lo, hi = np.log(tau_I_target_min), np.log(6.0 * tau_I_target_min)
    while hi - lo > SETTINGS["match_rel_tol"]:
        mid = (lo + hi) / 2
        if simulate_seeds(float(np.exp(mid)))[2] < tau_I_target_min:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def simulated_numbers(tau_field_min: float) -> tuple[dict, dict]:
    """Simulated curves and numbers at tau_field_min, with and without the lab noise.
    Returns (numbers for the json, curves: t_s (n,), corr / corr_clean (n_seeds, n))."""
    t_s, corr, tau_I = simulate_seeds(tau_field_min)
    _, clean, tau_I_clean = simulate_seeds(tau_field_min, with_noise=False)
    numbers = {"tau_field_min": tau_field_min, "tau_I_min": tau_I, "ratio_field_over_I": tau_field_min / tau_I,
               "tau_I_noise_free_min": tau_I_clean, "ratio_noise_free": tau_field_min / tau_I_clean,
               "first_step_corr_mean": float(corr[:, 1].mean()),
               "first_step_corr_noise_free_mean": float(clean[:, 1].mean()),
               "residual_std_mean": float(np.mean([noise(t_s, c)["residual_std"] for c in corr])),
               "n_drops_mean": float(np.mean([noise(t_s, c)["n_drops"] for c in corr])),
               "lab_noise": {k: MAIN[k] for k in NOISE_KEYS}, "N": MAIN["N"], "M": MAIN["M"],
               "seeds": SETTINGS["sim_seeds"], "dt_s": SETTINGS["sim_dt_s"], "duration_min": SETTINGS["sim_duration_min"]}
    return numbers, {"t_s": t_s, "corr": corr, "corr_clean": clean}


def print_table(real: dict, sim: dict) -> None:
    """The real per-run and pooled numbers, the noise numbers and the matching field tau."""
    lvl = SETTINGS["level"]
    fmt = lambda v, f=".3f": "-" if v is None else f"{v:{f}}"
    print(f"{'run':26} {'frames':>6} {'min':>5} {'tau_I':>7} {f'<{lvl:g} at':>8} {'fit':>6} "
          f"{'c(5)':>6} {'fit':>6} {'c(10)':>6} {'fit':>6}")
    for label, r in {**real["runs"], "pooled": real["pooled"]}.items():
        print(f"{label:26} {r['n_frames']:6d} {r['duration_min']:5.1f} {r['tau_I_min']:7.2f} "
              f"{fmt(r['time_below_level_min'], '.2f'):>8} {r['fit_time_below_level_min']:6.2f} "
              f"{fmt(r['corr_at_5_min']):>6} {r['fit_corr_at_5_min']:6.3f} "
              f"{fmt(r['corr_at_10_min']):>6} {r['fit_corr_at_10_min']:6.3f}")
    print("(tau_I and times in min; c(5), c(10): measured correlation at 5 and 10 min, '-' past the run's end; "
          "fit: from exp(-t / tau_I))\n")
    print(f"noise over the first {SETTINGS['noise_window_min']:g} min of each run")
    print(f"{'noise':26} {'resid std':>9} {'corr[1]':>8} {'med |step|':>10} {'drop >':>7} {'drops':>5}  sizes")
    for label, r in real["runs"].items():
        n = r["noise"]
        print(f"{label:26} {n['residual_std']:9.4f} {n['first_step_corr']:8.4f} {n['median_abs_step']:10.4f} "
              f"{n['drop_limit']:7.4f} {n['n_drops']:5d}  {', '.join(f'{d:.3f}' for d in n['drop_sizes'])}"
              f"  (whole run: {n['n_drops_whole_run']})")
    print(f"{'simulated, matching tau':26} {sim['residual_std_mean']:9.4f} {sim['first_step_corr_mean']:8.4f} "
          f"{'':>10} {'':>7} {sim['n_drops_mean']:5.1f}  (mean of {len(sim['seeds'])} seeds)")
    print(f"\ntau_I (real, pooled)        {real['pooled']['tau_I_min']:.2f} min")
    print(f"tau_field (matching)        {sim['tau_field_min']:.2f} min  (simulated tau_I with the lab noise "
          f"{sim['tau_I_min']:.2f} min)")
    print(f"ratio tau_field / tau_I     {sim['ratio_field_over_I']:.3f} with the lab noise, "
          f"{sim['ratio_noise_free']:.3f} without (tau_I {sim['tau_I_noise_free_min']:.2f} min); speckle theory 2")


def plot(runs: dict[str, dict], real: dict, curves: dict, sim: dict, path: Path) -> Path:
    """The comparison figure (see plots.plot_drift_real_vs_sim)."""
    seeds = SETTINGS["sim_seeds"]
    title = (f"Real drift runs (27 Nov, 2 Dec) vs. simulated time drift: correlation to the first frame\n"
             f"pooled fit τ_I = {real['pooled']['tau_I_min']:.1f} min; simulation τ_field = {sim['tau_field_min']:.1f} "
             f"min, seeds {seeds[0]}-{seeds[-1]}")
    return plots.plot_drift_real_vs_sim(
        {label: (r["t_s"], r["corr"]) for label, r in runs.items()}, 60.0 * real["pooled"]["tau_I_min"],
        curves["t_s"], curves["corr"], curves["corr_clean"], SETTINGS["plot_zoom_min"], path, title,
        SETTINGS["plot_dpi"])


def main() -> dict:
    """Analyse the real runs, match the simulation, print the table, write numbers.json and the figure."""
    runs = load_runs(Path(SETTINGS["data_dir"]))
    real = analyse_real(runs)
    sim, curves = simulated_numbers(match_tau_field(real["pooled"]["tau_I_min"]))
    print_table(real, sim)
    out = Path(SETTINGS["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    numbers = {"real": real, "simulated_match": sim,
               "settings": {k: SETTINGS[k] for k in ["data_dir", "runs", "level", "smooth_frames", "drop_factor",
                                                  "noise_window_min"]}}
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print(f"\nsaved {out / 'numbers.json'}")
    plot_dir = Path(SETTINGS["plot_dir"])
    plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"saved {plot(runs, real, curves, sim, plot_dir / 'correlation_real_vs_sim.png')}")
    return numbers


def synthetic_runs(folder: Path, tau_field_s: float, seed: int) -> Path:
    """Write one synthetic stability run (60 frames of 96 x 96 speckle, every 10 s) to folder/<first run's name>:
    complex Gaussian field, AR(1) in time with field correlation exp(-dt / tau_field_s), camera = |field|^2 plus 1 %
    noise. Returns the file path."""
    rng = np.random.default_rng(seed)
    t_s = np.arange(60) * 10.0
    rho = np.exp(-10.0 / tau_field_s)
    gauss = lambda: (rng.standard_normal((96, 96)) + 1j * rng.standard_normal((96, 96))) / np.sqrt(2)
    field, frames = gauss(), []
    for _ in t_s:
        frames.append(np.abs(field) ** 2 + 0.01 * rng.standard_normal((96, 96)))
        field = rho * field + np.sqrt(1 - rho ** 2) * gauss()
    path = folder / next(iter(SETTINGS["runs"].values()))
    np.savez(path, frames=np.array(frames, dtype=np.float32), t_s=t_s, slm_temp=np.full(len(t_s), 25.0))
    return path


def self_test() -> None:
    """Fit on synthetic curves and frames, the real runs if present (no files written), the intensity / field ratio."""
    rng = np.random.default_rng(0)
    t = np.arange(0.0, 3600.0, 10.0)
    tau_fit = fit_tau(t, np.exp(-t / 420.0) + 0.005 * rng.standard_normal(len(t)))
    print(f"synthetic curve: tau 420 s, fitted {tau_fit:.1f} s")
    assert abs(tau_fit / 420.0 - 1) < 0.02

    with tempfile.TemporaryDirectory() as folder:
        synthetic_runs(Path(folder), 600.0, seed=1)
        synth = analyse_real(load_runs(Path(folder)))
        tau_I = 60.0 * synth["pooled"]["tau_I_min"]
        print(f"synthetic speckle frames: tau_field 600 s, intensity tau_I {tau_I:.1f} s, ratio {600.0 / tau_I:.3f}")
        assert abs(600.0 / tau_I / 2 - 1) < 0.2

        runs = load_runs(Path(SETTINGS["data_dir"]))
        print(f"real files present: {len(runs)} of {len(SETTINGS['runs'])}")
        if not runs:
            runs = load_runs(Path(folder))
            print("using the synthetic frames instead")
        real = analyse_real(runs)
        for label, r in real["runs"].items():
            print(f"  {label}: tau_I {r['tau_I_min']:.2f} min, {r['noise']['n_drops']} drops")
        print(f"  pooled tau_I {real['pooled']['tau_I_min']:.2f} min")
        assert all(np.isfinite(r["tau_I_min"]) and r["tau_I_min"] > 0 for r in real["runs"].values())

        tau_f = SETTINGS["sim_tau_field_min"]
        sim, curves = simulated_numbers(tau_f)
        print(f"simulation, tau_field {tau_f:g} min, {len(sim['seeds'])} seeds: tau_I {sim['tau_I_noise_free_min']:.2f} "
              f"min without lab noise, ratio {sim['ratio_noise_free']:.3f}; with the lab noise tau_I "
              f"{sim['tau_I_min']:.2f} min, ratio {sim['ratio_field_over_I']:.3f} (first-step correlation "
              f"{sim['first_step_corr_mean']:.3f})")
        assert abs(sim["ratio_noise_free"] / 2 - 1) < 0.2
        path = plot(runs, real, curves, sim, Path(folder) / "correlation_real_vs_sim.png")
        assert path.exists()
        assert "findings" not in {"real": real, "simulated_match": sim}
    print("self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main()
