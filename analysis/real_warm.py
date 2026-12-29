"""
real_warm.py - the real drift in the warmed-up SLM state (SLM about 28-29 C, laser on, box closed), data read only.

1. Agent runs (REAL_WARM_OLD agent_runs, steps.csv; one focus photo every 30 s). Map times: the first map is at
   t_s - map_age_s of the first row; a row whose action is measure_map took its photo BEFORE that loop's map, so the
   map is at t_s - map_age_s of the next row. Each photo belongs to the last map before it. Per map:
   log(eta) = log(eta_peak) - t / T by least squares over its photos (t = time since the map), with the standard error
   of T; overall: one common T with one eta_peak per map (pooled), and the median and quartiles of the per-map T.
   Sudden drops of eta: a photo-to-photo fall of the fit residual larger than jump_factor x its median |step|, inside
   one map; size = 1 - eta after / eta before, minus the fitted trend.
   Verify check (the first map check after each map) and post-map eta: the targets of the camera noise calibration.
   Lab time of one map and one check: least squares over the runs' summary.json (maps, checks, lab_time_on_maps_s).
2. 60 min drift run, last window_min minutes: correlation of every frame pair at lag k (all pairs in the window,
   averaged per lag), fit exp(-lag / tau_I) up to max_lag_min; frame-to-frame correlation dips (jumps).
3. Field constant: eta / eta_peak ~ |field corr|^2 and corr_I ~ |field corr|^2, so tau_field ~ 2 T and 2 tau_I.

Writes REAL_WARM_OLD out_dir/warm_numbers.json; prints the tables.

python -m analysis.real_warm            # the analysis
python -m analysis.real_warm --test     # self-test (synthetic steps and frames; real files too if present)
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis.real_drift_fit import fit_tau
from config import REAL_WARM_OLD as SETTINGS


def read_steps(path: Path) -> dict[str, np.ndarray]:
    """t_s, eta, last_check, map_age_s, slm_C (n,) and is_map (n,) bool (the row's loop measured a map)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    num = lambda r, k: float(r[k]) if r[k] else np.nan
    out = {k: np.array([num(r, k) for r in rows]) for k in ("t_s", "eta", "last_check", "map_age_s", "slm_C")}
    out["is_map"] = np.array(["measure_map" in r["action"] for r in rows])
    return out


def map_times(steps: dict[str, np.ndarray]) -> np.ndarray:
    """Times (s) of all maps (k,): the first before the first row, then one after each measure_map row."""
    t, age = steps["t_s"], steps["map_age_s"]
    after = np.nonzero(steps["is_map"][:-1])[0] + 1
    return np.concatenate([[t[0] - age[0]], t[after] - age[after]])


def fit_decay(t_s: np.ndarray, eta: np.ndarray) -> dict:
    """log eta = log eta_peak - t / T over (n,) photos; T and its standard error in min (NaN if eta does not fall)."""
    A = np.vstack([np.ones_like(t_s), t_s]).T
    coef = np.linalg.lstsq(A, np.log(eta), rcond=None)[0]
    res = np.log(eta) - A @ coef
    se_slope = np.sqrt(res @ res / (len(eta) - 2) * np.linalg.inv(A.T @ A)[1, 1])
    T = -1.0 / coef[1] / 60.0 if coef[1] < 0 else np.nan
    return {"eta_peak": float(np.exp(coef[0])), "T_min": float(T),
            "T_se_min": float(se_slope / coef[1] ** 2 / 60.0) if coef[1] < 0 else np.nan,
            "slope_per_min": float(coef[1] * 60.0), "slope_se_per_min": float(se_slope * 60.0),
            "residuals": res}


def per_map(steps: dict[str, np.ndarray], skip: list[int]) -> list[dict]:
    """One dict per map (index not in skip, with at least min_photos photos): time, photos, fit, verify check, jumps."""
    t_maps = map_times(steps)
    # Map k owns the rows after the k-th measure_map row up to and including the next one (its photo comes first).
    owner = np.concatenate([[0], np.cumsum(steps["is_map"])[:-1]])
    out = []
    for k, t_map in enumerate(t_maps):
        sel = owner == k
        if k in skip or sel.sum() < SETTINGS["min_photos"]:
            continue
        age, eta = steps["t_s"][sel] - t_map, steps["eta"][sel]
        fit = fit_decay(age, eta)
        checks = steps["last_check"][sel]
        # The check shown in the first rows after a map is the old one until this map's verify check is made.
        new = np.nonzero(np.isfinite(checks) & (steps["map_age_s"][sel] > 0))[0]
        verify = float(checks[new[0]]) if len(new) and k > 0 else None
        out.append({"map": k, "t_map_s": float(t_map), "n": int(sel.sum()), "span_s": float(age.max() - age.min()),
                    "age_s": age, "eta": eta, "verify_check": verify, "post_map_eta": float(eta[0]),
                    "slm_rate_C_per_min": float(np.polyfit(age / 60.0, steps["slm_C"][sel], 1)[0])
                    if np.isfinite(steps["slm_C"][sel]).all() else None,
                    **{key: v for key, v in fit.items() if key != "residuals"}, "residuals": fit["residuals"]})
    return out


def pooled_T(maps: list[dict]) -> dict:
    """One common decay T (min) over all maps, each map with its own eta_peak; T and its standard error."""
    n = sum(m["n"] for m in maps)
    A = np.zeros((n, len(maps) + 1))
    y = np.concatenate([np.log(m["eta"]) for m in maps])
    row = 0
    for j, m in enumerate(maps):
        A[row:row + m["n"], j] = 1.0
        A[row:row + m["n"], -1] = m["age_s"]
        row += m["n"]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    res = y - A @ coef
    se = np.sqrt(res @ res / (n - A.shape[1]) * np.linalg.inv(A.T @ A)[-1, -1])
    return {"T_min": float(-1.0 / coef[-1] / 60.0), "T_se_min": float(se / coef[-1] ** 2 / 60.0), "n_photos": n,
            "n_maps": len(maps)}


def jumps(maps: list[dict]) -> dict:
    """Sudden eta drops inside maps: residual steps below -jump_factor x the median |residual step| of all maps.
    Returns count, observed time (min), rate per min, sizes (1 - eta ratio beyond the trend)."""
    steps = [np.diff(m["residuals"]) for m in maps]
    limit = SETTINGS["jump_factor"] * np.median(np.abs(np.concatenate(steps)))
    sizes = [float(1.0 - np.exp(d)) for s in steps for d in s if d < -limit]
    minutes = sum(m["span_s"] for m in maps) / 60.0
    return {"n": len(sizes), "observed_min": minutes, "per_min": len(sizes) / minutes, "limit_log": float(limit),
            "sizes": sorted(sizes, reverse=True), "median_size": float(np.median(sizes)) if sizes else 0.0}


def field_tau(T_min: float, jump: dict) -> float:
    """Field tau (min) of the smooth drift from an eta decay T (min): eta / eta_peak ~ |field corr|^2 =
    exp(-2 t / tau_field) times exp(-jump_rad^2) per jump, so 2 / tau_field = 1 / T - rate x jump_rad^2."""
    return 2.0 / (1.0 / T_min - jump["per_min"] * jump_rad(jump["median_size"]) ** 2)


def jump_rad(size: float) -> float:
    """Phase std (rad) of a jump that lowers eta (~ |field corr|^2) by the share size: exp(-jump_rad^2) = 1 - size."""
    return float(np.sqrt(-np.log(1.0 - size)))


def lab_times(folders: list[Path]) -> dict:
    """Lab time (s) of one measure_map and one check_map: least squares of maps x a + checks x b = lab_time_on_maps_s."""
    rows = [json.loads((f / "summary.json").read_text()) for f in folders]
    A = np.array([[r["maps"], r["checks"]] for r in rows], dtype=float)
    a, b = np.linalg.lstsq(A, np.array([r["lab_time_on_maps_s"] for r in rows]), rcond=None)[0]
    return {"measure_map_s": float(a), "check_map_s": float(b)}


def lagged_correlation(frames: np.ndarray, t_s: np.ndarray, start_min: float, end_min: float | None = None,
                       max_lag_min: float | None = None) -> dict:
    """Frames (n, h, w) from start_min to end_min (None: the end): correlation per lag (all pairs), the tau_I fit (min)
    up to max_lag_min (None: REAL_WARM_OLD max_lag_min; at most the window), the frame-to-frame correlations, and the
    SLM-independent jump count (dips below 1 - jump_factor x median loss)."""
    sel = (t_s >= 60.0 * start_min) & (t_s < np.inf if end_min is None else t_s < 60.0 * end_min)
    F = frames[sel].reshape(sel.sum(), -1).astype(float)
    Z = (F - F.mean(1, keepdims=True)) / F.std(1, keepdims=True)
    C = Z @ Z.T / F.shape[1]
    dt = float(np.median(np.diff(t_s)))
    lag_min = SETTINGS["max_lag_min"] if max_lag_min is None else max_lag_min
    n_lag = min(int(round(60.0 * lag_min / dt)) + 1, int(sel.sum()))
    corr = np.array([np.mean(np.diag(C, k)) for k in range(n_lag)])
    lags = np.arange(n_lag) * dt
    neighbour = np.diag(C, 1)
    loss = 1.0 - neighbour
    return {"start_min": start_min, "n_frames": int(sel.sum()), "tau_I_min": fit_tau(lags, corr) / 60.0,
            "lags_s": lags, "corr": corr, "neighbour_median": float(np.median(neighbour)),
            "neighbour_min": float(neighbour.min()),
            "n_dips": int(np.sum(loss > SETTINGS["jump_factor"] * np.median(loss)))}


def drift_window(path: Path) -> list[dict]:
    """lagged_correlation() of the drift run for every REAL_WARM_OLD drift_windows_min start, with the SLM rate there."""
    saved = np.load(path)
    table = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
    out = []
    for start in SETTINGS["drift_windows_min"]:
        w = lagged_correlation(saved["frames"], table["t_s"], start)
        sel = table["t_s"] >= 60.0 * start
        w["slm_rate_C_per_min"] = float(np.polyfit(table["t_s"][sel] / 60.0, table["slm_C"][sel], 1)[0])
        w["slm_C"] = (float(table["slm_C"][sel][0]), float(table["slm_C"][sel][-1]))
        out.append(w)
    return out


def analyse(data_dir: Path) -> dict:
    """All step-1 numbers from the files under data_dir."""
    maps = {label: per_map(read_steps(data_dir / folder / "steps.csv"), SETTINGS["skip_maps"].get(label, []))
            for label, folder in SETTINGS["agent_runs"].items()}
    every = [m for ms in maps.values() for m in ms]
    T = np.array([m["T_min"] for m in every])
    ok = np.isfinite(T)
    windows = drift_window(data_dir / SETTINGS["drift_npz"])
    verify = [m["verify_check"] for m in every if m["verify_check"] is not None]
    pooled, jump = pooled_T(every), jumps(every)
    per_map_T = {"median_min": float(np.median(T[ok])), "q25_min": float(np.percentile(T[ok], 25)),
                 "q75_min": float(np.percentile(T[ok], 75)), "n_not_falling": int((~ok).sum())}
    return {"maps": maps, "pooled": pooled, "per_map_T": per_map_T, "jumps": jump, "windows": windows,
            "field": field(pooled, per_map_T, jump, windows),
            "lab_times": lab_times([data_dir / f for f in SETTINGS["agent_runs"].values()]),
            "verify_check_median": float(np.median(verify)),
            "post_map_eta_median": float(np.median([m["post_map_eta"] for m in every if m["map"] > 0])),
            "eta_peak_median": float(np.median([m["eta_peak"] for m in every if m["map"] > 0]))}


def field(pooled: dict, per_map_T: dict, jump: dict, windows: list[dict]) -> dict:
    """The field constants (min): best from the per-map median T (each map counts once; the pooled fit is dominated by
    the one 27 min map), range from the per-map quartiles, both without the jumps' share; the pooled and the drift-run
    values (tau_field = 2 tau_I) for comparison; the jump phase std (rad)."""
    return {"tau_field_best_min": field_tau(per_map_T["median_min"], jump),
            "tau_field_range_min": (field_tau(per_map_T["q25_min"], jump), field_tau(per_map_T["q75_min"], jump)),
            "tau_field_pooled_min": field_tau(pooled["T_min"], jump),
            "tau_field_drift_run_min": [2.0 * w["tau_I_min"] for w in windows],
            "jump_rad": jump_rad(jump["median_size"]), "jump_per_min": jump["per_min"]}


def print_tables(r: dict) -> None:
    """The per-map table, the overall T, the jumps, the drift windows and the lab times."""
    print(f"{'run':22} {'map':>3} {'at s':>6} {'n':>3} {'span s':>6} {'peak':>5} {'T min':>7} {'± se':>6} "
          f"{'verify':>6} {'SLM C/min':>9}")
    for label, maps in r["maps"].items():
        for m in maps:
            v = "-" if m["verify_check"] is None else f"{m['verify_check']:.3f}"
            print(f"{label:22} {m['map']:3d} {m['t_map_s']:6.0f} {m['n']:3d} {m['span_s']:6.0f} {m['eta_peak']:5.1f} "
                  f"{m['T_min']:7.1f} {m['T_se_min']:6.1f} {v:>6} {m['slm_rate_C_per_min']:9.4f}")
    p, q = r["pooled"], r["per_map_T"]
    print(f"\neta decay T: pooled {p['T_min']:.1f} ± {p['T_se_min']:.1f} min ({p['n_maps']} maps, {p['n_photos']} "
          f"photos); per map median {q['median_min']:.1f}, quartiles {q['q25_min']:.1f} .. {q['q75_min']:.1f} min "
          f"({q['n_not_falling']} maps without a fall)")
    j = r["jumps"]
    print(f"eta jumps: {j['n']} in {j['observed_min']:.0f} min ({j['per_min']:.3f} per min), sizes "
          f"{', '.join(f'{s:.3f}' for s in j['sizes'])} (median {j['median_size']:.3f})")
    for w in r["windows"]:
        print(f"drift run from {w['start_min']:g} min ({w['n_frames']} frames, SLM {w['slm_C'][0]:.2f} -> "
              f"{w['slm_C'][1]:.2f} C, {w['slm_rate_C_per_min']:.4f} C/min): tau_I {w['tau_I_min']:.2f} min, "
              f"frame-to-frame corr median {w['neighbour_median']:.4f}, min {w['neighbour_min']:.4f}, {w['n_dips']} dips")
    f = r["field"]
    print(f"field tau (2 / tau_field = 1 / T - jumps): best {f['tau_field_best_min']:.1f} min (per-map median), range "
          f"{f['tau_field_range_min'][0]:.1f} .. {f['tau_field_range_min'][1]:.1f} min (per-map quartiles), pooled "
          f"{f['tau_field_pooled_min']:.1f} min; drift run 2 tau_I {', '.join(f'{v:.1f}' for v in f['tau_field_drift_run_min'])} "
          f"min; jumps {f['jump_per_min']:.3f} per min of {f['jump_rad']:.3f} rad")
    lt = r["lab_times"]
    print(f"lab time: measure_map {lt['measure_map_s']:.1f} s, check_map {lt['check_map_s']:.2f} s; verify check median "
          f"{r['verify_check_median']:.3f}, first eta after a re-map median {r['post_map_eta_median']:.1f}, fitted "
          f"eta_peak of the re-maps median {r['eta_peak_median']:.1f}")


def to_json(r: dict) -> dict:
    """r without the arrays (per-map photos, residuals, lag curves)."""
    drop = {"age_s", "eta", "residuals", "lags_s", "corr"}
    clean = lambda d: {k: v for k, v in d.items() if k not in drop}
    return {**r, "maps": {label: [clean(m) for m in maps] for label, maps in r["maps"].items()},
            "windows": [clean(w) for w in r["windows"]]}


def main() -> dict:
    """Analyse, print, write warm_numbers.json."""
    r = analyse(Path(SETTINGS["data_dir"]))
    print_tables(r)
    out = Path(SETTINGS["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "warm_numbers.json").write_text(json.dumps(to_json(r), indent=2))
    print(f"saved {out / 'warm_numbers.json'}")
    return r


def self_test() -> None:
    """Known decay and jump recovered from synthetic steps; lagged tau from synthetic frames; real files if present."""
    rng = np.random.default_rng(0)
    T_true = 20.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "steps.csv"
        t = np.arange(1, 61) * 30.0
        maps_at = [-5.0, 600.5, 1200.5]               # a re-map comes 0.5 s after that step's photo
        rows, is_map = [], False
        for i, ti in enumerate(t):
            t_map = max(m for m in maps_at if m < ti)
            eta = 42.0 * np.exp(-(ti - t_map) / (60.0 * T_true)) * (1 + 0.005 * rng.standard_normal())
            if 900.0 < ti < 1200.0:
                eta *= 0.85                              # one sudden drop at 930 s that lasts to the next map
            next_map = any(ti < m < ti + 30.0 for m in maps_at)
            # The status (map age) is read 1 s after the photo, after the loop and its map, if any
            age = ti + 1.0 - max(m for m in maps_at if m < ti + 1.0)
            rows.append({"t_s": ti, "eta": eta, "last_check": 0.9, "map_age_s": age, "slm_C": 28.0,
                         "action": "schedule: measure_map" if next_map else "-"})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        steps = read_steps(path)
        found = map_times(steps)
        print(f"synthetic steps: maps at {np.round(found, 1)} s (true {maps_at})")
        assert np.allclose(found, maps_at, atol=1.5)
        maps = per_map(steps, [])
        p = pooled_T([m for m in maps if m["map"] != 1])
        print(f"synthetic steps: pooled T {p['T_min']:.1f} ± {p['T_se_min']:.1f} min (true {T_true:g})")
        assert abs(p["T_min"] / T_true - 1) < 0.1
        j = jumps(maps)
        print(f"synthetic steps: {j['n']} jump(s), sizes {[round(s, 3) for s in j['sizes']]} (true one of 0.15 "
              f"at 930 s; the drop at 1200 s is a new map)")
        assert j["n"] == 1 and abs(j["sizes"][0] - 0.15) < 0.03

        # Frames with a known field tau: AR(1) speckle field; the lagged intensity correlation gives tau_field / 2.
        tau_f, dt = 1200.0, 10.0
        rho = np.exp(-dt / tau_f)
        gauss = lambda: (rng.standard_normal((48, 48)) + 1j * rng.standard_normal((48, 48))) / np.sqrt(2)
        field, frames = gauss(), []
        for _ in range(240):
            frames.append(np.abs(field) ** 2)
            field = rho * field + np.sqrt(1 - rho ** 2) * gauss()
        lag = lagged_correlation(np.array(frames), np.arange(240) * dt, 0.0)
        print(f"synthetic frames: tau_field {tau_f / 60:g} min -> lagged tau_I {lag['tau_I_min']:.2f} min, ratio "
              f"{tau_f / 60 / lag['tau_I_min']:.3f} (theory 2), {lag['n_dips']} dips")
        assert abs(tau_f / 60 / lag["tau_I_min"] / 2 - 1) < 0.2

    data = Path(SETTINGS["data_dir"])
    if all((data / f / "steps.csv").exists() for f in SETTINGS["agent_runs"].values()) and (data / SETTINGS["drift_npz"]).exists():
        r = analyse(data)
        print_tables(r)
        assert r["pooled"]["n_maps"] >= 10 and 0 < r["pooled"]["T_min"] < 1e3
        assert "findings" not in to_json(r)
    else:
        print("real files not found: synthetic checks only")
    print("self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main()
