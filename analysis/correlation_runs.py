"""
correlation_runs.py - the three correlation runs of 2026-12-25: box closed, half open and open (data read only).

The saved "corr" compares every photo with the first one only, so it depends on that photo. Here, per run:
1. correlation against the time lag, averaged over all photo pairs (whole run, and without the first skip_s), with the
   spread over the start photos (share between the two percentiles);
2. the times to fall below the levels, a simple exponential A exp(-t / tau) and a stretched one A exp(-(t / tau)^beta)
   (A: what is already lost from one photo to the next); uncertainty from n_blocks separate time blocks after skip_s;
3. photos next to each other (10 s): fast changes, against the slow drift;
4. sideways shift of the picture inside one polarization channel, and the correlation after correcting it;
5. brightness and pixels at 255, and the main numbers without the bright pixels;
6. correlation loss against SLM change and time, and the runs compared at the same SLM change and lag;
7. the dip at the start of the closed run.
The 89 min warm-up is only an extra check of 6. One run per box position: see the limits in summary.md.

Writes CORRELATION_RUNS out_dir: numbers.json, summary.md and three plots.

python -m analysis.correlation_runs
python -m analysis.correlation_runs --test   # made-up photos with a known decay, shift and bad first photo
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from analysis import plots
from analysis.drift_vs_slm_warming import windows
from config import CORRELATION_RUNS as SETTINGS
from real_lab.hardware import MOSAIC, channel


def load_run(path: Path) -> dict[str, np.ndarray]:
    """One run: frames (n, 96, 96) and every table column (n,) by its name."""
    with np.load(path) as saved:
        table = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
        return {"frames": saved["frames"].astype(float), **table}


def correlations(frames: np.ndarray, pixels: np.ndarray | None = None) -> np.ndarray:
    """Pearson correlation (n, n) of every photo pair of frames (n, h, w); pixels (h, w) bool: only these."""
    flat = frames.reshape(len(frames), -1) if pixels is None else frames[:, pixels]
    return np.corrcoef(flat)


def lag_curve(C: np.ndarray, dt: float, min_pairs: int = SETTINGS["min_pairs"]) -> dict[str, np.ndarray]:
    """Mean and spread percentiles over all pairs of C (n, n) at each lag that has min_pairs pairs."""
    n_lag = max(len(C) - min_pairs + 1, 1)
    pairs = [np.diag(C, k) for k in range(n_lag)]
    low, high = np.array([np.percentile(p, SETTINGS["spread_pct"]) for p in pairs]).T
    return {"lags_s": np.arange(n_lag) * dt, "corr": np.array([p.mean() for p in pairs]), "low": low, "high": high,
            "n_pairs": np.array([len(p) for p in pairs])}


def crossing(lags_s: np.ndarray, corr: np.ndarray, level: float) -> float | None:
    """The lag (s, straight line between the points) where corr first falls below level; None: not reached."""
    below = np.flatnonzero(corr < level)
    if not len(below):
        return None
    k = below[0]
    return float(lags_s[k - 1] + (corr[k - 1] - level) / (corr[k - 1] - corr[k]) * (lags_s[k] - lags_s[k - 1]))


def fit_decay(lags_s: np.ndarray, corr: np.ndarray, max_lag_s: float, betas: np.ndarray) -> dict:
    """Least squares A exp(-(lag / tau)^beta) over 0 < lag <= max_lag_s, beta from betas, tau on a fine log grid."""
    use = (lags_s > 0) & (lags_s <= max_lag_s)
    x, y, best = lags_s[use], corr[use], None
    taus = np.geomspace(*SETTINGS["tau_grid_s"], SETTINGS["tau_grid_n"])
    for beta in betas:
        shape = np.exp(-((x[None, :] / taus[:, None]) ** beta))
        A = shape @ y / np.sum(shape ** 2, axis=1)
        rms = np.sqrt(np.mean((A[:, None] * shape - y) ** 2, axis=1))
        k = int(np.argmin(rms))
        if best is None or rms[k] < best["rms"]:
            best = {"A": float(A[k]), "tau_s": float(taus[k]), "beta": float(beta), "rms": float(rms[k])}
    return best


def decay(curve: dict, max_lag_s: float) -> dict:
    """The level times, the 1/e time and both fits of one lag curve; simple_ok: does the simple exponential fit?"""
    lags, corr = curve["lags_s"], curve["corr"]
    simple = fit_decay(lags, corr, max_lag_s, np.array([1.0]))
    stretched = fit_decay(lags, corr, max_lag_s, np.arange(*SETTINGS["beta_grid"]))
    low, high = SETTINGS["beta_simple"]
    return {"times_s": {f"{level:g}": crossing(lags, corr, level) for level in SETTINGS["levels"]},
            "time_1_over_e_s": crossing(lags, corr, float(np.exp(-1))), "simple": simple, "stretched": stretched,
            "simple_ok": bool(simple["rms"] <= SETTINGS["fit_rms_ok"] and low <= stretched["beta"] <= high
                              and simple["A"] <= SETTINGS["fit_A_max"]), "tau_longer_than_fit": simple["tau_s"] > max_lag_s}


def block_indices(t_s: np.ndarray) -> list[np.ndarray]:
    """n_blocks equal, separate groups of photo numbers after skip_s."""
    return np.array_split(np.flatnonzero(t_s >= SETTINGS["skip_s"]), SETTINGS["n_blocks"])


def blocks(run: dict, C: np.ndarray, dt: float) -> dict:
    """Each block analysed alone (correlation at block_lags_s, level times, SLM rate), and mean and standard error over
    the blocks (three values: a rough error, it also holds the slow change during the run). No error where a block does
    not reach a level."""
    rows = []
    for idx in block_indices(run["t_s"]):
        curve = lag_curve(C[np.ix_(idx, idx)], dt, SETTINGS["block_min_pairs"])
        rows.append({"from_s": float(run["t_s"][idx[0]]), "to_s": float(run["t_s"][idx[-1]]), "photos": len(idx),
                     "length_s": len(idx) * dt,
                     "corr": {f"{lag:g}": float(curve["corr"][int(round(lag / dt))]) for lag in SETTINGS["block_lags_s"]},
                     "times_s": {f"{level:g}": crossing(curve["lags_s"], curve["corr"], level) for level in SETTINGS["levels"]},
                     "slm_rate_C_per_min": float(np.polyfit(run["t_s"][idx] / 60.0, run["slm_C"][idx], 1)[0])})

    def summary(values: list) -> dict | None:
        if any(v is None for v in values):
            return None
        return {"mean": float(np.mean(values)), "error": float(np.std(values, ddof=1) / np.sqrt(len(values)))}

    return {"blocks": rows,
            "corr": {key: summary([r["corr"][key] for r in rows]) for key in rows[0]["corr"]},
            "times_s": {key: summary([r["times_s"][key] for r in rows]) for key in rows[0]["times_s"]}}


def fast_changes(C: np.ndarray, t_s: np.ndarray) -> dict:
    """Neighbouring photos: all values and those after skip_s. loss_ratio: mean loss two photos apart / one photo apart
    (about 1: the change goes away again; 2: random steps add up; 4: a steady movement)."""
    near, k = np.diag(C, 1), int(np.argmax(t_s >= SETTINGS["skip_s"]))
    late = near[k:]
    low = SETTINGS["fast_low"]
    return {"median": float(np.median(near)), "min": float(near.min()), "min_at_s": float(t_s[1:][near.argmin()]),
            f"n_below_{low:g}": int((near < low).sum()), "n": len(near),
            "after_skip": {"median": float(np.median(late)), "min": float(late.min()), f"n_below_{low:g}": int((late < low).sum()),
                           "n": len(late), "mean_loss": float(1 - late.mean()),
                           "loss_ratio": float(np.mean(1 - np.diag(C, 2)[k:]) / np.mean(1 - late))}}


def find_shift(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(rows, columns) by which picture b is moved against a (h, w), in pixels: the peak of their cross-correlation,
    first in whole pixels, then on a grid of shift_step_px (edges faded out, so they do not pull it to 0)."""
    h, w = a.shape
    fade = np.outer(np.hanning(h), np.hanning(w))
    fa, fb = (np.fft.fft2((x - np.average(x, weights=fade)) * fade) for x in (a, b))
    cross = fb * np.conj(fa)
    whole = np.unravel_index(np.argmax(np.fft.ifft2(cross).real), a.shape)
    shift = np.array([(p + n // 2) % n - n // 2 for p, n in zip(whole, a.shape)], dtype=float)
    fy, fx = np.fft.fftfreq(h), np.fft.fftfreq(w)
    step = SETTINGS["shift_step_px"]
    offsets = np.arange(-1.0, 1.0 + step / 2, step)
    rows = np.exp(2j * np.pi * np.outer(shift[0] + offsets, fy))
    cols = np.exp(2j * np.pi * np.outer(fx, shift[1] + offsets))
    i, j = np.unravel_index(np.argmax((rows @ cross @ cols).real), (len(offsets), len(offsets)))
    return shift + [offsets[i], offsets[j]]


def moved(a: np.ndarray, shift: np.ndarray) -> np.ndarray:
    """Picture a (h, w) moved by shift (rows, columns; parts of a pixel too), through its Fourier transform (no
    smoothing). The far edge comes back in: compare only inside the margin."""
    fy, fx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (fy * shift[0] + fx * shift[1]))).real


def inner_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two pictures without shift_margin_px at the edges."""
    m = SETTINGS["shift_margin_px"]
    return float(np.corrcoef(a[m:-m, m:-m].ravel(), b[m:-m, m:-m].ravel())[0, 1])


def picture_shift(frames: np.ndarray) -> dict:
    """The sideways shift inside each polarization channel (48 x 48 pixels of 2 x 2 raw ones). steps: neighbouring photos,
    added up; to_first: directly against the first photo, only while their correlation is at least shift_min_corr.
    Correlation to the first photo before and after moving the photo back, and moved the wrong way as a control (a real
    shift must get worse there). Channel numbers: channel pixels."""
    out = {}
    for name in MOSAIC:
        P = [channel(f, name) for f in frames]
        steps = np.array([find_shift(a, b) for a, b in zip(P, P[1:])])
        path = np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])
        before = np.array([inner_corr(P[0], p) for p in P])
        near = np.flatnonzero(before >= SETTINGS["shift_min_corr"])[1:]
        direct = np.array([find_shift(P[0], P[k]) for k in near]).reshape(-1, 2)
        after = lambda sign, shifts, which: np.array([inner_corr(P[0], moved(P[k], sign * s)) for k, s in zip(which, shifts)])
        every = np.arange(1, len(P))
        out[name] = {"end_px": path[-1].tolist(), "largest_px": float(np.hypot(*path.T).max()),
                     "largest_step_px": float(np.hypot(*steps.T).max()),
                     "direct_largest_px": float(np.hypot(*direct.T).max()) if len(near) else None, "direct_photos": len(near),
                     "before": float(before[1:].mean()), "after": float(after(-1, path[1:], every).mean()),
                     "wrong_way": float(after(1, path[1:], every).mean()),
                     "before_direct": float(before[near].mean()) if len(near) else None,
                     "after_direct": float(after(-1, direct, near).mean()) if len(near) else None,
                     "last_before": float(before[-1]), "last_after": float(after(-1, path[-1:], [len(P) - 1])[0])}
    return out


def brightness(run: dict, dt: float) -> dict:
    """Mean brightness, pixels at the maximum, and the correlation at compare_lags_s with all pixels, without the pixels
    that are ever at the maximum (this takes away the bright grains, so the values fall), and with every photo cut off
    at clip_level (more pixels at the limit: does the limit matter?)."""
    F, top = run["frames"], SETTINGS["saturated"]
    full = (F >= top).mean(axis=(1, 2)) * 100
    kinds = {"all": correlations(F), "never_at_max": correlations(F, (F < top).all(axis=0)),
             f"cut_at_{SETTINGS['clip_level']}": correlations(np.minimum(F, SETTINGS["clip_level"]))}
    level = lambda C: {f"{lag:g}": float(np.diag(C, int(round(lag / dt))).mean()) for lag in SETTINGS["compare_lags_s"]}
    m = F.mean(axis=(1, 2))
    return {"mean_first": float(m[0]), "mean_last": float(m[-1]), "mean_min": float(m.min()), "mean_max": float(m.max()),
            "range_pct": float(100 * (m.max() - m.min()) / m.mean()), "at_max_pct": [float(full.min()), float(full.max())],
            "pixels_never_at_max": int((F < top).all(axis=0).sum()), "corr": {k: level(C) for k, C in kinds.items()}}


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two series (n,), equal values share their rank; pairs with NaN are left out."""
    ok = np.isfinite(a) & np.isfinite(b)

    def ranks(v):
        _, where, count = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(count) - (count - 1) / 2)[where]

    return float(np.corrcoef(ranks(a[ok]), ranks(b[ok]))[0, 1])


def pairs_of(run: dict, C: np.ndarray) -> dict[str, np.ndarray]:
    """Every photo pair after skip_s: start and end time, lag (s), absolute change of each temperature (C), corr."""
    s = np.flatnonzero(run["t_s"] >= SETTINGS["skip_s"])
    i, j = (s[k] for k in np.triu_indices(len(s), 1))
    change = lambda key: np.abs(run[key][j] - run[key][i])
    return {"start": run["t_s"][i], "end": run["t_s"][j], "lag": run["t_s"][j] - run["t_s"][i], "slm": change("slm_C"),
            "box": change("box_C"), "probe": change("room_probe_C"), "corr": C[i, j]}


def separate_pairs(start: np.ndarray, end: np.ndarray) -> int:
    """How many of the pairs (time spans) fit one after another without sharing time: the really separate ones."""
    count, free = 0, -np.inf
    for k in np.argsort(end):
        if start[k] >= free:
            count, free = count + 1, end[k]
    return count


def matched(a: dict, b: dict, slm_range: tuple[float, float], near_a: float, near_b: float) -> dict | None:
    """Pairs of runs a and b with the same lag (cells of match_lag_s) and the same SLM change (the same number of steps
    of the SLM sensor) inside slm_range (C); every cell with match_min_pairs in both runs counts once. slow_corr: divided
    by the run's own 10 s value (near_*), so only the drift is left. separate_pairs: the median over the cells of the
    pairs that share no time, in the run that has fewer. None: no common cell."""
    step = SETTINGS["slm_step_C"]
    steps = [np.round(p["slm"] / step).astype(int) for p in (a, b)]
    lags = [np.floor(p["lag"] / SETTINGS["match_lag_s"]).astype(int) for p in (a, b)]
    cells = []
    for lag in np.intersect1d(*lags):
        for k in np.intersect1d(*steps):
            if not slm_range[0] <= k * step <= slm_range[1]:
                continue
            masks = [(q == lag) & (s == k) for q, s in zip(lags, steps)]
            if min(m.sum() for m in masks) >= SETTINGS["match_min_pairs"]:
                pick = lambda key: [float(p[key][m].mean()) for p, m in zip((a, b), masks)]
                cells.append({"lag_s": pick("lag"), "slm_C": pick("slm"), "corr": pick("corr"), "pairs": [int(m.sum()) for m in masks],
                              "separate_pairs": [separate_pairs(p["start"][m], p["end"][m]) for p, m in zip((a, b), masks)]})
    if not cells:
        return None
    mean = lambda key: np.mean([c[key] for c in cells], axis=0).tolist()
    corr, separate = mean("corr"), float(np.median([min(c["separate_pairs"]) for c in cells]))
    return {"n_cells": len(cells), "corr": corr, "slow_corr": [corr[0] / near_a, corr[1] / near_b], "lag_s": mean("lag_s"),
            "slm_C": mean("slm_C"), "cells_where_first_is_higher": sum(c["corr"][0] > c["corr"][1] for c in cells),
            "slow_first_is_higher": sum(c["corr"][0] / near_a > c["corr"][1] / near_b for c in cells),
            "separate_pairs": separate, "enough": separate >= SETTINGS["match_min_separate"], "cells": cells}


def at_slm_change(p: dict, slm_range: tuple[float, float]) -> dict | None:
    """What one run has at an SLM change inside slm_range: pairs, their lags and mean correlation. None: no pair."""
    m = (p["slm"] >= slm_range[0]) & (p["slm"] <= slm_range[1])
    if not m.any():
        return None
    return {"pairs": int(m.sum()), "separate_pairs": separate_pairs(p["start"][m], p["end"][m]), "corr": float(p["corr"][m].mean()),
            "lag_s": {"min": float(p["lag"][m].min()), "mean": float(p["lag"][m].mean()), "max": float(p["lag"][m].max())}}


def temperatures(runs: dict[str, dict], Cs: dict[str, np.ndarray], warm: dict | None, near: dict[str, float],
                 block_rows: dict[str, list[dict]]) -> dict:
    """Correlation loss against the temperature changes and time: per run at fixed lags (rank correlation over the start
    photos), all pairs of the runs together, the block values against their SLM rate, and the matched comparison."""
    out = {"ranges": {}, "fixed_lag": {}, "at_slm_change": {}, "matched": {}}
    P = {name: pairs_of(run, Cs[name]) for name, run in runs.items()}
    everything = {**P, **({"warm-up": pairs_of(warm["run"], warm["C"])} if warm else {})}
    for name, run in {**runs, **({"warm-up": warm["run"]} if warm else {})}.items():
        out["ranges"][name] = {key: {"first": float(v[0]), "last": float(v[-1]), "min": float(v.min()), "max": float(v.max())}
                               for key in ("slm_C", "box_C", "room_probe_C", "room_C") for v in [run[key][np.isfinite(run[key])]]}
    for name, p in everything.items():
        rows = {}
        for lag in SETTINGS["compare_lags_s"]:
            m = np.abs(p["lag"] - lag) < SETTINGS["same_lag_s"]
            loss = 1 - p["corr"][m]
            rows[f"{lag:g}"] = {"slm": rank_corr(loss, p["slm"][m]), "box": rank_corr(loss, p["box"][m]),
                                "start_time": rank_corr(loss, p["start"][m]), "separate_pairs": separate_pairs(p["start"][m], p["end"][m])}
        out["fixed_lag"][name] = rows
    join = lambda key: np.concatenate([p[key] for p in P.values()])
    loss = 1 - join("corr")
    out["three_runs_together"] = {"loss_vs_time_between": rank_corr(loss, join("lag")), "loss_vs_slm_change": rank_corr(loss, join("slm")),
                                  "note": "pairs overlap: a description, not a test"}
    key = f"{SETTINGS['block_lags_s'][-1]:g}"
    rows = [r for rs in block_rows.values() for r in rs]
    out["blocks_loss_vs_slm_rate"] = {"n": len(rows), "lag_s": float(key), "rank_corr": rank_corr(
        np.array([1 - r["corr"][key] for r in rows]), np.array([abs(r["slm_rate_C_per_min"]) for r in rows]))}
    for label, span in SETTINGS["match_ranges_C"].items():
        out["at_slm_change"][label] = {name: at_slm_change(p, span) for name, p in P.items()}
    if warm:         # the known test of the 2 December run: does the correlation fall by 1/e per fixed SLM change?
        out["warm_up_windows"] = [{k: w[k] for k in ("start_min", "end_min", "slm_C", "rate_C_per_min", "tau_I_min", "C_per_1e")}
                                  for w in windows(warm["run"], SETTINGS["warm_window_min"], SETTINGS["warm_max_lag_min"])]
    names = list(P)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["matched"][f"{a} / {b}"] = {label: matched(P[a], P[b], span, near[a], near[b])
                                            for label, span in SETTINGS["match_ranges_C"].items()}
    return out


def start_dip(run: dict, C: np.ndarray) -> dict:
    """The dip of the saved corr in the first skip_s. one_bad_photo: is only photo 0 different (the next photo has a much
    higher correlation to the dip photo)? partners: for the first photos, the photo after the dip that looks most alike
    (high values, in reverse order: the picture went away and came back the same way)."""
    t, first = run["t_s"], C[0]
    k = int(np.argmin(np.where(t < SETTINGS["skip_s"], first, np.inf)))
    later = k + int(np.argmax(first[k:]))
    partners = [{"photo_s": float(t[i]), "best_later_s": float(t[k + (j := int(np.argmax(C[i, k:])))]), "corr": float(C[i, k + j])}
                for i in range(SETTINGS["dip_first_photos"])]
    n = SETTINGS["dip_tiles"]
    size = run["frames"].shape[1] // n
    tile = lambda f, r, c: f[r * size:(r + 1) * size, c * size:(c + 1) * size].ravel()
    a, b = run["frames"][0], run["frames"][k]
    tiles = [float(np.corrcoef(tile(a, r, c), tile(b, r, c))[0, 1]) for r in range(n) for c in range(n)]
    shift = find_shift(channel(a, SETTINGS["shift_channel"]), channel(b, SETTINGS["shift_channel"]))
    return {"dip_s": float(t[k]), "dip_corr": float(first[k]), "back_s": float(t[later]), "back_corr": float(first[later]),
            "second_photo_to_dip": float(C[1, k]), "around_dip": float(np.diag(C, 1)[k - 1:k + 2].min()),
            "one_bad_photo": bool(C[1, k] - C[0, k] > SETTINGS["dip_one_photo"]),
            "neighbours_first": [float(v) for v in np.diag(C, 1)[:SETTINGS["dip_first_photos"]]],
            "partners": partners, "tiles_min_max": [min(tiles), max(tiles)], "shift_px": shift.tolist(),
            "brightness": [float(a.mean()), float(b.mean())], "slm_C": [float(run["slm_C"][0]), float(run["slm_C"][k])]}


def analyse(run: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Every number of one run, and the arrays for the plots (curves, matrix)."""
    dt = float(np.median(np.diff(run["t_s"])))
    C = correlations(run["frames"])
    late = np.flatnonzero(run["t_s"] >= SETTINGS["skip_s"])
    curves = {"whole": lag_curve(C, dt), "late": lag_curve(C[np.ix_(late, late)], dt)}
    at = lambda curve: {f"{lag:g}": {k: float(curve[k][int(round(lag / dt))]) for k in ("corr", "low", "high")}
                        for lag in SETTINGS["table_lags_s"]}
    numbers = {"photos": len(C), "saved_corr_max_difference": float(np.abs(C[0] - run["corr"]).max()),
               "last_corr_to_first_photo": float(C[0, -1]),
               "whole": {"corr_at_lag_s": at(curves["whole"]), **decay(curves["whole"], SETTINGS["fit_max_lag_s"])},
               "without_first_5_min": {"corr_at_lag_s": at(curves["late"]), **decay(curves["late"], SETTINGS["fit_max_lag_s"])},
               "blocks": blocks(run, C, dt), "fast": fast_changes(C, run["t_s"]), "shift": picture_shift(run["frames"]),
               "brightness": brightness(run, dt), "start_dip": start_dip(run, C)}
    return numbers, {"C": C, "curves": curves, "dt": dt}


def rounded(value, digits: int = 5):
    """value (dicts, lists, numbers) with every float at so many digits after the point, for the JSON file."""
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    return round(value, digits) if isinstance(value, float) else value


def minutes(seconds: float | None) -> str:
    """A time in minutes for the table; None: the curve does not fall that far."""
    return "not reached" if seconds is None else f"{seconds / 60:.1f} min"


def main_table(results: dict[str, dict]) -> str:
    """The main numbers of the runs as a Markdown table."""
    late, whole = "without_first_5_min", "whole"

    def error(r, lag):
        e = r["blocks"]["corr"][lag]
        return f"{e['mean']:.3f} ± {e['error']:.3f}"

    def fit(r, part):
        s = r[part]["stretched"]
        return f"{s['tau_s'] / 60:.0f} min, shape {s['beta']:.2f}" + (" (longer than the fit)" if s["tau_s"] > SETTINGS["fit_max_lag_s"] else "")

    rows = [("Correlation, photos 10 s apart (median)", lambda r: f"{r['fast']['median']:.3f}"),
            (f"Photos 10 s apart below {SETTINGS['fast_low']:g}", lambda r: f"{r['fast'][f'n_below_' + format(SETTINGS['fast_low'], 'g')]} of {r['fast']['n']}"),
            ("Correlation, 5 min apart, whole run", lambda r: f"{r[whole]['corr_at_lag_s']['300']['corr']:.3f}"),
            ("the same, three separate blocks after 5 min", lambda r: error(r, "300")),
            ("Correlation, 10 min apart, whole run", lambda r: f"{r[whole]['corr_at_lag_s']['600']['corr']:.3f}"),
            ("Falls below 0.8, whole run", lambda r: minutes(r[whole]["times_s"]["0.8"])),
            ("Falls below 0.8, without the first 5 min", lambda r: minutes(r[late]["times_s"]["0.8"])),
            ("Falls below 0.5, whole run", lambda r: minutes(r[whole]["times_s"]["0.5"])),
            ("Falls below 0.5, without the first 5 min", lambda r: minutes(r[late]["times_s"]["0.5"])),
            ("Simple exponential, whole / without 5 min", lambda r: " / ".join("fits" if r[p]["simple_ok"] else "does not fit" for p in (whole, late))),
            ("Stretched fit, whole run", lambda r: fit(r, whole)),
            ("Stretched fit, without the first 5 min", lambda r: fit(r, late)),
            ("Last photo against the first (old way)", lambda r: f"{r['last_corr_to_first_photo']:.2f}"),
            ("SLM change per minute (after 5 min, mean of the blocks)",
             lambda r: f"{np.mean([b['slm_rate_C_per_min'] for b in r['blocks']['blocks']]):+.3f} °C"),
            ("Largest picture shift, added up", lambda r: f"{max(s['largest_px'] for s in r['shift'].values()):.2f} channel pixels"),
            ("Range of the mean brightness", lambda r: f"{r['brightness']['range_pct']:.0f} %"),
            ("Pixels at 255", lambda r: "{:.1f} to {:.1f} %".format(*r["brightness"]["at_max_pct"]))]
    lines = ["| | " + " | ".join(f"box {name}" for name in results) + " |", "|---" * (len(results) + 1) + "|"]
    return "\n".join(lines + [f"| {name} | " + " | ".join(value(r) for r in results.values()) + " |" for name, value in rows])


def summary_text(numbers: dict) -> str:
    """summary.md: the table and the conclusions. The sentences are written for these three runs of 2026-12-25."""
    R, T = numbers["runs"], numbers["temperatures"]
    dip, near = R["closed"]["start_dip"], T["at_slm_change"]["about 0.2 C"]
    span = lambda name: f"{near[name]['lag_s']['min'] / 60:.0f} to {near[name]['lag_s']['max'] / 60:.0f} min"
    loss = {name: 100 * r["fast"]["after_skip"]["mean_loss"] for name, r in R.items()}
    first, last = (R["open"]["blocks"]["blocks"][k]["corr"]["300"] for k in (0, -1))
    match = T["matched"]["closed / open"]["about 0.1 C"]
    gain = max(s["after"] - s["before"] for r in R.values() for s in r["shift"].values())
    length = R["closed"]["blocks"]["blocks"][0]["length_s"]
    window = T["warm_up_windows"]
    return f"""# Correlation with the box closed, half open and open ({SETTINGS['day']})

Correlation: 1 = two photos show the same pattern, 0 = nothing in common. All values are means over many photo pairs.
Errors: three separate blocks of {length:.0f} s (8 min 20 s, 50 photos) after the first 5 minutes. Three blocks give only a rough error.

{main_table(R)}

## What the data shows (for these three runs)
- **Fast changes:** with the box closed, photos 10 s apart are almost the same (mean loss {loss['closed']:.1f} %). Half open they
  lose {loss['half open']:.1f} %, open {loss['open']:.1f} %. The loss does not grow from 10 s to 20 s, so these changes come and go; they are no drift.
- **Slow drift:** the half open run lost its pattern fastest. Closed and open can't be told apart: the open run was
  uneven (5 min correlation {first:.2f} in its first block, {last:.2f} in its last one).
- **The slow drift was smaller at the end of every run** than at its start, so the first minutes count a lot. The fast changes
  of the open run did not get smaller.
- **No sideways shift:** at most about a quarter of a channel pixel, not the same in the four channels; correcting it changes the
  mean correlation by at most {gain:.3f}. Brightness is not the reason either (the correlation ignores a common factor).
- **Pixels at 255** make the values a little uncertain, but the order of the runs at 5 and 10 min stays the same without them.
- **SLM temperature alone is not enough:** at the start of the closed run the correlation fell to {dip['dip_corr']:.2f} and came back to
  {dip['back_corr']:.2f}, while the SLM sensor only rose slowly.

## The dip in the closed run
Not one bad photo, no shift ({max(abs(v) for v in dip['shift_px']):.2f} pixels), no brightness change ({dip['brightness'][0]:.1f} to {dip['brightness'][1]:.1f}), and it is in the whole picture. The
pattern moved away smoothly for about {dip['dip_s']:.0f} s and then came back the same way: the photo of 20 s looks like the one of
{dip['partners'][2]['best_later_s']:.0f} s ({dip['partners'][2]['corr']:.2f}), the photo of 30 s like the one of {dip['partners'][3]['best_later_s']:.0f} s ({dip['partners'][3]['corr']:.2f}). Something in the setup turned around. The
warm-up run also starts with fast changes, so a settling after the start of a run is likely; which part settles is not known.

## The same SLM temperature change
- **About 0.2 °C: too few pairs.** The runs reach this change after different times: closed {span('closed')}, half open
  {span('half open')}, open {span('open')}. No group with the same lag and the same SLM
  change has at least {SETTINGS['match_min_pairs']} pairs in two runs.
- **About 0.1 °C, about {match['lag_s'][0] / 60:.0f} min apart: closed {match['corr'][0]:.2f}, open {match['corr'][1]:.2f}.** The closed run lost more at the same SLM change and
  lag. But most groups have only one or two pairs that share no time: a hint, no proof. Closed / half open: no common group.
- In the three runs together the loss follows the SLM change (rank correlation {T['three_runs_together']['loss_vs_slm_change']:.2f}) a bit better than the time between the photos
  ({T['three_runs_together']['loss_vs_time_between']:.2f}). Pairs overlap, so this describes the data and is no test.
- Warm-up, extra check: the SLM change per loss to 1/e is not constant ({window[0]['C_per_1e']:.2f} °C in the first 20 min, {window[-1]['C_per_1e']:.2f} °C at 60 to 80 min).

## Only likely
- Moving air causes the fast changes with an open box: they are small when it is closed. Nobody measured the air.
- The fast drift in the half open run has to do with cooling: the SLM and the box air cooled fastest there, most of all at its start.

## What the data cannot prove
- That the box position is the reason. There is one run per position, one after another, with different SLM temperatures, and
  the half open run started with a box still warm from the closed run ({T['ranges']['half open']['box_C']['first']:.1f} °C, open run {T['ranges']['open']['box_C']['first']:.1f} °C).
- That half open is worse than open. The half open run came first after opening the box and had to cool down most.
- Which part drifts (sample, SLM or optics).

Next measurement that would help: each position at least twice, in mixed order, each after about 30 min of waiting in that position.
"""


def draw(runs: dict[str, dict], arrays: dict[str, dict], out: Path) -> list[Path]:
    """The three plots."""
    dpi, day = SETTINGS["plot_dpi"], SETTINGS["day"]
    lag = SETTINGS["pair_lag_s"]
    time_rows = {}
    for name, run in runs.items():
        k = int(round(lag / arrays[name]["dt"]))
        t = run["t_s"]
        time_rows[name] = {**run, "pair_t_s": (t[k:] + t[:-k]) / 2, "pair_corr": np.diag(arrays[name]["C"], k)}
    near = {name: (run["t_s"][1:], np.diag(arrays[name]["C"], 1)) for name, run in runs.items()}
    return [plots.plot_lag_curves({name: a["curves"] for name, a in arrays.items()}, SETTINGS["levels"], SETTINGS["weak_lag_s"],
                                  out / "01_correlation_against_time_lag.png",
                                  f"Correlation of two photos against the time between them, runs of {day}\n"
                                  "line: mean of all photo pairs, band: 10 % to 90 % of the pairs", dpi),
            plots.plot_corr_and_temperatures(time_rows, lag, out / "02_correlation_and_temperatures.png",
                                             f"Correlation and temperatures during the runs of {day}", dpi),
            plots.plot_neighbour_corr(near, SETTINGS["fast_low"], out / "03_photos_10_s_apart.png",
                                      f"Correlation of photos 10 s apart, runs of {day}: fast changes only", dpi)]


def main() -> dict:
    """Analyse the runs, write numbers.json and the plots, print the main table."""
    folder, out = Path(SETTINGS["data_dir"]), Path(SETTINGS["out_dir"])
    runs = {name: load_run(folder / file) for name, file in SETTINGS["runs"].items()}
    results, arrays = {}, {}
    for name, run in runs.items():
        results[name], arrays[name] = analyse(run)
    warm = {"run": load_run(folder / SETTINGS["warm_up"])}
    warm["C"] = correlations(warm["run"]["frames"])
    near = {name: 1 - r["fast"]["after_skip"]["mean_loss"] for name, r in results.items()}
    numbers = {"runs": results, "temperatures": temperatures(runs, {n: a["C"] for n, a in arrays.items()}, warm, near,
                                                             {n: r["blocks"]["blocks"] for n, r in results.items()}),
               "warm_up_start_dip_neighbours": np.diag(warm["C"], 1)[:SETTINGS["dip_first_photos"]].tolist()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(rounded(numbers), indent=1), encoding="utf-8")
    (out / "summary.md").write_text(summary_text(numbers), encoding="utf-8")
    print(main_table(results))
    for path in draw(runs, arrays, out):
        print(f"saved {path}")
    print(f"saved {out / 'numbers.json'}")
    return numbers


def speckle(rng: np.random.Generator, size: int, grain: float) -> np.ndarray:
    """A made-up complex speckle field (size, size) with grains of about `grain` pixels, mean intensity 1."""
    f = np.fft.fftfreq(size)
    soft = np.exp(-((f[:, None] ** 2 + f[None, :] ** 2) * (np.pi * grain) ** 2) / 2)
    field = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))) * soft)
    return field / np.sqrt(np.mean(np.abs(field) ** 2))


def made_up_run(rng: np.random.Generator, n: int, tau_s: float) -> dict[str, np.ndarray]:
    """n photos (96 x 96, a photo every 10 s) whose intensity correlation falls as exp(-t / tau_s)."""
    rho, field, frames = np.exp(-10.0 / (2 * tau_s)), speckle(rng, 96, 2.0), []     # field: half the decay rate of |field|^2
    for _ in range(n):
        frames.append(40 * np.abs(field) ** 2)
        field = rho * field + np.sqrt(1 - rho ** 2) * speckle(rng, 96, 2.0)
    frames = np.array(frames)
    t = np.arange(n) * 10.0
    return {"frames": frames, "t_s": t, "slm_C": 28 + t / 3000, "box_C": 22 + t / 9000, "room_probe_C": np.full(n, 21.5),
            "room_C": np.full(n, 24.0), "corr": np.corrcoef(frames.reshape(n, -1))[0]}


def self_test() -> None:
    """Known decay, block length, known shift and no shift, one bad first photo, matched pairs, plots, and the real files
    if they are there."""
    rng, tau = np.random.default_rng(0), 600.0
    run = made_up_run(rng, 180, tau)
    numbers, arrays = analyse(run)
    fit = numbers["whole"]
    assert numbers["saved_corr_max_difference"] < 1e-9, "the first row must be the saved corr"
    assert fit["simple_ok"] and abs(fit["simple"]["tau_s"] / tau - 1) < 0.15, fit
    assert abs(fit["times_s"]["0.8"] / (tau * np.log(1 / 0.8)) - 1) < 0.15 and abs(fit["times_s"]["0.5"] / (tau * np.log(2)) - 1) < 0.15
    x = np.arange(0, 1000.0, 10.0)
    curved = decay({"lags_s": x, "corr": 0.95 * np.exp(-(x / 500) ** 2)}, 900)
    assert not curved["simple_ok"] and abs(curved["stretched"]["beta"] - 2) < 0.03, "not a simple exponential: say so"
    assert crossing(x, np.full(100, 0.9), 0.8) is None, "not reached"
    assert [(b["photos"], b["length_s"]) for b in numbers["blocks"]["blocks"]] == [(50, 500.0)] * 3
    assert numbers["blocks"]["times_s"]["0.5"] is None or numbers["blocks"]["times_s"]["0.5"]["error"] > 0

    # The picture moves by a known way: 0.6 rows and -0.3 columns (channel pixels) in 20 photos; or it does not move.
    still = 40 * np.abs(speckle(rng, 192, 5.0)) ** 2
    end = np.array([0.6, -0.3])
    noise = lambda: rng.normal(0, 1.0, (96, 96))
    moving = np.array([moved(still, 2 * end * k / 19)[40:136, 40:136] + noise() for k in range(20)])
    for name, s in picture_shift(moving).items():
        assert np.abs(np.array(s["end_px"]) - end).max() < 0.06, (name, s["end_px"])
        assert s["last_after"] > s["last_before"] + 0.02 and s["after"] > s["before"] > s["wrong_way"], s
    for s in picture_shift(np.array([still[40:136, 40:136] + noise() for _ in range(20)])).values():
        assert s["largest_px"] < 0.05 and abs(s["after"] - s["before"]) < 0.005, s
    false_shift = max(s["largest_px"] for s in numbers["shift"].values())
    print(f"a decay without any shift shows up to {false_shift:.2f} channel pixels: the noise of the method")
    assert false_shift < 0.5, "a decay alone must not look like a large shift"

    # One bad first photo: the saved corr is low for the whole run, the lag average is not, and the check says why.
    bad = {**run, "frames": run["frames"].copy()}
    bad["frames"][0] = 40 * np.abs(speckle(rng, 96, 2.0)) ** 2
    C = correlations(bad["frames"])
    assert C[0, 1] < 0.1 and abs(lag_curve(C, 10.0)["corr"][6] - arrays["curves"]["whole"]["corr"][6]) < 0.02
    assert start_dip(bad, C)["one_bad_photo"] and not numbers["start_dip"]["one_bad_photo"]

    assert separate_pairs(np.array([0, 5, 10, 12]), np.array([10, 15, 20, 30])) == 2
    assert np.isclose(rank_corr(np.array([1.0, 2, 3, np.nan]), np.array([1.0, 4, 9, 0])), 1)
    slow, fast = made_up_run(rng, 180, 1200.0), made_up_run(rng, 180, 300.0)
    Cs = {"slow": correlations(slow["frames"]), "fast": correlations(fast["frames"])}
    block_rows = {n: blocks(r, Cs[n], 10.0)["blocks"] for n, r in (("slow", slow), ("fast", fast))}
    m = temperatures({"slow": slow, "fast": fast}, Cs, None, {"slow": 1.0, "fast": 1.0}, block_rows)["matched"]["slow / fast"]["all"]
    assert m["slow_corr"][0] > m["slow_corr"][1] + 0.1 and np.isclose(*m["slm_C"]) and np.isclose(*m["lag_s"], rtol=0.01), m
    p = pairs_of(slow, Cs["slow"])
    assert matched(p, {**p, "slm": p["slm"] + 5}, (0.0, 1.0), 1.0, 1.0) is None, "no common SLM change: no comparison"

    with tempfile.TemporaryDirectory() as folder:
        assert all(path.exists() for path in draw({"a": run, "b": slow}, {"a": arrays, "b": analyse(slow)[1]}, Path(folder)))
    table = main_table({"a": numbers, "b": analyse(slow)[0]})
    assert table.count("\n") == 18 and minutes(None) == "not reached", table
    path = Path(SETTINGS["data_dir"]) / SETTINGS["runs"]["closed"]
    if path.exists():
        real = load_run(path)
        assert np.abs(correlations(real["frames"])[0] - real["corr"]).max() < 1e-9
        print("real closed run: the saved corr is found again")
    else:
        print("real files not found: made-up photos only")
    print("correlation_runs.py self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main()
