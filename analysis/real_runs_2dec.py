"""
real_runs_2dec.py - the real Map agent runs and the 60-min drift run of 2026-12-02 (data read only, never changed).

Runs (REAL_2DEC runs): the AI run (Gemini brain) and rules run 1 from their steps.csv, rules run 2 (stopped by a box
timeout at ~1350 s, no steps.csv) rebuilt from the lab database: its focus rows (eta) and "step: eta ..., SLM ..., box
..., room ..." notes. Maps and checks from the database's maps table for all three.
1. per run: mean eta, eta after each map and just before each re-map, maps, share of time mapping, median check, and
   eta relative to the eta right after the run's first map (the runs started at different eta and SLM temperatures)
   and to the median eta right after its maps (less tied to how good the first map happened to be);
2. per map: eta slope after it (% of the post-map eta per min), time until eta < level x post-map eta, against the SLM
   warming rate while it was used (linear fits over the steps until the next map);
3. drift run: correlation vs time, SLM and box temperature, and the lagged correlation of d(corr)/dt with dSLM/dt and
   dBox/dt (after a deriv_window_s moving average);
plus the focus test after the clipping fix. No AI is called. Writes summary.md, numbers.json, maps.csv and plots
01-04 in REAL_2DEC out_dir.

python -m analysis.real_runs_2dec
"""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

from analysis import plots
from config import REAL_2DEC as SETTINGS
from optics_simulation import metrics

STEP_NOTE = re.compile(r"step: eta ([-\d.]+), SLM ([-\d.na]+) C, box ([-\d.na]+) C, room ([-\d.na]+|-) C")


def read_db(path: Path) -> sqlite3.Connection:
    """The lab database, opened read only."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def steps_from_csv(path: Path) -> dict[str, np.ndarray]:
    """t_s, eta, slm_C, box_C (n,) from a run's steps.csv."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {key: np.array([float(r[key]) if r[key] else np.nan for r in rows]) for key in ("t_s", "eta", "slm_C", "box_C")}


def steps_from_db(con: sqlite3.Connection, run_id: int) -> dict[str, np.ndarray]:
    """t_s, eta, slm_C, box_C (n,) rebuilt from the focus rows (time, eta) and the step notes (SLM, box), in order."""
    focus = con.execute("SELECT t_s, eta FROM focus WHERE run_id = ? ORDER BY t_s", (run_id,)).fetchall()
    notes = [STEP_NOTE.match(r["text"]) for r in con.execute(
        "SELECT text FROM notes WHERE run_id = ? AND text LIKE 'step:%' ORDER BY t_s", (run_id,))]
    assert len(focus) == len(notes) and all(abs(float(m[1]) - f["eta"]) < 0.006 for f, m in zip(focus, notes)), \
        "focus rows and step notes do not pair up"
    num = lambda v: np.nan if v in ("-", "nan") else float(v)
    return {"t_s": np.array([f["t_s"] for f in focus]), "eta": np.array([f["eta"] for f in focus]),
            "slm_C": np.array([num(m[2]) for m in notes]), "box_C": np.array([num(m[3]) for m in notes])}


def per_map(steps: dict[str, np.ndarray], maps: list[dict], end_s: float) -> list[dict]:
    """One dict per measured map: time, eta right after it (median of the first post_map_photos photos), eta just
    before the next map (None for the last), slope of eta (% per min of the linear fit's value at the map time, so no
    single photo sets the scale) and SLM warming rate (C/min) over its steps (None below min_steps_fit), and per level
    the time (min) until eta < level x post-map eta (None: not reached) and the time it was in use (min)."""
    t_maps = [m["t_s"] for m in maps if m["kind"] == "measure"]
    out = []
    for k, t0 in enumerate(t_maps):
        t1 = t_maps[k + 1] if k + 1 < len(t_maps) else np.inf
        use = (steps["t_s"] > t0) & (steps["t_s"] < t1)
        if not use.any():
            continue
        t, eta, slm = steps["t_s"][use], steps["eta"][use], steps["slm_C"][use]
        fit = use.sum() >= SETTINGS["min_steps_fit"]
        eta_after = float(np.median(eta[:SETTINGS["post_map_photos"]]))
        slope, at_map = np.polyfit((t - t0) / 60, eta, 1) if fit else (None, None)
        row = {"t_map_s": t0, "steps": int(use.sum()), "eta_after": eta_after,
               "eta_before_next": float(eta[-1]) if np.isfinite(t1) else None,
               "in_use_min": (min(t1, end_s) - t0) / 60.0,
               "decay_pct_per_min": float(100 * slope / at_map) if fit else None,
               "slm_rate_C_per_min": float(np.polyfit(t / 60, slm, 1)[0]) if fit else None}
        for level in SETTINGS["levels"]:
            below = np.flatnonzero(eta < level * eta_after)
            row[f"t_{level:g}_min"] = float((t[below[0]] - t0) / 60) if below.size else None
        out.append(row)
    return out


def per_run(steps: dict[str, np.ndarray], maps: list[dict], map_rows: list[dict], skipped: int) -> dict:
    """The run's numbers (see the module docstring); skipped: check_map calls the map predictor skipped."""
    duration = float(steps["t_s"][-1])
    measures = [m for m in maps if m["kind"] == "measure"]
    checks = [m["correlation"] for m in maps if m["kind"] == "check"]
    eta_first = map_rows[0]["eta_after"]
    slm = np.isfinite(steps["slm_C"])
    return {"duration_min": duration / 60, "steps": len(steps["t_s"]), "mean_eta": float(steps["eta"].mean()),
            "eta_after_first_map": eta_first, "mean_eta_rel": float(steps["eta"].mean() / eta_first),
            "median_eta_after_maps": float(np.median([r["eta_after"] for r in map_rows])),
            "mean_eta_rel_median": float(steps["eta"].mean() / np.median([r["eta_after"] for r in map_rows])),
            "last_eta": float(steps["eta"][-1]), "last_eta_rel": float(steps["eta"][-1] / eta_first),
            "maps": len(measures), "eta_after_maps": [r["eta_after"] for r in map_rows],
            "eta_before_remaps": [r["eta_before_next"] for r in map_rows if r["eta_before_next"] is not None],
            "map_share_pct": 100 * sum(m["duration_s"] for m in measures) / duration,
            "map_and_check_share_pct": 100 * sum(m["duration_s"] for m in maps) / duration,
            "checks": len(checks), "median_check": float(np.median(checks)) if checks else None,
            "last_check_min": max(m["t_s"] for m in maps if m["kind"] == "check") / 60 if checks else None,
            "checks_skipped": skipped,
            "slm_start_C": float(steps["slm_C"][slm][0]), "slm_end_C": float(steps["slm_C"][slm][-1]),
            "slm_rate_C_per_min": float(np.polyfit(steps["t_s"][slm] / 60, steps["slm_C"][slm], 1)[0])}


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Moving average over n samples, 'valid' part only: (len(x) - n + 1,)."""
    return np.convolve(x, np.ones(n) / n, mode="valid")


def drift(path: Path) -> tuple[dict[str, np.ndarray], dict, np.ndarray, dict[str, np.ndarray]]:
    """The drift run's columns, its numbers, the lags (s) and the correlation of d(corr)/dt with dSLM/dt and dBox/dt at
    each lag (positive lag: the temperature change comes first)."""
    saved = np.load(path)
    run = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
    dt = float(np.median(np.diff(run["t_s"])))
    n = max(1, round(SETTINGS["deriv_window_s"] / dt))
    t = moving_average(run["t_s"], n) / 60
    rate = {key: np.gradient(moving_average(run[key], n), t) for key in ("corr", "slm_C", "box_C")}
    max_lag = round(SETTINGS["max_lag_s"] / dt)
    lags = np.arange(-max_lag, max_lag + 1)
    lagged = {}
    for key, name in [("slm_C", "dSLM/dt"), ("box_C", "dBox/dt")]:
        a, b = rate["corr"], rate[key]
        lagged[name] = np.array([np.corrcoef(a[L:], b[:len(b) - L])[0, 1] if L >= 0 else
                                 np.corrcoef(a[:L], b[-L:])[0, 1] for L in lags])
    numbers = {"duration_min": float(run["t_s"][-1] / 60), "frames": len(run["t_s"])}
    for level in (0.5, 0.1, 0.0):
        i = np.flatnonzero(run["corr"] < level)
        numbers[f"corr_below_{level:g}"] = None if i.size == 0 else {
            "t_min": float(run["t_s"][i[0]] / 60), "slm_rise_C": float(run["slm_C"][i[0]] - run["slm_C"][0]),
            "box_rise_C": float(run["box_C"][i[0]] - run["box_C"][0])}
    for key in ("slm_C", "box_C"):
        numbers[f"{key}_start"], numbers[f"{key}_end"] = float(run[key][0]), float(run[key][-1])
    for name, values in lagged.items():
        k = int(np.argmin(values))
        numbers[f"lag_{name}"] = {"at_0": float(values[max_lag]), "most_negative": float(values[k]),
                                  "lag_min": float(lags[k] * dt / 60)}
    return run, numbers, lags * dt, lagged


def focus_test(path: Path) -> list[dict]:
    """Grid 8 rows of the focus test: L_ratio, point, eta, divisor, linearity, lower bound, theory eta."""
    saved = np.load(path)
    table = dict(zip([str(c) for c in saved["columns"]], saved["table"].T))
    rows = []
    for i in np.flatnonzero(table["grid"] == 8):
        rows.append({key: float(table[key][i]) for key in ("L_ratio", "phase_scale", "check", "point", "eta", "divisor",
                                                            "linearity", "lower_bound")}
                    | {"theory": float(metrics.theoretical_enhancement(int(table["N"][i])))})
    return rows


def fmt(v, f: str = ".1f") -> str:
    """A number for the tables; '-' for None."""
    return "-" if v is None else format(v, f)


def write_summary(path: Path, runs: dict, maps: dict, drift_numbers: dict, focus: list[dict], r_decay: float,
                  n_fit: int) -> None:
    """summary.md: the tables and one sentence each on eta, mapping cost and map lifetime."""
    ai, rules = runs["AI (Gemini)"], [runs["rules run 1"], runs["rules run 2"]]
    r1_maps = [m["t_map_s"] for m in maps["rules run 1"]]
    ai_later = float(np.median([m["eta_after"] for m in maps["AI (Gemini)"][1:]]))
    fitted = [m for rows in maps.values() for m in rows if m["decay_pct_per_min"] is not None]
    rates = [m["slm_rate_C_per_min"] for m in fitted]
    slow_maps = [(label, k, m) for label, rows in maps.items() for k, m in enumerate(rows)
                 if m["decay_pct_per_min"] is not None and m["decay_pct_per_min"] > -1]
    slow = [f"{label} at {m['t_map_s'] / 60:.0f} min, {m['decay_pct_per_min']:+.2f} %/min" for label, _, m in slow_maps]
    first = [k == 0 for _, k, _ in slow_maps]
    always = all(ai[key] > max(r[key] for r in rules) for key in ("mean_eta_rel", "mean_eta_rel_median", "mean_eta"))
    lines = ["# Real runs of 2026-12-02: Map agent (AI and rules) and the 60-min drift run", "",
             "Data: results/from_lab_2026-12-02 (read only). Grid 8 (N = 64), focus point 27, one focus photo every "
             "30 s, check_map every 60 s, maps at least 120 s apart, box read only (cooler broken). No AI was called "
             "for this analysis.", "",
             "**The runs are not equal conditions.** They ran one after another with the SLM warming up: the SLM "
             "started at " + ", ".join(f"{label} {r['slm_start_C']:.2f} °C" for label, r in runs.items()) +
             " and warmed at " + ", ".join(f"{r['slm_rate_C_per_min'] * 60:.2f}" for r in runs.values()) +
             " °C/h. **Rules run 1 never re-mapped after its second map at "
             f"{r1_maps[-1]:.0f} s**: its last check was at {rules[0]['last_check_min']:.1f} min, then the map "
             f"predictor (which sees only the box temperature) skipped {rules[0]['checks_skipped']} checks; it is "
             "switched off for the real runs since. Rules run 2 stopped at "
             f"{runs['rules run 2']['duration_min']:.1f} min (box timeout, before the fix) and is rebuilt from the "
             "lab database. Eta relative to the eta right after the run's first map takes out the different "
             f"starting eta, but depends on how good that one map was (the AI run's first map gave "
             f"{ai['eta_after_first_map']:.1f}, its later ones a median of {ai_later:.1f}); eta relative to the median post-map eta of the run is less tied to one map. Neither "
             "takes out the different warm-up.", "",
             "## Per run", "",
             "| run | min | mean η | η after 1st map | mean η / η after 1st map | last η / η after 1st map | "
             "median η after maps | mean η / median η after maps | maps | mapping % of time (maps + checks) | checks "
             "(skipped) | median check | SLM start → end (°C) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, r in runs.items():
        lines.append(f"| {label} | {r['duration_min']:.1f} | {r['mean_eta']:.1f} | {r['eta_after_first_map']:.1f} | "
                     f"{r['mean_eta_rel']:.2f} | {r['last_eta_rel']:.2f} | {r['median_eta_after_maps']:.1f} | "
                     f"{r['mean_eta_rel_median']:.2f} | {r['maps']} | {r['map_share_pct']:.1f} "
                     f"({r['map_and_check_share_pct']:.1f}) | {r['checks']} ({r['checks_skipped']}) | "
                     f"{fmt(r['median_check'], '.3f')} | "
                     f"{r['slm_start_C']:.2f} → {r['slm_end_C']:.2f} |")
    lines += ["", "## Per map", "",
              f"**Post-map η (η after) is the median of the first {SETTINGS['post_map_photos']} focus photos after the "
              "map** (one photo jitters by about ±2), everywhere in this summary, also in the relative columns above. "
              "η before = last photo before the next map. Slope and SLM rate are linear fits over the photos until "
              f"the next map (at least {SETTINGS['min_steps_fit']} photos); the slope is in % per min of the fit's "
              "value at the map time.", "",
              "| run | map at (min) | in use (min) | η after | η before next | η slope (%/min) | SLM rate (°C/min) | "
              + " | ".join(f"time to < {level:g} (min)" for level in SETTINGS["levels"]) + " |",
              "|---|---|---|---|---|---|---|" + "---|" * len(SETTINGS["levels"])]
    for label, rows in maps.items():
        for m in rows:
            lines.append(f"| {label} | {m['t_map_s'] / 60:.1f} | {m['in_use_min']:.1f} | {m['eta_after']:.1f} | "
                         f"{fmt(m['eta_before_next'])} | {fmt(m['decay_pct_per_min'], '+.2f')} | "
                         f"{fmt(m['slm_rate_C_per_min'], '.4f')} | " +
                         " | ".join(fmt(m[f't_{level:g}_min']) if m[f"t_{level:g}_min"] is not None else
                                    f"not reached (≥ {m['in_use_min']:.1f})" for level in SETTINGS["levels"]) + " |")
    d = drift_numbers
    lines += ["", "## Drift run (14:08, 60 min, box closed, no maps)", "",
              f"SLM {d['slm_C_start']:.2f} → {d['slm_C_end']:.2f} °C, box air {d['box_C_start']:.2f} → "
              f"{d['box_C_end']:.2f} °C. Correlation of the reference frame to the first frame:", "",
              "| below | at (min) | SLM rise (°C) | box rise (°C) |", "|---|---|---|---|"]
    for level in (0.5, 0.1, 0.0):
        c = d[f"corr_below_{level:g}"]
        lines.append(f"| {level:g} | " + ("never | - | - |" if c is None else
                                          f"{c['t_min']:.1f} | {c['slm_rise_C']:+.2f} | {c['box_rise_C']:+.2f} |"))
    lines += ["", f"Lagged correlation of d(corr)/dt with the temperature rates ({SETTINGS['deriv_window_s']} s moving "
              "average first; positive lag: the temperature change comes first):", ""]
    for name in ("dSLM/dt", "dBox/dt"):
        g = d[f"lag_{name}"]
        lines.append(f"- {name}: {g['at_0']:+.2f} at lag 0, most negative {g['most_negative']:+.2f} at "
                     f"{g['lag_min']:+.1f} min" + (" (the curve is nearly flat around its minimum: no clear lag)"
                                                   if g["most_negative"] - g["at_0"] > -0.05 else ""))
    lines += ["", "Both temperatures rise steadily through the run while the correlation falls, so these correlations "
              "also hold for any two slow trends; they cannot separate the SLM from the box air or from time.", "",
              "## Focus test after the clipping fix (13:02, grid 8)", "",
              "| patterns per input | point | η | theory | shutter divisor | linearity | lower bound |",
              "|---|---|---|---|---|---|---|"]
    for f in focus:
        lines.append(f"| {f['L_ratio']:.0f} | {f['point']:.0f} | {f['eta']:.1f} | {f['theory']:.1f} | "
                     f"{f['divisor']:.0f} | {f['linearity']:.3f} | {'yes' if f['lower_bound'] else 'no'} |")
    higher = lambda key: "higher than both rules runs" if ai[key] > max(r[key] for r in rules) else \
        ("lower than both rules runs" if ai[key] < min(r[key] for r in rules) else "between the two rules runs")
    dependence = ("no clear dependence" if abs(r_decay) < 0.3 else
                  "faster warming goes with faster eta loss" if r_decay < 0 else "faster warming goes with slower eta loss")
    lines += ["", "## In short", "",
              f"- **Does the AI keep eta higher?** {'Yes in these runs' if always else 'Not shown'}. Relative to the eta right after its first map the AI "
              f"run averaged {ai['mean_eta_rel']:.2f} ({higher('mean_eta_rel')}: rules {rules[0]['mean_eta_rel']:.2f} "
              f"and {rules[1]['mean_eta_rel']:.2f}), but mostly because its first map was weak; relative to the median "
              f"post-map eta it averaged {ai['mean_eta_rel_median']:.2f} ({higher('mean_eta_rel_median')}: "
              f"{rules[0]['mean_eta_rel_median']:.2f} and {rules[1]['mean_eta_rel_median']:.2f}); in absolute eta "
              f"{ai['mean_eta']:.1f} ({higher('mean_eta')}: {rules[0]['mean_eta']:.1f} and {rules[1]['mean_eta']:.1f}). "
              "The AI did keep re-mapping where rules run 1 stopped, and it ended at "
              f"{ai['last_eta']:.1f} ({ai['duration_min'] - maps['AI (Gemini)'][-1]['t_map_s'] / 60:.1f} min after its last "
              f"map) against {rules[0]['last_eta']:.1f}. With one run each, a different warm-up "
              "state and rules run 1 never re-mapping, this is no fair test.",
              f"- **Cost:** the AI made {ai['maps']} maps ({ai['maps'] - 1} re-maps), {ai['map_share_pct']:.1f} % of "
              "the run measuring maps "
              f"({ai['map_and_check_share_pct']:.1f} % with checks) and {ai['checks']} checks, against "
              f"{rules[0]['map_share_pct']:.1f} % ({rules[0]['maps']} maps) and {rules[1]['map_share_pct']:.1f} % "
              f"({rules[1]['maps']} maps) for the rules runs.",
              f"- **Map lifetime vs SLM warming:** over the {n_fit} maps with a fit, the eta slope after a map and the "
              f"SLM warming rate correlate with r = {r_decay:+.2f}: {dependence}. The median eta slope is "
              f"{np.median([m['decay_pct_per_min'] for m in fitted]):+.1f} % per minute, at warming rates of "
              f"{min(rates):.3f}-{max(rates):.3f} °C/min" + (
                  "; the maps whose eta barely fell (slope above -1 %/min: " + ", ".join(slow) + ") are all first "
                  "maps of their runs" if slow and all(first) else "") + ". Few maps, and the warming rate, map "
              "quality and time of day go together, so this cannot rule out a dependence either."]
    path.write_text("\n".join(lines) + "\n")


def main() -> Path:
    """Run every analysis and write the outputs; returns the output folder."""
    data, out = Path(SETTINGS["data_dir"]), Path(SETTINGS["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    con = read_db(data / SETTINGS["db"])
    runs, maps, curves = {}, {}, {}
    for label, (run_id, folder) in SETTINGS["runs"].items():
        steps = steps_from_csv(data / "real_box/agent_runs" / folder / "steps.csv") if folder else \
            steps_from_db(con, run_id)
        run_maps = [dict(r) for r in con.execute(
            "SELECT t_s, kind, correlation, duration_s FROM maps WHERE run_id = ? ORDER BY t_s", (run_id,))]
        skipped = con.execute("SELECT COUNT(*) FROM notes WHERE run_id = ? AND text LIKE 'predict: check skipped%'",
                              (run_id,)).fetchone()[0]
        maps[label] = per_map(steps, run_maps, float(steps["t_s"][-1]))
        runs[label] = per_run(steps, run_maps, maps[label], skipped)
        curves[label] = {"t_s": steps["t_s"], "eta": steps["eta"], "eta_rel": steps["eta"] / maps[label][0]["eta_after"],
                         "map_t_s": np.array([m["t_s"] for m in run_maps if m["kind"] == "measure"])}
    con.close()
    drift_run, drift_numbers, lags_s, lagged = drift(data / SETTINGS["drift_npz"])
    focus = focus_test(data / SETTINGS["focus_test"])

    fitted = [m for rows in maps.values() for m in rows if m["decay_pct_per_min"] is not None]
    r_decay = float(np.corrcoef([m["slm_rate_C_per_min"] for m in fitted], [m["decay_pct_per_min"] for m in fitted])[0, 1])
    lifetime = {}
    for label, rows in maps.items():
        rows = [m for m in rows if m["decay_pct_per_min"] is not None]
        lifetime[label] = {"slm_rate": np.array([m["slm_rate_C_per_min"] for m in rows]),
                           "decay": np.array([m["decay_pct_per_min"] for m in rows])}
        for level in SETTINGS["levels"]:
            lifetime[label][f"t_{level:g}"] = np.array([np.nan if m[f"t_{level:g}_min"] is None else m[f"t_{level:g}_min"]
                                                        for m in rows])
            lifetime[label][f"t_{level:g}_bound"] = np.array([m["in_use_min"] for m in rows])

    dpi = SETTINGS["dpi"]
    pngs = [plots.plot_real_runs_eta(curves, out / "01_eta_vs_time_three_runs.png",
                                     "Real Map agent runs, 2026-12-02: focus η (top) and η relative to the first map "
                                     "(bottom)\nmap times dotted; the runs ran one after another as the SLM warmed", dpi),
            plots.plot_map_lifetime(lifetime, SETTINGS["levels"], out / "02_map_lifetime_vs_slm_warming.png",
                                    "Map lifetime vs SLM warming rate, real runs 2026-12-02\none point per map "
                                    f"(≥ {SETTINGS['min_steps_fit']} focus photos before the next map)", dpi),
            plots.plot_drift_vs_temperature(drift_run, out / "03_drift_correlation_vs_temperature.png",
                                            "Reference-frame correlation vs SLM and box air temperature\ndrift run 2026-12-02 "
                                            "14:08:57, 60 min, box closed", dpi),
            plots.plot_lagged_correlation(lags_s, lagged, out / "04_drift_rate_lagged_correlation.png",
                                          "d(corr)/dt vs temperature rates at different lags\ndrift run 2026-12-02 "
                                          f"14:08:57 ({SETTINGS['deriv_window_s']} s moving average)", dpi)]

    with open(out / "maps.csv", "w", newline="") as f:
        rows = [{"run": label, **m} for label, ms in maps.items() for m in ms]
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "numbers.json").write_text(json.dumps({"runs": runs, "maps": maps, "drift": drift_numbers, "focus_test": focus,
                                                  "r_slm_rate_vs_decay": r_decay, "maps_with_fit": len(fitted)}, indent=2))
    write_summary(out / "summary.md", runs, maps, drift_numbers, focus, r_decay, len(fitted))
    for p in pngs:
        print(f"saved {p}")
    print(f"saved {out / 'summary.md'}, {out / 'numbers.json'}, {out / 'maps.csv'}")
    return out


if __name__ == "__main__":
    main()
