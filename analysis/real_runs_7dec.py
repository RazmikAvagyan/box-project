"""
real_runs_7dec.py - the real AI run of 2026-12-02 (Gemini brain) against the rules run of 2026-12-07 (predictor off),
data read only, never changed.

Both runs are 30 min, grid 8, focus point 27, a check every 60 s, maps at least 120 s apart; they started at a similar
SLM and box temperature on different days. Per run (REAL_7DEC runs): maps, mean focus eta, share of photos with
eta >= eta_good, share of the run spent mapping (maps only, and maps + checks = summary.json map_time_share_pct), checks,
and the SLM and box temperature at the first and last photo. Photos (eta, temperatures) come from steps.csv. Map times
and durations come from the lab database's maps table when the run is in it (the 2 Dec copy ends with the 2 Dec runs);
otherwise from the analyst's <run name>.json: the "focus around new map" re-map times plus the first map at
first_map_s, and the "lab time measure_map" finding. No AI is called. Writes numbers.json and plot 01 in REAL_7DEC
out_dir (summary.md there is written by hand).

python -m analysis.real_runs_7dec
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis import plots
from analysis.real_runs_2dec import read_db, steps_from_csv
from config import REAL_7DEC as SETTINGS


def maps_from_db(con, run_name: str) -> tuple[list[float], float] | None:
    """(map start times (k,) in s, lab time of all maps in s) from the maps table; None if the run is not there."""
    row = con.execute("SELECT id FROM runs WHERE name = ?", (run_name,)).fetchone()
    if row is None:
        return None
    rows = con.execute("SELECT t_s, duration_s FROM maps WHERE run_id = ? AND kind = 'measure' ORDER BY t_s",
                       (row["id"],)).fetchall()
    return [r["t_s"] for r in rows], sum(r["duration_s"] for r in rows)


def maps_from_findings(path: Path) -> tuple[list[float], float]:
    """(map start times (k,) in s, lab time of all maps in s) from the analyst's findings: the re-maps' times, the first
    map at first_map_s, and the measure_map lab time."""
    findings = json.loads(path.read_text())["findings"]
    remaps = [f["evidence"]["t_s"] for f in findings if f["kind"] == "focus around new map"]
    mapping = [f["value"] for f in findings if f["kind"] == "lab time measure_map"]
    return [SETTINGS["first_map_s"], *remaps], mapping[0]


def per_run(folder: Path, con) -> tuple[dict, dict]:
    """(the run's numbers, its plot curves: t_s, eta, eta_rel (n,), map_t_s (k,))."""
    steps = steps_from_csv(folder / "steps.csv")
    summary = json.loads((folder / "summary.json").read_text())
    map_t, map_s = maps_from_db(con, folder.name) or maps_from_findings(folder / f"{folder.name}.json")
    duration = float(steps["t_s"][-1])
    numbers = {"maps": len(map_t), "summary_json_maps": summary["maps"], "mean_eta": float(steps["eta"].mean()),
               f"share_eta_ge_{SETTINGS['eta_good']:g}_pct": float(100 * np.mean(steps["eta"] >= SETTINGS["eta_good"])),
               "map_share_pct_maps_only": 100 * map_s / duration,
               "map_share_pct_maps_and_checks": summary["map_time_share_pct"],
               "summary_json_map_time_share_pct": summary["map_time_share_pct"], "checks": summary["checks"],
               "slm_start_C": float(steps["slm_C"][0]), "slm_end_C": float(steps["slm_C"][-1]),
               "box_start_C": float(steps["box_C"][0]), "box_end_C": float(steps["box_C"][-1]), "map_times_s": map_t}
    first = float(np.median(steps["eta"][:SETTINGS["post_map_photos"]]))
    curves = {"t_s": steps["t_s"], "eta": steps["eta"], "eta_rel": steps["eta"] / first, "map_t_s": np.array(map_t)}
    return numbers, curves


def main() -> Path:
    """Read both runs, print and write the numbers and the plot; returns the output folder."""
    data, out = Path(SETTINGS["data_dir"]), Path(SETTINGS["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    con = read_db(data / SETTINGS["db"])
    numbers, curves = {}, {}
    for label, folder in SETTINGS["runs"].items():
        numbers[label], curves[label] = per_run(data / folder, con)
    con.close()

    good = f"share_eta_ge_{SETTINGS['eta_good']:g}_pct"
    for label, n in numbers.items():
        print(f"{label}: {n['maps']} maps, mean eta {n['mean_eta']:.1f}, eta >= {SETTINGS['eta_good']:g} in "
              f"{n[good]:.0f} % of photos, mapping {n['map_share_pct_maps_only']:.1f} % (maps only) / "
              f"{n['map_share_pct_maps_and_checks']:.1f} % (maps + checks), {n['checks']} checks, SLM "
              f"{n['slm_start_C']:.2f} -> {n['slm_end_C']:.2f} C, box {n['box_start_C']:.2f} -> {n['box_end_C']:.2f} C")
    slm = [n["slm_start_C"] for n in numbers.values()]
    box = [n["box_start_C"] for n in numbers.values()]
    box_text = f"{min(box):.1f}" if f"{min(box):.1f}" == f"{max(box):.1f}" else f"{min(box):.1f}-{max(box):.1f}"
    png = plots.plot_real_runs_eta(
        curves, out / "01_eta_vs_time_ai_vs_rules.png",
        "Real Map agent runs: AI (Gemini, 2 Dec) vs rules (7 Dec): focus η (top) and η / median of the first "
        f"{SETTINGS['post_map_photos']} photos\nevery new map dotted (first map at t = 0 included); similar start: SLM "
        f"{min(slm):.1f}-{max(slm):.1f} °C, box {box_text} °C", SETTINGS["dpi"])
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print(f"saved {png}, {out / 'numbers.json'}")
    return out


if __name__ == "__main__":
    main()
