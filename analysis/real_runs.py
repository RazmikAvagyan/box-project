"""
real_runs.py - compare real Map agent runs (agents/map_agent/real_run.py): four plots and a table from a list of run folders.

Read only: steps.csv and summary.json of each folder, and the runs' maps, checks and notes in the lab database (the
lab_state.sqlite found in a folder above the run folder, or --db; opened immutable). No device and no AI is used.
Writes to --out: 01_eta.png, 02_check.png, 03_temperatures.png, 04_map_ageing.png, table.csv, table.md (the same table for a
report) and details.json (every map, limit change, AI decision and missed box reading). A report.md there is written
by hand and never touched.

The limit "map is too old" is not stored in the database. It is computed as the agent does it (check_threshold, then
stale_share x median of the last fresh_n new-map checks) with this project's config.py, and compared with every decision in
the notes; a decision that does not fit is printed (then the lab PC used other settings).

python -m analysis.real_runs <run folder> <run folder> ... --out results/analysis/<name>
python -m analysis.real_runs --test
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from agents.core.brain import rules_plan
from analysis import plots
from config import AGENT_LOOP, BASELINE
from real_lab import room as rooms

plt = plots.plt
SETTINGS = {
    "skip_s": 900,                 # s, "without the first 15 minutes"
    "ageing_check": 0.85,          # a map's age and SLM change are compared when its check falls to this (about the later limit)
    "colors": ["#257de0", "#f47230", "#00b894", "#6a4ce2"],   # one per run, in order (readable for colour-blind people)
    "font_size": 18,               # points, for a presentation
    "width_in": 14,                # inches
    "dpi": 200,
    "temperature_margin_C": 0.05,  # C, space above and below the curves in plot 3
}
DARK, GREY = "#191919", "#666666"


def find_db(folder: Path) -> Path:
    """The lab_state.sqlite in the nearest folder above the run folder."""
    for parent in folder.resolve().parents:
        if (parent / "lab_state.sqlite").exists():
            return parent / "lab_state.sqlite"
    raise FileNotFoundError(f"no lab_state.sqlite above {folder}: give it with --db")


def limit_steps(fresh: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """(time in s, limit from then on), oldest first, from the (time, check) of every new map that was checked."""
    steps, n = [(0.0, BASELINE["check_threshold"])], AGENT_LOOP["fresh_n"]
    for k in range(n, len(fresh) + 1):
        median = float(np.median([check for _, check in fresh[k - n:k]]))
        steps.append((fresh[k - 1][0], AGENT_LOOP["stale_share"] * median))
    return steps


def limit_at(steps: list[tuple[float, float]], t: float) -> float:
    """The limit at time t (s)."""
    return [limit for start, limit in steps if start <= t][-1]


def crossing(t: np.ndarray, values: np.ndarray, level: float) -> float | None:
    """Time at which values (n,) first fall from >= level to below it (linear between two points); None if never."""
    for t0, t1, v0, v1 in zip(t, t[1:], values, values[1:]):
        if v0 >= level > v1:
            return float(t0 + (t1 - t0) * (v0 - level) / (v0 - v1))
    return None


def read_run(folder: Path, db: Path | None, number: int) -> dict:
    """Everything one run needs: label, summary, steps (dict of (n,) arrays), maps, checks, limit, decisions, missed reads."""
    summary = json.loads((folder / "summary.json").read_text())
    with open(folder / "steps.csv") as f:
        rows = list(csv.DictReader(f))
    steps = {key: np.array([float(r[key]) if r[key] else np.nan for r in rows])
             for key in ("t_s", "eta", "slm_C", "box_C", "room_C", "room_probe_C") if key in rows[0]}
    # room_C is the internal sensor; the main one (REAL_BOX room_sensor) is shown, in runs from before 2026-12-25 the
    # internal one, because their files have no other.
    room_name, steps["room_main_C"] = rooms.curves(steps["room_C"], steps.get("room_probe_C"))[0]
    con = sqlite3.connect(f"file:{db or find_db(folder)}?mode=ro&immutable=1", uri=True)
    ids = con.execute("SELECT id FROM runs WHERE name = ?", (folder.name,)).fetchall()
    if len(ids) != 1:
        raise ValueError(f"{len(ids)} runs named {folder.name} in the database, expected 1")
    ask = lambda sql: con.execute(sql, ids[0]).fetchall()
    maps = ask("SELECT t_s, duration_s FROM maps WHERE run_id = ? AND kind = 'measure' ORDER BY t_s")
    checks = ask("SELECT t_s, correlation, duration_s FROM maps WHERE run_id = ? AND kind = 'check' ORDER BY t_s")
    notes = ask("SELECT t_s, text FROM notes WHERE run_id = ? AND text NOT LIKE 'step:%' ORDER BY t_s, rowid")
    good_t = [t for t, in ask("SELECT t_s FROM temperatures WHERE run_id = ? ORDER BY t_s")]
    con.close()

    brain = summary["brain"]
    run = {"name": folder.name, "room_name": room_name, "label": f"Run {number} ({'rules' if brain == 'rules' else 'AI, ' + brain.capitalize()})",
           "summary": summary, "steps": steps, "map_t": np.array([t for t, _ in maps]), "map_s": sum(d for _, d in maps),
           "check_t": np.array([c[0] for c in checks]), "check": np.array([c[1] for c in checks]),
           "check_s": sum(c[2] for c in checks)}
    last_check = lambda t: checks[max(i for i, c in enumerate(checks) if c[0] <= t)][1]
    run["fresh"] = [(t, last_check(t)) for t, text in notes if text.startswith("verify: new map check")]
    run["limit"] = limit_steps(run["fresh"])
    run["decisions"] = decisions(notes, last_check, run["limit"])
    missed = [t for t, text in notes if text.startswith("box read missed")]
    # The miss that ends a run has no note of its own; newer runs have the exact number in summary.json.
    run["missed_t"], run["missed"] = missed, summary.get("box_reads_missed", len(missed))
    run["longest_gap_s"] = summary.get("box_longest_gap_s")
    if missed and run["longest_gap_s"] is None and len(good_t) > 1:
        run["longest_gap_s"] = float(max(b - a for a, b in zip(good_t, good_t[1:]) if any(a < t <= b for t in missed)))
    run["ageing"] = [map_ageing(run, k) for k in range(len(maps))]
    return run


def decisions(notes: list[tuple[float, str]], last_check, limit: list[tuple[float, float]]) -> list[dict]:
    """One dict per scheduled check: time, check, limit, whether the agent called the map stale, the brain's plan (AI only),
    the rules' plan for the same problems, and refused actions."""
    out = []
    for t, text in notes:
        if text.startswith("monitor: check"):
            out.append({"t_s": t, "check": last_check(t), "limit": limit_at(limit, t), "stale": False, "ai_plan": None,
                        "ai_reason": None, "rules_plan": [], "refused": []})
        elif not out:
            continue
        elif text.startswith("diagnose: "):
            problems = text.removeprefix("diagnose: ").split(", ")
            out[-1].update(stale="map stale" in problems, rules_plan=[name for name, _ in rules_plan(problems)])
        elif match := re.match(r"plan \(\w+\): (.*?) because (.*)", text, re.DOTALL):
            names = re.sub(r"\([^)]*\)", "", match[1])
            out[-1].update(ai_plan=[] if names == "no action" else names.split(", "), ai_reason=match[2])
        elif text.startswith("safety: refused"):
            out[-1]["refused"].append(text.removeprefix("safety: "))
    return out


def map_ageing(run: dict, k: int) -> dict:
    """Map k: its checks with their age (s) and SLM change since the map (C, (n,) arrays), the last check, and the age and the
    SLM change when the check falls to ageing_check (None if it never did, or the map was bad from the start)."""
    slm = lambda t: np.interp(t, run["steps"]["t_s"], run["steps"]["slm_C"])
    t_map = run["map_t"][k]
    t_next = run["map_t"][k + 1] if k + 1 < len(run["map_t"]) else np.inf
    use = (run["check_t"] > t_map) & (run["check_t"] < t_next)
    t, check = run["check_t"][use], run["check"][use]
    down = crossing(t, check, SETTINGS["ageing_check"])
    end = min(t_next, run["steps"]["t_s"][-1])
    return {"t_s": float(t_map), "life_s": float(end - t_map), "age_s": t - t_map, "check": check, "dslm_C": slm(t) - slm(t_map),
            "slm_rate_C_per_h": float((slm(end) - slm(t_map)) / (end - t_map) * 3600),
            "age_at_level_s": None if down is None else down - float(t_map),
            "dslm_at_level_C": None if down is None else float(slm(down) - slm(t_map))}


def table(run: dict) -> dict[str, str]:
    """The run's column of the table: row name -> text."""
    s, eta, late = run["summary"], run["steps"]["eta"], run["steps"]["t_s"] >= SETTINGS["skip_s"]
    slm, gaps = run["steps"]["slm_C"], np.diff(run["map_t"])
    mean_std = lambda v: f"{v.mean():.1f} ± {v.std(ddof=1):.1f}" if len(v) > 1 else "-"
    lab_s, duration = run["map_s"] + run["check_s"], run["steps"]["t_s"][-1]
    gap = f" (longest gap {run['longest_gap_s']:.0f} s)" if run["missed"] and run["longest_gap_s"] else ""
    return {"Focus η, whole run (mean ± standard deviation)": mean_std(eta),
            f"Focus η, without the first {SETTINGS['skip_s'] / 60:.0f} min": mean_std(eta[late]),
            "Number of maps": str(len(run["map_t"])),
            "Mean time between maps (min)": f"{gaps.mean() / 60:.1f}" if len(gaps) else "-",
            "Number of checks": str(len(run["check"])),
            "Median check": f"{np.median(run['check']):.3f}", "Lowest check": f"{run['check'].min():.3f}",
            "Time on maps + checks (s)": f"{run['map_s']:.0f} + {run['check_s']:.0f} = {lab_s:.0f} ({100 * lab_s / duration:.1f} %)",
            "SLM temperature, start to end (°C)": f"{slm[0]:.2f} to {slm[-1]:.2f} ({slm[-1] - slm[0]:+.2f})",
            "AI calls (failed)": f"{s['ai_calls']} ({s['ai_errors']})",
            "Missed box readings": f"{run['missed']}{gap}"}


def panels(n: int, height: float, sharey: bool = True) -> tuple:
    """A figure with n panels under each other and one time axis."""
    fig, axes = plt.subplots(n, 1, figsize=(SETTINGS["width_in"], height), sharex=True, sharey=sharey, layout="constrained",
                             squeeze=False)
    for ax in axes[:, 0]:
        ax.grid(alpha=plots.GRID_ALPHA)
    axes[-1, 0].set_xlabel("time since the start of the run (min)")
    return fig, axes[:, 0]


def legend(fig, handles: list, ncol: int = 3) -> None:
    """One legend under the panels."""
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False)


def map_lines(ax, run: dict) -> None:
    """A dashed line at every new map."""
    for t in run["map_t"]:
        ax.axvline(t / 60, color=GREY, linestyle="--", linewidth=1.8, zorder=1)


MAP_KEY = Line2D([], [], color=GREY, linestyle="--", linewidth=1.8, label="new map")


def plot_eta(runs: list[dict], path: Path) -> Path:
    """Plot 1: eta of every focus photo over time, one panel per run."""
    fig, axes = panels(len(runs), 1.5 + 4 * len(runs))
    fig.suptitle("Focus enhancement η over time")
    for ax, run, color in zip(axes, runs, SETTINGS["colors"]):
        ax.plot(run["steps"]["t_s"] / 60, run["steps"]["eta"], "-o", color=color, linewidth=2, markersize=5)
        map_lines(ax, run)
        ax.set_title(f"{run['label']}: {len(run['map_t'])} maps, mean η {run['steps']['eta'].mean():.1f}", loc="left")
        ax.set_ylabel("focus η")
    legend(fig, [Line2D([], [], color=GREY, marker="o", label="focus photo (every 30 s)"), MAP_KEY])
    return plots._save(fig, path, SETTINGS["dpi"])


def plot_check(runs: list[dict], path: Path) -> Path:
    """Plot 2: the map check over time with the limit in use, one panel per run; the line breaks at every new map."""
    fig, axes = panels(len(runs), 1.8 + 4 * len(runs))
    fig.suptitle("Map check over time: how well the map still predicts the camera image")
    refused = False
    for ax, run, color in zip(axes, runs, SETTINGS["colors"]):
        for m in run["ageing"]:
            ax.plot((m["t_s"] + m["age_s"]) / 60, m["check"], "-o", color=color, linewidth=2, markersize=8)
        map_lines(ax, run)
        t, level = zip(*run["limit"], (run["steps"]["t_s"][-1], run["limit"][-1][1]))
        ax.step(np.array(t) / 60, level, where="post", color=DARK, linewidth=2.5)
        for d in run["decisions"]:
            if d["refused"]:
                refused = True
                ax.plot(d["t_s"] / 60, d["check"], "X", color=DARK, markersize=15, markeredgecolor="white", zorder=4)
        ax.set_title(run["label"], loc="left")
        ax.set_ylabel("map check")
    keys = [Line2D([], [], color=GREY, marker="o", markersize=8, label="map check"), MAP_KEY,
            Line2D([], [], color=DARK, linewidth=2.5, label="limit: map is too old below it")]
    if refused:
        keys.append(Line2D([], [], color=DARK, marker="X", markersize=12, linestyle="", label="new map refused: last one too recent"))
    legend(fig, keys, ncol=2)
    return plots._save(fig, path, SETTINGS["dpi"])


def plot_temperatures(runs: list[dict], path: Path) -> Path:
    """Plot 3: SLM, box and room temperature, one panel each with the same height in C, all runs in every panel; the time
    with missed box readings is shaded in the box panel."""
    fig, axes = panels(3, 13, sharey=False)
    fig.suptitle("Temperatures over time (all three panels cover the same number of degrees)")
    names = [r["room_name"] for r in runs]
    keys = [("slm_C", "SLM"), ("box_C", "box"), ("room_main_C", names[0] if len(set(names)) == 1 else "room")]
    if len(set(names)) > 1:
        axes[2].set_title("room sensor: " + ", ".join(f"run {k + 1} {name[6:-1]}" for k, name in enumerate(names)), loc="left")
    ranges = {}
    for key, _ in keys:
        values = np.concatenate([r["steps"][key] for r in runs])
        values = values[np.isfinite(values)]                 # a sensor without any value: an empty panel
        ranges[key] = (values.min(), values.max()) if values.size else (0.0, 0.0)
    half = max(hi - lo for lo, hi in ranges.values()) / 2 + SETTINGS["temperature_margin_C"]
    handles = [Line2D([], [], color=c, linewidth=3, label=r["label"]) for r, c in zip(runs, SETTINGS["colors"])]
    for ax, (key, name) in zip(axes, keys):
        for k, (run, color) in enumerate(zip(runs, SETTINGS["colors"])):
            style = "--" if key == "room_main_C" and k else "-"       # the room is often equal in two runs: both stay visible
            ax.plot(run["steps"]["t_s"] / 60, run["steps"][key], style, color=color, linewidth=3)
        ax.set_ylim(sum(ranges[key]) / 2 - half, sum(ranges[key]) / 2 + half)
        ax.set_ylabel(f"{name} (°C)")
    for run, color in zip(runs, SETTINGS["colors"]):
        if run["missed_t"]:
            axes[1].axvspan(run["missed_t"][0] / 60, run["missed_t"][-1] / 60, color=color, alpha=0.3, linewidth=0)
            handles.append(plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.3, linewidth=0,
                                         label=f"{run['label'].split(' (')[0]}: box readings missed (old value shown)"))
    legend(fig, handles)
    return plots._save(fig, path, SETTINGS["dpi"])


def average_ageing(maps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(ages (s), mean check) of several maps, (n,) each, interpolated between their checks; only over the ages where every
    map has data, so that no map joins or leaves the average."""
    start, end = max(m["age_s"][0] for m in maps), min(m["age_s"][-1] for m in maps)
    ages = np.linspace(start, max(start, end), 200)
    return ages, np.mean([np.interp(ages, m["age_s"], m["check"]) for m in maps], axis=0)


def name_line(ax, text: str, color: str, line: tuple[np.ndarray, np.ndarray], curves: list, taken: list) -> None:
    """Write text next to line (x, y), at the place near it that crosses the fewest curves [(x, y), ...] and no box in taken
    (display coordinates; the new text's box is added). The axis limits must be final."""
    dense = [ax.transData.transform(np.column_stack([np.interp(np.linspace(0, len(x) - 1, 1500), np.arange(len(x)), v)
                                                     for v in (x, y)])) for x, y in curves]
    points, best = np.vstack(dense), None
    label = ax.text(0, 0, text, color=color, fontweight="bold", va="center", zorder=5,
                    path_effects=[withStroke(linewidth=5, foreground="white")])
    size = label.get_window_extent()
    frame = ax.get_window_extent()
    for share in (1.0, 0.75, 0.5, 0.25):                     # the end of the line first
        k = int(share * (len(line[0]) - 1))
        x0, y0 = ax.transData.transform((line[0][k], line[1][k]))
        for gap in (0.8, 1.2, 1.8, 2.5):                     # in text heights
            for side_x, side_y in ((1, 0), (1, 1), (1, -1), (0, 1), (0, -1), (-1, 1), (-1, -1)):
                x = x0 + side_x * (size.width / 2 + (gap * size.height if side_y == 0 else 0))
                y = y0 + side_y * gap * size.height
                box = (x - size.width / 2 - 6, y - size.height / 2 - 4, x + size.width / 2 + 6, y + size.height / 2 + 4)
                if box[0] < frame.x0 or box[2] > frame.x1 or box[1] < frame.y0 or box[3] > frame.y1:
                    continue
                if any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken):
                    continue
                hits = np.sum((points[:, 0] > box[0]) & (points[:, 0] < box[2]) & (points[:, 1] > box[1]) & (points[:, 1] < box[3]))
                score = hits + 20 * gap + 10 * (1 - share)
                if best is None or score < best[0]:
                    best = (score, x, y, box)
    if best is None:                                         # no free place at all: at the end of the line
        label.set_position((line[0][-1], line[1][-1]))
        return
    label.set_position(ax.transData.inverted().transform(best[1:3]))
    label.set_ha("center")
    taken.append(best[3])


def warming_text(runs: list[dict]) -> str:
    """One sentence with the SLM temperature change of every run, start to end."""
    change = [round(float(r["steps"]["slm_C"][-1] - r["steps"]["slm_C"][0]), 2) for r in runs]
    names = [f"run {k + 1}" for k in range(len(runs))]
    if len(runs) == 2 and change[0] != change[1] and min(change) >= 0:
        more = int(change[1] > change[0])
        return (f"The SLM warmed more in {names[more]} ({change[more]:+.2f} °C) than in {names[1 - more]} "
                f"({change[1 - more]:+.2f} °C).")
    return "SLM temperature change: " + ", ".join(f"{name} {c:+.2f} °C" for name, c in zip(names, change)) + "."


def plot_ageing(runs: list[dict], path: Path) -> Path:
    """Plot 4: check against the map's age; a thin light line per map (without each run's first map), a thick line per run:
    the average of its maps without the first and the last one (cut off by the end of the run), up to the age that all of
    them reached. With fewer than 2 maps for the average, the run's name stands at its longest thin line."""
    fig, ax = plt.subplots(figsize=(SETTINGS["width_in"], 8.5), layout="constrained")
    ax.set_title("How fast a map gets old")
    curves, named = [], []
    for run, color in zip(runs, SETTINGS["colors"]):
        maps = [m for m in run["ageing"][1:] if len(m["check"])]
        for m in maps:
            curves.append((m["age_s"] / 60, m["check"]))
            ax.plot(*curves[-1], color=color, linewidth=1.5, alpha=0.4)
        full = [m for m in run["ageing"][1:-1] if len(m["check"])]
        if len(full) >= 2:
            ages, check = average_ageing(full)
            named.append((run["label"], color, (ages / 60, check)))
            ax.plot(ages / 60, check, color=color, linewidth=6, solid_capstyle="round", zorder=3)
        elif maps:
            longest = max(maps, key=lambda m: m["age_s"][-1])
            named.append((run["label"], color, (longest["age_s"] / 60, longest["check"])))
    ax.margins(x=0.03, y=0.1)
    ax.grid(alpha=plots.GRID_ALPHA)
    ax.set_xlabel("age of the map (min)")
    ax.set_ylabel("map check")
    fig.supxlabel("Thin line: one map. Thick line: average, without the first and the last map of each run.\n"
                  + warming_text(runs), fontsize=0.75 * SETTINGS["font_size"], color=GREY)
    fig.canvas.draw()                                        # the layout is final: places in pixels are right
    taken = []
    for text, color, line in named:
        name_line(ax, text, color, line, curves + [n[2] for n in named], taken)
    return plots._save(fig, path, SETTINGS["dpi"])


def details(run: dict) -> dict:
    """The numbers behind the report, ready for JSON."""
    plain = lambda v: v.round(4).tolist() if isinstance(v, np.ndarray) else v
    asked = [d for d in run["decisions"] if d["ai_plan"] is not None]
    return {"run_name": run["name"], "limit_from_t_s": run["limit"], "scheduled_checks": len(run["decisions"]),
            "decisions_that_do_not_fit_the_limit": [d for d in run["decisions"] if d["stale"] != (d["check"] < d["limit"])],
            "stale_decisions": [d for d in run["decisions"] if d["stale"]], "ai_asked": len(asked),
            "ai_asked_when_not_stale": sum(not d["stale"] for d in asked),
            "ai_differs_from_rules": sum(d["ai_plan"] != d["rules_plan"] for d in asked),
            "missed_box_reads_s": [run["missed_t"][0], run["missed_t"][-1]] if run["missed_t"] else [],
            "maps": [{key: plain(v) for key, v in m.items()} for m in run["ageing"]]}


def main(folders: list[Path], out: Path, db: Path | None = None) -> list[dict]:
    """Read the runs, write plots, table and details to out, print the table and the checks; returns the runs."""
    if len(folders) > len(SETTINGS["colors"]):
        raise ValueError(f"at most {len(SETTINGS['colors'])} runs in one comparison")
    runs = [read_run(Path(folder), db, i + 1) for i, folder in enumerate(folders)]
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": SETTINGS["font_size"]}):
        for draw, name in [(plot_eta, "01_eta.png"), (plot_check, "02_check.png"),
                           (plot_temperatures, "03_temperatures.png"), (plot_ageing, "04_map_ageing.png")]:
            print(f"saved {draw(runs, out / name)}")
    columns = [table(run) for run in runs]
    rows = [["", *(run["label"] for run in runs)]] + [[key, *(c[key] for c in columns)] for key in columns[0]]
    with open(out / "table.csv", "w", newline="", encoding="utf-8-sig") as f:     # -sig: Excel shows η, ± and ° correctly
        csv.writer(f).writerows(rows)
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    text = "\n".join([lines[0], "|" + "---|" * len(rows[0]), *lines[1:]]) + "\n"
    (out / "table.md").write_text(text, encoding="utf-8")
    print(text)
    facts = [details(run) for run in runs]
    (out / "details.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    for run, d in zip(runs, facts):
        print(f"{run['label']}: limit " + ", ".join(f"{v:.3f} from {t:.0f} s" for t, v in run["limit"])
              + f"; {len(d['decisions_that_do_not_fit_the_limit'])} of {d['scheduled_checks']} decisions do not fit it")
        print(f"  AI asked {d['ai_asked']} times ({d['ai_asked_when_not_stale']} with a good map), "
              f"{d['ai_differs_from_rules']} plans differ from the rules")
        for m in d["maps"]:
            level = "never" if m["age_at_level_s"] is None else f"{m['age_at_level_s']:.0f} s, SLM {m['dslm_at_level_C']:+.3f} C"
            print(f"  map at {m['t_s']:5.0f} s, used {m['life_s']:5.0f} s, SLM {m['slm_rate_C_per_h']:+.2f} C/h, checks "
                  f"{m['check'][0] if m['check'] else float('nan'):.3f} ... {m['check'][-1] if m['check'] else float('nan'):.3f}, "
                  f"falls to {SETTINGS['ageing_check']:g} after: {level}")
    return runs


def self_test() -> None:
    """The limit and crossing by hand, then an invented AI run of 10 min in a temporary folder: every file is written, a plan
    that differs from the rules, a refused map and two missed box readings are found."""
    from agents.core.state import LabState
    share, first = AGENT_LOOP["stale_share"], BASELINE["check_threshold"]
    steps = limit_steps([(10, 0.9), (20, 0.94), (30, 0.92), (40, 0.96)])
    assert [t for t, _ in steps] == [0.0, 30, 40] and np.allclose([v for _, v in steps], [first, share * 0.92, share * 0.94])
    assert limit_at(steps, 29) == first and limit_at(steps, 30) == steps[1][1]
    assert np.isclose(crossing(np.array([0, 10.0]), np.array([0.9, 0.8]), 0.85), 5)
    assert crossing(np.array([0, 10.0]), np.array([0.8, 0.7]), 0.85) is None
    ages, check = average_ageing([{"age_s": np.array([0.0, 100]), "check": np.array([0.9, 0.8])},
                                  {"age_s": np.array([10.0, 60]), "check": np.array([1.0, 0.9])}])
    assert ages[0] == 10 and ages[-1] == 60 and np.allclose(check[[0, -1]], [(0.89 + 1.0) / 2, (0.84 + 0.9) / 2])
    warmed = lambda *changes: [{"steps": {"slm_C": np.array([29.0, 29.0 + c])}} for c in changes]
    assert warming_text(warmed(0.2, 0.5)) == "The SLM warmed more in run 2 (+0.50 °C) than in run 1 (+0.20 °C)."
    assert warming_text(warmed(0.2, 0.5, -0.1)) == "SLM temperature change: run 1 +0.20 °C, run 2 +0.50 °C, run 3 -0.10 °C."
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "real_box" / "agent_runs" / "real_agent_gemini_invented"
        folder.mkdir(parents=True)
        state = LabState(str(Path(tmp) / "lab_state.sqlite"))
        run_id = state.start_run(folder.name, 0, {})
        note = lambda t, text: state.add_note(run_id, t, "map_agent", "info", text)
        for t in (0, 300):
            state.add_map(run_id, t, "measure", None, 8.0)
        for t, check in [(60, 0.9), (100, 0.7), (200, 0.6), (309, 0.95), (500, 0.9)]:
            state.add_map(run_id, t, "check", check, 1.5)
            note(t + 1, "verify: new map check 0.950" if t == 309 else f"monitor: check {check:.3f}, box stable")
            if check < first:
                note(t + 2, "diagnose: map stale")
                note(t + 3, "plan (gemini): " + ("no action because wait" if t == 200 else "measure_map because it is old"))
            if t == 100:
                note(t + 4, "safety: refused measure_map because the last map is only 100 s old (< 120 s)")
        for t in (400, 420):
            note(t, "box read missed (1 in a row): timed out")
        for t in (0, 390, 430, 600):
            state.add_temperature(run_id, t, 23.0, 23.0, 20.0, 0)
        state.commit()
        with open(folder / "steps.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "eta", "slm_C", "box_C", "room_C", "room_probe_C"])
            writer.writerows([t, 40 - t / 100, 29 + t / 6000, 23, "" if t < 300 else 23.8, "" if t < 300 else 21.3]
                             for t in range(30, 601, 30))
        (folder / "summary.json").write_text(json.dumps({"brain": "gemini", "ai_calls": 2, "ai_errors": 0}))
        out = Path(tmp) / "out"
        run = main([folder], out)[0]
        assert run["steps"]["room_main_C"][-1] == {"probe": 21.3, "internal": 23.8}[rooms.main_sensor()]
        d = json.loads((out / "details.json").read_text(encoding="utf-8"))[0]
        assert d["ai_asked"] == 2 and d["ai_differs_from_rules"] == 1 and d["ai_asked_when_not_stale"] == 0
        assert not d["decisions_that_do_not_fit_the_limit"] and len(d["stale_decisions"][0]["refused"]) == 1
        assert run["missed"] == 2 and run["longest_gap_s"] == 40 and len(d["maps"]) == 2
        assert {f.name for f in out.iterdir()} == {"01_eta.png", "02_check.png", "03_temperatures.png", "04_map_ageing.png",
                                                   "table.csv", "table.md", "details.json"}
    print("real_runs.py self-test passed (invented run, temporary folder)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
        sys.exit(0)
    parser = argparse.ArgumentParser(description="Compare real Map agent runs: plots and a table (read only)")
    parser.add_argument("folders", nargs="+", type=Path, help="run folders with steps.csv and summary.json")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--db", type=Path, default=None, help="lab database (default: lab_state.sqlite above the run folder)")
    args = parser.parse_args()
    main(args.folders, args.out, args.db)
