"""
real_run.py - the real AI test: the Map agent (the same code as in the simulation) on the real optics, the box only read.

The Map agent works on SafeLab(RealLab): the real SLM, camera and laser (laser switched on by hand), the box and room
temperatures only read (REAL_BOX read_only: box writes are refused). Every step_s it takes one focus photo at
focus_point; its loop runs every check_every_s (and on a watchdog alarm) and decides with its brain (REAL_AGENT_RUN
brain: an AI provider, or "rules" for the baseline). Everything goes into the lab database under the run name
real_agent_<brain>_<date_time>, or real_agent_<brain>_<label>_<date_time> with --label (actions, AI decisions with their reasons, focus etas, maps, checks, thermometer rows, a
step note with the SLM, box and room temperatures). One line per step is printed; Ctrl+C or an error (e.g. the box
missing max_box_misses reads in a row) stops the run cleanly (SLM blanked and closed, camera closed) and the analysis
still runs on what was recorded; summary.json says how it stopped (stopped_by "completed", "ctrl_c" or "error: ...")
and the exit code is 1 after an error.

Start check, printed before the first map: the box, room and SLM temperatures. With --expect_box_C / --expect_slm_C a
reading more than start_tolerance_C away gives a warning and a y/N question (--yes skips it); "N" stops before the
first map (stopped_by "declined at start check"). The start values go into summary.json.

Afterwards: the data analyst (same brain) on the run, the Scientist's review (same brain), and one plot (eta over time
with the maps and checks, the checks, the temperatures), in results/real_box/agent_runs/<run name>/ (fake devices:
results/hardware_test_fake/agent_runs/), with steps.csv and usage.json (AI calls and tokens of the Map agent's brain).

A missed box read reuses the last good value: the step's line then says "(old, N s)" after the box temperature,
steps.csv has the reading's age in box_age_s (0 = live; runs before 2026-12-24 have no such column), and summary.json
and the text at the end give the missed reads (box_reads_missed) and the longest gap (box_longest_gap_s).

Both room sensors are saved: room_C is always the internal one, room_probe_C (last column, since 2026-12-25) the external
probe. summary.json says which was the main one (room_sensor, REAL_BOX); it is printed first, the other in brackets.

python -m agents.map_agent.real_run                        the AI run on the lab PC (REAL_AGENT_RUN settings)
python -m agents.map_agent.real_run --brain rules          the rules baseline
python -m agents.map_agent.real_run --brain rules --label box_open --expect_box_C 22.4   named run with a start check
python -m agents.map_agent.real_run --no_cooling            start although the box's own control is "off" (else it stops at once)
python -m agents.map_agent.real_run --fake --brain fake --duration_s 120   at home: fake devices, stand-in box, no network
python -m agents.map_agent.real_run --test                 self-test: the stand-in box goes down mid-run (temp folders)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from langchain_core.callbacks import get_usage_metadata_callback

from agents.core import brain as brains
from agents.core.human import Human
from agents.core.state import LabState
from agents.map_agent.loop import MapTask
from agents.map_agent.safety import SafetyCheck
from agents.map_agent.watchdog import Watchdog
from agents.reporting import data_analyst, scientist
from analysis import plots
from config import REAL_AGENT_RUN as SETTINGS
from config import HARDWARE, REAL_BOX, STATE
from real_lab import device_lock, hardware, stand_in
from real_lab import room as rooms
from real_lab.hardware import FakeSLM
from real_lab.lab import OFF_AT_START, RealLab, mode_at_start


def step_line(step: dict) -> str:
    """One printed line per step; an old box reading (box_age_s > 0) is marked with its age."""
    fmt = lambda v, f: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, f)
    old = f" (old, {step['box_age_s']:.0f} s)" if step["box_age_s"] else ""
    return (f"t {step['t_s']:6.0f} s  eta {step['eta']:6.1f}  check {fmt(step['last_check'], '.3f')}  map age "
            f"{fmt(step['map_age_s'], '.0f')} s  SLM {fmt(step['slm_C'], '.2f')} C  box {fmt(step['box_C'], '.2f')} C{old}  "
            f"room {rooms.text(step['room_C'], step['room_probe_C'], ' C')}  agent: {step['action']}")


class StartDeclined(Exception):
    """The start check warned and the answer was not "y"."""


def label_arg(text: str) -> str:
    """--label: letters, digits and underscores only (it goes into the folder name)."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", text):
        raise argparse.ArgumentTypeError(f"label {text!r}: use letters, digits and underscores only")
    return text


def start_check(start: dict, expect_box_C: float | None, expect_slm_C: float | None,
                tolerance_C: float) -> list[str]:
    """Warnings for the start readings (box_C, slm_C in C, None if unknown) that differ from the expected values by
    more than tolerance_C; an empty list if all is well or nothing is expected."""
    warnings = []
    for name, key, expected in (("box", "box_C", expect_box_C), ("SLM", "slm_C", expect_slm_C)):
        if expected is None:
            continue
        value = start[key]
        if value is None:
            warnings.append(f"{name} temperature unknown, expected {expected:.2f} C")
        elif abs(value - expected) > tolerance_C:
            warnings.append(f"{name} temperature {value:.2f} C, expected {expected:.2f} C "
                            f"(differs by {value - expected:+.2f} C, more than {tolerance_C:g} C)")
    return warnings


def run(brain: str, duration_s: float, fake: bool | None, state_path: str = STATE["db_path"],
        map_L_ratio: int = SETTINGS["map_L_ratio"], phase_scale: float = HARDWARE["slm_phase_scale"],
        label: str | None = None, expect_box_C: float | None = None, expect_slm_C: float | None = None,
        start_tolerance_C: float = SETTINGS["start_tolerance_C"], yes: bool = False,
        no_cooling: bool = False) -> tuple[Path | None, str]:
    """One run; returns (its output folder, how it stopped: "completed", "ctrl_c", "declined at start check" or
    "error: ..."). A box whose own control is "off" is an error at the start (folder None), unless no_cooling is wanted. map_L_ratio and phase_scale: this run's map patterns per input and SLM phase scale (the hardware
    settings passed to RealLab). label: added to the run name; expect_box_C / expect_slm_C: the start check (C),
    yes: no y/N question on a start warning."""
    s = SETTINGS
    fake_box = fake is True                              # --fake: the stand-in box and room on 127.0.0.1
    run_name = (f"real_agent_{brain}_" + (f"{label}_" if label else "") + f"{datetime.now():%Y-%m-%d_%H-%M}"
                + ("_fake" if fake_box else ""))
    server = None
    if fake_box:
        server, box_url, room_url = stand_in.start(s["stand_in_box_C"], s["stand_in_target_C"], s["stand_in_room_C"],
                                                   s["stand_in_probe_C"])
    else:
        box_url, room_url = REAL_BOX["url"], REAL_BOX["room_url"]
    if mode_at_start(box_url) == "off":
        print(f"{'note' if no_cooling else 'NOT STARTED'}: {OFF_AT_START}."
              + ("" if no_cooling else " Switch it on first (chatbot or the box's page), or add --no_cooling for a run without cooling."))
        if not no_cooling:
            if server is not None:
                server.shutdown()
                server.server_close()
            return None, "error: the box's own control is off"
    state = LabState(state_path)
    for key in brains.USAGE:
        brains.USAGE[key] = 0
    hardware = {"slm_macro_grid": s["grid"], "map_L_ratio": map_L_ratio, "slm_phase_scale": phase_scale,
                **({"fake_drift_tau_s": s["fake_drift_tau_s"]} if fake_box else {})}
    lab = RealLab(state, run_name, box_url, room_url, hardware_settings=hardware, fake_hardware=fake)
    task = MapTask(lab, state, brain, s["switches"], Human(s["human_mode"]), None, s["check_every_s"], s["focus_point"])
    lab.actor = task.name
    # This run only: a shorter map gap for the fast real drift, no "box off target" alarm (box read only, not controlled)
    if task.agent.safety is not None:                    # a helper switched off stays off
        task.agent.safety = SafetyCheck(state, lab.run_id, {"min_map_gap_s": s["min_map_gap_s"]})
    if task.agent.watchdog is not None:
        task.agent.watchdog = Watchdog(state, lab.run_id, off=s["watchdog_off"])
    steps, kind, stopped_by, start = [], "real", "completed", None
    print(f"run {run_name}: " + (f"label {label}, " if label else "") + f"brain {brain}, grid {s['grid']} (N {lab.N}), "
          f"L = {map_L_ratio} N, phase scale {phase_scale:g}, focus point {s['focus_point']} every {s['step_s']} s, "
          f"check every {s['check_every_s']} s, maps at least {s['min_map_gap_s']} s apart, alarms off: {', '.join(s['watchdog_off']) or 'none'}, {duration_s / 60:.0f} min. "
          "Laser is switched on by hand. Wear goggles. Ctrl+C stops the run.")
    try:
        lab.open_hardware()                              # SLM and camera, warm-up (the first map would open them)
        reading = lab.get_temperature()
        start = {"box_C": reading["kalman"], "room_C": reading["room_internal"],
                 "room_probe_C": reading["room_probe"], "slm_C": lab.slm_temperature(),
                 "expect_box_C": expect_box_C, "expect_slm_C": expect_slm_C, "tolerance_C": start_tolerance_C}
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"start check: box {fmt(start['box_C'])} C, room {rooms.text(start['room_C'], start['room_probe_C'], ' C')}, SLM {fmt(start['slm_C'])} C")
        warnings = start_check(start, expect_box_C, expect_slm_C, start_tolerance_C)
        start["warnings"] = warnings
        for warning in warnings:
            print(f"WARNING: {warning}")
        if warnings and not yes and input("Start the run anyway? [y/N] ").strip().lower() != "y":
            raise StartDeclined
        task.start()                                     # the first map
        kind = "fake" if isinstance(lab._slm, FakeSLM) else "real"
        k = 0
        while lab.clock < duration_s:
            k += 1
            if lab.clock < k * s["step_s"]:
                lab.wait(k * s["step_s"] - lab.clock)
            task.on_step()
            box_age_s = lab.temperature_age_s or 0.0     # of this step's reading: the loop below reads the box again
            reason = task.due(task.alarms(), [])
            if reason:
                task.run_loop(reason)
                plan = task.last_done["plan"]
                action = f"{reason}: " + (", ".join(name for name, _ in plan) or "no action")
            else:
                task.record()
                action = "-"
            status = lab.get_status()
            step = {"t_s": task.step["t_step"], "eta": task.step["eta"], "last_check": status["last_check"],
                    "map_age_s": status["map_age_s"], "slm_C": lab.slm_temperature(),
                    "box_C": task.step["reading"]["kalman"], "room_C": task.step["reading"]["room_internal"],
                    "action": action, "box_age_s": box_age_s, "room_probe_C": task.step["reading"]["room_probe"]}
            steps.append(step)
            lab.note(f"step: eta {step['eta']:.2f}, SLM {step['slm_C']:.2f} C, box {step['box_C']:.2f} C, room "
                     + rooms.text(step["room_C"], step["room_probe_C"], " C"))
            print(step_line(step))
    except StartDeclined:
        stopped_by = "declined at start check"
        print("not started: the start check was declined")
    except KeyboardInterrupt:
        stopped_by = "ctrl_c"
        print("\nstopped by Ctrl+C: closing the SLM and camera, then the analysis of what was recorded")
    except Exception as error:                           # e.g. LabError: the box missed max_box_misses reads in a row
        stopped_by = f"error: {type(error).__name__}: {error}"
        traceback.print_exc()
        print(f"\nrun stopped by error: {type(error).__name__}: {error}; saving what was recorded")
    finally:
        if lab._slm is not None:                         # also when the error came before the first map
            kind = "fake" if isinstance(lab._slm, FakeSLM) else "real"
        lab.close()                                      # SLM blanked and closed, camera closed
        if server is not None:
            server.shutdown()
            server.server_close()
    run_settings = {"map_L_ratio": map_L_ratio, "phase_scale": phase_scale, "grid": s["grid"], "focus_point": s["focus_point"],
                    "check_every_s": s["check_every_s"], "min_map_gap_s": s["min_map_gap_s"],
                    "watchdog_off": list(s["watchdog_off"]), "label": label, "start": start,
                    "room_sensor": rooms.main_sensor()}
    return finish(run_name, state, task, lab, steps, brain, duration_s, kind, run_settings, stopped_by), stopped_by


def finish(run_name: str, state: LabState, task: MapTask, lab: RealLab, steps: list[dict], brain: str,
           duration_s: float, kind: str, run_settings: dict | None = None, stopped_by: str = "completed") -> Path:
    """Save the steps and the AI usage, run the data analyst and the Scientist's review, draw the plot. run_settings:
    this run's settings (map_L_ratio, phase_scale, grid, ...), saved in summary.json with stopped_by."""
    out = Path(SETTINGS["fake_out_dir" if kind == "fake" else "out_dir"]) / run_name
    out.mkdir(parents=True, exist_ok=True)
    if steps:
        with open(out / "steps.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(steps[0]))
            writer.writeheader()
            writer.writerows(steps)
    usage = dict(brains.USAGE)
    maps = state.query("SELECT t_s, kind, correlation, duration_s FROM maps WHERE run_id = ? ORDER BY t_s", (lab.run_id,))
    fallbacks = state.query("SELECT COUNT(*) AS n FROM notes WHERE run_id = ? AND text LIKE 'brain fallback%'",
                            (lab.run_id,))[0]["n"]
    eta = np.array([st["eta"] for st in steps]) if steps else np.array([np.nan])
    checks = [m["correlation"] for m in maps if m["kind"] == "check"]
    missed, gap_s = lab._box_reader.missed_total, lab._box_reader.longest_gap_s
    summary = {"run_name": run_name, "brain": brain, "devices": kind, "stopped_by": stopped_by, "duration_s": float(steps[-1]["t_s"]) if steps
               else 0.0, "planned_duration_s": duration_s, "steps": len(steps), "N": lab.N, "mean_eta": float(np.nanmean(eta)),
               "first_eta": float(eta[0]), "last_eta": float(eta[-1]), "maps": sum(m["kind"] == "measure" for m in maps),
               "checks": len(checks), "median_check": float(np.median(checks)) if checks else float("nan"),
               "min_check": float(min(checks)) if checks else float("nan"),
               "lab_time_on_maps_s": float(sum(m["duration_s"] for m in maps)), "ai_calls": usage["calls"],
               "minutes_per_map": (float(steps[-1]["t_s"]) / 60 / max(1, sum(m["kind"] == "measure" for m in maps)))
               if steps else float("nan"),
               "map_time_share_pct": 100 * float(sum(m["duration_s"] for m in maps)) / float(steps[-1]["t_s"])
               if steps else float("nan"),
               "ai_errors": usage["errors"], "input_tokens": usage["input_tokens"],
               "output_tokens": usage["output_tokens"], "fallbacks": fallbacks, "box_reads_missed": missed,
               "box_longest_gap_s": gap_s, **(run_settings or {})}
    (out / "usage.json").write_text(json.dumps({"map_agent_brain": brain, **usage}, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nAI calls of the Map agent's brain: {usage['calls']} ({usage['errors']} failed), tokens in "
          f"{usage['input_tokens']}, out {usage['output_tokens']}; {fallbacks} loops fell back to the rules")
    print(f"missed box readings: {missed}" + (f", longest gap {gap_s:.0f} s without a good reading" if missed else ""))
    if not steps:                                         # stopped before the first step: nothing to analyse
        print(f"no step was recorded (stopped before the first focus photo); saved {out / 'summary.json'}")
        return out
    info = {"script": "agents/map_agent/real_run.py", "operator": "full Map agent on the real setup", "brain": brain,
            "PID": "box read only (cooler broken)", "seed": 0, "map rule": "fresh level", "sample drift": "real",
            "lab time of the run (s)": summary["duration_s"], "mean eta": summary["mean_eta"]}
    with get_usage_metadata_callback() as analysis_usage:     # the tokens of the analyst's and the Scientist's AI calls
        data_analyst.analyze_and_save(state, lab.run_id, brain, out, info)
        review = scientist.review_run(summary, out / f"{run_name}.json", brain, out)
    tokens = {model: dict(u) for model, u in analysis_usage.usage_metadata.items()}
    (out / "usage.json").write_text(json.dumps({"map_agent_brain": brain, **usage, "analysis_tokens": tokens}, indent=2))
    print("analysis (data analyst + Scientist) tokens: " + (", ".join(
        f"{model}: in {u.get('input_tokens', 0)}, out {u.get('output_tokens', 0)}" for model, u in tokens.items()) or "none"))
    print(f"data analyst: {out / (run_name + '.md')}; Scientist review: {out / 'review.md'} "
          f"({sum(len(c) for c in review['claims'].values())} sentences, {len(review['dropped'])} dropped)")
    if steps:
        arrays = {key: np.array([np.nan if st[key] is None else st[key] for st in steps], dtype=float)
                  for key in ("t_s", "eta", "slm_C", "box_C", "room_C", "room_probe_C")}
        png = plots.plot_agent_run(arrays, np.array([m["t_s"] for m in maps if m["kind"] == "measure"]),
                                   (np.array([m["t_s"] for m in maps if m["kind"] == "check"]), np.array(checks)),
                                   out / "01_eta_maps_checks_temperatures.png",
                                   f"Map agent on the real setup ({kind} devices), brain {brain}, grid {SETTINGS['grid']}: "
                                   f"focus η, maps and checks, temperatures\n{run_name}",
                                   rooms.curves(arrays["room_C"], arrays["room_probe_C"]))
        print(f"saved {png}")
    return out


def self_test() -> None:
    """The stand-in box is down (closes every status request) for the 2nd step's reading, which is marked old, then
    back; after the 3rd step's reading it goes down for good: the run stops with LabError after
    max_box_misses missed reads, both outages are counted, and steps.csv, summary.json (stopped_by "error: ...") and the plot are still saved;
    the run has a label (in the folder name and summary.json) and a start check that passes. The start check warns on
    a reading too far from the expected one, and a second run answered "n" stops before the first map.
    Fake devices and brain, a temporary lab database and output folder (never the lab database or results/)."""
    import builtins
    import tempfile
    global SETTINGS
    tol = SETTINGS["start_tolerance_C"]
    near = {"box_C": SETTINGS["stand_in_box_C"] + tol / 2, "slm_C": 25.0 - tol / 2}
    assert start_check(near, SETTINGS["stand_in_box_C"], 25.0, tol) == []
    assert start_check(near, None, None, tol) == []
    far = start_check({"box_C": 23.5, "slm_C": 25.0}, SETTINGS["stand_in_box_C"], 25.0, tol)
    assert len(far) == 1 and far[0].startswith("box temperature 23.50 C"), far
    assert len(start_check({"box_C": 22.4, "slm_C": None}, None, 25.0, tol)) == 1
    for bad in ("box open", "a-b", ""):
        try:
            label_arg(bad)
            raise AssertionError(f"label {bad!r} accepted")
        except argparse.ArgumentTypeError:
            pass
    assert label_arg("box_half2") == "box_half2"
    print(f"start check: close readings pass, far one warns: {far[0]}")
    step = {"t_s": 60.0, "eta": 30.0, "last_check": 0.9, "map_age_s": 50.0, "slm_C": 25.0, "box_C": 23.3, "room_C": 23.8,
            "action": "-", "box_age_s": 0.0, "room_probe_C": None}
    normal = "t     60 s  eta   30.0  check 0.900  map age 50 s  SLM 25.00 C  box 23.30 C  room {}  agent: -"
    normal = normal.format({"probe": "- C (internal 23.80 C)", "internal": "23.80 C (probe - C)"}[rooms.main_sensor()])
    assert step_line(step) == normal
    old_line = step_line({**step, "box_age_s": 42.3})
    assert old_line == normal.replace("box 23.30 C", "box 23.30 C (old, 42 s)")
    print(f"old reading: {old_line}")
    start, on_step = stand_in.start, MapTask.on_step
    servers, n_calls = [], []

    def start_and_keep(*args):
        started = start(*args)
        servers.append(started[0])
        return started

    def on_step_with_outages(task):
        n_calls.append(1)
        servers[-1].box_down = len(n_calls) == 2
        on_step(task)
        servers[-1].box_down = len(n_calls) >= 3

    with tempfile.TemporaryDirectory() as tmp:
        stand_in.start, MapTask.on_step = start_and_keep, on_step_with_outages
        SETTINGS = {**SETTINGS, "fake_out_dir": tmp, "step_s": 15}
        try:
            out, stopped_by = run("fake", 600, True, state_path=str(Path(tmp) / "lab.sqlite"), label="self_test",
                                  expect_box_C=SETTINGS["stand_in_box_C"], expect_slm_C=25.0)
        finally:
            stand_in.start, MapTask.on_step = start, on_step
        summary = json.loads((out / "summary.json").read_text())
        n_steps = len((out / "steps.csv").read_text().splitlines()) - 1
        print(f"self-test: stopped_by {summary['stopped_by']!r} after {summary['duration_s']:.0f} s, {n_steps} steps in "
              f"steps.csv, files {sorted(f.name for f in out.iterdir())}")
        assert stopped_by == summary["stopped_by"] and stopped_by.startswith("error: LabError: box read missed")
        assert n_steps == summary["steps"] == 3 and summary["duration_s"] < 600
        with open(out / "steps.csv") as f:
            rows = list(csv.DictReader(f))
        ages = [float(row["box_age_s"]) for row in rows]
        print(f"box reading ages {ages} s, missed {summary['box_reads_missed']}, longest gap "
              f"{summary['box_longest_gap_s']:.1f} s")
        assert list(rows[0])[-2:] == ["box_age_s", "room_probe_C"] and ages[0] == ages[2] == 0 and ages[1] > 0
        # Both room sensors in every row, in the start values and (the main one first) in the step notes.
        both = (SETTINGS["stand_in_room_C"], SETTINGS["stand_in_probe_C"])
        assert all((float(row["room_C"]), float(row["room_probe_C"])) == both for row in rows)
        assert (summary["start"]["room_C"], summary["start"]["room_probe_C"]) == both
        assert summary["room_sensor"] == REAL_BOX["room_sensor"]
        note = LabState(str(Path(tmp) / "lab.sqlite")).query("SELECT text FROM notes WHERE text LIKE 'step:%'")[0]["text"]
        print(note)
        assert note.endswith(f"room {rooms.text(*both, ' C')}")
        # Step 2 misses two reads (temperature and status), the end max_box_misses in a row.
        assert summary["box_reads_missed"] == 2 + REAL_BOX["max_box_misses"]
        assert ages[1] <= summary["box_longest_gap_s"] < 600
        assert (out / "01_eta_maps_checks_temperatures.png").exists()
        assert out.name.startswith("real_agent_fake_self_test_") and summary["label"] == "self_test"
        assert summary["start"]["warnings"] == [] and abs(summary["start"]["box_C"] - SETTINGS["stand_in_box_C"]) <= tol
        print(f"label run: folder {out.name}, start {summary['start']}")

        # The box's own control is "off" from before: not started, no device, no folder; with no_cooling only a note.
        folders = lambda: sorted(p.name for p in Path(tmp).iterdir())
        before, stand_in.start = folders(), lambda *args: start(*args, mode="off")
        try:
            assert run("fake", 600, True, state_path=str(Path(tmp) / "off.sqlite")) == (None, "error: the box's own control is off")
            assert folders() == before
            real_input, builtins.input = builtins.input, lambda prompt: "n"
            out, stopped_by = run("fake", 600, True, state_path=str(Path(tmp) / "lab.sqlite"), label="no_cooling", no_cooling=True,
                                  expect_box_C=SETTINGS["stand_in_box_C"] + 1.0)
        finally:
            stand_in.start, builtins.input = start, real_input
        assert out is not None and stopped_by == "declined at start check", "it got as far as the start check"

        asked, real_input = [], builtins.input
        builtins.input = lambda prompt: asked.append(prompt) or "n"
        try:
            out, stopped_by = run("fake", 600, True, state_path=str(Path(tmp) / "lab.sqlite"), label="far",
                                  expect_box_C=SETTINGS["stand_in_box_C"] + 1.0)
        finally:
            builtins.input = real_input
        summary = json.loads((out / "summary.json").read_text())
        print(f"declined run: stopped_by {stopped_by!r}, asked {asked}, warnings {summary['start']['warnings']}")
        assert stopped_by == summary["stopped_by"] == "declined at start check" and len(asked) == 1
        assert summary["box_reads_missed"] == 0 and summary["box_longest_gap_s"] == 0
        assert summary["steps"] == 0 and summary["maps"] == 0 and len(summary["start"]["warnings"]) == 1
        assert out.name.startswith("real_agent_fake_far_")
    print("real_run.py self-test passed (fake devices, stand-in box, temporary folders)")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
        sys.exit(0)
    parser = argparse.ArgumentParser(description="The Map agent on the real optics (box read only)")
    parser.add_argument("--brain", default=SETTINGS["brain"], help='AI_BRAIN provider, "rules" or "fake"')
    parser.add_argument("--duration_s", type=float, default=SETTINGS["duration_s"])
    parser.add_argument("--fake", action="store_true", help="fake SLM and camera, stand-in box and room (any machine)")
    parser.add_argument("--map_L_ratio", type=int, default=SETTINGS["map_L_ratio"], help="map patterns per input")
    parser.add_argument("--phase_scale", type=float, default=HARDWARE["slm_phase_scale"], help="SLM phase scale")
    parser.add_argument("--label", type=label_arg, default=None, help="run name label (letters, digits, _)")
    parser.add_argument("--expect_box_C", type=float, default=None, help="expected box temperature at the start (C)")
    parser.add_argument("--expect_slm_C", type=float, default=None, help="expected SLM temperature at the start (C)")
    parser.add_argument("--start_tolerance_C", type=float, default=SETTINGS["start_tolerance_C"],
                        help="start check tolerance (C)")
    parser.add_argument("--no_cooling", action="store_true", help='start also if the box\'s own control is "off"')
    parser.add_argument("--yes", action="store_true", help="no y/N question on a start check warning")
    args = parser.parse_args()
    # Real optics or a writable real box: only if no other program has the devices (before anything is opened or written).
    device_lock.start(not args.fake and device_lock.controls(hardware.use_fake(SETTINGS["fake_hardware"]), REAL_BOX["url"],
                                                             REAL_BOX["read_only"]))
    _, stopped_by = run(args.brain, args.duration_s, True if args.fake else SETTINGS["fake_hardware"],
                        map_L_ratio=args.map_L_ratio, phase_scale=args.phase_scale, label=args.label,
                        expect_box_C=args.expect_box_C, expect_slm_C=args.expect_slm_C,
                        start_tolerance_C=args.start_tolerance_C, yes=args.yes, no_cooling=args.no_cooling)
    sys.exit(1 if stopped_by.startswith("error") else 0)
