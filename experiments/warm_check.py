"""
warm_check.py - does the "warm" simulation (agents.core.lab_api.warm_lab, REAL_WARM_OLD) behave like the real setup?
This script and its plots use the values until 2026-12-28 (REAL_WARM_OLD); the new ones: experiments/warm_update_check.py.

calibrate: one fresh map per seed without drift, for every slow x fresh SLM phase error x flicker of the grid: the check
    right after the map, eta at focus point 27, its photo-to-photo noise and the 10 s reference correlation, against
    the real verify check and post-map eta (REAL_WARM_OLD verify_check_median, eta_peak_median) and calib_targets. The
    slow error (fixed per SLM square and gray level) sets the check with nothing fresh; the fresh error sets the
    reference correlation; the flicker (each photo's brightness) sets most of the eta noise, eta being the ratio of
    two photos. The background (light the SLM does not control) lowers eta, leaves Pearson correlations unchanged.
check: the Map agent with the rules brain exactly as in the real runs (REAL_AGENT_RUN: a focus photo every 30 s, its
    loop every 60 s, predictor off, maps at least 120 s apart) on warm_lab, 1 h, several seeds, "closed" and "open".
    Per run: maps, mean eta, eta right after and right before each re-map, share of photos at eta >= eta_good, checks,
    and the eta decay T per map (analysis.real_warm, the same code as for the real runs); compared over the first
    30 min with the real 7 Dec rules run (the real runs are 30 min). Writes results/analysis/real_drift/
    warm_check.json, eta_real_vs_sim_warm.png and eta_30min_real_vs_sim.png.
long: one 3 h warm run (closed): maps, mean eta and share at eta >= 35 per hour; warm_long_run.json.
correlation: the reference-frame test of analysis/real_drift_fit.py (one fixed SLM pattern every 10 s, Pearson
    correlation of the M camera points to the first photo) on warm_lab, closed and open, 10 seeds, 60 min, against the
    real 2 Dec 14:08 run: its correlation to the first frame and, for its last 20 min (SLM nearly warm), the lag-based
    curve (analysis.real_warm.lagged_correlation). The warm tau is not tuned here: it comes from the agent runs.
    Writes correlation_warm_real_vs_sim.png.

python -m experiments.warm_check calibrate
python -m experiments.warm_check correlation
python -m experiments.warm_check long       # one 3 h warm run
python -m experiments.warm_check            # the check runs (caffeinate -i: several minutes)
python -m experiments.warm_check --test     # self-test: short runs, two seeds
"""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from agents.core.human import Human
from agents.core.lab_api import SimLab, warm_lab
from agents.core.state import LabState
from agents.map_agent.loop import MapTask
from agents.map_agent.safety import SafetyCheck
from agents.map_agent.watchdog import Watchdog
from analysis import plots, real_drift_fit, real_warm
from analysis.drift_runs import load_run
from config import MAIN, REAL_AGENT_RUN, REAL_DRIFT, REAL_WARM_OLD as SETTINGS
from optics_simulation import lab as optics_lab


KNOBS = ("phase_error_slow", "phase_error", "flicker")    # the calibration grid's settings, in this order


def fresh_map(args: tuple[float, float, float, int]) -> tuple:
    """(phase_error_slow, phase_error, flicker, seed) -> the same plus, right after one map without drift: the check,
    the mean eta of calib_focus_photos photos at the focus point, their noise (std / mean, %) and the Pearson
    correlation of two photos of one fixed pattern (the reference-frame test after one step)."""
    *knobs, seed = args
    lab = SimLab(seed, sim_settings={**SETTINGS["sim"], **dict(zip(KNOBS, knobs))})
    lab.measure_map()
    check = lab.check_map()
    eta = np.array([lab.focus(REAL_AGENT_RUN["focus_point"]) for _ in range(SETTINGS["calib_focus_photos"])])
    E_in = optics_lab.make_slm_patterns(1, MAIN["N"], np.random.default_rng(MAIN["test_seed"] + seed))
    ref = np.corrcoef(lab.fake.measure(E_in)[0], lab.fake.measure(E_in)[0])[0, 1]
    return (*knobs, seed, check, float(eta.mean()), float(100.0 * eta.std() / eta.mean()), float(ref))


def calibrate() -> dict:
    """The grid of slow x fresh SLM phase error x flicker (background as in REAL_WARM_OLD sim): mean check, eta, eta photo
    noise and 10 s reference correlation per point; the best point by the summed squared error to the targets, each in
    units of its scale (check and eta: the real map-to-map spread; noise and reference: calib_scales). Returns
    {"table", "best"}."""
    grid = list(itertools.product(*(SETTINGS[f"calib_{k}"] for k in KNOBS), SETTINGS["calib_seeds"]))
    with Pool(SETTINGS["workers"]) as pool:
        r = np.array(pool.map(fresh_map, grid))
    remaps = [m for maps in real_warm.analyse(Path(SETTINGS["data_dir"]))["maps"].values() for m in maps if m["map"] > 0]
    targets = {"check": SETTINGS["verify_check_median"], "eta": SETTINGS["eta_peak_median"],
               "noise_pct": SETTINGS["calib_targets"]["noise_pct"], "ref": SETTINGS["calib_targets"]["ref"]}
    scales = {"check": float(np.std([m["verify_check"] for m in remaps])),
              "eta": float(np.std([m["eta_peak"] for m in remaps])), **SETTINGS["calib_scales"]}
    table = []
    for knobs in itertools.product(*(SETTINGS[f"calib_{k}"] for k in KNOBS)):
        m = np.all(r[:, :3] == knobs, axis=1)
        row = dict(zip(KNOBS, knobs)) | {key: float(r[m, 4 + k].mean()) for k, key in enumerate(targets)}
        row["error"] = float(sum(((row[key] - targets[key]) / scales[key]) ** 2 for key in targets))
        table.append(row)
    print("targets: " + ", ".join(f"{k} {targets[k]:g} (scale {scales[k]:.3g})" for k in targets)
          + f"; {len(SETTINGS['calib_seeds'])} seeds per point")
    for row in table:
        print(f"slow {row['phase_error_slow']:.2f} rad, fresh {row['phase_error']:.2f} rad, flicker {row['flicker']:.3f}: "
              f"check {row['check']:.3f}, eta {row['eta']:.1f}, noise {row['noise_pct']:.1f} %, 10 s corr "
              f"{row['ref']:.4f}, error {row['error']:.2f}")
    best = min(table, key=lambda row: row["error"])
    print("best: " + ", ".join(f"{k} {best[k]:g}" for k in KNOBS))
    return {"table": table, "best": best}


def run_agent(args: tuple) -> dict:
    """(seed, variant, duration_s, values = "old", slm_start_C = None): the Map agent (rules brain, REAL_AGENT_RUN settings)
    on warm_lab(values, slm_start_C); the step rows as in the real steps.csv (t_s, eta, last_check, map_age_s, slm_C (NaN
    with the old values), is_map), the lab database's rows of maps and checks (t_s, kind, correlation), the drawn drift:
    tau (min) and jumps with the old values, slm_C_per_1e (C) with the new ones."""
    seed, variant, duration_s, values, start_C = (*args, "old", None)[:5] if len(args) == 3 else args
    s = REAL_AGENT_RUN
    with tempfile.TemporaryDirectory() as folder:
        state = LabState(str(Path(folder) / "lab.sqlite"))
        lab = warm_lab(seed, variant, values, start_C, state=state, run_name=f"warm_{variant}_{seed}")
        task = MapTask(lab, state, "rules", s["switches"], Human(s["human_mode"]), None, s["check_every_s"],
                       s["focus_point"])
        lab.actor = task.name
        # As real_run.py: the run's own map gap; no "box off target" alarm
        if task.agent.safety is not None:
            task.agent.safety = SafetyCheck(state, lab.run_id, {"min_map_gap_s": s["min_map_gap_s"]})
        if task.agent.watchdog is not None:
            task.agent.watchdog = Watchdog(state, lab.run_id, off=s["watchdog_off"])
        task.start()
        rows, k = [], 0
        while lab.clock < duration_s:
            k += 1
            if lab.clock < k * s["step_s"]:
                lab.wait(k * s["step_s"] - lab.clock)
            task.on_step()
            reason = task.due(task.alarms(), [])
            measured = False
            if reason:
                task.run_loop(reason)
                measured = any(name == "measure_map" for name, _ in task.last_done["plan"])
            else:
                task.record()
            status = lab.get_status()
            rows.append((task.step["t_step"], task.step["eta"], status["last_check"], status["map_age_s"], measured,
                         lab.slm_temperature()))
        checks = state.query("SELECT t_s, kind, correlation FROM maps WHERE run_id = ? ORDER BY t_s", (lab.run_id,))
        state.close()
    t, eta, check, age, is_map, slm_C = zip(*rows)
    num = lambda v: np.array([np.nan if x is None else x for x in v], dtype=float)
    return {"seed": seed, "variant": variant, "tau_field_min": lab.drift_tau_min, "jumps": len(lab.sample.jump_times_s),
            "slm_C_per_1e": getattr(lab, "slm_C_per_1e", None), "checks": [tuple(row.values()) for row in checks],
            "steps": {"t_s": num(t), "eta": num(eta), "last_check": num(check), "map_age_s": num(age),
                      "slm_C": num(slm_C), "is_map": np.array(is_map)}}


def stats(steps: dict[str, np.ndarray], until_s: float) -> dict:
    """Numbers of one run's step rows up to until_s: maps (with the first), mean eta, eta of the first photo after
    each re-map and of the photo just before it, share of photos with eta >= eta_good, median check, eta decay T and the
    photo-to-photo eta noise (std of the per-map fit residuals of log eta, in %)."""
    sel = steps["t_s"] <= until_s
    s = {k: v[sel] for k, v in steps.items()}
    after = np.nonzero(s["is_map"][:-1])[0] + 1
    maps = real_warm.per_map(s, [])
    return {"maps": int(1 + s["is_map"].sum()), "mean_eta": float(s["eta"].mean()),
            "eta_after_remap": float(s["eta"][after].mean()) if len(after) else None,
            "eta_before_remap": float(s["eta"][s["is_map"]].mean()) if s["is_map"].any() else None,
            "share_good_pct": float(100.0 * np.mean(s["eta"] >= SETTINGS["eta_good"])),
            "median_check": float(np.nanmedian(s["last_check"])),
            "T_pooled_min": real_warm.pooled_T(maps)["T_min"] if maps else None,
            "eta_noise_pct": float(100.0 * np.std(np.concatenate([m["residuals"] for m in maps]))) if maps else None}


def summary(rows: list[dict]) -> dict:
    """Mean, standard error, min and max of every number over runs."""
    out = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        out[key] = {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                    "min": float(v.min()), "max": float(v.max())}
    return out


def overlay_data(maps: list[dict]) -> dict:
    """Simulated eta / eta_peak of all maps binned by time since the map (age_bin_s): bin centres (s), median, 10th
    and 90th percentile (k,)."""
    age = np.concatenate([m["age_s"] for m in maps])
    rel = np.concatenate([m["eta"] / m["eta_peak"] for m in maps])
    w = SETTINGS["age_bin_s"]
    bins = np.arange(0, age.max() + w, w)
    idx = np.digitize(age, bins) - 1
    keep = [b for b in range(len(bins)) if np.sum(idx == b) >= 3]
    pct = lambda q: np.array([np.percentile(rel[idx == b], q) for b in keep])
    return {"age_s": bins[keep] + w / 2, "median": pct(50), "p10": pct(10), "p90": pct(90)}


def check(seeds: list[int], duration_s: float, out: Path | None) -> dict:
    """The check runs for both variants; prints the comparison; writes the json and the plot if out is given."""
    real = real_warm.analyse(Path(SETTINGS["data_dir"]))
    real_steps = real_warm.read_steps(Path(SETTINGS["data_dir"]) / SETTINGS["agent_runs"][SETTINGS["real_run"]]
                                      / "steps.csv")
    jobs = [(seed, variant, duration_s) for variant in ("closed", "open") for seed in seeds]
    with Pool(min(SETTINGS["workers"], len(jobs))) as pool:
        runs = pool.map(run_agent, jobs)
    compare_s = min(SETTINGS["compare_s"], duration_s)
    result = {"real": {"label": SETTINGS["real_run"], **stats(real_steps, compare_s)}, "sim": {}}
    for variant in ("closed", "open"):
        mine = [r for r in runs if r["variant"] == variant]
        result["sim"][variant] = {
            "tau_field_min": [r["tau_field_min"] for r in mine], "jumps_per_run": [r["jumps"] for r in mine],
            "first_30_min": summary([stats(r["steps"], compare_s) for r in mine]),
            "whole_run": summary([stats(r["steps"], duration_s) for r in mine])}
    print_comparison(result, seeds, duration_s)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "warm_check.json").write_text(json.dumps({**result, "seeds": seeds, "duration_s": duration_s,
                                                          "compare_s": compare_s}, indent=2))
        print(f"saved {out / 'warm_check.json'}")
        print(f"saved {plot(real, [r for r in runs if r['variant'] == 'closed'], real_steps, seeds, out)}")
        print(f"saved {plot_30min(runs, real_steps, seeds, out)}")
    return result


def plot_30min(runs: list[dict], real_steps: dict, seeds: list[int], out: Path) -> Path:
    """eta against time: the real run against each variant's median and 10-90 % band over the seeds (photo k of every
    run at the same step time k x step_s) and the plot_single_seeds runs, re-maps marked (plots.plot_eta_runs)."""
    panels = {}
    for variant in ("closed", "open"):
        mine = [r for r in runs if r["variant"] == variant]
        n = min(len(r["steps"]["t_s"]) for r in mine)
        eta = np.array([r["steps"]["eta"][:n] for r in mine])
        singles = [(r["seed"], r["steps"]["t_s"], r["steps"]["eta"], r["steps"]["t_s"][r["steps"]["is_map"]])
                   for r in mine if r["seed"] in SETTINGS["plot_single_seeds"]]
        panels[f"warm, box {variant}"] = {"t_s": mine[0]["steps"]["t_s"][:n], "median": np.median(eta, axis=0),
                                          "p10": np.percentile(eta, 10, axis=0), "p90": np.percentile(eta, 90, axis=0),
                                          "singles": singles}
    title = (f"η over 30 min: real 7 Dec rules run vs. the warm simulation (rules Map agent, seeds {seeds[0]}-{seeds[-1]})"
             f"\nsimulated median and 10-90 % band of the seeds; single seeds {', '.join(map(str, SETTINGS['plot_single_seeds']))}")
    real = (real_steps["t_s"], real_steps["eta"], real_steps["t_s"][real_steps["is_map"]])
    return plots.plot_eta_runs(real, panels, SETTINGS["eta_good"], out / "eta_30min_real_vs_sim.png", title,
                               REAL_DRIFT["plot_dpi"])


def long_run(out: Path | None) -> dict:
    """One long_duration_s warm run (closed, long_seed): mean eta, maps and share at eta >= eta_good per hour."""
    r = run_agent((SETTINGS["long_seed"], "closed", SETTINGS["long_duration_s"]))
    st = r["steps"]
    hours = []
    for h in range(int(SETTINGS["long_duration_s"] // 3600)):
        sel = (st["t_s"] > 3600 * h) & (st["t_s"] <= 3600 * (h + 1))
        hours.append({"hour": h + 1, "maps": int(st["is_map"][sel].sum()) + (1 if h == 0 else 0),
                      "mean_eta": float(st["eta"][sel].mean()),
                      "share_good_pct": float(100.0 * np.mean(st["eta"][sel] >= SETTINGS["eta_good"]))})
    whole = stats(st, SETTINGS["long_duration_s"])
    print(f"long warm run, seed {r['seed']}, tau_field {r['tau_field_min']:.1f} min, {r['jumps']} jumps, "
          f"{SETTINGS['long_duration_s'] / 3600:g} h: {whole['maps']} maps, mean eta {whole['mean_eta']:.1f}, "
          f"{whole['share_good_pct']:.0f} % at eta >= {SETTINGS['eta_good']:g}, eta photo noise {whole['eta_noise_pct']:.1f} %")
    for h in hours:
        print(f"  hour {h['hour']}: {h['maps']} maps, mean eta {h['mean_eta']:.1f}, {h['share_good_pct']:.0f} % at "
              f"eta >= {SETTINGS['eta_good']:g}")
    result = {"seed": r["seed"], "tau_field_min": r["tau_field_min"], "jumps": r["jumps"], "whole": whole, "hours": hours}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "warm_long_run.json").write_text(json.dumps(result, indent=2))
        print(f"saved {out / 'warm_long_run.json'}")
    return result


def print_comparison(result: dict, seeds: list[int], duration_s: float) -> None:
    """Real 7 Dec against the simulated mean ± standard error (and range) over the seeds, both variants."""
    real = result["real"]
    keys = [("maps", "maps", ".1f"), ("mean_eta", "mean eta", ".1f"), ("eta_after_remap", "eta after re-map", ".1f"),
            ("eta_before_remap", "eta before re-map", ".1f"), ("share_good_pct", f"% eta >= {SETTINGS['eta_good']:g}", ".0f"),
            ("median_check", "median check", ".3f"), ("T_pooled_min", "eta decay T (min)", ".1f"),
            ("eta_noise_pct", "eta photo noise (%)", ".1f")]
    print(f"\nfirst {SETTINGS['compare_s'] / 60:.0f} min: real {real['label']} vs simulated ({len(seeds)} seeds, "
          f"mean ± se [min .. max])")
    print(f"{'':20} {'real':>8}   {'warm, closed':>30}   {'warm, open':>30}")
    for key, name, f in keys:
        cells = []
        for variant in ("closed", "open"):
            v = result["sim"][variant]["first_30_min"][key]
            cells.append(f"{v['mean']:{f}} ± {v['se']:{f}} [{v['min']:{f}} .. {v['max']:{f}}]")
        print(f"{name:20} {real[key]:8{f}}   {cells[0]:>30}   {cells[1]:>30}")
    for variant in ("closed", "open"):
        w = result["sim"][variant]["whole_run"]
        taus = result["sim"][variant]["tau_field_min"]
        print(f"{variant}, whole {duration_s / 60:.0f} min: maps {w['maps']['mean']:.1f}, mean eta {w['mean_eta']['mean']:.1f}, "
              f"% eta >= {SETTINGS['eta_good']:g} {w['share_good_pct']['mean']:.0f}; tau_field drawn "
              f"{min(taus):.1f} .. {max(taus):.1f} min; jumps per run {result['sim'][variant]['jumps_per_run']}")


def plot(real: dict, runs: list[dict], real_steps: dict, seeds: list[int], out: Path) -> Path:
    """The overlay figure (plots.plot_warm_real_vs_sim)."""
    sim_maps = [m for r in runs for m in real_warm.per_map(r["steps"], [])]
    first = runs[0]
    title = (f"Warmed-up SLM: real eta after each map vs. the warm simulation (rules Map agent, seeds {seeds[0]}-{seeds[-1]})"
             f"\nright: the real 7 Dec rules run and simulated seed {first['seed']} (τ_field {first['tau_field_min']:.0f} min)")
    return plots.plot_warm_real_vs_sim(
        {label: [(m["age_s"], m["eta"] / m["eta_peak"]) for m in maps] for label, maps in real["maps"].items()},
        60.0 * real["pooled"]["T_min"], overlay_data(sim_maps),
        (real_steps["t_s"], real_steps["eta"], real_steps["t_s"][real_steps["is_map"]]),
        (first["steps"]["t_s"], first["steps"]["eta"], first["steps"]["t_s"][first["steps"]["is_map"]]),
        SETTINGS["eta_good"], out / "eta_real_vs_sim_warm.png", title, REAL_DRIFT["plot_dpi"])


def reference_test(args: tuple[int, str, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """(seed, variant, duration_s): one fixed pattern every ref_dt_s on warm_lab (the lab's camera with its settings,
    the experiment reads the photo directly as real_drift_fit.simulate does). Returns t_s (n,), the Pearson
    correlation (n,) of the M camera points to the first photo, and the run's tau_field (min)."""
    seed, variant, duration_s = args
    lab = warm_lab(seed, variant, values="old")
    E_in = optics_lab.make_slm_patterns(1, MAIN["N"], np.random.default_rng(MAIN["test_seed"] + seed))   # (1, N)
    t_s = np.arange(0.0, duration_s + 1e-9, SETTINGS["ref_dt_s"])
    photos = np.empty((len(t_s), MAIN["M"]))
    for k in range(len(t_s)):
        photos[k] = lab.fake.measure(E_in)[0]
        lab.wait(SETTINGS["ref_dt_s"])
    return t_s, np.array([np.corrcoef(photos[0], p)[0, 1] for p in photos]), lab.drift_tau_min


def correlation_check(seeds: list[int], duration_s: float, out: Path | None) -> dict:
    """The reference-frame test for both variants against the real 2 Dec 14:08 run; prints the decay times and the
    first-step correlations, saves the plot if out is given. Returns the numbers."""
    jobs = [(seed, variant, duration_s) for variant in ("closed", "open") for seed in seeds]
    with Pool(min(SETTINGS["workers"], len(jobs))) as pool:
        res = pool.map(reference_test, jobs)
    sim = {}
    for variant in ("closed", "open"):
        mine = [r for job, r in zip(jobs, res) if job[1] == variant]
        t_s, corr = mine[0][0], np.array([r[1] for r in mine])
        sim[variant] = {"t_s": t_s, "corr": corr, "taus": [r[2] for r in mine],
                        "tau_I_min": real_drift_fit.fit_tau(np.tile(t_s, len(corr)), corr.ravel()) / 60.0}
    data = Path(REAL_DRIFT["data_dir"])
    name = SETTINGS["drift_npz"].split("/")[-1]
    real = load_run(data / name)
    real["t_s"] = real["t_s"] - real["t_s"][0]
    saved = np.load(data / name)
    warm = real_warm.lagged_correlation(saved["frames"], real["t_s"], SETTINGS["drift_windows_min"][0])
    numbers = {"real_tau_I_min": real_drift_fit.fit_tau(real["t_s"], real["corr"]) / 60.0,
               "real_warm_tau_I_min": warm["tau_I_min"], "real_first_step": float(real["corr"][1]),
               "real_warm_first_step": float(warm["corr"][1]),
               **{f"{v}_tau_I_min": sim[v]["tau_I_min"] for v in sim},
               **{f"{v}_first_step": float(sim[v]["corr"][:, 1].mean()) for v in sim},
               **{f"{v}_tau_field_min": (min(sim[v]["taus"]), max(sim[v]["taus"])) for v in sim}}
    print(f"tau_I (fit exp(-t / tau_I)): real 2 Dec whole run {numbers['real_tau_I_min']:.1f} min, its last "
          f"{60 - SETTINGS['drift_windows_min'][0]:.0f} min (lags) {numbers['real_warm_tau_I_min']:.1f} min; warm closed "
          f"{numbers['closed_tau_I_min']:.1f} min (tau_field {numbers['closed_tau_field_min'][0]:.0f} .. "
          f"{numbers['closed_tau_field_min'][1]:.0f}), open {numbers['open_tau_I_min']:.1f} min (tau_field "
          f"{numbers['open_tau_field_min'][0]:.0f} .. {numbers['open_tau_field_min'][1]:.0f})")
    print(f"correlation after one step (10 s): real {numbers['real_first_step']:.4f} (warm part "
          f"{numbers['real_warm_first_step']:.4f}); simulated closed {numbers['closed_first_step']:.3f}, open "
          f"{numbers['open_first_step']:.3f}")
    if out is not None:
        title = (f"Reference-frame test: real 2 Dec 14:08 run vs. the warm simulation (seeds {seeds[0]}-{seeds[-1]})"
                 f"\nreal warm part = its last {60 - SETTINGS['drift_windows_min'][0]:.0f} min (correlation by lag); "
                 f"simulated τ_field from the agent runs")
        path = plots.plot_drift_warm_real_vs_sim(
            (real["t_s"], real["corr"]), 60.0 * SETTINGS["drift_windows_min"][0], (warm["lags_s"], warm["corr"]),
            {f"warm, box {v}": (sim[v]["t_s"], sim[v]["corr"]) for v in sim}, REAL_DRIFT["plot_zoom_min"],
            out / "correlation_warm_real_vs_sim.png", title, REAL_DRIFT["plot_dpi"])
        print(f"saved {path}")
    return numbers


def self_test() -> None:
    """Short runs: the loop works on warm_lab, the numbers are sane, open decays faster; the calibration point."""
    one = fresh_map((*(SETTINGS["sim"][k] for k in KNOBS), 0))
    print(f"fresh map, calibrated camera, seed 0: check {one[4]:.3f}, eta {one[5]:.1f}, noise {one[6]:.1f} %, 10 s "
          f"reference correlation {one[7]:.4f} (real {SETTINGS['verify_check_median']:.3f}, {SETTINGS['eta_peak_median']:.1f})")
    assert 0.85 < one[4] < 1.0 and one[5] > 10 and one[7] > 0.97
    runs = [run_agent((seed, variant, 900.0)) for variant in ("closed", "open") for seed in (0, 1)]
    for r in runs:
        st = stats(r["steps"], 900.0)
        print(f"{r['variant']:6} seed {r['seed']}: tau_field {r['tau_field_min']:.1f} min, {st['maps']} maps, mean eta "
              f"{st['mean_eta']:.1f}, {st['share_good_pct']:.0f} % at eta >= {SETTINGS['eta_good']:g}, median check "
              f"{st['median_check']:.3f}")
        assert len(r["steps"]["t_s"]) == 30 and st["maps"] >= 1 and np.all(r["steps"]["eta"] > 0)
    assert runs[2]["tau_field_min"] < runs[0]["tau_field_min"], "box open must drift faster"
    with tempfile.TemporaryDirectory() as folder:
        real = real_warm.analyse(Path(SETTINGS["data_dir"]))
        real_steps = real_warm.read_steps(Path(SETTINGS["data_dir"]) / SETTINGS["agent_runs"][SETTINGS["real_run"]]
                                          / "steps.csv")
        assert plot(real, runs[:2], real_steps, [0, 1], Path(folder)).exists()
        assert plot_30min(runs, real_steps, [0, 1], Path(folder)).exists()
        t_ref, c_ref, _ = reference_test((0, "closed", 120.0))
        print(f"reference test, 2 min: correlation {', '.join(f'{c:.3f}' for c in c_ref)}")
        assert c_ref[0] == 1.0 and len(c_ref) == 13 and np.all(np.isfinite(c_ref))
        numbers = correlation_check([0], 120.0, Path(folder))
        assert (Path(folder) / "correlation_warm_real_vs_sim.png").exists() and numbers["open_tau_I_min"] > 0
    print("self-test passed")


if __name__ == "__main__":
    if "--test" in sys.argv:
        self_test()
    elif "calibrate" in sys.argv:
        calibrate()
    elif "long" in sys.argv:
        long_run(Path(SETTINGS["out_dir"]))
    elif "correlation" in sys.argv:
        correlation_check(SETTINGS["ref_seeds"], SETTINGS["ref_duration_s"], Path(SETTINGS["out_dir"]))
    else:
        check(SETTINGS["check_seeds"], SETTINGS["check_duration_s"], Path(SETTINGS["out_dir"]))
