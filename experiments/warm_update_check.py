"""
warm_update_check.py - the warm simulation (agents.core.lab_api.warm_lab, REAL_WARM) against the real runs of December 2026.

Every simulated run starts at the SLM temperature of the real run it is compared with; 10 seeds (WARM_UPDATE sim_seeds).
Real and simulated values are calculated by the same functions (analysis/warm_update.py, analysis/correlation_runs.py).
calibrate: size of the fast change per box position (REAL_WARM phase_error): one fixed pattern every 10 s for 30 min on
    the full simulation (camera noise, slow drift and fast change together); the phase error where the mean loss of two photos
    10 s apart, after 5 min, is WARM_UPDATE loss_10s. Prints it, changes nothing.
photos: the same test with the values of REAL_WARM; correlation of all photo pairs against the time between them. Real:
    the 25 Dec runs with 64 camera points too, as many separate choices of 64 pixels as the camera window holds.
agent: the Map agent (rules brain, as the real runs) for every real closed run; decay of eta and check, maps per run.
after_map: check and eta right after a map, box closed, half open, open.
positions: the Map agent for 30 min in each box position.
plots: figures 01 - 04 from the saved results.
closed_runs: the three real photo runs with the box closed against simulated ones with the same SLM temperature, figure 05.
all: photos, agent, after_map, positions, plots, closed_runs. Results: WARM_UPDATE out_dir.

python -m experiments.warm_update_check all | calibrate | photos | agent | after_map | positions | plots | closed_runs
python -m experiments.warm_update_check --test     # short runs, no real files needed
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")       # one core per worker process

import numpy as np

from agents.core.lab_api import warm_lab
from analysis import plots, warm_update
from analysis.correlation_runs import correlations, lag_curve, load_run
from config import MAIN, REAL_AGENT_RUN, WARM_UPDATE as SETTINGS
from experiments import warm_check
from optics_simulation import lab as optics_lab
from real_lab.hardware import MOSAIC, channel

OUT = Path(SETTINGS["out_dir"])
VARIANTS = ("closed", "half open", "open")


def many(function, jobs: list) -> list:
    """function over jobs in worker processes, in order."""
    with Pool(min(SETTINGS["workers"], len(jobs))) as pool:
        return pool.map(function, jobs, chunksize=1)


def photo_run(variant: str) -> dict:
    """The real 25 Dec photo run of one box position (correlation_runs.load_run)."""
    return load_run(Path(SETTINGS["data_root"]) / SETTINGS["photo_runs"][f"25 Dec {variant}"])


def start_C(variant: str) -> float:
    """SLM temperature (C) at the start of the real photo run."""
    return float(photo_run(variant)["slm_C"][0])


def fixed_pattern(args: tuple) -> np.ndarray:
    """(seed, variant, phase_error (None: REAL_WARM), slm start (C), duration (s), values): one fixed pattern every photo_dt_s
    on warm_lab. Returns the photos (n, M)."""
    seed, variant, phase_error, start, duration_s, values = args
    lab = warm_lab(seed, variant, values, start)
    if phase_error is not None:
        lab.fake.phase_error = phase_error
    E_in = optics_lab.make_slm_patterns(1, MAIN["N"], np.random.default_rng(MAIN["test_seed"] + seed))   # (1, N)
    photos = []
    for _ in range(int(duration_s / SETTINGS["photo_dt_s"])):
        photos.append(lab.fake.measure(E_in)[0])
        lab.wait(SETTINGS["photo_dt_s"])
    return np.array(photos)


def loss_10s(C: np.ndarray, t_s: np.ndarray) -> float:
    """Mean of 1 - correlation of neighbouring photos after photo_skip_s; C (n, n), t_s (n,)."""
    return float(np.mean(1 - np.diag(C, 1)[t_s[:-1] >= SETTINGS["photo_skip_s"]]))


def lag_means(C: np.ndarray) -> np.ndarray:
    """Mean correlation of all photo pairs at each lag 0 .. n/2 (photos)."""
    return np.array([np.diag(C, k).mean() for k in range(len(C) // 2 + 1)])


def calibrate(seeds: list[int], duration_s: float, starts: dict[str, float]) -> dict[str, float]:
    """Per box position the mean 10 s loss for every calib_phase_error and the phase error that gives loss_10s (straight line
    in phase_error^2, which the loss follows)."""
    jobs = [(seed, v, p, starts[v], duration_s, "new") for v in VARIANTS for p in SETTINGS["calib_phase_error"][v] for seed in seeds]
    t = np.arange(int(duration_s / SETTINGS["photo_dt_s"])) * float(SETTINGS["photo_dt_s"])
    losses = [loss_10s(correlations(photos), t) for photos in many(fixed_pattern, jobs)]
    found = {}
    for v in VARIANTS:
        grid = np.array(SETTINGS["calib_phase_error"][v])
        mean = np.array([np.mean([x for x, job in zip(losses, jobs) if job[1:3] == (v, p)]) for p in grid])
        slope, zero = np.polyfit(grid ** 2, mean, 1)
        found[v] = float(np.sqrt(max(0.0, (SETTINGS["loss_10s"][v] - zero) / slope)))
        print(f"box {v}: 10 s loss " + ", ".join(f"{p:g} rad {100 * m:.2f} %" for p, m in zip(grid, mean))
              + f"; without a fast change {100 * zero:.2f} %; target {100 * SETTINGS['loss_10s'][v]:.2f} % at {found[v]:.4f} rad")
    return found


def real_subsets(frames: np.ndarray) -> np.ndarray:
    """All separate choices of 64 camera points of real frames (n, 96, 96): every subset_stride-th pixel of a polarization
    channel, each starting pixel. Returns (n_choices, n, 64)."""
    k = SETTINGS["subset_stride"]
    channels = [np.array([channel(f, c) for f in frames]) for c in MOSAIC]
    return np.array([c[:, i::k, j::k].reshape(len(frames), -1) for c in channels for i in range(k) for j in range(k)])


def band(curves: np.ndarray) -> dict[str, np.ndarray]:
    """Median and 10 - 90 % over the first axis."""
    return {"median": np.median(curves, axis=0), "p10": np.percentile(curves, 10, axis=0), "p90": np.percentile(curves, 90, axis=0)}


def photos(seeds: list[int], duration_s: float) -> dict:
    """The lag curves of the real runs, the new and the old simulation, all with 64 points, all pairs, the same length."""
    t = np.arange(int(duration_s / SETTINGS["photo_dt_s"])) * float(SETTINGS["photo_dt_s"])
    jobs = [(seed, v, None, start_C(v), duration_s, "new") for v in VARIANTS for seed in seeds]
    jobs += [(seed, v, None, None, duration_s, "old") for v in ("closed", "open") for seed in seeds]
    results, out = many(fixed_pattern, jobs), {}
    for v in VARIANTS:
        real = photo_run(v)
        sets = {"real": [correlations(p) for p in real_subsets(real["frames"])]}
        for values in ("new", "old"):
            sets[values] = [correlations(p) for p, job in zip(results, jobs) if job[1] == v and job[5] == values]
        out[v] = {"lags_s": np.arange(len(t) // 2 + 1) * float(SETTINGS["photo_dt_s"])}
        for name, Cs in sets.items():
            if Cs:
                losses = np.array([loss_10s(C, t) for C in Cs])
                out[v][name] = {**band(np.array([lag_means(C) for C in Cs])), "loss_10s": float(losses.mean()),
                                "loss_10s_range": [float(losses.min()), float(losses.max())], "n": len(Cs)}
        out[v]["real"]["loss_10s_whole_frame"] = loss_10s(correlations(real["frames"]), real["t_s"])
        print(f"box {v}: " + "; ".join(
            f"{name} 10 s loss {100 * c['loss_10s']:.2f} %, correlation after 1, 5, 10 min "
            + ", ".join(f"{c['median'][k]:.3f}" for k in (6, 30, 60)) for name, c in out[v].items() if name != "lags_s"))
    return out


def agent(seeds: list[int]) -> dict:
    """The Map agent on warm_lab for every real closed run (its SLM start, its length): real and simulated numbers."""
    real = warm_update.load_runs()
    length = {name: float(np.round(run["t_s"][-1] / 1800.0) * 1800) for name, run in real.items()}
    jobs = [(seed, "closed", length[n], "new", float(real[n]["slm_C"][0])) for n in real for seed in seeds]
    results, out = many(warm_check.run_agent, jobs), {}
    for k, name in enumerate(real):
        mine = results[k * len(seeds):(k + 1) * len(seeds)]
        out[name] = {"real": real[name], "sim": [warm_update.by_map(r["steps"], r["checks"]) for r in mine],
                     "slm_C_per_1e": [r["slm_C_per_1e"] for r in mine], "length_s": length[name]}
    return out


def agent_numbers(runs: dict) -> dict:
    """Per real run and for the two parts of the real data: decay, values after a map, maps and mean eta; real against the
    simulated runs, all seeds of a run fitted together, and the range of the single seeds."""
    out = {}
    groups = {**{name: [name] for name in runs}, "chosen from": SETTINGS["choose_from"], "checked on": SETTINGS["check_on"]}
    for group, names in groups.items():
        real = warm_update.decay_numbers({n: runs[n]["real"] for n in names})
        sims = [{n: runs[n]["sim"][k] for n in names} for k in range(len(runs[names[0]]["sim"]))]
        sim = warm_update.decay_numbers({f"{n} {k}": s[n] for k, s in enumerate(sims) for n in names})
        single = [one for s in sims if (one := decays_or_none(s)) is not None]
        spread = lambda key, unit: [float(v) for v in np.percentile([x[key][unit] for x in single if x[key][unit]], [10, 90])]
        count = lambda r: sum(len(r[n]["maps"]) for n in names)
        level = lambda r: float(np.mean(np.concatenate([m["eta"] for n in names for m in r[n]["maps"]])))
        real_runs = {n: runs[n]["real"] for n in names}
        out[group] = {"real": {**real, "n_maps": count(real_runs), "mean_eta": level(real_runs)},
                      "sim": {**sim, "n_maps": float(np.mean([count(s) for s in sims])), "mean_eta": float(np.mean([level(s) for s in sims]))},
                      "sim_10_90": {f"{key}_{unit}": spread(key, unit) for key in ("eta", "check") for unit in ("T_min", "C_per_1e")}}
    return out


def decays_or_none(runs: dict) -> dict | None:
    """decay_numbers(), None if a seed has too few maps for a decay."""
    try:
        return warm_update.decay_numbers(runs)
    except (ValueError, IndexError):
        return None


def print_agent(numbers: dict) -> None:
    """Two lines per group: real, simulated."""
    f = lambda v, d: "none" if v is None else f"{v:.{d}f}"
    print(f"{'':14}{'':6} {'eta T min':>9} {'C/1e':>5} {'check T':>8} {'C/1e':>5} {'eta new':>7} {'chk new':>7} {'noise %':>7} {'maps':>5} {'mean eta':>8}")
    for name, g in numbers.items():
        for kind in ("real", "sim"):
            n = g[kind]
            print(f"{name:14}{kind:6} {f(n['eta']['T_min'], 1):>9} {f(n['eta']['C_per_1e'], 2):>5} {f(n['check']['T_min'], 1):>8} "
                  f"{f(n['check']['C_per_1e'], 2):>5} {n['eta_after_map']:7.1f} {n['check_after_map']:7.3f} {n['eta_noise_pct']:7.2f} {n['n_maps']:5.1f} "
                  f"{n['mean_eta']:8.1f}")
        print(f"{'':14}10-90 % of seeds: " + ", ".join(f"{k} {v[0]:.2f} .. {v[1]:.2f}" for k, v in g["sim_10_90"].items()))


def one_map(args: tuple) -> tuple[float, float, float]:
    """(seed, variant, values, slm start (C)): the check right after a map, the mean eta of map_photos photos and their noise (%)."""
    seed, variant, values, start = args
    lab = warm_lab(seed, variant, values, start)
    lab.measure_map()
    check = lab.check_map()
    eta = np.array([lab.focus(REAL_AGENT_RUN["focus_point"]) for _ in range(SETTINGS["map_photos"])])
    return check, float(eta.mean()), float(100 * eta.std() / eta.mean())


def after_map(seeds: list[int], starts: dict[str, float]) -> dict:
    """one_map() for the new values and the old ones: mean and standard deviation over the seeds."""
    cases = [("new", v) for v in VARIANTS] + [("old", v) for v in ("closed", "open")]
    jobs = [(seed, v, values, starts[v] if values == "new" else None) for values, v in cases for seed in seeds]
    r, out = np.array(many(one_map, jobs)), {}
    for k, (values, v) in enumerate(cases):
        mine = r[k * len(seeds):(k + 1) * len(seeds)]
        out[f"{values}, {v}"] = {key: [float(mine[:, i].mean()), float(mine[:, i].std(ddof=1))] for i, key in enumerate(("check", "eta", "noise_pct"))}
        print(f"after a map, {values} values, box {v}: " + ", ".join(f"{key} {m:.3f} ± {sd:.3f}" for key, (m, sd) in out[f"{values}, {v}"].items()))
    return out


def positions(seeds: list[int]) -> dict:
    """The Map agent for 30 min in each box position with drawn starts: warm_check.stats over the seeds (mean, error, range).
    The old values' numbers: results/analysis/real_drift/warm_check.json."""
    jobs = [(seed, v, SETTINGS["photo_duration_s"], "new", None) for v in VARIANTS for seed in seeds]
    results, out = many(warm_check.run_agent, jobs), {}
    for k, v in enumerate(VARIANTS):
        out[v] = warm_check.summary([warm_check.stats(r["steps"], SETTINGS["photo_duration_s"]) for r in results[k * len(seeds):(k + 1) * len(seeds)]])
        print(f"30 min agent, box {v}: " + ", ".join(f"{key} {x['mean']:.3g} ± {x['se']:.2g}" for key, x in out[v].items()))
    return out


def age_band(sims: list[dict], key: str) -> dict[str, np.ndarray]:
    """eta or check of all simulated maps (not the first of a run) by map age: bin centres (min), median, 10 - 90 %."""
    ages = np.concatenate([(m[f"t_{key}_s"] - m["t_map_s"]) / 60 for s in sims for m in s["maps"][1:]])
    values = np.concatenate([m[key] for s in sims for m in s["maps"][1:]])
    bins = (ages / SETTINGS["age_bin_min"]).astype(int)
    keep = [b for b in np.unique(bins) if np.sum(bins == b) >= SETTINGS["age_bin_values"]]
    pct = lambda q: np.array([np.percentile(values[bins == b], q) for b in keep])
    return {"x": (np.array(keep) + 0.5) * SETTINGS["age_bin_min"], "median": pct(50), "p10": pct(10), "p90": pct(90)}


def one_run(run: dict) -> dict[str, np.ndarray]:
    """by_map() of one run as curves: t_s, eta (n,) and maps_s (k,)."""
    return {"t_s": np.concatenate([m["t_eta_s"] for m in run["maps"]]), "eta": np.concatenate([m["eta"] for m in run["maps"]]),
            "maps_s": np.array([m["t_map_s"] for m in run["maps"]])}


def typical_seed(sims: list[dict]) -> int:
    """The index of the run whose number of maps and mean eta are closest to the medians of all runs: smallest sum of the two
    distances, each divided by its standard deviation over the runs (the first one if equal)."""
    values = np.array([[len(s["maps"]), one_run(s)["eta"].mean()] for s in sims])                     # (seeds, 2)
    spread = values.std(axis=0)
    return int(np.argmin((np.abs(values - np.median(values, axis=0)) / np.where(spread > 0, spread, 1.0)).sum(axis=1)))


def eta_falls(run: dict) -> np.ndarray:
    """Fall of eta between two maps, one value per map that is followed by another one: mean of its first minus mean of its last
    fall_photos photos. The first map of a run is included: the caller leaves it out."""
    n = SETTINGS["fall_photos"]
    return np.array([m["eta"][:n].mean() - m["eta"][-n:].mean() for m in run["maps"][:-1]])


def hour_numbers(run: dict) -> dict:
    """Number of maps and falls of eta of one run, for all maps and without the first one."""
    falls = eta_falls(run)
    mean = lambda v: float(v.mean()) if len(v) else None
    return {"maps": len(run["maps"]), "mean_eta": float(one_run(run)["eta"].mean()), "falls": falls.tolist(), "mean_fall": mean(falls),
            "mean_fall_without_first_map": mean(falls[1:])}


def draw(runs: dict, lags: dict) -> list[Path]:
    """The four figures (01 and 02 also with all runs) from the saved runs, and eta_hour.json with the numbers of figure 04."""
    use = {**{n: "used to choose" for n in SETTINGS["choose_from"]}, **{n: "only to check" for n in SETTINGS["check_on"]}}
    paths = []
    for number, key, label, title in ((1, "eta", "focus brightness η", "Focus brightness against map age, box closed"),
                                      (2, "check", "map check (correlation)", "Map check against map age, box closed")):
        panels = {name: {"real": [((m[f"t_{key}_s"] - m["t_map_s"]) / 60, m[key]) for m in runs[name]["real"]["maps"][1:]],
                         "sim": age_band(runs[name]["sim"], key)} for name in use}
        for names, tag in ((SETTINGS["new"], ""), (list(use), "_all_runs")):
            paths.append(plots.plot_map_age({f"{n} ({use[n]})": panels[n] for n in names}, label, OUT / f"0{number}_{key}_vs_map_age{tag}.png", title))
    # 25 Dec: the 10 s loss set the fast change, and the SLM curves of half open and open come from here too; the rest is a check.
    chosen = {"closed": "10 s loss", "half open": "10 s loss and SLM curve", "open": "10 s loss and SLM curve"}
    paths.append(plots.plot_lag_real_vs_sim({f"box {v}: only to check,\nexcept {chosen[v]}": c for v, c in lags.items()}, OUT / "03_correlation_vs_lag.png",
                                            "Same pattern: correlation of two photos, 25 Dec"))
    panels, numbers = {}, {}
    for name in SETTINGS["new"]:
        real, sims = runs[name]["real"], runs[name]["sim"]
        k = typical_seed(sims)
        seed = SETTINGS["sim_seeds"][k]
        panels[f"{name} ({use[name]}), simulation: seed {seed}"] = {"real": one_run(real), "sim": one_run(sims[k])}
        numbers[name] = {"seed": seed, "real": hour_numbers(real), "sim": hour_numbers(sims[k]), "all_seeds": [hour_numbers(s) for s in sims]}
        for kind in ("real", "sim"):
            print(f"{name}, {kind}: {numbers[name][kind]}")
    save("eta_hour", numbers)
    seeds = " and ".join(f"{n['seed']} ({name})" for name, n in numbers.items())
    paths.append(plots.plot_eta_hour(panels, OUT / "04_eta_one_hour.png", "Focus brightness over one hour, box closed",
                                     f"Seeds: {seeds}. Rule: of {len(SETTINGS['sim_seeds'])} seeds, the one whose number of maps and mean η\n"
                                     "are closest to the median. The simulated agent always uses the fixed rules. Same SLM start temperature."))
    return paths


def with_slm_curve(seed: int, slm: np.ndarray):
    """warm_lab, box closed, whose SLM temperature is a given curve: slm = warm_update.smooth() coefficients over hours."""
    lab = warm_lab(seed, "closed", slm_start_C=float(np.polyval(slm, 0.0)))
    lab.slm_temperature = lambda: float(np.polyval(slm, lab.clock / 3600.0))
    return lab


def closed_photos(args: tuple) -> np.ndarray:
    """(seed, slm (coefficients), number of photos): correlation (n, n) of the photos of one fixed pattern every photo_dt_s."""
    seed, slm, n = args
    lab, photos = with_slm_curve(seed, slm), []
    E_in = optics_lab.make_slm_patterns(1, MAIN["N"], np.random.default_rng(MAIN["test_seed"] + seed))   # (1, N)
    for _ in range(n):
        photos.append(lab.fake.measure(E_in)[0])
        lab.wait(SETTINGS["photo_dt_s"])
    return correlations(np.array(photos))


def closed_runs(seeds: list[int]) -> dict:
    """Per closed photo run the mean correlation of all photo pairs at each lag up to closed_max_lag_s, without the first
    photo_skip_s: real (whole camera window) and the mean of the simulated seeds (64 points) with the run's own SLM curve."""
    dt = SETTINGS["photo_dt_s"]
    skip, n_lag = int(SETTINGS["photo_skip_s"] / dt), int(SETTINGS["closed_max_lag_s"] / dt) + 1
    curve = lambda C: lag_curve(C[skip:, skip:], dt)["corr"][:n_lag]
    real = {name: load_run(Path(SETTINGS["data_root"]) / SETTINGS["photo_runs"][name]) for name in SETTINGS["closed_runs"]}
    slm = {name: warm_update.smooth(r["t_s"], r["slm_C"]) for name, r in real.items()}
    jobs = [(seed, slm[name], len(real[name]["t_s"])) for name in real for seed in seeds]
    results, out = many(closed_photos, jobs), {}
    for k, (name, r) in enumerate(real.items()):
        sims = np.array([curve(C) for C in results[k * len(seeds):(k + 1) * len(seeds)]])               # (seeds, n_lag)
        out[name] = {"lags_s": np.arange(n_lag) * float(dt), "real": curve(correlations(r["frames"])), "sim": sims.mean(axis=0),
                     "slm_start_end_C": [float(np.polyval(slm[name], r["t_s"][i] / 3600.0)) for i in (0, -1)]}
        at = [int(lag / dt) for lag in SETTINGS["closed_table_lags_s"]]
        out[name]["table"] = {str(int(lag)): {"real": float(out[name]["real"][i]), "sim": float(out[name]["sim"][i]),
                                              "sim_seeds": [float(sims[:, i].min()), float(sims[:, i].max())]}
                              for lag, i in zip(SETTINGS["closed_table_lags_s"], at)}
        print(f"{name}: " + "; ".join(f"{int(lag) // 60} min real {v['real']:.3f}, simulated {v['sim']:.3f} (seeds {v['sim_seeds'][0]:.3f} .. "
                                      f"{v['sim_seeds'][1]:.3f})" for lag, v in out[name]["table"].items()))
    return out


def draw_closed_runs(runs: dict) -> Path:
    """Figure 05."""
    label = lambda name, c: "{}, SLM {:.1f} to {:.1f} °C".format(name, *c["slm_start_end_C"])
    panels = {title: {label(name, c): {"lags_s": c["lags_s"], "corr": c[key]} for name, c in runs.items()}
              for title, key in (("real", "real"), ("simulation", "sim"))}
    return plots.plot_closed_runs(panels, OUT / "05_closed_runs.png", "Box closed: correlation of two photos")


def save(name: str, value) -> None:
    """One json file in out_dir (arrays as lists)."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(value, indent=1, default=lambda a: a.tolist()), encoding="utf-8")


def main(what: str) -> None:
    """One part, or all."""
    seeds, runs_file, lags_file = SETTINGS["sim_seeds"], OUT / "sim_agent_runs.pkl", OUT / "sim_photo_curves.pkl"
    OUT.mkdir(parents=True, exist_ok=True)
    if what == "calibrate":
        save("calibration", calibrate(seeds, SETTINGS["photo_duration_s"], {v: start_C(v) for v in VARIANTS}))
    if what in ("photos", "all"):
        lags = photos(seeds, SETTINGS["photo_duration_s"])
        lags_file.write_bytes(pickle.dumps(lags))
        save("photo_curves", lags)
    if what in ("agent", "all"):
        runs = agent(seeds)
        runs_file.write_bytes(pickle.dumps(runs))
        numbers = agent_numbers(runs)
        print_agent(numbers)
        save("agent_numbers", numbers)
    if what in ("after_map", "all"):
        save("after_map", after_map(seeds, {v: start_C(v) for v in VARIANTS}))
    if what in ("positions", "all"):
        save("positions", positions(seeds))
    if what in ("plots", "all"):
        for path in draw(pickle.loads(runs_file.read_bytes()), pickle.loads(lags_file.read_bytes())):
            print(f"saved {path}")
    if what in ("closed_runs", "all"):
        closed = closed_runs(seeds)
        save("closed_runs", closed)
        print(f"saved {draw_closed_runs(closed)}")


def self_test() -> None:
    """The fast change comes and goes (loss after 20 s about that after 10 s); closed stays high; one short agent run."""
    starts = {"closed": 29.0, "half open": 29.2, "open": 28.0}
    jobs = [(seed, v, None, starts[v], 600, "new") for v in VARIANTS for seed in range(3)]
    results, t = many(fixed_pattern, jobs), np.arange(60) * 10.0
    for v in VARIANTS:
        Cs = [correlations(p) for p, job in zip(results, jobs) if job[1] == v]
        loss = np.mean([loss_10s(C, t) for C in Cs])
        ratio = np.mean([1 - np.diag(C, 2).mean() for C in Cs]) / np.mean([1 - np.diag(C, 1).mean() for C in Cs])
        print(f"box {v}: 10 s loss {100 * loss:.2f} % (target {100 * SETTINGS['loss_10s'][v]:.2f} %), loss after 20 s / 10 s {ratio:.2f}")
        assert abs(loss / SETTINGS["loss_10s"][v] - 1) < 0.35, "3 seeds and 10 min only: a wide limit"
        assert ratio < 1.6, "a fast change must not add up"
    given = with_slm_curve(0, np.array([0.6, 28.0]))                   # 28 C, 0.6 C per hour
    given.wait(600)
    assert np.isclose(given.get_status()["slm_C"], 28.1) and np.array_equal(given.fake.X_true, given.sample.at(given.slm_temperature()))
    made = lambda n, eta: {"maps": [{"t_map_s": 60.0 * k, "t_eta_s": 60.0 * k + np.arange(1, 5), "eta": eta - np.arange(4.0)} for k in range(n)]}
    assert typical_seed([made(3, 30.0), made(5, 41.0), made(5, 40.0), made(9, 40.0), made(6, 50.0)]) == 2
    assert np.allclose(eta_falls(made(3, 40.0)), [2.0, 2.0]), "the last map has no next map"
    run = warm_check.run_agent((0, "closed", 900, "new", 28.7))
    sorted_run = warm_update.by_map(run["steps"], run["checks"])
    assert np.isfinite(sorted_run["slm_C"]).all() and np.median(sorted_run["maps"][0]["eta"]) > 20 and run["tau_field_min"] is None
    old = warm_check.run_agent((0, "closed", 300))
    assert old["tau_field_min"] is not None and np.isnan(old["steps"]["slm_C"]).all(), "three values: the old warm lab"
    print("warm_update_check.py self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main(sys.argv[1] if len(sys.argv) > 1 else "all")
