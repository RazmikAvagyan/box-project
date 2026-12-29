"""
warm_update.py - the drift of the warmed-up real setup (box closed) with the runs of 24 December 2026 added (data read only).

Five Map agent runs (WARM_UPDATE runs): eta of every focus photo (steps.csv) and every map check with its exact time (lab
database), each belonging to the last map before it. The first map of a run is left out: the setup is still settling then.
1. Per run, and for the old and the new runs apart: decay of eta and of the check (one common decay per group, every map
   with its own start value, as analysis.real_warm.pooled_T), eta and check right after a new map, sudden drops of eta.
2. What sets the drift? Three models of log(value) since the map: "time" t / T; "SLM" |dT_SLM| / C; "both" t / T + |dT_SLM| / C
   (T, C >= 0). Each is fitted on four runs and predicts the fifth one, whose maps only get their own start value. The SLM
   sensor has steps of slm_step_C: every repeat moves each reading at random inside its step and smooths the run again.
   The rules were set before the test: choose().
3. The fixed-pattern photo runs, as a check outside the agent runs: the same three models on the correlation of photo pairs.

Writes WARM_UPDATE out_dir/real_drift.json; prints the tables.

python -m analysis.warm_update
python -m analysis.warm_update --test     # made-up runs with a known cause of the drift; the real files if present
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

from analysis import real_warm
from analysis.correlation_runs import correlations, load_run
from config import WARM_UPDATE as SETTINGS

MODELS = ("time", "SLM", "both")


def by_map(s: dict[str, np.ndarray], rows: list[tuple]) -> dict:
    """Step rows s (t_s, eta, slm_C, map_age_s, is_map) and the database rows (t_s, kind "measure" / "check", correlation) of
    one run, sorted by map: t_s, slm_C of all photos (n,), and per map: index, photo times and eta, check times and
    values. A check keeps its time after its map in the database."""
    t_maps = real_warm.map_times(s)
    db_maps = np.array([t for t, kind, _ in rows if kind == "measure"])
    checks = np.array([(t, c) for t, kind, c in rows if kind == "check"]).reshape(-1, 2)
    if s["is_map"][-1] and len(db_maps) == len(t_maps) + 1:         # a map in the last step: no photo of it yet
        checks, db_maps = checks[checks[:, 0] < db_maps[-1]], db_maps[:-1]
    if len(db_maps) != len(t_maps):
        raise ValueError(f"{len(db_maps)} maps in the database, {len(t_maps)} in the step rows")
    owner = np.concatenate([[0], np.cumsum(s["is_map"])[:-1]])      # the photo of a measure_map row is taken before the map
    check_owner = np.searchsorted(db_maps, checks[:, 0]) - 1
    maps = []
    for k, start in enumerate(t_maps):
        mine = check_owner == k
        maps.append({"map": k, "t_map_s": float(start), "t_eta_s": s["t_s"][owner == k], "eta": s["eta"][owner == k],
                     "t_check_s": checks[mine, 0] - db_maps[k] + start, "check": checks[mine, 1]})
    return {"t_s": s["t_s"], "slm_C": s["slm_C"], "maps": maps, "clock_spread_s": float(np.ptp(t_maps - db_maps))}


def agent_run(folder: Path, database: Path) -> dict:
    """by_map() of one real run folder and its lab database, both read only."""
    con = sqlite3.connect(f"file:{database}?mode=ro&immutable=1", uri=True)
    run_id = con.execute("SELECT id FROM runs WHERE name = ?", (folder.name,)).fetchone()[0]
    rows = con.execute("SELECT t_s, kind, correlation FROM maps WHERE run_id = ? ORDER BY t_s", (run_id,)).fetchall()
    con.close()
    return by_map(real_warm.read_steps(folder / "steps.csv"), rows)


def smooth(t_s: np.ndarray, slm_C: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Coefficients of the smooth SLM temperature over t_s / 3600 (polynomial of smooth_degree). rng: every reading is first
    moved at random inside its sensor step."""
    if rng is not None:
        slm_C = slm_C + rng.uniform(-0.5, 0.5, len(slm_C)) * SETTINGS["slm_step_C"]
    return np.polyfit(t_s / 3600.0, slm_C, SETTINGS["smooth_degree"])


def series(run: dict, key: str, slm: np.ndarray | None = None, first_map: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per map with at least min_values values of key ("eta" or "check"): X (n, 2) = age since the map (min) and size of
    the SLM change since the map (C), and log(value) (n,). slm: smooth() coefficients (None: the raw readings)."""
    out = []
    at = (lambda t: np.interp(t, run["t_s"], run["slm_C"])) if slm is None else (lambda t: np.polyval(slm, np.asarray(t) / 3600.0))
    for m in run["maps"][0 if first_map else 1:]:
        if len(m[key]) >= SETTINGS["min_values"]:
            t = m[f"t_{key}_s"]
            out.append((np.column_stack([(t - m["t_map_s"]) / 60.0, np.abs(at(t) - at(m["t_map_s"]))]), np.log(m[key])))
    return out


def centred(maps: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """All maps of series() in one X (n, 2) and y (n,), each map minus its own mean (every map has its own start value)."""
    return (np.vstack([x - x.mean(0) for x, _ in maps]), np.concatenate([y - y.mean() for _, y in maps]))


def fit_rates(maps: list[tuple], model: str) -> np.ndarray:
    """(per min, per C) loss rates >= 0 of log(value) by least squares; the rate a model does not have is 0."""
    X, y = centred(maps)
    alone = [max(0.0, -float(X[:, k] @ y) / float(X[:, k] @ X[:, k])) if X[:, k].any() else 0.0 for k in (0, 1)]
    if model != "both":
        return np.array([alone[0], 0.0] if model == "time" else [0.0, alone[1]])
    both = -np.linalg.lstsq(X, y, rcond=None)[0]
    if (both >= 0).all():
        return both
    options = [np.array([alone[0], 0.0]), np.array([0.0, alone[1]])]      # one rate at its limit 0
    return min(options, key=lambda r: rms(maps, r))


def rms(maps: list[tuple], rates: np.ndarray) -> float:
    """Rms error of log(value) with these rates, each map with its own start value."""
    X, y = centred(maps)
    return float(np.sqrt(np.mean((y + X @ rates) ** 2)))


def leave_one_out(runs: dict[str, dict], key: str, rng: np.random.Generator | None) -> dict[str, dict[str, float]]:
    """model -> run -> rms error of that run, predicted from the other runs."""
    data = {name: series(run, key, smooth(run["t_s"], run["slm_C"], rng)) for name, run in runs.items()}
    out = {model: {} for model in MODELS}
    for left in data:
        others = [m for name, maps in data.items() if name != left for m in maps]
        for model in MODELS:
            out[model][left] = rms(data[left], fit_rates(others, model))
    return out


def choose(errors: dict[str, dict[str, dict[str, float]]]) -> dict:
    """The rules set before the test. errors: "eta" / "check" -> model -> run -> rms. SLM instead of time: better for eta in
    at least need_runs runs, and the mean check error is not larger. Both instead of the better single model: better for
    eta in at least need_runs runs and a mean error smaller by at least both_gain, and the check not worse."""
    mean = lambda key, model: float(np.mean(list(errors[key][model].values())))
    wins = lambda a, b: sum(errors["eta"][a][r] < errors["eta"][b][r] for r in errors["eta"][a])
    slm_wins = wins("SLM", "time")
    slm = slm_wins >= SETTINGS["need_runs"] and mean("check", "SLM") <= mean("check", "time")
    single = "SLM" if slm else "time"
    both_wins = wins("both", single)
    both = (both_wins >= SETTINGS["need_runs"] and mean("eta", "both") <= (1 - SETTINGS["both_gain"]) * mean("eta", single)
            and mean("check", "both") <= mean("check", single))
    return {"model": "both" if both else single, "SLM_better_runs": slm_wins, "both_better_runs": both_wins,
            "mean": {key: {m: mean(key, m) for m in MODELS} for key in errors}}


def compare_models(runs: dict[str, dict]) -> dict:
    """The model test, repeated n_repeats times with the readings moved inside the sensor steps: the choice from the median
    errors, and how often each model is chosen."""
    rng = np.random.default_rng(SETTINGS["seed"])
    repeats = [{key: leave_one_out(runs, key, rng) for key in ("eta", "check")} for _ in range(SETTINGS["n_repeats"])]
    median = {key: {m: {name: float(np.median([r[key][m][name] for r in repeats])) for name in runs} for m in MODELS}
              for key in ("eta", "check")}
    chosen = [choose(r)["model"] for r in repeats]
    raw = {key: {m: {} for m in MODELS} for key in ("eta", "check")}
    for key in raw:
        data = {name: series(run, key) for name, run in runs.items()}
        for left in data:
            others = [m for name, maps in data.items() if name != left for m in maps]
            for m in MODELS:
                raw[key][m][left] = rms(data[left], fit_rates(others, m))
    return {"errors": median, "choice": choose(median), "chosen_share": {m: chosen.count(m) / len(chosen) for m in MODELS},
            "raw_readings": {"errors": raw, "choice": choose(raw)}}


def decay_numbers(runs: dict[str, dict], first_map: bool = False) -> dict:
    """One group of runs: decay time (min) and SLM change (C) to 1/e of eta and of the check, the spread (std) of the single
    maps' rates, value right after a new map, sudden drops of eta (real_warm.jumps)."""
    out = {}
    for key in ("eta", "check"):
        maps = [m for run in runs.values() for m in series(run, key, smooth(run["t_s"], run["slm_C"]), first_map)]
        per_min, per_C, both = (fit_rates(maps, model) for model in MODELS)
        single = np.array([[-np.polyfit(x[:, 0], y, 1)[0], -np.polyfit(x[:, 1], y, 1)[0]] for x, y in maps])
        inverse = lambda v: float(1 / v) if v > 0 else None
        out[key] = {"maps": len(maps), "T_min": inverse(per_min[0]), "C_per_1e": inverse(per_C[1]),
                    "rate_per_min": float(per_min[0]), "rate_per_C": float(per_C[1]),
                    "rates_both": both.tolist(), "spread_per_min": float(single[:, 0].std(ddof=1)) if len(maps) > 1 else None,
                    "spread_per_C": float(single[:, 1].std(ddof=1)) if len(maps) > 1 else None}
    use = [m for run in runs.values() for m in run["maps"][0 if first_map else 1:]]
    fits = [{"residuals": f["residuals"], "span_s": float(np.ptp(m["t_eta_s"])), "eta_peak": f["eta_peak"]} for m in use
            if len(m["eta"]) >= SETTINGS["min_values"] for f in [real_warm.fit_decay(m["t_eta_s"] - m["t_map_s"], m["eta"])]]
    jump = real_warm.jumps(fits)
    later = [m for run in runs.values() for m in run["maps"][1:]]
    return {**out, "eta_after_map": float(np.median([m["eta"][0] for m in later if len(m["eta"])])),
            "eta_peak": float(np.median([f["eta_peak"] for f in fits])),
            "check_after_map": float(np.median([m["check"][0] for m in later if len(m["check"])])),
            "check_after_map_std": float(np.std([m["check"][0] for m in later if len(m["check"])])),
            "eta_noise_pct": float(100 * np.std(np.concatenate([f["residuals"] for f in fits]))),
            "jumps": {k: v for k, v in jump.items() if k != "limit_log"}}


def agree(a: dict, b: dict) -> dict:
    """Do two groups of decay_numbers() agree? Difference of their rates against the spread between single maps (standard
    error from both groups); True below 2."""
    out = {}
    for key in ("eta", "check"):
        for unit in ("per_min", "per_C"):
            se = np.hypot(a[key][f"spread_{unit}"] / np.sqrt(a[key]["maps"]), b[key][f"spread_{unit}"] / np.sqrt(b[key]["maps"]))
            z = float(abs(a[key][f"rate_{unit}"] - b[key][f"rate_{unit}"]) / se)
            out[f"{key}_{unit}"] = {"difference_in_errors": z, "agree": z < 2}
    return out


def photo_rates(path: Path) -> dict:
    """A fixed-pattern photo run after skip_s: loss of log(correlation) of all photo pairs up to photo_max_lag_s with at least
    photo_min_corr, against the lag (min) and the SLM change (C): rates of the three models with a free start value (the
    loss from one photo to the next) and their rms error. Pairs overlap: a description, no test."""
    run = load_run(path)
    C, t = correlations(run["frames"]), run["t_s"]
    T = np.polyval(np.polyfit(t / 3600.0, run["slm_C"], SETTINGS["smooth_degree"]), t / 3600.0)
    i, j = np.triu_indices(len(t), 1)
    use = (t[i] >= SETTINGS["photo_skip_s"]) & (t[j] - t[i] <= SETTINGS["photo_max_lag_s"]) & (C[i, j] >= SETTINGS["photo_min_corr"])
    i, j = i[use], j[use]
    pairs = [(np.column_stack([(t[j] - t[i]) / 60.0, np.abs(T[j] - T[i])]), np.log(C[i, j]))]
    out = {"slm_rate_C_per_min": float((T[-1] - T[np.argmax(t >= SETTINGS["photo_skip_s"])]) / (t[-1] - SETTINGS["photo_skip_s"]) * 60)}
    for model in MODELS:
        rates = fit_rates(pairs, model)
        out[model] = {"T_min": float(1 / rates[0]) if rates[0] > 0 else None, "C_per_1e": float(1 / rates[1]) if rates[1] > 0 else None,
                      "rms": rms(pairs, rates)}
    return out


def load_runs() -> dict[str, dict]:
    """The runs of WARM_UPDATE."""
    root = Path(SETTINGS["data_root"])
    return {name: agent_run(root / folder, root / database) for name, (folder, database) in SETTINGS["runs"].items()}


def common_value(runs: dict[str, dict], key: str) -> dict:
    """The SLM change (C) to 1/e of all maps of these runs together, and how sure it is: the largest share of one map in the fit,
    the value without each run, and the spread (std) of its log when the maps are drawn again at random n_draws times."""
    data = {name: series(run, key, smooth(run["t_s"], run["slm_C"])) for name, run in runs.items()}
    maps, value = [m for own in data.values() for m in own], lambda some: 1 / float(fit_rates(some, "SLM")[1])
    weight = np.array([np.sum((x[:, 1] - x[:, 1].mean()) ** 2) for x, _ in maps])
    rng = np.random.default_rng(SETTINGS["seed"])
    drawn = [fit_rates([maps[i] for i in rng.integers(0, len(maps), len(maps))], "SLM")[1] for _ in range(SETTINGS["n_draws"])]
    logs = np.log([rate for rate in drawn if rate > 0])
    return {"C_per_1e": value(maps), "maps": len(maps), "largest_share": float(weight.max() / weight.sum()), "std_log": float(logs.std()),
            "without_run": {left: value([m for name, own in data.items() if name != left for m in own]) for left in data}}


def print_numbers(groups: dict[str, dict]) -> None:
    """One line per group."""
    f = lambda v, d: "  none" if v is None else f"{v:6.{d}f}"
    print(f"{'group':28} {'maps':>4} | {'eta T min':>9} {'C/1e':>6} | {'check T':>7} {'C/1e':>6} | {'eta new':>7} {'check new':>9} | drops, per min, size")
    for name, g in groups.items():
        j = g["jumps"]
        print(f"{name:28} {g['eta']['maps']:4d} | {f(g['eta']['T_min'], 1):>9} {f(g['eta']['C_per_1e'], 2)} | {f(g['check']['T_min'], 1):>7} "
              f"{f(g['check']['C_per_1e'], 2)} | {g['eta_after_map']:7.1f} {g['check_after_map']:9.3f} | {j['n']}, {j['per_min']:.3f}, {j['median_size']:.3f}")


def main() -> dict:
    """All fits and the model test; writes real_drift.json."""
    runs = load_runs()
    pick = lambda names: {n: runs[n] for n in names}
    sets = {**{n: [n] for n in runs}, "OLD runs": SETTINGS["old"], "NEW runs": SETTINGS["new"], "chosen from": SETTINGS["choose_from"],
            "checked on": SETTINGS["check_on"]}
    groups = {name: decay_numbers(pick(names)) for name, names in sets.items()}
    with_first = {name: decay_numbers(pick(names), True) for name, names in sets.items()}
    print_numbers(groups)
    print("\nwith the first map of every run:")
    print_numbers(with_first)
    agreement = agree(groups["OLD runs"], groups["NEW runs"])
    print("\nold against new (difference in standard errors): " + ", ".join(f"{k} {v['difference_in_errors']:.1f}" for k, v in agreement.items()))
    common = {name: {key: common_value(pick(SETTINGS[part]), key) for key in ("eta", "check")}
              for name, part in (("chosen from", "choose_from"), ("checked on", "check_on"))}
    for name, both in common.items():
        for key, c in both.items():
            print(f"{name}, {key}: common value {c['C_per_1e']:.3f} C (x/: {np.exp(c['std_log']):.2f}), largest share of one map "
                  f"{c['largest_share']:.2f}, without " + ", ".join(f"{n} {v:.3f}" for n, v in c["without_run"].items()))
    test = compare_models(runs)
    for key in ("eta", "check"):
        print(f"\n{key}: rms error of the left-out run")
        for m in MODELS:
            e = test["errors"][key][m]
            print(f"  {m:5} " + "  ".join(f"{n} {v:.4f}" for n, v in e.items()) + f"  | mean {np.mean(list(e.values())):.4f}")
    print(f"\nchoice: {test['choice']}\nchosen in the repeats: {test['chosen_share']}\nwith the raw readings: {test['raw_readings']['choice']}")
    photos = {name: photo_rates(Path(SETTINGS["data_root"]) / path) for name, path in SETTINGS["photo_runs"].items()}
    for name, p in photos.items():
        print(f"{name:22} SLM {p['slm_rate_C_per_min']:+.4f} C/min " + "; ".join(
            f"{m}: T {p[m]['T_min'] and round(p[m]['T_min'], 1)}, C {p[m]['C_per_1e'] and round(p[m]['C_per_1e'], 3)}, rms {p[m]['rms']:.3f}" for m in MODELS))
    result = {"groups": groups, "with_first_map": with_first, "old_against_new": agreement, "common_value": common, "model_test": test, "photo_runs": photos,
              "clock_spread_s": {n: r["clock_spread_s"] for n, r in runs.items()}}
    out = Path(SETTINGS["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "real_drift.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {out / 'real_drift.json'}")
    return result


def made_up(rng: np.random.Generator, slm_rate: float, per_min: float, per_C: float, n_maps: int = 6) -> dict:
    """A made-up run: maps every 8 min, the SLM warms at slm_rate (C/min, slowing down) and is read in sensor steps, eta and the
    check fall with the given rates."""
    t = np.arange(1, 16 * n_maps + 1) * 30.0
    slm = lambda s: 28 + slm_rate * 40 * (1 - np.exp(-np.asarray(s) / 2400.0))
    step, maps = SETTINGS["slm_step_C"], []
    for k in range(n_maps):
        mine = t[16 * k:16 * (k + 1)]
        start = mine[0] - 25.0
        loss = lambda s: per_min * (s - start) / 60 + per_C * np.abs(slm(s) - slm(start))
        maps.append({"map": k, "t_map_s": start, "t_eta_s": mine, "eta": 42 * np.exp(-loss(mine) + rng.normal(0, 0.02, 16)),
                     "t_check_s": mine[::2], "check": 0.945 * np.exp(-loss(mine[::2]) + rng.normal(0, 0.004, 8))})
    return {"t_s": t, "slm_C": np.round(slm(t) / step) * step, "maps": maps, "clock_spread_s": 0.0}


def self_test() -> None:
    """The model test finds the true cause in made-up runs; cooling counts like warming; the real files are read right."""
    slm_rates = {"a": 0.03, "b": 0.012, "c": 0.02, "d": 0.008, "e": -0.025}
    for cause, (per_min, per_C) in {"time": (1 / 40, 0.0), "SLM": (0.0, 1 / 0.45), "both": (1 / 60, 1 / 0.6)}.items():
        rng = np.random.default_rng(1)
        runs = {name: made_up(rng, rate, per_min, per_C) for name, rate in slm_rates.items()}
        choice = compare_models(runs)["choice"]
        g = decay_numbers(runs)
        print(f"made-up drift from {cause}: chosen {choice['model']}, mean eta errors {choice['mean']['eta']}")
        assert choice["model"] == cause, choice
        if cause == "time":
            assert abs(g["eta"]["T_min"] / 40 - 1) < 0.1 and abs(g["check"]["T_min"] / 40 - 1) < 0.1
        if cause == "SLM":
            c = common_value(runs, "eta")
            assert abs(c["C_per_1e"] / 0.45 - 1) < 0.1 and c["std_log"] < 0.1 and len(c["without_run"]) == 5, c
            assert abs(g["eta"]["C_per_1e"] / 0.45 - 1) < 0.1, g["eta"]
            assert abs(decay_numbers({"e": runs["e"]})["eta"]["C_per_1e"] / 0.45 - 1) < 0.2, "cooling counts like warming"
    if Path(SETTINGS["data_root"], SETTINGS["runs"]["24 Dec rules"][0]).exists():
        for name, run in load_runs().items():
            assert run["clock_spread_s"] < 10, (name, run["clock_spread_s"])
            assert all(len(m["check"]) == 0 or m["check"][0] > 0.9 for m in run["maps"][1:]), "a check belongs to its own map"
        print("real runs: the two clocks agree, every check belongs to its map")
    else:
        print("real files not found: made-up runs only")
    print("warm_update.py self-test passed")


if __name__ == "__main__":
    self_test() if "--test" in sys.argv else main()
