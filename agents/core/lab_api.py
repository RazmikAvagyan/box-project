"""
lab_api.py - the lab interface every lab provides, and the simulated lab.

Lab is the interface (the agents use nothing else, always through agents.core.safe_lab.SafeLab): wait, clock,
get_temperature, get_status, set_target, set_control, set_mode, set_pid, set_duty, measure_map, check_map, focus, note, actor, run_id, plus
truth() (the true temperature, for plots only: on the simulated lab, None on a real one), get_log() and n_points (the
camera points, None if unknown). Two labs implement it: SimLab here and real_lab.lab.RealLab (the real box).
A hardware failure raises LabError; the team graph puts the lab in its safe state and goes on.

SimLab (also called LabAPI, its old name) holds the fake optics lab (optics_simulation) and the temperature-controlled box
(box_simulation.thermostat) on one shared clock. An agent can only do what an experimenter
could: wait, read the thermometer (Kalman and raw, never the true temperature), change the
box target, switch the control on or off, measure a map with GGS, check it and focus with it.

With a LabState (state.py), every public action is also written to the lab database, together
with a thermometer row every temperature_every_s; api.actor says who did it.

The sample follows the true box temperature as in drift_test: X_true = sample.at(T_true), a
lab.TemperatureSample that is exactly X0 at OPTICS T_ref_C (fixed; set_target never changes it).
Row convention (as in lab.py): E_out = E_in @ X, (L x M) = (L x N) @ (N x M).
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod

import numpy as np

from agents.core.safe_lab import CONTROL_OFF, MODES, ControlOffError, duty_outside, pid_outside
from box_simulation import thermostat
from config import BASELINE, DRIFT_TEST, LAB_API, LAB_LIMITS, OPTICS, REAL_BOX, REAL_WARM, REAL_WARM_OLD, STATE
from optics_simulation import ggs, lab, metrics

SETTINGS = {**DRIFT_TEST, **LAB_API}   # same lab, camera, GGS, box and sample settings as drift_test


class LabError(RuntimeError):
    """A hardware error of a lab (box not answering, camera failure, ...)."""


class ReadOnlyError(LabError):
    """A write to a lab part that may only be read (e.g. the box while its cooler is broken)."""
    read_only = True                    # SafeLab reports it as a refused action (it does not import this module)


class Lab(ABC):
    """The interface of every lab. Attributes: clock (lab time in s), actor (who acts now, written to the database),
    run_id (the run in the lab database, or None), n_points (camera points, or None if unknown)."""

    last_focus_image = None     # the camera picture the last focus took itself, only for looking: {"point", "values" (H x W), "row",
                                # "col" (the point's pixel), "divisor" (exposure = normal / divisor)}; None without one

    def __init__(self):
        self.actor, self.run_id, self.n_points, self.log = "operator", None, None, []

    def _log(self, text: str) -> None:
        """Add one line 't=...s text' to the log."""
        self.log.append(f"t={self.clock:.0f}s {text}")

    def get_log(self) -> list[str]:
        """All log lines so far, like 't=1200s check_map 0.871'."""
        return list(self.log)

    def read_status(self) -> dict:
        """get_status() without its "get_status" log line (a status panel that polls; nothing else changes)."""
        status = self.get_status()
        if self.log and self.log[-1] == f"t={self.clock:.0f}s get_status":
            self.log.pop()
        return status

    def reading_age_s(self) -> float | None:
        """None if the last get_temperature / get_status gave a live reading; else (a real lab that reused its last good
        reading after a missed one) the age of that reading in s."""
        return None

    def info(self) -> dict:
        """What is real: {"optics_fake": a fake SLM and camera stand in for the real ones, "box_read_only": the box
        takes no writes}. Both False on the simulated lab (all of it is simulated)."""
        return {"optics_fake": False, "box_read_only": False}

    def truth(self) -> dict | None:
        """{"T_true": true box temperature in C} for plots only; None when nobody knows it (a real lab)."""
        return None

    def slm_temperature(self) -> float | None:
        """The SLM temperature in C; None if this lab has none."""
        return None

    @abstractmethod
    def wait(self, seconds: float) -> None:
        """Let lab time pass."""

    @abstractmethod
    def get_temperature(self) -> dict:
        """Thermometer in C: "kalman", "raw", "target" and "room" (None if unknown); never the true temperature. The
        real lab adds both of its room sensors ("room_internal", "room_probe") and the name of the main one ("room_sensor")."""

    @abstractmethod
    def get_status(self) -> dict:
        """Time, Kalman temperature, target, control (own control on), mode ("off" / "pid" / "pid_kalman"), manual (manual
        cooler power active), kp, ki, kd, duty, map age (s), last check_map value and last eta."""

    def confirm(self, wanted: dict) -> dict:
        """Read the status again (REAL_BOX confirm_reads times at most, nothing is sent): are the values of wanted (keys
        of get_status) really there? {"confirmed": bool, "read": the values read, None without an answer}."""
        for k in range(REAL_BOX["confirm_reads"]):
            if k:
                time.sleep(REAL_BOX["confirm_wait_s"])
            status = self.read_status()
            read = None if status.get("reading_error") else {key: status.get(key) for key in wanted}
            if read is not None and all(_same(key, read[key], value) for key, value in wanted.items()):
                return {"confirmed": True, "read": read}
        return {"confirmed": False, "read": read}

    @abstractmethod
    def set_target(self, T: float) -> dict:
        """New box target in C. Returns confirm()."""

    @abstractmethod
    def set_control(self, on: bool) -> dict:
        """Switch the box's own control on or off; off also ends manual cooler power. On only undoes an off of this method:
        after set_mode("off"), a person's choice, it raises ControlOffError. Returns confirm()."""

    @abstractmethod
    def set_mode(self, mode: str) -> dict:
        """The box's own control: "off" (also ends manual cooler power), "pid" (on the raw temperature) or "pid_kalman" (on
        the filtered one); ValueError for another word. Returns confirm()."""

    @abstractmethod
    def set_pid(self, kp: float, ki: float, kd: float) -> dict:
        """New PID gains of the box (ValueError outside LAB_LIMITS pid_limits). Returns confirm()."""

    @abstractmethod
    def set_duty(self, duty: int, timeout_s: float = 10) -> dict:
        """Manual cooler power duty (0 .. max_duty) for timeout_s, then the box's PID again; -1 cancels manual mode
        (ValueError outside LAB_LIMITS duty_limits / timeout_limits). Returns the lab's answer."""

    @abstractmethod
    def measure_map(self) -> dict:
        """Measure a new map; returns {"n_iter", "lab_time_s", "compute_time_s"}."""

    @abstractmethod
    def check_map(self) -> float:
        """Prediction correlation of the stored map on the current sample."""

    @abstractmethod
    def focus(self, point: int) -> float:
        """Focus on camera point `point` with the stored map; returns the enhancement eta."""

    @abstractmethod
    def note(self, text: str, level: str = "info") -> None:
        """A note ("info" or "warning") in the log and the lab database."""


def _same(key: str, read, wanted) -> bool:
    """Does a value read from the box fit the one sent? The box gives the target with 2 decimals, a gain with 6 digits."""
    if read is None:
        return False
    if key == "target":
        return abs(read - wanted) < 0.0051
    return math.isclose(read, wanted, rel_tol=1e-5) if isinstance(wanted, float) else read == wanted


class SimLab(Lab):
    """The simulated lab behind the Lab interface; every call adds one line to the log."""

    def __init__(self, seed: int = 0, state=None, run_name: str = "run", box_settings: dict | None = None,
                 lab_settings: dict | None = None, sim_settings: dict | None = None, sample_at_start: bool = False,
                 slm: dict | None = None):
        """Build the lab and the box; seed shifts every seed in SETTINGS (seed=0 gives the drift_test seeds).

        state: optional LabState; then a run named run_name is started and every action is recorded.
        box_settings: optional THERMOSTAT overrides for this lab only (e.g. other PID gains).
        lab_settings: optional OPTICS overrides for this lab only (e.g. time_drift_tau_min; time_drift_jump_per_min
        and time_drift_jump_rad add sudden jumps, see lab.TemperatureSample).
        sim_settings: optional SETTINGS overrides for this lab only (e.g. camera noise, measure_map_s).
        sample_at_start: True sets the sample to its state at clock 0 when the clock restarts after the warm-up. False
        (the old behaviour, kept so the existing time-drift results stay the same) leaves the sample of the end of the
        warm-up (warmup_s of time drift later) until the first second passes, so a map at clock 0 sees it.
        slm: optional {"start_C", "end_C", "tau_min"}: the lab has an SLM temperature (slm_temperature(), get_status "slm_C")
        that goes from start_C to end_C, and the sample follows it instead of the box temperature. None: as before.
        """
        super().__init__()
        s = self.s = {**SETTINGS, **(sim_settings or {})}
        self.n_points = s["M"]
        self.fake = lab.FakeLab(
            N=s["N"], M=s["M"], seed=s["seed"] + seed,
            noise_level=s["noise_level"], bit_depth=s["bit_depth"], full_scale=s["full_scale"],
            phase_error=s["phase_error"], flicker=s["flicker"], background=s.get("background", 0.0),
            phase_error_slow=s.get("phase_error_slow", 0.0),
        )
        self.X0 = self.fake.X_true.copy()                 # the sample at T_ref_C
        optics = {**OPTICS, **(lab_settings or {})}
        tau_min = self.drift_tau_min = optics["time_drift_tau_min"]
        jumps = optics.get("time_drift_jump_per_min")
        self.slm = slm
        T_ref = optics["T_ref_C"] if slm is None else slm["start_C"]
        self.sample = lab.TemperatureSample(self.X0, T_ref, s["T_c"], optics["T_step_C"], s["y_seed"] + seed,
                                            None if tau_min is None else 60.0 * tau_min, optics["time_drift_step_s"],
                                            None if jumps is None else jumps / 60.0, optics.get("time_drift_jump_rad", 0.0))
        self.E_test = lab.make_slm_patterns(s["n_test"], s["N"], np.random.default_rng(s["test_seed"] + seed))
        self.ggs_rng = np.random.default_rng(s["ggs_seed"] + seed)

        # The box at T0, already settled by the same warm-up as drift_test, control on.
        self.box = thermostat.Thermostat({**thermostat.SETTINGS, **(box_settings or {})}, s["box_seed"] + seed,
                                         s["T0"], s["T0"])
        self.clock = 0.0
        self.events = []                                  # (time_s, function) world events, see scenario.py
        self.state = None                                 # nothing is recorded during the warm-up
        self._advance(s["warmup_s"])
        self.clock = 0.0                                  # the clock starts after the warm-up
        if sample_at_start:
            self.fake.X_true = self.sample.at(self._sample_temperature(), self.clock)

        self.actor = "operator"
        self.state = state
        self._chosen_off = False                          # set_mode("off"): set_control(True) may not undo it
        self.run_id = None if state is None else state.start_run(run_name, seed, s)

        self.X_est = None
        self.map_time = None
        self.last_check = None
        self.last_eta = None
        self.log = []

    def slm_temperature(self) -> float | None:
        """The SLM temperature (C) at the lab clock; None without an SLM temperature."""
        if self.slm is None:
            return None
        return self.slm["end_C"] + (self.slm["start_C"] - self.slm["end_C"]) * math.exp(-self.clock / (60.0 * self.slm["tau_min"]))

    def _sample_temperature(self) -> float:
        """The temperature (C) the sample follows: the SLM's if the lab has one, else the box's."""
        return self.box.T if self.slm is None else self.slm_temperature()

    def _advance(self, seconds: float) -> None:
        """Step the box forward 1 s at a time; after each second the sample follows the true temperature
        and every world event whose time has come runs once."""
        steps_per_s = int(round(1.0 / thermostat.SETTINGS["dt"]))
        for _ in range(int(round(seconds))):
            for _ in range(steps_per_s):
                self.box.step()
            self.clock += 1.0
            if self.state is not None and int(self.clock) % STATE["temperature_every_s"] == 0:
                self.state.add_temperature(self.run_id, self.clock, float(self.box.x), float(self.box.z),
                                           float(self.box.target), int(self.box.duty))
            self.fake.X_true = self.sample.at(self._sample_temperature(), self.clock)
            for event in [e for e in self.events if e[0] <= self.clock]:
                self.events.remove(event)
                event[1]()

    def _record(self, t_s: float, action: str, args: dict, result) -> None:
        """Write one action (started at lab time t_s) to the lab database, if there is one, and commit."""
        if self.state is not None:
            self.state.add_action(self.run_id, t_s, self.actor, action, args, result)
            self.state.commit()

    def note(self, text: str, level: str = "info") -> None:
        """Write a note ("info" or "warning") to the log and to the lab database."""
        self._log(f"{level.upper()} {text}")
        if self.state is not None:
            self.state.add_note(self.run_id, self.clock, self.actor, level, text)
            self.state.commit()

    def wait(self, seconds: float) -> None:
        """Let lab time pass (whole seconds)."""
        t_start = self.clock
        self._advance(seconds)
        self._log(f"wait {seconds:g} s")
        self._record(t_start, "wait", {"seconds": seconds}, None)

    def get_temperature(self) -> dict:
        """Last thermometer values in C: Kalman estimate, raw reading, the target and the room sensor (never the true
        box temperature)."""
        reading = {"kalman": float(self.box.x), "raw": float(self.box.z), "target": float(self.box.target),
                   "room": float(self.box.box.s["T_room"])}
        self._log(f"get_temperature kalman {reading['kalman']:.3f} raw {reading['raw']:.3f}")
        return reading

    def set_target(self, T: float) -> dict:
        """New box target in C."""
        self.box.target = T
        self._log(f"set_target {T:g}")
        self._record(self.clock, "set_target", {"T": T}, None)
        return self.confirm({"target": T})

    def set_control(self, on: bool) -> dict:
        """Switch the PID on or off (off: duty 0, the box drifts toward room temperature)."""
        if on and self._chosen_off:
            raise ControlOffError(CONTROL_OFF)
        self.box.control = on
        if not on:
            self.box.set_manual(-1, 0)
        self._log(f"set_control {'on' if on else 'off'}")
        self._record(self.clock, "set_control", {"on": on}, None)
        return self.confirm({"control": on} if on else {"mode": "off", "manual": False})

    def set_mode(self, mode: str) -> dict:
        """The box's own control as in the firmware: "pid" gets the raw reading, "pid_kalman" the filtered one; the error
        sum starts again. "off" also ends manual cooler power."""
        if mode not in MODES:
            raise ValueError(f"set_mode: unknown mode {mode!r}, expected one of {MODES}")
        if mode != self._mode():
            self.box.pid.reset()
        self.box.control, self._chosen_off = mode != "off", mode == "off"
        if mode == "off":
            self.box.set_manual(-1, 0)
        else:
            self.box.use_kalman = mode == "pid_kalman"
        self._log(f"set_mode {mode}")
        self._record(self.clock, "set_mode", {"mode": mode}, None)
        return self.confirm({"mode": mode, **({"manual": False} if mode == "off" else {})})

    def _mode(self) -> str:
        """The mode of the simulated box."""
        return "off" if not self.box.control else "pid_kalman" if self.box.use_kalman else "pid"

    def set_pid(self, kp: float, ki: float, kd: float) -> dict:
        """New PID gains (ValueError outside LAB_LIMITS pid_limits); the error sum is kept (the box's firmware clears it,
        here and at a new target; left as it is, so that older results stay the same)."""
        if pid_outside(kp, ki, kd):
            raise ValueError(f"set_pid: {pid_outside(kp, ki, kd)}")
        self.box.pid.Kp, self.box.pid.Ki, self.box.pid.Kd = kp, ki, kd
        self._log(f"set_pid {kp:g}/{ki:g}/{kd:g}")
        self._record(self.clock, "set_pid", {"kp": kp, "ki": ki, "kd": kd}, None)
        return self.confirm({"kp": float(kp), "ki": float(ki), "kd": float(kd)})

    def set_duty(self, duty: int, timeout_s: float = 10) -> dict:
        """Manual cooler power for timeout_s of lab time, then the simulated PID again; -1 cancels (ValueError outside
        the limits). Returns {"duty", "timeout_s", "manual"}."""
        if duty_outside(duty, timeout_s):
            raise ValueError(f"set_duty: {duty_outside(duty, timeout_s)}")
        self.box.set_manual(duty, timeout_s)
        answer = {"duty": duty, "timeout_s": timeout_s, "manual": duty != -1}
        self._log(f"set_duty {duty} for {timeout_s:g} s" if duty != -1 else "set_duty cancel")
        self._record(self.clock, "set_duty", {"duty": duty, "timeout_s": timeout_s}, answer)
        return answer

    def measure_map(self) -> dict:
        """Take L photos of the current sample and recover the map with GGS; takes measure_map_s of lab time.

        Returns: {"n_iter": GGS iterations, "lab_time_s": lab time, "compute_time_s": GGS run time}.
        """
        s = self.s
        t_start = self.clock
        E_in = self.fake.patterns(s["L_ratio"] * s["N"])          # (L x N)
        A = lab.amplitude(self.fake.measure(E_in))               # (L x M)
        t0 = time.perf_counter()
        self.X_est, info = ggs.recover(E_in, A, self.ggs_rng, max_iter=s["max_iter"], tol=s["tol"],
                                       n_restarts=s["n_restarts"], restart_threshold=s["restart_threshold"])
        compute = time.perf_counter() - t0
        self.map_time = self.clock
        self._advance(s["measure_map_s"])
        self._log(f"measure_map {info['n_iter']} iterations")
        result = {"n_iter": int(info["n_iter"]), "lab_time_s": s["measure_map_s"], "compute_time_s": compute}
        if self.state is not None:
            self.state.add_map(self.run_id, t_start, "measure", None, self.clock - t_start)
        self._record(t_start, "measure_map", {}, result)
        return result

    def check_map(self) -> float:
        """Prediction correlation (Pearson) of the stored map on the current sample; takes check_map_s of lab time."""
        t_start = self.clock
        self.last_check = metrics.prediction_correlation(self.E_test, self.X_est, self.fake.measure(self.E_test))
        self._advance(self.s["check_map_s"])
        self._log(f"check_map {self.last_check:.3f}")
        if self.state is not None:
            self.state.add_map(self.run_id, t_start, "check", self.last_check, self.clock - t_start)
        self._record(t_start, "check_map", {}, self.last_check)
        return self.last_check

    @staticmethod
    def _focus_image(point: int, I_out: np.ndarray) -> dict | None:
        """last_focus_image of the M camera values, row by row in a square; None if M is no square number."""
        side = math.isqrt(len(I_out))
        if side * side != len(I_out):
            return None
        return {"point": point, "values": I_out.reshape(side, side), "row": point // side, "col": point % side, "divisor": 1}

    def focus(self, point: int) -> float:
        """Focus on camera point `point` with the stored map; returns the enhancement eta. Takes focus_s of lab time."""
        # A focus spot would saturate the fixed exposure; use auto scale for this photo, as in main.py.
        t_start = self.clock
        full_scale, self.fake.full_scale = self.fake.full_scale, None
        result = metrics.focus_test(self.fake, self.X_est, targets=[point])
        self.last_eta, self.last_focus_image = result["eta_mean"], self._focus_image(point, result["I_out"])
        self.fake.full_scale = full_scale
        self._advance(self.s["focus_s"])
        self._log(f"focus {point} eta {self.last_eta:.1f}")
        if self.state is not None:
            self.state.add_focus(self.run_id, t_start, point, self.last_eta)
        self._record(t_start, "focus", {"point": point}, self.last_eta)
        return self.last_eta

    def get_status(self) -> dict:
        """Time, Kalman temperature, target, control, mode, manual, gains, duty, map age (s), last check_map value, last eta."""
        manual, pid = self.box.manual_steps > 0, self.box.pid
        status = {
            "time_s": self.clock,
            "kalman": float(self.box.x),
            "target": float(self.box.target),
            "control": self.box.control,
            "mode": self._mode(),
            "manual": manual,
            "kp": float(pid.Kp), "ki": float(pid.Ki), "kd": float(pid.Kd),
            "duty": int(self.box.manual_duty if manual else self.box.duty),
            "map_age_s": None if self.map_time is None else self.clock - self.map_time,
            "last_check": self.last_check,
            "last_eta": self.last_eta,
            **({} if self.slm is None else {"slm_C": self.slm_temperature()}),
        }
        self._log("get_status")
        return status

    def truth(self) -> dict:
        """{"T_true": the true box temperature in C}, for plots and summaries only (never for an agent's decisions)."""
        return {"T_true": self.box.T}


LabAPI = SimLab                     # the old name of the simulated lab


def warm_lab(seed: int = 0, variant: str = "closed", values: str = "new", slm_start_C: float | None = None, **kwargs) -> SimLab:
    """The simulated lab in the real warmed-up state, box "closed", "half open" or "open" (REAL_WARM). The sample follows
    the lab's own SLM temperature (slm_temperature(), get_status "slm_C"), warming or cooling, with this run's own
    lab.slm_C_per_1e (C for a fall of eta and check to 1/e; drawn log-uniform with rng (draw_seed, seed), x slow_factor);
    the fast changes are a phase error that is new for every photo. slm_start_C: SLM temperature at the start (None: drawn).
    values "old" (REAL_WARM_OLD, "closed" and "open" only): the time drift until 2026-12-28, its tau (min) is
    lab.drift_tau_min. kwargs go to SimLab (state, run_name, box_settings)."""
    if values == "old":
        w = REAL_WARM_OLD
        lo, hi = np.log(w["tau_field_range_min"])
        tau = float(np.exp(np.random.default_rng([w["draw_seed"], seed]).uniform(lo, hi)))
        tau *= {"closed": 1.0, "open": w["box_open_factor"]}[variant]
        optics = {"time_drift_tau_min": tau, "time_drift_jump_per_min": w["eta_jumps_per_min"],
                  "time_drift_jump_rad": w["jump_rad"]}
        return SimLab(seed, lab_settings=optics, sim_settings=w["sim"], sample_at_start=True, **kwargs)
    w, rng = REAL_WARM, np.random.default_rng([REAL_WARM["draw_seed"], seed])
    C = float(np.exp(rng.uniform(*np.log(w["slm_C_per_1e_range"])))) * w["slow_factor"][variant]
    curve = w["slm"][variant]
    drawn = float(rng.uniform(*curve["start_range_C"]))
    slm = {"start_C": drawn if slm_start_C is None else slm_start_C, "end_C": curve["end_C"], "tau_min": curve["tau_min"]}
    # eta and the check follow |field correlation|^2 = exp(-2 |dT| / T_c), so T_c is twice the change for 1/e.
    sim = {**w["sim"], "phase_error": w["phase_error"][variant], "T_c": 2.0 * C}
    made = SimLab(seed, lab_settings={"T_step_C": w["T_step_C"]}, sim_settings=sim, sample_at_start=True, slm=slm, **kwargs)
    made.slm_C_per_1e = C
    return made


if __name__ == "__main__":
    api = LabAPI(seed=0)

    print("measure_map:", api.measure_map())
    r1 = api.check_map()
    print(f"check_map: {r1:.3f} (expect about 0.87)")
    eta = api.focus(SETTINGS["focus_target"])
    print(f"focus({SETTINGS['focus_target']}): eta {eta:.1f} (expect about 55-60 for this point)")

    api.set_control(False)
    api.wait(1800)
    print("temperature after 30 min without control:", api.get_temperature())
    r2 = api.check_map()
    print(f"check_map after 30 min without control: {r2:.3f} (limit < {BASELINE['check_threshold']:g}, "
          f"the re-measure threshold of the rules operator)")

    api.set_control(True)
    api.wait(1800)
    print("temperature after 30 min with control:", api.get_temperature())
    print("measure_map:", api.measure_map())
    r3 = api.check_map()
    print(f"check_map with a new map: {r3:.3f} (expect about 0.87)")

    gains = (api.box.pid.Kp, api.box.pid.Ki, api.box.pid.Kd)
    api.set_pid(3000.0, 0.36, 40.0)
    assert (api.box.pid.Kp, api.box.pid.Ki, api.box.pid.Kd) == (3000.0, 0.36, 40.0)
    try:
        api.set_pid(3000.0, 11.0, 40.0)
        raise AssertionError("a gain outside pid_limits must raise")
    except ValueError as error:
        print(f"set_pid out of range: {error}")
    api.set_pid(*gains)
    print("get_status:", api.get_status())

    # The box's own control: "pid" works on the raw reading, "pid_kalman" on the filtered one; every write is read back.
    class Watched:
        """The PID with its last input kept."""
        def __init__(self, pid):
            self.pid, self.e = pid, None

        def __getattr__(self, name):
            return getattr(self.pid, name)

        def update(self, e):
            self.e = e
            return self.pid.update(e)
    own, box = SimLab(seed=1), None
    box = own.box
    box.pid = Watched(box.pid)
    for mode, source in [("pid", "z"), ("pid_kalman", "x")]:
        assert own.set_mode(mode) == {"confirmed": True, "read": {"mode": mode}}
        own.wait(1)
        assert box.pid.e == getattr(box, source) - box.target and box.z != box.x, mode
    box.pid = box.pid.pid
    assert own.set_target(19.5)["confirmed"] and own.set_pid(300.0, 4.0, 40.0)["read"] == {"kp": 300.0, "ki": 4.0, "kd": 40.0}
    # Off also ends manual cooler power. set_control(True) undoes its own off, never a chosen "off".
    for off in (lambda: own.set_control(False), lambda: own.set_mode("off")):
        own.set_duty(500, 30)
        assert own.get_status()["manual"] and own.get_status()["duty"] == 500
        assert off() == {"confirmed": True, "read": {"mode": "off", "manual": False}}
        own.wait(1)
        assert own.get_status()["duty"] == 0 and own.get_status()["target"] == 19.5
        if not own._chosen_off:
            assert own.set_control(True)["confirmed"] and own.get_status()["mode"] == "pid_kalman"
    try:
        own.set_control(True)
        raise AssertionError("a chosen off must stay")
    except ControlOffError as error:
        print(f"set_control(True) after set_mode('off'): {error}")
    assert own.get_status()["mode"] == "off" and own.set_mode("pid")["confirmed"] and own.set_control(True)["confirmed"]
    assert own.get_status()["mode"] == "pid"
    try:
        own.set_mode("fast")
        raise AssertionError("an unknown mode must raise")
    except ValueError as error:
        print(error)
    own.read_status = lambda: {"mode": "pid", "reading_error": None}
    assert own.confirm({"mode": "off"}) == {"confirmed": False, "read": {"mode": "pid"}}, "a value that did not change"
    own.read_status = lambda: {"mode": "off", "reading_error": "no answer"}
    assert own.confirm({"mode": "off"}) == {"confirmed": False, "read": None}, "an old value proves nothing"
    assert _same("target", 19.99, 19.994) and not _same("target", 20.0, 19.98) and not _same("ki", 0.004, 0.001)

    print("last 10 log lines:")
    for line in api.get_log()[-10:]:
        print(f"  {line}")

    assert r1 > 0.8 and r3 > 0.8, "a fresh map should predict the speckle well"
    # The interface: SimLab is a Lab; the true temperature only through truth(); the room sensor in the thermometer.
    assert isinstance(api, Lab) and api.truth()["T_true"] == api.box.T and "T_true" not in api.get_temperature()
    assert api.get_temperature()["room"] == api.box.box.s["T_room"]
    # Without control the box only warms toward T_room + P_internal / G (about 20.9 C), about +0.5 C in 30 min,
    # small against T_c = 1.6 C, so the old map keeps about 0.6. It must still count as stale [estimate].
    assert r2 < BASELINE["check_threshold"], "the old map should be stale after the box warmed up"
    # Manual cooler power: the duty holds for timeout_s, then the PID takes over; -1 cancels at once; limits checked.
    api.set_duty(500, 5)
    api.wait(3)
    assert api.get_status()["duty"] == 500 and api.box.manual_steps > 0
    api.wait(3)
    assert api.box.manual_steps == 0, "after timeout_s the PID takes over"
    api.set_duty(500, 30)
    api.wait(1)
    api.set_duty(-1)
    api.wait(1)
    assert api.box.manual_steps == 0 and api.get_status()["duty"] != 500, "a cancel gives the PID back at once"
    for duty, timeout_s in [(LAB_LIMITS["duty_limits"]["max_duty"] + 1, 5), (300, 0), (300, 31)]:
        try:
            api.set_duty(duty, timeout_s)
            raise AssertionError(f"set_duty({duty}, {timeout_s}) must raise")
        except ValueError as error:
            print(f"set_duty out of range: {error}")

    # The warm setting: only when asked for (the default lab has no time drift, no jumps, no background).
    assert api.drift_tau_min is None and api.sample.jump_rate_per_s is None and api.fake.background == 0.0
    warm = [warm_lab(seed, values="old") for seed in range(3)]
    taus = [w.drift_tau_min for w in warm]
    lo, hi = REAL_WARM_OLD["tau_field_range_min"]
    open_lab = warm_lab(0, "open", values="old")
    print(f"warm_lab, old values: tau_field {', '.join(f'{t:.1f}' for t in taus)} min (range {lo:g} .. {hi:g}); box open "
          f"{open_lab.drift_tau_min:.1f} min; map {warm[0].s['measure_map_s']} s, background {warm[0].fake.background:g}")
    assert all(lo <= t <= hi for t in taus) and len(set(taus)) == 3
    assert warm_lab(1, values="old").drift_tau_min == taus[1], "the same seed must draw the same tau"
    assert np.isclose(open_lab.drift_tau_min, taus[0] * REAL_WARM_OLD["box_open_factor"])
    assert warm[0].s["measure_map_s"] == REAL_WARM_OLD["sim"]["measure_map_s"] and warm[0].sample.jump_rate_per_s > 0
    T_ref = OPTICS["T_ref_C"]
    assert np.array_equal(warm[0].sample.at(T_ref + 0.5), warm[0].sample.at(T_ref)), "warm: no box temperature dependence"
    assert np.allclose(warm[0].fake.X_true, warm[0].sample.at(T_ref, 0.0)), "warm: the sample at clock 0 after the warm-up"
    # The new warm setting: the sample follows the SLM temperature the lab shows, warming or cooling, and nothing else.
    assert api.slm_temperature() is None and "slm_C" not in api.get_status() and not hasattr(api, "slm_C_per_1e")
    labs = {name: warm_lab(0, name) for name in REAL_WARM["slm"]}
    for name, w in labs.items():
        T0, X0 = w.get_status()["slm_C"], w.fake.X_true.copy()
        assert T0 == w.slm_temperature() and np.allclose(X0, w.sample.at(T0)), "the sample at the start"
        w.wait(600)
        T1 = w.get_status()["slm_C"]
        field = float(np.mean([abs(lab.column_correlation(X0, w.fake.X_true).mean())]))
        theory = np.exp(-abs(T1 - T0) / (2 * w.slm_C_per_1e))
        print(f"warm_lab, box {name}: SLM {T0:.2f} -> {T1:.2f} C in 10 min, eta falls to 1/e per {w.slm_C_per_1e:.2f} C; field "
              f"correlation {field:.3f} (theory {theory:.3f})")
        assert (T1 > T0) == (name == "closed") and abs(field - theory) < 0.04 and w.sample.tau_s is None
        assert np.array_equal(w.fake.X_true, w.sample.at(T1)), "the drift uses the SLM temperature the lab shows"
    assert np.isclose(labs["open"].slm_C_per_1e, labs["closed"].slm_C_per_1e * REAL_WARM["slow_factor"]["open"])
    assert warm_lab(0).slm_temperature() == warm_lab(0).slm_temperature() != warm_lab(1).slm_temperature()
    assert warm_lab(3, slm_start_C=29.2).slm_temperature() == 29.2
    print("lab_api.py self-test passed")
