"""
cooler_controller.py - a PC-side cooler controller: it reads the box thermometer every period_s and sets the cooler
power with set_duty (manual mode, timeout_s = timeout_periods x period_s), so the box's own PID is only the watchdog
fallback when the PC stops calling.

Controller is the interface (step(measurement, target, dt) -> duty, 0 .. LAB_LIMITS max_duty); one subclass = one
algorithm, so another one (e.g. RAG-based) can replace the PID later. PidKalmanController reuses thermostat.py: its
KalmanFilter on the raw reading (box model stepped once per period_s, CONTROLLER kalman overrides) and its PID on the
filtered value (CONTROLLER gains, duty clipped to 0 .. max_duty, anti-windup). The box can only cool: duty >= 0.

run_hold(lab, controller, target, duration_s) runs the loop on a SafeLab (operator role): set the box target (so the
fallback PID holds the same target), then read, set_duty, wait; one CSV row per step in CONTROLLER out_dir. At the end,
on Ctrl+C (or SIGTERM / SIGHUP: terminal closed, kill), on a refused action (PermissionError: e.g. a read-only box or the box outside duty_box_range_C, where SafeLab
cancels by itself) or any other error, it always calls set_duty(-1), so the box PID takes over again.

python -m agents.core.cooler_controller --test                                  self-test, simulated box only
python -m agents.core.cooler_controller --run --target 19.5 --duration 1800     simulated box (--lab sim, default)
python -m agents.core.cooler_controller --run --target 22.8 --duration 1800 --lab real   the real box (BOX_WRITE=1,
                                                                                         asks y/N before the first write)
"""

from __future__ import annotations

import argparse
import csv
import signal
from datetime import datetime
from pathlib import Path

from agents.core.safe_lab import SafeLab
from box_simulation import thermostat
from config import CONTROLLER as SETTINGS
from config import LAB_LIMITS, REAL_BOX

# room_C = the room device's internal sensor, room_probe_C = its external probe (empty in the simulation)
COLUMNS = ["time_s", "raw", "filtered", "target", "duty", "room_C", "room_probe_C"]


class Controller:
    """One cooler control algorithm. filtered: its latest temperature estimate in C (None if it keeps none)."""

    name = "controller"

    def __init__(self):
        self.filtered = None

    def step(self, measurement: dict, target: float, dt: float) -> int:
        """Duty (0 .. max_duty) for one period of dt s, from a get_temperature() dict ("raw", "kalman", ...) and the
        target in C."""
        raise NotImplementedError


class PidKalmanController(Controller):
    """thermostat.KalmanFilter on the raw reading, thermostat.PID on the filtered value, both stepped once per period."""

    name = "pid_kalman"

    def __init__(self, period_s: float = SETTINGS["period_s"], settings: dict | None = None):
        """period_s: the step length the Kalman model assumes; settings: CONTROLLER overrides (gains, kalman, ...)."""
        super().__init__()
        self.s = {**SETTINGS, **(settings or {})}
        self.period_s = period_s
        self.max_duty = LAB_LIMITS["duty_limits"]["max_duty"]
        self.pid = thermostat.PID(self.s["Kp"], self.s["Ki"], self.s["Kd"], self.max_duty,
                                  self.s["freeze_integral_when_saturated"])
        self.kalman, self.duty, self.target = None, 0, None

    def step(self, measurement: dict, target: float, dt: float) -> int:
        """Filter the raw reading (with the duty of the last step), then the PID; the integral restarts at a new
        target, as in the box firmware. dt is fixed at period_s by the Kalman model (run_hold keeps it)."""
        raw = float(measurement["raw"])
        if self.kalman is None:
            # The box model starts with its walls at the first reading (a settled box) and the cooler idle; the
            # filter's extra heat d takes up the rest (a different room, a cooler that was already running).
            s_kalman = {**thermostat.SETTINGS, **self.s["kalman"], "dt": self.period_s}
            self.kalman = thermostat.KalmanFilter(s_kalman, thermostat.BoxModel(s_kalman, raw))
        if target != self.target:
            self.pid.reset()
            self.target = target
        self.filtered = self.kalman.update(raw, self.duty)
        self.duty = int(self.pid.update(self.filtered - target))       # clipped to 0 .. max_duty by the PID
        return self.duty


def csv_path(out_dir: str | Path, lab_name: str, controller: Controller) -> Path:
    """A new CSV path <date_time>_<lab>_<controller>.csv in out_dir (a suffix _2, _3, ... if it exists already)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{lab_name}_{controller.name}"
    path, k = out / f"{stem}.csv", 1
    while path.exists():
        k += 1
        path = out / f"{stem}_{k}.csv"
    return path


def _interrupt(signum, frame) -> None:
    """Signal handler: SIGTERM / SIGHUP end the run like Ctrl+C, so the closing set_duty(-1) still runs."""
    raise KeyboardInterrupt(signal.Signals(signum).name)


def run_hold(lab: SafeLab, controller: Controller, target: float, duration_s: float,
             period_s: float = SETTINGS["period_s"], timeout_s: float | None = None, out_dir: str | Path | None = None,
             lab_name: str = "lab", install_signals: bool = True, stop=None, wait_slice_s: float = SETTINGS["stop_slice_s"],
             progress: dict | None = None, set_target: bool = True) -> dict:
    """Hold the box at target for duration_s with the controller (see the module docstring). Returns {"csv", "steps",
    "stopped_by": "completed" / "ctrl_c" (also SIGTERM / SIGHUP) / "stopped" (stop set) / "refused: ...", "cancelled":
    the closing set_duty(-1) went through}. Any other exception is raised again after the cancel.
    install_signals: SIGTERM / SIGHUP handlers for the run (main thread only; the old ones are restored at the end);
    False for a run in another thread. stop: a threading.Event, checked every step and between wait slices of
    wait_slice_s (None: one wait of period_s per step). progress: a dict filled while the run goes on (the result
    keys plus elapsed_s, last_raw, last_filtered, last_duty) and returned as the result. set_target False: the caller has
    already set the box target."""
    timeout_s = SETTINGS["timeout_periods"] * period_s if timeout_s is None else timeout_s
    path = csv_path(out_dir or SETTINGS["out_dir"], lab_name, controller)
    result = {"csv": path, "steps": 0, "stopped_by": "completed", "cancelled": False}
    if progress is not None:
        progress.update(result, elapsed_s=0.0, last_raw=None, last_filtered=None, last_duty=None)
        result = progress
    stopped = lambda: stop is not None and stop.is_set()
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        # SIGHUP does not exist on Windows (the lab PC).
        old_handlers = {} if not install_signals else {
            sig: signal.signal(sig, _interrupt) for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None))
            if sig is not None}
        try:
            if set_target:
                lab.set_target(target)
            start = lab.clock
            end = start + duration_s
            while lab.clock < end and not stopped():
                reading = lab.get_temperature()
                duty = controller.step(reading, target, period_s)
                lab.set_duty(duty, timeout_s)
                writer.writerow([f"{lab.clock:.2f}", reading["raw"], controller.filtered, target, duty,
                                 reading.get("room_internal"), reading.get("room_probe")])
                f.flush()
                result["steps"] += 1
                if progress is not None:
                    progress.update(elapsed_s=lab.clock - start, last_raw=reading["raw"],
                                    last_filtered=controller.filtered, last_duty=duty)
                if stop is None:
                    lab.wait(period_s)
                    continue
                waited = 0.0
                while waited < period_s and not stop.is_set():
                    lab.wait(min(wait_slice_s, period_s - waited))
                    waited += min(wait_slice_s, period_s - waited)
                if progress is not None:
                    progress["elapsed_s"] = lab.clock - start
            if stopped():
                result["stopped_by"] = "stopped"
        except KeyboardInterrupt:
            result["stopped_by"] = "ctrl_c"
        except PermissionError as error:
            result["stopped_by"] = f"refused: {error}"
        finally:
            try:
                lab.set_duty(-1, timeout_s)
                result["cancelled"] = True
            except Exception as error:                # the box falls back by itself after timeout_s anyway
                print(f"cancel of manual mode failed ({error}); the box PID takes over after {timeout_s:g} s")
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
    return result


def main(argv: list[str] | None = None, ask=input) -> int:
    """The --run CLI; returns the exit code (0 completed or stopped by Ctrl+C, 1 refused or not started)."""
    parser = argparse.ArgumentParser(description="PC-side cooler controller (PID + Kalman through set_duty)")
    parser.add_argument("--run", action="store_true", help="hold the box at --target for --duration s")
    parser.add_argument("--target", type=float, required=True, help="box target in C")
    parser.add_argument("--duration", type=float, required=True, help="s")
    parser.add_argument("--lab", choices=["sim", "real"], default="sim")
    parser.add_argument("--period", type=float, default=SETTINGS["period_s"], help="s, one set_duty this often")
    args = parser.parse_args(argv)
    max_duty = LAB_LIMITS["duty_limits"]["max_duty"]
    print(f"cooler controller on the {args.lab} box: target {args.target:g} C, duration {args.duration:g} s, period "
          f"{args.period:g} s, max duty {max_duty} / {REAL_BOX['duty_max']}")
    if args.lab == "real":
        if REAL_BOX["read_only"]:
            print("not started: the box is read-only (set BOX_WRITE=1 in .env to write)")
            return 1
        from real_lab import device_lock
        from real_lab.lab import OFF_AT_START, RealLab
        device_lock.start()                      # until the process ends; exit code 1 if another program has the devices
        lab = RealLab(None, "cooler_controller")
        if lab.read_status()["mode"] == "off":       # this controller cools by itself, the box's own control is its fallback
            print(f"note: {OFF_AT_START} after this hold or if this program stops")
        if ask("Start writing to the box? [y/N] ").strip().lower() != "y":
            print("not started")
            return 1
    else:
        from agents.core.lab_api import SimLab
        lab = SimLab(seed=SETTINGS["test"]["seed"])
    result = run_hold(SafeLab(lab, "cooler_controller", "operator"), PidKalmanController(args.period), args.target,
                      args.duration, args.period, lab_name=args.lab)
    print(f"{result['steps']} steps, stopped by {result['stopped_by']}, manual mode cancelled: {result['cancelled']}; "
          f"log {result['csv']}")
    return 1 if result["stopped_by"].startswith("refused") else 0


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--test"]:
        sys.exit(main())
    import tempfile

    import numpy as np

    from agents.core.lab_api import SimLab
    from real_lab import stand_in
    from real_lab.lab import RealLab

    t = SETTINGS["test"]
    max_duty = LAB_LIMITS["duty_limits"]["max_duty"]
    period = SETTINGS["period_s"]

    def errors(times: list[float], temps: list[float], target: float) -> tuple[float, float]:
        """(mean, max) |T_true - target| in C after settle_s."""
        e = np.abs(np.array(temps) - target)[np.array(times) >= t["settle_s"]]
        return float(e.mean()), float(e.max())

    class Traced(SafeLab):
        """SafeLab that also keeps the true temperature after every wait (simulation only, for the error)."""

        def __init__(self, lab, *args):
            super().__init__(lab, *args)
            self.sim, self.times, self.temps = lab, [], []

        def wait(self, seconds):
            super().wait(seconds)
            self.times.append(self.clock)
            self.temps.append(self.sim.truth()["T_true"])

    with tempfile.TemporaryDirectory() as tmp:
        # 1. The PC controller: a step from the settled start (T0) to T0 + target_step_C, then the hold.
        sim = SimLab(seed=t["seed"])
        target = sim.get_temperature()["target"] + t["target_step_C"]
        door = Traced(sim, "cooler_controller", "operator")
        controller = PidKalmanController()
        result = run_hold(door, controller, target, t["duration_s"], out_dir=tmp, lab_name="sim")
        with open(result["csv"]) as f:
            rows = list(csv.DictReader(f))
        duties = [int(r["duty"]) for r in rows]
        pc_mean, pc_max = errors(door.times, door.temps, target)
        print(f"PC controller (Kp {SETTINGS['Kp']:g}, Ki {SETTINGS['Ki']:g}, Kd {SETTINGS['Kd']:g} per "
              f"{period:g} s): {result['steps']} steps, duty {min(duties)} .. {max(duties)}, after "
              f"{t['settle_s']} s mean |T - target| {pc_mean:.4f} C, max {pc_max:.4f} C")
        assert result["stopped_by"] == "completed" and result["cancelled"] and sim.box.manual_steps == 0
        assert sim.get_log()[-1].endswith("set_duty cancel"), "the loop ends with set_duty(-1)"
        assert len(rows) == result["steps"] == int(t["duration_s"] / period) and list(rows[0]) == COLUMNS
        assert all(0 <= d <= max_duty for d in duties), "duty only 0 .. max_duty"
        assert pc_mean < t["max_mean_error_C"], f"hold error {pc_mean:.4f} C >= {t['max_mean_error_C']} C"

        # 2. The box PID alone (THERMOSTAT gains, what the real box runs): same seed, so the same sensor noise and
        # heat disturbance; the same target and the same sampling of the true temperature.
        sim_box = SimLab(seed=t["seed"])
        box_door = Traced(sim_box, "operator")
        box_door.set_target(target)
        while sim_box.clock < t["duration_s"]:
            box_door.wait(period)
        box_mean, box_max = errors(box_door.times, box_door.temps, target)
        print(f"box PID alone ({thermostat.SETTINGS['Kp']:g}/{thermostat.SETTINGS['Ki']:g} at 20 Hz): after "
              f"{t['settle_s']} s mean |T - target| {box_mean:.4f} C, max {box_max:.4f} C")
        print(f"mean error: PC controller {pc_mean:.4f} C vs box PID {box_mean:.4f} C "
              f"({'PC at least as good' if pc_mean <= box_mean else 'box PID better'}); threshold "
              f"{t['max_mean_error_C']} C")

        # 3. An exception in the middle: manual mode is still cancelled, then the error is raised again.
        class Failing(PidKalmanController):
            """A controller that fails after 60 s of lab time."""
            def step(self, measurement, target, dt):
                if sim3.clock > 60:
                    raise RuntimeError("controller failed")
                return super().step(measurement, target, dt)
        sim3 = SimLab(seed=t["seed"])
        try:
            run_hold(SafeLab(sim3, "cooler_controller", "operator"), Failing(), target, 300, out_dir=tmp)
            raise AssertionError("the controller error must be raised")
        except RuntimeError as error:
            print(f"exception in the middle: {error!r}; last log line {sim3.get_log()[-1]!r}")
        assert sim3.get_log()[-1].endswith("set_duty cancel") and sim3.box.manual_steps == 0

        # 4. Box outside duty_box_range_C: SafeLab cancels and refuses; run_hold stops cleanly (no exception).
        sim4 = SimLab(seed=t["seed"])
        low_before = LAB_LIMITS["duty_box_range_C"]
        LAB_LIMITS["duty_box_range_C"] = (sim4.get_temperature()["kalman"] + 1.0, low_before[1])
        try:
            r4 = run_hold(SafeLab(sim4, "cooler_controller", "operator"), PidKalmanController(), target, 300, out_dir=tmp)
        finally:
            LAB_LIMITS["duty_box_range_C"] = low_before
        print(f"box outside the range: stopped by {r4['stopped_by'][:90]}...")
        assert r4["stopped_by"].startswith("refused") and r4["steps"] == 0 and sim4.box.manual_steps == 0

        # 5. Timeout fallback: one set_duty, then no more calls: after timeout_s the simulated PID takes over.
        sim5 = SimLab(seed=t["seed"])
        door5 = SafeLab(sim5, "cooler_controller", "operator")
        timeout_s = SETTINGS["timeout_periods"] * period
        door5.set_duty(max_duty, timeout_s)
        door5.wait(timeout_s - period)
        held = door5.get_status()["duty"]
        door5.wait(2 * period)
        after = door5.get_status()["duty"]
        print(f"timeout fallback: duty {held} while manual, {after} after {timeout_s:g} s without a call (box PID)")
        assert held == max_duty and sim5.box.manual_steps == 0 and after != max_duty

        # 6. The real lab without BOX_WRITE=1 (stand-in on 127.0.0.1): refused at the first write, nothing sent.
        server, url, _ = stand_in.start(20.4, 20.0, 21.2, 21.8, writable=True)
        try:
            real = RealLab(None, "cooler_controller_test", box_url=url, room_url="", settings={"read_only": True})
            r6 = run_hold(SafeLab(real, "cooler_controller", "operator"), PidKalmanController(), 20.0, 30,
                          out_dir=tmp)
            print(f"read-only real lab: stopped by {r6['stopped_by'][:100]}...; POSTs sent: {server.posts}")
            assert r6["stopped_by"].startswith("refused") and "read-only" in r6["stopped_by"] and server.posts == []
        finally:
            server.shutdown()
            server.server_close()
        # The CLI refuses to start on a read-only real box (read_only forced here, so no .env can make it write).
        read_only, REAL_BOX["read_only"] = REAL_BOX["read_only"], True
        try:
            assert main(["--run", "--target", "20", "--duration", "30", "--lab", "real"], ask=lambda q: "y") == 1
        finally:
            REAL_BOX["read_only"] = read_only
        assert len(list(Path(tmp).glob("*.csv"))) == 4, "one CSV per run (4 runs), none overwritten"

    # 7. SIGTERM in the middle of a run (sent to this process from a timer thread): the run stops like Ctrl+C, manual
    # mode is cancelled (the simulated PID is back), and the old SIGTERM handler is restored.
    import os
    import threading

    with tempfile.TemporaryDirectory() as tmp:
        sim7 = SimLab(seed=t["seed"])
        handler_before = signal.getsignal(signal.SIGTERM)
        timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM))
        timer.start()
        r7 = run_hold(SafeLab(sim7, "cooler_controller", "operator"), PidKalmanController(), target, 100 * 3600,
                      out_dir=tmp, lab_name="sim")
        timer.join()
        print(f"SIGTERM after 0.5 s: stopped by {r7['stopped_by']} after {r7['steps']} steps ({sim7.clock:.0f} s of "
              f"lab time), manual mode cancelled: {r7['cancelled']}, last log line {sim7.get_log()[-1]!r}")
        assert r7["stopped_by"] == "ctrl_c" and r7["cancelled"] and 0 < r7["steps"] < 100 * 3600 / period
        assert sim7.box.manual_steps == 0 and sim7.get_log()[-1].endswith("set_duty cancel")
        assert signal.getsignal(signal.SIGTERM) is handler_before, "the old handler is restored"
    print("cooler_controller.py self-test passed (simulated box and 127.0.0.1 stand-in only)")
