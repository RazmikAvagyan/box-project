"""
safe_lab.py - permissions in one place: SafeLab(lab, actor) is the only way an agent (and later the MCP server) reaches
a lab (any lab of the lab_api.Lab interface: the simulated lab or the real one).

Per role (the actor's name, or the role given):
  map_agent          wait, read, measure_map, check_map, focus
  temperature_agent  wait, read, set_control(on=True)
  operator           everything (the only role that may set the target, and so the only one that may set_mode / set_pid / set_duty)
Read (get_temperature, get_status, truth, get_log) and note are allowed for everyone. Hard limits for everyone:
a target only within LAB_LIMITS target_min_C .. target_max_C, PID gains only within LAB_LIMITS pid_limits, a manual
cooler duty only within duty_limits (0 .. max_duty, or -1 = cancel) for timeout_limits seconds and only while the box is
inside duty_box_range_C (outside: manual mode is cancelled, then refused), a focus point only inside the camera
(0 .. n_points - 1).
A refused call writes a warning note and raises PermissionError.

Target vs room: the box can only cool. A new target above (room - room_margin_C) is allowed but writes a warning note
(the Temperature agent then sends "target too close to room"); with the room temperature unknown the check is skipped
and a note says so.
Every call runs with the lab's actor set to this SafeLab's actor (and put back afterwards), so the lab database shows
who did it. This module imports nothing optics-specific.
"""

from __future__ import annotations

from config import LAB_LIMITS

LAB_ACTIONS = ("wait", "set_target", "set_control", "set_mode", "set_pid", "set_duty", "measure_map", "check_map", "focus")
CONTROL_OFF = 'the control stays off: a person chose mode "off", so only set_mode can switch it on again'
MODES = ("off", "pid", "pid_kalman")      # the box's own control: off, PID on the raw or on the filtered temperature
PERMISSIONS = {
    "map_agent": ("wait", "measure_map", "check_map", "focus"),
    "temperature_agent": ("wait", "set_control"),         # set_control(on=True) only, see set_control
    "operator": LAB_ACTIONS,
}


class ControlOffError(PermissionError):
    """set_control(True) after a person chose "off": an answer, not a hardware error."""


def target_vs_room(T: float, room: float | None) -> str | None:
    """The warning text if target T (C) is above room - room_margin_C (the box can only cool), else None."""
    if room is not None and T > room - LAB_LIMITS["room_margin_C"]:
        return (f"target {T:g} C is above room {room:.2f} C - {LAB_LIMITS['room_margin_C']:g} C: "
                "the box can only cool, it may not reach it")
    return None


def pid_outside(kp: float, ki: float, kd: float) -> str | None:
    """The reason if a gain is outside LAB_LIMITS pid_limits (also used by the labs themselves), else None."""
    bad = [f"{name} {value:g} outside {low:g} .. {high:g}"
           for name, value in (("kp", kp), ("ki", ki), ("kd", kd))
           for low, high in [LAB_LIMITS["pid_limits"][name]] if not low <= value <= high]
    return ", ".join(bad) or None


def duty_outside(duty: int, timeout_s: float) -> str | None:
    """The reason if a manual duty (an integer 0 .. max_duty, or -1 = cancel) or its timeout_s is outside LAB_LIMITS
    duty_limits / timeout_limits (also used by the labs themselves), else None."""
    d, t = LAB_LIMITS["duty_limits"], LAB_LIMITS["timeout_limits"]
    bad = []
    if not isinstance(duty, int) or isinstance(duty, bool) or not (duty == -1 or d["min"] <= duty <= d["max_duty"]):
        bad.append(f"duty {duty!r} outside {d['min']} .. {d['max_duty']} (an integer; -1 cancels manual mode)")
    if not t["min"] <= timeout_s <= t["max"]:
        bad.append(f"timeout_s {timeout_s:g} outside {t['min']:g} .. {t['max']:g}")
    return ", ".join(bad) or None


class SafeLab:
    """One agent's door to a lab: the lab's methods behind the permissions of one role and the hard limits."""

    def __init__(self, lab, actor: str, role: str | None = None):
        """lab: any lab of the lab_api.Lab interface; actor: written to the lab database; role: PERMISSIONS key
        (default: the actor's name)."""
        self._lab, self.actor, self.role = lab, actor, role or actor          # the raw lab stays private
        if self.role not in PERMISSIONS:
            raise ValueError(f"unknown role {self.role!r}, expected one of {list(PERMISSIONS)}")

    @property
    def clock(self) -> float:
        """Lab time in s."""
        return self._lab.clock

    @property
    def run_id(self):
        """The lab's run id in the lab database (None without one)."""
        return self._lab.run_id

    def _as_actor(self, call):
        """call() with the lab's actor set to this actor (put back afterwards)."""
        before, self._lab.actor = self._lab.actor, self.actor
        try:
            return call()
        finally:
            self._lab.actor = before

    def _write(self, name: str, args: dict, call):
        """A write to the lab; a lab part that is read-only (its error has read_only) is a refused action."""
        try:
            return self._as_actor(call)
        except Exception as error:
            if getattr(error, "read_only", False):
                self._refuse(name, args, str(error))
            raise

    def _refuse(self, name: str, args: dict, why: str) -> None:
        """Warning note and PermissionError."""
        text = f"permission: refused {name}({args}) for {self.actor}: {why}"
        self.note(text, level="warning")
        raise PermissionError(text)

    def _allow(self, name: str, args: dict) -> None:
        """Refuse if the role may not call name at all."""
        if name not in PERMISSIONS[self.role]:
            self._refuse(name, args, f"the {self.role} role may not call {name}")

    def note(self, text: str, level: str = "info") -> None:
        """A note ("info" or "warning") in the lab log and database, with this actor."""
        self._as_actor(lambda: self._lab.note(text, level=level))

    def note_as(self, actor: str, text: str, level: str = "info") -> None:
        """A note under another actor's name (e.g. "human"); no other call is possible as that actor."""
        before, self._lab.actor = self._lab.actor, actor
        try:
            self._lab.note(text, level=level)
        finally:
            self._lab.actor = before

    def get_temperature(self) -> dict:
        """Thermometer: Kalman, raw, target and room temperature (room None if unknown), in C."""
        return self._as_actor(self._lab.get_temperature)

    def get_status(self) -> dict:
        """The lab status (see the lab)."""
        return self._as_actor(self._lab.get_status)

    def read_status(self) -> dict:
        """The lab status without a log line (Lab.read_status)."""
        return self._lab.read_status()

    def reading_age_s(self) -> float | None:
        """Age in s of the last temperature / status reading if it was an old one, reused; None if live (Lab.reading_age_s)."""
        return self._lab.reading_age_s()

    def info(self) -> dict:
        """{"optics_fake", "box_read_only"} (Lab.info)."""
        return self._lab.info()

    def focus_image(self) -> dict | None:
        """The camera picture of the last focus (Lab.last_focus_image), only for looking; nothing is measured."""
        return self._lab.last_focus_image

    def truth(self) -> dict | None:
        """{"T_true": ...} on the simulated lab (for plots only), None on the real lab."""
        return self._lab.truth()

    def get_log(self) -> list[str]:
        """The lab's log lines."""
        return self._lab.get_log()

    def wait(self, seconds: float) -> None:
        """Let lab time pass."""
        self._allow("wait", {"seconds": seconds})
        return self._as_actor(lambda: self._lab.wait(seconds))

    def confirm(self, wanted: dict) -> dict:
        """Read the box again after a write (Lab.confirm)."""
        return self._as_actor(lambda: self._lab.confirm(wanted))

    def set_target(self, T: float) -> dict:
        """New box target in C, within the hard limits; warns if it is too close to the room (allowed anyway)."""
        args = {"T": T}
        self._allow("set_target", args)
        if not LAB_LIMITS["target_min_C"] <= T <= LAB_LIMITS["target_max_C"]:
            self._refuse("set_target", args, f"target outside {LAB_LIMITS['target_min_C']:g} .. "
                                             f"{LAB_LIMITS['target_max_C']:g} C")
        room = self.get_temperature().get("room")
        if room is None:
            self.note(f"set_target {T:g} C: room temperature unknown, target vs room check skipped")
        elif target_vs_room(T, room):
            self.note(f"set_target: {target_vs_room(T, room)}", level="warning")
        return self._write("set_target", args, lambda: self._lab.set_target(T))

    def set_control(self, on: bool) -> dict:
        """Switch the box's own control on or off (the Temperature agent may only switch it on). ControlOffError, without a
        note, if a person chose "off" (set_mode): not a hardware error, the caller writes it once."""
        args = {"on": on}
        self._allow("set_control", args)
        if self.role == "temperature_agent" and on is not True:
            self._refuse("set_control", args, "the temperature_agent role may only switch the control on")
        return self._write("set_control", args, lambda: self._lab.set_control(on))

    def set_mode(self, mode: str) -> dict:
        """The box's own control: one of MODES; only for a role that may set the target."""
        args = {"mode": mode}
        if "set_target" not in PERMISSIONS[self.role]:
            self._refuse("set_mode", args, f"the {self.role} role may not set the target, so not the mode either")
        if mode not in MODES:
            self._refuse("set_mode", args, f"unknown mode, expected one of {MODES}")
        return self._write("set_mode", args, lambda: self._lab.set_mode(mode))

    def set_pid(self, kp: float, ki: float, kd: float) -> dict:
        """New PID gains of the box, within the hard limits; only for a role that may set the target."""
        args = {"kp": kp, "ki": ki, "kd": kd}
        if "set_target" not in PERMISSIONS[self.role]:
            self._refuse("set_pid", args, f"the {self.role} role may not set the target, so not the PID either")
        if pid_outside(kp, ki, kd):
            self._refuse("set_pid", args, pid_outside(kp, ki, kd))
        return self._write("set_pid", args, lambda: self._lab.set_pid(kp, ki, kd))

    def set_duty(self, duty: int, timeout_s: float = 10) -> dict:
        """Manual cooler power for timeout_s (then the box's PID again), within the hard limits; -1 cancels manual mode.
        Only for a role that may set the target, and only while the box is inside duty_box_range_C: outside, manual
        mode is cancelled (duty -1) and the call refused."""
        args = {"duty": duty, "timeout_s": timeout_s}
        if "set_target" not in PERMISSIONS[self.role]:
            self._refuse("set_duty", args, f"the {self.role} role may not set the target, so not the cooler duty either")
        if duty_outside(duty, timeout_s):
            self._refuse("set_duty", args, duty_outside(duty, timeout_s))
        if duty != -1:
            low, high = LAB_LIMITS["duty_box_range_C"]
            box = self.get_temperature()["kalman"]
            if not low <= box <= high:
                self._write("set_duty", {"duty": -1, "timeout_s": timeout_s}, lambda: self._lab.set_duty(-1, timeout_s))
                self._refuse("set_duty", args, f"box {box:.2f} C outside {low:g} .. {high:g} C: manual mode cancelled")
        return self._write("set_duty", args, lambda: self._lab.set_duty(duty, timeout_s))

    def measure_map(self) -> dict:
        """A new map (see the lab)."""
        self._allow("measure_map", {})
        return self._as_actor(self._lab.measure_map)

    def check_map(self) -> float:
        """Check the stored map (see the lab)."""
        self._allow("check_map", {})
        return self._as_actor(self._lab.check_map)

    def focus(self, point: int) -> float:
        """Focus on camera point `point`, which must be inside the camera (0 .. n_points - 1)."""
        args = {"point": point}
        self._allow("focus", args)
        n = getattr(self._lab, "n_points", None)
        if not isinstance(point, int) or isinstance(point, bool) or point < 0 or (n is not None and point >= n):
            self._refuse("focus", args, f"point outside the camera (0 .. {'?' if n is None else n - 1})")
        return self._as_actor(lambda: self._lab.focus(point))


if __name__ == "__main__":
    import sys

    class StandInLab:
        """A lab that only records which method ran and as which actor (no optics, no box)."""

        def __init__(self, room: float | None = 21.0, box: float = 20.0):
            self.clock, self.actor, self.run_id, self.n_points, self.room, self.box = 0.0, "operator", None, 64, room, box
            self.calls, self.notes = [], []

        def note(self, text, level="info"):
            self.notes.append((self.actor, level, text))

        def get_temperature(self):
            return {"kalman": self.box, "raw": self.box + 0.01, "target": 20.0, "room": self.room}

        def get_status(self):
            return {"time_s": self.clock}

        def truth(self):
            return None

        def get_log(self):
            return []

        def __getattr__(self, name):
            if name not in LAB_ACTIONS:
                raise AttributeError(name)
            return lambda *args: self.calls.append((self.actor, name, args))

    def tried(safe: SafeLab, name: str, *args) -> bool:
        """True if the call ran, False if SafeLab refused it (PermissionError)."""
        try:
            getattr(safe, name)(*args)
            return True
        except PermissionError:
            return False

    calls = {"wait": (10,), "measure_map": (), "check_map": (), "focus": (27,), "set_target": (20.0,),
             "set_control": (True,), "set_mode": ("pid",), "set_pid": (200.0, 4.0, 40.0), "set_duty": (300, 10)}
    expected = {"map_agent": {"wait", "measure_map", "check_map", "focus"},
                "temperature_agent": {"wait", "set_control"},
                "operator": set(calls)}
    for role, allowed in expected.items():
        lab = StandInLab()
        safe = SafeLab(lab, role)
        ran = {name for name, args in calls.items() if tried(safe, name, *args)}
        refused = set(calls) - ran
        print(f"{role:18} ran {sorted(ran)}, refused {sorted(refused)}")
        assert ran == allowed, (role, ran)
        assert all(actor == role for actor, _, _ in lab.calls), "every call runs as the SafeLab's actor"
        assert len([n for n in lab.notes if n[1] == "warning" and "permission: refused" in n[2]]) == len(refused)
        assert ("set_pid" in ran) == ("set_target" in ran) == ("set_duty" in ran) == ("set_mode" in ran), \
            "set_mode / set_pid / set_duty only for a role that may set the target"
        assert lab.actor == "operator", "the lab's own actor is put back after each call"
        assert safe.get_temperature()["kalman"] == 20.0 and safe.truth() is None

    # The Temperature agent may switch the control on, never off.
    lab = StandInLab()
    assert tried(SafeLab(lab, "temperature_agent"), "set_control", True)
    assert not tried(SafeLab(lab, "temperature_agent"), "set_control", False)
    assert not tried(SafeLab(lab, "operator"), "set_mode", "fast") and "unknown mode" in lab.notes[-1][2]

    # Hard limits for everyone: the target range and the focus point inside the camera.
    lab = StandInLab()
    operator = SafeLab(lab, "operator")
    for T, ok in [(LAB_LIMITS["target_min_C"], True), (LAB_LIMITS["target_max_C"] - 10, True),
                  (LAB_LIMITS["target_min_C"] - 0.1, False), (LAB_LIMITS["target_max_C"] + 0.1, False)]:
        assert tried(operator, "set_target", T) == ok, T
    for point, ok in [(0, True), (63, True), (64, False), (-1, False), (2.5, False), (True, False)]:
        assert tried(operator, "focus", point) == ok, point
    limits = LAB_LIMITS["pid_limits"]
    for gains, ok in [((limits["kp"][1], limits["ki"][1], limits["kd"][1]), True), ((0.0, 0.0, 0.0), True),
                      ((limits["kp"][1] + 1, 4.0, 40.0), False), ((200.0, -0.1, 40.0), False),
                      ((200.0, 4.0, limits["kd"][1] + 1), False)]:
        assert tried(operator, "set_pid", *gains) == ok, gains
    assert "kd 1001 outside" in lab.notes[-1][2] and lab.calls[-1] == ("operator", "set_pid", (0.0, 0.0, 0.0))
    d, t = LAB_LIMITS["duty_limits"], LAB_LIMITS["timeout_limits"]
    for duty, timeout_s, ok in [(d["min"], t["min"], True), (d["max_duty"], t["max"], True), (-1, 10, True),
                                (d["max_duty"] + 1, 10, False), (-2, 10, False), (300.0, 10, False), (True, 10, False),
                                (300, t["min"] - 0.5, False), (300, t["max"] + 1, False)]:
        assert tried(operator, "set_duty", duty, timeout_s) == ok, (duty, timeout_s)
    assert lab.calls[-1] == ("operator", "set_duty", (-1, 10))
    print(f"limits: target only {LAB_LIMITS['target_min_C']:g} .. {LAB_LIMITS['target_max_C']:g} C, PID gains "
          f"{limits}, duty {d['min']} .. {d['max_duty']} or -1 for {t['min']} .. {t['max']} s, focus point 0 .. 63: ok")

    # Manual duty only while the box is inside duty_box_range_C: outside, manual mode is cancelled first, then refused;
    # a cancel (-1) always passes.
    low, high = LAB_LIMITS["duty_box_range_C"]
    for box in (low - 0.1, high + 0.1):
        lab = StandInLab(box=box)
        assert not tried(SafeLab(lab, "operator"), "set_duty", 300, 10)
        assert lab.calls == [("operator", "set_duty", (-1, 10))] and "manual mode cancelled" in lab.notes[-1][2]
        assert tried(SafeLab(lab, "operator"), "set_duty", -1, 10)
    print(f"set_duty outside the box range: {lab.notes[0][2]}")

    # Target vs room: allowed with a warning above room - margin; skipped with a note when the room is unknown.
    lab = StandInLab(room=21.0)
    operator = SafeLab(lab, "operator")
    operator.set_target(21.0 - LAB_LIMITS["room_margin_C"] - 0.1)
    assert not [n for n in lab.notes if n[1] == "warning"]
    operator.set_target(21.0 - LAB_LIMITS["room_margin_C"] + 0.1)
    warning = [n for n in lab.notes if n[1] == "warning"]
    assert len(warning) == 1 and "can only cool" in warning[0][2] and lab.calls[-1][1] == "set_target"
    lab = StandInLab(room=None)
    SafeLab(lab, "operator").set_target(25.0)
    assert lab.calls[-1][1] == "set_target" and "room temperature unknown" in lab.notes[-1][2]
    print(f"target vs room: warning note: {warning[0][2]}")
    assert "optics_simulation" not in sys.modules
    print("safe_lab.py self-test passed")
