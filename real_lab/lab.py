"""
lab.py - RealLab: the real box behind the same interface as the simulated lab (agents.core.lab_api.Lab).

The thermometer, the status, set_target, set_control, set_mode, set_pid and set_duty talk to the box web API (REAL_BOX "url" =
BOX_URL from .env, the status JSON; targets are POSTed as {"target": T} to REAL_BOX "target_path", PID gains as {"kp",
"ki", "kd"} to "pid_path", manual cooler power as {"duty", "timeout_s"} to "output_path", on the same host). Writes only with BOX_WRITE=1 in .env (REAL_BOX read_only False), else ReadOnlyError.
The box's own control: {"mode": "off" / "pid" / "pid_kalman"} to "mode_path". set_control(False) and set_mode("off") send "off"
and duty -1, because the box goes on with a manual cooler power in every mode; the target stays. set_control(True) brings
back the mode that set_control(False) of this same RealLab switched off; an "off" chosen in any other way stays
(ControlOffError). The box remembers the mode over a restart. A box whose status has no "mode" (old firmware): set_mode
is refused, and set_control(False) sets "off_target_C" (above the box temperature, so the cooler stays idle), (True) the
last target. After a write the box is read again (confirm). A POST through the proxy on the Mac carries BOX_KEY from .env in the header
KEY_HEADER; it goes only over https or to this computer and is never in a text. The room temperature comes from
ROOM_URL (the room channel, read at most every room_interval_s): REAL_BOX room_sensor is the main one of its two sensors,
both are in get_temperature().

measure_map, check_map and focus use the real SLM and camera (real_lab/hardware.py), opened on the first optics call
(then warm_up) and kept open until close(); box-only use never touches them. N = slm_macro_grid^2 SLM inputs (random
quantized phase patterns as in the simulation, shown with slm_frame: macro pixels, bias grating, gaps; phase <-> gray
with HARDWARE slm_phase_levels = 256, the SLM's LUT), M = out_grid^2 outputs (camera_outputs: single pixels of one
polarization channel). The maths is the simulation's (ggs.recover, metrics.prediction_correlation, metrics.focus_pattern,
metrics.enhancement); lab times are the real wall-clock durations. A map is saved with its patterns, intensities,
reference frame and SLM temperature in HARDWARE maps_dir (fake devices: fake_maps_dir). wait() uses the wall clock and writes a thermometer
row to the lab database every STATE temperature_every_s, as the simulated lab does. truth() is None: nobody knows the
true temperature of the real box. Box reads ride out short Wi-Fi dropouts (BoxReader: one retry, then the last good
reading with a warning note, and no thermometer row for it); LabError (a hardware error the team graph handles) only
after REAL_BOX max_box_misses misses in a row or without any good reading. Box writes are never retried.
The self-test uses a stand-in web server on 127.0.0.1; it never contacts the box.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np

from agents.core.lab_api import SETTINGS as SIM
from agents.core.lab_api import Lab, LabError, ReadOnlyError
from agents.core.safe_lab import CONTROL_OFF, MODES, ControlOffError, duty_outside, pid_outside
from config import HARDWARE, OPTICS, REAL_BOX, STATE
from optics_simulation import ggs, metrics
from optics_simulation import lab as optics
from real_lab import device_lock, hardware
from real_lab import room as rooms
from real_lab.logger import SSL_CONTEXT, read_room


KEY_HEADER = "X-Box-Key"
GAINS = ("kp", "ki", "kd")
OFF_AT_START = ('the box\'s own control is "off" (the box remembers it, also after a restart), so the box does not cool')


def box_key(url: str) -> str:
    """BOX_KEY from .env for a write to url, "" if there is none or it would travel unencrypted."""
    key, address = os.environ.get("BOX_KEY", "").strip(), urlparse(url)
    if key and not (key.isascii() and key.isprintable()):
        raise LabError("BOX_KEY in .env has characters that a key can't have")       # never the key itself in a text
    return key if address.scheme == "https" or address.hostname in ("127.0.0.1", "localhost") else ""


def mode_at_start(box_url: str) -> str | None:
    """The box's own control at the start of a program, one read: a word of MODES; None if the box does not say or answer."""
    return RealLab(None, box_url=box_url, room_url="").read_status()["mode"] if box_url else None


def camera_outputs(raw: np.ndarray, s: dict = HARDWARE) -> np.ndarray:
    """The M = out_grid^2 outputs of one raw camera frame (H x W): single pixels of one polarization channel
    (polarization_channel's 48 x 48 sub-image, every output_stride-th pixel), row by row. The one place that decides
    what a camera "point" is. Each output must be one field (one speckle grain, one polarization): GGS fits a rank-1
    field per output, so a mean over several grains or over the four polarizations cannot be fitted (on the lab PC a
    6 x 6 block mean gave check_map 0.05, single 0-deg pixels 0.82)."""
    points = hardware.channel(raw, s["polarization_channel"])[:: s["output_stride"], :: s["output_stride"]]
    if points.shape != (s["out_grid"], s["out_grid"]):
        raise ValueError(f"camera outputs {points.shape}, expected out_grid x out_grid = {s['out_grid']} x "
                         f"{s['out_grid']} (window / 2 / output_stride)")
    return points.ravel()


class BoxReader:
    """Box status reads that ride out short dropouts of the box Wi-Fi: a failed GET is retried once at once; if the
    retry fails too, that is a miss: a warning, and the last good JSON is returned again. LabError only after
    max_misses misses in a row, or when there was never a good reading."""

    def __init__(self, get, max_misses: int, warn):
        """get: () -> box JSON (raises LabError, OSError or ValueError on failure); warn: (text) -> None."""
        self.get, self.max_misses, self.warn = get, max_misses, warn
        self.last, self.misses = None, 0
        self.last_t, self.fresh = None, True       # when last was read (monotonic s); did the last read() get an answer
        self.seen, self.seen_t = None, None        # the newest good JSON of read() or peek(), and when
        self.missed_total, self.longest_gap_s = 0, 0.0   # all misses; longest time without a good read() around misses

    def read(self) -> tuple[dict, bool]:
        """(box JSON, fresh); fresh False: the last good JSON, reused after a miss."""
        try:
            try:
                box = self.get()
            except (LabError, OSError, ValueError):
                box = self.get()
        except (LabError, OSError, ValueError) as error:
            self.misses += 1
            self.missed_total += 1
            self.fresh = False
            self._update_gap()
            if self.last is None or self.misses >= self.max_misses:
                raise LabError((f"box read failed (no good reading yet): {error}" if self.last is None else
                                f"box read missed {self.misses} times in a row (max_box_misses): {error}")) from error
            self.warn(f"box read missed ({self.misses} in a row): {error}")
            return self.last, False
        if self.misses:
            self._update_gap()
        self.last, self.misses, self.fresh = box, 0, True
        self.last_t = self.seen_t = time.monotonic()
        self.seen = box
        return box, True

    def _update_gap(self) -> None:
        """longest_gap_s with the time since the last good reading (none yet: unchanged)."""
        if self.last_t is not None:
            self.longest_gap_s = max(self.longest_gap_s, time.monotonic() - self.last_t)

    def peek(self) -> tuple[dict | None, float | None, str | None]:
        """One quiet GET for a status panel that polls: no retry, no miss counted, no warning, last unchanged, so a
        running hold or agent does not notice it. Returns (newest good JSON or None, its age in s or None, error text
        or None = live)."""
        error = None
        try:
            box = self.get()
            if not isinstance(box, dict):
                raise ValueError(f"the box answered {type(box).__name__}, not a status")
            self.seen, self.seen_t = box, time.monotonic()
        except (LabError, OSError, ValueError) as failure:
            error = str(failure)
        return self.seen, None if self.seen is None else time.monotonic() - self.seen_t, error


def finite(value) -> float | None:
    """value as a float, None if it is no finite number (null, NaN, infinite, text)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


class RealLab(Lab):
    """The real box (web API), room sensor, SLM and camera."""

    def __init__(self, state=None, run_name: str = "real_lab", box_url: str | None = None, room_url: str | None = None,
                 settings: dict | None = None, hardware_settings: dict | None = None, fake_hardware: bool | None = None,
                 maps_dir: str | Path | None = None):
        """state: optional LabState (actions, notes and thermometer rows are recorded there under run_name);
        box_url / room_url: default REAL_BOX url / room_url (BOX_URL / ROOM_URL from .env); hardware_settings:
        HARDWARE overrides; fake_hardware: the fake SLM and camera (None: fake on a machine that is not Windows);
        maps_dir: where maps are saved (default HARDWARE maps_dir, or fake_maps_dir with fake devices)."""
        super().__init__()
        self.s = {**REAL_BOX, **(settings or {})}
        self.box_url = box_url or self.s["url"]
        self.room_url = room_url if room_url is not None else self.s["room_url"]
        if not self.box_url:
            raise ValueError("no box URL: set BOX_URL in .env (see .env.example)")
        self.hw = {**HARDWARE, **(hardware_settings or {})}
        self.N, self.M = self.hw["slm_macro_grid"] ** 2, self.hw["out_grid"] ** 2
        self.n_points = self.M                     # camera points for focus (SafeLab checks the range)
        self.fake_hardware, self.maps_dir = fake_hardware, maps_dir
        self._slm = self._camera = None            # opened on the first optics call
        self._held = None                          # the device lock (take_devices), until close()
        self.rng = np.random.default_rng(self.hw["pattern_seed"])
        self.ggs_rng = np.random.default_rng(self.hw["ggs_seed"])
        self.X_est = self.map_time = self.last_check = self.last_eta = self._background = None
        self._frame = None                         # the last raw camera frame of _show_and_read
        self.last_focus = None                     # details of the last focus (eta, clipped eta, shutter, linearity)
        self._linearity, self._light_normal = {}, None   # per shutter divisor, once per session
        self._light_mask = None                    # reference pixels not clipped at the normal shutter (camera shape)
        self._start = time.monotonic()
        rooms.main_sensor(self.s["room_sensor"])   # a wrong setting stops here, not later as "room unknown"
        self._rooms, self._room_t = (None, None), -float("inf")     # (internal, probe) in C
        self._room_noted = set()                   # sensors whose false number is already in the log
        self.state = state
        self.run_id = None if state is None else state.start_run(run_name, 0, {"box_url": "BOX_URL from .env"})
        self.last_row_t = -float("inf")
        self.temperature_age_s = None              # reading_age_s of the last get_temperature (later reads don't change it)
        self.target = None                         # the last target set (old firmware: restored by set_control(True))
        self._mode_before = None                   # the mode that set_control(False) switched off
        self._box_reader = BoxReader(lambda: self._request(self.box_url), self.s["max_box_misses"],
                                     lambda text: self.note(text, level="warning"))

    @property
    def clock(self) -> float:
        """Wall-clock seconds since this lab was made."""
        return time.monotonic() - self._start

    def _request(self, url: str, body: dict | None = None) -> dict:
        """GET (body None) or POST JSON to url; the parsed JSON answer ({} if empty). Raises LabError on failure
        (never retried here: box reads go through BoxReader, writes are not repeated)."""
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data=data, headers={"User-Agent": self.s["user_agent"],
                                                                  "Content-Type": "application/json"})
        if body is not None and box_key(url):
            request.add_unredirected_header(KEY_HEADER, box_key(url))      # never sent on to another address
        try:
            with urllib.request.urlopen(request, timeout=self.s["timeout_s"], context=SSL_CONTEXT) as response:
                text = response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            failure = LabError(f"box request failed: {error}")
            failure.refused = 400 <= getattr(error, "code", 0) < 500      # HTTP 4xx: the command was surely not carried out
            raise failure from error
        return json.loads(text) if text else {}

    def _box(self) -> dict:
        """The box status JSON (temperature, filtered, target, duty, ...); after a missed read the last good one."""
        return self._box_reader.read()[0]

    def room(self) -> float | None:
        """The room temperature in C: the main sensor (REAL_BOX room_sensor), None if it has no value. The other sensor is
        never used instead. (In November the probe read about 0.65 C warmer than the internal sensor and made the box fit
        need an unphysical -3.2 W internal heat, so the fit uses the internal one.)"""
        return rooms.split(*self.both_rooms(), self.s["room_sensor"])[0]

    def both_rooms(self) -> tuple[float | None, float | None]:
        """(internal sensor, external probe) of the room device in C, read at most every room_interval_s; None for a sensor
        without a value, both None if the read fails or there is no ROOM_URL."""
        if not self.room_url:
            return None, None
        if self.clock - self._room_t >= self.s["room_interval_s"]:
            try:
                sample = read_room(self.room_url, self.s["room_channel"], self.s["room_timeout_s"],
                                   lambda text: self.note(text, level="warning"), self._room_noted)
                self._rooms = rooms.number(sample["room_temp"]), rooms.number(sample["room_probe_temp"])
                if rooms.split(*self._rooms, self.s["room_sensor"])[0] is None:
                    self._log(f"room temperature unknown: the {self.s['room_sensor']} sensor has no value")
            except Exception as error:
                self._log(f"room read failed ({error})")
                self._rooms = None, None
            self._room_t = self.clock
        return self._rooms

    def _record(self, t_s: float, action: str, args: dict, result) -> None:
        """One action in the lab database, if there is one."""
        if self.state is not None:
            self.state.add_action(self.run_id, t_s, self.actor, action, args, result)
            self.state.commit()

    def _thermometer_row(self) -> None:
        """A thermometer row (Kalman = the box's filtered value, raw, target, duty) in the lab database; none after a
        missed read (the reused reading is not written twice). last_row_t is set either way, so the box is not asked
        again at once."""
        box, fresh = self._box_reader.read()
        if fresh and self.state is not None:
            self.state.add_temperature(self.run_id, self.clock, float(box["filtered"]), float(box["temperature"]),
                                       float(box["target"]), int(box["duty"]))
            self.state.commit()
        self.last_row_t = self.clock

    def note(self, text: str, level: str = "info") -> None:
        """A note in the log and the lab database."""
        self._log(f"{level.upper()} {text}")
        if self.state is not None:
            self.state.add_note(self.run_id, self.clock, self.actor, level, text)
            self.state.commit()

    def wait(self, seconds: float) -> None:
        """Wait on the wall clock; a thermometer row every temperature_every_s on the way."""
        t_start, end = self.clock, self.clock + seconds
        every = STATE["temperature_every_s"]
        while self.clock < end:
            time.sleep(max(0.0, min(end, self.last_row_t + every) - self.clock))
            if self.clock - self.last_row_t >= every:
                self._thermometer_row()
        self._log(f"wait {seconds:g} s")
        self._record(t_start, "wait", {"seconds": seconds}, None)

    def get_temperature(self) -> dict:
        """Box filtered (as "kalman"), raw and target, and the room temperature (None if unknown), in C: "room" is the main
        sensor, named in "room_sensor"; "room_internal" and "room_probe" are both sensors."""
        box = self._box()
        self.temperature_age_s = self.reading_age_s()
        internal, probe = self.both_rooms()
        reading = {"kalman": float(box["filtered"]), "raw": float(box["temperature"]), "target": float(box["target"]),
                   "room": rooms.split(internal, probe, self.s["room_sensor"])[0],
                   "room_sensor": self.s["room_sensor"], "room_internal": internal, "room_probe": probe}
        self._log(f"get_temperature kalman {reading['kalman']:.3f} raw {reading['raw']:.3f}")
        return reading

    def get_status(self) -> dict:
        """Time, filtered temperature, target, the box's own control, manual (None if the box does not say), duty; no map yet."""
        box = self._box()
        status = {"time_s": self.clock, "kalman": float(box["filtered"]), "target": float(box["target"]),
                  **self._own_control(box), "duty": int(box["duty"]),
                  "map_age_s": None if self.map_time is None else self.clock - self.map_time,
                  "last_check": self.last_check, "last_eta": self.last_eta}
        self._log("get_status")
        return status

    @staticmethod
    def _own_control(box: dict) -> dict:
        """control, mode, manual, kp, ki, kd of a box JSON; None for what the box does not say."""
        mode, manual = box.get("mode"), box.get("manual")
        mode = mode if mode in MODES else None
        return {"control": box.get("control") if mode is None else mode != "off", "mode": mode,
                "manual": None if manual is None else bool(manual), **{k: finite(box.get(k)) for k in GAINS}}

    def read_status(self) -> dict:
        """The status for a panel that polls (BoxReader.peek: never counts as a miss, no note, no log line): the keys of
        get_status, with None for a value that is no finite number or was never read, plus "reading_age_s" (None: never
        a good reading) and "reading_error" (None: the box answered just now; else the values are the last good ones)."""
        box, age, error = self._box_reader.peek()
        box = box or {}
        return {"time_s": self.clock, "kalman": finite(box.get("filtered")), "target": finite(box.get("target")),
                **self._own_control(box), "duty": finite(box.get("duty")),
                "map_age_s": None if self.map_time is None else self.clock - self.map_time,
                "last_check": self.last_check, "last_eta": self.last_eta, "reading_age_s": age, "reading_error": error}

    def reading_age_s(self) -> float | None:
        """Age in s of the reading the last box read returned, if it was an old one, reused after a miss; None if live."""
        reader = self._box_reader
        return None if reader.fresh or reader.last_t is None else time.monotonic() - reader.last_t

    def info(self) -> dict:
        """optics_fake: the open SLM is the fake one, or (not open yet) would be on this machine; box_read_only: BOX_WRITE
        is not 1."""
        fake = hardware.use_fake(self.fake_hardware) if self._slm is None else isinstance(self._slm, hardware.FakeSLM)
        return {"optics_fake": fake, "box_read_only": bool(self.s["read_only"])}

    def _send(self, name: str, posts: list[tuple[str, dict]], wanted: dict) -> dict:
        """POST each (path, body) once, then read the box again: confirm(wanted), with a warning note if the values are not
        there. A lost answer is no failure if they are there; else, or if a POST was refused (HTTP 4xx), LabError."""
        errors = []
        for path, body in posts:
            try:
                self._request(urljoin(self.box_url, path), body)
            except (LabError, ValueError) as error:       # ValueError: the answer was no JSON
                errors.append(error)
        for error in errors:
            if getattr(error, "refused", False):
                raise error
        result = self.confirm(wanted)
        if not result["confirmed"]:
            shows = "the box did not answer the check" if result["read"] is None else f"the box shows {result['read']}"
            text = f"{name} is not confirmed: sent {wanted}, {shows}"
            if errors:
                raise LabError(f"{text} ({errors[0]})") from errors[0]
            self.note(text, level="warning")
        return result

    def _live_box(self, name: str) -> dict:
        """The box JSON read just now; LabError if the box does not answer (nothing is sent on old values)."""
        box, fresh = self._box_reader.read()
        if not fresh:
            raise LabError(f"box read failed, so {name} was not sent")
        return box

    def _switch_off(self, name: str) -> dict:
        """Mode "off" and the end of manual cooler power, both checked."""
        return self._send(name, [(self.s["mode_path"], {"mode": "off"}),
                                 (self.s["output_path"], {"duty": -1, "timeout_s": 10})], {"mode": "off", "manual": False})

    def take_devices(self) -> None:
        """Take the device lock until close(); device_lock.DevicesInUse if another program controls the real devices."""
        self._held = self._held or device_lock.acquire()

    def _writable(self, what: str) -> None:
        """ReadOnlyError if the box is read-only (REAL_BOX read_only: BOX_WRITE is not 1 in .env); a write to a real box
        needs the device lock."""
        if self.s["read_only"]:
            raise ReadOnlyError(f"{what} refused: box is read-only (BOX_WRITE=1 not set in .env, REAL_BOX read_only)")
        if device_lock.real_box(self.box_url):
            self.take_devices()

    def set_target(self, T: float) -> dict:
        """New box target in C (POST to target_path). Refused if read-only. Returns confirm()."""
        self._writable(f"set_target({T:g})")
        result = self._send("set_target", [(self.s["target_path"], {"target": T})], {"target": T})
        self.target = T
        self._log(f"set_target {T:g}")
        self._record(self.clock, "set_target", {"T": T}, None)
        return result

    def set_control(self, on: bool) -> dict:
        """The box's own control off (also manual cooler power), or on again in the mode before; on after an "off" that was
        chosen in another way: ControlOffError. Refused if the box is read-only. Returns confirm()."""
        self._writable(f"set_control({on})")
        mode = self._own_control(self._live_box("set_control"))["mode"]
        if mode is None:
            result = self._set_control_by_target(on)
        elif not on:
            if mode != "off":
                self._mode_before = mode
            result = self._switch_off("set_control off")
        elif mode != "off":
            result, self._mode_before = {"confirmed": True, "read": {"mode": mode}}, None      # it is on already
        elif self._mode_before is None:
            raise ControlOffError(CONTROL_OFF)
        else:
            before = self._mode_before
            result = self._send("set_control on", [(self.s["mode_path"], {"mode": before})], {"mode": before})
            self._mode_before = None
        self._log(f"set_control {'on' if on else 'off'}")
        self._record(self.clock, "set_control", {"on": on}, None)
        return result

    def set_mode(self, mode: str) -> dict:
        """The box's own control (POST {"mode"} to mode_path, once): "off" (also ends manual cooler power), "pid" or
        "pid_kalman". LabError if the box's status has no "mode". Refused if read-only. Returns confirm()."""
        self._writable(f"set_mode({mode})")
        if mode not in MODES:
            raise ValueError(f"set_mode: unknown mode {mode!r}, expected one of {MODES}")
        if self._own_control(self._live_box("set_mode"))["mode"] is None:
            raise LabError("the box's status has no control mode (old firmware), so set_mode was not sent")
        self._mode_before = None                   # from here on it is a person's choice
        result = self._switch_off("set_mode off") if mode == "off" else \
            self._send("set_mode", [(self.s["mode_path"], {"mode": mode})], {"mode": mode})
        self._log(f"set_mode {mode}")
        self._record(self.clock, "set_mode", {"mode": mode}, None)
        return result

    def _set_control_by_target(self, on: bool) -> dict:
        """set_control for a box without modes: off = target off_target_C, the last target is kept; on = the last target
        back, LabError if none is known (none set and the box already at off_target_C)."""
        if self.target is None:
            current = float(self._box()["target"])
            if current != self.s["off_target_C"]:
                self.target = current
        if on:
            if self.target is None:
                raise LabError("control on: no target to restore (the box is at the off target); set_target first")
        T = self.target if on else self.s["off_target_C"]
        posts, wanted = [(self.s["target_path"], {"target": T})], {"target": T}
        if not on and self._box().get("manual"):
            posts.append((self.s["output_path"], {"duty": -1, "timeout_s": 10}))
            wanted["manual"] = False
        return self._send("set_control", posts, wanted)

    def set_pid(self, kp: float, ki: float, kd: float) -> dict:
        """New PID gains of the box (POST {"kp", "ki", "kd"} to pid_path, never retried). Refused if read-only;
        ValueError if a gain is outside LAB_LIMITS pid_limits. Returns confirm()."""
        self._writable(f"set_pid({kp:g}, {ki:g}, {kd:g})")
        if pid_outside(kp, ki, kd):
            raise ValueError(f"set_pid: {pid_outside(kp, ki, kd)}")
        gains = {"kp": float(kp), "ki": float(ki), "kd": float(kd)}
        result = self._send("set_pid", [(self.s["pid_path"], gains)], gains)
        self._log(f"set_pid {kp:g}/{ki:g}/{kd:g}")
        self._record(self.clock, "set_pid", gains, None)
        return result

    def set_duty(self, duty: int, timeout_s: float = 10) -> dict:
        """Manual cooler power (POST {"duty", "timeout_s"} to output_path, never retried): the box holds duty for
        timeout_s, then its own control takes over; -1 cancels manual mode. Refused if read-only; ValueError outside
        LAB_LIMITS duty_limits / timeout_limits. Returns the box's JSON answer."""
        self._writable(f"set_duty({duty!r}, {timeout_s:g})")
        if duty_outside(duty, timeout_s):
            raise ValueError(f"set_duty: {duty_outside(duty, timeout_s)}")
        body = {"duty": duty, "timeout_s": timeout_s}
        answer = self._request(urljoin(self.box_url, self.s["output_path"]), body)
        self._log(f"set_duty {duty} for {timeout_s:g} s" if duty != -1 else "set_duty cancel")
        self._record(self.clock, "set_duty", body, answer)
        return answer

    def open_hardware(self, slm=None, camera=None) -> None:
        """Open the SLM and camera (given ones, e.g. for a test, or HARDWARE's) and take the warm-up frames; nothing if
        they are open already. Called by the first optics call."""
        if self._slm is not None:
            return
        slm = slm or hardware.SLM(self.fake_hardware, self.hw)
        camera = camera or hardware.Camera(self.fake_hardware, slm, self.hw)
        try:
            slm.open()
            camera.open()
            hardware.warm_up(slm, camera)
        except Exception:
            camera.close()
            slm.close()
            raise
        self._slm, self._camera = slm, camera
        fake = isinstance(slm, hardware.FakeSLM)
        if self.maps_dir is None:
            self.maps_dir = self.hw["fake_maps_dir" if fake else "maps_dir"]
        self._log(f"hardware open ({'fake' if fake else 'real'} SLM and camera)")

    def close(self) -> None:
        """Close the camera and the SLM (SLM blank, then off) and free the device lock; safe to call twice."""
        try:
            if self._camera is not None:
                self._camera.close()
        finally:
            if self._slm is not None:
                self._slm.close()
            self._slm = self._camera = None
            if self._held is not None:
                self._held.release()
                self._held = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def slm_temperature(self) -> float | None:
        """The SLM temperature in C (None while the SLM is not open)."""
        return None if self._slm is None else float(self._slm.temperature())

    def _patterns(self, n: int) -> np.ndarray:
        """n random phase patterns (n x N), quantized to the SLM's gray levels."""
        return optics.make_slm_patterns(n, self.N, self.rng, quantize=True, levels=self.hw["slm_phase_levels"])

    def _show_and_read(self, E_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each pattern (rows of E_in, n x N) on the SLM, one frame each: (outputs I (n x M), saturated share of the
        raw pixels per frame (n,))."""
        grid, levels = self.hw["slm_macro_grid"], self.hw["slm_phase_levels"]
        I, saturated = np.empty((len(E_in), self.M)), np.empty(len(E_in))
        for k, row in enumerate(E_in):
            phase = np.angle(row)
            if self.hw["slm_phase_scale"] != 1.0:                   # a LUT test: phase scaled before the gray values
                phase = np.mod(phase, 2 * np.pi) * self.hw["slm_phase_scale"]
            values = optics.phase_to_gray(phase, levels).reshape(grid, grid)
            raw = hardware.measure(self._slm, self._camera, hardware.slm_frame(values, self.hw))
            I[k], saturated[k] = camera_outputs(raw, self.hw), np.mean(raw >= 255)
            self._frame = raw
        return I, saturated

    def _need_map(self) -> None:
        """ValueError without a map."""
        if self.X_est is None:
            raise ValueError("no map yet: run measure_map first")

    def measure_map(self) -> dict:
        """A new map: a reference frame (light check), then L = L_ratio * N random patterns, A = sqrt(I), X_est by GGS
        (as in the simulation). Saved with its data in maps_dir. Returns n_iter, lab_time_s (wall clock),
        compute_time_s and saturated_pct."""
        t_start = self.clock
        self.open_hardware()
        reference = hardware.measure(self._slm, self._camera, hardware.reference_frame(self.hw))
        if reference.mean() < self.hw["min_light"]:
            raise hardware.HardwareError(f"no light on the camera: laser off, beam blocked or box open? (reference "
                                         f"mean {reference.mean():.1f} < {self.hw['min_light']:g})")
        E_in = self._patterns(self.hw["map_L_ratio"] * self.N)                          # (L x N)
        I, saturated = self._show_and_read(E_in)                                       # (L x M)
        t0 = time.perf_counter()
        X_est, info = ggs.recover(E_in, optics.amplitude(I), self.ggs_rng, max_iter=SIM["max_iter"], tol=SIM["tol"],
                                  n_restarts=SIM["n_restarts"], restart_threshold=SIM["restart_threshold"])
        compute = time.perf_counter() - t0
        self.X_est, self.map_time, self._background = X_est, t_start, None
        result = {"n_iter": int(info["n_iter"]), "lab_time_s": self.clock - t_start, "compute_time_s": compute,
                  "saturated_pct": float(100 * saturated.mean())}
        path = Path(self.maps_dir) / f"{datetime.now():%Y-%m-%d_%H-%M-%S}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, E_in=E_in, I=I, X_est=X_est, reference=reference, slm_temperature_C=self._slm.temperature(),
                 lab_time_s=t_start, saved=str(datetime.now()), N=self.N, M=self.M)
        self._log(f"measure_map {result['n_iter']} iterations, {result['saturated_pct']:.1f} % saturated, {path.name}")
        if self.state is not None:
            self.state.add_map(self.run_id, t_start, "measure", None, result["lab_time_s"])
        self._record(t_start, "measure_map", {}, result)
        return result

    def check_map(self) -> float:
        """Prediction correlation of the map on n_test fresh random patterns (as in the simulation)."""
        self._need_map()
        t_start = self.clock
        self.open_hardware()
        E_test = self._patterns(SIM["n_test"])
        I, _ = self._show_and_read(E_test)
        self.last_check = float(metrics.prediction_correlation(E_test, self.X_est, I))
        self._log(f"check_map {self.last_check:.3f}")
        if self.state is not None:
            self.state.add_map(self.run_id, t_start, "check", self.last_check, self.clock - t_start)
        self._record(t_start, "check_map", {}, self.last_check)
        return self.last_check

    def _frames(self, phase: np.ndarray) -> np.ndarray:
        """Mean of light_n_frames camera frames of one SLM image (H x W uint8): (camera shape)."""
        return np.mean([hardware.measure(self._slm, self._camera, phase) for _ in range(self.hw["light_n_frames"])],
                       axis=0)

    def _light(self) -> tuple[float, float]:
        """(Mean light of the reference image above the dark level, the dark level: the mean of a blank SLM image,
        no light) at the current shutter, in counts, both averaged over light_n_frames frames. The light is taken only
        over the reference pixels below focus_max_count at the normal shutter (clipped pixels would underestimate the
        normal light); that mask is set by the first call, which must be at the normal shutter."""
        reference = self._frames(hardware.reference_frame(self.hw))
        dark = self._frames(np.zeros(self._slm.shape, dtype=np.uint8))
        if self._light_mask is None:
            self._light_mask = reference < self.hw["focus_max_count"]
        return float((reference - dark)[self._light_mask].mean()), float(dark.mean())

    def _linear(self, divisor: int) -> tuple[bool, float, float]:
        """Once per session per divisor (called at the reduced shutter): is the light at shutter / divisor 1 / divisor
        of the light at the normal shutter, within linearity_tolerance? Returns (linear, ratio * divisor, dark level
        at that shutter in counts)."""
        if divisor not in self._linearity:
            light, dark = self._light()
            ratio = light / self._light_normal
            self._linearity[divisor] = (abs(ratio * divisor - 1) <= self.hw["linearity_tolerance"], ratio * divisor, dark)
        return self._linearity[divisor]

    def _focus_image(self, point: int, divisor: int) -> dict | None:
        """last_focus_image from the frame just taken: the 48 x 48 sub-image the outputs come from (camera_outputs), with
        the pixel of the point. None if that fails: the picture is only for looking and must never stop a focus."""
        try:
            row, col = (int(i) * self.hw["output_stride"] for i in divmod(point, self.hw["out_grid"]))
            values = hardware.channel(self._frame, self.hw["polarization_channel"]).copy()
            return {"point": point, "values": values, "row": row, "col": col, "divisor": divisor}
        except Exception as error:
            self._log(f"no focus picture ({type(error).__name__})")
            return None

    def focus(self, point: int) -> float:
        """Focus on camera point `point` with the map; returns eta = I[point] / background, the background being the
        mean output over focus_n_background random patterns at the normal shutter (once per map). A focus pixel at 255
        (clipped) is retaken at shutter / divisor (focus_shutter_divisors) until it is below focus_max_count, then eta =
        ((count - dark) * divisor + dark) / background (only the light scales with the shutter, not the camera's dark
        level, measured with a blank SLM image), if the camera is linear at that shutter (checked once per session); otherwise eta
        is a lower bound (warning note). The normal shutter is restored. Details in last_focus: the clipped eta, the
        final raw count, divisor, dark level, linearity (ratio x divisor) and the unclipped eta, also for a lower bound."""
        self._need_map()
        self.last_focus_image = None
        t_start = self.clock
        self.open_hardware()
        if self._background is None:
            I_background, _ = self._show_and_read(self._patterns(OPTICS["focus_n_background"]))
            self._background = float(I_background.mean())
        E_focus = metrics.focus_pattern(self.X_est, point, quantize=True, levels=self.hw["slm_phase_levels"])
        count = float(self._show_and_read(E_focus)[0][0, point])
        image = self._focus_image(point, 1)
        normal = self._camera.s["shutter"]
        details = {"eta_clipped": count / self._background, "shutter": normal, "divisor": 1, "linear": None,
                   "linearity": None, "dark": None, "lower_bound": False, "count": count}
        eta = details["eta_unclipped"] = details["eta_clipped"]
        if count >= 255:
            if self._light_normal is None:
                self._light_normal = self._light()[0]
            try:
                for divisor in self.hw["focus_shutter_divisors"]:
                    hardware.set_exposure(self._slm, self._camera, max(1, round(normal / divisor)))
                    count = float(self._show_and_read(E_focus)[0][0, point])
                    image = self._focus_image(point, divisor)
                    details.update(shutter=self._camera.shutter, divisor=divisor)
                    if count < self.hw["focus_max_count"]:
                        break
                details["linear"], details["linearity"], details["dark"] = self._linear(details["divisor"])
            finally:
                hardware.set_exposure(self._slm, self._camera, normal)
            unclipped = ((count - details["dark"]) * details["divisor"] + details["dark"]) / self._background
            details.update(count=count, eta_unclipped=unclipped)
            if not details["linear"]:
                details["lower_bound"] = True
                self.note(f"focus {point}: the camera is not linear at shutter / {details['divisor']} (light ratio x "
                          f"divisor {details['linearity']:.2f}); eta {eta:.1f} is a lower bound (unclipped {unclipped:.1f})",
                          level="warning")
            elif count >= self.hw["focus_max_count"]:
                eta, details["lower_bound"] = unclipped, True
                self.note(f"focus {point}: still {count:.0f} counts at shutter / {details['divisor']}; eta {eta:.1f} "
                          "is a lower bound", level="warning")
            else:
                eta = unclipped
        self.last_eta, self.last_focus_image = float(eta), image
        self.last_focus = {"eta": self.last_eta, **details}
        self._log(f"focus {point} eta {self.last_eta:.1f} (clipped {details['eta_clipped']:.1f}, shutter / "
                  f"{details['divisor']})")
        if self.state is not None:
            self.state.add_focus(self.run_id, t_start, point, self.last_eta)
        self._record(t_start, "focus", {"point": point}, self.last_focus)
        return self.last_eta


if __name__ == "__main__":
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from agents.core.safe_lab import SafeLab
    from agents.core.state import LabState

    # A stand-in for the box web API and the room server on 127.0.0.1 (no network, never the real box).
    box = {"temperature": 20.31, "filtered": 20.25, "target": 20.0, "duty": 412}
    room = {"channels": [{"name": REAL_BOX["room_channel"], "latest": {
        "temperature": 21.4, "external_temperature": 21.0, "humidity": 40.0, "at": "2026-11-25T10:00:00Z"}}]}
    requests = []
    flaky = {"timeouts": 0, "delay_s": 0.3}          # the next n status GETs get no answer within the client's timeout

    class StandInBox(BaseHTTPRequestHandler):
        """GET /api/status and /room; POST {"target": T} to the target path changes the status, POST {"kp", "ki", "kd"}
        to the PID path is recorded, POST {"duty", "timeout_s"} to the output path sets "manual" (and the duty) and is
        answered with the new state; other POSTs get 404.
        While flaky["timeouts"] > 0 a status GET is answered by nothing (a box Wi-Fi dropout)."""

        def _send(self, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            requests.append(("GET", self.path, None))
            if self.path == "/api/status" and flaky["timeouts"] > 0:
                flaky["timeouts"] -= 1
                time.sleep(flaky["delay_s"])
                return
            self._send(box if self.path == "/api/status" else room)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(("POST", self.path, body))
            if self.path not in (REAL_BOX["target_path"], REAL_BOX["pid_path"], REAL_BOX["output_path"]):
                self.send_response(404)                             # no other write path we use
                self.end_headers()
                return
            if self.path in (REAL_BOX["target_path"], REAL_BOX["pid_path"]):
                box.update(body)
            if self.path == REAL_BOX["output_path"]:
                box["manual"] = body["duty"] != -1
                box["duty"] = body["duty"] if box["manual"] else 412
                self._send({"ok": True, "manual": box["manual"], "duty": box["duty"]})
                return
            self._send({})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), StandInBox)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    state = LabState(":memory:")
    lab = RealLab(state, "real_lab_test", box_url=f"{base}/api/status", room_url=f"{base}/room",
                  settings={"read_only": False})                  # the write tests below need a writable box

    reading = lab.get_temperature()
    print(f"get_temperature: {reading}")
    main_room = {"probe": 21.0, "internal": 21.4}[REAL_BOX["room_sensor"]]
    assert reading == {"kalman": 20.25, "raw": 20.31, "target": 20.0, "room": main_room,
                       "room_sensor": REAL_BOX["room_sensor"], "room_internal": 21.4, "room_probe": 21.0}
    status = lab.get_status()
    assert status["duty"] == 412 and status["control"] is None and status["map_age_s"] is None
    assert lab.truth() is None, "nobody knows the true temperature of the real box"

    # Through SafeLab as the operator: a target above room - margin is sent, with a warning note.
    operator = SafeLab(lab, "operator")
    from config import LAB_LIMITS
    near_room = round(main_room - LAB_LIMITS["room_margin_C"] + 0.1, 6)
    # read_only comes from .env: only BOX_WRITE=1 makes the box writable (a fresh Python per value; a value already in
    # the environment wins over .env, so the local .env cannot change this check).
    import os
    import subprocess
    import sys
    for value, expected in [("", True), ("0", True), ("yes", True), ("1", False)]:
        out = subprocess.run([sys.executable, "-c", "from config import REAL_BOX; print(REAL_BOX['read_only'])"],
                             env={**os.environ, "BOX_WRITE": value}, capture_output=True, text=True, check=True).stdout
        assert out.strip() == str(expected), (value, out)
    print("BOX_WRITE: only 1 makes the box writable")
    # BOX_WRITE unset (the default): a write is a refused action, nothing is sent, reading works.
    read_only = RealLab(state, "real_lab_read_only", box_url=f"{base}/api/status", room_url=f"{base}/room",
                        settings={"read_only": True})
    posts_before = len([r for r in requests if r[0] == "POST"])
    try:
        read_only.set_pid(200.0, 4.0, 40.0)
        raise AssertionError("set_pid on a read-only box must raise ReadOnlyError")
    except ReadOnlyError as error:
        print(f"read-only box, set_pid: {error}")
    try:
        read_only.set_duty(300, 10)
        raise AssertionError("set_duty on a read-only box must raise ReadOnlyError")
    except ReadOnlyError as error:
        print(f"read-only box, set_duty: {error}")
    for name, args in [("set_target", (20.0,)), ("set_control", (False,)), ("set_pid", (200.0, 4.0, 40.0)),
                       ("set_duty", (300, 10))]:
        try:
            getattr(SafeLab(read_only, "operator"), name)(*args)
            raise AssertionError(f"{name} on a read-only box must be refused")
        except PermissionError as error:
            print(f"read-only box, {name}: {error}")
            assert "read-only" in str(error)
    assert len([r for r in requests if r[0] == "POST"]) == posts_before and read_only.get_temperature()["kalman"] == 20.25
    operator.set_target(near_room)
    operator.set_control(True)
    posts = [(path, body) for kind, path, body in requests if kind == "POST"]
    print(f"POSTs: {posts}")
    assert posts == [(REAL_BOX["target_path"], {"target": near_room}), (REAL_BOX["target_path"], {"target": near_room})]
    assert lab.get_temperature()["target"] == near_room

    # Control off, then on: the box gets the off target (cooler idle), then the remembered target back.
    operator.set_control(False)
    assert lab.get_temperature()["target"] == REAL_BOX["off_target_C"]
    operator.set_control(True)
    off_on = [(path, body) for kind, path, body in requests if kind == "POST"][-2:]
    print(f"off, then on: {off_on}")
    assert off_on == [(REAL_BOX["target_path"], {"target": REAL_BOX["off_target_C"]}),
                      (REAL_BOX["target_path"], {"target": near_room})]
    assert lab.get_temperature()["target"] == near_room

    # PID gains: {"kp", "ki", "kd"} to the PID path, once (a write is not repeated); a gain out of range sends nothing.
    operator.set_pid(800.0, 0.5, 40.0)
    pid_posts = [(path, body) for kind, path, body in requests if kind == "POST" and path == REAL_BOX["pid_path"]]
    print(f"set_pid: {pid_posts}")
    assert pid_posts == [(REAL_BOX["pid_path"], {"kp": 800.0, "ki": 0.5, "kd": 40.0})]
    posts_before = len([r for r in requests if r[0] == "POST"])
    for gains in [(LAB_LIMITS["pid_limits"]["kp"][1] + 1, 0.5, 40.0), (800.0, -1.0, 40.0), (800.0, 0.5, 2000.0)]:
        try:
            lab.set_pid(*gains)
            raise AssertionError(f"set_pid{gains} must raise ValueError")
        except ValueError as error:
            print(f"set_pid{gains}: {error}")
    assert len([r for r in requests if r[0] == "POST"]) == posts_before
    assert state.query("SELECT args FROM actions WHERE action = 'set_pid'")[0]["args"] == \
        '{"kp": 800.0, "ki": 0.5, "kd": 40.0}'

    # Manual cooler power: {"duty", "timeout_s"} to the output path, the box's answer returned, "manual" in the status;
    # -1 cancels; out of range sends nothing.
    assert lab.get_status()["manual"] is None, "the box does not say yet"
    answer = operator.set_duty(300, 10)
    duty_posts = [(path, body) for kind, path, body in requests if kind == "POST" and path == REAL_BOX["output_path"]]
    print(f"set_duty: {duty_posts}, answer {answer}")
    assert duty_posts == [(REAL_BOX["output_path"], {"duty": 300, "timeout_s": 10})]
    assert answer == {"ok": True, "manual": True, "duty": 300}
    status = lab.get_status()
    assert status["manual"] is True and status["duty"] == 300
    assert lab.set_duty(-1)["manual"] is False and lab.get_status()["manual"] is False
    posts_before = len([r for r in requests if r[0] == "POST"])
    for duty, timeout_s in [(LAB_LIMITS["duty_limits"]["max_duty"] + 1, 10), (-2, 10), (300, 0), (300, 61)]:
        try:
            lab.set_duty(duty, timeout_s)
            raise AssertionError(f"set_duty({duty}, {timeout_s}) must raise ValueError")
        except ValueError as error:
            print(f"set_duty({duty}, {timeout_s}): {error}")
    assert len([r for r in requests if r[0] == "POST"]) == posts_before
    assert [a["args"] for a in state.query("SELECT args FROM actions WHERE action = 'set_control'")] == \
        ['{"on": true}', '{"on": false}', '{"on": true}']
    warnings = state.query("SELECT actor, text FROM notes WHERE level = 'warning' AND text LIKE '%can only cool%'")
    assert len(warnings) == 1 and warnings[0]["actor"] == "operator"

    # Box-only use never touches the SLM or camera; the optics without a map: a clear error.
    assert lab._slm is None and lab._camera is None, "box calls must not open the hardware"
    try:
        lab.check_map()
        raise AssertionError("check_map without a map must raise")
    except ValueError as error:
        print(f"check_map without a map: {error}")

    # wait() uses the wall clock and writes thermometer rows on the way.
    t0 = lab.clock
    lab.wait(1.5)
    rows = state.query("SELECT * FROM temperatures")
    print(f"wait(1.5): {lab.clock - t0:.2f} s of wall clock, {len(rows)} thermometer rows")
    assert lab.clock - t0 >= 1.5 and len(rows) >= 2 and rows[-1]["target"] == near_room

    # Box Wi-Fi dropout mid-wait: 3 reads in a row time out (each retried once at once, so 6 GETs without answer). The
    # wait goes on, the 3 missed reads write no thermometer row, each gives a warning note; the next good read resets.
    flaky_lab = RealLab(state, "real_lab_flaky", box_url=f"{base}/api/status", room_url="",
                        settings={"timeout_s": 0.2})
    flaky_lab.wait(1.0)
    gets_before = sum(r[:2] == ("GET", "/api/status") for r in requests)
    rows_query = "SELECT COUNT(*) AS n FROM temperatures WHERE run_id = ?"
    rows_before = state.query(rows_query, (flaky_lab.run_id,))[0]["n"]
    flaky["timeouts"] = 6
    flaky_lab.wait(6.0)
    gets = sum(r[:2] == ("GET", "/api/status") for r in requests) - gets_before
    flaky_rows = state.query(rows_query, (flaky_lab.run_id,))[0]["n"] - rows_before
    missed = [n["text"] for n in state.query("SELECT level, text FROM notes WHERE run_id = ? AND level = 'warning'",
                                             (flaky_lab.run_id,))]
    print(f"dropout: {gets} status GETs in the wait, {len(missed)} warnings ({missed[-1]}), "
          f"{flaky_rows} thermometer rows in the wait, reader misses now {flaky_lab._box_reader.misses}")
    assert flaky["timeouts"] == 0 and len(missed) == 3 and "box read missed (3 in a row)" in missed[-1]
    assert flaky_lab._box_reader.misses == 0, "a good read resets the count"
    total, gap = flaky_lab._box_reader.missed_total, flaky_lab._box_reader.longest_gap_s
    print(f"missed in total {total}, longest gap {gap:.1f} s")
    assert total == 3 and 3 * 2 * 0.2 < gap < 6.0, "the total stays; the gap lasts until the next good read"
    # The temperature's age stays that of its own read, also when the next status read is live again.
    flaky["timeouts"] = 2
    flaky_lab.get_temperature()
    flaky_lab.get_status()
    assert flaky_lab.temperature_age_s > 0 and flaky_lab.reading_age_s() is None
    flaky_lab.get_temperature()
    assert flaky_lab.temperature_age_s is None and flaky_lab._box_reader.missed_total == 4
    assert flaky_rows == gets - 6, "one row per good read, none for the missed ones"

    # Room unknown: the target vs room check is skipped with a note. Box down: the last good reading with a warning,
    # LabError at max_box_misses misses in a row; a lab that never had a good reading raises at once.
    no_room = RealLab(state, "real_lab_test_no_room", box_url=f"{base}/api/status", room_url="",
                      settings={"read_only": False})
    SafeLab(no_room, "operator").set_target(25.0)
    assert state.query("SELECT text FROM notes WHERE text LIKE '%room temperature unknown%'")
    server.shutdown()
    server.server_close()
    # The panel's quiet read: the last good values marked old, no miss counted, no note, no log line.
    notes_before = state.query("SELECT COUNT(*) AS n FROM notes")[0]["n"]
    log_before, misses_before = len(lab.get_log()), lab._box_reader.misses
    assert lab.reading_age_s() is None, "the last read was live"
    for _ in range(2 * REAL_BOX["max_box_misses"]):
        quiet = lab.read_status()
    print(f"box down, quiet status: {quiet['kalman']} C, {quiet['reading_age_s']:.1f} s old ({quiet['reading_error']})")
    assert quiet["target"] == near_room and quiet["reading_age_s"] > 0 and quiet["reading_error"]
    assert lab._box_reader.misses == misses_before and len(lab.get_log()) == log_before
    assert state.query("SELECT COUNT(*) AS n FROM notes")[0]["n"] == notes_before
    never = RealLab(None, box_url=f"{base}/api/status", room_url="").read_status()
    assert never["kalman"] is None and never["reading_age_s"] is None and never["reading_error"]
    assert [finite(v) for v in (None, float("nan"), float("inf"), "20", True, 412)] == [None] * 5 + [412.0]
    assert lab.info() == {"optics_fake": hardware.use_fake(None), "box_read_only": False}
    assert read_only.info()["box_read_only"] and RealLab(None, box_url=base, fake_hardware=True).info()["optics_fake"]

    stale = 0
    try:
        while True:
            assert lab.get_temperature()["target"] == near_room, "the last good reading"
            assert lab.reading_age_s() > 0, "a reused reading has an age"
            stale += 1
    except LabError as error:
        print(f"box down: {stale} reused readings, then LabError ({error})")
    assert stale == REAL_BOX["max_box_misses"] - 1
    try:
        RealLab(None, box_url=f"{base}/api/status", room_url="").get_temperature()
        raise AssertionError("a box that never answered must raise")
    except LabError as error:
        print(f"box never answered: LabError ({error})")
    assert all(url.startswith("/") for _, url, _ in requests), "only the stand-in server was asked"

    # The optics with the fake SLM and camera (any machine): measure_map, check_map, focus, maps saved; again with
    # an 8 x 8 grid; and the no-light error with an SLM that shows nothing (blank).
    import tempfile
    eta_grid_4 = None
    with tempfile.TemporaryDirectory() as tmp:
        for grid in (4, 8):
            with RealLab(state, f"real_lab_optics_{grid}", box_url=f"{base}/api/status", room_url="",
                         hardware_settings={"slm_macro_grid": grid}, fake_hardware=True, maps_dir=tmp) as optic:
                result = optic.measure_map()
                check = optic.check_map()
                eta = optic.focus(9) if grid == 4 else None
                eta_grid_4 = eta if grid == 4 else eta_grid_4
                L = optic.hw["map_L_ratio"] * optic.N
                print(f"fake optics, grid {grid}: N {optic.N}, M {optic.M}, L {L}: measure_map {result['lab_time_s']:.1f} s "
                      f"(GGS {result['compute_time_s']:.1f} s, {result['n_iter']} iterations, "
                      f"{result['saturated_pct']:.2f} % saturated), check_map {check:.3f}"
                      + ("" if eta is None else f", focus(9) eta {eta:.1f} (clipped {optic.last_focus['eta_clipped']:.1f}, "
                                                f"shutter / {optic.last_focus['divisor']}, linearity "
                                                f"{optic.last_focus['linearity']:.3f})"))
                assert check > 0.5 and (eta is None or eta > 1)
                assert optic._slm is not None
                if grid == 4:
                    # The picture is the focus's own frame, and the point's pixel in it has the count of the brightness.
                    seen = optic.last_focus_image
                    assert seen["values"].shape == (48, 48) and seen["divisor"] == optic.last_focus["divisor"]
                    assert seen["values"][seen["row"], seen["col"]] == optic.last_focus["count"]
                    # One bright spot on a fake camera image: the picture shows it at the pixel named for the point
                    # (corners, and 10 / 17, which swap if rows and columns are mixed up).
                    grab, n_frames = optic._camera.grab, []
                    for point in (0, 7, 10, 17, 27, 56, 63):
                        for y, x in np.ndindex(96, 96):
                            spot = np.zeros((96, 96), dtype=np.float32)
                            spot[y, x] = 200.0
                            if camera_outputs(spot, optic.hw)[point] == 200:
                                break
                        optic._camera.grab = lambda spot=spot: n_frames.append(1) or spot + 5
                        optic.focus(point)
                        seen = optic.last_focus_image
                        assert np.unravel_index(seen["values"].argmax(), (48, 48)) == (seen["row"], seen["col"]) == (y // 2, x // 2)
                    assert len(n_frames) == 7, "one photo per focus, none extra for the picture"
                    channel, hardware.channel = hardware.channel, None
                    try:                            # a picture that can't be made: the focus goes on
                        camera_outputs_before, globals()["camera_outputs"] = camera_outputs, lambda raw, s: np.full(64, 50.0)
                        assert optic.focus(3) > 0 and optic.last_focus_image is None
                    finally:
                        hardware.channel, globals()["camera_outputs"] = channel, camera_outputs_before
                    optic._camera.grab = grab
                    optic.focus(9)
                    # The fake focus pixel clips at 255: retaken at a lower shutter, linear, the normal shutter restored.
                    f = optic.last_focus
                    assert f["divisor"] > 1 and f["linear"] and not f["lower_bound"] and eta > f["eta_clipped"]
                    assert optic._camera.shutter == optic.hw["shutter"]
            assert optic._slm is None, "closed by the context manager"
        maps = sorted(Path(tmp).glob("*.npz"))
        saved = np.load(maps[0])
        assert len(maps) >= 1 and {"E_in", "I", "X_est", "reference", "slm_temperature_C"} <= set(saved.files)
        rows = state.query("SELECT kind, correlation, duration_s FROM maps WHERE run_id = "
                           "(SELECT id FROM runs WHERE name = 'real_lab_optics_4')")
        focus_rows = state.query("SELECT point, eta FROM focus WHERE run_id = "
                                 "(SELECT id FROM runs WHERE name = 'real_lab_optics_4')")
        assert [r["kind"] for r in rows] == ["measure", "check"] and all(r["duration_s"] > 0 for r in rows)
        assert focus_rows[0]["point"] == 9 and focus_rows[0]["eta"] == eta_grid_4

        class BlankSLM(hardware.FakeSLM):
            """An SLM that shows nothing (as with the laser off: the camera stays dark)."""
            def show(self, phase):
                super().show(np.zeros(self.shape, dtype=np.uint8))
        dark = RealLab(state, "real_lab_dark", box_url=f"{base}/api/status", room_url="", fake_hardware=True,
                       maps_dir=tmp)
        blank_slm = BlankSLM()
        dark.open_hardware(blank_slm, hardware.FakeCamera(blank_slm))
        try:
            dark.measure_map()
            raise AssertionError("a dark camera must raise")
        except hardware.HardwareError as error:
            print(f"dark camera: {error}")
            assert "no light on the camera" in str(error)
        dark.close()
    # The box's own control on the stand-in with modes: every write is read back; off also ends manual cooler power.
    from real_lab import stand_in
    server, box_url, _ = stand_in.start(20.4, 20.0, 23.0, 21.3, writable=True)
    paths = lambda: [path.rsplit("/", 1)[1] for path, _ in server.posts]
    state = LabState(":memory:")
    new = lambda **more: RealLab(state, "own_control", box_url=box_url, room_url="", settings={"read_only": False, "timeout_s": 0.5, **more})
    own = new()
    status = own.get_status()
    assert (status["mode"], status["control"], status["manual"], status["kp"], status["ki"], status["kd"]) == \
        ("pid_kalman", True, False, 200.0, 4.0, 40.0) and own.read_status()["mode"] == "pid_kalman" == mode_at_start(box_url)
    assert own.set_mode("pid") == {"confirmed": True, "read": {"mode": "pid"}} and paths() == ["mode"]
    for off in (lambda: own.set_control(False), lambda: own.set_mode("off")):
        own.set_duty(300, 30)
        server.posts.clear()
        assert off() == {"confirmed": True, "read": {"mode": "off", "manual": False}} and paths() == ["mode", "output"]
        assert own.get_status()["target"] == 20.0 and own.get_status()["control"] is False
        server.posts.clear()
        if own._mode_before:
            assert own.set_control(True)["confirmed"] and server.posts == [(REAL_BOX["mode_path"], {"mode": "pid"})]
    for lab_ in (own, new()):                       # also a new program: the box remembers "off"
        try:
            lab_.set_control(True)
            raise AssertionError("a chosen off must stay")
        except ControlOffError:
            assert server.posts == [] and mode_at_start(box_url) == "off"
    print("set_control(True) after a chosen off: refused, nothing sent, also in a new program")
    assert own.set_mode("pid_kalman")["confirmed"] and own.set_control(True)["confirmed"]

    # A value that did not change, a lost answer (the command is sent once) and a refused POST.
    writes = [("set_target", (19.0,), "set"), ("set_mode", ("pid",), "mode"), ("set_pid", (300.0, 4.0, 40.0), "pid"),
              ("set_mode", ("off",), "mode")]
    for name, args, path in writes:
        server.posts.clear()
        server.ignore = True
        result = getattr(own, name)(*args)
        server.ignore, server.lose = False, True
        assert result["confirmed"] is False and paths().count(path) == 1, (name, result)
        note = state.query("SELECT text FROM notes WHERE level = 'warning' ORDER BY rowid DESC LIMIT 1")[0]["text"]
        assert "is not confirmed: sent" in note and "the box shows" in note
        server.posts.clear()
        assert getattr(own, name)(*args)["confirmed"] and paths().count(path) == 1, "the answer was lost, the value is there"
        server.lose = False
    print(f"did not change: {note}")
    server.ignore = server.lose = True
    try:
        own.set_target(18.0)
        raise AssertionError("a lost answer without the new value must raise")
    except LabError as error:
        print(f"lost: {error}")
        assert "is not confirmed" in str(error)
    server.ignore = server.lose = False

    # The key of the proxy: from the environment, only with a POST, only over https or to this computer, never in a text.
    old_key, key = os.environ.pop("BOX_KEY", None), "test-key-0123456789-0123456789-abcdef"
    server.key = key
    try:
        for value in (None, "wrong-key", key):
            if value:
                os.environ["BOX_KEY"] = value
            server.posts.clear()
            try:
                assert own.set_target(19.5)["confirmed"] and value == key
            except LabError as error:
                assert "403" in str(error) and value != key and server.posts == [], error
                assert "wrong-key" not in str(error)
        assert box_key("https://box.example/api") == key and box_key("http://box.example/api") == ""
        assert key not in " ".join(own.get_log()) + str([dict(r) for r in state.query("SELECT * FROM notes")]) + str(own.s)
        assert server.get_keys == set(), "a read carries no key"
        os.environ["BOX_KEY"] = "bad\nkey"
        try:
            own.set_target(19.0)
            raise AssertionError("a key with a line break must be refused")
        except LabError as error:
            assert "bad" not in str(error)
    finally:
        os.environ.pop("BOX_KEY", None)
        if old_key is not None:
            os.environ["BOX_KEY"] = old_key
    print("BOX_KEY: missing or wrong refused (403), right accepted, never in a text")
    server.shutdown()
    server.server_close()

    # A box without modes: set_mode is refused with the reason, nothing is sent.
    server, box_url, _ = stand_in.start(20.4, 20.0, 23.0, 21.3, writable=True, mode=None)
    old = new()
    try:
        old.set_mode("off")
        raise AssertionError("a box without modes must refuse set_mode")
    except LabError as error:
        print(f"old firmware: {error}")
    assert server.posts == [] and old.get_status()["mode"] is None
    old.set_duty(300, 30)
    assert old.set_control(False)["read"] == {"target": REAL_BOX["off_target_C"], "manual": False}
    server.shutdown()
    server.server_close()
    print("real_lab/lab.py self-test passed (stand-in web server and fake hardware only)")
