"""
room.py - which of the room device's two temperatures is "the room temperature" on the real setup.

The device has an internal sensor in its case (room_temp) and an external probe on a cable (room_probe_temp). REAL_BOX
room_sensor ("probe" or "internal") says which one is the main value; everything on the real setup asks this file. A main
sensor without a value means that the room temperature is unknown: the other sensor is never used in its place. A value
outside REAL_BOX room_range_C (a broken or unplugged sensor) counts as missing, for both sensors; logger.read_room, which every
reader uses, removes it, so it is not saved either.

The two differ, and not always in the same direction: in November 2026 the probe read about 0.65 C warmer than the internal
sensor (the box fit of 2026-11-18 uses the internal one: with the probe it needed an unphysical -3.2 W internal heat); on
2026-12-25 it read 2.5 C colder (21.3 and 23.8 C).

Saved files always have both under fixed names, whatever the setting: internal = room_temp / room_C, probe =
room_probe_temp / room_probe_C. Agent runs before 2026-12-25 saved only the internal one (room_C).

python -m real_lab.room    self-test: both settings and missing values, with the stand-in room server
"""

from __future__ import annotations

import math

import numpy as np

from config import REAL_BOX

SENSORS = ("probe", "internal")


def main_sensor(sensor: str | None = None) -> str:
    """The main sensor's name: sensor, or REAL_BOX room_sensor if None. ValueError for any other word."""
    sensor = REAL_BOX["room_sensor"] if sensor is None else sensor
    if sensor not in SENSORS:
        raise ValueError(f"REAL_BOX room_sensor is {sensor!r}, it must be one of {SENSORS}")
    return sensor


def number(value) -> float | None:
    """value in C as a float; None if the sensor gave none (null, empty, NaN, no number) or one outside room_range_C."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    low, high = REAL_BOX["room_range_C"]
    return value if math.isfinite(value) and low <= value <= high else None


def believable(value, sensor: str, log, noted: set):
    """value as the sensor sent it, or None if it is a number outside room_range_C. log(text) gets one note when that
    starts; noted holds the sensors already reported, until they send a good value again."""
    if number(value) is not None:
        noted.discard(sensor)
        return value
    try:
        false_number = math.isfinite(float(value))
    except (TypeError, ValueError):
        false_number = False
    if not false_number:
        return value
    if sensor not in noted:
        noted.add(sensor)
        low, high = REAL_BOX["room_range_C"]
        log(f"room {sensor} sensor sent {float(value):g} C, outside {low:g} to {high:g} C: treated as missing")
    return None


def split(internal, probe, sensor: str | None = None) -> tuple[float | None, str, float | None]:
    """(main value or None, the other sensor's name, its value or None)."""
    if main_sensor(sensor) == "probe":
        return number(probe), "internal", number(internal)
    return number(internal), "probe", number(probe)


def text(internal, probe, unit: str = "", sensor: str | None = None) -> str:
    """The main value and the other in brackets, e.g. "21.30 (internal 23.80)"; "-" for a missing one."""
    main, other, other_value = split(internal, probe, sensor)
    show = lambda v: ("-" if v is None else f"{v:.2f}") + unit
    return f"{show(main)} ({other} {show(other_value)})"


def curves(internal: np.ndarray, probe: np.ndarray | None, sensor: str | None = None) -> list[tuple[str, np.ndarray]]:
    """(label, values (n,)) of a saved run for a plot, the main sensor first. probe None: an old file that has only the
    internal sensor, shown as such."""
    both = {"internal": ("room (internal)", internal)}
    if probe is None:
        return [both["internal"]]
    both["probe"] = ("room (probe)", probe)
    main = main_sensor(sensor)
    return [both[main]] + [both[s] for s in SENSORS if s != main]


if __name__ == "__main__":
    from agents.core.safe_lab import SafeLab
    from agents.core.state import LabState
    from real_lab import stand_in
    from real_lab.lab import RealLab
    from real_lab.logger import read_room, status_line

    assert text(23.8, 21.3, sensor="probe") == "21.30 (internal 23.80)"
    assert text(23.8, 21.3, sensor="internal") == "23.80 (probe 21.30)"
    assert text(23.8, None, " C", "probe") == "- C (internal 23.80 C)"
    assert [number(v) for v in (None, "", float("nan"), "21.3", 21.3)] == [None, None, None, 21.3, 21.3]
    try:
        main_sensor("outside")
        raise AssertionError("a wrong setting must be refused")
    except ValueError as error:
        print(error)
    a, b = np.array([23.8]), np.array([21.3])
    assert [name for name, _ in curves(a, b, "probe")] == ["room (probe)", "room (internal)"]
    assert [name for name, _ in curves(a, b, "internal")] == ["room (internal)", "room (probe)"]
    assert curves(a, None, "probe") == [("room (internal)", a)], "an old file still opens"

    # RealLab on the stand-in room server: each setting, then each sensor without a value.
    for sensor, internal, probe, main in [("probe", 23.8, 21.3, 21.3), ("internal", 23.8, 21.3, 23.8),
                                          ("probe", 23.8, None, None), ("internal", None, 21.3, None),
                                          ("probe", None, 21.3, 21.3), ("probe", None, None, None)]:
        server, box_url, room_url = stand_in.start(20.4, 20.0, internal, probe, writable=True)
        try:
            state = LabState(":memory:")
            lab = RealLab(state, "room_test", box_url=box_url, room_url=room_url,
                          settings={"room_sensor": sensor, "read_only": False})
            reading = lab.get_temperature()
            assert (reading["room"], reading["room_internal"], reading["room_probe"]) == (main, internal, probe), reading
            assert reading["room_sensor"] == sensor and lab.room() == main
            # The target vs room check follows the main sensor: 22 C is too warm for a room of 21.3 C, not of 23.8 C.
            SafeLab(lab, "operator").set_target(22.0)
            notes = " ".join(n["text"] for n in state.query("SELECT text FROM notes"))
            assert ("can only cool" in notes) == (main == 21.3) and ("room temperature unknown" in notes) == (main is None), notes
            sample = read_room(room_url, REAL_BOX["room_channel"], 2)
            assert (sample["room_temp"], sample["room_probe_temp"]) == (internal, probe)
            print(f"main sensor {sensor:8}: room {text(internal, probe, sensor=sensor)}")
        finally:
            server.shutdown()
            server.server_close()
    # False numbers of a broken sensor: missing in the reading and in what is saved, one note until it works again.
    assert [number(v) for v in (-127, 85, 4.9, 45.1, 5, 45)] == [None, None, None, None, 5.0, 45.0]
    for false_value in (-127, 85):
        for sensor in SENSORS:
            values = {"internal": 23.8, "probe": 21.3, sensor: false_value}
            expected = {**values, sensor: None}
            server, box_url, room_url = stand_in.start(20.4, 20.0, values["internal"], values["probe"])
            try:
                state = LabState(":memory:")
                lab = RealLab(state, "room_test", box_url=box_url, room_url=room_url, settings={"room_interval_s": 0})
                for _ in range(3):
                    reading = lab.get_temperature()
                assert {s: reading[f"room_{s}"] for s in SENSORS} == expected and reading["room"] == expected[main_sensor()]
                notes = [n["text"] for n in state.query("SELECT text FROM notes")]
                assert len(notes) == 1 and f"room {sensor} sensor sent {false_value} C" in notes[0], notes
                print(notes[0])
                sample = read_room(room_url, REAL_BOX["room_channel"], 2, log=lambda text: None)
                assert {"internal": sample["room_temp"], "probe": sample["room_probe_temp"]} == expected
            finally:
                server.shutdown()
                server.server_close()
    heard, noted = [], set()
    kept = [believable(v, "probe", heard.append, noted) for v in (85, 85, None, 85, 21.3, -127)]
    assert kept == [None, None, None, None, 21.3, None] and len(heard) == 2, "a new note only after a good value"
    box = {"filtered": 20.25, "target": 20.0}
    line = status_line("2026-12-25 12:00:00", box, 12.3, {"room_temp": 23.8, "room_probe_temp": 21.3})
    print(line)
    assert f"room {text(23.8, 21.3, ' °C')}" in line and "21.30 °C" in line and "23.80 °C" in line
    print("room.py self-test passed (stand-in room server on 127.0.0.1 only)")
