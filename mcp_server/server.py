"""
server.py - the MCP server of the lab: an MCP client (Claude Desktop, Claude Code, ...) can read the lab and act on it.

Built with the official Python MCP SDK (MCPServer, called FastMCP before SDK 2.x), stdio transport.
One lab lives for the whole server process: MCP["lab"] = "sim" (the simulated lab, its time moves only with the
actions and wait; its PID from MCP["pid"]) or "real" (real_lab.lab.RealLab, needs BOX_URL). The server holds only a SafeLab(lab, "mcp",
MCP["role"]) and calls only SafeLab's methods: the permissions, hard limits and target vs room warning of
agents/core/safe_lab.py apply to every call, and the raw lab is never reachable.

Lab tools: get_temperature, get_status, get_log, wait (at most MCP max_wait_s), set_target, set_control, set_mode and set_pid
(the box's own control: off / pid / pid_kalman, and its gains), measure_map, check_map, focus, set_duty (one manual cooler
power, then the box's own control again after timeout_s). After a write the box is read again: "confirmed" in the result.
Cooler hold tools: start_hold (agents.core.cooler_controller.run_hold in a background thread: the PC controller sets
the cooler duty every few seconds; MCP min_hold_s .. max_hold_s; one hold at a time), hold_status, stop_hold (the hold
sends set_duty(-1), so the box's own PID takes over, before the tool returns). While a hold runs, every lab action tool
(wait, set_target, set_control, set_mode, set_pid, measure_map, check_map, focus, set_duty, start_hold) is refused; the read tools stay.
The hold thread and the tools share one lock around every lab and database call (the lab is not thread safe). When the
server ends (client gone, SIGTERM / SIGHUP) the hold is stopped and cancels manual mode; the box's own set_duty timeout
is the last safety. HUMAN["mode"] applies as for the agents: "approve_big" / "suggest" ask y/n on the terminal the server
runs in (/dev/tty; no terminal or no answer in HUMAN timeout_s = refused); "off" adds no ask (the MCP client's own
approval prompt is the human check).
Read tools (lab database, read-only): list_runs, run_summary, findings, messages; the Scientist report is the resource
lab://scientist-report. A refusal or failure comes back as a clear tool error text, never a crash. Every tool call
writes a note with the actor "mcp" (tool, arguments, result or error) to the server's run in the lab database.

python -m mcp_server.server          the server (stdio; started by the MCP client)
python -m mcp_server.server --test   self-test: every tool in-process on the simulated lab, in-memory database
"""

from __future__ import annotations

import atexit
import json
import select
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from agents.core.cooler_controller import PidKalmanController, run_hold
from agents.core.human import Human
from agents.core.lab_api import LabError
from agents.core.safe_lab import SafeLab, target_vs_room
from agents.core.state import LabState
from config import CONTROLLER, HUMAN, STATE, THERMOSTAT
from config import MCP as SETTINGS

# The MCP client may start the server in any folder: the lab database and the report are found from the project root.
ROOT = Path(__file__).resolve().parent.parent
CONTROLLERS = {"pid_kalman": PidKalmanController}      # start_hold's controller names


class Serialised:
    """The SafeLab door as the hold thread sees it: every call (and the clock) under the server's lock, then a short
    sleep (MCP hold_yield_s) so the tools get the lock between the hold's calls."""

    def __init__(self, door: SafeLab, lock):
        self._door, self._lock = door, lock

    @property
    def clock(self) -> float:
        """Lab time in s."""
        with self._lock:
            return self._door.clock

    def __getattr__(self, name):
        method = getattr(self._door, name)

        def locked(*args, **kwargs):
            try:
                with self._lock:
                    return method(*args, **kwargs)
            finally:
                time.sleep(SETTINGS["hold_yield_s"])
        return locked


def plain(value):
    """value as plain JSON types (numpy numbers become floats)."""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def ask_tty(proposal: dict, timeout_s: float = HUMAN["timeout_s"]) -> bool:
    """Ask y/n on the server's terminal (/dev/tty, not stdin: stdin and stdout carry the MCP messages).
    No terminal, no answer within timeout_s, or anything but "y..." = refused."""
    try:
        tty = open("/dev/tty", "r+")
    except OSError:
        return False
    with tty:
        tty.write(f"\n[MCP client] wants {proposal['action']}({proposal['args']}): {proposal['reason']}\n"
                  f"approve? y/n (no answer in {timeout_s:g} s = refused): ")
        tty.flush()
        ready, _, _ = select.select([tty], [], [], timeout_s)
        return bool(ready) and tty.readline().strip().lower().startswith("y")


def make_lab(state: LabState):
    """The lab of MCP["lab"], recording to state under MCP run_name (the caller wraps it in SafeLab at once)."""
    if SETTINGS["lab"] == "real":
        from real_lab.lab import RealLab
        return RealLab(state, SETTINGS["run_name"])
    from agents.core.lab_api import SimLab
    from box_simulation.thermostat import pid_gains
    return SimLab(seed=SETTINGS["seed"], state=state, run_name=SETTINGS["run_name"],
                  box_settings=pid_gains(SETTINGS["pid"]) or None)


def build(door: SafeLab, state: LabState, human: Human | None = None, report: str | Path = ROOT / SETTINGS["report"],
          max_wait_s: float = SETTINGS["max_wait_s"], hold_dir: str | Path = ROOT / CONTROLLER["out_dir"]) -> MCPServer:
    """The MCP server over one SafeLab (door) and the lab database (state, read-only for the read tools; opened with
    check_same_thread=False when a hold may run). The tools are async so they run on the server's own thread; the hold
    runs in a background thread, and every lab and database call of both goes through one lock. hold_dir: the hold
    CSV logs."""
    server = MCPServer("box-lab", instructions=(
        "A temperature-controlled box with a scattering sample, an SLM and a camera (simulated unless configured "
        "otherwise). Read the thermometer and status, wait, set the box target, the box's own control (set_mode: off, pid, "
        "pid_kalman; set_pid: its gains), set one manual cooler power (set_duty), measure/check the transmission map and focus; read past runs, their analyst findings, the "
        "Temperature agent's messages and the Scientist report. To hold the box at a temperature for a while, use "
        "start_hold(target, duration_s): a PC-side controller, with its own PID values, then sets the cooler every few "
        "seconds in the background; follow it with hold_status and end it with stop_hold (the box's own control takes "
        "over, which does nothing in mode off). After a write, confirmed false means that the box does not show the new value: say so. While a hold "
        "runs, only the read tools, hold_status and stop_hold work. Every action goes through the lab's permissions "
        "and limits."))
    human = human or Human(approver=ask_tty)
    lock = threading.RLock()
    hold = {"thread": None, "stop": None, "progress": {}, "info": {}}

    def running() -> bool:
        """Is a hold running?"""
        return hold["thread"] is not None and hold["thread"].is_alive()

    def stop_running_hold() -> bool:
        """Stop a running hold and wait (MCP stop_wait_s at most) for its set_duty(-1); True if one was running."""
        if not running():
            return False
        hold["stop"].set()
        hold["thread"].join(SETTINGS["stop_wait_s"])
        return True

    atexit.register(stop_running_hold)            # server end / client gone: the hold cancels manual mode

    def note(tool: str, args: dict, text: str, level: str = "info") -> None:
        """The note of one tool call (actor "mcp")."""
        with lock:
            door.note(f"tool {tool}({args}): {text[:SETTINGS['note_max_chars']]}", level=level)

    def call(tool: str, args: dict, run, locked: bool = True):
        """Run one tool body (under the lock unless locked is False): the result as plain JSON with a note, or a
        ToolError with a clear text and a note."""
        try:
            with lock if locked else nullcontext():
                result = plain(run())
        except ToolError:
            raise
        except PermissionError as error:
            note(tool, args, f"refused: {error}", "warning")
            raise ToolError(f"refused: {error}") from error
        except Exception as error:
            note(tool, args, f"failed: {type(error).__name__}: {error}", "warning")
            raise ToolError(f"failed: {type(error).__name__}: {error}") from error
        note(tool, args, f"result {json.dumps(result)}")
        return result

    def act(name: str, args: dict, run):
        """A lab action: refused while a hold runs, then the human's approval (HUMAN mode), then SafeLab."""
        if running():
            raise PermissionError(f"{name}: a hold is running, stop_hold first")
        if not human.review(door, "mcp client", [(name, args)], "requested by the MCP client"):
            raise PermissionError(f"{name} refused by the human (HUMAN mode {human.mode!r})")
        return run()

    def checked(result) -> dict:
        """The check after a write (Lab.confirm) for a tool's answer: "confirmed", and what the box shows if it is false."""
        ok = (result or {}).get("confirmed")
        return {} if ok is None else {"confirmed": True} if ok else {"confirmed": False, "box_shows": result["read"]}

    def reading(get) -> dict:
        """A box reading (get_temperature / get_status), marked if it is an old one the lab reused after a missed read."""
        try:
            result = get()
        except (TypeError, ValueError) as error:              # null or NaN from the box
            raise ValueError(f"no sensor data: the box sent no valid number ({error})") from error
        age = door.reading_age_s()
        return result if age is None else {
            **result, "reading_old": True, "reading_age_s": round(age, 1),
            "reading_note": f"no answer from the box: these are the last good box values, {age:.0f} s old, not live"}

    def run_id(run_name: str) -> int:
        """The latest run with this name (ValueError if there is none)."""
        rows = state.query("SELECT MAX(id) AS id FROM runs WHERE name = ?", (run_name,))
        if rows[0]["id"] is None:
            raise ValueError(f"no run named {run_name!r} (see list_runs)")
        return rows[0]["id"]

    @server.tool()
    async def get_temperature() -> dict:
        """Box thermometer in °C: Kalman estimate, raw reading, target, and the room temperature "room" (null if unknown).
        On the real lab the room has two sensors: "room" is the main one (its name is in room_sensor), room_internal and
        room_probe are both; they can differ by some degrees. If "room" is null, do not use the other sensor instead.
        reading_old true: the box did not answer, the values are old (reading_age_s)."""
        return call("get_temperature", {}, lambda: reading(door.get_temperature))

    @server.tool()
    async def get_status() -> dict:
        """Lab time (s), Kalman temperature, target, the box's own control (control on/off, mode, kp, ki, kd; null if the
        box does not say), manual cooler power on/off, cooler duty, map age (s), last map check, last
        focus brightness eta. reading_old true: the box did not answer, its values are old (reading_age_s).
        slm_C (simulated warm lab only): SLM temperature, its change makes the map old."""
        return call("get_status", {}, lambda: reading(door.get_status))

    @server.tool()
    async def get_log(last_n: int = 20) -> dict:
        """The last last_n lines of the lab log ("t=<s>s <what happened>")."""
        return call("get_log", {"last_n": last_n}, lambda: {"lines": door.get_log()[-max(0, last_n):]})

    @server.tool()
    async def wait(seconds: float) -> dict:
        """Let lab time pass (0 < seconds <= the server's max_wait_s); returns the lab time afterwards."""
        args = {"seconds": seconds}

        def run():
            if not 0 < seconds <= max_wait_s:
                raise PermissionError(f"wait {seconds:g} s is outside 0 .. {max_wait_s:g} s (MCP max_wait_s)")
            act("wait", args, lambda: door.wait(seconds))
            return {"time_s": door.clock}
        return call("wait", args, run)

    @server.tool()
    async def set_target(T: float) -> dict:
        """New box target in °C (only within the lab limits; the box can only cool, so a target close to or above
        the room temperature is allowed with a warning)."""
        args = {"T": T}

        def run():
            result = act("set_target", args, lambda: door.set_target(T))
            warning = target_vs_room(T, door.get_temperature().get("room"))
            return {"target": T, **checked(result), **({"warning": warning} if warning else {})}
        return call("set_target", args, run)

    @server.tool()
    async def set_control(on: bool) -> dict:
        """Switch the box's own control off (also manual cooler power), or on again after that. A mode "off" that a person
        chose with set_mode is only changed by set_mode."""
        args = {"on": on}
        return call("set_control", args, lambda: {"control": on, **checked(act("set_control", args, lambda: door.set_control(on)))})

    @server.tool()
    async def set_mode(mode: str) -> dict:
        """The box's own control: "off" (no cooling, also ends manual cooler power), "pid" (PID on the raw temperature) or
        "pid_kalman" (PID on the filtered temperature). The box remembers it, also after a restart. This is not
        start_hold, which is a controller on the PC with its own PID values."""
        args = {"mode": mode}
        return call("set_mode", args, lambda: {"mode": mode, **checked(act("set_mode", args, lambda: door.set_mode(mode)))})

    @server.tool()
    async def set_pid(kp: float | None = None, ki: float | None = None, kd: float | None = None) -> dict:
        """New PID values of the box's own control; give only the ones to change, the others keep the values read from the
        box just before. The box remembers them. They do not change start_hold, which has its own PID values."""
        args = {k: v for k, v in {"kp": kp, "ki": ki, "kd": kd}.items() if v is not None}

        def run():
            if not args:
                raise ValueError("set_pid: give at least one of kp, ki, kd")
            status = door.read_status()
            before = {k: status.get(k) for k in ("kp", "ki", "kd")}
            if status.get("reading_error") or None in before.values():
                raise LabError("set_pid: the present PID values can't be read from the box, so nothing was sent")
            gains = {**before, **args}
            return {**gains, "before": before, **checked(door.set_pid(**gains))}
        return call("set_pid", args, lambda: act("set_pid", args, run))

    @server.tool()
    async def measure_map() -> dict:
        """Measure a new transmission map of the sample (takes lab time); returns GGS iterations and times."""
        return call("measure_map", {}, lambda: act("measure_map", {}, door.measure_map))

    @server.tool()
    async def check_map() -> dict:
        """Check the stored map on the current sample: prediction correlation (about 0.86 fresh, lower when stale)."""
        return call("check_map", {}, lambda: {"check": act("check_map", {}, door.check_map)})

    @server.tool()
    async def focus(point: int) -> dict:
        """Focus the light on camera point `point` with the stored map; returns the enhancement eta."""
        args = {"point": point}
        return call("focus", args, lambda: {"eta": act("focus", args, lambda: door.focus(point))})

    @server.tool()
    async def set_duty(duty: int, timeout_s: float = 10) -> dict:
        """One manual cooler power: duty 0 .. max_duty (PWM of 1023) for timeout_s seconds, then the box's own control
        again; duty -1 ends manual mode at once. Only within the lab limits; refused while a hold runs."""
        args = {"duty": duty, "timeout_s": timeout_s}

        def run():
            wanted = {"manual": False} if duty == -1 else {"manual": True, "duty": duty}
            try:
                answer = door.set_duty(duty, timeout_s)
            except LabError as error:               # a lost answer: the command may be there all the same
                if getattr(error, "refused", False) or not door.confirm(wanted)["confirmed"]:
                    raise LabError(f"manual cooler power is not confirmed ({error})") from error
                return {**args, "manual": wanted["manual"], "confirmed": True}
            return {**answer, **checked(door.confirm(wanted))}
        return call("set_duty", args, lambda: act("set_duty", args, run))

    @server.tool()
    async def start_hold(target: float, duration_s: float, controller: str = "pid_kalman") -> dict:
        """Hold the box at target (°C) for duration_s seconds with a PC-side controller (controller: "pid_kalman")
        that sets the cooler power every few seconds; it has its own PID values and is not the box's own control
        (set_mode, set_pid), which only takes over afterwards. Returns at once. One hold at a time; while it runs only the read
        tools, hold_status and stop_hold work. The target has the same limits as set_target."""
        args = {"target": target, "duration_s": duration_s, "controller": controller}

        def run():
            low, high = SETTINGS["min_hold_s"], SETTINGS["max_hold_s"]
            if not low <= duration_s <= high:
                raise PermissionError(f"start_hold: duration {duration_s:g} s is outside {low:g} .. {high:g} s "
                                      "(MCP min_hold_s .. max_hold_s)")
            if controller not in CONTROLLERS:
                raise PermissionError(f"start_hold: unknown controller {controller!r}, expected one of {list(CONTROLLERS)}")

            def begin():
                # The target first, in this thread: the SafeLab checks (role, limits, read-only box) refuse at once.
                if checked(door.set_target(target)).get("confirmed") is False:
                    raise LabError("the new box target is not confirmed, so the hold was not started")
                mode = door.read_status().get("mode")
                warning = target_vs_room(target, door.get_temperature().get("room"))
                # The status before run_hold's first step (it fills the same keys).
                stop, progress = threading.Event(), {"steps": 0, "elapsed_s": 0.0, "last_duty": None, "last_raw": None,
                                                     "last_filtered": None, "csv": None}

                def body():
                    try:
                        run_hold(Serialised(door, lock), CONTROLLERS[controller](), target, duration_s,
                                 out_dir=hold_dir, lab_name="mcp", install_signals=False, stop=stop, progress=progress,
                                 set_target=False)
                    except Exception as error:      # run_hold has cancelled manual mode before raising
                        progress["stopped_by"] = f"failed: {type(error).__name__}: {error}"
                    with lock:
                        door.note(f"hold ended: {progress.get('stopped_by')}, {progress.get('steps')} steps, manual "
                                  f"mode cancelled {progress.get('cancelled')}", level="info")

                hold.update(stop=stop, progress=progress, info={**args, "box_mode": mode},
                            thread=threading.Thread(target=body, name="mcp-hold", daemon=True))
                hold["thread"].start()
                return {"started": True, **args, "box_mode": mode, **({"warning": warning} if warning else {})}
            return act("start_hold", args, begin)
        return call("start_hold", args, run)

    def hold_info() -> dict:
        """The hold's state (hold_status without the note)."""
        if not hold["info"]:
            return {"running": False}
        p, alive = hold["progress"], running()
        status = {"running": alive, **hold["info"], **{k: p.get(k) for k in ("elapsed_s", "steps", "last_duty",
                                                                           "last_raw", "last_filtered", "csv")}}
        return status if alive else {**status, "stopped_by": p.get("stopped_by"), "cancelled": p.get("cancelled")}

    @server.tool()
    async def hold_status() -> dict:
        """The hold: running, target, duration_s, controller, box_mode (the box's own control, which takes over afterwards),
        elapsed_s (lab time), steps, last_duty, last_raw, last_filtered, csv (its log), and stopped_by and cancelled when it has ended; {"running": false} if there
        was none."""
        return call("hold_status", {}, hold_info, locked=False)

    def stop_hold_now() -> dict:
        """End the hold (stop_hold without the note, which needs the lock)."""
        if not stop_running_hold():
            return {"stopped": False, "running": False}
        return {"stopped": True, "cancelled": bool(hold["progress"].get("cancelled")) and not running(),
                "stopped_by": hold["progress"].get("stopped_by")}

    @server.tool()
    async def stop_hold() -> dict:
        """End the running hold at once; returns after the hold has given the cooler back to the box's own PID
        (set_duty(-1)), with cancelled true if that went through."""
        return call("stop_hold", {}, stop_hold_now, locked=False)    # not under the lock: the hold needs it to cancel

    @server.tool()
    async def list_runs() -> dict:
        """Every run in the lab database: id, name, seed, start time."""
        return call("list_runs", {}, lambda: {"runs": state.query("SELECT id, name, seed, started FROM runs ORDER BY id")})

    @server.tool()
    async def run_summary(run_name: str) -> dict:
        """Summary of the latest run with this name: mean focus brightness eta, lab time on maps (s), share of
        thermometer readings (Kalman) within the ± limit of the target, number of new maps and map checks."""
        def run():
            rid = run_id(run_name)
            q = lambda sql: state.query(sql, (rid,))[0]
            limit = THERMOSTAT["limit_C"]
            temps = state.query(f"SELECT AVG(ABS(kalman - target) <= {limit}) AS share, COUNT(*) AS n, MAX(t_s) AS end_s "
                                "FROM temperatures WHERE run_id = ?", (rid,))[0]
            return {"run": run_name, "run_id": rid, "mean_eta": q("SELECT AVG(eta) AS v FROM focus WHERE run_id = ?")["v"],
                    "focus_photos": q("SELECT COUNT(*) AS v FROM focus WHERE run_id = ?")["v"],
                    "lab_time_on_maps_s": q("SELECT COALESCE(SUM(duration_s), 0) AS v FROM maps WHERE run_id = ?")["v"],
                    f"share_within_{limit:g}_C": temps["share"], "thermometer_rows": temps["n"], "end_s": temps["end_s"],
                    "new_maps": q("SELECT COUNT(*) AS v FROM maps WHERE run_id = ? AND kind = 'measure'")["v"],
                    "map_checks": q("SELECT COUNT(*) AS v FROM maps WHERE run_id = ? AND kind = 'check'")["v"]}
        return call("run_summary", {"run_name": run_name}, run)

    @server.tool()
    async def findings(run_name: str) -> dict:
        """The data analyst's findings of the latest run with this name (kind, text, value, unit)."""
        return call("findings", {"run_name": run_name}, lambda: {"findings": [
            {k: f[k] for k in ("kind", "text", "value", "unit")} for f in state.findings(run_id(run_name))]})

    @server.tool()
    async def messages(run_name: str) -> dict:
        """The Temperature agent's messages of the latest run with this name (time, sender, receiver, topic, text)."""
        return call("messages", {"run_name": run_name}, lambda: {"messages": state.query(
            "SELECT t_s, sender, receiver, topic, text FROM messages WHERE run_id = ? ORDER BY t_s, rowid",
            (run_id(run_name),))})

    @server.resource("lab://scientist-report", name="Scientist report", mime_type="text/markdown",
                     description="The Scientist's report (results/report/report.md): every claim checked against "
                                 "computed numbers.")
    async def scientist_report() -> str:
        """The report text (or a short note if it was not written yet)."""
        path = Path(report)
        text = path.read_text() if path.exists() else f"No Scientist report yet ({path}); run python -m agents.reporting.scientist."
        note("scientist_report", {}, f"read {len(text)} characters")
        return text

    server.shutdown_hold = stop_running_hold      # the exit hook's function, for the self-test
    server.hold_info, server.lab_lock = hold_info, lock    # quiet reads (a status panel: no notes)
    # A stop that never waits for the lock (a long action holds it): the caller writes the note later (the chatbot).
    server.stop_hold_now, server.tool_note = stop_hold_now, note
    return server


if __name__ == "__main__":
    import sys

    if sys.argv[1:] != ["--test"]:
        import signal

        # SIGTERM / SIGHUP (client gone, terminal closed) end the process normally, so the exit hook stops a hold.
        for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
            if sig is not None:
                signal.signal(sig, lambda signum, frame: sys.exit(0))
        if SETTINGS["lab"] == "real":               # the lock stays until the exit hook has ended a hold
            from config import REAL_BOX
            from real_lab import device_lock, hardware
            device_lock.start(device_lock.controls(hardware.use_fake(None), REAL_BOX["url"], REAL_BOX["read_only"]))
        lab_state = LabState(ROOT / STATE["db_path"], check_same_thread=False)
        build(SafeLab(make_lab(lab_state), "mcp", SETTINGS["role"]), lab_state).run("stdio")
        sys.exit(0)

    import asyncio
    import socket
    import tempfile

    from agents.core.lab_api import Lab, ReadOnlyError, SimLab
    from box_simulation.thermostat import pid_gains
    from config import LAB_LIMITS, THERMOSTAT

    # No network in the test: every socket connection fails loudly.
    def no_network(*args, **kwargs):
        raise AssertionError("the MCP self-test must not use the network")
    socket.socket.connect = socket.socket.connect_ex = no_network
    socket.create_connection = socket.getaddrinfo = no_network

    state = LabState(":memory:", check_same_thread=False)        # the hold thread writes to it too
    other = state.start_run("team_test", 0, {})
    state.add_message(other, 3720.0, "temperature_agent", "map_agent", "cooler problem", "kalman 20.40 C, target 20 C")
    state.add_finding(other, {"kind": "time within limit", "text": "The box was within ±0.03 °C for 68 % of the time.",
                              "value": 0.68, "unit": "share", "evidence": {}})
    state.commit()
    gains = {**THERMOSTAT, **pid_gains(SETTINGS["pid"])}
    start = {k.lower(): float(gains[k]) for k in ("Kp", "Ki", "Kd")}            # the simulated lab's PID
    lab = SimLab(seed=0, state=state, run_name=SETTINGS["run_name"], box_settings=pid_gains(SETTINGS["pid"]))
    door = SafeLab(lab, "mcp", "operator")
    tmp = tempfile.TemporaryDirectory()
    report = Path(tmp.name) / "report.md"
    report.write_text("# Scientist report\n\ntest\n")
    holds = Path(tmp.name) / "holds"                       # hold CSV logs (never results/)
    server = build(door, state, Human("off"), report, hold_dir=holds)
    calls = 0

    async def call(name: str, args: dict | None = None):
        """One tool call in-process: (ok, result dict or error text)."""
        global calls
        calls += 1
        try:
            result = await server.call_tool(name, args or {})
        except ToolError as error:
            return False, str(error)
        return not result.is_error, (result.structured_content if result.structured_content is not None
                                     else json.loads(result.content[0].text))

    async def main():
        tools = sorted(t.name for t in await server.list_tools())
        print(f"tools: {tools}")
        assert tools == sorted(["get_temperature", "get_status", "get_log", "wait", "set_target", "set_control",
                                "set_mode", "set_pid", "measure_map", "check_map", "focus", "list_runs", "run_summary", "findings", "messages",
                                "set_duty", "start_hold", "hold_status", "stop_hold"])
        ok, t = await call("get_temperature")
        ok2, status = await call("get_status")
        print(f"PID of the simulated lab: {start}")
        assert {k: status[k] for k in start} == start
        print(f"get_temperature: {t}")
        assert ok and ok2 and {"kalman", "raw", "target", "room"} <= set(t) and status["time_s"] == 0
        ok, waited = await call("wait", {"seconds": 120})
        print(f"wait(120): {waited}")
        assert ok and waited["time_s"] == 120 and (await call("get_status"))[1]["time_s"] == 120
        ok, m = await call("measure_map")
        ok2, c = await call("check_map")
        ok3, f = await call("focus", {"point": 27})
        print(f"measure_map {ok}, check_map {c}, focus(27) {f}")
        assert ok and ok2 and ok3 and c["check"] > 0.8 and f["eta"] > 10
        ok, log = await call("get_log", {"last_n": 3})
        assert ok and len(log["lines"]) == 3 and "focus" in log["lines"][-1]
        assert (await call("set_control", {"on": True}))[0]

        # The box's own control: mode and PID values, one value alone keeps the others; every write is read back.
        for mode in ("off", "pid", "pid_kalman"):
            assert await call("set_mode", {"mode": mode}) == (True, {"mode": mode, "confirmed": True})
            assert (await call("get_status"))[1]["mode"] == mode
            if mode == "off":
                ok, text = await call("set_control", {"on": True})
                print(f"set_control(on) after a chosen off: {text}")
                assert not ok and "refused: the control stays off: a person chose" in text
        ok, pid = await call("set_pid", {"kp": 300})
        print(f"set_pid(kp=300): {pid}")
        assert ok and pid == {**start, "kp": 300.0, "before": start, "confirmed": True}
        assert (await call("get_status"))[1]["kp"] == 300 and (await call("set_pid", {"kp": start["kp"]}))[0]
        for name, args, expect in [("set_mode", {"mode": "fast"}, "unknown mode"), ("set_pid", {}, "at least one"),
                                   ("set_pid", {"ki": 11}, "ki 11 outside"), ("set_pid", {"kp": -1}, "kp -1 outside")]:
            ok, text = await call(name, args)
            assert not ok and expect in text, text
        assert (await call("get_status"))[1]["ki"] == start["ki"], "a refused value changes nothing"
        plain_read, lab.read_status = lab.read_status, lambda: {**plain_read(), "target": 20.0, "mode": "pid", "kp": start["kp"],
                                                                "manual": False}
        for name, args in [("set_target", {"T": 19.0}), ("set_mode", {"mode": "off"}), ("set_pid", {"kp": 300}),
                           ("set_duty", {"duty": 300})]:
            ok, result = await call(name, args)
            assert ok and result["confirmed"] is False and result["box_shows"], (name, result)
        print(f"a value that did not change: {result}")
        ok, text = await call("start_hold", {"target": 19.0, "duration_s": 60})
        assert not ok and "not confirmed" in text
        lab.read_status = lambda: {**plain_read(), "kp": None}
        ok, text = await call("set_pid", {"kp": 300})
        assert not ok and "can't be read" in text
        del lab.read_status
        for name, args in [("set_duty", {"duty": -1}), ("set_mode", {"mode": "pid_kalman"}), ("set_target", {"T": 20.0}),
                           ("set_pid", {"kp": start["kp"]})]:
            assert (await call(name, args))[1]["confirmed"]

        # Refusals come back as clear tool errors, not crashes.
        for name, args, expect in [
            ("set_target", {"T": LAB_LIMITS["target_max_C"] + 10}, "outside"),
            ("wait", {"seconds": SETTINGS["max_wait_s"] + 1}, "max_wait_s"),
            ("focus", {"point": 999}, "outside the camera"),
        ]:
            ok, text = await call(name, args)
            print(f"{name}({args}): {text}")
            assert not ok and "refused" in text and expect in text
        room = t["room"]
        ok, result = await call("set_target", {"T": room - LAB_LIMITS["room_margin_C"] + 0.5})
        print(f"set_target near the room ({room:g} C): {result}")
        assert ok and "can only cool" in result["warning"]

        # Read tools.
        ok, runs = await call("list_runs")
        assert ok and [r["name"] for r in runs["runs"]] == ["team_test", SETTINGS["run_name"]]
        ok, summary = await call("run_summary", {"run_name": SETTINGS["run_name"]})
        print(f"run_summary: {summary}")
        assert ok and summary["new_maps"] == 1 and summary["map_checks"] == 1 and summary["focus_photos"] == 1
        ok, found = await call("findings", {"run_name": "team_test"})
        ok2, msgs = await call("messages", {"run_name": "team_test"})
        assert ok and ok2 and found["findings"][0]["value"] == 0.68 and msgs["messages"][0]["topic"] == "cooler problem"
        ok, text = await call("run_summary", {"run_name": "no_such_run"})
        assert not ok and "no run named" in text
        contents = list(await server.read_resource("lab://scientist-report"))
        assert "Scientist report" in contents[0].content

        # Every tool call wrote one note with the actor "mcp" (plus the resource read).
        notes = state.query("SELECT text, level FROM notes WHERE actor = 'mcp' AND text LIKE 'tool %'")
        print(f"tool calls {calls}, notes by mcp {len(notes)} ({sum(n['level'] == 'warning' for n in notes)} warnings)")
        assert len(notes) == calls + 1

        # Other roles: only the operator may set the target, the mode and the PID values.
        for role in ("map_agent", "temperature_agent"):
            role_server = build(SafeLab(lab, "mcp", role), state, Human("off"), report)
            for name, args in [("set_target", {"T": 20.0}), ("set_mode", {"mode": "pid"}), ("set_pid", {"kp": 300})]:
                try:
                    await role_server.call_tool(name, args)
                    raise AssertionError(f"{role} role must refuse {name}")
                except ToolError as error:
                    assert f"the {role} role may not" in str(error), error
            print(f"{role} role, {name}: refused")

        # An old reading, reused by the lab after a missed read, is marked for the client.
        class OldReading(SimLab):
            """A lab whose last box read was missed 12 s ago."""
            def reading_age_s(self):
                return 12.0
        old_server = build(SafeLab(OldReading(seed=0, state=state, run_name="old"), "mcp", "operator"), state,
                           Human("off"), report)
        for name in ("get_temperature", "get_status"):
            old = json.loads((await old_server.call_tool(name, {})).content[0].text)
            assert old["reading_old"] and old["reading_age_s"] == 12.0 and "not live" in old["reading_note"]
        print(f"old reading: {old['reading_note']}")
        assert "reading_old" not in t and "reading_old" not in status

        # The human in the loop: approve_big with a refuse-all approver refuses measure_map, lets wait through.
        human_server = build(door, state, Human("approve_big", lambda proposal: False), report)
        assert (await human_server.call_tool("wait", {"seconds": 10})).is_error is False
        try:
            await human_server.call_tool("measure_map", {})
            raise AssertionError("approve_big must ask before measure_map")
        except ToolError as error:
            print(f"approve_big, refuse all, measure_map: {error}")
            assert "refused by the human" in str(error)

        # The raw lab is not reachable: SafeLab keeps it private, no tool returns it, and no tool function holds it.
        assert not hasattr(door, "lab")
        for tool in server._tool_manager.list_tools():
            cells = [cell.cell_contents for cell in (tool.fn.__closure__ or ())]
            assert not any(isinstance(value, Lab) for value in cells), tool.name

        await cooler_tools()

    async def poll(until, timeout_s: float = 60.0) -> dict:
        """hold_status until until(status) is true (wall clock, at most timeout_s)."""
        end = time.monotonic() + timeout_s
        while True:
            ok, status = await call("hold_status")
            assert ok
            if until(status) or time.monotonic() > end:
                return status
            await asyncio.sleep(0.02)

    def duty_log() -> list[str]:
        """The lab's set_duty log lines."""
        return [line for line in lab.get_log() if "set_duty" in line]

    async def cooler_tools():
        """set_duty, start_hold, hold_status and stop_hold on the simulated lab."""
        assert await call("stop_hold") == (True, {"stopped": False, "running": False})
        assert await call("hold_status") == (True, {"running": False})

        # set_duty without a hold: within the limits, -1 gives the box PID back.
        ok, answer = await call("set_duty", {"duty": 300, "timeout_s": 10})
        assert ok and answer["manual"] and lab.box.manual_steps > 0
        ok, answer = await call("set_duty", {"duty": -1})
        assert ok and not answer["manual"] and lab.box.manual_steps == 0
        ok, text = await call("set_duty", {"duty": 5000})
        print(f"set_duty(5000): {text}")
        assert not ok and "refused" in text and "outside" in text

        # start_hold limits: duration, controller, target (SafeLab), all refused before any hold starts.
        for args, expect in [({"target": 19.5, "duration_s": SETTINGS["min_hold_s"] - 1}, "min_hold_s"),
                             ({"target": 19.5, "duration_s": SETTINGS["max_hold_s"] + 1}, "max_hold_s"),
                             ({"target": 19.5, "duration_s": 60, "controller": "rag"}, "unknown controller"),
                             ({"target": LAB_LIMITS["target_max_C"] + 1, "duration_s": 60}, "outside")]:
            ok, text = await call("start_hold", args)
            print(f"start_hold({args}): {text}")
            assert not ok and "refused" in text and expect in text
        assert (await call("hold_status"))[1] == {"running": False}

        # A short hold (120 s of lab time) to its end.
        t0 = lab.clock
        ok, started = await call("start_hold", {"target": 19.5, "duration_s": 120})
        print(f"start_hold(19.5, 120): {started}")
        assert ok and started["started"] and started["target"] == 19.5
        done = await poll(lambda st: not st["running"])
        print(f"short hold done: {done}")
        assert done["stopped_by"] == "completed" and done["cancelled"] and done["steps"] == 120 / CONTROLLER["period_s"]
        assert lab.clock - t0 >= 120 and done["elapsed_s"] >= 120 - CONTROLLER["period_s"]
        assert len(Path(done["csv"]).read_text().splitlines()) == done["steps"] + 1
        assert duty_log()[-1].endswith("set_duty cancel") and lab.box.manual_steps == 0

        # A long hold: status while it runs, every action tool refused, the read tools allowed, then stop_hold.
        ok, started = await call("start_hold", {"target": 19.5, "duration_s": SETTINGS["max_hold_s"]})
        assert ok
        live = await poll(lambda st: st["steps"] >= 3)
        print(f"long hold running: {live}")
        assert live["running"] and live["last_duty"] is not None and live["last_raw"] is not None and \
            "stopped_by" not in live
        for name, args in [("start_hold", {"target": 19.0, "duration_s": 60}), ("wait", {"seconds": 5}),
                           ("set_target", {"T": 19.0}), ("set_control", {"on": True}), ("set_mode", {"mode": "off"}),
                           ("set_pid", {"kp": 300}), ("measure_map", {}), ("check_map", {}), ("focus", {"point": 27}), ("set_duty", {"duty": 300})]:
            ok, text = await call(name, args)
            assert not ok and "a hold is running, stop_hold first" in text, (name, text)
        print(f"while a hold runs, {name}: {text}")
        for name, args in [("get_temperature", {}), ("get_status", {}), ("get_log", {"last_n": 2})]:
            assert (await call(name, args))[0], name
        ok, stopped = await call("stop_hold")
        after = (await call("hold_status"))[1]
        print(f"stop_hold: {stopped}; hold_status after: {after}")
        assert ok and stopped == {"stopped": True, "cancelled": True, "stopped_by": "stopped"}
        assert not after["running"] and after["stopped_by"] == "stopped" and after["steps"] < SETTINGS["max_hold_s"] / 5
        assert duty_log()[-1].endswith("set_duty cancel") and lab.box.manual_steps == 0, "the box PID is back"
        assert (await call("wait", {"seconds": 5}))[0], "action tools work again after the hold"

        # The exit hook (atexit): it stops a running hold and cancels manual mode.
        assert (await call("start_hold", {"target": 19.5, "duration_s": SETTINGS["max_hold_s"]}))[0]
        await poll(lambda st: st["steps"] >= 1)
        assert server.shutdown_hold() and (await call("hold_status"))[1]["cancelled"]
        assert duty_log()[-1].endswith("set_duty cancel") and lab.box.manual_steps == 0

        # Refusals: a read-only box, a role that may not set the target, the human check (approve_big).
        class ReadOnlySim(SimLab):
            """The simulated lab with a read-only box (as the real box without BOX_WRITE=1)."""
            def set_target(self, T):
                raise ReadOnlyError("set_target refused: box is read-only (test)")

            def set_duty(self, duty, timeout_s=10):
                raise ReadOnlyError("set_duty refused: box is read-only (test)")
        servers = {"read-only box": build(SafeLab(ReadOnlySim(seed=0, state=state, run_name="read_only"), "mcp",
                                                  "operator"), state, Human("off"), report, hold_dir=holds),
                   "map_agent role": build(SafeLab(lab, "mcp", "map_agent"), state, Human("off"), report, hold_dir=holds),
                   "approve_big, refuse all": build(door, state, Human("approve_big", lambda proposal: False), report,
                                                    hold_dir=holds)}
        for label, other_server in servers.items():
            for name, args in [("start_hold", {"target": 19.5, "duration_s": 60}), ("set_duty", {"duty": 300})]:
                try:
                    await other_server.call_tool(name, args)
                    raise AssertionError(f"{label}: {name} must be refused")
                except ToolError as error:
                    print(f"{label}, {name}: {error}")
                    assert "refused" in str(error)
        assert lab.box.manual_steps == 0 and not any(t.name == "mcp-hold" and t.is_alive() for t in threading.enumerate())

    asyncio.run(main())
    tmp.cleanup()
    print("server.py self-test passed (simulated lab, in-memory database, no network)")
