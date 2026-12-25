"""
wording.py - the chat page's texts: what a proposal will do, what a tool result means, and the side panel's rows, as
short plain sentences with units. Text only: no lab call, no numbers of its own (the limits come from config.py).

A value that is None (or was NaN / infinite: clean() makes those None) is shown as "no sensor data" or "not measured
yet", never as a number; a reused old box reading always says that it is old. fake=True (the real box with the fake SLM and
camera) marks every map, check and focus text with "(fake optics)".

python -m chatbot.wording    self-test
"""

from __future__ import annotations

import math
import re

from config import DRIFT_TEST, HARDWARE, LAB_LIMITS, MCP
from mcp_server.server import CONTROLLERS

FAKE = " (fake optics)"
OPTICS_TOOLS = ("measure_map", "check_map", "focus")
SIM_NOTE = "Computed by the simulation. No sensor is read. Simulated time moves only when an action runs."
DOING = {"wait": "waiting", "set_target": "setting the target", "set_control": "switching the control",
         "measure_map": "measuring a map", "check_map": "checking the map", "focus": "focusing",
         "set_duty": "setting the cooler power", "start_hold": "starting a hold"}


# What a failed AI call means for the user, per kind of server.ai_problem; "busy" and "other" have no reason of their own.
AI_PROBLEMS = {"timeout": "You can't use {name} right now: {company} didn't answer in time.",
               "quota": "You can't use {name} now: the {limit} is used up.",
               "key": "You can't use {name} with your API key.", "model": "You can't use {name} with your API key.",
               "offline": "{name} can't be reached. Is there an internet connection?",
               "busy": "{name} doesn't work right now.", "other": "{name} doesn't work right now."}
NO_MODEL = "keyword commands"
# Always asks to close them: a program started with "python main.py" can't be recognised by DEVICE_LOCK other_programs.
ASK_REAL = "Switch to the REAL lab? Approved actions will move real devices. Close Blink and any other lab software first."
READ_ONLY_NOTE = "The box is read-only now (BOX_WRITE in .env), so box actions will be refused."
USE_SWITCH = "I can't switch the lab. Please use the switch at the top of the page."
SWITCHING = "The lab is being switched. Please wait a moment."
STILL_ANSWERING = "The lab can't be switched while an answer is being made. Please wait for it."
CANCELLED = "Cancelled, because the lab was switched. Nothing was run."
MODEL_BUSY = "The model cannot be changed while an answer is being made."
USE_BUTTONS = "Please use the Approve or Reject button on the card."
NONE_WAITING = "No proposal is waiting for approval. Please write what you would like to do."

NOTHING_PROPOSED = "Nothing was proposed. Please write the action again, for example: Measure a map."
WRONG_CLAIM = "The AI spoke of a proposal that does not exist, so I used the simple commands."
CORRECTION = ("Correction: your answer was not shown, because it speaks of a proposal that waits for Approve and there is none. "
              "If the user asked for an action, call its tool now. If not, answer without saying that something is proposed.")

# An answer that says something is proposed now. CLAIMS always count; WEAK_CLAIMS can also explain how approval works, so
# they do not count in a general sentence or as the answer to a question about approval.
CLAIMS = re.compile(r"\b(?:has|have|'ve)(?: \w+){0,2} been(?: \w+){0,2} proposed\b|\balready proposed\b|\bi(?:'ve| have)?(?: \w+)? proposed\b"
                    r"|\b(?:is|are)(?: \w+){0,2} (?:waiting|pending)\b.*\b(?:approv\w*|decision|confirm\w*)")
WEAK_CLAIMS = re.compile(r"\b(?:click|press|use|hit|tap|push|select|choose)\b(?: \S+){0,4} \W?approve\b"
                         r"|\bplease(?: \w+){0,3} approve\b|\b(?:is|was|were)(?: \w+){0,2} proposed\b|^proposed\b"
                         r"|\bi(?:'m| am) proposing\b|\bi(?:'ll| will)? propose (?:to|a|an|the|this)\b"
                         r"|\b(?:waits|waiting|pending|ready|needs|requires)(?: for)? (?:your )?(?:approval|confirmation|decision)\b"
                         r"|\bproposal(?: \d+)? (?:is|was)(?: \w+)? (?:waiting|ready|made|created|pending|open)\b")
GENERAL = re.compile(r"\b(?:any|every|each|all|always|actions|tools|changes|them)\b"
                     r"|\b(?:when|once|if|after|until|unless|before)\b(?: \w+){0,3} (?:approve|click|press|use)\b")
NEGATION = re.compile(r"\b(?:no|not|nothing|none|never)\b|n't\b")
PAST = re.compile(r"\b(?:you|was|were|been|and|it|then|which) (?:approved|rejected|finished|completed|failed|done|ran)\b")
ABOUT_APPROVAL = re.compile(r"approv|propos|reject|button|permission|confirm")
QUESTION = re.compile(r"^(?:how|what|which|why|when|where|who|do|does|did|is|are|can|could|must|should|will|explain|tell)\b|\?$")


def lab_name(lab: str, fake: bool = False) -> str:
    """The lab of a card."""
    return "Simulated lab" if lab == "sim" else "Real box, fake SLM and camera" if fake else "Real lab"


def asks_switch(message: str) -> bool:
    """Does the message ask to change the lab? Only the page's switch does that."""
    text = message.lower()
    return bool(re.search(r"\b(?:switch|change|go|move|activate|use|turn)\b[^.!?]*\b(?:real|simulated|sim|other)\s+(?:lab|box|mode)\b", text)
                and not re.search(r"\b(?:measure|focus|hold|map|temperature|target|cooler)\b", text))


def not_switched(lab: str, reasons: list[str]) -> str:
    """The lab was not switched to lab, and why."""
    return f"Can't use the {'real' if lab == 'real' else 'simulated'} lab: {'; '.join(reasons)}."


def switched(lab: str, cancelled: int) -> str:
    """The lab was switched; cancelled: how many waiting proposals that ended."""
    text = ("Switched to the REAL lab. Approved actions now move real devices. The laser is switched by hand." if lab == "real" else
            "Switched to the simulated lab. The SLM and camera are released; the real box keeps its last target.")
    ended = f" {cancelled} waiting proposal{'s were' if cancelled > 1 else ' was'} cancelled." if cancelled else ""
    return text + ended + " It starts without a map."


def lost_text(lab: str, status: dict, optics: str | None) -> str:
    """The real lab's devices that do not answer now ("" if none); optics: why the last map, check or focus failed."""
    if lab == "sim":
        return ""
    lost = (["the box does not answer"] if status.get("reading_error") or status.get("error") else []) + ([optics] if optics else [])
    return f"Real lab: {'; '.join(lost)}. No simulated values are used." if lost else ""


def optics_lost(raw: str) -> str | None:
    """The lost device behind the error text of a map, check or focus, None if it is no device."""
    return next((text for part, text in LOST if part in raw), None)


def claims_proposal(answer: str, message: str) -> bool:
    """Does an answer to message say that something is proposed or waits for Approve now? A denial ("no proposal is
    waiting"), a story of finished ones and a general explanation do not count."""
    message = message.lower().strip()
    explains = bool(ABOUT_APPROVAL.search(message) and QUESTION.search(message))
    text = re.sub(r"[*_`\"\u201c\u201d]", "", answer.lower().replace("\u2019", "'"))
    for sentence_text in re.split(r"[.!?]+(?:\s+|$)|\n+", text):
        weak = not explains and not GENERAL.search(sentence_text)
        # "I proposed a map and you approved it" is over, unless the user is asked to press the button.
        over = PAST.search(re.sub(r"\bnot (?:yet )?(?:been )?\w+", "", sentence_text))
        for pattern in (CLAIMS, WEAK_CLAIMS) if weak else (CLAIMS,):
            for m in pattern.finditer(sentence_text):
                clause = re.split(r"[,;:]|\b(?:because|but|and|so)\b", sentence_text[:m.start()])[-1]
                button = re.match(r"click|press|use|hit|tap|push|select|choose|please", m[0])
                if not NEGATION.search(clause) and not NEGATION.search(m[0].split(" waiting")[0]) and (button or not over):
                    return True
    return False


def proposals_now(active: list[dict], new=()) -> str:
    """The prompt's section on the proposals that are not finished; new: the ids made for the present message."""
    if not active:
        return ("Proposals now:\nNo proposal is waiting, queued or running. Every earlier proposal is finished, so an action "
                "asked for now needs a new tool call.")
    state = {"waiting": "waiting for Approve or Reject", "queued": "approved, queued", "running": "running"}
    return "Proposals now:\n" + "\n".join(f"- proposal {p['id']}: {p['plan']} ({p['tool']}), {state[p['state']]}"
                                         + (" (new: you made it just now for this message)" if p["id"] in new else "") for p in active)


def model_kept(problem: str, name: str, active: str, company: str, limit: str) -> str:
    """The chosen model does not work, the old one stays. company: who runs it; limit: what its 429 means."""
    text = AI_PROBLEMS["other" if problem == "offline" else problem].format(name=name, company=company, limit=limit)
    return f"{text} Still using {active}." + (" Try again later." if problem == "timeout" else "")


def new_not_old(answer: str, plans: list[str]) -> str:
    """The answer to a message that made new proposals (plans: their plan() texts) and met no older one: sentences that
    speak of an older proposal ("there is already a proposal") are replaced by "I proposed to ..."."""
    sentences = re.split(r"(?<=[.!?])\s+", answer.strip())
    right = [s for s in sentences if not (re.search(r"\b(?:already|existing|earlier|previous)\b", s.lower())
                                          and re.search(r"propos|waiting|approv", s.lower()))]
    if len(right) == len(sentences):
        return answer
    button = [] if any("approve" in s.lower() for s in right) else [USE_BUTTONS]
    return " ".join([f"I proposed to {' and to '.join(p[0].lower() + p[1:] for p in plans)}.", *right, *button])


def ai_failed(problem: str, name: str, company: str, limit: str, partly: bool = False) -> str:
    """The active model stopped working during a chat; partly: some tools of this message had already run."""
    return (AI_PROBLEMS[problem].format(name=name, company=company, limit=limit)
            + (" I show only the results so far." if partly else " I used the simple commands for this message.")
            + ("" if problem == "offline" else " You can choose another model in the System panel."))


def already(p: dict) -> str:
    """The same action is already proposed (p: that proposal) and not finished."""
    state = {"waiting": "waits for Approve or Reject on its card", "queued": "is approved and waits for the lab",
             "running": "is running now"}[p["state"]]
    return f"Not proposed again: {p['plan']}. Proposal {p['id']} for this already {state}."


def clean(value):
    """value as plain JSON types: NaN and infinite numbers become None, numpy numbers floats, other objects text."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


# Decimals of the values that the model and the page get; names ending in _s are times, in whole seconds.
DECIMALS = {**dict.fromkeys(("kalman", "raw", "target", "room", "room_internal", "room_probe", "T", "last_raw", "last_filtered"), 2),
            **dict.fromkeys(("check", "last_check", "check_map"), 3), **dict.fromkeys(("eta", "last_eta", "mean_eta"), 1)}
NUMBER = r"-?\d+\.\d+(?:e[+-]?\d+)?(?!\w|\.\d)"
NAMED = re.compile(rf"""\b({'|'.join(DECIMALS)}|[a-z_]+_s)(["']?[:= ]+)({NUMBER})""")
LONG = re.compile(r"(?<![\w.])(?=-?\d+\.(?:\d{4}|\d+e))" + NUMBER)


def rounded(value, name: str = ""):
    """A tool result or status (clean()ed) with short numbers, also inside its texts (e.g. lab-log lines). name: the
    value's key. Values without a rule: 3 decimals, small ones 3 significant digits. The log and the database keep the
    full values."""
    if isinstance(value, dict):
        return {k: rounded(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, name) for v in value]
    if isinstance(value, str):
        text = NAMED.sub(lambda m: f"{m[1]}{m[2]}{rounded(float(m[3]), m[1])}", value)
        return LONG.sub(lambda m: str(rounded(float(m[0]))), text)
    if not isinstance(value, float) or not math.isfinite(value):
        return value
    if name in DECIMALS:
        return round(value, DECIMALS[name])
    if name.endswith("_s"):
        return round(value)
    return round(value, 3) if abs(value) >= 0.1 or value == 0 else float(f"{value:.3g}")


def is_number(value) -> bool:
    """A finite number (a bool is none)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def num(value, digits: int | None = None, unit: str = "", missing: str = "no value") -> str:
    """value with digits decimals (None: as short as it is) and the unit, or the missing text."""
    if not is_number(value):
        return missing if value is None else str(value)
    return (f"{value:g}" if digits is None else f"{value:.{digits}f}") + unit


def duration(seconds) -> str:
    """Seconds as "41 s", "1 min 5 s", "10 min" or "2 h 5 min"."""
    if not is_number(seconds):
        return "an unknown time"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 7200:
        return f"{s // 60} min" + (f" {s % 60} s" if s % 60 else "")
    minutes = round(s / 60)
    return f"{minutes // 60} h" + (f" {minutes % 60} min" if minutes % 60 else "")


def in_minutes(text: str) -> str:
    """An AI answer with its times of a minute or more as "10 min" instead of "600 s"."""
    def time_text(m):
        # Not a part of a range ("60 to 120 s"): half of it would keep the wrong unit.
        if re.search(r"\d\s*(?:to|and|or|\.\.|-|\u2013)\s*$", text[:m.start()]):
            return m[0]
        seconds = float(m[1].replace(",", ""))
        return duration(seconds) if seconds >= 60 else m[0]
    text = re.sub(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)[ \u00a0-]*(?:s|secs?|seconds?)\b(?!/)", time_text, text)
    return re.sub(r"(\b\d+ (?:min|h)(?: \d+ (?:s|min))?) \((?:= ?|or )?\1\)", r"\1", text)      # "10 min (600 s)"


def outside(tool: str, args: dict, lab: str) -> str | None:
    """The reason if a value is outside a fixed limit of the lab (LAB_LIMITS, MCP; the camera of lab "sim" / "real"),
    else None. The lab checks everything itself when the action runs; this only says it before a proposal is made."""
    a, bad, limits = args.get, [], LAB_LIMITS

    def check(value, low, high, sentence_text):
        if is_number(value) and not low <= value <= high:
            bad.append(sentence_text)

    def length(value, low, high):
        """A time that never looks equal to the limit it breaks."""
        return f"{value:g} s" if duration(value) in (duration(low), duration(high)) else duration(value)
    if tool in ("set_target", "start_hold"):
        T, low, high = a("T" if tool == "set_target" else "target"), limits["target_min_C"], limits["target_max_C"]
        check(T, low, high, f"{num(T, unit=' °C')} is outside the allowed range, {low:g} to {high:g} °C")
    if tool == "start_hold":
        t, low, high = a("duration_s"), MCP["min_hold_s"], MCP["max_hold_s"]
        check(t, low, high, is_number(t) and f"{length(t, low, high)} is outside the allowed hold time, {duration(low)} to {duration(high)}")
        if a("controller") is not None and a("controller") not in CONTROLLERS:
            bad.append("this kind of hold control does not exist")
    if tool == "wait":
        t, high = a("seconds"), MCP["max_wait_s"]
        if is_number(t) and not 0 < t <= high:
            bad.append(f"{length(t, 0, high)} is outside the allowed waiting time, more than 0 s and up to {duration(high)}")
    if tool == "set_duty" and a("duty") != -1:
        low, high = limits["duty_limits"]["min"], limits["duty_limits"]["max_duty"]
        check(a("duty"), low, high, f"cooler power {num(a('duty'))} is outside the allowed range, {low} to {high}")
    if tool == "set_duty":
        t, low, high = a("timeout_s"), limits["timeout_limits"]["min"], limits["timeout_limits"]["max"]
        check(t, low, high, is_number(t) and f"{length(t, low, high)} is outside the allowed time for manual cooler power, "
                                             f"{duration(low)} to {duration(high)}")
    if tool == "focus":
        last = (DRIFT_TEST["M"] if lab == "sim" else HARDWARE["out_grid"] ** 2) - 1
        check(a("point"), 0, last, f"point {num(a('point'))} is outside the camera, points 0 to {last}")
    return "; ".join(bad) or None


def plan(tool: str, args: dict, fake: bool = False) -> str:
    """What a proposal will do."""
    a = args.get
    text = {
        "wait": lambda: f"Let {duration(a('seconds'))} of lab time pass",
        "set_target": lambda: f"Set the box target to {num(a('T'), unit=' °C')}",
        "set_control": lambda: f"Switch the box temperature control {'on' if a('on') is True else 'off' if a('on') is False else a('on')}",
        "measure_map": lambda: "Measure a new map of the sample",
        "check_map": lambda: "Check how well the stored map still fits the sample",
        "focus": lambda: f"Focus the light on camera point {num(a('point'))}",
        "set_duty": lambda: ("End manual cooler power (the box's own control takes over)" if a("duty") == -1 else
                             f"Set the cooler power to {num(a('duty'))} of 1023 for {duration(a('timeout_s', 10))}"),
        "start_hold": lambda: f"Hold the box at {num(a('target'), unit=' °C')} for {duration(a('duration_s'))}",
    }.get(tool, lambda: f"Run {tool}")()
    return text + (FAKE if fake and tool in OPTICS_TOOLS else "")


def doing(tool: str) -> str:
    """The short text of a running tool, e.g. "measuring a map"."""
    return DOING.get(tool, tool.replace("_", " "))


def reading_text(r: dict) -> str:
    """The box temperature of a get_temperature / get_status result; an old reading says so."""
    T = r.get("kalman")
    if r.get("reading_old"):
        return "No answer from the box" + (f", last reading {T:.2f} °C, {duration(r.get('reading_age_s'))} ago"
                                           if is_number(T) else ", no sensor data")
    return f"Box temperature {T:.2f} °C" if is_number(T) else "Box temperature: no sensor data"


def room_text(r: dict) -> str:
    """The room temperature of a get_temperature result: the main sensor, on the real lab the other one in brackets."""
    main = num(r.get("room"), 1, " °C", "temperature unknown")
    if r.get("room_sensor") not in ("probe", "internal"):
        return f"room {main}"
    other = "internal" if r["room_sensor"] == "probe" else "probe"
    return f"room {main} ({other} {num(r.get(f'room_{other}'), 1, ' °C')})"


def map_text(r: dict, fake: bool) -> str:
    """Map age, last check and last focus of a status, in one sentence."""
    if r.get("map_age_s") is None:
        return "No map has been measured yet"
    return (f"Map{FAKE if fake else ''} {duration(r['map_age_s'])} old"
            + ("" if r.get("last_check") is None else f", last check {num(r['last_check'], 3)}")
            + ("" if r.get("last_eta") is None else f", last focus {num(r['last_eta'], 1)} times the background"))


def hold_text(r: dict) -> str:
    """A hold_status result in one sentence."""
    if "target" not in r:
        return "No hold is running"
    what = f"{num(r['target'], unit=' °C')}, {duration(r.get('elapsed_s'))} of {duration(r.get('duration_s'))}"
    return f"Hold running at {what}" if r.get("running") else f"Last hold: {hold_end(r)}"


def hold_end(r: dict) -> str:
    """How a hold ended (hold_status result): "19.5 °C for 10 min, finished"."""
    why, target = str(r.get("stopped_by")), num(r.get("target"), unit=" °C")
    if why == "completed":
        return f"{target} for {duration(r.get('duration_s'))}, finished"
    reason = "stopped" if why == "stopped" else "ended early, because the lab refused a step" if why.startswith("refused") else "ended early"
    return f"{target}, {reason} after {duration(r.get('elapsed_s'))} of {duration(r.get('duration_s'))}"


def hold_result(r: dict, lab: str, warning: str = "") -> str:
    """The card of a hold that has ended: how, the last measured temperature, and the start's warning."""
    sim, done = " (simulated time)" if lab == "sim" else "", r.get("stopped_by") == "completed"
    text = (f"Hold finished: {num(r.get('target'), unit=' °C')} for {duration(r.get('duration_s'))}{sim}." if done else
            f"Hold: {hold_end(r)}{sim}.")
    return text + f" Final temperature {num(r.get('last_filtered'), 2, ' °C', 'not measured')}." + warning_text(warning)


def warning_text(warning) -> str:
    """The lab's warning on the target (safe_lab.target_vs_room) as " Warning: ...", or "" without one."""
    if not warning:
        return ""
    m = re.match(r"target (\S+) C is above room (\S+) C", str(warning))
    if not m:
        return f" Warning: {warning}."
    return f" Warning: the room is {float(m[2]):g} °C and the box can only cool, so it may not reach {float(m[1]):g} °C."


# Error texts of real_lab/hardware.py that mean a lost device.
NO_CAMERA, NO_SLM = "the camera does not answer. Check its cable and power", "the SLM does not answer. Check its cable and power"
LOST = [("no camera frame", "the camera gives no picture. Check its cable and the trigger cable"), ("camera grab failed", NO_CAMERA),
        ("camera open failed", NO_CAMERA), ("camera frame has", NO_CAMERA), ("camera shutter change failed", NO_CAMERA),
        ("camera is not open", NO_CAMERA), ("alkusb3", NO_CAMERA), ("SLM is not open", NO_SLM), ("Blink_C_wrapper", NO_SLM),
        *((f"SLM {step}", NO_SLM) for step in ("Create_SDK", "size check", "depth check", "Set", "Load_LUT_file", "Write_image",
                                                "ImageWriteComplete"))]
# What the lab's error texts mean, in plain words (the first that fits).
REASONS = [
    ("a hold is running", "a hold is running. Stop the hold first"),
    ("devices are in use by", "another program is using the real devices"),
    ("read-only", "the box is read-only, so nothing can be changed"),
    ("stop_hold came after", "the hold was stopped before it started"),
    ("chatbot is stopping", "the chatbot is closing"),
    ("refused by the human", "it was not approved"),
    ("role may", "the chatbot is not allowed to do this"),
    ("no target to restore", "the box has no target yet. Set a target first"),
    ("no map yet", "there is no map yet. Measure a map first"),
    ("no light on the camera", "there is no light on the camera. Check the laser, the beam and the box"),
    *LOST,
    ("no sensor data", "the box sent no valid temperature"),
    ("box request failed", "the box does not answer"),
    ("box read ", "the box does not answer"),
    ("no run named", "there is no run with this name"),
    ("validation error", "a value was missing or had the wrong form"),
    ("must be a JSON object", "a value was missing or had the wrong form"),
    ("unknown tool", "there is no such action"),
    ("refused", "the lab refused it. The reason is in the Details")]


def failed_text(tool: str, args: dict, result, lab: str) -> str:
    """A tool that did not run or failed, in plain words (the raw text is in the page's Details)."""
    raw = str(result)
    box = re.search(r"box (\S+) C outside (\S+) \.\. (\S+) C", raw)
    why = outside(tool, args, lab) if isinstance(args, dict) else None
    if box:
        why = f"the box is at {box[1]} °C, outside {box[2]} to {box[3]} °C, so manual cooler power was ended"
    elif why is None and tool in ("focus", "check_map") and "NoneType" in raw:       # the simulated lab without a map
        why = "there is no map yet. Measure a map first"
    why = why or next((text for part, text in REASONS if part in raw), "it did not work. The reason is in the Details")
    return f"{'No sensor data' if tool in ('get_status', 'get_temperature') else 'Not done'}: {why}."


def sentence(tool: str, args: dict, ok: bool, r, lab: str, fake: bool = False) -> str:
    """One tool result (clean()ed) in plain words. lab: "sim" / "real"."""
    if not ok:
        return failed_text(tool, args, r, lab)
    if not isinstance(r, dict):
        return f"Done: {tool.replace('_', ' ')}."
    mark, sim, get = FAKE if fake else "", " (simulated)" if lab == "sim" else "", r.get
    warning = warning_text(get("warning"))
    count = lambda key, what: f"{len(get(key) or [])} {what}, see the details."
    texts = {
        "get_temperature": lambda: f"{reading_text(r)}{sim}, target {num(get('target'), 2, ' °C')}, {room_text(r)}.",
        "get_status": lambda: f"{reading_text(r)}{sim}, target {num(get('target'), 2, ' °C')}, cooler duty "
                              f"{num(get('duty'), 0)} of 1023. {map_text(r, fake)}.",
        "get_log": lambda: count("lines", "lines of the lab log"),
        "wait": lambda: f"Waited {duration(args.get('seconds'))}.",
        "set_target": lambda: f"Box target set to {num(get('target'), unit=' °C')}.{warning}",
        "set_control": lambda: f"Box temperature control switched {'on' if get('control') else 'off'}.",
        "measure_map": lambda: f"Map measured{mark}: {num(get('n_iter'))} iterations, {duration(get('lab_time_s'))} lab time.",
        "check_map": lambda: f"Map checked{mark}: correlation {num(get('check'), 3)} (1 is a perfect map).",
        "focus": lambda: f"Focused on point {num(args.get('point'))}{mark}: {num(get('eta'), 1)} times brighter than the background.",
        "set_duty": lambda: ("Manual cooler power ended, the box's own control is back." if args.get("duty") == -1 else
                             f"Cooler power set to {num(args.get('duty'))} of 1023 for {duration(args.get('timeout_s', 10))}."),
        "start_hold": lambda: f"Hold started: {num(get('target'), unit=' °C')} for {duration(get('duration_s'))}.{warning}",
        "hold_status": lambda: hold_text(r) + ".",
        "stop_hold": lambda: ("The hold has already finished." if get("already_finished") else
                              "No hold was running." if not get("stopped") else
                              "Hold stopped, the box's own control is back." if get("cancelled") else
                              "Stop sent, but the end of manual cooler power is not confirmed. The box's own control takes "
                              "over after its timeout."),
        "list_runs": lambda: count("runs", "runs in the lab database"),
        "run_summary": lambda: f"Run {get('run')}: {num(get('new_maps'))} new maps, {num(get('map_checks'))} map checks, mean focus "
                               f"{num(get('mean_eta'), 1)} times the background, {duration(get('end_s'))} long.",
        "findings": lambda: count("findings", "findings"),
        "messages": lambda: count("messages", "messages"),
    }
    return texts.get(tool, lambda: f"Done: {tool.replace('_', ' ')}.")()


def banner(lab: str, fake: bool) -> str:
    """The header's label."""
    return "SIMULATED LAB" if lab == "sim" else "REAL BOX, FAKE SLM AND CAMERA" if fake else "REAL LAB"


def panel(lab: str, status: dict, age_s: float | None, cached: bool, info: dict, mode: str) -> list[dict]:
    """The side panel's groups [{"title", "rows": [{"label", "value", "warn"}]}] (the hold and the AI model have their own elements).
    status: Lab.read_status (or {"error"}), age_s: its age; cached: an action runs, so it is not the newest."""
    sim, fake = lab == "sim", info["optics_fake"]
    row = lambda label, value, warn=False: {"label": label, "value": value, "warn": warn}
    get, age_s = status.get, age_s or 0.0
    old, read_age = get("reading_error") is not None, get("reading_age_s")
    ago = f" ({duration((read_age or 0.0) + age_s)} ago)" if old or cached else ""
    mark, optics = " (simulated)" if sim else "", FAKE if fake else ""

    def box(value, digits, unit):
        """One box value: with its age unless it is live, "no sensor data" without a number."""
        return ("no sensor data", True) if not is_number(value) else (num(value, digits, unit) + ago, old)

    temperature = box(get("kalman"), 2, " °C")
    if old and read_age is not None:
        T = get("kalman")
        temperature = ("no answer from the box, " + (f"last reading {T:.2f} °C, {duration(read_age + age_s)} ago" if is_number(T)
                                                    else "no sensor data"), True)
    control = {True: "on", False: "off"}.get(get("control"), "not reported by the box")
    if get("manual"):
        control += ", manual cooler power"
    known = get("control") is not None or get("manual") is not None
    map_age = get("map_age_s")
    measured = lambda value, text: row(*text) if is_number(value) else row(text[0], "not measured yet")
    system = [row("Lab", "simulated" if sim else "real box" if fake else "real"),
              row(f"Lab time{mark}", duration(get("time_s")) if is_number(get("time_s")) else "unknown")]
    if not sim:
        system += [row("Box writes", "read-only", True) if info["box_read_only"] else row("Box writes", "allowed"),
                   row("SLM and camera", "fake", True) if fake else row("SLM and camera", "real")]
    system += [row("Approval", "off: actions run at once" if mode == "off" else "every action waits for Approve")]
    problem = get("error") or get("reading_error")
    if problem:
        system.append(row("Box error", str(problem), True))
    return [
        {"title": "Temperature", "rows": [row(f"Box temperature{mark}", *temperature),
                                          row(f"Target{mark}", *box(get("target"), 2, " °C")),
                                          row(f"Cooler duty{mark}", *box(get("duty"), 0, " of 1023")),
                                          row(f"Control{mark}", control + (ago if known else ""), old and known)]},
        {"title": "Map and focus", "rows": [
            measured(map_age, (f"Map age{optics}", duration(map_age if sim or map_age is None else map_age + age_s))),
            measured(get("last_check"), (f"Last map check{optics}", num(get("last_check"), 3))),
            measured(get("last_eta"), (f"Last focus{optics}", num(get("last_eta"), 1, " times the background")))]},
        {"title": "System", "rows": system}]


if __name__ == "__main__":
    from agents.core.safe_lab import target_vs_room

    for seconds, text in [(0, "0 s"), (59, "59 s"), (65.2, "1 min 5 s"), (130, "2 min 10 s"), (600, "10 min"), (7500, "2 h 5 min"),
                          (None, "an unknown time"), (float("nan"), "an unknown time")]:
        assert duration(seconds) == text, (seconds, duration(seconds))
    assert clean({"a": float("nan"), "b": [float("inf"), 1.5, True, None]}) == {"a": None, "b": [None, 1.5, True, None]}
    full = {"kalman": 19.97091002840363, "check": 0.9192967906913905, "last_eta": 45.58238012976137, "map_age_s": 41.6, "duty": 0,
            "control": True, "last_check": None, "share_within_0.03_C": 0.98765432, "slope": 0.000123456,
            "lines": ["t=41s get_temperature kalman 20.010 raw 20.000", 'result {"kalman": 20.0104415270236, "time_s": 41.4}',
                      "drift 0.123456789 C from 127.0.0.1"]}
    print(rounded(full))
    assert rounded(full) == {"kalman": 19.97, "check": 0.919, "last_eta": 45.6, "map_age_s": 42, "duty": 0, "control": True,
                             "last_check": None, "share_within_0.03_C": 0.988, "slope": 0.000123,
                             "lines": ["t=41s get_temperature kalman 20.01 raw 20.0", 'result {"kalman": 20.01, "time_s": 41}',
                                       "drift 0.123 C from 127.0.0.1"]}
    result = {"n_iter": 14, "lab_time_s": 65.0, "compute_time_s": 0.1}
    print(sentence("measure_map", {}, True, result, "sim"))
    assert sentence("measure_map", {}, True, result, "sim") == "Map measured: 14 iterations, 1 min 5 s lab time."
    for tool, r in [("measure_map", result), ("check_map", {"check": 0.9}), ("focus", {"eta": 40.0})]:
        assert FAKE in sentence(tool, {"point": 28}, True, r, "real", True) and FAKE in plan(tool, {"point": 28}, True)
    assert plan("start_hold", {"target": 20.0, "duration_s": 600}) == "Hold the box at 20 °C for 10 min"
    # Every text survives missing, null and wrongly typed values (an AI may send anything).
    tools = [*DOING, "get_temperature", "get_status", "get_log", "hold_status", "stop_hold", "list_runs", "run_summary",
             "findings", "messages", "something_new"]
    keys = ("T", "on", "point", "duty", "timeout_s", "target", "duration_s", "seconds", "kalman", "eta", "check", "lab_time_s")
    for tool in tools:
        for value in (None, "text", True, [1], 3):
            values = dict.fromkeys(keys, value)
            for text in (plan(tool, values), plan(tool, {}), sentence(tool, values, True, values, "real"),
                         sentence(tool, {}, True, {}, "sim"), sentence(tool, {}, False, "refused: why", "sim")):
                assert text and "{" not in text and "nan" not in text.lower(), (tool, text)
    empty = sentence("get_status", {}, True, {"kalman": 20.0, "target": 20.0, "duty": 0, "map_age_s": None, "last_check": None,
                                              "last_eta": None}, "sim")
    print(empty)
    assert empty.endswith("No map has been measured yet.") and not re.search(r"\b(none|null|unknown|eta)\b", empty.lower())
    for text, asks in [("Switch to the real lab", True), ("please use the real lab!", True), ("go to the simulated lab", True),
                       ("is this the real lab?", False), ("measure a map in the real lab", False), ("switch the control off", False)]:
        assert asks_switch(text) is asks, text
    assert not_switched("real", ["the box does not answer", "the SLM is lost"]) == "Can't use the real lab: the box does not answer; the SLM is lost."
    for raw, device in [("SLM Write_image (returned 0) failed: no SDK message", "SLM"), ("camera grab failed: OSError: gone", "camera"),
                        ("no camera frame: with the external trigger", "camera"), ("No module named 'alkusb3'", "camera")]:
        assert device in failed_text("measure_map", {}, raw, "real") and optics_lost(raw), raw
    assert optics_lost("no light on the camera: laser off") is None and lost_text("sim", {"error": "x"}, "y") == ""
    new, old, google = "gemini-3.8-flash", "gemini-3.5-flash-lite", ("Google", "free request limit")
    for problem, text in {
            "timeout": f"You can't use {new} right now: Google didn't answer in time. Still using {old}. Try again later.",
            "quota": f"You can't use {new} now: the free request limit is used up. Still using {old}.",
            "key": f"You can't use {new} with your API key. Still using {old}.",
            "model": f"You can't use {new} with your API key. Still using {old}.",
            **dict.fromkeys(("busy", "offline", "other"), f"{new} doesn't work right now. Still using {old}.")}.items():
        assert model_kept(problem, new, old, *google) == text, model_kept(problem, new, old, *google)
    assert ai_failed("timeout", new, *google) == (f"You can't use {new} right now: Google didn't answer in time. I used the simple "
                                                  "commands for this message. You can choose another model in the System panel.")
    assert "results so far" in ai_failed("quota", new, *google, partly=True)
    for state in ("waiting", "queued", "running"):
        assert "Proposal 3 " in already({"id": "3", "plan": plan("measure_map", {}), "state": state})
    wrong = "A transmission map has already been proposed. Please click the Approve button on the card."
    for answer in (wrong, "I proposed a new map.", "I have proposed to focus on point 28. Please approve it on the page.",
                   "Please press **Approve** on the card.", "The focus is waiting for your approval.", "Proposed: measure a map.",
                   "The map has been proposed but not run yet.", "I've proposed a map; it runs when you press Approve.",
                   "You approved the first map. A new map has already been proposed.", "Measuring a map needs your approval.",
                   "I am proposing a new map.", "A map is proposed. Use the \u201cApprove\u201d button."):
        assert claims_proposal(answer, "Measure a map"), answer
    for answer in ("No proposal is waiting for approval.", "Nothing has been proposed.", "The box is at 20 °C (simulated).",
                   "I proposed a map and you approved it.", "The map was proposed and rejected.", "I have not proposed a map.",
                   "Actions that change something are only proposed and run after you press Approve.",
                   "I can propose a map or a focus.", "No map has been measured yet."):
        assert not claims_proposal(answer, "What happened so far?"), answer
    for answer in ("Measuring a map needs approval. Press Approve on its card to run it.",
                   "The tool is proposed first, then you press the Approve button."):
        assert not claims_proposal(answer, "How does approval work?"), answer
    assert claims_proposal(wrong, "Is anything waiting for approval?")
    assert "No proposal is waiting" in proposals_now([])
    hold = [plan("start_hold", {"target": 19.5, "duration_s": 600})]
    right = "I proposed to hold the box at 19.5 °C for 10 min. " + USE_BUTTONS
    for answer in ("There is already a proposal to hold the box at 19.5 °C for 10 min waiting for approval.",
                   "The hold is already proposed. " + USE_BUTTONS, "An existing proposal for this hold is waiting."):
        assert new_not_old(answer, hold) == right, new_not_old(answer, hold)
    for answer in (right, "I proposed it. The box is already at 19.5 °C."):
        assert new_not_old(answer, hold) == answer
    # Refused actions: plain words, never the lab's text (that is in the page's Details).
    raw = "Error executing tool {0}: refused: permission: refused {0}({{'T': 40.0}}) for chatbot: {1}"
    for tool, args, why, text in [
            ("set_target", {"T": 40.0}, "target outside 15 .. 30 C", "Not done: 40 °C is outside the allowed range, 15 to 30 °C."),
            ("start_hold", {"target": 14, "duration_s": 600}, "target outside 15 .. 30 C",
             "Not done: 14 °C is outside the allowed range, 15 to 30 °C."),
            ("start_hold", {"target": 20, "duration_s": 10800}, "x", "Not done: 3 h is outside the allowed hold time, 10 s to 2 h."),
            ("start_hold", {"target": 20, "duration_s": 7201}, "x", "Not done: 7201 s is outside the allowed hold time, 10 s to 2 h."),
            ("wait", {"seconds": 900}, "x", "Not done: 15 min is outside the allowed waiting time, more than 0 s and up to 10 min."),
            ("set_duty", {"duty": 700, "timeout_s": 10}, "x", "Not done: cooler power 700 is outside the allowed range, 0 to 600."),
            ("set_duty", {"duty": -1, "timeout_s": 60}, "x",
             "Not done: 1 min is outside the allowed time for manual cooler power, 1 s to 30 s."),
            ("focus", {"point": 99}, "point outside the camera (0 .. 63)", "Not done: point 99 is outside the camera, points 0 to 63."),
            ("set_duty", {"duty": 100, "timeout_s": 10}, "box 31.24 C outside 15 .. 30 C: manual mode cancelled",
             "Not done: the box is at 31.24 °C, outside 15 to 30 °C, so manual cooler power was ended."),
            ("set_target", {"T": 20}, "set_target 20 refused: box is read-only (BOX_WRITE=1 not set in .env)",
             "Not done: the box is read-only, so nothing can be changed."),
            ("set_target", {"T": 20}, "something new in the code", "Not done: the lab refused it. The reason is in the Details."),
            ("set_target", {"T": 20}, "a hold is running, stop_hold first", "Not done: a hold is running. Stop the hold first.")]:
        said = sentence(tool, args, False, raw.format(tool, why), "sim")
        assert said == text, (said, text)
    for tool, args in [("set_target", {"T": 15}), ("set_target", {"T": 30.0}), ("start_hold", {"target": 20, "duration_s": 7200}),
                       ("set_duty", {"duty": -1, "timeout_s": 10}), ("focus", {"point": 63}), ("wait", {"seconds": 600}),
                       ("set_target", {"T": "warm"}), ("measure_map", {})]:
        assert outside(tool, args, "sim") is None and outside(tool, args, "real") is None, (tool, args)
    assert warning_text(target_vs_room(22, 20.8)) == (" Warning: the room is 20.8 °C and the box can only cool, so it may not "
                                                      "reach 22 °C."), "the warning's text in safe_lab.py has changed"
    end = {"running": False, "target": 19.5, "duration_s": 600.0, "elapsed_s": 600.0, "last_filtered": 19.514, "stopped_by": "completed"}
    print(hold_result(end, "sim"))
    assert hold_result(end, "sim") == "Hold finished: 19.5 °C for 10 min (simulated time). Final temperature 19.51 °C."
    assert "stopped after 5 min of 10 min" in hold_result({**end, "stopped_by": "stopped", "elapsed_s": 300}, "sim")
    assert "refused {" not in hold_text({**end, "stopped_by": "refused: refused {code}"})
    assert sentence("stop_hold", {}, True, {"stopped": False, "already_finished": True}, "sim") == "The hold has already finished."
    for answer, text in [("Hold for 600 s.", "Hold for 10 min."), ("A 600-second hold", "A 10 min hold"), ("10 min (600 s)", "10 min"),
                         ("It took 41 s, 73 seconds in all.", "It took 41 s, 1 min 13 s in all."), ("1,200 s", "20 min"),
                         ("between 60 and 120 s", "between 60 and 120 s"), ("19.5 °C, 45.6 times", "19.5 °C, 45.6 times")]:
        assert in_minutes(answer) == text, (in_minutes(answer), text)
    old = sentence("get_temperature", {}, True, {"kalman": 20.25, "target": 20.0, "room": None, "reading_old": True,
                                                 "reading_age_s": 130.0}, "real")
    print(old)
    assert old.startswith("No answer from the box, last reading 20.25 °C, 2 min 10 s ago")
    both = {"kalman": 20.25, "target": 20.0, "room": 21.3, "room_sensor": "probe", "room_internal": 23.8, "room_probe": 21.3}
    for change, text in [({}, "room 21.3 °C (internal 23.8 °C)."),
                         ({"room": 23.8, "room_sensor": "internal"}, "room 23.8 °C (probe 21.3 °C)."),
                         ({"room": None, "room_probe": None}, "room temperature unknown (internal 23.8 °C).")]:
        said = sentence("get_temperature", {}, True, {**both, **change}, "real")
        assert said.endswith(text), (said, text)
    print(said)
    print("wording.py self-test passed")
