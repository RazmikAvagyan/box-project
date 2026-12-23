"""
server.py - a local chat page to talk to the lab: chat on the left, the lab status on the right.

No lab logic of its own: the lab tools are the MCP server's (mcp_server.server.build) over one SafeLab, so every
permission, hard limit, hold rule and lab-database note is the same as for an MCP client. Changing tools (CHATBOT
approval_tools) are only proposed: they run after Approve on the page. The MCP server's human review (agents.core.human,
mode "suggest") asks this page's approver, which says yes only for the one tool being approved, so nothing changing
runs without the button. Read tools (status, temperature, log, hold_status, stop_hold, runs) run at once.
Lab: always starts with "sim" (agents.core.lab_api.warm_lab; human mode CHATBOT sim_human_mode). Only the page's switch
changes it to "real" (real_lab.lab.RealLab; always "suggest"), after a read-only check (chatbot/labs.py) and a question;
no chat message and no AI can. A switch makes a completely new lab session (lab, MCP server, worker thread, status), so
no map, focus or temperature moves between the labs; waiting proposals are cancelled, and a proposal runs only in the
session it was made in. No switch while an answer is made or an action or a hold runs. The chatbot has no laser control.
A lost device is said on the page; the real lab never falls back to simulated values.
AI: CHATBOT provider / model (or the menu's choice) with the key from .env; per user message the model answers or calls one tool at a time
(at most max_tool_calls), seeing each result. A timeout, 503 or 504 is tried once more. No key or a failed call: keyword
commands (status, map, check, focus [point], hold <T> [time], stop, and the page's example sentences); the page says why in
one sentence, the raw error (without keys) is only in its Details. One chat message at a time (a second one: 409).
Text never approves: a message of only "approve", "yes", "ok", "reject" or "no" is answered without the AI. The same tool
with the same arguments is not proposed again while a proposal for it waits, is queued or runs.
Model menu (chatbot/models.py): the models that the keys in .env can use; a new choice is tested with one short call and
used from the next message, not while an answer is made; it is not saved. If the test fails, the old model stays and the
chat says why (that line is for the page only, the model does not see it). It changes only who writes the answers.
Limits: a value outside a fixed limit (wording.outside) is refused at once, without a proposal; the lab still checks every
action itself. Refused actions are said in plain words, the lab's own text is only in the page's Details and the log.
Holds: a started hold's card is completed when the hold ends (_finish_hold), in the simulated lab after a moment.
Numbers: the model and the page get rounded ones (wording.rounded), the action log and the database the full values.
The prompt's section "Proposals now" says what is waiting. An answer that speaks of a proposal although there is none
is not shown: the model is corrected once, then the keywords answer.
Threads: every lab call runs in one worker thread (Worker), one at a time in the order asked, so the web server never
waits for the lab and the SLM and camera are always used from the same thread. Only stop_hold passes the queue: it runs
at once beside it (its note is written later), and a hold that was asked for before a stop never starts after it.
Safety: binds to CHATBOT host (127.0.0.1); requests from other client addresses or with another Host header are
refused (403), and every /api/ call needs this process's page token (a custom header: other web pages cannot send it).
Status panel: read-only (SafeLab.read_status and the MCP server's hold_info): no tool note, no lab-log line, no missed
box read counted. While an action runs it is answered at once with the last status, its age and "busy: <action>".
Texts (plain sentences, the panel's rows): chatbot/wording.py.
Log: CHATBOT log_dir/actions.jsonl, one line (with the active model) per tool call, proposal, approval, rejection and AI answer that was
not shown (no keys).

python -m chatbot.server           the page (http://127.0.0.1:<port>), in the simulated lab
python -m chatbot.server --test    self-test: SimLab, the real lab on a stand-in box (127.0.0.1), a scripted model
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import re
import secrets
import threading
import time
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from mcp.server.mcpserver.exceptions import ToolError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from agents.core.human import Human
from agents.core.safe_lab import SafeLab
from agents.core.state import LabState
from chatbot import wording
from chatbot.labs import Labs
from chatbot.models import PROVIDERS, TEST_PROMPT, Models
from chatbot.wording import clean, rounded
from config import AI_BRAIN, CONTROLLER, DEVICE_LOCK, MCP, REAL_BOX, STATE
from config import CHATBOT as SETTINGS
from env import load_env
from mcp_server.server import ROOT, build
from real_lab import device_lock

PAGE = Path(__file__).with_name("page.html")
KEYWORD_HELP = ("keyword commands: status | map | check | focus [point] | hold <target °C> [seconds] | stop")


def ai_problem(error: Exception) -> str:
    """The kind of a failed model call, a key of wording.AI_PROBLEMS: from the HTTP code and the exception types of the
    error and its causes (the providers wrap them differently)."""
    chain = []
    while error is not None and error not in chain:
        chain.append(error)
        error = error.__cause__ or error.__context__
    text, names = " ".join(map(str, chain)).lower(), [t.__name__ for e in chain for t in type(e).__mro__]
    codes = [c for e in chain for c in (getattr(e, "code", None), getattr(e, "status_code", None)) if isinstance(c, int)]
    code = codes[0] if codes else int((re.search(r"\b([45]\d\d) [a-z]+_?[a-z]", text) or [0, 0])[1])
    if code == 429:
        return "quota"
    if code in (401, 403) or code == 400 and re.search(r"api[ _]key", text):
        return "key"
    if code == 404:
        return "model"
    if code == 503:
        return "busy"
    if code == 504 or not code and any("Timeout" in n or n == "DeadlineExceeded" for n in names):
        return "timeout"
    if not code and {"ConnectionError", "gaierror", "NetworkError", "APIConnectionError"} & set(names):
        return "offline"
    return "other"


def raw_error(error: Exception, keys=()) -> str:
    """The error text for the closed Details and the log, without any API key (keys: those in use)."""
    text = f"{type(error).__name__}: {error}"
    for key in (*keys, *(os.environ.get(name) for name in AI_BRAIN["key_env"].values())):
        if key:
            text = text.replace(key, "[key removed]")
    text = re.sub(r"AIza[\w-]+|\bAQ\.[\w-]+|\bsk-[\w*-]+|(?i:(?<=[?&]key=)|(?<=bearer ))[^\s&'\"]+", "[key removed]", text)
    return short(text, SETTINGS["error_chars"])


def human_mode(lab: str) -> str:
    """The human mode of the lab: the real box always "suggest"."""
    return "suggest" if lab == "real" else SETTINGS["sim_human_mode"]


def short(value, n: int = SETTINGS["log_result_chars"]) -> str:
    """value as JSON text, cut to n characters."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= n else text[:n] + "..."


def plain(message: str) -> str:
    """message in lower case, single spaces, without punctuation at its start and end (19.5 inside stays)."""
    return " ".join(message.lower().replace("\u2019", "'").split()).strip(" .,;:!?'\"`()[]*-\u2013\u2014\u2026\u201c\u201d\u2018")


def is_decision(message: str) -> bool:
    """Only words like "approve", "yes", "ok", "reject", "no": text never decides a proposal."""
    words = re.findall(r"\w+", plain(message))
    return bool(words) and set(words) <= {"approve", "yes", "ok", "okay", "reject", "no"}


def keyword_calls(message: str) -> list[tuple[str, dict]]:
    """The tool calls of a keyword command, which must be the whole message: status, map, check [the map], stop [the hold],
    focus [on / at] [point] [n], hold <T> [°C] [for] [time, s without a unit], "what is the status", "measure a map", each
    also with "please" or "again"; [] if it is none of them."""
    text = re.sub(r"^please |(?: again| please)+$", "", plain(message))
    if re.fullmatch(r"stop(?: (?:the )?hold)?(?: now)?", text):
        return [("stop_hold", {})]
    if re.fullmatch(r"(?:what(?: is|'s) )?(?:the )?status", text):
        return [("get_status", {}), ("hold_status", {})]
    if re.fullmatch(r"(?:measure )?(?:a |the )?(?:new )?map", text):
        return [("measure_map", {})]
    if re.fullmatch(r"check(?: (?:the )?map)?", text):
        return [("check_map", {})]
    m = re.fullmatch(r"focus(?:\s+(?:on|at))?(?:\s+point)?(?:\s+(\d+))?", text)
    if m:
        return [("focus", {"point": int(m[1]) if m[1] else SETTINGS["keyword_focus_point"]})]
    m = re.fullmatch(r"hold\s+(\d+(?:\.\d+)?)\s*(?:°?\s*c)?(?:\s+(?:for\s+)?(\d+(?:\.\d+)?)\s*"
                     r"(s|secs?|seconds?|min|mins|minutes?|h|hours?)?)?", text)
    if m:
        seconds = float(m[2]) * {"m": 60, "h": 3600}.get((m[3] or "s")[0], 1) if m[2] else SETTINGS["keyword_hold_s"]
        return [("start_hold", {"target": float(m[1]), "duration_s": seconds})]
    return []


class Worker:
    """The one thread of all lab calls: jobs run one at a time, in the order given."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="lab-worker")
        self._actions, self._lock, self.closing = [], threading.Lock(), False

    def submit(self, run, action: str | None = None) -> Future:
        """Queue run(); action: what the page shows while the job waits or runs (None: a short quiet job)."""
        job = [action]

        def body():
            try:
                if self.closing:
                    raise RuntimeError("the chatbot is stopping, nothing was run")
                return run()
            finally:
                if action:
                    with self._lock:
                        self._actions = [a for a in self._actions if a is not job]
        with self._lock:                       # the list in the queue's order
            future = self._pool.submit(body)
            if action:
                self._actions.append(job)
        return future

    @property
    def busy(self) -> str | None:
        """The action that runs now (None: idle)."""
        with self._lock:
            return self._actions[0][0] if self._actions else None

    def close(self, last=None) -> BaseException | None:
        """Drop the queued jobs, wait for the running one, then run last() in the same thread; its error, if any."""
        self.closing = True
        end = None if last is None else self._pool.submit(last)
        self._pool.shutdown(wait=True)
        return end and end.exception()


class Chatbot:
    """The chat over the MCP tools of one SafeLab: turns, proposals, approvals, the action log."""

    def __init__(self, door: SafeLab, state: LabState, lab: str, model, mode: str, log_dir: str | Path,
                 hold_dir: str | Path = ROOT / CONTROLLER["out_dir"], close_lab=None, models: Models | None = None, labs: Labs | None = None):
        """lab: "sim" / "real" (shown on the page); model: the default model as a function or a scripted
        stand-in (None = keywords); models: the menu (None: without keys);
        mode: the human mode ("suggest" or "off"); close_lab: called in the worker thread at the end (SLM, camera);
        labs: makes the labs of the page's switch (None: no switch)."""
        self.state, self.model, self.labs, self.hold_dir = state, model, labs, hold_dir
        self.models = models or Models({})
        self.using = self.models.default if model else None      # (provider, name) of the active model
        self.proposals, self.history = {}, []
        self._stops = 0                             # stop_hold calls so far: a hold asked for before one never starts
        self._lock, self._turn = threading.Lock(), threading.Lock()
        self._switching, self.session = False, 0
        self._enter(door, lab, mode, close_lab)
        self._ids = itertools.count(1)
        self.log_path = Path(log_dir) / "actions.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _enter(self, door: SafeLab, lab: str, mode: str, close_lab) -> None:
        """A new lab session: everything that belongs to one lab is new, so nothing of the lab before is left."""
        human = Human(mode, approver=self._approver)
        server, info = build(door, self.state, human, hold_dir=self.hold_dir), door.info()
        with self._lock:
            self.door, self.lab, self.mode, self.human, self.server, self.info = door, lab, mode, human, server, info
            self.worker, self.close_lab = Worker(), close_lab
            self._tools = None
            self._approving = None                  # the tool being approved; only the worker thread touches it
            self._hold_card = None                  # the proposal whose hold has started and not ended yet
            self._snapshot, self._refreshing = None, None      # (status, monotonic time), the refresh that runs now
            self._optics_lost = None                # why the last map, check or focus failed, if a device was lost
            self._chat_start = len(self.history)    # the model sees only this session's chat (its temperatures and maps)
            self.session += 1

    def _busy_reason(self) -> str | None:
        """Why the lab can't be switched now."""
        if self.server.hold_info()["running"]:
            return "a hold is running. Stop the hold first"
        if self.worker.busy or any(p["state"] in ("queued", "running") for p in self.active):
            return f"an action is running ({self.worker.busy or 'queued'}). Wait until it has finished"
        return None

    def _not_switched(self, lab: str, reasons: list[str], raw: str = "") -> tuple[dict, int]:
        """The lab stays: the answer for the page, a line in the chat and in the log."""
        text = wording.not_switched(lab, reasons)
        self.log("(lab switch)", "", {"lab": lab}, "lab not switched", raw or text, "page")
        self.history.append({"role": "assistant", "text": text, "error": raw, "page_only": True})
        return {"changed": False, "text": text, "error": raw}, 200

    async def switch(self, lab: str, confirmed: bool) -> tuple[dict, int]:
        """The page's lab switch (no tool and no chat message leads here). To the real lab: the read-only check, then
        "ask" for the page's question; with confirmed the check runs again and the lab is switched. (answer for the page
        {"changed", "text", "error": raw} or {"changed", "ask", "note"}, HTTP code)."""
        if lab not in ("sim", "real") or self.labs is None:
            return {"error": "There is no such lab here."}, 404
        if not self._turn.acquire(blocking=False):
            return {"error": wording.STILL_ANSWERING}, 409
        try:
            if lab == self.lab:
                return {"changed": True, "text": f"{wording.lab_name(lab)} is already active."}, 200
            why = self._busy_reason()
            if why:
                return self._not_switched(lab, [why])
            if lab == "real":
                try:
                    missing = await run_in_threadpool(self.labs.problems)
                except Exception as error:
                    return self._not_switched(lab, ["the check did not work. The reason is in the Details"], raw_error(error))
                if missing:
                    return self._not_switched(lab, missing)
                if not confirmed:
                    note = wording.READ_ONLY_NOTE if REAL_BOX["read_only"] else ""
                    ask = wording.ASK_REAL + ("" if DEVICE_LOCK["other_programs"] else wording.CLOSE_OTHERS)
                    return {"changed": False, "ask": ask, "note": note}, 200
            self._switching = True                  # from here no proposal can be approved
            why = self._busy_reason()               # one may have been approved during the check
            if why:
                return self._not_switched(lab, [why])
            try:
                raw = await run_in_threadpool(self.labs.make, lab)
                door = SafeLab(raw, "chatbot", MCP["role"])
            except device_lock.DevicesInUse as error:      # another program was faster
                return self._not_switched(lab, [str(error)])
            except Exception as error:
                return self._not_switched(lab, ["it could not be started. The reason is in the Details"], raw_error(error))
            self._finish_hold()
            waiting = self.pending
            for p in waiting:
                p.update(state="cancelled", text=wording.CANCELLED)
                self.log(p["message"], p["tool"], p["args"], "cancelled, lab switched", None, p["by"], p["model"])
            old_server, old_worker, old_close = self.server, self.worker, self.close_lab
            self._enter(door, lab, human_mode(lab), getattr(raw, "close", None))
            text = wording.switched(lab, len(waiting))
            self.log("(lab switch)", "", {"lab": lab}, "lab switched", None, "page")
            self.history.append({"role": "assistant", "text": text, "page_only": True})
            old_server.shutdown_hold()
            error = await run_in_threadpool(old_worker.close, old_close)      # the real SLM and camera are released
            if error:
                self.log("(lab switch)", "", {"lab": lab}, "closing the lab before failed", raw_error(error), "page")
                problem = "The SLM or camera of the real lab could not be closed properly."
                self.history.append({"role": "assistant", "text": problem, "error": raw_error(error), "page_only": True})
                return {"changed": True, "text": f"{text} {problem}", "error": raw_error(error)}, 200
            return {"changed": True, "text": text}, 200
        finally:
            self._switching = False
            self._turn.release()

    @property
    def pending(self) -> list[dict]:
        """The proposals that wait for Approve or Reject."""
        return [p for p in self.proposals.values() if p["state"] == "waiting"]

    @property
    def active(self) -> list[dict]:
        """The proposals that are not finished: waiting, queued or running."""
        return [p for p in list(self.proposals.values()) if p["state"] in ("waiting", "queued", "running")]

    def _approver(self, proposal: dict) -> bool:
        """The MCP server's human review (worker thread): yes once, only for the tool whose Approve is being run."""
        ok, self._approving = proposal["action"] == self._approving, None
        return ok

    @property
    def model_name(self) -> str:
        """The active model's name."""
        return self.using[1] if self.using else wording.NO_MODEL

    def log(self, message: str, tool: str, args: dict, decision: str, result=None, by: str = "ai", model: str = "") -> None:
        """One line of the action log. by: who asked for it ("ai", "keywords", "page"); model: the active model then."""
        line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "lab": self.lab, "message": message, "tool": tool,
                "args": args, "model": model or self.model_name, "by": by, "decision": decision, "result": None if result is None else short(result)}
        with self._lock, self.log_path.open("a") as f:
            f.write(json.dumps(line) + "\n")

    async def tools(self) -> dict:
        """name -> MCP tool (name, description, input_schema)."""
        if self._tools is None:
            self._tools = {t.name: t for t in await self.server.list_tools()}
        return self._tools

    def needs_approval(self, name: str) -> bool:
        """Does this tool wait for Approve?"""
        return self.mode != "off" and name in SETTINGS["approval_tools"]

    async def full_args(self, name: str, given: dict) -> dict:
        """The arguments as the tool gets them: with its defaults, "28" as 28, without unknown names."""
        properties = (await self.tools())[name].input_schema.get("properties", {})
        values = {k: given.get(k, p.get("default")) for k, p in properties.items()}
        for k, v in values.items():
            if isinstance(v, str) and properties[k].get("type") != "string":
                try:
                    values[k] = json.loads(v)
                except ValueError:
                    pass
        return values

    async def same_proposal(self, name: str, args: dict) -> dict | None:
        """The proposal for the same tool and arguments that still waits, is queued or runs."""
        wanted = await self.full_args(name, args)
        same = [p for p in self.active if p["tool"] == name and await self.full_args(name, p["args"]) == wanted]
        # A hold approved before a stop never starts, so it does not stand in the way of a new one.
        return next((p for p in same if not (name == "start_hold" and p.get("stops", self._stops) != self._stops)), None)

    def sentence(self, name: str, args: dict, ok: bool, value) -> str:
        """A tool result in plain words."""
        return wording.sentence(name, args, ok, value, self.lab, self.info["optics_fake"])

    def _call(self, name: str, args: dict, stops: int) -> tuple[bool, object]:
        """One MCP tool call, in the worker thread: (ok, result dict or error text). stops: self._stops when it was
        asked for."""
        late = "refused: stop_hold came after this hold was asked for, the hold does not run"
        if name == "start_hold" and stops != self._stops:
            return False, late
        try:
            result = asyncio.run(self.server.call_tool(name, args))
        except ToolError as error:
            return False, str(error)
        except Exception as error:                  # unknown tool, bad arguments
            return False, f"{type(error).__name__}: {error}"
        if name == "start_hold" and stops != self._stops:      # the stop came while the hold was starting
            self.server.stop_hold_now()
            return False, late
        if result.structured_content is not None:
            return not result.is_error, clean(result.structured_content)
        text = result.content[0].text if result.content else ""
        try:
            return not result.is_error, clean(json.loads(text))
        except ValueError:
            return not result.is_error, text

    def stop_hold(self) -> tuple[bool, object]:
        """stop_hold beside the queue (any thread but the web server's: it waits for the hold's end)."""
        self._stops += 1
        server, worker = self.server, self.worker
        result = clean(server.stop_hold_now())
        if not result["stopped"] and server.hold_info().get("stopped_by") == "completed":
            result["already_finished"] = True
        try:
            worker.submit(lambda: server.tool_note("stop_hold", {}, f"result {json.dumps(result)}"))
        except RuntimeError:                        # this lab was just switched off: only the note is lost
            pass
        return True, result

    async def call(self, name: str, args: dict) -> tuple[bool, object]:
        """One tool call in the worker thread (stop_hold: at once): (ok, result dict or error text)."""
        if name == "stop_hold":
            return await run_in_threadpool(self.stop_hold)
        stops = self._stops
        try:
            # shield: a closed page must not cancel a lab call
            return await asyncio.shield(asyncio.wrap_future(
                self.worker.submit(lambda: self._call(name, args, stops), wording.doing(name))))
        except RuntimeError as error:               # the chatbot is stopping
            return False, str(error)

    async def use(self, message: str, name: str, args: dict, by: str = "ai", steps=()) -> dict:
        """A tool the model or a keyword (by) asked for: run it (read tools) or make a proposal. steps: what this message
        already did; the same call again in one message is no second proposal and no "already"."""
        if name not in await self.tools() or not isinstance(args, dict):
            why = f"unknown tool {name!r}" if name not in await self.tools() else "the arguments must be a JSON object"
            return {"tool": name, "args": args, "ok": False, "result": why, "text": self.sentence(name, args, False, why)}
        if self.needs_approval(name):
            full = await self.full_args(name, args)
            if wording.outside(name, full, self.lab):
                raw = f"no proposal: {name}({full}) is outside the limits of config.py (LAB_LIMITS, MCP) or the camera"
                self.log(message, name, args, "outside the limits", raw, by)
                return {"tool": name, "args": args, "ok": False, "result": raw, "said": True,
                        "text": self.sentence(name, full, False, raw)}
            for p in [s["proposal"] for s in steps if "proposal" in s and s["tool"] == name]:
                if await self.full_args(name, p["args"]) == full:
                    self.log(message, name, args, "repeated call", f"proposal {p['id']}, made for this message", by)
                    return {"tool": name, "args": args, "ok": None, "text": f"Proposed: {p['plan']}.",
                            "result": f"proposal {p['id']} was made just now for this message: say that you proposed it"}
            same = await self.same_proposal(name, args)
            if same:
                self.log(message, name, args, "already proposed", f"proposal {same['id']}, {same['state']}", by)
                text = wording.already(same)
                return {"tool": name, "args": args, "ok": None, "same_as": same["id"], "text": text, "result": text}
            pid, plan = str(next(self._ids)), wording.plan(name, args, self.info["optics_fake"])
            self.proposals[pid] = {"id": pid, "tool": name, "args": args, "message": message,
                                   "time": time.strftime("%H:%M:%S"), "plan": plan, "state": "waiting", "text": "",
                                   "session": self.session, "lab": wording.lab_name(self.lab, self.info["optics_fake"]),
                                   "result": None, "model": self.model_name, "by": by}
            self.log(message, name, args, "proposed", by=by)
            # The proposal itself, not a copy: the chat history then always holds its present state.
            return {"tool": name, "args": args, "ok": None, "proposal": self.proposals[pid], "text": f"Proposed: {plan}.",
                    "result": f"new proposal {pid} made, it waits for Approve on the page: say that you proposed it"}
        ok, value = await self.call(name, args)
        self.log(message, name, args, "run" if ok else "failed", value, by)
        value = rounded(value)
        return {"tool": name, "args": args, "ok": ok, "result": value, "text": self.sentence(name, args, ok, value),
                "said": name == "stop_hold" and ok and "already_finished" in value}

    def _run_proposal(self, p: dict, stops: int) -> None:
        """An approved proposal, in the worker thread."""
        if p["session"] != self.session:            # never in another lab than its own
            p.update(state="cancelled", text=wording.CANCELLED)
            return
        self._finish_hold()                         # the card of the hold before
        p["state"], self._approving = "running", p["tool"]
        try:
            ok, value = self._call(p["tool"], p["args"], stops)
        finally:
            self._approving = None
        if self.lab == "real" and p["tool"] in wording.OPTICS_TOOLS:
            self._optics_lost = None if ok else wording.optics_lost(str(value))
        self.log(p["message"], p["tool"], p["args"], "approved" if ok else "approved, failed", value, p["by"], p["model"])
        value = rounded(value)
        text = self.sentence(p["tool"], p["args"], ok, value)
        self.history.append({"role": "lab", "decision": p["id"], "text": f"approved: {p['tool']}({p['args']}) -> {text}"})
        p.update(text=text, result=value, state="done" if ok else "failed")
        if ok and p["tool"] == "start_hold":
            self._hold_card = p

    def _finish_hold(self) -> None:
        """Complete the card of a started hold once the hold has ended (any thread)."""
        info = self.server.hold_info()
        if self._hold_card is None or info["running"]:
            return
        with self._lock:
            p, self._hold_card = self._hold_card, None
        if p:
            end = rounded(clean(info))
            text = wording.hold_result(end, self.lab, p["result"].get("warning"))
            p.update(text=text, result={**p["result"], "end": end})
            self.history.append({"role": "lab", "decision": p["id"], "text": text})

    def decide(self, pid: str, approve: bool) -> dict | None:
        """Approve (queue it for the worker thread; the state goes queued, running, done / failed) or reject a proposal,
        once: a second decision gets an "error". None if there is no such proposal."""
        p = self.proposals.get(pid)
        if p is None:
            return None
        if self._switching:
            return {"id": pid, "state": p["state"], "error": wording.SWITCHING}
        with self._lock:
            if p["state"] == "waiting" and p["session"] != self.session:
                p.update(state="cancelled", text=wording.CANCELLED)
            if p["state"] != "waiting":
                return {"id": pid, "state": p["state"], "error": f"proposal {pid} was already decided ({p['state']})"}
            p["state"] = "queued" if approve else "rejected"
        if approve:
            stops = p["stops"] = self._stops
            self.worker.submit(lambda: self._run_proposal(p, stops), wording.doing(p["tool"]))
        else:
            p["text"] = "Rejected, nothing was run."
            self.log(p["message"], p["tool"], p["args"], "rejected", None, p["by"], p["model"])
            self.history.append({"role": "lab", "decision": pid,
                                 "text": f"rejected: {p['tool']}({p['args']}), nothing was run"})
        return {"id": pid, "approved": approve, "state": "queued" if approve else "rejected"}

    async def stop_button(self) -> dict:
        """The page's Stop hold button: at once, no approval, no AI."""
        ok, value = await self.call("stop_hold", {})
        self.log("(Stop hold button)", "stop_hold", {}, "run", value, "page")
        text = self.sentence("stop_hold", {}, ok, value)
        self.history.append({"role": "lab", "text": f"Stop hold button: {text}"})
        return {"result": value, "text": text}

    def lab_text(self) -> str:
        """What is real, for the model."""
        if self.lab == "sim":
            return ("Lab: the simulated lab. Every value is computed by a simulation, no sensor is read; simulated time "
                    "moves only when an action runs. Say \"simulated\" when you give a temperature.")
        text = ("Lab: the REAL box, SLM and camera. Nothing here is simulated. The lab database also holds past and simulated "
                "runs: never give their values as the present state of this lab.")
        if self.info["optics_fake"]:
            text += (" But the SLM and the camera are FAKE on this computer: map, check and focus results do not come from "
                     "the real sample. Write \"(fake optics)\" with each of them.")
        if self.info["box_read_only"]:
            text += " The box is read-only now: target, control, cooler power and holds will be refused."
        return text + (" If a result has reading_old true, the box did not answer: say that the value is old and its age, "
                       "never give it as the present temperature.")

    async def prompt(self, message: str, recent: list[dict], steps: list[dict], final: bool,
                     corrected: bool = False) -> str:
        """The model's text: instructions, tools, lab, recent chat (before this message), the proposals now, this message
        and this turn's tool results; corrected: its last answer spoke of a proposal that does not exist."""
        lines = [SETTINGS["system_prompt"], "", "Tools:"]
        for t in (await self.tools()).values():
            params = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in t.input_schema.get("properties", {}).items())
            lines.append(f"- {t.name}({params}) [{'needs approval' if self.needs_approval(t.name) else 'runs at once'}]: "
                         f"{' '.join((t.description or '').split())}")
        lines += ["", self.lab_text(), "", "Recent chat:"]
        lines += [f"{m['role']}: {m['text']}" for m in recent]
        new = [s["proposal"]["id"] for s in steps if "proposal" in s]
        lines += ["", wording.proposals_now(self.active, new), "", f"user: {message}"]
        # A result with its plain sentence; a refused or failed tool only with the sentence.
        lines += [f"tool {s['tool']}({json.dumps(s['args'])}) -> "
                  + (s["text"] if s["ok"] is False else short(s["result"]) + (f" In words: {s['text']}" if s["ok"] else ""))
                  for s in steps]
        lines += ["", 'Answer with JSON {"answer": text, "tool": "", "args_json": "{}"} for a reply, or {"answer": "", '
                  '"tool": name, "args_json": "<arguments as a JSON object>"} for one tool call. The answer text itself is '
                  'plain sentences with units, never JSON.']
        if final:
            lines.append(f"The tool limit ({SETTINGS['max_tool_calls']}) is reached: reply now from the results, no tool.")
        if corrected:
            lines.append(wording.CORRECTION)
        return "\n".join(lines)

    def _answer(self, answer: str, steps: list[dict], source: str, notice: str = "", error: str = "") -> dict:
        """One answer for the page, also kept in the history. notice: a small line above it; error: the raw AI error, for
        the closed Details."""
        entry = {"answer": answer, "tools": steps, "source": source, "notice": notice, "error": error}
        self.history.append({"role": "assistant", "text": answer, "tools": steps, "notice": notice, "error": error})
        return entry

    async def keywords(self, message: str, notice: str, error: str = "") -> dict:
        """The keyword commands (no AI); notice: why."""
        steps = [await self.use(message, name, args, "keywords") for name, args in keyword_calls(message)]
        return self._answer("\n".join(s["text"] for s in steps) or KEYWORD_HELP, steps, "keywords", notice, error)

    async def _without_ai(self, message: str, steps: list[dict]) -> dict:
        """The model spoke twice of a proposal that does not exist: the keyword commands, else say that nothing was
        proposed. steps: what already ran for this message."""
        done = [(s["tool"], s["args"]) for s in steps]
        new = [await self.use(message, name, args, "keywords") for name, args in keyword_calls(message)
               if (name, args) not in done]
        texts = [s["text"] for s in steps + new] + ([] if new or any(s["ok"] is False for s in steps) else [wording.NOTHING_PROPOSED])
        return self._answer("\n".join(texts), steps + new, "keywords", wording.WRONG_CLAIM)

    async def _ask(self, text: str) -> dict:
        """One model answer; after a timeout, 503 or 504 the call is tried once more."""
        try:
            return await run_in_threadpool(self.model, text)
        except Exception as error:
            if ai_problem(error) not in ("timeout", "busy"):
                raise
        await asyncio.sleep(SETTINGS["retry_wait_s"])
        return await run_in_threadpool(self.model, text)

    async def choose(self, provider: str, name: str) -> tuple[dict, int]:
        """The page's model menu: use this model from the next message on, if one short test call works; else the old one
        stays and the chat says why. (answer for the page {"changed", "text", "error": raw}, HTTP code). Not while an answer is made (and no message meanwhile)."""
        if not self._turn.acquire(blocking=False):
            return {"error": wording.MODEL_BUSY}, 409
        try:
            if (provider, name) == self.using:
                return {"changed": True, "text": f"{name} is already active."}, 200
            if self.models.find(provider, name) is None:
                return {"error": "This model is not in the menu."}, 404
            try:
                model = self.models.function(provider, name)
                await run_in_threadpool(model, TEST_PROMPT)
            except Exception as error:
                raw, company = raw_error(error, self.models.keys.values()), PROVIDERS[provider]
                self.log("(model menu)", "", {"model": name}, "model not changed", raw, "page")
                text = wording.model_kept(ai_problem(error), name, self.model_name, company.company, company.limit)
                self.history.append({"role": "assistant", "text": text, "error": raw, "page_only": True})
                return {"changed": False, "text": text, "error": raw}, 200
            self.model, self.using = model, (provider, name)
            self.log("(model menu)", "", {"model": name}, "model changed", None, "page")
            return {"changed": True, "text": f"{name} is active from the next message on."}, 200
        finally:
            self._turn.release()

    async def turn(self, message: str) -> dict | None:
        """One user message; None if another one is still being answered."""
        if not self._turn.acquire(blocking=False):
            return None
        try:
            return await self._answer_message(message)
        finally:
            self._turn.release()

    async def _answer_message(self, message: str) -> dict:
        """The model answers or calls tools (at most max_tool_calls), else the keywords."""
        self._finish_hold()
        # The chat before this message, kept for the whole turn: an approval meanwhile adds its line to the history.
        recent = [m for m in self.history[self._chat_start:] if not m.get("page_only")][-SETTINGS["history_messages"]:]
        self.history.append({"role": "user", "text": message})
        if is_decision(message):
            return self._answer(wording.USE_BUTTONS if self.pending else wording.NONE_WAITING, [], "page")
        if wording.asks_switch(message):
            return self._answer(wording.USE_SWITCH, [], "page")
        if self.model is None:
            return await self.keywords(message, "No API key; keyword mode")
        steps, limit, corrected = [], SETTINGS["max_tool_calls"], False
        while True:
            try:
                step = await self._ask(await self.prompt(message, recent, steps, len(steps) >= limit, corrected))
            except Exception as error:
                company, raw = PROVIDERS[self.using[0]], raw_error(error, self.models.keys.values())
                notice = wording.ai_failed(ai_problem(error), self.model_name, company.company, company.limit, bool(steps))
                if not steps:
                    return await self.keywords(message, notice, raw)
                return self._answer("\n".join(dict.fromkeys(s["text"] for s in steps)), steps, "ai", notice, raw)
            said = step.get("answer") or ""
            wrong = (wording.claims_proposal(said, message) and not self.active
                     and not any("proposal" in s or "same_as" in s for s in steps)
                     and not (steps and all(s.get("said") for s in steps)))
            if wrong and not step.get("tool"):
                self.log(message, "", {}, "answer not shown", said)
                if corrected:
                    return await self._without_ai(message, steps)
                corrected = True
                continue
            if not step.get("tool"):
                answer = said or "(no answer)"
                break
            if len(steps) >= limit:
                answer = ("" if wrong else said) + f" (limit of {limit} tool calls reached: {step['tool']} not run)"
                break
            steps.append(await self.use(message, step["tool"], step.get("args") or {}, steps=steps))
        plans = [s["proposal"]["plan"] for s in steps if "proposal" in s]
        if plans and not any("same_as" in s for s in steps):
            answer = wording.new_not_old(answer, plans)
        # Said by the program, not left to the model: which existing proposal is meant, what is outside a limit, that a
        # hold had already finished. If the message was only that, it is the answer.
        if steps and all(s.get("said") for s in steps):
            return self._answer("\n".join(dict.fromkeys(s["text"] for s in steps)), steps, "ai")
        answer = wording.in_minutes(answer)
        notes = dict.fromkeys(s["text"] for s in steps if "same_as" in s or s.get("said") and s["text"] not in answer)
        return self._answer(answer, steps, "ai", " ".join(notes))

    def _read_status(self, door: SafeLab, server) -> None:
        """A new status snapshot of door, in its worker thread; dropped if the lab was switched meanwhile. Read-only: no
        tool note, no lab-log line, no missed read counted."""
        info = None
        try:
            with server.lab_lock:
                status = clean(door.read_status())
            info = door.info()
        except Exception as error:
            status = {"error": f"{type(error).__name__}: {error}"}
        with self._lock:
            if self.door is door:
                self.info, self._snapshot = info or self.info, (status, time.monotonic())

    async def status(self) -> dict:
        """The page's status: what is real, the panel, the hold, the proposals. Idle: a new reading; while an action runs
        or waits: at once the last one, with its age and "busy"."""
        session = None
        while self.worker.busy is None and session != self.session:      # again if the lab was switched meanwhile
            session = self.session
            with self._lock:
                if self._refreshing is None or self._refreshing.done():
                    self._refreshing = self.worker.submit(lambda door=self.door, server=self.server: self._read_status(door, server))
                refreshing = self._refreshing
            await asyncio.wait([asyncio.ensure_future(asyncio.shield(asyncio.wrap_future(refreshing)))])
        self._finish_hold()
        busy, (status, at) = self.worker.busy, self._snapshot or ({"error": "no status read yet"}, time.monotonic())
        age, status = time.monotonic() - at, rounded(status)
        hold = clean(self.server.hold_info())
        elapsed, total = hold.get("elapsed_s"), hold.get("duration_s")
        hold.update(text=wording.hold_text(hold),
                    progress=min(1.0, elapsed / total) if wording.is_number(elapsed) and total else 0.0)
        hold = {**rounded(hold), "progress": hold["progress"]}
        return {"lab": self.lab, "banner": wording.banner(self.lab, self.info["optics_fake"]),
                "note": wording.SIM_NOTE if self.lab == "sim" else "", "optics_fake": self.info["optics_fake"],
                "read_only": self.info["box_read_only"], "human_mode": self.mode, "ai": self.model_name,
                "models": {"menu": self.models.menu(), "active": self.using, "default": self.models.default},
                "lost": wording.lost_text(self.lab, status, self._optics_lost), "switch": self.labs is not None,
                "busy": busy and f"busy: {busy}", "age_s": age, "status": status, "hold": hold,
                "panel": wording.panel(self.lab, status, age, bool(busy) and age >= 1, self.info, self.mode),
                "proposals": list(self.proposals.values()), "pending": self.pending}

    def close(self) -> None:
        """The end: stop a hold, drop what is queued, wait for the running action, close the SLM and camera (in the
        thread that used them)."""
        self._stops += 1                            # a hold that is just starting stops itself
        self.worker.closing = True
        self.server.shutdown_hold()
        if self.worker.busy:
            print(f"waiting for the running action to end ({self.worker.busy})")
        self.worker.close(self.close_lab)


class LocalOnly:
    """ASGI guard: only CHATBOT allowed_clients with an allowed Host header; /api/ also needs the page token."""

    def __init__(self, app, token: str):
        self.app, self.token = app, token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            client = (scope.get("client") or ("",))[0]
            host = headers.get("host", "").rsplit(":", 1)[0]
            why = (f"client {client} is not allowed" if client not in SETTINGS["allowed_clients"]
                   else f"host {host!r} is not allowed" if host not in SETTINGS["allowed_hosts"]
                   else "missing or wrong page token" if scope["path"].startswith("/api/")
                   and not secrets.compare_digest(headers.get("x-chatbot-token", ""), self.token) else None)
            if why:
                await JSONResponse({"error": f"refused: {why}"}, status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def make_app(bot: Chatbot, token: str) -> LocalOnly:
    """The web app: the page, health, chat, status, history, proposals (approve / reject), stop hold."""
    answer = lambda value, code=200: JSONResponse(clean(value), status_code=code)

    async def page(request: Request):
        html = PAGE.read_text()
        for name, value in {"TOKEN": token, "LAB": bot.lab, "BANNER": wording.banner(bot.lab, bot.info["optics_fake"]),
                            "REFRESH_MS": int(1000 * SETTINGS["status_refresh_s"]),
                            "BUSY_REFRESH_MS": int(1000 * SETTINGS["busy_refresh_s"]),
                            "FINISHED_SHOWN": SETTINGS["finished_shown"]}.items():
            html = html.replace("{{" + name + "}}", str(value))
        return HTMLResponse(html)

    async def health(request: Request):
        return answer({"ok": True, "lab": bot.lab})

    async def chat(request: Request):
        message = str((await request.json()).get("message", "")).strip()
        if not message:
            return answer({"error": "empty message"}, 400)
        result = await bot.turn(message)
        return answer({"error": "still answering the previous message or testing a model"}, 409) if result is None else answer(result)

    async def status(request: Request):
        return answer(await bot.status())

    async def history(request: Request):
        return answer({"history": bot.history})

    async def proposals(request: Request):
        return answer({"pending": bot.pending})

    async def choose_model(request: Request):
        asked = await request.json()
        return answer(*await bot.choose(str(asked.get("provider")), str(asked.get("model"))))

    async def switch_lab(request: Request):
        asked = await request.json()
        return answer(*await bot.switch(str(asked.get("lab")), asked.get("confirmed") is True))

    async def refresh_models(request: Request):
        await run_in_threadpool(bot.models.refresh)
        return answer({"menu": bot.models.menu()})

    async def stop_hold(request: Request):
        return answer(await bot.stop_button())

    def decision(approve: bool):
        async def run(request: Request):
            result = bot.decide(request.path_params["pid"], approve)
            return answer(result or {"error": "no such proposal"}, 404 if result is None else 409 if "error" in result else 200)
        return run

    return LocalOnly(Starlette(routes=[
        Route("/", page), Route("/health", health), Route("/api/chat", chat, methods=["POST"]),
        Route("/api/status", status), Route("/api/history", history), Route("/api/proposals", proposals),
        Route("/api/model", choose_model, methods=["POST"]), Route("/api/models/refresh", refresh_models, methods=["POST"]),
        Route("/api/lab", switch_lab, methods=["POST"]), Route("/api/stop_hold", stop_hold, methods=["POST"]),
        Route("/api/proposals/{pid}/approve", decision(True), methods=["POST"]),
        Route("/api/proposals/{pid}/reject", decision(False), methods=["POST"])]), token)


def main() -> None:
    """Start the chat page on CHATBOT host and port, always in the simulated lab."""
    import signal
    import sys

    import uvicorn

    state = LabState(ROOT / STATE["db_path"], check_same_thread=False)
    labs = Labs(state)
    raw = labs.make("sim")
    models = Models()
    model = models.function(*models.default)
    bot = Chatbot(SafeLab(raw, "chatbot", MCP["role"]), state, "sim", model, human_mode("sim"), ROOT / SETTINGS["log_dir"],
                  close_lab=getattr(raw, "close", None), models=models, labs=labs)
    threading.Thread(target=models.refresh, daemon=True).start()      # the page does not wait for the lists
    print(f"lab: {wording.banner(bot.lab, bot.info['optics_fake'])}, human mode {bot.mode}, AI: "
          f"{bot.model_name}")
    print(f"open http://{SETTINGS['host']}:{SETTINGS['port']}/  (Ctrl-C to stop)")
    # A kill or a closed terminal ends the process normally, so a hold is stopped and the SLM closed.
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, lambda signum, frame: sys.exit(0))
    try:
        uvicorn.run(make_app(bot, secrets.token_urlsafe(24)), host=SETTINGS["host"], port=SETTINGS["port"],
                    log_level="warning", timeout_graceful_shutdown=SETTINGS["shutdown_wait_s"])
    finally:
        bot.close()


def self_test() -> None:
    """SimLab (warm_lab) and the real lab on a stand-in box (127.0.0.1), a scripted model, in-process requests: read tools,
    proposals, reject, approve, the tool limit, a read-only status refresh, keywords, a failed model, refused clients;
    then models_page, limits_page, numbers_page, talk_page, busy_page, real_page and lab_page."""
    import logging
    import socket
    import tempfile

    from starlette.testclient import TestClient

    from agents.core.lab_api import warm_lab

    # Only the stand-in box on 127.0.0.1 may be reached: any other address fails loudly.
    def local_only(real, host_of):
        def guarded(*args, **kwargs):
            if host_of(args) != "127.0.0.1":
                raise AssertionError("the chatbot self-test must not use the network")
            return real(*args, **kwargs)
        return guarded
    socket.socket.connect = local_only(socket.socket.connect, lambda args: args[1][0])
    socket.socket.connect_ex = local_only(socket.socket.connect_ex, lambda args: args[1][0])
    socket.getaddrinfo = local_only(socket.getaddrinfo, lambda args: args[0])
    for name in ("httpx", "httpx2"):                              # no line per in-process request
        logging.getLogger(name).setLevel(logging.WARNING)

    class Script:
        """A model with scripted answers; keeps the prompts it was given."""
        def __init__(self):
            self.answers, self.prompts = [], []

        def __call__(self, text):
            self.prompts.append(text)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    tool = lambda name, **args: {"answer": "", "tool": name, "args": args}
    reply = lambda text: {"answer": text, "tool": "", "args": {}}
    tmp = tempfile.TemporaryDirectory()
    state = LabState(":memory:", check_same_thread=False)
    model, token = Script(), "test-token"

    def bot_for(model):
        lab = warm_lab(0, "closed", state=state, run_name=SETTINGS["run_name"])
        return Chatbot(SafeLab(lab, "chatbot", MCP["role"]), state, "sim", model, "suggest", tmp.name,
                       hold_dir=Path(tmp.name) / "holds")

    bot = bot_for(model)
    local = dict(base_url=f"http://127.0.0.1:{SETTINGS['port']}", client=("127.0.0.1", 50000))
    web = TestClient(make_app(bot, token), headers={"x-chatbot-token": token}, **local)
    log = lambda: [json.loads(line) for line in bot.log_path.read_text().splitlines()]

    assert web.get("/health").json() == {"ok": True, "lab": "sim"}
    html = web.get("/").text
    assert "test-token" in html and "SIMULATED LAB" in html and "{{" not in html and "innerHTML" not in html

    def decided(pid, action="approve", web=web, wait_s=30.0) -> dict:
        """Approve (or reject) proposal pid and wait for its final state."""
        assert web.post(f"/api/proposals/{pid}/{action}").status_code == 200
        end = time.monotonic() + wait_s
        while True:
            p = next(p for p in web.get("/api/status").json()["proposals"] if p["id"] == pid)
            if p["state"] in ("done", "failed", "rejected") or time.monotonic() > end:
                return p
            time.sleep(0.02)

    model.answers = [tool("get_status"), reply("The box is at the target.")]
    r = web.post("/api/chat", json={"message": "how is the box?"}).json()
    print(f"read-only: {r['answer']!r}, {r['tools'][0]['tool']} ok {r['tools'][0]['ok']}")
    assert r["tools"][0]["ok"] and "kalman" in r["tools"][0]["result"] and not bot.pending
    assert "kalman" in model.prompts[-1], "the model must see the tool result"

    tables = ("runs", "temperatures", "maps", "focus", "actions", "notes", "messages", "findings")
    rows = lambda: sum(state.query(f"SELECT COUNT(*) AS n FROM {t}")[0]["n"] for t in tables)
    rows_before, log_before = rows(), len(bot.door.get_log())
    for _ in range(10):
        assert web.get("/api/status").json()["status"]["kalman"] is not None
    print(f"10 status refreshes: {rows() - rows_before} database rows, {len(bot.door.get_log()) - log_before} log lines")
    assert rows() == rows_before and len(bot.door.get_log()) == log_before, "the status refresh must be read-only"
    model.answers = [tool("get_status"), reply("Still fine.")]
    web.post("/api/chat", json={"message": "and now?"})
    assert rows() > rows_before and len(bot.door.get_log()) > log_before, "the model's tool calls are noted"

    model.answers = [tool("measure_map"), reply("I proposed a new map.")]
    r = web.post("/api/chat", json={"message": "measure a map"}).json()
    pid = r["tools"][0]["proposal"]["id"]
    status = web.get("/api/status").json()
    print(f"proposal {pid}: pending {[p['tool'] for p in status['pending']]}, map age {status['status']['map_age_s']}")
    assert [p["tool"] for p in status["pending"]] == ["measure_map"] and status["status"]["map_age_s"] is None
    ok, refused = asyncio_run(bot.call("measure_map", {}))
    assert not ok and "refused" in refused, "a changing tool must not run without Approve"

    assert web.post(f"/api/proposals/{pid}/reject").json() == {"id": pid, "approved": False, "state": "rejected"}
    status = web.get("/api/status").json()
    assert not status["pending"] and status["status"]["map_age_s"] is None, "Reject must not run anything"
    assert web.post(f"/api/proposals/{pid}/approve").status_code == 409, "a rejected proposal cannot be approved"
    assert web.post("/api/proposals/999/approve").status_code == 404

    model.answers = [tool("focus", point=SETTINGS["keyword_focus_point"]), tool("measure_map"), reply("Two proposals.")]
    r = web.post("/api/chat", json={"message": "map and focus"}).json()
    focus_id, map_id = (s["proposal"]["id"] for s in r["tools"])
    a, f = decided(map_id), decided(focus_id)
    status = web.get("/api/status").json()
    print(f"approved: {a['text']} {f['text']} map age {status['status']['map_age_s']} s")
    assert a["state"] == f["state"] == "done" and "n_iter" in a["result"] and "iterations" in a["text"] and status["status"]["map_age_s"] is not None

    model.answers = [tool("get_temperature")] * (SETTINGS["max_tool_calls"] + 1) + [reply("unused")]
    before = sum(line["tool"] == "get_temperature" for line in log())
    r = web.post("/api/chat", json={"message": "temperature again and again"}).json()
    runs = sum(line["tool"] == "get_temperature" for line in log()) - before
    print(f"tool limit: {len(r['tools'])} calls run, answer {r['answer']!r}")
    assert len(r["tools"]) == runs == SETTINGS["max_tool_calls"] and "limit" in r["answer"]
    assert "tool limit" in model.prompts[-1]

    model.answers = [RuntimeError("quota")]
    r = web.post("/api/chat", json={"message": "status"}).json()
    print(f"model failed: {r['source']}, {r['notice']}: {r['answer']}")
    assert r["notice"] == wording.ai_failed("other", SETTINGS["model"], "Google", "free request limit") and "quota" in r["error"]
    assert r["source"] == "keywords" and r["tools"][0]["tool"] == "get_status" and r["tools"][0]["ok"]

    assert Models({}).function(*Models({}).default) is None, "no key must mean keyword mode"
    plain_bot = bot_for(None)
    plain = TestClient(make_app(plain_bot, token), headers={"x-chatbot-token": token}, **local)
    said = {}
    for message in ("status", "map", "check", "focus", "focus 12", "hold 20", "hold 19.5 120", "Focus on point 28", "Hold 20 °C for 10 minutes",
                    "stop", "hello", "What is the status?"):
        said[message] = plain.post("/api/chat", json={"message": message}).json()
    pending = plain.get("/api/proposals").json()["pending"]
    print(f"keywords: {[(p['tool'], p['args']) for p in pending]}")
    assert said["status"]["tools"][0]["ok"] and said["stop"]["tools"][0]["result"] == {"stopped": False, "running": False}
    assert [(p["tool"], p["args"]) for p in pending] == [
        ("measure_map", {}), ("check_map", {}), ("focus", {"point": SETTINGS["keyword_focus_point"]}),
        ("focus", {"point": 12}), ("start_hold", {"target": 20.0, "duration_s": SETTINGS["keyword_hold_s"]}),
        ("start_hold", {"target": 19.5, "duration_s": 120.0}), ("focus", {"point": 28})]
    assert SETTINGS["keyword_hold_s"] == 600 and "same_as" in said["Hold 20 °C for 10 minutes"]["tools"][0], "the same hold"
    assert said["What is the status?"]["tools"][0]["ok"]
    assert all("{" not in answer["answer"] for answer in said.values()), "no raw JSON in the chat"
    assert "keyword commands" in said["hello"]["answer"] and not said["hello"]["tools"]

    outside = TestClient(make_app(bot, token), headers={"x-chatbot-token": token},
                         base_url=local["base_url"], client=("192.168.1.20", 50000))
    assert outside.get("/health").status_code == outside.get("/api/status").status_code == 403
    assert outside.post("/api/proposals/1/approve").status_code == 403
    rebound = TestClient(make_app(bot, token), headers={"x-chatbot-token": token}, base_url="http://evil.example:8765",
                         client=("127.0.0.1", 50000))
    assert rebound.get("/api/status").status_code == 403
    no_token = TestClient(make_app(bot, token), **local)
    assert no_token.get("/api/status").status_code == no_token.post("/api/chat", json={"message": "map"}).status_code == 403
    assert SETTINGS["host"] == "127.0.0.1" and human_mode("real") == "suggest"
    assert no_token.post("/api/stop_hold").status_code == outside.post("/api/stop_hold").status_code == 403
    print("refused: other client address, other Host header, no page token (403)")

    lines = log()
    decisions = {line["decision"] for line in lines}
    assert {"run", "proposed", "rejected", "approved"} <= decisions
    assert all({"time", "message", "tool", "args", "decision", "result"} <= set(line) for line in lines)
    print(f"action log: {len(lines)} lines, decisions {sorted(decisions)}")
    bot.close()
    plain_bot.close()
    client = lambda bot: TestClient(make_app(bot, token), headers={"x-chatbot-token": token}, **local)
    models_page(client, decided, Script, tool, reply, Path(tmp.name))
    limits_page(client, decided, Script, tool, reply, Path(tmp.name))
    numbers_page(client, decided, Script, tool, reply, Path(tmp.name))
    talk_page(client, decided, Script, tool, reply, Path(tmp.name))
    busy_page(client, decided, Script, tool, reply, Path(tmp.name))
    real_page(client, decided, Script, tool, reply, Path(tmp.name))
    lab_page(client, decided, Script, tool, reply, Path(tmp.name))
    print("chatbot self-test passed")


def value_of(status: dict, label: str) -> dict:
    """The panel row whose label starts with label (self-test)."""
    return next(r for group in status["panel"] for r in group["rows"] if r["label"].startswith(label))


def talk_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, simulated lab, what is said: failed AI calls, keyword punctuation, "approve" as text, the same action
    twice, the instructions for empty values."""
    import socket

    import httpx
    from google.genai.errors import ClientError, ServerError
    from langchain_google_genai.chat_models import _handle_client_error, _handle_server_error

    from agents.core.lab_api import SimLab

    def wrapped(handle, *args):
        """The error as langchain-google-genai raises it."""
        try:
            handle(*args)
        except Exception as error:
            return error

    def api(code, status, text):
        body = {"error": {"code": code, "message": text, "status": status}}
        return wrapped(_handle_server_error, ServerError(code, body)) if code >= 500 else wrapped(
            _handle_client_error, ClientError(code, body), {"model": "test"})

    def caused(error, cause):
        error.__cause__ = cause
        return error

    state, model = LabState(":memory:", check_same_thread=False), Script()
    make = lambda model: Chatbot(SafeLab(SimLab(0, state=state, run_name="talk"), "chatbot", MCP["role"]), state, "sim", model,
                                 "suggest", tmp, hold_dir=tmp / "holds")
    bot, plain_bot = make(model), make(None)
    web, plain_web = client(bot), client(plain_bot)
    say = lambda message, web=web: web.post("/api/chat", json={"message": message}).json()

    # 1. Failed calls: one more try only for a temporary failure, one plain sentence, the raw error apart, no key.
    key, saved = "test-secret-key-123", os.environ.get("GEMINI_API_KEY")
    google_key = "AIza" + "x" * 35
    os.environ["GEMINI_API_KEY"], pause, SETTINGS["retry_wait_s"] = key, SETTINGS["retry_wait_s"], 0
    cases = [(api(504, "DEADLINE_EXCEEDED", "Deadline expired"), "timeout", 2), (api(503, "UNAVAILABLE", "overloaded"), "busy", 2),
             (httpx.ReadTimeout("The read operation timed out"), "timeout", 2), (TimeoutError(), "timeout", 2),
             (api(429, "RESOURCE_EXHAUSTED", "You exceeded your current quota"), "quota", 1),
             (api(400, "INVALID_ARGUMENT", f"API key not valid: {key} {google_key}"), "key", 1),
             (api(403, "PERMISSION_DENIED", "denied"), "key", 1), (api(400, "INVALID_ARGUMENT", "bad schema"), "other", 1),
             (httpx.ConnectError("[Errno 8] nodename nor servname provided"), "offline", 1),
             (caused(RuntimeError("wrapped"), socket.gaierror(8, "nodename nor servname provided")), "offline", 1)]
    failed = lambda problem, partly=False: wording.ai_failed(problem, SETTINGS["model"], "Google", "free request limit", partly)
    try:
        for error, problem, calls in cases:
            model.answers, model.prompts = [error, error, reply("too late")], []
            r = say("status")
            print(f"{type(error).__name__}: {len(model.prompts)} call(s), {r['notice']}")
            assert len(model.prompts) == calls and r["notice"] == failed(problem), (problem, r["notice"])
            assert r["source"] == "keywords" and r["tools"][0]["ok"] and type(error).__name__ in r["error"]
            assert SETTINGS["model"] in r["notice"] and ("choose another model" in r["notice"]) == (problem != "offline")
            assert "Error" not in r["notice"] + r["answer"] and "{" not in r["notice"] + r["answer"]
            assert key not in json.dumps(r) and google_key not in json.dumps(r), "a key must never reach the page"
        model.answers = [cases[0][0], reply("All fine.")]
        r = say("how is it?")
        assert (r["answer"], r["notice"], r["error"]) == ("All fine.", "", ""), "the second try answered"
        model.answers = [tool("get_status"), cases[4][0]]
        r = say("how is it?")
        assert r["notice"] == failed("quota", True) and "Box temperature" in r["answer"]
        history = json.dumps(web.get("/api/history").json())
        assert key not in history and google_key not in history and "[key removed]" in history
    finally:
        SETTINGS["retry_wait_s"] = pause
        del os.environ["GEMINI_API_KEY"]
        if saved is not None:
            os.environ["GEMINI_API_KEY"] = saved

    # 2. Keywords: case, spaces and punctuation around do not matter; the command must be the whole message.
    for message, calls in {"Measure a map,": [("measure_map", {})], "  MEASURE   a  Map!! ": [("measure_map", {})],
                           "\"map\".": [("measure_map", {})], "Status,": [("get_status", {}), ("hold_status", {})],
                           "What\u2019s the status?": [("get_status", {}), ("hold_status", {})], "Stop!": [("stop_hold", {})],
                           "stop the hold.": [("stop_hold", {})], "Check the map;": [("check_map", {})],
                           "focus 12.": [("focus", {"point": 12})],
                           "Hold 19.5.": [("start_hold", {"target": 19.5, "duration_s": SETTINGS["keyword_hold_s"]})],
                           "...hold 19.5 \u00b0C for 2.5 min,": [("start_hold", {"target": 19.5, "duration_s": 150.0})]}.items():
        assert keyword_calls(message) == calls, (message, keyword_calls(message))
    for message in ("do not measure a map", "don't map", "map is old?", "check the temperature", "stop measuring maps", "focus 12.5",
                    "hold 19,5", "status of the last run", "do not hold 19.5", "measure a map and focus", "...", "?"):
        assert keyword_calls(message) == [], message
    r = say("do not measure a map", plain_web)
    assert not r["tools"] and not plain_bot.pending
    r = say("Measure a map,", plain_web)
    print(f"'Measure a map,' without an AI: {r['answer']}")
    assert [p["tool"] for p in plain_bot.pending] == ["measure_map"]

    # 3. Text never approves, and the AI is not asked.
    words = ("approve", "Yes!", " OK. ", "reject", "no", "yes, approve")
    model.answers, model.prompts = [], []
    assert all(say(word)["answer"] == wording.NONE_WAITING for word in words)
    model.answers = [tool("measure_map"), reply("I proposed a new map.")]
    map_id = say("measure a map")["tools"][0]["proposal"]["id"]
    model.prompts = []
    answers = {say(word)["answer"] for word in words} | {say("approve", plain_web)["answer"]}
    print(f"'approve' as text: {answers}, {len(model.prompts)} model calls, {len(bot.pending)} proposal waiting")
    assert answers == {"Please use the Approve or Reject button on the card."} and not model.prompts
    assert [p["id"] for p in bot.pending] == [map_id] and len(plain_bot.pending) == 1
    assert not is_decision("no map please") and not is_decision("...")

    # 4. The same action: not twice while it waits, is queued or runs; again after it is rejected, done or failed.
    def again(name="measure_map", **args) -> dict:
        model.answers = [tool(name, **args), reply("Proposed.")]
        r = say(f"please {name}")
        step = r["tools"][0]
        assert ("same_as" in step) != ("proposal" in step) and ("same_as" not in step or step["text"] == r["notice"])
        return step
    step = again()
    print(f"the same map: {step['text']}")
    assert step["same_as"] == map_id and len(bot.proposals) == 1 and f"Proposal {map_id} " in model.prompts[-1]
    decided(map_id, "reject", web)
    map_id = again()["proposal"]["id"]
    unblock, inside, go = threading.Event(), threading.Event(), threading.Event()
    bot.worker.submit(lambda: unblock.wait(20), "a blocking job")
    measure = bot.door._lab.measure_map

    def slow_map():
        inside.set()
        assert go.wait(20)
        return measure()
    bot.door._lab.measure_map = slow_map
    bot.decide(map_id, True)
    assert again()["same_as"] == map_id and bot.proposals[map_id]["state"] == "queued"
    unblock.set()
    assert inside.wait(10) and again()["same_as"] == map_id and bot.proposals[map_id]["state"] == "running"
    go.set()
    while bot.worker.busy:
        time.sleep(0.02)
    assert bot.proposals[map_id]["state"] == "done" and "proposal" in again(), "a new map after the first is done"
    focus_id = again("focus", point=5)["proposal"]["id"]
    assert again("focus", point="5")["same_as"] == focus_id and "proposal" in again("focus", point=6)
    duty_id = again("set_duty", duty=100)["proposal"]["id"]
    assert again("set_duty", duty=100, timeout_s=10.0)["same_as"] == duty_id and "proposal" in again("set_duty", duty=200)
    bad_id = again("set_target", T="warm")["proposal"]["id"]
    assert decided(bad_id, web=web)["state"] == "failed" and "proposal" in again("set_target", T="warm")
    # A hold approved before a stop will not start: the same hold may be proposed again.
    hold_id, unblock = again("start_hold", target=19.5, duration_s=60)["proposal"]["id"], threading.Event()
    bot.worker.submit(lambda: unblock.wait(20), "a blocking job")
    bot.decide(hold_id, True)
    assert again("start_hold", target=19.5, duration_s=60)["same_as"] == hold_id
    web.post("/api/stop_hold")
    assert "proposal" in again("start_hold", target=19.5, duration_s=60)
    unblock.set()

    again_page(client(make(model)), model, decided, tool, reply)

    # 5. Empty values: the model is told what to write.
    empty = make(model)
    model.answers = [tool("get_status"), reply("No map has been measured yet.")]
    client(empty).post("/api/chat", json={"message": "status"})
    text = model.prompts[-1]
    assert '"map_age_s": null' in text and "No map has been measured yet" in text and "focus brightness" in text
    r = say("status", client(make(None)))
    print(f"no map: {r['answer'].splitlines()[0]}")
    assert "No map has been measured yet" in r["answer"] and not re.search(r"\b(none|null|eta)\b", r["answer"].lower())
    for b in (bot, plain_bot, empty):
        b.close()


def stand_in_claude():
    """Self-test: Anthropic's model list and messages on 127.0.0.1, strict as the documentation of the 5.5 / 5.6 models:
    400 for a temperature or a thinking budget; answers with a thinking block before the JSON. (server, received bodies)"""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    bodies = []
    ability = lambda on: {"supported": on}
    model = lambda name, effort=True, json_answers=True: {
        "type": "model", "id": name, "display_name": name, "created_at": "2026-01-01T00:00:00Z", "lifecycle": "active",
        "max_input_tokens": 200000, "max_tokens": 64000, "deprecated_at": None, "retires_at": None, "line": None,
        "capabilities": {"structured_outputs": ability(json_answers),
                         "effort": {**ability(effort), **{k: ability(effort) for k in ("low", "medium", "high", "xhigh", "max")}}}}
    listed = [model("claude-opus-5-6"), model("claude-haiku-4-5-20251001", False), model("claude-sonnet-5-6"),
              model("claude-haiku-5-5"), model("claude-sonnet-4-0", False, False)]

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, value):
            data = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.send(200, {"data": listed, "has_more": False, "first_id": listed[0]["id"], "last_id": listed[-1]["id"]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            bodies.append(body)
            if {"temperature", "top_p", "top_k", "ls_structured_output_format"} & set(body) or "thinking" in body:
                self.send(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "unsupported setting"}})
                return
            self.send(200, {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"],
                            "content": [{"type": "thinking", "thinking": "", "signature": "x"},
                                        {"type": "text", "text": json.dumps({"answer": "ok", "tool": "", "args_json": "{}"})}],
                            "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})

        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, bodies


def models_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, simulated lab: the model menu with stand-in lists, with and without keys, a failed test call, a switch
    while a proposal waits, not during an answer; the settings of a real Claude call to a stand-in server."""
    import httpx
    from google.genai.errors import ClientError, ServerError

    from agents.core.lab_api import SimLab
    from chatbot import models

    key, default = "secret-key-of-the-test", ("gemini", SETTINGS["model"])
    scripts, made = {}, []

    def make(provider, key, name, effort):
        made.append((provider, name, effort))
        return scripts.setdefault(name, Script())

    def broken(key):
        raise RuntimeError(f"list failed for {key}")
    google = dict.fromkeys(["gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.7-flash", "gemini-3.1-pro-preview",
                            "gemini-3.8-flash-tts", "gemma-4-31b-it"], False)
    lists = {"gemini": lambda key: google, "claude": models.claude_models}
    names = lambda menu, provider: next(([m["name"] for m in g["models"]] for g in menu if g["provider"] == provider), None)

    # The short list of config.py with its notes; without what the key does not have; a company without a key is hidden.
    m = Models({"gemini": key}, lists, make)
    assert names(m.menu(), "gemini") == [SETTINGS["model"]], "before the list is read"
    m.refresh()
    print(f"Gemini menu: {[(e['name'], e['note']) for e in m.menu()[0]['models']]}")
    assert m.menu() == [{"provider": "gemini", "label": "Gemini", "problem": "", "models": [
        {"name": name, "note": note} for name, note in SETTINGS["menu"]["gemini"]]}], "in this order, no line for Claude"
    del google["gemini-3.1-flash-lite"]
    m.refresh()
    assert names(m.menu(), "gemini") == ["gemini-3.5-flash-lite", "gemini-3.8-flash"] and m.find("gemini", "gemini-3.7-flash") is None
    google["gemini-3.1-flash-lite"] = False
    bad = Models({"gemini": key, "claude": key}, {"gemini": broken, "claude": broken}, make)
    bad.refresh()
    assert names(bad.menu(), "gemini") == [SETTINGS["model"]] and names(bad.menu(), "claude") == [] and key not in str(bad.menu())
    assert bad.menu()[0]["problem"] == "Gemini: the model list could not be read"
    none = Models({}, lists, make)
    none.refresh()
    assert none.function(*default) is None and none.menu() == []

    # Claude: the real SDKs against the stand-in: the list, then a call as the chatbot makes it.
    server, bodies = stand_in_claude()
    saved = {name: os.environ.pop(name, None) for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_URL")}
    os.environ.update(dict.fromkeys(saved, f"http://127.0.0.1:{server.server_port}"))
    try:
        both = Models({"gemini": key, "claude": key}, lists)
        both.refresh()
        print(f"Claude stand-in list: {names(both.menu(), 'claude')}")
        assert names(both.menu(), "claude") == ["claude-haiku-5-5", "claude-sonnet-5-6"], "the newest of each"
        available = models.claude_models(key)
        assert "claude-sonnet-4-0" not in available, "a model without structured answers is left out"
        for name in [*names(both.menu(), "claude"), "claude-haiku-4-5-20251001"]:
            assert models.model_function("claude", key, name, available[name])(TEST_PROMPT) == {"answer": "ok", "tool": "", "args": {}}
            body = bodies[-1]
            print(f"call to {name}: {sorted(body)}, effort {body['output_config'].get('effort')}")
            assert "temperature" not in body and body["output_config"]["format"]["type"] == "json_schema"
            assert body["output_config"].get("effort") == (None if "4-5" in name else SETTINGS["claude_effort"])
    finally:
        for name, value in saved.items():
            os.environ.pop(name)
            if value is not None:
                os.environ[name] = value
        server.shutdown()
        server.server_close()

    # Switching in the middle of a chat, a proposal waiting.
    state, old = LabState(":memory:", check_same_thread=False), Script()
    menu = Models({"gemini": key, "claude": key}, {**lists, "claude": lambda key: {"claude-haiku-5-5": True}}, make)
    menu.refresh()
    folder = tmp / "models"
    bot = Chatbot(SafeLab(SimLab(0, state=state, run_name="models"), "chatbot", MCP["role"]), state, "sim", old, "suggest", folder,
                  hold_dir=tmp / "holds", models=menu)
    web = client(bot)
    say = lambda message: web.post("/api/chat", json={"message": message})
    choose = lambda provider, name: web.post("/api/model", json={"provider": provider, "model": name})
    log = lambda: [json.loads(line) for line in bot.log_path.read_text().splitlines()]
    s = web.get("/api/status").json()
    assert s["ai"] == SETTINGS["model"] and s["models"]["active"] == list(default) and key not in json.dumps(s)
    old.answers = [tool("measure_map"), reply("A map is already proposed.")]
    r = say("Measure a map").json()
    map_id = r["tools"][0]["proposal"]["id"]
    assert r["answer"] == f"I proposed to measure a new map of the sample. {wording.USE_BUTTONS}", "a new proposal is not called an old one"

    # A chosen model that does not work: the reason in the chat, the raw error apart, the old model stays.
    def api(code, status, text="x"):
        return (ServerError if code >= 500 else ClientError)(code, {"error": {"code": code, "message": f"{text} {key}", "status": status}})
    new, still = "gemini-3.8-flash", f"Still using {SETTINGS['model']}."
    late = f"You can't use {new} right now: Google didn't answer in time. {still} Try again later."
    no_access, broken_now = f"You can't use {new} with your API key. {still}", f"{new} doesn't work right now. {still}"
    for error, text in [
            (api(504, "DEADLINE_EXCEEDED"), late), (httpx.ReadTimeout("timed out"), late), (TimeoutError(), late),
            (api(429, "RESOURCE_EXHAUSTED"), f"You can't use {new} now: the free request limit is used up. {still}"),
            (api(403, "PERMISSION_DENIED"), no_access), (api(404, "NOT_FOUND"), no_access),
            (api(400, "INVALID_ARGUMENT", "API key not valid"), no_access),
            (api(503, "UNAVAILABLE"), broken_now), (api(400, "INVALID_ARGUMENT"), broken_now), (RuntimeError(f"odd {key}"), broken_now)]:
        scripts["gemini-3.8-flash"] = Script()
        scripts["gemini-3.8-flash"].answers = [error, reply("ok")]
        r = choose("gemini", new).json()
        print(f"{type(error).__name__} in the test call: {r['text']}")
        assert r["changed"] is False and r["text"] == text and type(error).__name__ in r["error"] and key not in str(r)
        shown = web.get("/api/history").json()["history"][-1]
        assert (shown["text"], shown["error"]) == (text, r["error"]), "the message is in the chat, also after a reload"
        assert web.get("/api/status").json()["models"]["active"] == list(default), "the menu shows the model really used"
        assert len(scripts["gemini-3.8-flash"].prompts) == 1 and bot.model is old and bot.using == default
    assert choose("gemini", "gemini-99-flash").status_code == 404 and choose("openai", "gpt-6.2-sol").status_code == 404

    history = len(bot.history)
    scripts["claude-haiku-5-5"] = new = Script()
    new.answers = [reply("ok"), tool("get_status"), reply("All fine."), tool("focus", point=5), reply("I proposed the focus.")]
    r = choose("claude", "claude-haiku-5-5")
    s = web.get("/api/status").json()
    print(f"switched: {r.json()['text']} Proposals {[(p['id'], p['state']) for p in s['proposals']]}")
    assert r.status_code == 200 and s["ai"] == "claude-haiku-5-5" and made[-1] == ("claude", "claude-haiku-5-5", True)
    assert [p["id"] for p in s["pending"]] == [map_id] and len(bot.history) == history and len(new.prompts) == 1
    assert say("How is it?").json()["answer"] == "All fine." and not old.answers
    assert "Still using" not in new.prompts[1], "the model does not see the menu's messages"
    assert "user: Measure a map" in new.prompts[1] and f"- proposal {map_id}: " in new.prompts[1], "the chat and proposals stay"
    r = say("focus").json()
    assert not asyncio_run(bot.call("focus", {"point": 5}))[0], "no model runs a changing tool without Approve"
    focus_id = r["tools"][0]["proposal"]["id"]
    assert decided(map_id, web=web)["state"] == decided(focus_id, web=web)["state"] == "done"
    approved = {line["tool"]: line["model"] for line in log() if line["decision"] == "approved"}
    print(f"actions.jsonl: approved {approved}")
    assert approved == {"measure_map": SETTINGS["model"], "focus": "claude-haiku-5-5"} and all(line["model"] for line in log())
    assert key not in bot.log_path.read_text() + json.dumps(web.get("/api/history").json())

    # The chosen model stops working later: the same kind of message, with its own name and company.
    new.answers = [api(429, "RESOURCE_EXHAUSTED")]
    r = say("status").json()
    print(f"later: {r['notice']}")
    assert r["notice"] == ("You can't use claude-haiku-5-5 now: the request limit is used up. I used the simple commands for this "
                           "message. You can choose another model in the System panel.") and r["tools"][0]["ok"]
    assert "ClientError" in r["error"] and bot.using == ("claude", "claude-haiku-5-5")

    # Not while an answer is made.
    refused = []

    class Switching(Script):
        """A model during whose answer the user picks another one."""
        def __call__(self, text):
            refused.append(choose(*default))
            return super().__call__(text)
    bot.model = busy = Switching()
    busy.answers = [reply("Hello.")]
    assert say("hi").json()["answer"] == "Hello."
    assert refused[0].status_code == 409 and refused[0].json()["error"] == wording.MODEL_BUSY and bot.model is busy
    # Back to the default; Refresh keeps the choice; from keyword mode to Claude.
    scripts[SETTINGS["model"]] = Script()
    scripts[SETTINGS["model"]].answers = [reply("ok")]
    assert choose(*default).status_code == 200 and bot.using == default
    assert names(web.post("/api/models/refresh", json={}).json()["menu"], "claude") == ["claude-haiku-5-5"] and bot.using == default
    plain_bot = Chatbot(bot.door, state, "sim", None, "suggest", folder, hold_dir=tmp / "holds",
                        models=Models({"claude": key}, {"claude": menu.listers["claude"]}, make))
    plain_bot.models.refresh()
    assert client(plain_bot).get("/api/status").json()["ai"] == wording.NO_MODEL
    new.answers = [reply("ok")]
    assert client(plain_bot).post("/api/model", json={"provider": "claude", "model": "claude-haiku-5-5"}).status_code == 200
    bot.close()
    plain_bot.close()


def numbers_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, simulated lab: no long number reaches the model or the page; the action log and the database keep them."""
    from agents.core.lab_api import SimLab

    long, folder = re.compile(r"\d\.\d{4,}"), tmp / "numbers"
    state, model = LabState(":memory:", check_same_thread=False), Script()
    bot = Chatbot(SafeLab(SimLab(0, state=state, run_name="numbers"), "chatbot", MCP["role"]), state, "sim", model, "suggest",
                  folder, hold_dir=tmp / "holds")
    web = client(bot)
    for name, args in (("measure_map", {}), ("check_map", {}), ("focus", {"point": 5})):
        model.answers = [tool(name, **args), reply("Proposed.")]
        r = web.post("/api/chat", json={"message": f"please {name}"}).json()
        assert decided(r["tools"][0]["proposal"]["id"], web=web)["state"] == "done"
    reads = [tool("get_status"), tool("get_temperature"), tool("get_log"), tool("run_summary", run_name="numbers")]
    model.answers = [*reads, reply("Done.")]
    r = web.post("/api/chat", json={"message": "all numbers"}).json()
    status = web.get("/api/status").json()
    seen = r["tools"][0]["result"]
    print(f"the model sees {seen}")
    assert all(t["ok"] for t in r["tools"]) and len(r["tools"]) == 4 and '"kalman": ' in model.prompts[-1]
    shown = {"prompts": "\n".join(model.prompts), "answer": json.dumps(r), "history": web.get("/api/history").text,
             "status": json.dumps([status[k] for k in ("status", "panel", "hold", "proposals")])}
    for where, text in shown.items():
        without = re.sub(r'"progress": [\d.]+', "", text)
        assert not long.search(without), (where, long.search(without), without[max(0, long.search(without).start() - 80):][:160])
    logged = [json.loads(line) for line in bot.log_path.read_text().splitlines()]
    full = json.loads(next(line["result"] for line in logged if line["tool"] == "get_status"))
    row = state.query("SELECT eta FROM focus")[0]["eta"]
    print(f"the log keeps {full['kalman']}, the database eta {row}")
    assert long.search(str(full["kalman"])) and long.search(str(full["last_check"])) and full["last_eta"] == row and long.search(str(row))
    assert seen["kalman"] == round(full["kalman"], 2) and seen["last_check"] == round(full["last_check"], 3)
    assert seen["last_eta"] == round(row, 1) and isinstance(seen["map_age_s"], int)
    assert any(long.search(n["text"]) for n in state.query("SELECT text FROM notes")), "the tool notes keep the full values"
    bot.close()


def limits_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, simulated lab: values outside a limit are refused at once in plain words, the lab's own check stays, the
    room warning, the card of a finished hold, "stop" after it, times in minutes."""
    from agents.core.lab_api import warm_lab

    state, model = LabState(":memory:", check_same_thread=False), Script()
    make = lambda model: Chatbot(SafeLab(warm_lab(0, "closed", state=state, run_name="limits"), "chatbot", MCP["role"]), state, "sim",
                                 model, "suggest", tmp / "limits", hold_dir=tmp / "holds")
    bot, plain_bot = make(model), make(None)
    web, plain_web = client(bot), client(plain_bot)

    def say(message, *answers, web=web) -> dict:
        model.answers = list(answers)
        return web.post("/api/chat", json={"message": message}).json()
    code = re.compile(r"[{}_]|refused|permission|\.\.")

    # At once, without a card, with the exact sentence whatever the model writes; the raw text only in the result.
    for name, args, text in [
            ("set_target", {"T": 40.0}, "Not done: 40 °C is outside the allowed range, 15 to 30 °C."),
            ("set_target", {"T": "40"}, "Not done: 40 °C is outside the allowed range, 15 to 30 °C."),
            ("start_hold", {"target": 20, "duration_s": 10800}, "Not done: 3 h is outside the allowed hold time, 10 s to 2 h."),
            ("focus", {"point": 64}, "Not done: point 64 is outside the camera, points 0 to 63."),
            ("set_duty", {"duty": 700}, "Not done: cooler power 700 is outside the allowed range, 0 to 600."),
            ("wait", {"seconds": 0}, "Not done: 0 s is outside the allowed waiting time, more than 0 s and up to 10 min.")]:
        r = say("please", tool(name, **args), reply("I proposed it, please press Approve."))
        assert r["answer"] == text and r["notice"] == "" and not bot.proposals, (r["answer"], text)
        assert name in r["tools"][0]["result"] and not code.search(model.prompts[-1].split("user: please")[-1].split("-> ")[1].split("\n")[0])
    r = say("target 40 and the status", tool("set_target", T=40), tool("get_status"), reply("The box is at 20 °C."))
    assert r["answer"] == "The box is at 20 °C." and r["notice"].startswith("Not done: 40 °C is outside")
    r = say("hold 40", web=plain_web)
    print(f"outside a limit: {r['answer']}")
    assert r["answer"].startswith("Not done: 40 °C") and not plain_bot.proposals
    # The lab's own check is still there (n_points as the page's text says), and is told in plain words too.
    assert bot.door._lab.n_points == 64
    for name, args in (("set_target", {"T": 40.0}), ("focus", {"point": 64})):
        bot._approving = name
        ok, raw = asyncio_run(bot.call(name, args))
        assert not ok and "refused" in raw and bot.sentence(name, args, ok, raw).startswith("Not done: ")
        assert not code.search(bot.sentence(name, args, ok, raw)), raw
    say("focus", tool("focus", point=5), reply("Proposed."))
    p = decided(bot.pending[0]["id"], web=web)
    print(f"focus without a map: {p['text']}")
    assert p["state"] == "failed" and p["text"] == "Not done: there is no map yet. Measure a map first." and "Error" in p["result"]

    # A hold ends after a moment of real time: its card says so, with the warning; then "stop".
    def hold(target, seconds) -> dict:
        say("hold", tool("start_hold", target=target, duration_s=seconds), reply("Proposed."))
        pid = bot.pending[0]["id"]
        decided(pid, web=web)
        end = time.monotonic() + 20
        while web.get("/api/status").json()["hold"]["running"] and time.monotonic() < end:
            time.sleep(0.05)
        return next(p for p in web.get("/api/status").json()["proposals"] if p["id"] == pid)
    assert say("Stop the hold", tool("stop_hold"), reply("No hold was running."))["answer"] == "No hold was running."
    p = hold(19.5, 600)
    print(f"hold card: {p['text']}")
    assert re.fullmatch(r"Hold finished: 19\.5 °C for 10 min \(simulated time\)\. Final temperature 19\.\d\d °C\.", p["text"])
    assert p["result"]["end"]["stopped_by"] == "completed"
    r = say("Stop the hold", tool("stop_hold"), reply("I stopped it."))
    assert r["answer"] == "The hold has already finished." and "Hold finished: 19.5" in model.prompts[-1]
    p = hold(22, 60)
    print(f"above the room: {p['text']}")
    assert p["text"].startswith("Hold finished: 22 °C for 1 min") and p["text"].endswith(
        "Warning: the room is 20.8 °C and the box can only cool, so it may not reach 22 °C.")
    assert web.post("/api/stop_hold").json()["text"] == "The hold has already finished."

    # Times in minutes, also in the model's own words.
    r = say("how long was it?", reply("The hold took 600 s."))
    assert r["answer"] == "The hold took 10 min."
    assert '"10 min", not "600 s"' in model.prompts[-1]
    bot.close()
    plain_bot.close()


def again_page(web, model, decided, tool, reply) -> None:
    """Self-test, simulated lab: the same action again after it is done, rejected or failed; what the prompt says of the
    proposals; an answer that speaks of a proposal that does not exist."""
    wrong = "A transmission map has already been proposed. Please click the Approve button on the card."

    def say(message, *answers) -> dict:
        model.answers, model.prompts = list(answers), []
        r = web.post("/api/chat", json={"message": message}).json()
        assert not model.answers, "every scripted answer is used"
        return r
    now = lambda i=0: model.prompts[i].split("Proposals now:\n")[1].split("\n\nuser: ")[0]
    ask_map = lambda: say("Measure a map", tool("measure_map"), reply("I proposed a new map."))
    waiting = lambda: [p["id"] for p in web.get("/api/proposals").json()["pending"]]

    # Again after done, after Reject, after a failure (a target that is no number); not while one waits.
    ids = []
    for action in ("approve", "reject", "approve"):
        r = ask_map()
        assert now().startswith("No proposal is waiting, queued or running.") and r["notice"] == ""
        ids.append(r["tools"][0]["proposal"]["id"])
        assert now(1) == f"- proposal {ids[-1]}: Measure a new map of the sample (measure_map), waiting for Approve or Reject " \
                         "(new: you made it just now for this message)"
        assert decided(ids[-1], action, web)["state"] == {"approve": "done", "reject": "rejected"}[action]
    for _ in range(2):
        r = say("Set a warm target", tool("set_target", T="warm"), reply("I proposed the target."))
        assert now().startswith("No proposal is waiting")
        ids.append(r["tools"][0]["proposal"]["id"])
        assert decided(ids[-1], web=web)["state"] == "failed"
    print(f"again after done, rejected, failed: proposals {ids}")
    assert len(set(ids)) == 5 and not waiting()

    # "hold ..., Approve" in one message: one new proposal that waits, called once or twice; "I proposed", not "already".
    text, claim = "hold 19.5 for 10 minutes, Approve", ("There is already a proposal to hold the box at 19.5 °C for 10 min waiting "
                                                        "for approval.")
    args = dict(target=19.5, duration_s=600, controller="pid_kalman")
    calls = [tool("start_hold", **args), tool("start_hold", target=19.5, duration_s=600.0)]
    for n in (1, 2):
        r = say(text, *calls[:n], reply(claim))
        print(f"{n} call(s) in one message: {r['answer']}")
        assert r["answer"] == "I proposed to hold the box at 19.5 °C for 10 min. " + wording.USE_BUTTONS and r["notice"] == ""
        assert waiting() == [r["tools"][0]["proposal"]["id"]] and not any("same_as" in s for s in r["tools"])
        s = web.get("/api/status").json()
        assert not s["hold"]["running"] and s["busy"] is None, "the word Approve in a message approves nothing"
        assert say("approve")["answer"] == wording.USE_BUTTONS and len(waiting()) == 1
        # The same in a later message: now it is an older one.
        r = say(text, calls[0], reply(claim))
        assert r["answer"] == claim and "already waits" in r["notice"] and len(waiting()) == 1
        decided(waiting()[0], "reject", web)
    assert web.get("/api/status").json()["hold"]["text"] == "No hold is running", "no hold was ever started"

    # The wrong answer: corrected by the model; wrong twice: the keywords; no keyword command: said plainly.
    r = say("Measure a map", reply(wrong), tool("measure_map"), reply("I proposed a new map."))
    assert r["source"] == "ai" and r["answer"] == "I proposed a new map." and waiting() == [r["tools"][0]["proposal"]["id"]]
    assert wording.CORRECTION not in model.prompts[0] and model.prompts[1].endswith(wording.CORRECTION)
    # While it waits: no second one, and pointing to the button is right.
    assert "same_as" in say("Measure a map", tool("measure_map"), reply(wrong))["tools"][0]
    r = say("Measure a map", reply(wrong))
    assert r["answer"] == wrong and len(waiting()) == 1 and "(new:" not in model.prompts[0]
    decided(waiting()[0], web=web)
    r = say("Measure a map", reply(wrong), reply(wrong))
    print(f"wrong twice: {r['notice']} {r['answer']}")
    assert r["source"] == "keywords" and r["notice"] == wording.WRONG_CLAIM and waiting() == [r["tools"][0]["proposal"]["id"]]
    decided(waiting()[0], "reject", web)
    r = say("one more like before", reply(wrong), reply(wrong))
    print(f"wrong twice, no command: {r['answer']}")
    assert r["answer"] == wording.NOTHING_PROPOSED and not r["tools"] and not waiting()
    r = say("how is it, and a map", tool("get_status"), reply(wrong), reply(wrong))
    assert "Box temperature" in r["answer"] and r["answer"].endswith(wording.NOTHING_PROPOSED) and len(r["tools"]) == 1
    assert wrong not in str([m for m in web.get("/api/history").json()["history"][-6:]]), "a wrong answer is not kept"

    # Approval in general is not a claim.
    for message, answer in [("How does approval work?", "I propose the action and you press the Approve button on its card."),
                            ("What can you do?", "I can measure maps and focus. Actions that change something are only proposed "
                                                 "and run after you press Approve."),
                            ("Is something waiting?", "No proposal is waiting for approval.")]:
        r = say(message, reply(answer))
        assert r["answer"] == answer and r["source"] == "ai" and len(model.prompts) == 1, message


def busy_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, simulated lab: the simulated labels, status while a slow action runs, one action at a time in one
    thread, an approval during a chat turn, a double approval, stop_hold beside a blocked queue."""
    from agents.core.lab_api import SimLab

    started, release, threads = threading.Event(), threading.Event(), []

    class SlowLab(SimLab):
        """The simulated lab whose map takes until release is set; remembers the threads of the optics calls."""
        def measure_map(self):
            threads.append(threading.get_ident())
            started.set()
            assert release.wait(20)
            return super().measure_map()

        def focus(self, point):
            threads.append(threading.get_ident())
            return super().focus(point)

    state, model = LabState(":memory:", check_same_thread=False), Script()
    lab = SlowLab(0, state=state, run_name="busy")
    bot = Chatbot(SafeLab(lab, "chatbot", MCP["role"]), state, "sim", model, "suggest", tmp, hold_dir=tmp / "holds")
    web = client(bot)

    def propose(name, **args) -> str:
        """A proposal by the scripted model; its id."""
        model.answers = [tool(name, **args), reply("Proposed.")]
        return web.post("/api/chat", json={"message": f"please {name}"}).json()["tools"][0]["proposal"]["id"]

    s = web.get("/api/status").json()
    rows = [value_of(s, label) for label in ("Box temperature", "Target", "Cooler duty")]
    print(f"simulated: {rows[0]['label']} {rows[0]['value']}, badge {s['banner']!r}, note {s['note']!r}")
    assert all("(simulated)" in r["label"] and not r["warn"] for r in rows) and s["banner"] == "SIMULATED LAB"
    assert s["note"] == wording.SIM_NOTE and value_of(s, "Map age")["value"] == "not measured yet"
    assert s["busy"] is None and "simulated lab" in bot.lab_text()

    # A slow map: the status comes at once, marked busy with its age; a focus waits its turn.
    map_id, focus_id = propose("measure_map"), propose("focus", point=5)
    answers = [web.post(f"/api/proposals/{map_id}/approve") for _ in range(2)]
    assert [a.status_code for a in answers] == [200, 409], "the second approval of a proposal does nothing"
    assert started.wait(5) and web.post(f"/api/proposals/{focus_id}/approve").json()["state"] == "queued"
    time.sleep(1.1)
    t0 = time.monotonic()
    s = web.get("/api/status").json()
    took = time.monotonic() - t0
    states = {p["id"]: p["state"] for p in s["proposals"]}
    print(f"status during a map: {1000 * took:.0f} ms, {s['busy']!r}, {s['age_s']:.1f} s old, proposals {states}")
    assert took < 0.5 and s["busy"] == "busy: measuring a map" and s["age_s"] > 1
    assert "ago" in value_of(s, "Box temperature")["value"] and states == {map_id: "running", focus_id: "queued"}
    t0 = time.monotonic()
    assert web.post("/api/stop_hold").json()["result"] == {"stopped": False, "running": False}
    assert time.monotonic() - t0 < 0.5, "stop_hold does not wait for the map"
    release.set()
    end = time.monotonic() + 20
    while bot.worker.busy and time.monotonic() < end:
        time.sleep(0.02)
    n_maps = state.query("SELECT COUNT(*) AS n FROM maps WHERE kind = 'measure'")[0]["n"]
    s = web.get("/api/status").json()
    print(f"after it: {[p['text'] for p in s['proposals']]}, maps {n_maps}, optics threads {len(set(threads))}")
    assert n_maps == 1 and all(p["state"] == "done" for p in s["proposals"]) and s["busy"] is None
    assert len(threads) == 2 and set(threads) != {threading.get_ident()} and len(set(threads)) == 1

    # An approval while the model thinks: the prompt of the turn keeps the chat before the message, once; a second
    # message meanwhile is refused; the next turn sees the approval.
    focus_id = propose("focus", point=6)
    refused = []

    class Approving(Script):
        """A model during whose first answer the user approves a proposal and sends another message."""
        def __call__(self, text):
            if not self.prompts:
                decided(focus_id, web=web)
                refused.append(web.post("/api/chat", json={"message": "second message"}).status_code)
            return super().__call__(text)
    bot.model = approving = Approving()
    approving.answers = [tool("get_status"), reply("first"), reply("second")]
    web.post("/api/chat", json={"message": "the first question"})
    web.post("/api/chat", json={"message": "the next question"})
    recent = lambda text: text.split("Recent chat:")[1].split("\n\nProposals now:")[0]
    prompts = approving.prompts
    print(f"approval during a turn: second message {refused}, the question in its own recent chat "
          f"{'the first question' in recent(prompts[1])}")
    assert refused == [409] and all(p.count("the first question") == 1 for p in prompts)
    assert recent(prompts[0]) == recent(prompts[1]) and "please focus" in recent(prompts[1])
    assert "approved: focus({'point': 6})" in recent(prompts[2]) and "user: the first question" in recent(prompts[2])
    assert "second message" not in prompts[2]

    # stop_hold beside a blocked queue; a hold asked for before the stop does not start after it.
    bot.model = model
    first, second = propose("start_hold", target=19.5, duration_s=MCP["max_hold_s"]), propose("start_hold", target=19.0,
                                                                                               duration_s=60)
    p = decided(first, web=web)
    assert p["state"] == "done" and web.get("/api/status").json()["hold"]["running"], p
    unblock = threading.Event()
    bot.worker.submit(lambda: unblock.wait(20), "a blocking job")
    web.post(f"/api/proposals/{second}/approve")
    t0 = time.monotonic()
    stopped = web.post("/api/stop_hold").json()
    took = time.monotonic() - t0
    print(f"stop with a blocked queue: {took:.2f} s, {stopped['text']} still queued behind: {bot.proposals[second]['state']}")
    assert stopped["result"]["stopped"] and stopped["result"]["cancelled"] and took < 3
    assert bot.proposals[second]["state"] == "queued" and bot.worker.busy == "a blocking job"
    unblock.set()
    while bot.worker.busy:
        time.sleep(0.02)
    s = web.get("/api/status").json()
    print(f"the queued hold: {bot.proposals[second]['text']}")
    assert bot.proposals[second]["state"] == "failed" and not s["hold"]["running"] and lab.box.manual_steps == 0
    assert state.query("SELECT COUNT(*) AS n FROM notes WHERE text LIKE 'tool stop_hold%'")[0]["n"] == 2, "stops are noted"

    # The end: a queued action is dropped, the lab is closed in the worker thread.
    closed, unblock = [], threading.Event()
    bot.close_lab = lambda: closed.append(threading.get_ident())
    last = propose("focus", point=7)
    bot.worker.submit(lambda: unblock.wait(20), "a blocking job")
    bot.decide(last, True)
    threading.Timer(0.3, unblock.set).start()
    bot.close()
    assert closed == [threads[0]] and len(threads) == 3, "the queued focus did not run, the lab closed in its thread"


def real_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, RealLab on the stand-in box (127.0.0.1) with the fake SLM and camera: labels, an old reading, a box that
    never answered, NaN / null / infinite values, polling next to missed reads, a hold with the stop button."""
    from real_lab import stand_in
    from real_lab.lab import RealLab

    state, servers, bots = LabState(":memory:", check_same_thread=False), [], []

    def real(box_C=22.4, writable=False, model=None, **settings):
        """(stand-in server, RealLab, chatbot, client)."""
        server, box_url, room_url = stand_in.start(box_C, 20.0, 23.0, 23.5, writable=writable)
        lab = RealLab(state, "chatbot_real_test", box_url=box_url, room_url=room_url, fake_hardware=True,
                      settings={"read_only": not writable, "timeout_s": 1.0, **settings},
                      hardware_settings={"slm_macro_grid": 4}, maps_dir=tmp / "maps")
        bot = Chatbot(SafeLab(lab, "chatbot", MCP["role"]), state, "real", model, human_mode("real"), tmp,
                      hold_dir=tmp / "holds", close_lab=lab.close)
        servers.append(server)
        bots.append(bot)
        return server, lab, bot, client(bot)
    notes = lambda: state.query("SELECT COUNT(*) AS n FROM notes")[0]["n"]

    # The box works: a live value, the fake optics on the badge, the labels, the results and in the prompt; read-only.
    model = Script()
    server, lab, bot, web = real(model=model, max_box_misses=3)
    s = web.get("/api/status").json()
    T = value_of(s, "Box temperature")
    print(f"real box: {s['banner']!r}, {T['label']} {T['value']}, read-only {s['read_only']}")
    assert s["banner"] == "REAL BOX, FAKE SLM AND CAMERA" in web.get("/").text and s["optics_fake"] and s["note"] == ""
    assert T == {"label": "Box temperature", "value": "22.40 °C", "warn": False}
    assert s["read_only"] and value_of(s, "Box writes")["value"] == "read-only"
    model.answers = [tool("measure_map"), tool("get_temperature"), reply("ok")]
    r = web.post("/api/chat", json={"message": "a map"}).json()
    assert "FAKE on this computer" in model.prompts[0] and "read-only" in model.prompts[0]
    assert "reading_old" not in r["tools"][1]["result"]
    p = decided(r["tools"][0]["proposal"]["id"], web=web)
    s = web.get("/api/status").json()
    print(f"fake optics: {p['plan']!r}: {p['text']}")
    assert p["state"] == "done" and "(fake optics)" in p["plan"] and "(fake optics)" in p["text"]
    assert all("(fake optics)" in value_of(s, label)["label"] or value_of(s, label)["value"] == "not measured yet"
               for label in ("Map age", "Last map check", "Last focus"))

    # The box is gone: the panel shows the old reading as old; polling counts no miss and writes no note; the tools mark
    # an old reading for the model, then (max_box_misses) give an error.
    server.box_down = True
    temperature = lambda: asyncio.run(bot.call("get_temperature", {}))
    ok, old = temperature()
    assert ok and old["reading_old"] and lab._box_reader.misses == 1
    before = notes()
    for _ in range(5):
        s = web.get("/api/status").json()
    T = value_of(s, "Box temperature")
    print(f"box down: {T['value']}; misses after 5 polls {lab._box_reader.misses}, new notes {notes() - before}")
    assert re.fullmatch(r"no answer from the box, last reading 22\.40 °C, \d+ s ago", T["value"]) and T["warn"]
    assert "ago" in value_of(s, "Target")["value"] and "ago" in value_of(s, "Cooler duty")["value"]
    assert lab._box_reader.misses == 1 and notes() == before
    model.answers = [tool("get_status"), tool("get_status"), reply("The box does not answer.")]
    r = web.post("/api/chat", json={"message": "how warm?"}).json()
    print(f"tools, box down: {r['tools'][0]['text']} | {r['tools'][1]['text']}")
    assert "reading_old" in model.prompts[-2] and r["tools"][0]["text"].startswith("No answer from the box, last reading")
    assert not r["tools"][1]["ok"] and r["tools"][1]["text"].startswith("No sensor data")
    s = web.get("/api/status").json()
    assert value_of(s, "Box temperature")["warn"]
    server.box_down = False
    assert not value_of(web.get("/api/status").json(), "Box temperature")["warn"], "live again"

    # A box that never answered, and one that sends no numbers: no number on the page, and the page still works.
    server, _, bot, web = real()
    server.box_down = True
    T = value_of(web.get("/api/status").json(), "Box temperature")
    assert T == {"label": "Box temperature", "value": "no sensor data", "warn": True}
    r = web.post("/api/chat", json={"message": "status"}).json()
    print(f"never answered: {T['value']}; {r['answer']}")
    assert "No sensor data" in r["answer"] and not re.search(r"\d °C", r["answer"])
    for value in (float("nan"), float("inf"), None):
        _, _, bot, web = real(value)
        answer = web.get("/api/status")
        r = web.post("/api/chat", json={"message": "status"})
        assert answer.status_code == r.status_code == 200 and "nan" not in r.json()["answer"].lower()
        assert value_of(answer.json(), "Box temperature")["value"] == "no sensor data", value
        assert value_of(answer.json(), "Target")["value"] == "20.00 °C"
        assert "no sensor data" in r.json()["answer"].lower(), r.json()["answer"]
    print("NaN, infinite, null: no sensor data, status 200")

    # A hold on a writable stand-in: its progress on the page, polling beside it, the stop button gives the cooler back.
    server, lab, bot, web = real(writable=True)
    r = web.post("/api/chat", json={"message": "hold 22 60"}).json()
    p = decided(r["tools"][0]["proposal"]["id"], web=web)
    for _ in range(4):
        time.sleep(0.4)
        s = web.get("/api/status").json()
    print(f"hold on the stand-in: {p['text']} {s['hold']['text']}, progress {s['hold']['progress']:.3f}, misses "
          f"{lab._box_reader.misses}")
    assert s["hold"]["running"] and s["hold"]["progress"] > 0 and lab._box_reader.misses == 0 and not s["read_only"]
    stopped = web.post("/api/stop_hold").json()
    print(f"stop button: {stopped['text']}")
    assert stopped["result"]["cancelled"] and server.posts[-1][1]["duty"] == -1
    assert not web.get("/api/status").json()["hold"]["running"]
    for bot in bots:
        bot.close()
    assert bots[0].door._lab._slm is None, "the SLM is closed at the end"
    for server in servers:
        server.shutdown()
        server.server_close()


def lab_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test of the lab switch with stand-in devices only (a box on 127.0.0.1, an SLM and a camera that are objects of
    this test): what is missing, another program, the question, labels, no mixing in either direction, lost devices."""
    import subprocess
    import sys

    from real_lab import hardware, stand_in

    device_lock.FILE = tmp / "devices.lock"               # never the real lock

    opened, gone = [], {"camera": False, "SLM": False}

    class Device:
        """A stand-in that the lab takes for a real device: the fake one behind it, and it can be lost."""
        def __init__(self, kind, inner):
            self.kind, self.inner = kind, inner

        def __getattr__(self, name):
            if gone[self.kind] and name in ("show", "grab"):
                raise hardware.HardwareError({"camera": "camera grab failed: OSError: device gone",
                                              "SLM": "SLM Write_image (returned 0) failed: no SDK message"}[self.kind])
            return getattr(self.inner, name)

        def open(self):
            opened.append(self.kind)
            self.inner.open()
            return self

    def slm_device(fake, s):
        assert fake is False, "the switch must ask for the real SLM"
        return Device("SLM", hardware.FakeSLM(s))

    def camera_device(fake, slm, s):
        assert fake is False, "the switch must ask for the real camera"
        return Device("camera", hardware.FakeCamera(slm.inner, s))
    real_devices = hardware.SLM, hardware.Camera
    hardware.SLM, hardware.Camera = slm_device, camera_device

    server, box_url, room_url = stand_in.start(22.4, 20.0, 23.0, 23.5, writable=True)
    state, missing, in_use = LabState(":memory:", check_same_thread=False), [], []
    labs = Labs(state, box_url, room_url, optics=lambda: list(missing), in_use=lambda: in_use[0] if in_use else None,
                real=dict(settings={"read_only": False, "timeout_s": 1.0}, hardware_settings={"slm_macro_grid": 4}, maps_dir=tmp / "maps"))
    model, raw = Script(), labs.make("sim")
    bot = Chatbot(SafeLab(raw, "chatbot", MCP["role"]), state, "sim", model, human_mode("sim"), tmp, hold_dir=tmp / "holds", labs=labs)
    web = client(bot)
    status = lambda: web.get("/api/status").json()
    go = lambda lab, confirmed=False: web.post("/api/lab", json={"lab": lab, "confirmed": confirmed}).json()

    def say(message, *answers):
        model.answers = list(answers)
        return web.post("/api/chat", json={"message": message}).json()
    untouched = lambda: not server.posts and not opened
    try:
        assert status()["lab"] == "sim" and status()["banner"] == "SIMULATED LAB" and "real box" not in str(status()["panel"])

        # Something is missing or in use: said in plain words, still simulated, nothing touched, also with "confirmed".
        both = "the camera and SLM are not connected to this computer"
        for problems, down, used, text in [
                ([both], False, None, f"Can't use the real lab: {both}."),
                ([both], True, None, f"Can't use the real lab: the box does not answer; {both}."),
                ([], True, None, "Can't use the real lab: the box does not answer."),
                ([], False, "an agent run is using the devices", "Can't use the real lab: an agent run is using the devices."),
]:
            missing[:], server.box_down, in_use[:] = problems, down, [used] if used else []
            for confirmed in (False, True):
                r = go("real", confirmed)
                assert r["changed"] is False and r["text"] == text and "ask" not in r, r
            print(f"not switched: {r['text']}")
            assert status()["lab"] == "sim" and untouched() and web.get("/api/history").json()["history"][-1]["text"] == text
        missing[:], server.box_down, in_use[:] = [], False, []
        # The box in manual cooler power, and another program with the device lock (a real second process), until it dies.
        put = lambda duty: urllib.request.urlopen(urllib.request.Request(
            box_url.rsplit("/api/", 1)[0] + REAL_BOX["output_path"],
            data=json.dumps({"duty": duty, "timeout_s": 10}).encode()), timeout=5).read()
        put(300)
        r = go("real", True)
        print(f"not switched: {r['text']}")
        assert "manual cooler power" in r["text"] and status()["lab"] == "sim"
        put(-1)
        server.posts.clear()
        labs.in_use = Labs(state).in_use                  # the real check
        other = subprocess.Popen([sys.executable, "-c", "import sys; from real_lab import device_lock as d; d.start(); "
                                  "print('has it', flush=True); sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 env={**os.environ, "DEVICE_LOCK_FILE": str(device_lock.FILE)}, text=True)
        other.stdout.readline()
        look, labs.in_use = labs.in_use, lambda: None     # also if the program starts after the check
        late = go("real", True)
        labs.in_use = look
        for r in (go("real"), late):
            print(f"not switched: {r['text']}")
            assert f"in use by -c (process {other.pid}) since 20" in r["text"] and status()["lab"] == "sim" and untouched()
        other.kill()
        other.communicate()
        assert labs.problems() == [], "a crash of the other program frees the devices"
        no_box = Labs(state, box_url, room_url, optics=lambda: [])
        no_box.box_url = ""
        assert "BOX_URL" in no_box.problems()[0]

        # Text and the AI cannot switch: answered without the AI; an invented tool does nothing; there is no laser tool.
        calls = len(model.prompts)
        r = say("Switch to the real lab")
        assert r["answer"] == wording.USE_SWITCH and len(model.prompts) == calls and status()["lab"] == "sim"
        r = say("do it", tool("switch_lab", lab="real"), reply("I can't."))
        names = " ".join(asyncio.run(bot.tools()))
        assert r["tools"][0]["ok"] is False and status()["lab"] == "sim" and "laser" not in names and "switch" not in names
        assert "only the switch at the top" in model.prompts[-1] and "laser" in model.prompts[-1]

        # The simulated lab gets a map, a focus and a waiting proposal.
        r = say("map and focus", tool("measure_map"), tool("focus", point=5), tool("set_target", T=19.25), reply("SIMSECRET 19.77 °C"))
        map_p, focus_p, waiting_p = (s["proposal"] for s in r["tools"])
        assert all(p["lab"] == "Simulated lab" for p in (map_p, focus_p, waiting_p))
        decided(map_p["id"], web=web)
        decided(focus_p["id"], web=web)
        assert status()["status"]["map_age_s"] is not None and status()["status"]["last_eta"] is not None

        # Found: only the question; then an action, a queued one and a hold stand in the way.
        r = go("real")
        print(f"asked: {r['ask']}")
        assert r["ask"] == ("Switch to the REAL lab? Approved actions will move real devices. Close Blink and any other lab "
                            "software first.") and not r["changed"]
        names, DEVICE_LOCK["other_programs"] = DEVICE_LOCK["other_programs"], ["no-such-program-xyz"]
        assert go("real")["ask"] == wording.ASK_REAL, "with names in config.py they are looked for instead"
        DEVICE_LOCK["other_programs"] = names
        assert status()["lab"] == "sim" and untouched() and bot.pending, "the question changes nothing"
        inside, leave = threading.Event(), threading.Event()
        job = bot.worker.submit(lambda: (inside.set(), leave.wait(20)), "measuring a map")
        inside.wait(10)
        r = go("real", True)
        leave.set()
        job.result(10)
        assert "an action is running (measuring a map)" in r["text"] and status()["lab"] == "sim", r
        info, bot.server.hold_info = bot.server.hold_info, lambda: {"running": True, "target": 20.0, "duration_s": 60}
        r = go("real", True)
        bot.server.hold_info = info
        assert "a hold is running" in r["text"] and status()["lab"] == "sim", r
        assert bot._turn.acquire(blocking=False)
        r = web.post("/api/lab", json={"lab": "real", "confirmed": True})
        bot._turn.release()
        assert r.status_code == 409 and untouched()
        make, labs.make = labs.make, lambda lab: 1 / 0             # the lab cannot be started: the old one stays
        r = go("real", True)
        labs.make = make
        assert "could not be started" in r["text"] and "ZeroDivisionError" in r["error"] and status()["lab"] == "sim" and bot.pending
        # Approve while the lab is being switched is refused.
        inside.clear()
        leave.clear()
        labs.make = lambda lab: (inside.set(), leave.wait(20), make(lab))[2]
        answers = []
        thread = threading.Thread(target=lambda: answers.append(go("real", True)))
        thread.start()
        inside.wait(10)
        r = client(bot).post(f"/api/proposals/{waiting_p['id']}/approve")
        assert r.status_code == 409 and r.json()["error"] == wording.SWITCHING
        leave.set()
        thread.join(30)
        labs.make = make
        print(f"switched: {answers[0]['text']}")

        assert device_lock._info()["pid"] == os.getpid() and device_lock._users == 1, "the real lab holds the lock"
        # In the real lab: red label, no simulated word, nothing of the simulated lab, nothing opened or set by the switch.
        s = status()
        assert answers[0]["changed"] and s["lab"] == "real" and s["banner"] == "REAL LAB" and s["human_mode"] == "suggest"
        assert "simulated" not in str(s["panel"]).lower() and "fake" not in str(s["panel"]).lower() and s["note"] == s["lost"] == ""
        assert (s["status"]["kalman"], s["status"]["target"]) == (22.4, 20.0) and untouched()
        assert s["status"]["map_age_s"] is s["status"]["last_check"] is s["status"]["last_eta"] is None and bot.door is not raw
        assert 'class="real"' in web.get("/").text
        old = next(p for p in s["proposals"] if p["id"] == waiting_p["id"])
        assert old["state"] == "cancelled" and old["text"] == wording.CANCELLED and not s["pending"]
        assert web.post(f"/api/proposals/{old['id']}/approve").status_code == 409
        # Even a proposal that wrongly still waits, or was already queued, never runs in the other lab.
        stale = bot.proposals[old["id"]]
        stale["state"] = "waiting"
        assert web.post(f"/api/proposals/{old['id']}/approve").status_code == 409 and stale["state"] == "cancelled"
        stale["state"] = "queued"
        bot.worker.submit(lambda: bot._run_proposal(stale, bot._stops)).result(10)
        assert stale["state"] == "cancelled" and untouched(), "a simulated proposal reached the real lab"
        r = say("how is it?", reply("Fine."))
        assert "SIMSECRET" not in model.prompts[-1] and "Say \"simulated\"" not in model.prompts[-1] and "REAL box" in model.prompts[-1]
        r = say("focus", tool("focus", point=5), reply("I proposed it."))
        p = decided(r["tools"][0]["proposal"]["id"], web=web)
        assert p["lab"] == "Real lab" and p["state"] == "failed" and "no map yet" in p["text"], "the simulated map is not used"

        # An approved map opens the stand-in devices; then each device is lost: said, no simulated value, still real.
        r = say("map", tool("measure_map"), reply("I proposed it."))
        p = decided(r["tools"][0]["proposal"]["id"], web=web)
        s = status()
        assert p["state"] == "done" and p["lab"] == "Real lab" and opened == ["SLM", "camera"] and s["status"]["map_age_s"] is not None, p
        assert value_of(s, "SLM and camera")["value"] == "real" and "fake" not in p["text"]
        for device in ("camera", "SLM"):
            gone[device] = True
            r = say("check", tool("check_map"), reply("I proposed it."))
            p, s = decided(r["tools"][0]["proposal"]["id"], web=web), status()
            print(f"{device} lost: {p['text']} | {s['lost']}")
            assert p["text"].startswith(f"Not done: the {device} does not answer") and f"the {device} does not answer" in s["lost"]
            assert s["lab"] == "real" and s["status"]["last_check"] is None
            gone[device] = False
        decided(say("check", tool("check_map"), reply("ok"))["tools"][0]["proposal"]["id"], web=web)
        assert status()["lost"] == "" and status()["status"]["last_check"] is not None
        server.box_down = True
        s = status()
        T = value_of(s, "Box temperature")["value"]
        print(f"box lost: {T} | {s['lost']}")
        assert T.startswith("no answer from the box, last reading 22.40") and "the box does not answer" in s["lost"]
        assert s["lab"] == "real" and "simulated" not in str(s["panel"]).lower()
        server.box_down = False

        # A real hold stands in the way too; back in the simulated lab the devices are closed and nothing real is left.
        r = say("hold", tool("start_hold", target=22, duration_s=60), reply("I proposed it."))
        decided(r["tools"][0]["proposal"]["id"], web=web)
        r = go("sim")
        assert "a hold is running" in r["text"] and status()["lab"] == "real", r
        web.post("/api/stop_hold")
        real_p = say("target", tool("set_target", T=21), reply("REALSECRET"))["tools"][0]["proposal"]
        real_lab, posts = bot.door._lab, len(server.posts)
        r = go("sim")
        s = status()
        print(f"back: {r['text']}")
        assert r["changed"] and s["lab"] == "sim" and s["status"]["map_age_s"] is None and s["status"]["kalman"] != 22.4
        assert real_lab._slm is None and real_lab._camera is None, "the SLM and camera are released"
        assert device_lock._users == 0 and device_lock.holder() is None, "other programs may use the devices again"
        assert web.post(f"/api/proposals/{real_p['id']}/approve").status_code == 409 and len(server.posts) == posts
        say("and now?", reply("Fine."))
        assert "REALSECRET" not in model.prompts[-1]
        runs = [r["name"] for r in state.query("SELECT name FROM runs ORDER BY id")]
        assert runs == [SETTINGS["run_name"], SETTINGS["real_run_name"], SETTINGS["run_name"]], runs
    finally:
        hardware.SLM, hardware.Camera = real_devices
        bot.close()
        server.shutdown()
        server.server_close()


def asyncio_run(coroutine):
    """Run one coroutine (self-test, outside the web app's loop)."""
    import asyncio
    return asyncio.run(coroutine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="local chat page for the lab")
    parser.add_argument("--test", action="store_true")
    options = parser.parse_args()
    self_test() if options.test else main()
