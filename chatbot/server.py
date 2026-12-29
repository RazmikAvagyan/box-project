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
session it was made in. No switch while an answer is made or an action or a hold runs. 
Laser (real lab only, chatbot/laser.py): switched by the person on the page, never by the AI, which has no laser tool and does not
see these messages. "Turn on the laser" makes a card with a tick box; the Laser off button and "laser off" work at once.
A lost device is said on the page; the real lab never falls back to simulated values.
The box's own control: set_mode and set_pid (the MCP tool set_control is not offered, CHATBOT hidden_tools). A set_pid card
shows old and new values; if the box's values changed since, nothing is sent. After every write the box is read again
(Lab.confirm); a value that is not there makes the card "failed" with what the box shows. Nothing is sent twice.
AI: CHATBOT provider / model (or the menu's choice) with the key from .env; per user message the model answers or calls one tool at a time
(at most max_tool_calls), seeing each result. A timeout, 503 or 504 is tried once more. No key or a failed call: keyword
commands (status, map, check, focus [point], hold <T> [time], stop, target, mode, kp / ki / kd, and the page's example sentences); the page says why in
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
Chats (chatbot/chats.py): saved after every message; one is open, for all browser tabs. A chat belongs to the lab it was started in:
in the other lab it can only be read. Opening another one ends its waiting cards ("expired"); a running action or hold goes on and
its result goes into its own chat. The model sees only the open chat; what was written before it was opened is marked (old).
Laser off and the Stop hold button work in every chat. A new program start opens a new chat; old cards are only history.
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
from chatbot import picture, wording
from chatbot.chats import Chat, Chats
from chatbot.labs import Labs
from chatbot.laser import ASKED, HOW, NO_LASER, REMINDER, USE_CARD, LaserControl, command, no_port, open_port, short_waits
from chatbot.models import PROVIDERS, TEST_PROMPT, Models
from chatbot.wording import clean, rounded
from config import AI_BRAIN, CONTROLLER, DEVICE_LOCK, MCP, REAL_BOX, STATE, THERMOSTAT
from config import CHATBOT as SETTINGS
from env import load_env
from mcp_server.server import ROOT, build
from real_lab import device_lock

PAGE = Path(__file__).with_name("page.html")
KEYWORD_HELP = ("keyword commands: status | map | check | focus [point] | hold <target °C> [seconds] | stop | "
                "target <°C> | mode <off, pid or pid kalman> | kp, ki or kd <value>")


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
    for key in (*keys, *(os.environ.get(name) for name in (*AI_BRAIN["key_env"].values(), "BOX_KEY"))):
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
    focus [on / at] [point] [n], target <T>, mode <off / pid / pid kalman>, kp / ki / kd <value>, hold <T> [°C] [for] [time, s without a unit], "what is the status", "measure a map", each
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
    m = re.fullmatch(r"(?:set )?(?:the )?(?:box )?target(?: to)? (\d+(?:\.\d+)?)\s*(?:°?\s*c)?", text)
    if m:
        return [("set_target", {"T": float(m[1])})]
    m = re.fullmatch(r"(?:set )?(?:the )?(?:control )?mode(?: to)? (off|pid|pid ?[+_]? ?kalman)", text)
    if m:
        return [("set_mode", {"mode": "pid_kalman" if "kalman" in m[1] else m[1]})]
    m = re.fullmatch(r"(?:set )?(kp|ki|kd)(?: to)? (\d+(?:\.\d+)?)", text)
    if m:
        return [("set_pid", {m[1]: float(m[2])})]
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
                 hold_dir: str | Path = ROOT / CONTROLLER["out_dir"], close_lab=None, models: Models | None = None, labs: Labs | None = None,
                 laser_port=no_port):
        """lab: "sim" / "real" (shown on the page); model: the default model as a function or a scripted
        stand-in (None = keywords); models: the menu (None: without keys);
        mode: the human mode ("suggest" or "off"); close_lab: called in the worker thread at the end (SLM, camera);
        labs: makes the labs of the page's switch (None: no switch); laser_port: opens the laser's port (no_port: no laser)."""
        self.state, self.model, self.labs, self.hold_dir = state, model, labs, hold_dir
        self.models = models or Models({})
        self.using = self.models.default if model else None      # (provider, name) of the active model
        self.proposals, self.chats = {}, Chats(Path(log_dir) / SETTINGS["chats_file"])
        self.chat = self.chats.new(lab)             # the open chat; the others are only history
        self._stops = 0                             # stop_hold calls so far: a hold asked for before one never starts
        self._lock, self._turn = threading.Lock(), threading.Lock()
        self._switching, self.session = False, 0
        self._enter(door, lab, mode, close_lab)
        self._ids = itertools.count(1)
        self.log_path = Path(log_dir) / "actions.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.laser_control = LaserControl(lambda message, decision, result=None: self.log(message, "laser", {}, decision, result, "page"),
                                          laser_port, self._changed)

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
            self._readings = []                     # the graph: [time in s, box temperature, target] (None: no reading)
            self._optics_lost = None                # why the last map, check or focus failed, if a device was lost
            self.session += 1

    @property
    def history(self) -> list[dict]:
        """The messages of the open chat."""
        return self.chat.history

    def _say(self, message: dict, chat: Chat | None = None) -> None:
        """One more message in a chat (None: the open one), saved at once."""
        self.chats.add(chat or self.chat, message)

    def _changed(self, card: dict) -> None:
        """A card (proposal or laser) has changed: save its chat."""
        self.chats.save(self.chats.live.get(card["chat"]))

    def _open_chat(self, chat: Chat) -> None:
        """Make chat the open one. The waiting cards of the one before end; what is queued or runs goes on."""
        with self._lock:
            left = [p for p in self.pending if p["chat"] != chat.id]
            for p in left:
                p.update(state="expired", text=wording.LEFT)
            before, self.chat = self.chat, chat
        if before is not chat:
            self.laser_control.cancel_waiting(wording.LEFT, "expired")
            chat.old = len(chat.history)
        for p in left:
            self._changed(p)
            self.log(p["message"], p["tool"], p["args"], "expired, another chat opened", None, p["by"], p["model"])

    def _with_turn(self, change) -> tuple[dict, int]:
        """change() -> an error text or None, not while an answer is made or the lab is switched."""
        if not self._turn.acquire(blocking=False):
            return {"error": wording.CHAT_BUSY}, 409
        try:
            problem = change()
            return ({"error": problem}, 409) if problem else (self.open_chat, 200)
        finally:
            self._turn.release()

    def new_chat(self) -> tuple[dict, int]:
        """The page's New chat (an empty chat of this lab that is open stays)."""
        def change():
            if not self.chat.empty or self.chat.lab != self.lab:
                self._open_chat(self.chats.new(self.lab))
        return self._with_turn(change)

    def show_chat(self, cid: str) -> tuple[dict, int]:
        """Open a saved chat: only its messages; no lab, action, card or laser command is touched by it."""
        def change():
            chat = self.chats.get(cid)
            if chat is None:
                return wording.CHAT_GONE
            if chat is not self.chat:
                self._open_chat(chat)
        return self._with_turn(change)

    def delete_chat(self, cid: str) -> tuple[dict, int]:
        """Delete a saved chat for good, not while one of its actions, holds or laser commands runs. The log stays."""
        def change():
            self._finish_hold()
            hold = self._hold_card
            if (any(p["state"] in ("queued", "running") and p["chat"] == cid for p in self.active) or hold and hold["chat"] == cid
                    or any(c["state"] == "sending" and c["chat"] == cid for c in self.laser_control.cards.values())):
                return wording.CHAT_RUNS
            if cid == self.chat.id:
                self._open_chat(self.chats.new(self.lab))
            if not self.chats.delete(cid):
                return wording.NOT_SAVED
            self.proposals = {k: p for k, p in self.proposals.items() if p["chat"] != cid}
            self.laser_control.forget(cid)
        return self._with_turn(change)

    @property
    def open_chat(self) -> dict:
        """The open chat for the page; note: why nothing can be written in it now ("": it can)."""
        return {"id": self.chat.id, "title": self.chat.title, "lab": self.chat.lab,
                "note": "" if self.chat.lab == self.lab else wording.other_lab(self.chat.lab)}

    def _busy_reason(self) -> str | None:
        """Why the lab can't be switched now."""
        if self.server.hold_info()["running"]:
            return "a hold is running. Stop the hold first"
        if self.laser_control.switching_on:
            return "the laser is being switched on. Wait until the command is sent"
        if self.worker.busy or any(p["state"] in ("queued", "running") for p in self.active):
            return f"an action is running ({self.worker.busy or 'queued'}). Wait until it has finished"
        return None

    def _not_switched(self, lab: str, reasons: list[str], raw: str = "") -> tuple[dict, int]:
        """The lab stays: the answer for the page, a line in the chat and in the log."""
        text = wording.not_switched(lab, reasons)
        self.log("(lab switch)", "", {"lab": lab}, "lab not switched", raw or text, "page")
        self._say({"role": "assistant", "text": text, "error": raw, "page_only": True})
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
                    return {"changed": False, "ask": wording.ASK_REAL, "note": note}, 200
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
            self.laser_control.cancel_waiting(wording.CANCELLED)
            waiting = self.pending
            for p in waiting:
                p.update(state="cancelled", text=wording.CANCELLED)
                self._changed(p)
                self.log(p["message"], p["tool"], p["args"], "cancelled, lab switched", None, p["by"], p["model"])
            old_server, old_worker, old_close = self.server, self.worker, self.close_lab
            self._enter(door, lab, human_mode(lab), getattr(raw, "close", None))
            self._open_chat(self.chats.new(lab))    # a chat belongs to one lab: no temperature or map moves between them
            text = wording.switched(lab, len(waiting), REMINDER if self.laser_control.may_be_on else "")
            self.log("(lab switch)", "", {"lab": lab}, "lab switched", None, "page")
            self._say({"role": "assistant", "text": text, "page_only": True})
            old_server.shutdown_hold()
            error = await run_in_threadpool(old_worker.close, old_close)      # the real SLM and camera are released
            if error:
                self.log("(lab switch)", "", {"lab": lab}, "closing the lab before failed", raw_error(error), "page")
                problem = "The SLM or camera of the real lab could not be closed properly."
                self._say({"role": "assistant", "text": problem, "error": raw_error(error), "page_only": True})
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
            self._tools = {t.name: t for t in await self.server.list_tools() if t.name not in SETTINGS["hidden_tools"]}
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
        return next((p for p in same if not (name == "start_hold" and p["stops"] not in (None, self._stops))), None)

    def sentence(self, name: str, args: dict, ok: bool, value) -> str:
        """A tool result in plain words."""
        return wording.sentence(name, args, ok, value, self.lab, self.info["optics_fake"], self.box_mode)

    @property
    def box_mode(self) -> str | None:
        """The box's own control in the last status."""
        return (self._snapshot or ({}, 0))[0].get("mode")

    async def _gains_now(self) -> dict | None:
        """The box's PID values now (while an action runs: from the last status; they are checked again before sending)."""
        await self.status()
        status = self._snapshot[0] if self._snapshot else {}
        gains = {k: status.get(k) for k in wording.GAINS}
        return None if status.get("reading_error") or not all(map(wording.is_number, gains.values())) else gains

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
            before = None
            if name == "set_pid":                   # the card shows, and Approve sends, all three values
                given = {k: v for k, v in full.items() if v is not None}
                before = await self._gains_now()
                if not given or not all(map(wording.is_number, given.values())) or before is None:
                    why = ("the present PID values can't be read" if before is None else "a PID value was missing or had the wrong form: "
                           "validation error")
                    self.log(message, name, args, "not proposed", why, by)
                    return {"tool": name, "args": args, "ok": False, "result": why, "said": True,
                            "text": wording.PID_UNKNOWN if before is None else self.sentence(name, full, False, why)}
                args = full = {**before, **given}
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
            pid, plan = str(next(self._ids)), wording.plan(name, args, self.info["optics_fake"], before)
            self.proposals[pid] = {"id": pid, "chat": self.chat.id, "stops": None, "tool": name, "args": args, "message": message,
                                   "time": time.strftime("%H:%M:%S"), "plan": plan, "state": "waiting", "text": "",
                                   "session": self.session, "lab": wording.lab_name(self.lab, self.info["optics_fake"]),
                                   "result": None, "model": self.model_name, "by": by, "before": before,
                                   "note": wording.card_note(name, args, self.box_mode)}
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
            self._changed(p)
            return
        self._finish_hold()                         # the card of the hold before
        p["state"], self._approving = "running", p["tool"]
        self._changed(p)
        try:
            changed = p["before"] is not None and self._pid_changed(p["before"])
            ok, value = (False, changed) if changed else self._call(p["tool"], p["args"], stops)
        finally:
            self._approving = None
        unsure = ok and isinstance(value, dict) and value.get("confirmed") is False      # sent, but the box does not show it
        if self.lab == "real" and p["tool"] in wording.OPTICS_TOOLS:
            self._optics_lost = None if ok else wording.optics_lost(str(value))
        self.log(p["message"], p["tool"], p["args"], "approved, not confirmed" if unsure else "approved" if ok else "approved, failed", value, p["by"], p["model"])
        value = rounded(value)
        text = self.sentence(p["tool"], p["args"], ok, value)
        chat = self.chats.live.get(p["chat"])       # the chat where it was started, also if another one is open now
        if chat:
            self._say({"role": "lab", "decision": p["id"], "text": f"approved: {p['tool']}({p['args']}) -> {text}"}, chat)
        if ok and p["tool"] == "focus":
            p["picture"] = self._picture(p["args"], value)
        p.update(text=text, result=value, state="done" if ok and not unsure else "failed")
        self._changed(p)
        if ok and p["tool"] == "start_hold":
            self._hold_card = p

    def _picture(self, args: dict, value: dict) -> dict | None:
        """The picture for the card of a focus; None if there is none or it can't be made (the result is shown all the same)."""
        try:
            image = picture.for_card(self.door.focus_image(), int(args["point"]))
            return image and {**image, "note": wording.picture_note(value["eta"], self.lab, self.info["optics_fake"], image["divisor"])}
        except Exception as error:
            print(f"no picture for this focus ({type(error).__name__}: {error})")
            return None

    def _pid_changed(self, before: dict) -> str:
        """Worker thread, just before new PID values are sent: why not, if the box no longer has the card's old values."""
        with self.server.lab_lock:
            status = clean(self.door.read_status())
        now = {k: status.get(k) for k in wording.GAINS}
        if status.get("reading_error"):
            return "box request failed: no answer before sending, nothing was sent"
        return "" if now == before else f"the PID values changed after the card was made: {before} then, {now} now"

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
            chat = self.chats.live.get(p["chat"])
            if chat:
                self._say({"role": "lab", "decision": p["id"], "text": text}, chat)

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
            self._changed(p)
            self.worker.submit(lambda: self._run_proposal(p, stops), wording.doing(p["tool"]))
        else:
            p["text"] = "Rejected, nothing was run."
            self.log(p["message"], p["tool"], p["args"], "rejected", None, p["by"], p["model"])
            self._say({"role": "lab", "decision": pid, "text": f"rejected: {p['tool']}({p['args']}), nothing was run"},
                      self.chats.live.get(p["chat"]))
        return {"id": pid, "approved": approve, "state": "queued" if approve else "rejected"}

    async def stop_button(self) -> dict:
        """The page's Stop hold button: at once, no approval, no AI."""
        chat = self.chat
        ok, value = await self.call("stop_hold", {})
        self.log("(Stop hold button)", "stop_hold", {}, "run", value, "page")
        text = self.sentence("stop_hold", {}, ok, value)
        self._say({"role": "lab", "text": f"Stop hold button: {text}"}, chat)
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
        old = {id(m) for m in self.history[:self.chat.old]}
        lines += [f"{m['role']}{' (old)' if id(m) in old else ''}: {m['text']}" for m in recent]
        if any(id(m) in old for m in recent):
            lines += ["", wording.OLD_LINES]
        new = [s["proposal"]["id"] for s in steps if "proposal" in s]
        mine = [p for p in self.active if p["chat"] == self.chat.id]
        lines += ["", wording.proposals_now(mine, new)] + (["The lab is busy now with an action that was started in another chat."]
                                                           if len(mine) < len(self.active) else [])
        lines += ["", f"user: {message}"]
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
        self._say({"role": "assistant", "text": answer, "tools": steps, "notice": notice, "error": error})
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
                self._say({"role": "assistant", "text": text, "error": raw, "page_only": True})
                return {"changed": False, "text": text, "error": raw}, 200
            self.model, self.using = model, (provider, name)
            self.log("(model menu)", "", {"model": name}, "model changed", None, "page")
            return {"changed": True, "text": f"{name} is active from the next message on."}, 200
        finally:
            self._turn.release()

    async def turn(self, message: str) -> dict | None:
        """One user message; None if another one is still being answered. A laser message never waits for another answer."""
        wish = command(message)
        if wish:
            return await self._laser_message(message, wish)
        if not self._turn.acquire(blocking=False):
            return None
        try:
            return await self._answer_message(message)
        finally:
            self._turn.release()

    async def _laser_message(self, message: str, wish: str) -> dict:
        """A message about switching the laser, answered by this program: the AI never sees it."""
        chat, card = self.chat, None
        self._say({"role": "user", "text": message, "page_only": True}, chat)
        raw, real = "", self.lab == "real" and not self._switching
        if wish == "off" and (self.lab == "real" or self.laser_control.may_be_on):
            result = await self._laser_off(message)
            text, raw = result["text"], "" if result["ok"] else result["raw"]
        elif self.lab != "real":
            text = f"{NO_LASER} Nothing was sent." + (f" {REMINDER}" if self.laser_control.may_be_on else "")
        elif wish == "on" and real:
            card = self.laser_control.ask(message, chat.id)
            text = ASKED.format(SETTINGS["laser_card_s"])
        else:
            text = wording.SWITCHING if wish == "on" else f"{HOW} {self.laser_control.text()}."
        if wish != "off" or not text.startswith(("Command", "The command")):
            self.log(message, "laser", {}, f"laser message ({wish})", text, "page")
        more = {"laser_card": card} if card else {}
        self._say({"role": "assistant", "text": text, "error": raw, "page_only": True, **more}, chat)
        return {"answer": text, "tools": [], "source": "page", "notice": "", "error": raw, **more}

    async def _laser_off(self, message: str) -> dict:
        """Off at once, beside everything else; a closed page does not cancel it."""
        return await asyncio.shield(asyncio.wrap_future(self.laser_control.off(message)))

    async def laser_button(self) -> tuple[dict, int]:
        """The page's Laser off button."""
        if self.lab != "real" and not self.laser_control.may_be_on:
            return {"error": NO_LASER}, 409
        chat = self.chat
        result = await self._laser_off("(Laser off button)")
        self._say({"role": "lab", "text": f"Laser off button: {result['text']}", "page_only": True}, chat)
        return result, 200

    def laser_approve(self, cid: str, ticked) -> tuple[dict, int]:
        """Approve on the laser card."""
        return self.laser_control.approve(cid, ticked, self.lab == "real" and not self._switching)

    async def _answer_message(self, message: str) -> dict:
        """The model answers or calls tools (at most max_tool_calls), else the keywords."""
        self._finish_hold()
        # The open chat before this message, kept for the whole turn: an approval meanwhile adds its line to the history.
        recent = [m for m in self.history if not m.get("page_only")][-SETTINGS["history_messages"]:]
        self._say({"role": "user", "text": message})
        if is_decision(message):
            if self.laser_control.waiting:
                return self._answer(USE_CARD, [], "page")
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
        info, rows = None, []
        try:
            with server.lab_lock:
                status = clean(door.read_status())
                if self.lab == "sim" and self.door is door:      # simulated time jumps with an action: its rows are in the lab database
                    rows = self.state.query("SELECT t_s, kalman, target FROM temperatures WHERE run_id = ? AND t_s >= ? ORDER BY t_s",
                                            (door.run_id, status["time_s"] - 60 * SETTINGS["graph_min"]))
            info = door.info()
        except Exception as error:
            status = {"error": f"{type(error).__name__}: {error}"}
        with self._lock:
            if self.door is door:
                self.info, self._snapshot = info or self.info, (status, time.monotonic())
                self._add_reading(status, clean([list(row.values()) for row in rows]))

    def _add_reading(self, status: dict, rows: list) -> None:
        """This reading in the graph's list. Simulated lab: the list is the rows of the lab database and this reading."""
        live = status.get("reading_error") is None and wording.is_number(status.get("kalman"))
        reading = [status.get("kalman"), status.get("target")] if live else [None, None]
        if self.lab == "sim":
            if live:
                step = 1 + len(rows) // SETTINGS["graph_points"]
                self._readings = [r for r in rows[::-1][::step][::-1] if r[0] < status["time_s"]] + [[status["time_s"], *reading]]
            return
        now, seen = time.time(), self._readings
        # At most one per page refresh (it is read faster during a hold): the newest one takes the place of the one before.
        if len(seen) > 1 and live and seen[-1][1] is not None and now - seen[-2][0] < SETTINGS["status_refresh_s"]:
            seen.pop()
        self._readings = [r for r in seen if r[0] > now - 60 * SETTINGS["graph_min"]] + [[now, *reading]]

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
        return {"chat": self.open_chat, "chats": self.chats.version, "chats_problem": self.chats.problem,
                "lab": self.lab, "banner": wording.banner(self.lab, self.info["optics_fake"]),
                "note": wording.SIM_NOTE if self.lab == "sim" else "", "optics_fake": self.info["optics_fake"],
                "read_only": self.info["box_read_only"], "human_mode": self.mode, "ai": self.model_name,
                "models": {"menu": self.models.menu(), "active": self.using, "default": self.models.default},
                "lost": wording.lost_text(self.lab, status, self._optics_lost), "switch": self.labs is not None,
                "laser": self.laser_control.status(self.lab == "real"),
                "busy": busy and f"busy: {busy}", "age_s": age, "status": status, "hold": hold,
                "graph": {"readings": [[r[0], *(v if v is None else round(v, 3) for v in r[1:])] for r in self._readings], "gap_s": SETTINGS["graph_gap_s"], "minutes": SETTINGS["graph_min"],
                          "now": self._readings[-1][0] if self.lab == "sim" and self._readings else time.time()},
                "panel": wording.panel(self.lab, status, age, bool(busy) and age >= 1, self.info, self.mode),
                "proposals": list(self.proposals.values()), "pending": self.pending}

    def close(self) -> None:
        """The end: stop a hold, drop what is queued, wait for the running action, close the SLM and camera (in the
        thread that used them)."""
        self.laser_control.close()
        self._stops += 1                            # a hold that is just starting stops itself
        self.worker.closing = True
        self.server.shutdown_hold()
        if self.worker.busy:
            print(f"waiting for the running action to end ({self.worker.busy})")
        self.worker.close(self.close_lab)
        self._finish_hold()                         # its end is saved in its chat
        self.chats.close()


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
        html = PAGE.read_text(encoding="utf-8")
        for name, value in {"TOKEN": token, "LAB": bot.lab, "BANNER": wording.banner(bot.lab, bot.info["optics_fake"]),
                            "REFRESH_MS": int(1000 * SETTINGS["status_refresh_s"]),
                            "BUSY_REFRESH_MS": int(1000 * SETTINGS["busy_refresh_s"]),
                            "FINISHED_SHOWN": SETTINGS["finished_shown"], "DELETE_CHAT": wording.DELETE_CHAT}.items():
            html = html.replace("{{" + name + "}}", str(value))
        return HTMLResponse(html)

    async def health(request: Request):
        return answer({"ok": True, "lab": bot.lab})

    async def chat(request: Request):
        asked = await request.json()
        message = str(asked.get("message", "")).strip()
        if not message:
            return answer({"error": "empty message"}, 400)
        # The page sends laser_only while another answer is made: a normal message must then never start.
        wish = command(message)
        if wish != "off":                           # "laser off" works in every chat and from every tab
            if asked.get("chat", bot.chat.id) != bot.chat.id:
                return answer({"error": wording.OTHER_CHAT}, 409)
            if bot.open_chat["note"]:
                return answer({"error": bot.open_chat["note"]}, 409)
        result = None if asked.get("laser_only") and wish is None else await bot.turn(message)
        return answer({"error": "still answering the previous message or testing a model"}, 409) if result is None else answer(result)

    async def status(request: Request):
        return answer(await bot.status())

    async def history(request: Request):
        return answer({"history": bot.history, "chat": bot.open_chat})

    async def chats(request: Request):
        return answer({"chats": bot.chats.list(), "version": bot.chats.version, "problem": bot.chats.problem})

    async def new_chat(request: Request):
        return answer(*bot.new_chat())

    async def open_chat(request: Request):
        return answer(*bot.show_chat(request.path_params["cid"]))

    async def rename_chat(request: Request):
        ok = bot.chats.rename(request.path_params["cid"], str((await request.json()).get("title", "")))
        return answer({"ok": ok} if ok else {"error": "The chat was not renamed."}, 200 if ok else 409)

    async def delete_chat(request: Request):
        return answer(*bot.delete_chat(request.path_params["cid"]))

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

    async def laser_off(request: Request):
        return answer(*await bot.laser_button())

    async def laser_approve(request: Request):
        return answer(*bot.laser_approve(request.path_params["cid"], (await request.json()).get("ticked")))

    async def laser_reject(request: Request):
        return answer(*bot.laser_control.reject(request.path_params["cid"]))

    def decision(approve: bool):
        async def run(request: Request):
            result = bot.decide(request.path_params["pid"], approve)
            return answer(result or {"error": "no such proposal"}, 404 if result is None else 409 if "error" in result else 200)
        return run

    return LocalOnly(Starlette(routes=[
        Route("/", page), Route("/health", health), Route("/api/chat", chat, methods=["POST"]),
        Route("/api/status", status), Route("/api/history", history), Route("/api/proposals", proposals),
        Route("/api/chats", chats), Route("/api/chats/new", new_chat, methods=["POST"]),
        Route("/api/chats/{cid}/open", open_chat, methods=["POST"]), Route("/api/chats/{cid}/rename", rename_chat, methods=["POST"]),
        Route("/api/chats/{cid}/delete", delete_chat, methods=["POST"]),
        Route("/api/model", choose_model, methods=["POST"]), Route("/api/models/refresh", refresh_models, methods=["POST"]),
        Route("/api/lab", switch_lab, methods=["POST"]), Route("/api/stop_hold", stop_hold, methods=["POST"]),
        Route("/api/laser/off", laser_off, methods=["POST"]),
        Route("/api/laser/{cid}/approve", laser_approve, methods=["POST"]), Route("/api/laser/{cid}/reject", laser_reject, methods=["POST"]),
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
                  close_lab=getattr(raw, "close", None), models=models, labs=labs, laser_port=open_port)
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

    from box_simulation.thermostat import pid_gains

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
        lab = Labs(state).make("sim")
        return Chatbot(SafeLab(lab, "chatbot", MCP["role"]), state, "sim", model, "suggest", tmp.name,
                       hold_dir=Path(tmp.name) / "holds")

    bot = bot_for(model)
    local = dict(base_url=f"http://127.0.0.1:{SETTINGS['port']}", client=("127.0.0.1", 50000))
    web = TestClient(make_app(bot, token), headers={"x-chatbot-token": token}, **local)
    log = lambda: [json.loads(line) for line in bot.log_path.read_text().splitlines()]

    assert web.get("/health").json() == {"ok": True, "lab": "sim"}
    html = web.get("/").text
    assert '<html lang="en" data-theme="dark">' in html and html.index("dataset.theme") < html.index("<style>")   # no flash
    assert "://" not in html.replace("http://www.w3.org/2000/svg", "") and "showModal" not in html       # nothing from the internet; no question blocks Laser off
    read_text = Path.read_text                  # as on Windows, where a file read without an encoding is taken as cp1252
    Path.read_text = lambda self, encoding=None, errors=None: read_text(self, encoding or "cp1252", errors)
    try:
        windows = web.get("/").text
    finally:
        Path.read_text = read_text
    assert windows == html and "°C" in html and "Â" not in html, "the page is read as UTF-8 on every computer"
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

    # The simulated lab runs the PID MCP pid; set_pid changes it and brings it back.
    gains = {**THERMOSTAT, **pid_gains(MCP["pid"])}
    start = [f"{gains[k]:g}" for k in ("Kp", "Ki", "Kd")]
    shown = lambda: value_of(web.get("/api/status").json(), "Kp, Ki, Kd")["value"]
    assert shown() == ", ".join(start), shown()
    for kp in ("300", start[0]):
        model.answers = [tool("set_pid", kp=float(kp)), reply("I proposed it.")]
        p = decided(web.post("/api/chat", json={"message": "change Kp"}).json()["tools"][0]["proposal"]["id"])
        print(f"simulated PID: {p['plan']}: {p['text']}")
        assert p["state"] == "done" and shown() == ", ".join([kp, *start[1:]]), p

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
    assert not any("simulated" in r["label"] or r["warn"] for r in rows) and s["banner"] == "SIMULATED LAB"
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


def control_page(real, decided, model, tool, reply) -> None:
    """Self-test, RealLab on a writable stand-in box: target, mode, PID values and manual power, each with a card and
    checked by reading the box again; values that did not change; a lost answer; other values since the card."""
    server, lab, bot, web = real(writable=True, model=model)
    sent = lambda: [(path.rsplit("/", 1)[1], body) for path, body in server.posts]

    def propose(name, **args) -> dict:
        model.answers = [tool(name, **args), reply("I proposed it.")]
        server.posts.clear()
        step = web.post("/api/chat", json={"message": f"please {name}"}).json()["tools"][0]
        assert server.posts == [], "nothing is sent before Approve"
        return step.get("proposal") or step
    row = lambda label: value_of(web.get("/api/status").json(), label)["value"]
    assert row("Box's own control") == "PID + Kalman" and row("Kp, Ki, Kd") == "200, 4, 40"
    assert "set_control" not in asyncio.run(bot.tools()), "the chat offers set_mode only"
    asked = propose("set_control", on=False)
    assert asked["ok"] is False and not bot.pending

    p = propose("set_pid", kp=300)
    assert p["plan"] == "Change the box's own PID values: Kp 200 -> 300, Ki 4, Kd 40" and "after a restart" in p["note"]
    p = decided(p["id"], web=web)
    print(f"{p['plan']}: {p['text']}")
    assert p["state"] == "done" and sent() == [("pid", {"kp": 300.0, "ki": 4.0, "kd": 40.0})] and row("Kp") == "300, 4, 40"
    p = propose("set_pid", ki=5)
    server.box["kd"] = 50                           # somebody changed it on the box's own page
    p = decided(p["id"], web=web)
    print(f"changed meanwhile: {p['text']}")
    assert p["state"] == "failed" and "changed after the card" in p["text"] and server.posts == []
    for args in ({"kp": 20000}, {}, {"kp": "fast"}):
        step = propose("set_pid", **args)
        assert step["ok"] is False and not bot.pending and step["text"].startswith("Not done: "), step
    assert propose("set_mode", mode="fast")["ok"] is False

    for name, args, path in [("set_target", {"T": 21.0}, ["set"]), ("set_mode", {"mode": "pid"}, ["mode"]), ("set_pid", {"kd": 45}, ["pid"]),
                             ("set_duty", {"duty": 100}, ["output"]), ("set_mode", {"mode": "off"}, ["mode", "output"])]:
        server.ignore = True                        # the box answers, but the value does not change
        p = decided(propose(name, **args)["id"], web=web)
        assert p["state"] == "failed" and p["text"].startswith("Not confirmed: the command was sent once, but the box shows"), p
        assert [s[0] for s in sent()] == path, "sent once"
        server.ignore = False
        p = decided(propose(name, **args)["id"], web=web)
        assert p["state"] == "done" and "it is there" in p["text"] and [s[0] for s in sent()] == path, p
    print(f"off: {p['note']} {p['text']}")
    assert sent()[-1][1]["duty"] == -1 and row("Box's own control") == "off"
    assert "nothing cools" in propose("start_hold", target=20, duration_s=60)["note"]
    server.lose = True                              # the command arrived, its answer did not
    p = decided(propose("set_target", T=20.5)["id"], web=web)
    assert p["state"] == "done" and len(server.posts) == 1
    server.ignore = True
    p = decided(propose("set_target", T=19.5)["id"], web=web)
    server.ignore = server.lose = False
    print(f"lost: {p['text']}")
    assert p["state"] == "failed" and "could not be confirmed" in p["text"] and len(server.posts) == 1
    server.box_down = True
    assert propose("set_pid", kp=250)["text"] == wording.PID_UNKNOWN
    server.box_down = False
    bot.model = None
    for text, call in {"Set Kp to 250": ("set_pid", {"kp": 250.0, "ki": 4.0, "kd": 45.0}), "mode PID + Kalman": ("set_mode", {"mode": "pid_kalman"}),
                       "target 20 °C": ("set_target", {"T": 20.0})}.items():
        p = web.post("/api/chat", json={"message": text}).json()["tools"][0]["proposal"]
        assert (p["tool"], p["args"]) == call, p


def chats_page(real, decided, model, tool, reply) -> None:
    """Self-test, saved chats on the stand-in box with a fake laser port: two chats, results in the right one, old cards, Stop
    and Laser off from every chat, a chat of the other lab, a restart, delete, the access rules."""
    sent, texts = [], lambda history: str([m["text"] for m in history])

    class Port:
        def write(self, data):
            sent.append(data)
            return len(data)

        def close(self):
            pass
    server, _, bot, web = real(writable=True, model=model, laser_port=Port)
    status = lambda web=web: web.get("/api/status").json()
    chats = lambda web=web: {c["id"]: c for c in web.get("/api/chats").json()["chats"]}
    post = lambda path, web=web, **body: web.post(path, json=body)
    read = lambda cid: Chats(bot.chats.path).get(cid).history          # what the file has now, as another program sees it
    old_card = lambda cid, i=0: [t["proposal"] for m in read(cid) for t in m.get("tools") or [] if "proposal" in t][i]

    def say(message, *answers, **more):
        model.answers = list(answers)
        return post("/api/chat", message=message, **more)

    def propose(message, name, **args) -> dict:
        return say(message, tool(name, **args), reply("I proposed it.")).json()["tools"][0]["proposal"]

    # Chat a: a card that waits, one that is queued; then chat b.
    before = len(chats())
    assert post("/api/chats/new").status_code == 200 and len(chats()) == before, "an empty chat is not listed"
    a = status()["chat"]["id"]
    left = propose("AAA set the target of the box to 21 degrees please", "set_target", T=21)
    first = next(iter(chats().values()))
    assert (first["id"], first["title"], first["lab"]) == (a, "AAA set the target of the box to 21\u2026", "real"), first
    queued, unblock = propose("AAA and 21.5", "set_target", T=21.5), threading.Event()
    bot.worker.submit(lambda: unblock.wait(20), "a blocking job")
    assert post(f"/api/proposals/{queued['id']}/approve").status_code == 200 and old_card(a, 1)["state"] == "failed", "saved while queued"
    post("/api/chat", message="turn on the laser")
    laser_before = status()["laser"]["text"]
    assert post("/api/chats/new").status_code == 200
    b = status()["chat"]["id"]
    assert b != a and post(f"/api/proposals/{left['id']}/approve").status_code == 409 and old_card(a)["state"] == "expired"
    assert post("/api/laser/1/approve", ticked=True).status_code == 409 and sent == []
    assert read(a)[-1]["laser_card"]["state"] == "expired" and status()["laser"]["text"] == laser_before
    say("BBB hello", reply("Hi."))
    assert "AAA" not in model.prompts[-1] and "Hi." not in texts(read(a)) and "another chat" in model.prompts[-1]
    assert post(f"/api/chats/{a}/delete").status_code == 409, "not while its action runs"
    unblock.set()
    while bot.worker.busy:
        time.sleep(0.02)
    assert status()["chat"]["id"] == b and old_card(a, 1)["state"] == "done" and "21.5" not in texts(read(b))
    assert "approved: set_target" in texts(read(a)) and [body for _, body in server.posts] == [{"target": 21.5}]
    print(f"a result of the chat before: {old_card(a, 1)['text']}")

    # A hold of chat a: goes on in b, stopped from b, its end is in a. Laser off from every chat.
    post(f"/api/chats/{a}/open")
    hold = propose("AAA hold", "start_hold", target=20, duration_s=60)
    assert "AAA set the target" in model.prompts[-1] and "(old): AAA" in model.prompts[-1] and wording.OLD_LINES in model.prompts[-1]
    decided(hold["id"], web=web)
    post(f"/api/chats/{b}/open")
    assert status()["hold"]["running"] and post(f"/api/chats/{a}/delete").status_code == 409
    assert post("/api/stop_hold").json()["result"]["stopped"] and not status()["hold"]["running"]
    assert "end" in old_card(a, 2)["result"] and "Stop hold button" in texts(read(b)) and "Stop hold button" not in texts(read(a))
    say("BBB again", reply("Yes."))
    assert "AAA" not in model.prompts[-1]

    # A chat of the simulated lab: only to read; opening it does nothing; Laser off (typed, button) and Stop work there.
    sim = bot.chats.new("sim")
    bot.chats.add(sim, {"role": "user", "text": "SIM question"})
    posts, n = len(server.posts), len(model.prompts)
    assert post(f"/api/chats/{sim.id}/open").json()["note"] == "This chat is from the Simulated lab. Start a new chat to go on."
    s = status()
    assert s["lab"] == "real" and s["banner"] and len(server.posts) == posts and sent == [] and s["laser"]["text"] == laser_before
    for message in ("measure a map", "turn on the laser", "yes"):
        assert post("/api/chat", message=message).status_code == 409 and len(model.prompts) == n
    assert post("/api/chat", message="laser off", chat="another tab").json()["answer"].startswith("Command sent") and sent == [b"0"]
    assert post("/api/laser/off").json()["ok"] and post("/api/stop_hold").status_code == 200
    assert post("/api/chat", message="hello", chat=a).status_code == 409, "a tab that shows another chat"
    assert post(f"/api/chats/{a}/rename", title="My first chat").status_code == 200 and chats()[a]["title"] == "My first chat"
    assert post(f"/api/chats/{a}/rename", title=" ").status_code == post("/api/chats/nothing/open").status_code == 409
    assert bot._turn.acquire(blocking=False)
    refused = [post(path).status_code for path in ("/api/chats/new", f"/api/chats/{a}/open", f"/api/chats/{a}/delete")]
    bot._turn.release()
    assert refused == [409] * 3, "not while an answer is made"

    # The program starts again (the first one never closed its file, as in a crash): the chats are there, no old card can be approved.
    post(f"/api/chats/{a}/open")
    waiting = propose("AAA one that waits", "set_target", T=22)
    _, _, bot2, web2 = real(writable=True, model=model, laser_port=Port)
    assert set(chats(web2)) == set(chats()) and chats(web2)[a]["title"] == "My first chat" and status(web2)["chat"]["id"] not in chats()
    post(f"/api/chats/{a}/open", web2)
    history = web2.get("/api/history").json()["history"]
    cards = [t["proposal"] for m in history for t in m.get("tools") or [] if "proposal" in t]
    print(f"after a restart: {[c['title'] for c in chats(web2).values()][:3]}, cards {[c['state'] for c in cards]}")
    assert [c["state"] for c in cards] == ["expired", "done", "done", "expired"] and all(c["old"] for c in cards)
    assert post(f"/api/proposals/{waiting['id']}/approve", web2).status_code == 404 and status(web2)["proposals"] == []
    assert "unknown" in status(web2)["laser"]["text"] and status(web2)["laser"]["cards"] == []

    # Delete: the chat is gone from the file, the log is not changed.
    log = bot.log_path.read_bytes()
    assert b"AAA" in log and post(f"/api/chats/{a}/delete", web2).status_code == 200
    assert bot.log_path.read_bytes() == log and a not in chats(web2) and status(web2)["chat"]["id"] != a and b"AAA one" not in bot.chats.path.read_bytes()
    assert post(f"/api/chats/{a}/open", web2).status_code == 409 and b in chats(web2)

    # The access rules: this computer, the page token.
    app = web.app
    for headers, client in [({}, ("127.0.0.1", 50000)), ({"x-chatbot-token": "test-token"}, ("192.168.1.20", 50000))]:
        other = type(web)(app, headers=headers, base_url=str(web.base_url), client=client)
        codes = [other.get("/api/chats").status_code] + [other.post(f"/api/chats/{path}", json={}).status_code for path in (
            "new", f"{b}/open", f"{b}/rename", f"{b}/delete")]
        assert codes == [403] * 5, codes
    # A file that can't be written: said on the page, the chat goes on.
    bot2.chats.db.close()
    say2 = post("/api/chat", web2, message="laser off")
    assert say2.status_code == 200 and status(web2)["chats_problem"] == wording.NOT_SAVED
    bot2.chats._open()


def picture_page(real, client, decided, model, tool, reply, tmp: Path) -> None:
    """Self-test of the focus picture and the temperature graph, on the stand-in box with the fake SLM and camera and on
    the simulated lab: the right pixel, saved and deleted with the chat, never in the AI's text, and a failure that changes nothing else."""
    import base64

    import numpy as np

    from agents.core.lab_api import warm_lab

    def ask(web, name, **args) -> dict:
        model.answers = [tool(name, **args), reply("I proposed it.")]
        pid = web.post("/api/chat", json={"message": f"please {name}"}).json()["tools"][0]["proposal"]["id"]
        return decided(pid, web=web)

    server, _, bot, web = real(writable=True, model=model)
    state = LabState(":memory:", check_same_thread=False)
    sim = Chatbot(SafeLab(warm_lab(0, "closed", state=state, run_name="test"), "chatbot", MCP["role"]), state, "sim", model, "suggest",
                  tmp / "sim_picture", hold_dir=tmp / "sim_picture")
    sim_web = client(sim)
    for b, w, size, kind in [(bot, web, 48, "fake optics"), (sim, sim_web, 8, "simulated")]:
        assert ask(w, "measure_map").get("picture") is None
        for point in (27, 10, 56):
            p = ask(w, "focus", point=point)
            pic, seen = p["picture"], b.door.focus_image()
            pixels = picture.read_png(base64.b64decode(pic["png"]))
            step = size // 8
            assert pixels.shape == (size, size) and (pic["row"], pic["col"]) == (point // 8 * step, point % 8 * step)
            assert np.array_equal(pixels, picture.for_display(seen["values"], pic["row"], pic["col"])) and pixels[pic["row"], pic["col"]] >= 127
            assert kind in pic["note"] and "brightness scaled for display" in pic["note"] and wording.num(p["result"]["eta"], 1) in pic["note"]
        assert pic["png"][:40] not in "".join(model.prompts) and pic["png"][:40] not in b.log_path.read_text()
        cid = b.chat.id
        saved = [t["proposal"] for m in Chats(b.chats.path).get(cid).history for t in m.get("tools") or [] if "proposal" in t][-1]
        assert saved["picture"] == pic, "saved with the chat"
        make, picture.for_card = picture.for_card, lambda *_: 1 / 0
        try:
            p = ask(w, "focus", point=5)
        finally:
            picture.for_card = make
        assert p["state"] == "done" and p["picture"] is None and "times brighter" in p["text"], p
        assert pic["png"].encode() in b.chats.path.read_bytes()
        assert w.post(f"/api/chats/{cid}/delete", json={}).status_code == 200 and pic["png"].encode() not in b.chats.path.read_bytes()
        print(f"focus picture ({kind}): {size} x {size}, {len(pic['png'])} characters, saved and deleted with the chat")

    # The graph, simulated: simulated time, the rows of the lab database, no gap in an action.
    graph = lambda w: w.get("/api/status").json()["graph"]
    before = graph(sim_web)
    ask(sim_web, "wait", seconds=600)
    g = graph(sim_web)
    times = [r[0] for r in g["readings"]]
    assert g["now"] - before["now"] == 600 and max(np.diff(times)) < g["gap_s"] and len(times) <= SETTINGS["graph_points"] + 1
    assert times == sorted(times) and g["now"] - times[0] <= 60 * g["minutes"]
    assert abs(g["readings"][-1][1] - sim_web.get("/api/status").json()["status"]["kalman"]) < 0.01
    # Real lab: one reading per box request, none extra; no answer is an empty reading; old ones leave the list.
    handler, gets = server.RequestHandlerClass, []
    answer, handler.do_GET = handler.do_GET, lambda self: (gets.append(self.path), answer(self))[1]
    n, SETTINGS["status_refresh_s"], refresh = len(graph(web)["readings"]), 0, SETTINGS["status_refresh_s"]
    gets.clear()
    try:
        assert len(graph(web)["readings"]) == n + 1 and len([path for path in gets if "status" in path]) == 1, gets
        server.box_down = True
        assert graph(web)["readings"][-1][1:] == [None, None]
        server.box_down = False
        assert graph(web)["readings"][-1][1] is not None and graph(web)["readings"][-3][1] is None
        for r in bot._readings[:-1]:
            r[0] -= 60 * SETTINGS["graph_min"]
        assert len(graph(web)["readings"]) == 2
    finally:
        SETTINGS["status_refresh_s"], handler.do_GET, server.box_down = refresh, answer, False
    assert len(graph(web)["readings"]) == 2, "a reading within one refresh replaces the one before"
    sim.close()


def laser_page(real, decided, model, tool, reply) -> None:
    """Self-test, RealLab on the stand-in box, a fake laser port: "on" only with the tick and the button; "off" at once
    while a map runs, while the AI answers and beside a hold; the AI never sees it; every command in the log."""
    from chatbot.laser import MAY_BE_ON

    sent, broken = [], []

    class Port:
        def write(self, data):
            sent.append(data)
            return len(data)

        def close(self):
            pass

    def port():
        if broken:
            raise OSError("could not open port")
        return Port()
    server, lab, bot, web = real(writable=True, model=model, laser_port=port)
    log = lambda: [line["decision"] for line in map(json.loads, bot.log_path.read_text().splitlines()) if line["tool"] == "laser"]
    say = lambda message, **more: web.post("/api/chat", json={"message": message, **more})
    laser = lambda: web.get("/api/status").json()["laser"]

    def on():
        """A card, ticked and approved; waits until it is sent."""
        assert "tick the box" in say("Turn on the laser").json()["answer"]
        cid = laser()["cards"][-1]["id"]
        assert web.post(f"/api/laser/{cid}/approve", json={"ticked": True}).status_code == 200
        while laser()["cards"][-1]["state"] == "sending":
            time.sleep(0.05)
        return laser()["cards"][-1]
    assert laser()["button"] and "unknown" in laser()["text"] and laser()["cards"] == []
    assert "Turn on the laser" not in str(asyncio.run(bot.tools())) and not [t for t in asyncio.run(bot.tools()) if "laser" in t]

    # No tick, a typed yes, the proposal route, the AI: nothing is sent.
    say("turn on the laser")
    cid = laser()["cards"][-1]["id"]
    for body in ({}, {"ticked": False}, {"ticked": "true"}, {"ticked": 1}):
        r = web.post(f"/api/laser/{cid}/approve", json=body)
        assert r.status_code == 400 and "tick the box" in r.json()["error"]
    assert say("yes").json()["answer"] == USE_CARD and web.post(f"/api/proposals/{cid}/approve").status_code == 404
    model.answers = [tool("laser_on"), reply("I can't.")]
    assert say("please do it for me").json()["tools"][0]["ok"] is False and sent == [] and laser()["cards"][-1]["state"] == "waiting"
    assert say("laser off after the map").json()["answer"].startswith("Nothing was sent") and len(model.prompts) == 2
    assert on()["state"] == "done" and sent == [b"1"], "and the older card was cancelled"
    print(f"laser: {laser()['text']}")
    assert re.fullmatch(r"Last laser command: on, \d\d:\d\d \(check it yourself\)", laser()["text"])

    # Off during a map in the lab's thread and while the AI answers.
    unblock, thinking, go = threading.Event(), threading.Event(), threading.Event()
    bot.worker.submit(lambda: unblock.wait(30), "measuring a map")
    r = say("Laser OFF").json()
    assert sent[-1] == b"0" and bot.worker.busy == "measuring a map" and r["answer"].startswith("Command sent: laser off"), r

    def slow(text):
        thinking.set()
        assert go.wait(30)
        return reply("Done thinking.")
    bot.model, answers = slow, []
    thread = threading.Thread(target=lambda: answers.append(say("how are you?").json()))
    thread.start()
    assert thinking.wait(10)
    n = len(sent)
    assert say("hello", laser_only=True).status_code == 409 == say("hello").status_code
    assert say("turn off the laser now", laser_only=True).status_code == 200 and web.post("/api/laser/off").json()["ok"]
    assert sent[n:] == [b"0", b"0"] and not answers and thread.is_alive(), "neither waited for the AI or the map"
    go.set()
    thread.join(10)
    unblock.set()
    bot.model = model
    model.answers, model.prompts = [reply("Fine.")], []
    say("and now?")
    assert "aser off" not in model.prompts[0].split("Recent chat:")[1], "the AI does not see the laser messages"
    while bot.worker.busy:
        time.sleep(0.02)

    # Off beside a running hold; it leaves the hold alone. A failed off says what to do.
    model.answers = [tool("start_hold", target=20, duration_s=60), reply("I proposed it.")]
    decided(say("a hold").json()["tools"][0]["proposal"]["id"], web=web)
    assert web.post("/api/laser/off").json()["ok"] and web.get("/api/status").json()["hold"]["running"]
    web.post("/api/stop_hold")
    on()
    broken.append(True)
    r = say("laser off").json()
    print(f"failed: {r['answer']}")
    assert r["answer"].endswith(MAY_BE_ON) and "could not open port" in r["error"] and laser()["warning"] == MAY_BE_ON
    broken.clear()
    web.post("/api/laser/off")
    assert not laser()["warning"]
    assert {"laser on asked", "laser on refused", "laser on approved", "laser on sent", "laser on cancelled", "laser off asked",
            "laser off sent", "laser off failed", "laser message (unclear)"} <= set(log())


def real_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test, RealLab on the stand-in box (127.0.0.1) with the fake SLM and camera: labels, an old reading, a box that
    never answered, NaN / null / infinite values, polling next to missed reads, a hold with the stop button."""
    from real_lab import stand_in
    from real_lab.lab import RealLab

    state, servers, bots = LabState(":memory:", check_same_thread=False), [], []

    def real(box_C=22.4, writable=False, model=None, laser_port=no_port, **settings):
        """(stand-in server, RealLab, chatbot, client)."""
        server, box_url, room_url = stand_in.start(box_C, 20.0, 23.0, 23.5, writable=writable)
        lab = RealLab(state, "chatbot_real_test", box_url=box_url, room_url=room_url, fake_hardware=True,
                      settings={"read_only": not writable, "timeout_s": 1.0, **settings},
                      hardware_settings={"slm_macro_grid": 4}, maps_dir=tmp / "maps")
        bot = Chatbot(SafeLab(lab, "chatbot", MCP["role"]), state, "real", model, human_mode("real"), tmp,
                      hold_dir=tmp / "holds", close_lab=lab.close, laser_port=laser_port)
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

    control_page(real, decided, Script(), tool, reply)
    picture_page(real, client, decided, Script(), tool, reply, tmp)
    with short_waits():
        chats_page(real, decided, Script(), tool, reply)
        laser_page(real, decided, Script(), tool, reply)
    for bot in bots:
        bot.close()
    assert bots[0].door._lab._slm is None, "the SLM is closed at the end"
    for server in servers:
        server.shutdown()
        server.server_close()


def lab_page(client, decided, Script, tool, reply, tmp: Path) -> None:
    """Self-test of the lab switch with stand-in devices only (a box on 127.0.0.1, an SLM and a camera that are objects of
    this test): what is missing, another program, the question, labels, no mixing in either direction, lost devices."""
    import signal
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

    laser_sent = []

    class LaserPort:
        """A fake laser port."""
        def write(self, data):
            laser_sent.append(data)
            return len(data)

        def close(self):
            pass
    server, box_url, room_url = stand_in.start(22.4, 20.0, 23.0, 23.5, writable=True)
    state, missing, in_use = LabState(":memory:", check_same_thread=False), [], []
    labs = Labs(state, box_url, room_url, optics=lambda: list(missing), in_use=lambda: in_use[0] if in_use else None,
                real=dict(settings={"read_only": False, "timeout_s": 1.0}, hardware_settings={"slm_macro_grid": 4}, maps_dir=tmp / "maps"))
    model, raw = Script(), labs.make("sim")
    bot = Chatbot(SafeLab(raw, "chatbot", MCP["role"]), state, "sim", model, human_mode("sim"), tmp, hold_dir=tmp / "holds", labs=labs,
                  laser_port=lambda: LaserPort())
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
        other = subprocess.Popen([sys.executable, "-c", "import os, sys; from real_lab import device_lock as d; d.start(); "
                                  "print(os.getpid(), flush=True); sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 env={**os.environ, "DEVICE_LOCK_FILE": str(device_lock.FILE)}, text=True)
        other_pid = int(other.stdout.readline())          # its own word: Popen.pid can be a starter (Windows .venv)
        look, labs.in_use = labs.in_use, lambda: None     # also if the program starts after the check
        late = go("real", True)
        labs.in_use = look
        for r in (go("real"), late):
            print(f"not switched: {r['text']}")
            assert f"in use by -c (process {other_pid}) since 20" in r["text"] and status()["lab"] == "sim" and untouched()
        os.kill(other_pid, getattr(signal, "SIGKILL", signal.SIGTERM))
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

        # The simulated lab has no laser.
        assert "has no laser" in say("Turn on the laser")["answer"] and "has no laser" in say("laser off")["answer"]
        assert not status()["laser"]["button"] and web.post("/api/laser/off").status_code == 409 and not laser_sent

        # The simulated lab gets a map, a focus and a waiting proposal.
        r = say("map and focus", tool("measure_map"), tool("focus", point=5), tool("set_target", T=19.25), reply("SIMSECRET 19.77 °C"))
        map_p, focus_p, waiting_p = (s["proposal"] for s in r["tools"])
        assert all(p["lab"] == "Simulated lab" for p in (map_p, focus_p, waiting_p))
        decided(map_p["id"], web=web)
        decided(focus_p["id"], web=web)
        assert status()["status"]["map_age_s"] is not None and status()["status"]["last_eta"] is not None

        # Found: only the question; then an action, a queued one and a hold stand in the way.
        names, DEVICE_LOCK["other_programs"] = DEVICE_LOCK["other_programs"], {}
        r = go("real")
        print(f"asked: {r['ask']}")
        assert r["ask"] == ("Switch to the REAL lab? Approved actions will move real devices. Close Blink and any other lab "
                            "software first.") and not r["changed"]
        DEVICE_LOCK["other_programs"] = {"other": "no-such-program-xyz"}
        assert go("real")["ask"] == r["ask"], "the same question with names in config.py"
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
        with short_waits():                         # the laser was switched on, and another card waits
            say("Turn on the laser")
            assert web.post("/api/laser/1/approve", json={"ticked": True}).status_code == 200
            assert "the laser is being switched on" in go("sim")["text"] and status()["lab"] == "real"
            while bot.laser_control.switching_on:
                time.sleep(0.02)
            say("Turn on the laser")
            r = go("sim")
            s = status()
            assert REMINDER in r["text"] and s["laser"]["warning"] == REMINDER and s["laser"]["button"] and laser_sent == [b"1"]
            assert s["laser"]["cards"][-1]["state"] == "cancelled"
            assert web.post("/api/laser/2/approve", json={"ticked": True}).status_code == 409
            assert say("laser off")["answer"].startswith("Command sent") and laser_sent == [b"1", b"0"]
            assert not status()["laser"]["button"], "after an off the simulation shows no laser again"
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
