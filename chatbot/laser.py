"""
laser.py - the laser switch of the chat page: a person switches the real lab laser (Class 4, 532 nm), never the AI.

The only file that may use the sending code of the terminal program (real_lab laser). chatbot/server.py is the only file that
may use this one; agents, the MCP server and the run programs use neither (checked by that program's self-test).
On: the clear full sentence (command) makes a card; it is sent only by approve() with the tick box, within CHATBOT laser_card_s.
Off: at once, in this module's own thread, so it never waits for the lab, the AI or a chat message. It cancels the waiting
card and an "on" that is being sent; commands go out one at a time in the order asked, so off is the last one.
The laser's state can't be read: only the last command is known, after a restart nothing.

python -m chatbot.laser    self-test with a fake serial port, no hardware
"""

from __future__ import annotations

import contextlib
import itertools
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor

from config import CHATBOT as SETTINGS
from real_lab import laser
from real_lab.laser import open_port

TICK = "I am in the lab, goggles on, everyone told, beam path free"
MAY_BE_ON = "The laser may still be on. Switch it off by hand now."
REMINDER = "The laser may still be on. Press Laser off, or switch it off by hand."
NO_LASER = "The simulated lab has no laser."
ASKED = "To switch the laser on, tick the box on the card and press Approve. The card is valid for {0} s."
HOW = ('Nothing was sent to the laser. To switch it off, press the Laser off button or write "laser off". To switch it on, write '
       '"Turn on the laser".')
USE_CARD = "Please use the tick box and the buttons on the laser card."

VERB = r"(?:turn|switch|shut|power|put)"
ON = re.compile(rf"(?:please )?(?:turn|switch) (?:on the laser|the laser on)(?: please)?")
OFF = re.compile(rf"(?:(?:please|now|quick|quickly) )*(?:(?:{VERB} )?(?:the )?laser off|(?:{VERB} )?off (?:the )?laser"
                 rf"|(?:stop|kill|disable|shut down) (?:the )?laser)(?: (?:now|please|immediately|at once|quickly|fast))*")
ABOUT_SWITCHING = re.compile(rf"\b(?:off|{VERB}|start|stop|kill|fire|activate|enable|disable)\b|\blaser(?: is)? on\b(?! (?:the|a|point|camera|\d))")


def command(message: str) -> str | None:
    """What a chat message wants from the laser: "on" (only the clear full sentence), "off" (also short forms), "unclear"
    (it speaks of switching the laser in another way: nothing is sent), None (not about switching it)."""
    text = " ".join(re.sub(r"[.,;:!?'\"()*\u2026\u201c\u201d\u2018\u2019-]+", " ", message.lower()).split())
    if OFF.fullmatch(text):
        return "off"
    if ON.fullmatch(text) and "?" not in message:
        return "on"
    return "unclear" if re.search(r"\blaser\b", text) and ABOUT_SWITCHING.search(text) else None


def no_port():
    """The port of a program without a laser (tests): never the real one."""
    raise OSError("this program has no laser")


class LaserControl:
    """The laser commands of one chatbot. log(message, decision, result): one line of the action log."""

    def __init__(self, log, connect=open_port, changed=lambda card: None):
        """changed(card): called after every change of a card."""
        self.log, self.connect, self.changed = log, connect, changed
        self.cards = {}                             # id -> {"id", "chat", "time", "state", "text", "raw"}
        self.may_be_on = False                      # an "on" was tried and no "off" has been sent after it
        self.failed = False                         # the last command could not be sent
        self.last, self.sending = None, None        # (command, "18:20") sent last; the command being sent now
        self._stop, self._asked = {}, {}            # id -> Event set by off; id -> (time.time(), time.monotonic())
        self._ids, self._lock = itertools.count(1), threading.Lock()
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="laser")

    def text(self) -> str:
        """The page's line: the last command, never the state."""
        if self.sending:
            return f"Sending: {self.sending}..."
        if self.last is None:
            return "Last laser command: unknown (check it yourself)"
        return f"Last laser command: {self.last[0]}, {self.last[1]}{', sending failed' if self.failed else ''} (check it yourself)"

    def status(self, real: bool) -> dict:
        """The page's laser part. The button is there in the real lab, and in the simulation while the laser may be on."""
        self._expire()
        shown = real or self.may_be_on
        return {"button": shown, "text": self.text() if shown else NO_LASER, "tick": TICK, "sending": self.sending is not None,
                "warning": MAY_BE_ON if shown and self.failed else REMINDER if not real and self.may_be_on else "",
                "may_be_on": self.may_be_on, "cards": list(self.cards.values())}

    @property
    def waiting(self) -> bool:
        """Does a card wait for its decision?"""
        self._expire()
        return any(c["state"] == "waiting" for c in self.cards.values())

    @property
    def switching_on(self) -> bool:
        """Is an approved "on" being sent?"""
        return any(c["state"] == "sending" for c in list(self.cards.values()))

    def ask(self, message: str, chat: str = "") -> dict:
        """A new card for "on" in this chat; one that still waits is cancelled."""
        with self._lock:
            self._cancel("Cancelled, a newer card was made. Nothing was sent.")
            card = {"id": str(next(self._ids)), "chat": chat, "time": time.strftime("%H:%M:%S"), "state": "waiting", "text": "", "raw": ""}
            self._stop[card["id"]], self._asked[card["id"]] = threading.Event(), (time.time(), time.monotonic())
            self.cards[card["id"]] = card
        timer = threading.Timer(SETTINGS["laser_card_s"] + 0.1, self._expire)       # its log line, also with the page closed
        timer.daemon = True
        timer.start()
        self.log(message, "laser on asked", f"card {card['id']}")
        return card

    def approve(self, cid: str, ticked, real: bool) -> tuple[dict, int]:
        """Approve on the card: sends "on" only in the real lab, once, in time and with ticked exactly True."""
        self._expire()
        with self._lock:
            card = self.cards.get(cid)
            if card is None:
                why, code = "there is no such card", 404
            elif card["state"] != "waiting":
                why, code = f"this card is {card['state']}", 409
            elif not real:
                why, code = NO_LASER, 409
            elif ticked is not True:
                why, code = "tick the box first", 400
            else:
                why = None
                self._set(card, state="sending")
                self._pool.submit(self._send_on, card)
        self.log("(laser card)", "laser on refused" if why else "laser on approved", why or f"card {cid}")
        return ({"error": f"Not sent: {why}."}, code) if why else ({"id": cid, "state": "sending"}, 200)

    def reject(self, cid: str) -> tuple[dict, int]:
        """Reject on the card."""
        with self._lock:
            card = self.cards.get(cid)
            if card is None or card["state"] != "waiting":
                return {"error": "This card does not wait."}, 409
            self._set(card, state="rejected", text="Rejected, nothing was sent.")
        self.log("(laser card)", "laser on rejected", f"card {cid}")
        return {"id": cid, "state": "rejected"}, 200

    def off(self, message: str) -> Future:
        """Off at once: ends every "on" (waiting, queued, being sent), then sends off. Its result: {"ok", "text", "raw"}."""
        with self._lock:
            self._cancel("Cancelled by laser off.")
            for card in self.cards.values():
                if card["state"] == "sending":
                    self._stop[card["id"]].set()
            future = self._pool.submit(self._send, "off")
        self.log(message, "laser off asked")
        return future

    def cancel_waiting(self, why: str, state: str = "cancelled") -> None:
        """End the waiting card (the lab was switched, another chat was opened)."""
        with self._lock:
            self._cancel(why, state)

    def forget(self, chat: str) -> None:
        """Drop the finished cards of a deleted chat; the last command stays."""
        with self._lock:
            self.cards = {k: c for k, c in self.cards.items() if c["chat"] != chat or c["state"] == "sending"}

    def close(self) -> None:
        """The end: no new "on", an "off" that was asked for is still sent, a reminder if the laser may be on."""
        with self._lock:
            self._cancel("Cancelled, the chatbot was closed.")
            for stop in self._stop.values():
                stop.set()
        self._pool.shutdown(wait=True)
        if self.may_be_on:
            print(f"WARNING: {MAY_BE_ON}")
            self.log("(closing)", "reminder: the laser may still be on")

    def _set(self, card: dict, **values) -> None:
        """Change a card."""
        card.update(values)
        self.changed(card)

    def _cancel(self, why: str, state: str = "cancelled") -> None:
        """Every waiting card ends (with the lock)."""
        for card in self.cards.values():
            if card["state"] == "waiting":
                self._set(card, state=state, text=why)
                self.log("(laser card)", f"laser on {state}", f"card {card['id']}: {why}")

    def _expire(self) -> None:
        """End the cards older than laser_card_s (the larger of two clocks: one of them stops while the computer sleeps)."""
        with self._lock:
            for card in self.cards.values():
                wall, steady = self._asked[card["id"]]
                if card["state"] == "waiting" and max(time.time() - wall, time.monotonic() - steady) >= SETTINGS["laser_card_s"]:
                    self._set(card, state="expired", text="Expired, nothing was sent. Write \"Turn on the laser\" for a new card.")
                    self.log("(laser card)", "laser on expired", f"card {card['id']}")

    def _send_on(self, card: dict) -> None:
        """An approved "on", in the laser thread; an off that comes meanwhile stops it."""
        stop = self._stop[card["id"]]
        if stop.is_set():
            self._set(card, state="cancelled", text="Cancelled by laser off. Nothing was sent.")
            self.log("(laser card)", "laser on cancelled", f"card {card['id']}: off came first")
            return

        def wait(seconds):
            if stop.wait(seconds):
                raise RuntimeError("laser off was asked for")
        result = self._send("on", wait)
        self._set(card, state="done" if result["ok"] else "cancelled" if stop.is_set() else "failed", raw=result["raw"],
                  text="Cancelled by laser off." if stop.is_set() and not result["ok"] else result["text"])

    def _send(self, name: str, wait=time.sleep) -> dict:
        """One command to the laser, in the laser thread."""
        said, self.sending = [], name
        if name == "on":
            self.may_be_on = True                   # from here on, until an off has been sent
        try:
            ok = laser.send(name, self.connect, wait, said.append) == 0
        finally:
            self.sending = None
        self.last, self.failed = (name, time.strftime("%H:%M")), not ok
        if ok and name == "off":
            self.may_be_on = False
        raw = " ".join(said)
        self.log(f"(laser {name})", f"laser {name} sent" if ok else f"laser {name} failed", raw)
        return {"ok": ok, "raw": raw, "text": f"Command sent: laser {name}. Check it yourself." if ok else
                f"The command laser {name} could not be sent. {MAY_BE_ON}"}


@contextlib.contextmanager
def short_waits(open_wait_s: float = 0.2, sent_wait_s: float = 0.05):
    """Self-tests with a fake port only: shorter waits around a command."""
    saved = {k: laser.SETTINGS[k] for k in ("open_wait_s", "sent_wait_s")}
    laser.SETTINGS.update(open_wait_s=open_wait_s, sent_wait_s=sent_wait_s)
    try:
        yield
    finally:
        laser.SETTINGS.update(saved)


def self_test() -> None:
    """Which messages count; the card, its tick, its expiry; off at once, off during "on"; failures. Fake port only."""
    for text in ("laser off", "Laser OFF!", "turn the laser off", "switch off the laser", "turn off the laser now", "please turn laser off",
                 "TURN OFF THE LASER", "off laser", "stop the laser", "shut the laser off, please", "laser off now!!", "kill the laser"):
        assert command(text) == "off", text
    for text in ("turn on the laser", "Turn on the laser.", "switch the laser on", "please switch on the laser"):
        assert command(text) == "on", text
    for text in ("laser on", "laser on please", "turn on the laser?", "turn on the laser and measure a map", "start the laser", "is the laser on?",
                 "laser off after the map", "don't turn off the laser", "do not turn on the laser", "turn on laser", "yes, turn on the laser",
                 "the laser is off", "turn on the laser now", "can you turn off the laser when the hold ends"):
        assert command(text) == "unclear", (text, command(text))
    for text in ("measure a map", "focus the laser on point 28", "what colour is the laser", "switch the control off", "yes", "lasers"):
        assert command(text) is None, (text, command(text))
    print("messages: off in many forms, on only as a full sentence, anything else sends nothing")

    sent, gate, broken, lines = [], threading.Event(), [False], []
    gate.set()

    class FakePort:
        def write(self, data):
            assert gate.wait(5)
            sent.append(data)
            return len(data)

        def close(self):
            pass

    def connect():
        if broken[0]:
            raise OSError("could not open port")
        return FakePort()
    make = lambda: LaserControl(lambda message, decision, result=None: lines.append(decision), connect)

    def until(card, wait_s=5.0):
        end = time.monotonic() + wait_s
        while card["state"] in ("waiting", "sending") and time.monotonic() < end:
            time.sleep(0.01)
        return card["state"]
    with short_waits():
        control = make()
        assert "unknown" in control.text() and control.status(False)["text"] == NO_LASER and not control.status(False)["button"]
        card = control.ask("turn on the laser")
        for ticked in (None, False, 1, "true", "yes"):
            assert control.approve(card["id"], ticked, True)[1] == 400 and card["state"] == "waiting"
        assert control.approve(card["id"], True, False)[1] == 409 and control.approve("99", True, True)[1] == 404 and sent == []
        assert control.approve(card["id"], True, True)[1] == 200 and until(card) == "done" and sent == [b"1"]
        assert control.approve(card["id"], True, True)[1] == 409, "one card sends once"
        print(control.text())
        assert re.fullmatch(r"Last laser command: on, \d\d:\d\d \(check it yourself\)", control.text())
        assert control.status(False)["button"] and control.status(False)["warning"] == REMINDER, "also in the simulation until off"
        assert control.off("laser off").result(5)["ok"] and sent[-1] == b"0" and not control.status(False)["button"]

        # Off cancels a waiting card; off while "on" waits for the port: "on" is never written; off during the write: off is last.
        card = control.ask("turn on the laser")
        control.off("laser off").result(5)
        assert card["state"] == "cancelled" and control.approve(card["id"], True, True)[1] == 409
        sent.clear()
        card = control.ask("turn on the laser")
        control.approve(card["id"], True, True)
        time.sleep(0.05)
        t0 = time.monotonic()
        control.off("laser off").result(5)
        print(f"off while on was being sent: bytes {sent}, {time.monotonic() - t0:.2f} s (port waits shortened)")
        assert sent == [b"0"] and until(card) == "cancelled"
        gate.clear()
        card = control.ask("turn on the laser")
        control.approve(card["id"], True, True)
        time.sleep(0.4)
        off = control.off("laser off")
        gate.set()
        off.result(5)
        assert sent == [b"0", b"1", b"0"] and control.last[0] == "off" and not control.may_be_on
        for delay in (0, 0.1, 0.19, 0.2, 0.21, 0.24, 0.25, 0.26):       # off at any moment of an "on" is the last byte
            card = control.ask("turn on the laser")
            control.approve(card["id"], True, True)
            time.sleep(delay)
            control.off("laser off").result(5)
            assert sent[-1] == b"0" and not control.may_be_on, delay

        # Expired and replaced cards, a failed off.
        limit, SETTINGS["laser_card_s"] = SETTINGS["laser_card_s"], 0.1
        card, n = control.ask("turn on the laser"), len(sent)
        time.sleep(0.4)
        assert card["state"] == "expired" and "laser on expired" in lines and control.approve(card["id"], True, True)[1] == 409
        SETTINGS["laser_card_s"] = limit
        old, new = control.ask("turn on the laser"), control.ask("turn on the laser")
        assert (old["state"], new["state"]) == ("cancelled", "waiting") and control.reject(new["id"])[1] == 200 and len(sent) == n
        card = control.ask("turn on the laser")
        control.approve(card["id"], True, True)
        until(card)
        broken[0] = True
        result = control.off("laser off").result(5)
        print(result["text"])
        assert not result["ok"] and result["text"].endswith(MAY_BE_ON) and control.may_be_on
        assert control.status(True)["warning"] == MAY_BE_ON and "sending failed" in control.text()
        control.close()
        assert lines[-1].startswith("reminder")
        assert {"laser on asked", "laser on refused", "laser on approved", "laser on sent", "laser on rejected", "laser on cancelled",
                "laser off asked", "laser off sent", "laser off failed"} <= set(lines)
    print("chatbot laser self-test passed (fake serial port, no hardware)")


if __name__ == "__main__":
    self_test()
