"""
chats.py - the saved chats of the chat page, in one SQLite file (CHATBOT log_dir / chats_file, not in git), standard library only.

One row per chat: title, lab ("sim" / "real"), times and its messages as JSON. A chat is written whole after every message and
every change of a card, so it survives a crash; an empty chat is not saved. No API key and no address of .env is written.
Old cards: a chat read from the file never has a card that can be decided (as_history). The safety log (actions.jsonl) and
the lab database are other files, never touched here.
A broken file is renamed and kept, a new one is started; if the file can't be used at all, the chats live in memory and problem
says so.

python -m chatbot.chats    self-test (temporary folder)
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from chatbot.wording import (EXPIRED, HOLD_UNKNOWN, LASER_UNKNOWN, NOT_SAVED, RESULT_UNKNOWN, clean)
from config import AI_BRAIN
from config import CHATBOT as SETTINGS
from env import ENV_FILE, read_env

SCHEMA = """CREATE TABLE IF NOT EXISTS chats (id TEXT PRIMARY KEY, title TEXT, lab TEXT, created REAL, updated REAL, messages TEXT)"""


def secret_values() -> list[str]:
    """The keys and addresses of .env, the longest first; short values ("1" of BOX_WRITE) are no secrets."""
    names = (*AI_BRAIN["key_env"].values(), "BOX_KEY", "BOX_URL", "ROOM_URL")
    values = {*read_env(ENV_FILE).values(), *(os.environ.get(name, "") for name in names)}
    hosts = {urlparse(v).hostname or "" for v in values if "://" in v} - {"127.0.0.1", "localhost"}
    return sorted((v for v in values | hosts if len(v) >= SETTINGS["secret_chars"]), key=len, reverse=True)


def without(value, hidden: list[str]):
    """value (plain JSON types) with every hidden text cut out."""
    if isinstance(value, dict):
        return {k: without(v, hidden) for k, v in value.items()}
    if isinstance(value, list):
        return [without(v, hidden) for v in value]
    if isinstance(value, str):
        for text in hidden:
            value = value.replace(text, "[removed]")
    return value


def as_history(messages: list[dict]) -> list[dict]:
    """The messages of an earlier program run: every card marked "old", and none waits or runs any more."""
    for m in messages:
        for p in [t["proposal"] for t in m.get("tools") or [] if "proposal" in t]:
            p["old"] = True
            if p["state"] == "waiting":
                p.update(state="expired", text=EXPIRED)
            elif p["state"] in ("queued", "running"):
                p.update(state="failed", text=RESULT_UNKNOWN)
            elif p["tool"] == "start_hold" and p["state"] == "done" and "end" not in (p["result"] or {}):
                p["text"] += f" {HOLD_UNKNOWN}"
        card = m.get("laser_card")
        if card:
            card["old"] = True
            if card["state"] in ("waiting", "sending"):
                card.update(state="expired" if card["state"] == "waiting" else "failed",
                            text=EXPIRED if card["state"] == "waiting" else LASER_UNKNOWN)
    return messages


class Chat:
    """One chat; old: so many of its messages are from before it was opened."""

    def __init__(self, lab: str, cid: str = "", title: str = "", created: float = 0.0, updated: float = 0.0, messages=()):
        self.id, self.lab, self.title = cid or secrets.token_hex(8), lab, title
        self.created, self.updated, self.history = created or time.time(), updated or time.time(), list(messages)
        self.old, self.deleted = len(self.history), False

    @property
    def empty(self) -> bool:
        """Has the user not written anything yet?"""
        return not any(m["role"] == "user" for m in self.history)


class Chats:
    """The file and the chats opened in this program run (live: these objects are the truth, the file is their copy)."""

    def __init__(self, path: str | Path):
        self.path, self.live, self.version = Path(path), {}, 0      # version: changes with the list
        self.problem, self._lock = "", threading.RLock()
        self._open()

    def _open(self) -> None:
        """Open the file; a broken one is renamed first; without a usable file: in memory."""
        for _ in range(2):
            db = None
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                db = self._connect(self.path)
                if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("the file is damaged")
                db.execute("SELECT id, title, lab, created, updated, messages FROM chats LIMIT 1").fetchone()
                self.db = db
                return
            except (OSError, sqlite3.Error) as error:
                if db is not None:
                    db.close()                      # Windows can't rename an open file
                broken = isinstance(error, sqlite3.DatabaseError) and (
                    not isinstance(error, sqlite3.OperationalError) or "no such column" in str(error))
                try:
                    if not broken:
                        break
                    kept = self.path.with_name(f"{self.path.stem}_broken_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{secrets.token_hex(2)}.sqlite")
                    self.path.rename(kept)
                    print(f"the file of the saved chats was broken: kept as {kept.name}, a new one is started")
                except OSError:
                    break
        self.db, self.problem = self._connect(":memory:"), NOT_SAVED
        print(f"WARNING: {NOT_SAVED}")

    @staticmethod
    def _connect(path) -> sqlite3.Connection:
        """The connection; secure_delete: a deleted chat is overwritten in the file, not only unlinked."""
        db = sqlite3.connect(str(path), check_same_thread=False)
        try:
            db.execute("PRAGMA secure_delete = ON")
            db.execute(SCHEMA)
            db.commit()
        except sqlite3.Error:
            db.close()
            raise
        return db

    def new(self, lab: str) -> Chat:
        """An empty chat, not in the file until the user writes."""
        chat = Chat(lab)
        self.live[chat.id] = chat
        return chat

    def add(self, chat: Chat, message: dict) -> None:
        """One more message, saved at once. The first one of the user gives the title."""
        with self._lock:
            if message["role"] == "user" and not chat.title:
                chat.title = shortened(message["text"])
            chat.history.append(message)
            chat.updated = time.time()
            self.version += 1
            self.save(chat)

    def save(self, chat: Chat | None) -> None:
        """Write the chat (None, empty or deleted: nothing). A failed write is said on the page, never raised."""
        with self._lock:
            if chat is None or chat.deleted or chat.empty:
                return
            try:
                if not self.problem and not self.path.exists():      # somebody deleted the file meanwhile
                    self.db.close()
                    self._open()
                hidden = secret_values()
                row = (chat.id, without(chat.title, hidden), chat.lab, chat.created, chat.updated,
                       json.dumps(without(clean(chat.history), hidden)))
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO chats VALUES (?, ?, ?, ?, ?, ?)", row)
                if self.problem and self._in_file():
                    self.problem = ""
            except (OSError, sqlite3.Error) as error:
                self.problem = NOT_SAVED
                print(f"WARNING: {NOT_SAVED} ({type(error).__name__})")

    def _in_file(self) -> bool:
        """Is the open database the file (not the one in memory)?"""
        return bool(self.db.execute("PRAGMA database_list").fetchone()[2])

    def list(self) -> list[dict]:
        """The saved chats, the newest first."""
        with self._lock:
            try:
                rows = self.db.execute("SELECT id, title, lab, updated FROM chats ORDER BY updated DESC").fetchall()
            except sqlite3.Error:
                self.problem, rows = NOT_SAVED, []
            return [dict(zip(("id", "title", "lab", "updated"), row)) for row in rows]

    def get(self, cid: str) -> Chat | None:
        """A chat of this run or from the file; None if there is none or it can't be read."""
        with self._lock:
            if cid in self.live:
                return self.live[cid]
            try:
                row = self.db.execute("SELECT lab, id, title, created, updated, messages FROM chats WHERE id = ?", (cid,)).fetchone()
                if row is None:
                    return None
                chat = Chat(*row[:5], as_history(json.loads(row[5])))
            except (sqlite3.Error, ValueError, KeyError, TypeError, AttributeError):
                return None
            self.live[cid] = chat
            return chat

    def rename(self, cid: str, title: str) -> bool:
        """A new title for a saved chat; an empty one changes nothing."""
        title, chat = shortened(title, SETTINGS["rename_chars"]), self.get(cid)
        if not title or chat is None or chat.empty:
            return False
        with self._lock:
            chat.title = title
            self.version += 1
            self.save(chat)
        return True

    def delete(self, cid: str) -> bool:
        """Remove the chat from the file and from memory; False if that failed."""
        with self._lock:
            try:
                with self.db:
                    self.db.execute("DELETE FROM chats WHERE id = ?", (cid,))
            except sqlite3.Error:
                return False
            chat = self.live.pop(cid, None)
            if chat is not None:
                chat.deleted = True                 # a late result must not write it again
            self.version += 1
            return True

    def close(self) -> None:
        """Close the file."""
        with self._lock:
            self.db.close()


def shortened(text: str, limit: int = SETTINGS["title_chars"]) -> str:
    """text in one line, at most limit characters, cut at a word."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit - 1]
    return (cut.rsplit(" ", 1)[0] if " " in cut[limit // 2:] else cut).rstrip(" .,;:") + "\u2026"


def self_test() -> None:
    """Saving, reading back, titles, delete, secrets, old cards, broken and missing files. Temporary folder only."""
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sub" / "chats.sqlite"
        chats = Chats(path)
        a, b = chats.new("sim"), chats.new("real")
        chats.add(b, {"role": "assistant", "text": "Switched."})
        assert chats.list() == [], "an empty chat is not saved"
        chats.add(a, {"role": "user", "text": "How warm is the box, and how well does the stored map still fit the sample?"})
        chats.add(b, {"role": "user", "text": "Measure a map"})
        assert [c["title"] for c in chats.list()] == ["Measure a map", "How warm is the box, and how well does\u2026"], chats.list()
        chats.add(a, {"role": "assistant", "text": "20 °C", "tools": [{"result": {"x": float("nan")}}]})
        assert [c["id"] for c in chats.list()] == [a.id, b.id] and chats.rename(a.id, "  My \n chat ") and not chats.rename(a.id, " ")
        again = Chats(path)                         # as after a crash: the first one was never closed
        read = again.get(a.id)
        assert (read.title, read.lab, read.old) == ("My chat", "sim", 2) and read.history[1]["text"] == "20 °C"
        assert [m["text"] for m in again.get(b.id).history] == ["Switched.", "Measure a map"] and again.get("x") is None
        print(f"saved and read again: {[(c['title'], c['lab']) for c in again.list()]}")

        # Cards of an earlier run are only history.
        card = lambda state, tool="focus", result=None: {"id": "1", "tool": tool, "state": state, "text": "Text.", "result": result}
        states = ("waiting", "queued", "running", "done", "rejected")
        chats.add(a, {"role": "assistant", "text": "", "tools": [{"tool": "x", "proposal": p} for p in (
            *map(card, states), card("done", "start_hold", {}), card("done", "start_hold", {"end": {}}))]})
        for state in ("waiting", "sending", "done"):
            chats.add(a, {"role": "assistant", "text": "", "laser_card": {"id": "1", "state": state, "text": "Text."}})
        read = Chats(path).get(a.id).history
        old = [t["proposal"] for t in read[2]["tools"]]
        assert [p["state"] for p in old] == ["expired", "failed", "failed", "done", "rejected", "done", "done"] and all(p["old"] for p in old)
        assert old[0]["text"] == EXPIRED and old[2]["text"] == RESULT_UNKNOWN and HOLD_UNKNOWN in old[5]["text"] and old[6]["text"] == "Text."
        assert [m["laser_card"]["state"] for m in read[3:]] == ["expired", "failed", "done"] and read[4]["laser_card"]["text"] == LASER_UNKNOWN

        # Keys and addresses are cut, short values and numbers stay.
        saved = {name: os.environ.get(name) for name in ("BOX_KEY", "BOX_URL", "BOX_WRITE")}
        os.environ.update(BOX_KEY="test-box-key-0123456789", BOX_URL="https://box.example.net/api/status", BOX_WRITE="1")
        try:
            c = chats.new("real")
            chats.add(c, {"role": "user", "text": "key test-box-key-0123456789"})
            chats.add(c, {"role": "assistant", "text": "10 of 1023 at 21.1 °C from https://box.example.net/api/status or box.example.net",
                          "tools": [{"result": ["test-box-key-0123456789", 1]}]})
            text = str(Chats(path).get(c.id).history) + str(chats.list())
        finally:
            for name, value in saved.items():
                os.environ.pop(name) if value is None else os.environ.update({name: value})
        assert "test-box-key" not in text and "box.example" not in text and "10 of 1023 at 21.1 °C" in text and "[removed]" in text
        assert b"test-box-key" not in path.read_bytes()
        print("keys and addresses cut, numbers kept")

        # Deleted: gone from the list and from the bytes of the file, a late message does not bring it back.
        chats.add(b, {"role": "assistant", "text": "UNIQUE-TEXT-" * 5})
        assert b"UNIQUE-TEXT" in path.read_bytes() and chats.delete(b.id)
        chats.add(b, {"role": "assistant", "text": "late"})
        assert b"UNIQUE-TEXT" not in path.read_bytes() and b.id not in [c["id"] for c in chats.list()] and Chats(path).get(b.id) is None
        print("deleted: also gone from the file's bytes")

        # The file removed while the program runs, broken files, a place that can't be written.
        chats.close()
        path.unlink()
        chats = Chats(path)
        chats.add(a := chats.new("sim"), {"role": "user", "text": "one"})
        if os.name != "nt":                         # Windows does not let an open file be deleted
            path.unlink()
            chats.add(a, {"role": "assistant", "text": "two"})
            assert len(Chats(path).get(a.id).history) == 2 and not chats.problem
        chats.close()
        for content in (b"this is no database, " * 300, b"SQLite format 3\x00" + b"\xff" * 5000):
            path.write_bytes(content)
            chats = Chats(path)
            chats.add(chats.new("sim"), {"role": "user", "text": "new"})
            assert not chats.problem and len(chats.list()) == 1
            chats.close()
        kept = list(path.parent.glob("chats_broken_*"))
        assert len(kept) == 2 and {k.stat().st_size for k in kept} == {6300, 5016}, "the broken files are kept as they were"
        row = sqlite3.connect(path)
        row.execute("UPDATE chats SET messages = 'no json'")
        row.commit()
        row.close()
        chats = Chats(path)
        assert chats.get(chats.list()[0]["id"]) is None and chats.delete(chats.list()[0]["id"])
        blocked = Path(folder) / "file"
        blocked.write_text("x")
        memory = Chats(blocked / "chats.sqlite")
        memory.add(c := memory.new("sim"), {"role": "user", "text": "in memory"})
        assert memory.problem == NOT_SAVED and memory.list()[0]["id"] == c.id
        for c in (chats, again, memory):
            c.close()
    print("chats.py self-test passed (temporary folder)")


if __name__ == "__main__":
    self_test()
