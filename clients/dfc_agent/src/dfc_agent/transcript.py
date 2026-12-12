"""Private local transcripts of the synchronous Opus Messages API.

Collect only JSON bodies for continuous decisions. Headers, other requests and
exception text (which can contain credentials) never enter the transcript.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
import uuid

log = logging.getLogger(__name__)


class Transcript:
    def __init__(self, socket: Path):
        self.directory = socket.parent / "transcripts"
        self.session = uuid.uuid4().hex
        self.path = self.decision = self.call = None
        self.disabled = False

    def begin(self, launch, decision):
        self.call = None
        self.decision = decision
        # Only the local skill service's generated launch IDs are file names.
        self.path = (self.directory / f"{launch}.sqlite3"
                     if re.fullmatch("[0-9a-f]{32}", launch) else None)

    def _write(self, action):
        if self.path is None or self.disabled:
            return
        try:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            info = self.directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("private transcript directory required")
            with closing(sqlite3.connect(self.path, timeout=0.1)) as db, db:
                action(db)
        except Exception as exc:
            # Recording must never cause a retry, alter a choice or stall the controller.
            self.disabled = True
            log.warning("Opus transcript unavailable (%s)", type(exc).__name__)

    def request(self, request):
        self.call = None
        if not request.url.path.endswith("/messages") or request.method != "POST":
            return

        def save(db):
            body = json.loads(request.content)
            db.execute("CREATE TABLE IF NOT EXISTS messages (digest TEXT PRIMARY KEY, body TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, session TEXT, decision TEXT, started REAL,
                request TEXT, response TEXT, result TEXT, failure TEXT, label TEXT)""")
            # Replayed messages (especially camera images) occupy disk only once.
            refs = []
            for message in body["messages"]:
                text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
                digest = hashlib.sha256(text.encode()).hexdigest()
                db.execute("INSERT OR IGNORE INTO messages VALUES (?, ?)", (digest, text))
                refs.append(digest)
            body["messages"] = refs
            self.call = db.execute(
                "INSERT INTO calls(session, decision, started, request) VALUES (?,?,?,?)",
                (self.session, self.decision, time.time(), json.dumps(body))).lastrowid

        self._write(save)

    def response(self, response):
        if self.call is None or not response.is_success:
            return
        # Messages.create is non-streaming. HTTPX caches these bytes for the SDK.
        payload = response.read()

        def save(db):
            body = json.loads(payload)
            tools = [b for b in body["content"] if b.get("type") == "tool_use"]
            label = ", ".join(str(b.get("name")) for b in tools) or "Text"
            if len(tools) == 1 and label == "choose":
                choice = tools[0].get("input", {}).get("choice")
                label = " → ".join(map(str, choice)) if isinstance(choice, list) else str(choice)
            db.execute("UPDATE calls SET response=?, label=? WHERE id=?",
                       (payload.decode(), label[:120], self.call))

        self._write(save)

    def result(self, block):
        if self.call is not None:
            self._write(lambda db: db.execute("UPDATE calls SET result=? WHERE id=?",
                                              (json.dumps(block), self.call)))

    def failure(self, exc):
        if self.call is not None:
            self._write(lambda db: db.execute("UPDATE calls SET failure=? WHERE id=?",
                                              (type(exc).__name__, self.call)))
