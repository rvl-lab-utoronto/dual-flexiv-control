"""Private local transcripts of continuous decisions.

Record Opus Messages bodies and visible Astra exchanges in the same format.
Headers, other requests and exception text never enter the transcript.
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

from .responses import RejectedReply

log = logging.getLogger(__name__)


def usage_counts(usage):
    """Persist only billable token counters, including both providers' cache lifetimes."""
    def field(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    def counts(obj, *names):
        return {key: value for key in names if type(value := field(obj, key)) is int and value >= 0}

    result = counts(usage, "input_tokens", "output_tokens", "cache_creation_input_tokens",
                    "cache_read_input_tokens")
    creation = counts(field(usage, "cache_creation"), "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
    if creation:
        result["cache_creation"] = creation
    details = field(usage, "input_tokens_details")
    breakdown = counts(details, "cached_tokens", "cache_write_tokens")
    writes = counts(field(details, "cache_write_tokens_details"), "ttl_30m_tokens", "ttl_12h_tokens")
    if writes:
        breakdown["cache_write_tokens_details"] = writes
    if breakdown:
        result["input_tokens_details"] = breakdown
    output = counts(field(usage, "output_tokens_details"), "reasoning_tokens")
    if output:
        result["output_tokens_details"] = output
    return result


def _visible_blocks(blocks):
    """Project both new and replayed Astra turns without private reasoning or SDK metadata."""
    visible = []
    for block in blocks:
        if block.type == "reasoning":
            # Only the public summary goes to the shared Opus/Astra timeline.
            # Keep the original item intact in memory for Responses replay.
            parts = getattr(block, "item", {}).get("summary") or []
            summary = "\n\n".join(
                part["text"].strip() for part in parts
                if isinstance(part, dict) and part.get("type") == "summary_text"
                and isinstance(part.get("text"), str) and part["text"].strip()
            )
            if summary:
                visible.append({"type": "thinking", "thinking": summary})
        elif block.type == "text":
            visible.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            visible.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
    return visible


def read_latest_plan(db):
    """Read the final accepted public plan, excluding failed calls and operator notes."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='calls'").fetchone():
        return None
    row = db.execute("SELECT response FROM calls WHERE label='Episode plan' AND result IS NOT NULL "
                     "ORDER BY id DESC LIMIT 1").fetchone()
    if row:
        for block in json.loads(row[0])["content"]:
            if block.get("type") == "tool_use" and block.get("name") == "plan":
                return {k: v for k, v in block["input"].items() if k != "decision_note"}


class Transcript:
    def __init__(self, socket: Path):
        self.directory = socket.parent / "transcripts"
        self.session = uuid.uuid4().hex
        self.path = self.decision = self.call = None
        self._registered = None
        self.disabled = False

    def begin(self, launch, decision):
        self.call = None
        self.decision = decision
        # Only the local skill service's generated launch IDs are file names.
        self.path = (self.directory / f"{launch}.sqlite3"
                     if re.fullmatch("[0-9a-f]{32}", launch) else None)

    def _access(self, action):
        if self.path is None or self.disabled:
            return
        try:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            info = self.directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("private transcript directory required")
            with closing(sqlite3.connect(self.path, timeout=0.1)) as db, db:
                return action(db)
        except Exception as exc:
            # Recording must never cause a retry, alter a choice or stall the controller.
            self.disabled = True
            log.warning("Decision transcript unavailable (%s)", type(exc).__name__)

    def pending_steering(self):
        """Peek at this attachment's inbox. Only an outgoing request consumes it."""
        if self.path is None or self._registered != self.path:
            return []

        def read(db):
            rows = db.execute("""
                SELECT id, message FROM steering JOIN steering_session USING(session)
                WHERE session=? AND call_id IS NULL AND typeof(message)='text'
                  AND length(message) BETWEEN 1 AND 2000 AND instr(message, char(0))=0
                  AND trim(message)<>''
                ORDER BY id LIMIT 8""", (self.session,))
            return [{"id": key, "message": text} for key, text in rows if text.strip()]

        return self._access(read) or []

    def request(self, request):
        if not request.url.path.endswith("/messages") or request.method != "POST":
            self.call = None
            return
        self._request(lambda: json.loads(request.content))

    def record_request(self, *, model, system, messages, tools, max_tokens):
        """Register the normalized request before waiting for Astra, so steering is live."""
        def body():
            history = [{"role": m["role"], "content": _visible_blocks(m["content"])
                        if m["role"] == "assistant" else m["content"]} for m in messages]
            return {"model": model, "system": system, "messages": history, "tools": tools,
                    "max_tokens": max_tokens}

        self._request(body)

    def _request(self, build_body):
        previous = self.call
        self.call = None

        def save(db):
            body = build_body()
            db.execute("CREATE TABLE IF NOT EXISTS messages (digest TEXT PRIMARY KEY, body TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY, session TEXT, decision TEXT, started REAL,
                request TEXT, response TEXT, result TEXT, failure TEXT, label TEXT)""")
            if self._registered != self.path:
                db.execute("""CREATE TABLE IF NOT EXISTS steering (
                    id INTEGER PRIMARY KEY, session TEXT NOT NULL, created REAL NOT NULL,
                    message TEXT NOT NULL, call_id INTEGER)""")
                db.execute("CREATE TABLE IF NOT EXISTS steering_session (session TEXT PRIMARY KEY)")
                db.execute("DELETE FROM steering_session")
                db.execute("INSERT INTO steering_session VALUES (?)", (self.session,))
            # SDK retries run the request hook again, before failure() can
            # record the final exception. Don't leave the old attempt waiting.
            if previous is not None:
                db.execute("""UPDATE calls SET failure='Retried by SDK'
                              WHERE id=? AND response IS NULL AND failure IS NULL""", (previous,))
            # Replayed messages (especially camera images) occupy disk only once.
            refs = []
            for message in body["messages"]:
                text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
                digest = hashlib.sha256(text.encode()).hexdigest()
                db.execute("INSERT OR IGNORE INTO messages VALUES (?, ?)", (digest, text))
                refs.append(digest)
            messages = body["messages"]
            body["messages"] = refs
            self.call = db.execute(
                "INSERT INTO calls(session, decision, started, request) VALUES (?,?,?,?)",
                (self.session, self.decision, time.time(), json.dumps(body))).lastrowid

            # Only the final top-level user block can introduce new steering.
            # Replays and tool output must never move a previous delivery receipt.
            last = messages[-1] if messages else {}
            blocks = last.get("content")
            if last.get("role") == "user" and isinstance(blocks, list) and blocks:
                text = blocks[-1].get("text", "")
                if text.startswith('{"operator_steering":'):
                    batch = json.loads(text)["operator_steering"]
                    db.executemany("""UPDATE steering SET call_id=?
                        WHERE session=? AND id=? AND message=? AND (call_id IS NULL OR call_id=?)""",
                        [(self.call, self.session, row["id"], row["message"], previous) for row in batch])
            return True

        if self._access(save):
            self._registered = self.path

    def response(self, response):
        if self.call is None or not response.is_success:
            return
        # Messages.create is non-streaming. HTTPX caches these bytes for the SDK.
        payload = response.read()
        self._response(lambda: json.loads(payload))

    def record_response(self, reply):
        """Save a normalized Astra reply without serializing the raw Responses API output."""
        def body():
            result = {"role": "assistant", "content": _visible_blocks(reply.content),
                      "stop_reason": reply.stop_reason}
            if usage := getattr(reply, "usage", None):
                result["usage"] = usage_counts(usage)
            return result

        self._response(body)

    def _response(self, build_body):
        if self.call is None:
            return

        def save(db):
            body = build_body()
            tools = [b for b in body["content"] if b.get("type") == "tool_use"]
            label = ", ".join(str(b.get("name")) for b in tools) or "Text"
            if len(tools) == 1 and label == "choose":
                choice = tools[0].get("input", {}).get("choice")
                label = " → ".join(map(str, choice)) if isinstance(choice, list) else str(choice)
            if body.get("stop_reason") in ("max_tokens", "model_context_window_exceeded"):
                label = "Incomplete · " + label
            db.execute("UPDATE calls SET response=?, label=? WHERE id=?",
                       (json.dumps(body), label[:120], self.call))

        self._access(save)

    def latest_plan(self):
        """Restore only a successful local plan from this launch, never a rejected draft."""
        return self._access(read_latest_plan)

    def result(self, block, *, label=None):
        if self.call is not None:
            self._access(lambda db: db.execute("UPDATE calls SET result=?, label=coalesce(?, label) WHERE id=?",
                                              (json.dumps(block), label, self.call)))

    def failure(self, exc):
        if self.call is not None:
            reason = exc.issue.value if isinstance(exc, RejectedReply) else type(exc).__name__
            self._access(lambda db: db.execute("UPDATE calls SET failure=? WHERE id=?",
                                              (reason, self.call)))
