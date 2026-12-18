"""Launch- and attachment-scoped operator messages for local decision agents."""

from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
from typing import NamedTuple
from urllib.parse import urlsplit

from nicegui import run, ui

from . import skill_panel, stx
from .session import _runtime_dir

_LIMIT = 2000
_PENDING = 8
_MODELS = {
    "anthropic:claude-opus-5-5": "Opus",
    "openai:gpt-6-astra": "GPT-6 Astra",
    "openai:gpt-6.2-astra": "GPT-6.2 Astra",
    "openai:gpt-6.3-astra": "GPT-6.3 Astra",
}


def conversation_model(model: str | None) -> str | None:
    """The server reports provider:model, while local transcripts use bare model IDs."""
    for spec, label in _MODELS.items():
        if model in (spec, spec.partition(":")[2]):
            return label
    return None


class _Target(NamedTuple):
    path: Path
    session: str
    model: str


def _active(base, status, path):
    current = status.get("current") or {}
    agent = status.get("agent") or {}
    runtime = Path(_runtime_dir())
    return bool(path and urlsplit(base).hostname in {"127.0.0.1", "localhost", "::1"}
                and status.get("serving_backend") == "dfc-skill-server"
                and status.get("runtime_dir") == str(runtime)
                and re.fullmatch(r"[a-f0-9]{32}", path.stem)
                and path == runtime / "agent" / "transcripts" / (path.stem + ".sqlite3")
                and current.get("launch_id") == path.stem
                and current.get("agent_mode") == "continuous" and agent.get("attached") is True
                and isinstance(agent.get("model"), str) and agent["model"] in _MODELS)


def _connect(path, mode):
    file, directory = path.lstat(), path.parent.lstat()
    if (not stat.S_ISREG(file.st_mode) or path.resolve() != path or file.st_uid != os.getuid()
            or file.st_mode & 0o022 or directory.st_uid != os.getuid() or directory.st_mode & 0o077):
        raise PermissionError("private transcript required")
    db = sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=.2)
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def _registered(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='steering_session'").fetchone():
        return None
    row = db.execute("""SELECT session FROM steering_session
                        WHERE session=(SELECT session FROM calls ORDER BY id DESC LIMIT 1)""").fetchone()
    return row[0] if row else None


def _state(base, status, path):
    active = _active(base, status, path)
    if not path or not path.is_file():
        return None, "Waiting for a local agent conversation.", []
    with closing(_connect(path, "ro")) as db:
        db.execute("BEGIN")
        session = _registered(db)
        if not session:
            return None, ("Steering is available on the next agent launch." if active else
                          "This conversation is read-only."), []
        rows = db.execute("""
            SELECT s.message, s.call_id, c.response IS NOT NULL, c.failure IS NOT NULL
            FROM steering s LEFT JOIN calls c ON c.id = s.call_id AND c.session = s.session
            WHERE s.session=? ORDER BY s.id DESC LIMIT ?
        """, (session, _PENDING)).fetchall()
    receipts = []
    latest_call = None
    for message, call, received, failed in rows:
        if latest_call and call != latest_call:
            break  # All queued messages and the last submitted batch.
        latest_call = call
        if received:
            label = f"Received · #{call}"
        elif failed or (call and not active):
            label = "Delivery unconfirmed"
        elif call:
            label = f"Sending · #{call}"
        else:
            label = "Queued" if active else "Unsent"
        receipts.append((label, message))
    if not active:
        return None, "No active agent connection. Messages are disabled.", receipts
    model = status["agent"]["model"]
    hint = f"Sent with the next {_MODELS[model]} request. Use Stop to interrupt motion."
    return _Target(path, session, model), hint, receipts


def _enqueue(base, target, message):
    """Refresh status and check the registered peer inside the write transaction."""
    if not isinstance(message, str) or not message.strip() or len(message) > _LIMIT or "\0" in message:
        return "Enter a message of up to 2,000 characters."
    code, status = skill_panel.get(base, "/status", timeout_s=1.5)
    if (code != 200 or not isinstance(status, dict) or not _active(base, status, target.path)
            or status["agent"]["model"] != target.model):
        return "The live run changed or disconnected. Message not sent."
    with closing(_connect(target.path, "rw")) as db:
        db.execute("BEGIN IMMEDIATE")
        if _registered(db) != target.session:
            return "The agent reconnected. Message not sent."
        count, = db.execute("SELECT count(*) FROM steering WHERE session=? AND call_id IS NULL",
                            (target.session,)).fetchone()
        if count >= _PENDING:
            return "Eight messages are already queued. Wait for the next request."
        db.execute("INSERT INTO steering(session, created, message) VALUES (?,?,?)",
                   (target.session, time.time(), message.strip()))
        db.commit()
    return None


class SteeringBox:
    def __init__(self, base):
        self.base, self.target = base, None
        self.pinned = False
        self.busy = False
        self.error = ""
        self.hint = ""
        self.serial = 0
        with stx.el("footer", "cap-steering"):
            with stx.el("div", "cap-steering-content"):
                self.receipts = stx.raw("", "cap-receipts", role="status", aria_live="polite")
                self.receipts.set_visibility(False)
                with stx.el("div", "cap-compose"):
                    self.input = ui.textarea(placeholder="Message agent…", on_change=self._changed).props(
                        f'borderless dense autogrow rows=1 maxlength={_LIMIT} aria-label="Message agent"')
                    self.input.on("keydown", self.send, js_handler="""e => {
                        if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
                            e.preventDefault();
                            if (!e.repeat) emit();
                        }
                    }""")
                    self.button = ui.button(icon="arrow_upward", on_click=self.send).props(
                        'round unelevated aria-label="Send to agent" title="Send to agent (Enter)"')
                with stx.el("div", "cap-compose-help"):
                    self.info = ui.label().props('role="status"')
                    ui.label("Shift + Enter for a new line").classes("cap-compose-keys")
        self._controls()

    def _controls(self):
        self.input.set_enabled(self.target is not None and not self.pinned and not self.busy)
        self.button.set_enabled(self.input.enabled and bool((self.input.value or "").strip()))
        self.info.set_text(self.error or ("Queuing…" if self.busy else self.hint))
        self.info.classes(add="cap-send-error" if self.error else "", remove="" if self.error else "cap-send-error")

    def _changed(self):
        self.error = ""
        self._controls()

    def _receipts(self, rows):
        html = "".join(f'<div><b>{stx.esc(label)}</b><span>{stx.esc(message)}</span></div>'
                       for label, message in reversed(rows))
        if html != self.receipts.content:
            self.receipts.set_content(html)
        self.receipts.set_visibility(bool(rows))

    async def update(self, status, path, pinned):
        self.serial += 1
        serial = self.serial
        try:
            target, hint, rows = await run.io_bound(_state, self.base, status, path)
        except (OSError, ValueError, sqlite3.Error):
            target, hint, rows = None, "Steering unavailable. Retrying…", []
        if serial != self.serial:
            return
        self.pinned = pinned
        if pinned and target:
            hint = "Select Follow latest to message the live conversation."
            self.error = ""
        if self.target != target:
            self.input.set_value("")
            self.error = ""
        self.target, self.hint = target, hint
        self._receipts([] if pinned else rows)
        self._controls()

    async def send(self):
        target, message = self.target, self.input.value
        if not target or self.pinned or self.busy or not (message or "").strip():
            return
        self.busy = True
        self.serial += 1
        self._controls()
        try:
            error = await run.io_bound(_enqueue, self.base, target, message)
        except (OSError, ValueError, sqlite3.Error):
            error = "Could not queue this message. Check the connection and try again."
        finally:
            self.busy = False
        if self.target == target:
            self.error = error or ""
            if not error:
                self.input.set_value("")
                if not self.pinned:
                    self._receipts([("Queued", message.strip())])
            if not self.pinned:
                self.input.run_method("focus")
        self._controls()
