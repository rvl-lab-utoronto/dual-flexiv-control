"""Immutable simulation projects and a local coding worker's durable mailbox.

Source and observations stay opaque here. A revision and the reply naming it
become visible in the same transaction.
"""

from __future__ import annotations

from contextlib import closing, contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
import uuid

from dfc_policy_client.session import SIMULATION_NAME_PATTERN

from .simulation_project import digest

_MAX_PENDING = 3
_MAX_SNAPSHOT = 128 << 20
_QUEUE_TIMEOUT = 90
_RUN_TIMEOUT = 60 * 60
_AGENTS = ("codex", "fable")


def _check(name, revision=None):
    if not isinstance(name, str) or not re.fullmatch(SIMULATION_NAME_PATTERN, name):
        raise ValueError("invalid simulation name")
    if revision is not None and (type(revision) is not int or not 1 <= revision < 2**63):
        raise ValueError("invalid simulation revision")


def _text(value, label, limit):
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > limit:
        raise ValueError(f"{label} must be nonblank text of up to {limit} UTF-8 bytes")


def _token(token):
    if not isinstance(token, str) or len(token) > 256:
        raise ValueError("invalid coding session token")


class SimulationStore:
    """Scope agent operations by the same digest as DesignStore."""

    def __init__(self, directory: Path, scope: bytes):
        if not isinstance(scope, bytes):
            raise ValueError("expected a binary profile scope")
        self.scope = scope
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.directory / "simulations.sqlite3"
        with closing(self._connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS simulations (
                    scope BLOB NOT NULL, name TEXT NOT NULL, revision INTEGER NOT NULL,
                    summary TEXT NOT NULL, digest TEXT NOT NULL, files TEXT NOT NULL,
                    PRIMARY KEY (scope, name, revision)
                );
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY, scope BLOB NOT NULL, name TEXT NOT NULL,
                    agent TEXT NOT NULL, instruction TEXT NOT NULL, template TEXT,
                    base_revision INTEGER, token TEXT NOT NULL, status TEXT NOT NULL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, deadline REAL,
                    revision INTEGER, summary TEXT, error TEXT, diagnostics TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS single_use ON jobs(token) WHERE token!='';
                CREATE INDEX IF NOT EXISTS pending ON jobs(deadline) WHERE deadline IS NOT NULL;
                CREATE INDEX IF NOT EXISTS recent ON jobs(scope, created_at);
                -- Keep large camera snapshots out of status updates and history scans.
                CREATE TABLE IF NOT EXISTS snapshots (job_id TEXT PRIMARY KEY, data BLOB NOT NULL);
                CREATE TRIGGER IF NOT EXISTS release_snapshot AFTER UPDATE OF deadline ON jobs
                WHEN NEW.deadline IS NULL BEGIN
                    DELETE FROM snapshots WHERE job_id=NEW.job_id;
                END;
            """)

    def _connect(self, *, timeout=5):
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("simulations require a private directory owned by this user (0700)")
        if self.path.is_symlink():
            raise ValueError("simulation database must not be a symbolic link")
        db = sqlite3.connect(self.path, timeout=timeout)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete=ON")
        return db

    @contextmanager
    def _write(self, commit_guard=None):
        with closing(self._connect()) as db:
            # Acquire locks before checking revisions and before entering any
            # live decision guard. Closing rolls back a refused decision.
            db.execute("BEGIN EXCLUSIVE")
            yield db
            with (commit_guard or nullcontext)():
                db.commit()

    def _expire(self, db, *, global_queue=False):
        # Never automatically retry a possibly billable job after a crash.
        now = time.time()
        db.execute("""
            UPDATE jobs SET status='failed', error='Coding job expired', updated_at=?, deadline=NULL
            WHERE deadline <= ? AND (? OR scope=?)
        """, (now, now, global_queue, self.scope))

    def recent_projects(self, limit):
        """A nonblocking offer must not expire jobs, read files or wait for a writer."""
        with closing(self._connect(timeout=0)) as db:
            rows = db.execute("""
                SELECT s.name, s.revision, s.summary, s.digest
                FROM simulations AS s
                JOIN (SELECT scope, name, MAX(revision) AS revision FROM simulations
                      WHERE scope=? GROUP BY scope, name) USING(scope, name, revision)
                ORDER BY s.rowid DESC LIMIT ?
            """, (self.scope, limit))
            return [dict(row) for row in rows]

    def catalog(self):
        with self._write() as db:
            self._expire(db)
            projects = db.execute("""
                SELECT name, revision, summary, digest FROM simulations
                JOIN (SELECT scope, name, MAX(revision) AS revision FROM simulations
                      WHERE scope=? GROUP BY scope, name) USING(scope, name, revision)
                ORDER BY name
            """, (self.scope,))
            jobs = db.execute("""
                SELECT job_id, name, agent, status, base_revision, revision, created_at, updated_at
                FROM jobs WHERE scope=? ORDER BY created_at DESC, rowid DESC LIMIT 16
            """, (self.scope,))
            return {"ok": True, "simulations": list(map(dict, projects)), "jobs": list(map(dict, jobs))}

    def get(self, name, revision=None):
        _check(name, revision)
        with closing(self._connect()) as db:
            row = db.execute("""
                SELECT name, revision, summary, digest, files FROM simulations
                WHERE scope=? AND name=? AND (? IS NULL OR revision=?)
                ORDER BY revision DESC LIMIT 1
            """, (self.scope, name, revision, revision)).fetchone()
        if row is None:
            raise ValueError(f"unknown simulation or revision for {name!r}")
        files = json.loads(row["files"])
        if digest(files) != row["digest"]:
            raise ValueError(f"simulation digest mismatch for {name!r}")
        return {"ok": True, **row, "files": files}

    def inspect(self, name, revision=None, filename=None):
        meta = self.get(name, revision)
        files = meta.pop("files")
        if filename is not None:
            if not isinstance(filename, str) or filename not in files:
                raise ValueError("unknown simulation file")
            meta["source"] = files[filename]
        return {**meta, "files": sorted(files)}

    def _check_base(self, db, name, revision):
        _check(name, revision)
        current, = db.execute("SELECT MAX(revision) FROM simulations WHERE scope=? AND name=?",
                              (self.scope, name)).fetchone()
        if current != revision:
            if current is None:
                raise ValueError(f"unknown simulation or revision for {name!r}")
            raise ValueError(f"simulation {name!r} requires revision {current}")

    def _save(self, db, name, files, summary, revision):
        self._check_base(db, name, revision)
        _text(summary, "summary", 4096)
        sha = digest(files)  # Validates all filenames, text and size bounds.
        next_revision = (revision or 0) + 1
        db.execute("""
            INSERT INTO simulations (scope, name, revision, summary, digest, files)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (self.scope, name, next_revision, summary, sha, json.dumps(files, ensure_ascii=False)))
        return dict(ok=True, name=name, revision=next_revision, summary=summary, digest=sha)

    def save(self, name, files, summary, revision=None, *, commit_guard=None):
        with self._write(commit_guard) as db:
            return self._save(db, name, files, summary, revision)

    def enqueue(self, name, agent, instruction, revision, template, snapshot, *,
                commit_guard=None, token=""):
        _token(token)
        _text(instruction, "instruction", 8192)
        if agent not in _AGENTS:
            raise ValueError("expected codex or fable")
        if template not in (("jenga", "empty") if revision is None else (None,)):
            raise ValueError("choose a template only when creating a simulation")
        if not isinstance(snapshot, bytes) or not 0 < len(snapshot) <= _MAX_SNAPSHOT:
            raise ValueError("expected a frozen simulation snapshot of up to 128 MiB")
        job_id = uuid.uuid4().hex
        with self._write(commit_guard) as db:
            self._check_base(db, name, revision)
            self._expire(db, global_queue=True)
            if token and db.execute("SELECT 1 FROM jobs WHERE token!='' AND token=?", (token,)).fetchone():
                raise ValueError("this coding slot has already been used")
            pending, = db.execute("SELECT COUNT(*) FROM jobs WHERE deadline IS NOT NULL").fetchone()
            if pending >= _MAX_PENDING:
                raise ValueError("simulation coding queue is full")
            now = time.time()
            db.execute("""
                INSERT INTO jobs (job_id, scope, name, agent, instruction, template, base_revision,
                                  token, status, created_at, updated_at, deadline)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
            """, (job_id, self.scope, name, agent, instruction, template, revision,
                  token, now, now, now + _QUEUE_TIMEOUT))
            db.execute("INSERT INTO snapshots (job_id, data) VALUES (?, ?)", (job_id, snapshot))
        return dict(ok=True, job_id=job_id, status="queued")

    def claim(self, agents: tuple, *, token=""):
        """Local worker only. Claim across profiles, pinning the requested worker session."""
        _token(token)
        if not agents or any(agent not in _AGENTS for agent in agents):
            raise ValueError("expected a coding agent allowlist")
        with self._write() as db:
            self._expire(db, global_queue=True)
            row = db.execute("""
                SELECT job_id, scope, name, agent, instruction, base_revision AS revision, template
                FROM jobs
                WHERE deadline IS NOT NULL AND status='queued' AND token=? AND agent IN (?, ?)
                ORDER BY created_at, rowid LIMIT 1
            """, (token, *(name if name in agents else None for name in _AGENTS))).fetchone()
            if row is None:
                return None
            snapshot, = db.execute("SELECT data FROM snapshots WHERE job_id=?", (row["job_id"],)).fetchone()
            now = time.time()
            db.execute("UPDATE jobs SET status='running', updated_at=?, deadline=? WHERE job_id=?",
                       (now, now + _RUN_TIMEOUT, row["job_id"]))
            return {**row, "snapshot": snapshot}

    def job(self, job_id):
        with self._write() as db:
            self._expire(db)
            row = db.execute("""
                SELECT job_id, name, agent, status, base_revision, revision, summary, error,
                       diagnostics, created_at, updated_at FROM jobs WHERE scope=? AND job_id=?
            """, (self.scope, job_id)).fetchone()
        if row is None:
            raise ValueError("unknown simulation job")
        result = {k: v for k, v in dict(row).items() if v is not None or k == "revision"}
        if "diagnostics" in result:
            result["diagnostics"] = json.loads(result["diagnostics"])
        return {"ok": result["status"] != "failed", **result}

    def finish(self, job_id, *, summary="", files=None, error=None, diagnostics=None):
        """Atomically publish a revision and reply, or reply about the unchanged base."""
        if diagnostics is not None:
            diagnostics = json.dumps(diagnostics, ensure_ascii=False, allow_nan=False)
            if len(diagnostics.encode()) > 64 << 10:
                raise ValueError("simulation diagnostics exceed 64 KiB")
        if error is not None:
            _text(error, "error", 4096)
        else:
            _text(summary, "summary", 4096)
        with self._write() as db:
            row = db.execute("""
                SELECT name, base_revision, deadline FROM jobs
                WHERE scope=? AND job_id=? AND status='running'
            """, (self.scope, job_id)).fetchone()
            if row is None:
                raise ValueError("unknown or inactive simulation job")
            revision = row["base_revision"]
            if row["deadline"] <= time.time():
                error = "Coding job expired"
            elif files is not None and error is None:
                try:
                    revision = self._save(db, row["name"], files, summary, revision)["revision"]
                except ValueError as exc:
                    error = str(exc)
            db.execute("""
                UPDATE jobs SET status=?, revision=?, summary=?, error=?, diagnostics=?, updated_at=?, deadline=NULL
                WHERE scope=? AND job_id=?
            """, ("failed" if error else "completed", None if error else revision, summary,
                  error, diagnostics, time.time(), self.scope, job_id))
        return self.job(job_id)

    def history(self, name):
        _check(name)
        with closing(self._connect()) as db:
            rows = db.execute("""
                SELECT instruction, summary FROM jobs
                WHERE scope=? AND name=? AND status='completed'
                ORDER BY updated_at DESC, rowid DESC LIMIT 4
            """, (self.scope, name))
            return list(map(dict, rows))[::-1]
