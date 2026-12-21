"""Immutable simulation projects and a local coding worker's durable mailbox.

A project's revisions are commits in the bank's branch of the git skill store,
beside the skills they test. The worker's mailbox is a private SQLite queue.
Source and observations stay opaque here. A revision is published before the
reply that names it.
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
from dual_flexiv_control import skill_bank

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
    """The simulation projects of one bank, in the same branch as DesignStore, and that bank's coding jobs."""

    def __init__(self, directory: Path, scope: dict | None):
        """``scope`` is the bank's scope fields, as DesignStore has them; None is the worker's view of every job."""
        if scope is not None and (not isinstance(scope, dict) or not scope):
            raise ValueError("expected the profile scope fields")
        self.fields = scope
        self.scope = skill_bank.digest(scope) if scope else b""
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.bank = skill_bank.Bank(self.directory, scope) if scope else None
        self.path = self.directory / "simulations.sqlite3"
        with closing(self._connect()) as db:
            db.executescript("""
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
            # The worker claims jobs across banks: each job names the bank its revision goes to.
            if "fields" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN fields TEXT")

    def _view(self):
        # The worker's view of the mailbox belongs to no bank and sees no project.
        return (self.bank.view() if self.bank else None) or skill_bank.View(skill_bank.Repo(self.directory), None)

    @staticmethod
    def _projects(view):
        return [{"name": name, **{key: entry[key] for key in ("revision", "summary", "digest")},
                 "order": entry["order"]} for name, entry in view.json("simulations.json", {}).items()]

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
        rows = sorted(self._projects(self._view()), key=lambda row: -row["order"])[:limit]
        return [{key: value for key, value in row.items() if key != "order"} for row in rows]

    def catalog(self):
        with self._write() as db:
            self._expire(db)
            projects = sorted(self._projects(self._view()), key=lambda row: row["name"])
            for row in projects:
                del row["order"]
            jobs = db.execute("""
                SELECT job_id, name, agent, status, base_revision, revision, created_at, updated_at
                FROM jobs WHERE scope=? ORDER BY created_at DESC, rowid DESC LIMIT 16
            """, (self.scope,))
            return {"ok": True, "simulations": list(map(dict, projects)), "jobs": list(map(dict, jobs))}

    def get(self, name, revision=None):
        _check(name, revision)
        view = self._view()
        entry = view.json("simulations.json", {}).get(name)
        if entry is not None and revision is not None and revision != entry["revision"]:
            # An earlier revision is the bank as the commit that saved it left it.
            view = view.at(skill_bank.SIMULATION, f"{name} r{revision}")
            entry = view.json("simulations.json", {}).get(name) if view else None
        if entry is None or (revision is not None and entry["revision"] != revision):
            raise ValueError(f"unknown simulation or revision for {name!r}")
        prefix = f"simulations/{name}/"
        files = {path[len(prefix):]: data.decode() for path, data in view.many(view.paths(prefix)).items()}
        if digest(files) != entry["digest"]:
            raise ValueError(f"simulation digest mismatch for {name!r}")
        return {"ok": True, "name": name, "revision": entry["revision"], "summary": entry["summary"],
                "digest": entry["digest"], "files": files}

    def inspect(self, name, revision=None, filename=None):
        meta = self.get(name, revision)
        files = meta.pop("files")
        if filename is not None:
            if not isinstance(filename, str) or filename not in files:
                raise ValueError("unknown simulation file")
            meta["source"] = files[filename]
        return {**meta, "files": sorted(files)}

    @staticmethod
    def _check_base(view, name, revision):
        _check(name, revision)
        current = view.json("simulations.json", {}).get(name, {}).get("revision")
        if current != revision:
            if current is None:
                raise ValueError(f"unknown simulation or revision for {name!r}")
            raise ValueError(f"simulation {name!r} requires revision {current}")

    def _save(self, draft, name, files, summary, revision):
        """Put the next revision of a project into a draft of the bank; the caller commits it."""
        self._check_base(draft, name, revision)
        _text(summary, "summary", 4096)
        sha = digest(files)  # Validates all filenames, text and size bounds.
        next_revision = (revision or 0) + 1
        prefix = f"simulations/{name}/"
        for path in draft.paths(prefix):
            if path[len(prefix):] not in files:
                draft.write(path, None)
        for filename, text in files.items():
            draft.write(prefix + filename, text)
        stored = draft.json("simulations.json", {})
        stored[name] = {"revision": next_revision, "summary": summary, "digest": sha,
                        "order": 1 + max((entry["order"] for entry in stored.values()), default=0)}
        draft.put("simulations.json", stored)
        return dict(ok=True, name=name, revision=next_revision, summary=summary, digest=sha)

    def _publish(self, name, files, summary, revision, guard=None):
        with self.bank.write() as draft:
            result = self._save(draft, name, files, summary, revision)
            draft.commit(f"Simulation {name} r{result['revision']}: {summary.strip().splitlines()[0]}",
                         trailers=[(skill_bank.SIMULATION, f"{name} r{result['revision']}")],
                         guard=guard or nullcontext)
            return result

    def save(self, name, files, summary, revision=None, *, commit_guard=None):
        return self._publish(name, files, summary, revision, commit_guard)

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
            self._check_base(self._view(), name, revision)
            self._expire(db, global_queue=True)
            if token and db.execute("SELECT 1 FROM jobs WHERE token!='' AND token=?", (token,)).fetchone():
                raise ValueError("this coding slot has already been used")
            pending, = db.execute("SELECT COUNT(*) FROM jobs WHERE deadline IS NOT NULL").fetchone()
            if pending >= _MAX_PENDING:
                raise ValueError("simulation coding queue is full")
            now = time.time()
            db.execute("""
                INSERT INTO jobs (job_id, scope, fields, name, agent, instruction, template, base_revision,
                                  token, status, created_at, updated_at, deadline)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?)
            """, (job_id, self.scope, json.dumps(self.fields), name, agent, instruction, template, revision,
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
                SELECT job_id, scope, fields, name, agent, instruction, base_revision AS revision, template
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
            # The bank this job's revision belongs to, for SimulationStore(directory, fields).
            return {**row, "fields": json.loads(row["fields"]), "snapshot": snapshot}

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
                    # Published while the mailbox is locked, just before the reply that names it.
                    revision = self._publish(row["name"], files, summary, revision)["revision"]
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
