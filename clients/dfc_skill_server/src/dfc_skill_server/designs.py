"""Scoped skill revisions, explicit agent notes and the latest recorded run failure."""

from __future__ import annotations

import builtins
from contextlib import closing, contextmanager, nullcontext
import hashlib
import json
import keyword
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import time

from dfc_policy_client.declarations import normalize
from dfc_policy_client.session import CONTROL_CHOICES, validate_experiments, validate_memory, validate_recall

_MAX_SOURCE = 48 << 10
_MAX_SUMMARY = 512
_MAX_DESIGNS = 64
_MAX_REVISIONS = 256
_MAX_STEPS = 8
_MAX_MEMORIES = 16
# Dots cannot occur in user-supplied keys. Keep automatic summaries out of the quota.
_FAILURE_KEY = "system.last_failure"
_REVIEW_KEY = "system.last_review"
# Bound the rendered review separately from 1 KiB writable notes.
_MAX_REVIEW_BYTES = 24 << 10


def _failure_note(report):
    """Only carry host facts across runs. Exceptions and skill results can contain arbitrary text."""
    attempts = report.get("attempts") or []
    error = report.get("error") or ""
    if (not attempts or not error or report.get("dry_run")
            or report.get("end_reason") in ("stopped", "agent_exit")
            or error.startswith("cancelled")):
        return None
    # The peer can already have detached. Use the capabilities of the peer
    # that made the choice, never those of a subsequent connection.
    choice = next((d for d in reversed(report.get("decisions", ()))
                   if d.get("status") == "accepted"), {})
    if "remember" not in choice.get("tools", ()):
        return None
    attempt = attempts[-1]
    skill = attempt["skill"]
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", skill):
        skill = "anonymous program"
    if type(attempt.get("design_revision")) is int:
        skill += f" revision {attempt['design_revision']}"
    start, end = attempt.get("start_row"), attempt.get("end_row")
    rows = f" ({end - start} command rows)" if type(start) is int and type(end) is int and end >= start else ""
    status = report.get("status")
    reject = status.get("last_reject") if isinstance(status, dict) and status.get("rejected") else None
    if reject:
        reason = "The controller rejected a target."
        if "workspace gate:" in reject:
            detail = " ".join(reject.partition("workspace gate:")[2].split())
            reason = f"Workspace gate rejected a target. It predicted “{detail}”. Physical contact is unconfirmed."
    elif "StaleObservation" in error or "StaleDataError" in error:
        reason = "A required observation was stale or unavailable."
    elif "stale worker target" in error:
        reason = "The worker target was stale."
    elif "TimeoutError" in error:
        reason = "A timeout was reported."
    else:
        reason = "The run ended with an error. See the local run report for details."
    return f"Failed run. Last attempt was {skill}{rows}. {reason}".encode()[:1024].decode(errors="ignore")


def _name(value):
    if (not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,63}", value)
            or keyword.iskeyword(value) or value in CONTROL_CHOICES):
        raise ValueError("expected a public skill identifier up to 64 characters, excluding hold, resume and exit")
    return value


def _check_revision(revision):
    if revision is not None and (type(revision) is not int or not 0 <= revision <= _MAX_REVISIONS):
        raise ValueError("invalid skill revision")


def _available(designs, native):
    """Validate every affected parent, omitting names unavailable in this launch's catalogue."""
    sizes = {}

    def measure(name, path):
        if name not in designs:
            return (1, 0) if name in native else None
        if name in native:
            # A new native name must not silently redirect an existing sequence.
            return None
        if name in path:
            raise ValueError(f"skill composition cycle at {name!r}")
        if name not in sizes:
            steps = designs[name].get("steps")
            if steps is None:
                return 1, 0
            children = [measure(step, path | {name}) for step in steps]
            if None in children:
                sizes[name] = None
                return None
            count = sum(n for n, _ in children)
            depth = 1 + max(d for _, d in children)
            if max(count, depth) > _MAX_STEPS:
                raise ValueError(f"skill {name!r} exceeds {_MAX_STEPS} expanded steps or nesting levels")
            sizes[name] = count, depth
        return sizes[name]

    return {name: info for name, info in designs.items() if measure(name, set()) is not None}


def _read(row):
    record = dict(row)
    steps = record.pop("steps")
    if steps is not None:
        record.pop("source", None)
        record["steps"] = json.loads(steps)
    return record


class DesignStore:
    """A private SQLite catalogue. The caller supplies the rig/profile scope and native names."""

    def __init__(self, directory: Path, scope: dict, reserved: set[str], *, read_only=False):
        if not isinstance(scope, dict) or not scope or not all(isinstance(k, str) for k in scope):
            raise ValueError("a nonempty rig/profile scope is required")
        try:
            key = json.dumps(scope, sort_keys=True, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("invalid rig/profile scope") from exc
        self.scope = hashlib.sha256(key.encode()).digest()
        self.reserved = frozenset(reserved)
        directory = Path(directory)
        self.path = directory / "designs.sqlite3"
        self.read_only = read_only
        if read_only:
            return
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS designs (
                    scope BLOB NOT NULL,
                    name TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    source TEXT,
                    steps TEXT,
                    PRIMARY KEY (scope, name, revision),
                    CHECK ((source IS NULL) != (steps IS NULL))
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS design_declarations (
                    scope BLOB NOT NULL, name TEXT NOT NULL, revision INTEGER NOT NULL,
                    authored_revision INTEGER NOT NULL, declaration TEXT NOT NULL,
                    PRIMARY KEY (scope, name, revision),
                    FOREIGN KEY (scope, name, revision) REFERENCES designs (scope, name, revision)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    scope BLOB NOT NULL,
                    key TEXT NOT NULL,
                    text TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    launch_id TEXT NOT NULL,
                    PRIMARY KEY (scope, key)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS reflection_receipts (
                    scope BLOB NOT NULL,
                    launch_id TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    keys_json TEXT NOT NULL,
                    PRIMARY KEY (scope, launch_id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    scope BLOB NOT NULL, launch_id TEXT NOT NULL, ended REAL NOT NULL,
                    episode INTEGER, skills TEXT NOT NULL, scores TEXT NOT NULL,
                    review TEXT NOT NULL, PRIMARY KEY (scope, launch_id)
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS recent_experiments ON experiments(scope, ended DESC, launch_id)")

    def _connect(self):
        info = self.path.parent.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("skill designs require a private directory owned by this user (0700)")
        if self.read_only:
            db = sqlite3.connect(self.path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.2)
        else:
            db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _read_table(self, table):
        # Browsing a fresh profile or an older database must never initialize it.
        if self.read_only and not self.path.is_file():
            yield None
            return
        with closing(self._connect()) as db:
            if self.read_only and not db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                yield None
            else:
                yield db

    def memories(self) -> list[dict]:
        """Latest note per key, most recently updated first."""
        with self._read_table("memories") as db:
            if db is None:
                return []
            return self._memories(db)

    def memory_index(self) -> list[dict]:
        """Keep the last review and its two predecessors together on the private wire."""
        with self._read_table("memories") as db:
            if db is None:
                return []
            db.execute("BEGIN")
            rows = db.execute("""
                SELECT key, CASE WHEN key=? THEN text END AS text, updated_at, launch_id
                FROM memories WHERE scope=? ORDER BY updated_at DESC, key
            """, (_REVIEW_KEY, self.scope))
            notes = [dict(row) if row["key"] == _REVIEW_KEY else {"key": row["key"]} for row in rows]
            latest = next((n for n in notes if n["key"] == _REVIEW_KEY), None)
            if latest and db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiments'").fetchone():
                previous = db.execute("""
                    SELECT launch_id, review AS text, ended AS updated_at FROM experiments
                    WHERE scope=? AND ended <= ? AND launch_id != ?
                    ORDER BY ended DESC, launch_id LIMIT 2
                """, (self.scope, latest["updated_at"], latest["launch_id"]))
                latest["earlier_reviews"] = [dict(row) for row in previous]
            return notes

    def experiments(self, **filters):
        """Return a bounded index page or a single full public assessment in this scope."""
        validate_experiments(filters)
        detail = "launch_id" in filters
        where, params = ["scope=?"], [self.scope]
        for key in ("launch_id", "episode"):
            if key in filters:
                where.append(f"{key}=?")
                params.append(filters[key])
        if "query" in filters:
            where.append("(instr(lower(skills), ?) OR instr(lower(review), ?))")
            params.extend([filters["query"].strip().lower()] * 2)
        if "axis" in filters:
            where.append("json_extract(scores, ?) = ?")
            params.extend(["$." + filters["axis"], filters["score"]])
        offset = filters.get("offset", 0)
        page = 8
        with self._read_table("experiments") as db:
            rows = [] if db is None else db.execute(f"""
                SELECT launch_id, episode, scores, skills {', review' if detail else ''}
                FROM experiments WHERE {' AND '.join(where)}
                ORDER BY ended DESC, launch_id LIMIT ? OFFSET ?
            """, [*params, page + 1, offset]).fetchall()
        items = []
        for row in rows[:page]:
            item = dict(row)
            for key in ("scores", "skills"):
                item[key] = json.loads(item[key]) if item[key] else None
            if not detail:
                item["skills"] = item["skills"][:8]
            items.append(item)
        if detail:
            if not items:
                raise ValueError("Unknown experiment in this profile")
            return {"experiment": items[0]}
        return {"experiments": items, "next_offset": offset + page if len(rows) > page else None}

    def _insert_experiment(self, db, launch_id, review, *, ended, episode, skills, scores):
        if not review or len(review.encode()) > _MAX_REVIEW_BYTES or not math.isfinite(ended):
            raise ValueError("invalid experiment")
        db.execute("""
            INSERT INTO experiments (scope, launch_id, ended, episode, skills, scores, review)
            VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(scope, launch_id) DO NOTHING
        """, (self.scope, launch_id, ended, episode, json.dumps(skills), json.dumps(scores), review))

    def index_archived_review(self, launch_id, review, experiment):
        """Import a previously published review only with its original scoped receipt."""
        if self.read_only:
            raise ValueError("read-only skill store")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._receipt(db, launch_id) is None:
                raise ValueError("missing scoped review receipt")
            self._insert_experiment(db, launch_id, review, **experiment)

    def recall(self, keys):
        validate_recall({"keys": keys})
        with self._read_table("memories") as db:
            notes = {}
            if db is not None:
                params = ",".join("?" for _ in keys)
                rows = db.execute(f"SELECT key, text, updated_at FROM memories WHERE scope=? AND key IN ({params})",
                                  (self.scope, *keys))
                notes = {row["key"]: dict(row) for row in rows}
        if any(key not in notes for key in keys):
            raise ValueError("Unknown memory key in this profile. Check memory_index.")
        return [notes[key] for key in keys]

    def _memories(self, db):
        rows = db.execute("""
            SELECT key, text, updated_at, launch_id FROM memories
            WHERE scope = ? ORDER BY updated_at DESC, key
        """, (self.scope,))
        return [dict(row) for row in rows]

    def _write_notes(self, db, changes, launch_id, *, previous=None, started=None):
        """Check capacity and any optimistic edits under the same write lock."""
        current = {note["key"]: note for note in self._memories(db)}
        if len((current.keys() | changes.keys()) - {_FAILURE_KEY, _REVIEW_KEY}) > _MAX_MEMORIES:
            raise ValueError(f"memory limit of {_MAX_MEMORIES} reached, update an existing key")
        if previous is not None:
            for key in changes:
                note = current.get(key)
                if note != previous.get(key):
                    raise ValueError(f"memory {key!r} changed since the reflection snapshot")
                if note and note["updated_at"] > started and note["launch_id"] != launch_id:
                    raise ValueError(f"memory {key!r} was updated by another launch after this run started")
        updated_at = time.time()
        db.executemany("""
            INSERT OR REPLACE INTO memories (scope, key, text, updated_at, launch_id)
            VALUES (?, ?, ?, ?, ?)
        """, ((self.scope, key, text, updated_at, launch_id) for key, text in changes.items()))
        return updated_at

    def remember(self, key, text, *, launch_id, commit_guard=nullcontext) -> dict:
        """Save or correct one note, without changing the available skills."""
        if self.read_only:
            raise ValueError("read-only skill store")
        validate_memory({"key": key, "text": text})
        with closing(self._connect()) as db:
            db.execute("BEGIN EXCLUSIVE")
            updated_at = self._write_notes(db, {key: text}, launch_id)
            with commit_guard():
                db.commit()
        return {"key": key, "updated_at": updated_at, "launch_id": launch_id}

    def _receipt(self, db, launch_id):
        row = db.execute("""
            SELECT updated_at, keys_json FROM reflection_receipts WHERE scope=? AND launch_id=?
        """, (self.scope, launch_id)).fetchone()
        if row is None:
            return None
        return [{"key": key, "updated_at": row["updated_at"], "launch_id": launch_id}
                for key in json.loads(row["keys_json"])]

    def reflection_receipt(self, launch_id: str) -> list[dict] | None:
        """Return committed keys and provenance, including [] for a completed no-op."""
        with self._read_table("reflection_receipts") as db:
            return self._receipt(db, launch_id) if db is not None else None

    def apply_reflection(self, notes: list[dict], *, launch_id: str, previous: list[dict],
                         started: float, summary=None, skill=None, simulation=None, experiment=None) -> list[dict]:
        """Atomically apply one post-run reflection to its original memory snapshot."""
        if self.read_only:
            raise ValueError("read-only skill store")
        if not isinstance(launch_id, str) or not launch_id.strip():
            raise ValueError("reflection requires a launch ID")
        if type(started) not in (int, float) or not math.isfinite(started):
            raise ValueError("reflection requires a finite run start time")
        if not isinstance(notes, list) or len(notes) > 4:
            raise ValueError("reflection requires at most 4 memory notes")
        changes = {}
        for note in notes:
            validate_memory(note)
            if note["key"] in changes:
                raise ValueError("reflection requires distinct memory keys")
            changes[note["key"]] = note["text"]
        if not isinstance(previous, list):
            raise ValueError("reflection requires a memory snapshot")
        snapshot = {}
        for note in previous:
            if (not isinstance(note, dict) or not isinstance(note.get("key"), str)
                    or note["key"] in snapshot):
                raise ValueError("invalid memory snapshot")
            snapshot[note["key"]] = note.copy()

        if summary is not None and (
                not isinstance(summary, str) or not summary.strip()
                or len(summary.encode()) > _MAX_REVIEW_BYTES):
            raise ValueError("invalid or oversized episode review")
        if simulation is not None:
            from .simulation_store import SimulationStore

            projects = SimulationStore(self.path.parent, self.scope)
        with closing(self._connect()) as db:
            # A review publishes all its revisions, lessons and receipt together.
            # Both private catalogues use SQLite's default rollback journal.
            if simulation is not None:
                db.execute("ATTACH DATABASE ? AS projects", (str(projects.path),))
            db.execute("BEGIN EXCLUSIVE")
            receipt = self._receipt(db, launch_id)
            if receipt is not None:
                return receipt
            if skill is not None:
                self._save(db, **skill)
            if simulation is not None:
                projects._save(db, **simulation)
            if summary is not None:
                # Replace only this launch's preliminary recap. Keep the end time
                # so a late review cannot displace a more recent episode.
                db.execute("""
                    UPDATE memories SET text=? WHERE scope=? AND key=? AND launch_id=?
                """, (summary, self.scope, _REVIEW_KEY, launch_id))
                if experiment is not None:
                    self._insert_experiment(db, launch_id, summary, **experiment)
            updated_at = self._write_notes(db, changes, launch_id, previous=snapshot, started=started)
            db.execute("""
                INSERT INTO reflection_receipts (scope, launch_id, updated_at, keys_json)
                VALUES (?, ?, ?, ?)
            """, (self.scope, launch_id, updated_at, json.dumps(list(changes))))
            db.commit()
        return [{"key": key, "updated_at": updated_at, "launch_id": launch_id} for key in changes]

    def remember_failure(self, report):
        """Record the latest eligible failure after control has ended, even if the peer is gone."""
        if self.read_only:
            raise ValueError("read-only skill store")
        text = _failure_note(report)
        if text is None:
            return
        self._latest(_FAILURE_KEY, text, report)

    def remember_review(self, report, text):
        """The most recent completed episode, ordered by end time even for backfills."""
        if self.read_only:
            raise ValueError("read-only skill store")
        validate_memory({"key": "review", "text": text})
        self._latest(_REVIEW_KEY, text, report)

    def _latest(self, key, text, report):
        with closing(self._connect()) as db:
            db.execute("""
                INSERT INTO memories (scope, key, text, updated_at, launch_id)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope, key) DO UPDATE SET
                    text=excluded.text, updated_at=excluded.updated_at, launch_id=excluded.launch_id
                WHERE excluded.updated_at > memories.updated_at
            """, (self.scope, key, text, report.get("t", time.time()), report["launch_id"]))
            db.commit()

    def _design_name(self, name):
        name = _name(name)
        if name in self.reserved or name in vars(builtins):
            raise ValueError(f"reserved skill name {name!r}")
        return name

    def _list(self, db):
        rows = db.execute("""
            SELECT name, revision, summary, digest, steps FROM designs
            JOIN (SELECT scope, name, MAX(revision) AS revision FROM designs
                  WHERE scope = ? GROUP BY scope, name) USING (scope, name, revision)
            ORDER BY name
        """, (self.scope,))
        result = {}
        for row in rows:
            item = _read(row)
            name = item.pop("name")
            result[name] = item
        return result

    def list(self) -> dict:
        """Current metadata for this scope, without loading any program source."""
        with self._read_table("designs") as db:
            return _available(self._list(db), self.reserved) if db is not None else {}

    def last_reviewed_runs(self) -> dict:
        """Latest episode per saved skill, keeping the executed revision with its episode grades."""
        runs = {}
        with self._read_table("experiments") as db:
            if db is None:
                return runs
            rows = db.execute("""
                SELECT ended, episode, scores, skills FROM experiments
                WHERE scope=? ORDER BY ended DESC, launch_id DESC
            """, (self.scope,))
            for row in rows:
                for skill in reversed(json.loads(row["skills"])):
                    if "revision" in skill and skill["name"] not in runs:
                        runs[skill["name"]] = {"revision": skill["revision"], "episode": row["episode"],
                                               "scores": json.loads(row["scores"]), "ended": row["ended"]}
        return runs

    def available_definition(self, name, revision=None):
        """Read a revision only if its dependencies are still in this profile."""
        available = self.list()
        if name not in available:
            raise ValueError("Saved skill unavailable")
        record = self.get(name, revision=revision)
        if any(step not in available and step not in self.reserved for step in record.get("steps", ())):
            raise ValueError("Saved sequence unavailable")
        return record

    def _declaration(self, db, name, revision):
        if self.read_only and not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='design_declarations'").fetchone():
            return {}
        row = db.execute("""
            SELECT authored_revision, declaration FROM design_declarations
            WHERE scope = ? AND name = ? AND revision = ?
        """, (self.scope, name, revision)).fetchone()
        if row is None:
            return {}
        return {"declaration": normalize(json.loads(row["declaration"])),
                "declaration_revision": row["authored_revision"]}

    def get(self, name, *, revision=None) -> dict:
        """Read the latest definition, or a specific immutable revision."""
        name = self._design_name(name)
        _check_revision(revision)
        with self._read_table("designs") as db:
            row = None if db is None else db.execute("""
                SELECT name, revision, summary, digest, source, steps FROM designs
                WHERE scope = ? AND name = ? AND (? IS NULL OR revision = ?)
                ORDER BY revision DESC LIMIT 1
            """, (self.scope, name, revision, revision)).fetchone()
            if row is not None:
                metadata = self._declaration(db, name, row["revision"])
        if row is None:
            raise ValueError(f"unknown skill or revision for {name!r}")
        payload = row["source"] if row["source"] is not None else row["steps"]
        if hashlib.sha256(payload.encode()).hexdigest() != row["digest"]:
            raise ValueError(f"design digest mismatch for {name!r}")
        return {**_read(row), **metadata}

    def save(self, name, *, source=None, steps=None, summary=None, revision=None,
             declaration=None, commit_guard=nullcontext) -> dict:
        """Create with no revision or zero. Edits require the exact current revision."""
        if self.read_only:
            raise ValueError("read-only skill store")
        with closing(self._connect()) as db:
            # Wait for readers and other writers before validating the offer at commit.
            # Closing an uncommitted connection rolls back any refused revision.
            db.execute("BEGIN EXCLUSIVE")
            result = self._save(db, name, source=source, steps=steps, summary=summary, revision=revision,
                                declaration=declaration)
            with commit_guard():
                db.commit()
            return result

    def _save(self, db, name, *, source=None, steps=None, summary=None, revision=None, declaration=None):
        name = self._design_name(name)
        _check_revision(revision)
        if (source is None) == (steps is None):
            raise ValueError("supply exactly one of source or steps")
        if summary is not None and (not isinstance(summary, str) or len(summary.encode()) > _MAX_SUMMARY):
            raise ValueError(f"summary must be text of at most {_MAX_SUMMARY} UTF-8 bytes")
        if source is not None:
            if not isinstance(source, str) or not source.strip() or len(source.encode()) > _MAX_SOURCE:
                raise ValueError("source must be nonempty text of at most 48 KiB")
            encoded_steps = None
        else:
            if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_STEPS:
                raise ValueError(f"steps must list 1 to {_MAX_STEPS} skills")
            steps = [_name(step) for step in steps]
            encoded_steps = json.dumps(steps, separators=(",", ":"))
        digest = hashlib.sha256((source or encoded_steps).encode()).hexdigest()

        designs = self._list(db)
        current = designs.get(name, {})
        latest = current.get("revision", 0)
        if (revision or 0) != latest:
            raise ValueError(f"skill {name!r} requires revision {latest}")
        if latest >= _MAX_REVISIONS or (not latest and len(designs) >= _MAX_DESIGNS):
            raise ValueError("skill or revision limit reached for this profile")
        if summary is None:
            summary = current.get("summary", "")
        result = dict(name=name, revision=latest + 1, summary=summary, digest=digest)
        if source is not None:
            result["source"] = source
        else:
            result["steps"] = steps
        designs[name] = result
        if name not in _available(designs, self.reserved):
            raise ValueError("unknown or unavailable skill in steps")
        db.execute("""
            INSERT INTO designs (scope, name, revision, summary, digest, source, steps)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (self.scope, name, latest + 1, summary, digest, source, encoded_steps))
        if declaration is not None:
            result.update(declaration=normalize(declaration), declaration_revision=latest + 1)
        elif latest and ("steps" in current) == (steps is not None):
            result.update(self._declaration(db, name, latest))
        if "declaration" in result:
            db.execute("""
                INSERT INTO design_declarations (scope, name, revision, authored_revision, declaration)
                VALUES (?, ?, ?, ?, ?)
            """, (self.scope, name, latest + 1, result["declaration_revision"],
                  json.dumps(result["declaration"])))
        return result
