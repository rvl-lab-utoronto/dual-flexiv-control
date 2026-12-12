"""Append-only, per-profile skill definitions. Source is opaque text on the host."""

from __future__ import annotations

import builtins
from contextlib import closing, nullcontext
import hashlib
import json
import keyword
import os
from pathlib import Path
import re
import sqlite3
import stat

from dfc_policy_client.session import CONTROL_CHOICES

_MAX_SOURCE = 48 << 10
_MAX_SUMMARY = 512
_MAX_DESIGNS = 64
_MAX_REVISIONS = 256
_MAX_STEPS = 8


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

    def __init__(self, directory: Path, scope: dict, reserved: set[str]):
        if not isinstance(scope, dict) or not scope or not all(isinstance(k, str) for k in scope):
            raise ValueError("a nonempty rig/profile scope is required")
        try:
            key = json.dumps(scope, sort_keys=True, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("invalid rig/profile scope") from exc
        self.scope = hashlib.sha256(key.encode()).digest()
        self.reserved = frozenset(reserved)
        directory = Path(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("skill designs require a private directory owned by this user (0700)")
        self.path = directory / "designs.sqlite3"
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

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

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
        with closing(self._connect()) as db:
            return _available(self._list(db), self.reserved)

    def get(self, name, *, revision=None) -> dict:
        """Read the latest definition, or a specific immutable revision."""
        name = self._design_name(name)
        _check_revision(revision)
        with closing(self._connect()) as db:
            row = db.execute("""
                SELECT name, revision, summary, digest, source, steps FROM designs
                WHERE scope = ? AND name = ? AND (? IS NULL OR revision = ?)
                ORDER BY revision DESC LIMIT 1
            """, (self.scope, name, revision, revision)).fetchone()
        if row is None:
            raise ValueError(f"unknown skill or revision for {name!r}")
        return _read(row)

    def save(self, name, *, source=None, steps=None, summary=None, revision=None,
             commit_guard=nullcontext) -> dict:
        """Create with no revision or zero. Edits require the exact current revision."""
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

        with closing(self._connect()) as db:
            # Wait for readers and other writers before validating the offer at commit.
            # Closing an uncommitted connection rolls back any refused revision.
            db.execute("BEGIN EXCLUSIVE")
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
            with commit_guard():
                db.commit()
            return result
