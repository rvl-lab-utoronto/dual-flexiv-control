"""Scoped skill revisions, explicit agent notes and the latest recorded run failure."""

from __future__ import annotations

import builtins
from contextlib import nullcontext
import hashlib
import json
import keyword
import math
from pathlib import Path
import re
import time

from dfc_policy_client.declarations import normalize
from dual_flexiv_control import skill_bank
from dfc_policy_client.session import CONTROL_CHOICES, validate_experiments, validate_memory, validate_recall

#: The largest skill program the bank stores and a rollout checks and runs. A person's
#: hand-written skill can pass the 48 KiB an agent may send in one reply (``decisions.py``).
MAX_SOURCE_BYTES = 128 << 10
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


def _review_file(launch_id):
    """One file per reviewed run. Launch IDs are hex; anything else is filed under its digest."""
    safe = isinstance(launch_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", launch_id)
    return f"reviews/{launch_id if safe else hashlib.sha256(str(launch_id).encode()).hexdigest()[:32]}.json"


class DesignStore:
    """One bank of the git skill store. The caller supplies the rig/profile scope and native names.

    Every change is a commit on the bank's branch. See ``dual_flexiv_control.skill_bank`` for the layout.
    """

    def __init__(self, directory: Path, scope: dict, reserved: set[str], *, read_only=False):
        if not isinstance(scope, dict) or not scope or not all(isinstance(k, str) for k in scope):
            raise ValueError("a nonempty rig/profile scope is required")
        try:
            key = json.dumps(scope, sort_keys=True, allow_nan=False, separators=(",", ":"))
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("invalid rig/profile scope") from exc
        self.scope = hashlib.sha256(key.encode()).digest()
        self.fields = json.loads(key)
        self.reserved = frozenset(reserved)
        self.directory = Path(directory)
        self.bank = skill_bank.Bank(self.directory, self.fields)
        self.path = self.bank.repo.path
        self.read_only = read_only
        if not read_only:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _view(self):
        """The bank as it is now. Browsing a fresh profile must never initialize it."""
        return self.bank.view() or skill_bank.View(self.bank.repo, None)

    def _writing(self):
        if self.read_only:
            raise ValueError("read-only skill store")
        return self.bank.write()

    # -- notes ---------------------------------------------------------------------------

    @staticmethod
    def _memories(view):
        notes = [{"key": key, **note} for key, note in view.json("notes.json", {}).items()]
        return sorted(notes, key=lambda note: (-note["updated_at"], note["key"]))

    @staticmethod
    def _reviews(view):
        """Every reviewed run, most recently ended first."""
        found = view.many(view.paths("reviews/"))
        return sorted(map(json.loads, found.values()), key=lambda row: (-row["ended"], row["launch_id"]))

    def memories(self) -> list[dict]:
        """Latest note per key, most recently updated first."""
        return self._memories(self._view())

    def memory_index(self) -> list[dict]:
        """Keep the last review and its two predecessors together on the private wire."""
        view = self._view()
        notes = [note if note["key"] == _REVIEW_KEY else {"key": note["key"]} for note in self._memories(view)]
        latest = next((n for n in notes if n["key"] == _REVIEW_KEY), None)
        if latest:
            earlier = [row for row in self._reviews(view)
                       if row["ended"] <= latest["updated_at"] and row["launch_id"] != latest["launch_id"]]
            latest["earlier_reviews"] = [{"launch_id": row["launch_id"], "text": row["review"],
                                          "updated_at": row["ended"]} for row in earlier[:2]]
        return notes

    def experiments(self, **filters):
        """Return a bounded index page or a single full public assessment in this scope."""
        validate_experiments(filters)
        detail = "launch_id" in filters
        rows = self._reviews(self._view())
        for key in ("launch_id", "episode"):
            if key in filters:
                rows = [row for row in rows if row[key] == filters[key]]
        if "query" in filters:
            query = filters["query"].strip().lower()
            rows = [row for row in rows
                    if query in json.dumps(row["skills"]).lower() or query in row["review"].lower()]
        if "axis" in filters:
            rows = [row for row in rows if isinstance(row["scores"], dict)
                    and row["scores"].get(filters["axis"]) == filters["score"]]
        offset = filters.get("offset", 0)
        page = 8
        items = []
        for row in rows[offset:offset + page]:
            item = {"launch_id": row["launch_id"], "episode": row["episode"], "scores": row["scores"],
                    "skills": row["skills"]}
            if detail:
                item["review"] = row["review"]
            else:
                item["skills"] = item["skills"][:8]
            items.append(item)
        if detail:
            if not items:
                raise ValueError("Unknown experiment in this profile")
            return {"experiment": items[0]}
        return {"experiments": items, "next_offset": offset + page if len(rows) > offset + page else None}

    @staticmethod
    def _insert_experiment(draft, launch_id, review, *, ended, episode, skills, scores):
        if not review or len(review.encode()) > _MAX_REVIEW_BYTES or not math.isfinite(ended):
            raise ValueError("invalid experiment")
        name = _review_file(launch_id)
        if draft.text(name) is None:
            draft.put(name, {"launch_id": launch_id, "ended": ended, "episode": episode, "skills": skills,
                             "scores": scores, "review": review})

    def index_archived_review(self, launch_id, review, experiment):
        """Import a previously published review only with its original scoped receipt."""
        with self._writing() as draft:
            if self._receipt(draft, launch_id) is None:
                raise ValueError("missing scoped review receipt")
            self._insert_experiment(draft, launch_id, review, **experiment)
            draft.commit(f"Index the review of run {str(launch_id)[:8]}")

    def recall(self, keys):
        validate_recall({"keys": keys})
        notes = {note["key"]: {"key": note["key"], "text": note["text"], "updated_at": note["updated_at"]}
                 for note in self._memories(self._view())}
        if any(key not in notes for key in keys):
            raise ValueError("Unknown memory key in this profile. Check memory_index.")
        return [notes[key] for key in keys]

    def _write_notes(self, draft, changes, launch_id, *, previous=None, started=None):
        """Check capacity and any optimistic edits under the same write lock."""
        current = {note["key"]: note for note in self._memories(draft)}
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
        if changes:
            notes = draft.json("notes.json", {})
            notes.update({key: {"text": text, "updated_at": updated_at, "launch_id": launch_id}
                          for key, text in changes.items()})
            draft.put("notes.json", notes)
        return updated_at

    def remember(self, key, text, *, launch_id, commit_guard=nullcontext) -> dict:
        """Save or correct one note, without changing the available skills."""
        if self.read_only:
            raise ValueError("read-only skill store")
        validate_memory({"key": key, "text": text})
        with self._writing() as draft:
            updated_at = self._write_notes(draft, {key: text}, launch_id)
            draft.commit(f"Note {key}", guard=commit_guard)
        return {"key": key, "updated_at": updated_at, "launch_id": launch_id}

    @staticmethod
    def _receipt(view, launch_id):
        row = view.json("receipts.json", {}).get(launch_id)
        if row is None:
            return None
        return [{"key": key, "updated_at": row["updated_at"], "launch_id": launch_id} for key in row["keys"]]

    def reflection_receipt(self, launch_id: str) -> list[dict] | None:
        """Return committed keys and provenance, including [] for a completed no-op."""
        return self._receipt(self._view(), launch_id)

    def apply_reflection(self, notes: list[dict], *, launch_id: str, previous: list[dict],
                         started: float, summary=None, skill=None, simulation=None, experiment=None) -> list[dict]:
        """Apply one post-run reflection to its original memory snapshot, as a single commit."""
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
        with self._writing() as draft:
            # A review publishes all its revisions, lessons and receipt together: one commit.
            receipt = self._receipt(draft, launch_id)
            if receipt is not None:
                return receipt
            trailers = []
            if skill is not None:
                saved = self._save(draft, **skill)
                trailers.append((skill_bank.SKILL, f"{saved['name']} r{saved['revision']}"))
            if simulation is not None:
                from .simulation_store import SimulationStore

                saved = SimulationStore(self.directory, self.fields)._save(draft, **simulation)
                trailers.append((skill_bank.SIMULATION, f"{saved['name']} r{saved['revision']}"))
            if summary is not None:
                # Replace only this launch's preliminary recap. Keep the end time
                # so a late review cannot displace a more recent episode.
                stored = draft.json("notes.json", {})
                if stored.get(_REVIEW_KEY, {}).get("launch_id") == launch_id:
                    stored[_REVIEW_KEY]["text"] = summary
                    draft.put("notes.json", stored)
                if experiment is not None:
                    self._insert_experiment(draft, launch_id, summary, **experiment)
            updated_at = self._write_notes(draft, changes, launch_id, previous=snapshot, started=started)
            receipts = draft.json("receipts.json", {})
            receipts[launch_id] = {"updated_at": updated_at, "keys": list(changes)}
            draft.put("receipts.json", receipts)
            draft.commit(f"Review of run {launch_id[:8]}", trailers=trailers)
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
        with self._writing() as draft:
            notes, updated_at = draft.json("notes.json", {}), report.get("t", time.time())
            if key not in notes or updated_at > notes[key]["updated_at"]:
                notes[key] = {"text": text, "updated_at": updated_at, "launch_id": report["launch_id"]}
                draft.put("notes.json", notes)
                draft.commit(f"Note {key} from run {str(report['launch_id'])[:8]}")

    # -- skills --------------------------------------------------------------------------

    def _design_name(self, name):
        name = _name(name)
        if name in self.reserved or name in vars(builtins):
            raise ValueError(f"reserved skill name {name!r}")
        return name

    @staticmethod
    def _list(view):
        """Current metadata per skill: revision, summary, digest, and the steps of a sequence."""
        return {name: {key: entry[key] for key in ("revision", "summary", "digest", "steps") if key in entry}
                for name, entry in sorted(view.json("skills.json", {}).items())}

    def list(self) -> dict:
        """Current metadata for this scope, without loading any program source."""
        return _available(self._list(self._view()), self.reserved)

    def last_reviewed_runs(self) -> dict:
        """Latest episode per saved skill, keeping the executed revision with its episode grades."""
        runs = {}
        for row in sorted(self._reviews(self._view()), key=lambda row: (row["ended"], row["launch_id"]),
                          reverse=True):
            for skill in reversed(row["skills"]):
                if "revision" in skill and skill["name"] not in runs:
                    runs[skill["name"]] = {"revision": skill["revision"], "episode": row["episode"],
                                           "scores": row["scores"], "ended": row["ended"]}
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

    def get(self, name, *, revision=None) -> dict:
        """Read the latest definition, or a specific immutable revision from the bank's history."""
        name = self._design_name(name)
        _check_revision(revision)
        view = self._view()
        entry = view.json("skills.json", {}).get(name)
        if entry is not None and revision is not None and revision != entry["revision"]:
            view = view.at(skill_bank.SKILL, f"{name} r{revision}")
            entry = view.json("skills.json", {}).get(name) if view else None
        if entry is None or (revision is not None and entry["revision"] != revision):
            raise ValueError(f"unknown skill or revision for {name!r}")
        record = {"name": name, **{key: entry[key] for key in ("revision", "summary", "digest")}}
        if "steps" in entry:
            record["steps"] = entry["steps"]
            payload = json.dumps(entry["steps"], separators=(",", ":"))
        else:
            payload = record["source"] = view.text(f"skills/{name}.py")
        if payload is None or hashlib.sha256(payload.encode()).hexdigest() != entry["digest"]:
            raise ValueError(f"design digest mismatch for {name!r}")
        if "declaration" in entry:
            record.update(declaration=normalize(entry["declaration"]),
                          declaration_revision=entry["declaration_revision"])
        return record

    def save(self, name, *, source=None, steps=None, summary=None, revision=None,
             declaration=None, commit_guard=nullcontext) -> dict:
        """Create with no revision or zero. Edits require the exact current revision."""
        with self._writing() as draft:
            # The store's lock is held from validating the offer until the branch moves.
            result = self._save(draft, name, source=source, steps=steps, summary=summary, revision=revision,
                                declaration=declaration)
            subject = f"{result['name']} r{result['revision']}" + (
                f": {result['summary'].strip().splitlines()[0]}" if result["summary"].strip() else "")
            draft.commit(subject, trailers=[(skill_bank.SKILL, f"{result['name']} r{result['revision']}")],
                         guard=commit_guard)
            return result

    def _save(self, draft, name, *, source=None, steps=None, summary=None, revision=None, declaration=None):
        name = self._design_name(name)
        _check_revision(revision)
        if (source is None) == (steps is None):
            raise ValueError("supply exactly one of source or steps")
        if summary is not None and (not isinstance(summary, str) or len(summary.encode()) > _MAX_SUMMARY):
            raise ValueError(f"summary must be text of at most {_MAX_SUMMARY} UTF-8 bytes")
        if source is not None:
            if not isinstance(source, str) or not source.strip() or len(source.encode()) > MAX_SOURCE_BYTES:
                raise ValueError(f"source must be nonempty text of at most {MAX_SOURCE_BYTES >> 10} KiB")
            encoded_steps = None
        else:
            if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_STEPS:
                raise ValueError(f"steps must list 1 to {_MAX_STEPS} skills")
            steps = [_name(step) for step in steps]
            encoded_steps = json.dumps(steps, separators=(",", ":"))
        digest = hashlib.sha256((source or encoded_steps).encode()).hexdigest()

        stored = draft.json("skills.json", {})
        designs = self._list(draft)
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
        entry = {"revision": latest + 1, "summary": summary, "digest": digest}
        if steps is not None:
            entry["steps"] = steps
        if declaration is not None:
            result.update(declaration=normalize(declaration), declaration_revision=latest + 1)
        elif latest and ("steps" in current) == (steps is not None) and "declaration" in stored[name]:
            result.update(declaration=normalize(stored[name]["declaration"]),
                          declaration_revision=stored[name]["declaration_revision"])
        if "declaration" in result:
            entry.update(declaration=result["declaration"], declaration_revision=result["declaration_revision"])
        stored[name] = entry
        draft.put("skills.json", stored)
        draft.write(f"skills/{name}.py", source)
        return result
