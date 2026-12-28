"""The simulator's variants: a population the variant agent grows, tests and prunes.

A variant is a set of numbers that replace the simulator's own: ``physics``
(``dfc_sim_world.world.PHYSICS``) and ``light`` (``dfc_sim_world.look.LIGHT``). It has a parent and the idea
it was made for. Its scores are how well replays of real rollouts match their recordings: how far the task's
objects overlap in the two pictures (IoU, higher is better) and how different the pictures look (DISTS,
lower is better). Which variant to branch from, test or prune is the agent's to decide. Only the leader is
worked out here: the best scorer, which the Agent Manager's Sim tab shows.

Everything is under ``<runtime>/agent/sim/variants``:

- ``<id>.json``: a variant, never changed once written; ``0.json`` is the simulator as its code has it;
- ``state.json``: which are pruned and why, the leader, and the agent's notes;
- ``summary.json``: all of it with the scores, as the Sim tab shows it;
- ``runs/<id>/<repeat>/<launch>/``: one replay of one real rollout, as ``scripts/sim_fidelity.py`` writes it.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import re
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import fidelity_reports
from .layouts import _private, _read, _write

GROUPS = ("physics", "light")
_WORLD = Path(__file__).resolve().parents[3] / "clients" / "dfc_sim_world" / "src" / "dfc_sim_world"
# What of the simulator's code decides a replay and its pictures: with other code a score is of another simulator.
_CODE = ("world.py", "robot.py", "drive.py", "table.py", "look.py", "film.py")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,39}")


def code() -> str:
    """A digest of the simulator's code as it is now: a service outlives a change to it."""
    return hashlib.sha256(b"\0".join((_WORLD / name).read_bytes() for name in _CODE)).hexdigest()[:16]


def basis(poses) -> str:
    """What a replay's score holds for besides the variant: the simulator's code and the start it ran from."""
    return hashlib.sha256(json.dumps([code(), poses]).encode()).hexdigest()[:16]


def check(settings, known: dict) -> dict:
    """A variant's numbers, complete and checked. ``known`` is ``{group: {name: the simulator's own value}}``."""
    if not isinstance(settings, dict) or set(settings) - set(GROUPS):
        raise ValueError(f"settings is an object with {' and '.join(GROUPS)}")
    out = {}
    for group in GROUPS:
        values = settings.get(group) or {}
        if not isinstance(values, dict):
            raise ValueError(f"{group} is an object of names and numbers")
        unknown = sorted(set(values) - set(known[group]))
        if unknown:
            raise ValueError(f"{group} has no {', '.join(map(str, unknown))}; it has {', '.join(sorted(known[group]))}")
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{group}.{name} must be a finite number")
            if group == "physics" and value < 0:
                raise ValueError(f"{group}.{name} must not be below 0")
        out[group] = {name: float(value) for name, value in sorted(values.items()) if float(value) != float(known[group][name])}
    return out


def score(folder: Path, basis_now: str | None) -> dict | None:
    """What one replay scored, or None where there is no score that holds for ``basis_now``."""
    try:
        report = json.loads((folder / "report.json").read_text())
        if basis_now is None or report["sim"].get("basis") != basis_now:
            return None
        with np.load(folder / "iou.npz") as scored:
            iou, dists = scored["iou"], scored["dists"] if "dists" in scored else None
        firm = [row for row in report["spans"] if row["kind"] == "grasp" and fidelity_reports.held(row)
                and row["jaw"]["real"]["force_n"] > 5.]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return None
    if not len(iou):
        return None
    return {"iou": float(iou.mean()), "dists": None if dists is None else float(dists.mean()),
            "grasps_same": sum(bool(row["same_outcome"]) for row in firm), "grasps": len(firm)}


def against(ours: dict, theirs: dict, name: str) -> dict | None:
    """How much more ``ours`` scores than ``theirs`` in ``name`` over the rollouts both have, and the standard error."""
    both = [(ours[launch][name], theirs[launch][name]) for launch in sorted(set(ours) & set(theirs))
            if ours[launch][name] is not None and theirs[launch][name] is not None]
    if not both:
        return None
    apart = np.array([a - b for a, b in both])
    error = float(apart.std(ddof=1) / len(apart) ** .5) if len(apart) > 1 else None
    return {"rollouts": len(apart), "gain": round(float(apart.mean()), 4), "error": None if error is None else round(error, 4)}


class Population:
    """The variants under one runtime directory."""

    def __init__(self, runtime):
        self.runtime = Path(runtime)
        self.root = _private(_private(_private(self.runtime / "agent") / "sim") / "variants")
        self.runs = _private(self.root / "runs")
        if not self._path(0).exists():
            _write(self._path(0), {"id": 0, "parent": None, "idea": "The simulator as its code has it.",
                                   "settings": {group: {} for group in GROUPS}, "launch": None, "created": time.time()})
            _write(self.root / "state.json", {"pruned": {}, "leader": 0, "notes": ""})

    # Variants ------------------------------------------------------------

    def _path(self, number) -> Path:
        return self.root / f"{int(number)}.json"

    @contextmanager
    def _state(self):
        """The mutable part, held while it is changed and written back."""
        with (self.root / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = _read(self.root / "state.json")
            yield state
            _write(self.root / "state.json", state)

    def state(self) -> dict:
        return _read(self.root / "state.json")

    def ids(self) -> list[int]:
        return sorted(int(path.stem) for path in self.root.glob("*.json") if path.stem.isdigit())

    def get(self, number) -> dict:
        path = self._path(number)
        if not path.is_file():
            raise ValueError(f"there is no variant {number}")
        return _read(path)

    def branch(self, parent, idea: str, settings: dict, known: dict, launch: str | None) -> dict:
        """A new variant: its parent's numbers with ``settings`` over them."""
        idea = str(idea).strip()
        if not 1 <= len(idea) <= 1000:
            raise ValueError("idea is 1 to 1000 characters")
        base = self.get(parent)["settings"]
        if not isinstance(settings, dict) or any(not isinstance(value, dict) for value in settings.values()):
            raise ValueError("settings is an object of objects")
        whole = check({**settings, **{group: {**base[group], **(settings.get(group) or {})} for group in GROUPS}}, known)
        with self._state():
            for number in self.ids():
                if self.get(number)["settings"] == whole:
                    raise ValueError(f"variant {number} has exactly these settings already")
            row = {"id": self.ids()[-1] + 1, "parent": int(parent), "idea": idea, "settings": whole, "launch": launch,
                   "created": time.time()}
            _write(self._path(row["id"]), row)
        return row

    def prune(self, number, reason: str, launch: str | None) -> None:
        number, reason = int(self.get(number)["id"]), str(reason).strip()
        if number == 0:
            raise ValueError("variant 0 is the simulator's own code and stays")
        if not 1 <= len(reason) <= 1000:
            raise ValueError("reason is 1 to 1000 characters")
        with self._state() as state:
            state["pruned"][str(number)] = {"reason": reason, "launch": launch, "at": time.time()}

    def revive(self, number) -> None:
        with self._state() as state:
            if state["pruned"].pop(str(int(number)), None) is None:
                raise ValueError(f"variant {number} is not pruned")

    def note(self, text: str) -> None:
        if len(text) > 8000:
            raise ValueError("notes are at most 8000 characters")
        with self._state() as state:
            state["notes"] = text

    # Scores --------------------------------------------------------------

    def run(self, number, repeat: int, launch: str) -> Path:
        return self.runs / str(int(number)) / str(int(repeat)) / launch

    def launches(self) -> dict:
        """Every measured rollout and what a score of it has to hold for."""
        found = {}
        for launch, _ in fidelity_reports.index(self.runtime):
            report = fidelity_reports.read(self.runtime, launch)
            if report is not None and report["start"].get("poses"):
                found[launch] = basis(report["start"]["poses"])
        return found

    def scores(self, number, launches: dict | None = None) -> dict:
        """What a variant scored on each rollout, over its repeats: ``{launch: {"iou", "dists", ..., "repeats"}}``."""
        launches = self.launches() if launches is None else launches
        rows: dict = {}
        for repeat in sorted((self.runs / str(int(number))).glob("*/")):
            for launch, holds in launches.items():
                one = score(repeat / launch, holds)
                if one is not None:
                    rows.setdefault(launch, []).append(one)
        out = {}
        for launch, ones in rows.items():
            likeness = [one["dists"] for one in ones if one["dists"] is not None]
            out[launch] = {"iou": float(np.mean([one["iou"] for one in ones])),
                           "dists": float(np.mean(likeness)) if likeness else None,
                           "grasps_same": float(np.mean([one["grasps_same"] for one in ones])), "grasps": ones[0]["grasps"],
                           "repeats": len(ones)}
        return out

    def leader(self) -> int:
        """The best scorer among the variants that are not pruned and are measured on every rollout: the highest
        mean IoU, and among those no further behind it than chance (one standard error over the rollouts) the
        lowest DISTS. While none is measured on every rollout, the leader there was."""
        state, launches = self.state(), self.launches()
        complete = {}
        for number in self.ids():
            if str(number) not in state["pruned"]:
                scores = self.scores(number, launches)
                if launches and len(scores) == len(launches):
                    complete[number] = scores
        if not complete:
            kept = int(state["leader"])
            return kept if str(kept) not in state["pruned"] else 0
        mean = {number: float(np.mean([row["iou"] for row in scores.values()])) for number, scores in complete.items()}
        top = max(mean, key=lambda number: (mean[number], -number))
        level = []
        for number, scores in complete.items():
            behind = against(complete[top], scores, "iou")
            if behind["gain"] <= (behind["error"] or 0.):
                level.append(number)

        def likeness(number):
            values = [row["dists"] for row in complete[number].values()]
            return math.inf if None in values else round(float(np.mean(values)), 4)
        return min(level, key=lambda number: (likeness(number), -mean[number], number))

    def lead(self, number: int) -> None:
        with self._state() as state:
            state["leader"] = int(number)

    def publish(self) -> None:
        """Write the population down for the page, which has no time to read every replay's scores."""
        _write(self.root / "summary.json", {"variants": self.summary(), "notes": self.state()["notes"], "at": time.time()})

    def summary(self) -> list[dict]:
        """Every variant with its scores and how it compares with its parent, for the agent and the page."""
        state, launches = self.state(), self.launches()
        scores = {number: self.scores(number, launches) for number in self.ids()}
        rows = []
        for number, mine in scores.items():
            variant = self.get(number)
            likeness = [row["dists"] for row in mine.values() if row["dists"] is not None]
            rows.append({**variant, "pruned": state["pruned"].get(str(number)), "leader": number == state["leader"],
                         "measured": len(mine), "of": len(launches),
                         "iou": round(float(np.mean([row["iou"] for row in mine.values()])), 4) if mine else None,
                         "dists": round(float(np.mean(likeness)), 4) if likeness else None,
                         "grasps_same": round(sum(row["grasps_same"] for row in mine.values()), 1),
                         "grasps": sum(row["grasps"] for row in mine.values()),
                         "against_parent": None if variant["parent"] is None else {
                             name: against(mine, scores[variant["parent"]], name) for name in ("iou", "dists")}})
        return rows
