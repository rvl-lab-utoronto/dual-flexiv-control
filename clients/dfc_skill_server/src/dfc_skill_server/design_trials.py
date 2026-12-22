"""What a design session answers every change with: the skill on the task's test set.

The test set is the settled layout of each of the task's seeds
(:func:`sim_trials.piles`), the same ones every time. One set of trials runs a
skill's programs on every layout on simulated tables, with no agent, and
:func:`digest` says what happened in a form short enough to hand back to the
agent that made the change: how many layouts pass, what changed since the last
result of the same skill, how the trials ended, what each program did, and one
example of each kind of ending.

Nothing here judges a change. The result is shown; what to do with it is the
agent's call.

Results are kept by what was run (the programs, the layouts, the rig interface,
the worker image), so the same skill is never simulated twice.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import sim_trials

log = logging.getLogger(__name__)

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_RETURNED = "every program returned"
#: Seconds the table is left alone before a single-layout check is scored.
CHECK_HOLD_S = 1.0
_SHEET_BYTES = 256 << 10


def roots(changed: str, steps: dict) -> list:
    """The saved skills a change to ``changed`` is part of that are themselves no step of another.

    ``steps`` maps each saved sequence to its steps. A skill used by no sequence
    is its own root.
    """
    parents: dict = {}
    for name, children in steps.items():
        for child in children:
            parents.setdefault(child, set()).add(name)
    found, seen, queue = [], set(), [changed]
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        above = parents.get(name, ())
        if not above:
            found.append(name)
        queue.extend(above)
    return sorted(found)


def _ending(result: dict) -> str:
    return result.get("ended") or _RETURNED


def _revisions(programs) -> list:
    return [{"name": program["name"], "revision": program["revision"]} for program in programs]


def digest(summary: dict, before: dict | None = None, best: dict | None = None, *, examples: int = 3) -> dict:
    """One finished set of trials, as the agent is shown it."""
    results = list(summary["results"].values())
    programs = summary["identity"]["programs"]
    report = {"skill": summary["identity"]["skill"], "status": "finished", "programs": _revisions(programs),
              "layouts": summary["trials"], "passed": summary["passed"], "passed_layouts": summary["passed_seeds"]}
    for label, earlier in (("before", before), ("best", best)):
        if earlier is None or (label == "best" and (earlier["passed"] <= summary["passed"] or earlier == before)):
            continue
        report[label] = {"passed": earlier["passed"], "programs": earlier["programs"]}
    if before is not None:
        now, then = set(summary["passed_seeds"]), set(before["passed_seeds"])
        report["newly_passing"], report["newly_failing"] = sorted(now - then), sorted(then - now)

    # Endings that differ only in their numbers (a row, a distance) are one kind of ending.
    kinds: dict = {}
    for result in results:
        kinds.setdefault(_NUMBER.sub("#", _ending(result)), []).append(result)
    ordered = sorted(kinds.values(), key=len, reverse=True)
    report["endings"] = []
    for members in ordered[:6]:
        layers = Counter(json.dumps(member["score"]["per_layer"]) for member in members if "score" in member)
        report["endings"].append({
            "trials": len(members), "ended": _ending(members[0])[:600],
            "layouts": [member["seed"] for member in members][:16],
            "flat_blocks_per_layer": dict(layers.most_common(6))})
    if len(ordered) > 6:
        report["other_endings"] = sum(len(members) for members in ordered[6:])

    report["per_program"] = []
    for index, program in enumerate(programs):
        ran = [result["programs"][index] for result in results if len(result["programs"]) > index]
        entry = {"name": program["name"], "ran_in": len(ran), "failed_in": sum(not run["ok"] for run in ran)}
        if ran:
            seconds = [run["seconds"] for run in ran]
            entry["motion_s"] = {"median": round(float(np.median(seconds)), 1), "longest": round(max(seconds), 1)}
            # A program that returns having sent almost nothing did no work on that layout.
            entry["returned_without_moving_in"] = sum(run["ok"] and run["seconds"] < .05 for run in ran)
            reported = Counter(json.dumps(run["results"], sort_keys=True)[:200] for run in ran if run.get("results"))
            if reported:
                entry["results"] = [{"trials": count, "results": text} for text, count in reported.most_common(3)]
        report["per_program"].append(entry)

    report["examples"] = []
    for members in ordered[:examples]:
        member = members[0]
        report["examples"].append({
            "layout": member["seed"],
            "programs": [{key: (value[:400] if isinstance(value, str) else value) for key, value in run.items()
                          if key in ("name", "ok", "stage", "error", "seconds", "results") and value not in (None, {})}
                         for run in member["programs"]],
            **({"score": member["score"]} if "score" in member else {})})
    report["simulated_s"], report["took_s"] = summary["simulated_s"], summary["wall_s"]
    return report


def sheet(summary: dict, folder, *, count: int = 4) -> str | None:
    """The table as some trials left it, one layout of each of the commonest endings: a JPEG in base64."""
    import cv2

    kinds: dict = {}
    for result in summary["results"].values():
        kinds.setdefault(_NUMBER.sub("#", _ending(result)), []).append(result)
    tiles = []
    for members in sorted(kinds.values(), key=len, reverse=True)[:count]:
        picture = next((cv2.imread(str(Path(folder) / f"end-{member['seed']}.jpg")) for member in members
                        if (Path(folder) / f"end-{member['seed']}.jpg").is_file()), None)
        if picture is None:
            continue
        height = round(picture.shape[0] * 640 / picture.shape[1])
        tile = cv2.resize(picture, (640, height), interpolation=cv2.INTER_AREA)
        label = f"layout {members[0]['seed']}: {len(members)} ended like this"
        cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(tile, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    if len(tiles) % 2 and len(tiles) > 1:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)] if len(tiles) > 1 else tiles
    picture = np.vstack(rows)
    for quality in (80, 65, 50, 35):
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and len(data) <= _SHEET_BYTES:
            return base64.b64encode(data).decode("ascii")
    return None


class Trials:
    """One skill's set of trials, from asked for to finished."""

    def __init__(self, skill: str, programs: list) -> None:
        self.skill, self.programs = skill, programs
        self.state, self.error = "waiting", None
        self.key = self.summary = None
        self.finished = self.passed = 0
        self.of = None
        self.reused = False


class DesignTrials:
    """The test set of one launch: runs a changed skill on it and remembers what it found.

    ``launch`` is a :class:`sim_trials.Launch`. ``folder`` keeps the layouts, the
    results and the history. ``scope`` names whose skills these are, so two agents'
    skills of one name are never compared with each other.
    """

    def __init__(self, folder, launch, *, seeds: int, jobs: int, test: str, scope: str = "", device: str = "cpu",
                 picture: str | None = None) -> None:
        if test not in sim_trials.TESTS:
            raise ValueError(f"say which test this is: one of {sorted(sim_trials.TESTS)} (got {test!r})")
        self.test = test
        from dual_flexiv_control.real2sim.table_backend import ONE_THREAD

        # Every process started from here gets one maths thread, not one per core.
        os.environ.update(ONE_THREAD)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.launch, self.scope, self.device, self.picture = launch, scope, device, picture
        self.seeds, self.jobs = list(range(int(seeds))), max(1, int(jobs))
        self.layouts = self.set = self.failure = None
        self._lock = threading.Lock()
        self._batch: list = []
        self._cancel = threading.Event()
        self._worker: threading.Thread | None = None
        self._closed = False
        self._settled = threading.Event()
        threading.Thread(target=self._settle, name="dfc-trial-layouts", daemon=True).start()

    # -- the layouts ----------------------------------------------------------------

    def _settle(self) -> None:
        try:
            parameters = self.launch.setup.job["parameters"]
            found = sim_trials.piles(parameters, self.seeds, self.folder / "piles", jobs=self.jobs,
                                     device=self.device)
            layouts = {seed: blocks for seed, blocks in found.items() if blocks is not None}
            if not layouts:
                raise RuntimeError("no seed of this task settles into a layout")
            from dual_flexiv_control.real2sim import tower_world

            tower_world.link()
            from dfc_sim_world import world

            physics = [self.device, world.CONTROL_HZ, world.SUBSTEPS.get(self.device)]
            self.set = hashlib.sha256(json.dumps([layouts, physics], sort_keys=True).encode()).hexdigest()[:16]
            self.layouts = layouts
        except Exception as exc:  # noqa: BLE001 - said to whoever waits for the layouts
            log.exception("the test set's layouts could not be made")
            self.failure = f"{type(exc).__name__}: {exc}"[:500]
        finally:
            self._settled.set()

    def ready(self, stopped=lambda: False) -> dict:
        """The layouts by seed, once they are settled. Raises when they could not be made."""
        while not self._settled.wait(.2):
            if stopped():
                raise RuntimeError("stopped while the test set's layouts were settling")
        if self.layouts is None:
            raise RuntimeError(f"the test set has no layouts: {self.failure}")
        return self.layouts

    # -- sets of trials ---------------------------------------------------------------

    def start(self, items) -> list:
        """Run each ``(skill, programs)`` on the test set, one skill after another.

        A set still running is called off: only the newest change is worth the cores.
        """
        self.stop()
        with self._lock:
            if self._closed:
                raise RuntimeError("the test set is closed")
            self._batch = [Trials(skill, programs) for skill, programs in items]
            self._cancel = threading.Event()
            self._worker = threading.Thread(target=self._work, args=(self._batch, self._cancel),
                                            name="dfc-trials", daemon=True)
            self._worker.start()
            return self._batch

    def stop(self) -> None:
        with self._lock:
            worker, cancel = self._worker, self._cancel
        if worker is not None and worker.is_alive():
            cancel.set()
            worker.join()

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.stop()

    def running(self) -> bool:
        worker = self._worker
        return worker is not None and worker.is_alive()

    def wait(self, deadline: float | None = None, stopped=lambda: False) -> bool:
        """Until the newest sets are finished, ``deadline`` (monotonic seconds) or ``stopped``. True when finished."""
        worker = self._worker
        while worker is not None and worker.is_alive():
            if stopped() or (deadline is not None and time.monotonic() >= deadline):
                return False
            worker.join(.2)
        return True

    def _setup(self, item: Trials, **changes):
        return replace(self.launch.of(item.skill, item.programs), device=self.device, picture=self.picture,
                       test=self.test, **changes)

    def _work(self, batch, cancel) -> None:
        for item in batch:
            if cancel.is_set():
                item.state = "called off"
                continue
            try:
                layouts = self.ready(cancel.is_set)
                setup = self._setup(item)
                item.key = hashlib.sha256(json.dumps(
                    [self.set, self.test, [program["digest"] for program in item.programs], setup.identity["interface"],
                     setup.identity["image"], setup.rows, setup.hold_s]).encode()).hexdigest()[:20]
                kept = self.folder / "results" / item.key
                if (kept / "summary.json").is_file():
                    item.summary, item.reused = json.loads((kept / "summary.json").read_text()), True
                else:
                    item.state, item.of = "running", len(layouts)

                    def count(result, item=item):
                        item.finished += 1
                        item.passed += bool(result["passed"])

                    summary = sim_trials.run(setup, layouts, jobs=self.jobs, logs=kept / "logs",
                                             pictures=kept / "pictures", on_result=count, stopped=cancel.is_set)
                    if summary["cancelled"]:
                        item.state = "called off"
                        continue
                    kept.mkdir(parents=True, exist_ok=True)
                    part = kept / f"summary.{time.monotonic_ns()}.part"
                    part.write_text(json.dumps(summary))
                    part.replace(kept / "summary.json")
                    # Read back, so a fresh result and a kept one are the same thing (seeds as text).
                    item.summary = json.loads((kept / "summary.json").read_text())
                self._record(item)
                item.state = "finished"
            except Exception as exc:  # noqa: BLE001 - said to the agent as this set's state
                if cancel.is_set():
                    item.state = "called off"
                    continue
                log.exception("the trials of %s failed", item.skill)
                item.state, item.error = "failed", f"{type(exc).__name__}: {exc}"[:500]

    # -- what was found before ----------------------------------------------------------

    def _record(self, item: Trials) -> None:
        line = {"t": time.time(), "scope": self.scope, "set": self.set, "skill": item.skill, "key": item.key,
                "passed": item.summary["passed"], "trials": item.summary["trials"],
                "passed_seeds": item.summary["passed_seeds"], "programs": _revisions(item.programs)}
        with self._lock, (self.folder / "history.jsonl").open("a") as history:
            history.write(json.dumps(line) + "\n")

    def _earlier(self, item: Trials) -> tuple:
        """The last result of this skill on this set before the current programs, and the best one."""
        try:
            lines = (self.folder / "history.jsonl").read_text().splitlines()
        except OSError:
            return None, None
        earlier = []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if (entry.get("scope"), entry.get("set"), entry.get("skill")) == (self.scope, self.set, item.skill) \
                    and entry.get("key") != item.key:
                earlier.append(entry)
        if not earlier:
            return None, None
        return earlier[-1], max(earlier, key=lambda entry: entry["passed"])

    # -- what the agent is shown ----------------------------------------------------------

    def describe(self, item: Trials) -> dict:
        if item.state == "finished":
            report = digest(item.summary, *self._earlier(item))
            if item.reused:
                report["note"] = "These exact programs were tried on this set before; this is that result."
            return report
        report = {"skill": item.skill, "status": item.state, "programs": _revisions(item.programs)}
        if item.state == "running":
            report.update(finished=item.finished, of=item.of, passed_so_far=item.passed)
        elif item.state == "waiting" and self.layouts is None:
            report["note"] = "The test set's layouts are still settling."
        if item.error:
            report["error"] = item.error
        return report

    def report(self) -> list:
        """The newest sets, finished or not."""
        return [self.describe(item) for item in self._batch]

    def picture_of(self, item: Trials) -> str | None:
        if item.state != "finished" or item.key is None:
            return None
        try:
            return sheet(item.summary, self.folder / "results" / item.key / "pictures")
        except Exception:  # noqa: BLE001 - a picture is an extra
            log.exception("no picture of the trials of %s", item.skill)
            return None

    # -- one layout ---------------------------------------------------------------------

    def check(self, skill: str, programs: list, rows: int, stopped=lambda: False) -> dict:
        """The programs on the first layout only, until one has sent ``rows`` rows. For trying something out."""
        layouts = self.ready(stopped)
        seed = min(layouts)
        folder = self.folder / "checks"
        folder.mkdir(parents=True, exist_ok=True)
        cancel = folder / f"cancel-{time.monotonic_ns()}"
        setup = self._setup(Trials(skill, programs), rows=int(rows), hold_s=CHECK_HOLD_S, cancel=str(cancel))
        done = threading.Event()

        def watch():
            while not done.wait(.2):
                if stopped():
                    cancel.touch()
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            result = sim_trials.trial(setup, seed, layouts[seed], log=str(folder / "table.log"),
                                      picture=str(folder / "end.jpg"))
        finally:
            done.set()
            cancel.unlink(missing_ok=True)
        if result.get("cancelled"):
            raise RuntimeError("stopped")
        runs = result["programs"]
        capped = bool(runs) and runs[-1]["stage"] == "timeout"
        if capped:  # reaching the rows asked for is where a check ends, not a fault of the program
            runs[-1].update(ok=True, stage=None, error=None, stopped_at_rows=int(rows))
        report = {"ok": not result["ended"] or capped, "layout": seed,
                  "rows": round(sum(run["seconds"] for run in runs) * setup.job["rate_hz"]),
                  "programs": [{key: value for key, value in run.items()
                                if key in ("name", "ok", "stage", "error", "seconds", "results", "stopped_at_rows")
                                and value not in (None, {})} for run in runs]}
        if not report["ok"]:
            failed = runs[-1] if runs else {}
            report.update(stage=failed.get("stage") or "trial", error=(result["ended"] or "")[:1500])
        if "score" in result:
            report["score"] = result["score"]
        if result.get("picture"):
            data = Path(result["picture"]).read_bytes()
            if len(data) <= _SHEET_BYTES:
                report["image"] = base64.b64encode(data).decode("ascii")
        return report
