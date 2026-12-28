"""Replays real rollouts in variants of the simulator, while the rig is idle.

Each replay is ``scripts/sim_fidelity.py`` in a process of its own. A replay lasts about as long as its
rollout did and takes a core, and scoring takes the GPU the rig's cameras need too: when a rollout
starts, everything running here is stopped, and done again from its beginning once the rig is idle.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import suppress
from pathlib import Path

import numpy as np

from dual_flexiv_control.real2sim import fidelity_reports, tower_world, variants

REPO = Path(__file__).resolve().parents[4]
MEASURE = REPO / "scripts" / "sim_fidelity.py"
STATUS = "http://127.0.0.1:28100/status"
CORES = 40              # of the machine's 48, over everything running at once
QUIET_S = 60.           # the rig counts as idle once it has been for this long
LOOK_S = 1.
_KNOWN = """
import json
from dfc_sim_world import look, world
print(json.dumps({"physics": world.PHYSICS, "light": look.LIGHT}))
"""


class Stopped(RuntimeError):
    """The agent's session ended while its replays were running."""


def rig_idle(url: str = STATUS) -> bool:
    """Whether no rollout is on. A skill server that does not answer may be running one."""
    try:
        with urllib.request.urlopen(url, timeout=15) as reply:
            status = json.loads(reply.read())
    except (OSError, ValueError):
        return False
    return status.get("current", True) is None and status.get("busy", True) is None


def known() -> dict:
    """Every number a variant can replace, with the simulator's own value."""
    done = subprocess.run([str(tower_world.sim_python()), "-c", _KNOWN], env=tower_world.sim_env(),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300)
    if done.returncode:
        raise RuntimeError("the simulator does not say what its settings are")
    return json.loads(done.stdout.strip().splitlines()[-1])


class Runs:
    """Runs the replays a population still lacks."""

    def __init__(self, population: variants.Population, datasets, *, idle=rig_idle, stopped=lambda: False,
                 quiet_s: float = QUIET_S, say=lambda text: None):
        self.population, self.datasets, self.say = population, Path(datasets), say
        self.runtime = population.runtime
        self.live = fidelity_reports.folder(self.runtime)
        self.idle, self.stopped, self.quiet_s = idle, stopped, quiet_s

    # The rig comes first ----------------------------------------------------

    def wait_idle(self) -> None:
        since, told = None, False
        while True:
            if self.stopped():
                raise Stopped("the session ended")
            if not self.idle():
                since = None
                if not told:
                    self.say("waiting for the rig")
                    told = True
            else:
                since = time.monotonic() if since is None else since
                if time.monotonic() - since >= self.quiet_s:
                    return
            time.sleep(LOOK_S)

    def _together(self, commands: list) -> bool:
        """Run commands at once. False when a rollout started and they were stopped."""
        started = []
        try:
            for command in commands:
                started.append(subprocess.Popen([str(part) for part in command], stdin=subprocess.DEVNULL, cwd=REPO,
                                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                start_new_session=True, preexec_fn=lambda: os.nice(5)))
            while any(proc.poll() is None for proc in started):
                if self.stopped():
                    raise Stopped("the session ended")
                if not self.idle():
                    return False
                time.sleep(LOOK_S)
            return True
        finally:
            for proc in started:
                # The whole group: a replay has a simulator under it, which has threads of its own.
                for how in (signal.SIGTERM, signal.SIGKILL):
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, how)
                    with suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=5)

    def _until_done(self, commands) -> None:
        """``commands()`` gives what is still to do, or nothing. Tried again only after being stopped."""
        while todo := commands():
            self.wait_idle()
            if self._together(todo):
                return
            self.say("a rollout started: stopped, and will start again when it is over")

    def _command(self, launches, settings: int, out, *more) -> list:
        return [sys.executable, MEASURE, "--launch", *launches, "--settings", self.population._path(settings), "--out", out,
                "--runtime", self.runtime.resolve(), "--datasets", self.datasets.resolve(), *more]

    # What there is to run ---------------------------------------------------

    def first(self, launch: str, blocks: int, objects: str) -> None:
        """Measure a new rollout with the leading variant, finding its start, for the Sim tab."""
        leader = self.population.state()["leader"]
        self._until_done(lambda: [] if fidelity_reports.overlap_at(self.runtime, launch) else [self._command(
            [launch], leader, self.live, "--blocks", int(blocks), "--objects", objects, "--film")])
        if fidelity_reports.overlap(self.runtime, launch) is None:
            raise RuntimeError("the rollout could not be measured")
        self.keep(leader, launch)

    def keep(self, number: int, launch: str) -> None:
        """Take what the Sim tab shows of a launch as variant ``number``'s first replay of it."""
        source, into = self.live / launch, self.population.run(number, 0, launch)
        into.mkdir(parents=True, exist_ok=True)
        report = json.loads((source / "report.json").read_text())
        report["sim"]["basis"] = variants.basis(report["start"]["poses"])
        for name in ("bodies.npz", "iou.npz"):
            shutil.copy2(source / name, into / name)
        (into / "report.json").write_text(json.dumps(report))

    def adopt(self) -> int:
        """Take what the Sim tab shows as the leader's replays: only right when the simulator that made it is this one."""
        leader, holds = self.population.state()["leader"], self.population.launches()
        for launch in holds:
            self.keep(leader, launch)
            shutil.copy2(self.population.run(leader, 0, launch) / "report.json", self.live / launch / "report.json")
        return len(holds)

    def objects(self, launch: str) -> str:
        with np.load(self.live / launch / "iou.npz") as scored:
            return str(scored["objects"])

    def missing(self, numbers, launches, repeats: int) -> list:
        """The replays still to do, as (variant, repeat, launch)."""
        holds = self.population.launches()
        return [(number, repeat, launch) for number in numbers for repeat in range(repeats) for launch in launches
                if variants.score(self.population.run(number, repeat, launch), holds[launch]) is None]

    def replay(self, numbers, launches, repeats: int) -> list:
        """Replay ``launches`` in each variant ``repeats`` times, where that is not done. Returns what failed."""
        def commands():
            groups: dict = {}
            for number, repeat, launch in self.missing(numbers, launches, repeats):
                groups.setdefault((number, repeat, self.objects(launch)), []).append(launch)
            total = sum(map(len, groups.values()))
            return [self._command(some, number, self.population.runs / str(number) / str(repeat), "--starts-from", self.live,
                                  "--nudge", repeat, "--objects", objects,
                                  "--jobs", max(1, min(len(some), CORES * len(some) // total)))
                    for (number, repeat, objects), some in groups.items()]
        self._until_done(commands)
        for number in numbers:
            for repeat in range(repeats):
                for launch in launches:
                    self._tidy(self.population.run(number, repeat, launch))
        return self.missing(numbers, launches, repeats)

    @staticmethod
    def _tidy(folder: Path) -> None:
        """Keep a replay's report, scores and bodies: with all the rest a variant takes gigabytes."""
        shutil.rmtree(folder / "looks", ignore_errors=True)
        for name in ("sim.npz", "start.png", "table.log", "masks_real.npz", "masks_sim.npz", "sim.mp4"):
            (folder / name).unlink(missing_ok=True)

    def forget(self, number: int) -> None:
        """A pruned variant keeps its scores, not its replays."""
        for path in (self.population.runs / str(int(number))).glob("*/*/bodies.npz"):
            path.unlink(missing_ok=True)

    def frames(self, launch: str, number: int, times) -> list:
        """The simulated camera's picture at each of ``times``, of a variant's first replay of a launch."""
        import cv2

        from . import fidelity

        bodies = self.population.run(number, 0, launch) / "bodies.npz"
        if not bodies.is_file():
            raise ValueError("that variant has no replay of that rollout to draw: test it first")
        parameters, _ = fidelity._parameters(self.runtime, fidelity.find(self.datasets, self.runtime, launch))
        with np.load(bodies) as recorded:
            names = [str(name).rsplit("/", 1)[-1] for name in recorded["labels"]]
        blocks = [fidelity.fidelity.parking(parameters, i) for i in range(sum(name.startswith("block") for name in names))]
        jaws = [side for side in ("left", "right") if f"{side}_tip_a" in names]
        spec = tower_world.world_spec(parameters, blocks, jaws=jaws)
        settings = self.population.get(number)["settings"]
        spec.update({group: values for group, values in settings.items() if values})
        order = sorted(set(times))
        with tempfile.TemporaryDirectory(prefix="dfc-variant-") as work:
            work = Path(work)
            (work / "world.json").write_text(json.dumps(spec))
            (work / "times.json").write_text(json.dumps({"fps": 15, "t": order}))
            fidelity._run([tower_world.sim_python(), "-m", "dfc_sim_world.film", work / "world.json", bodies.resolve(),
                           work / "times.json", work / "out.mp4"], tower_world.sim_env())
            film = cv2.VideoCapture(str(work / "out.mp4"))
            drawn = {t: film.read()[1] for t in order}
            film.release()
        return [drawn[t] for t in times]

    # The leader ---------------------------------------------------------------

    def show_leader(self) -> int:
        """Work out the leader and, when it is not what the Sim tab shows (another variant, or the same one with
        earlier code), film it and show it."""
        best, holds = self.population.leader(), self.population.launches()
        launches = list(holds)
        if best == self.population.state()["leader"] and all(
                fidelity_reports.read(self.runtime, launch)["sim"].get("basis") == holds[launch] for launch in launches):
            return best
        for launch in launches:         # one pruned and taken up again has its scores but not its replays
            run = self.population.run(best, 0, launch)
            if not (run / "bodies.npz").is_file():
                (run / "report.json").unlink(missing_ok=True)
        if self.replay([best], launches, 1):
            raise RuntimeError(f"variant {best} could not be replayed again")
        staged = self.population.root / "staged"
        shutil.rmtree(staged, ignore_errors=True)
        for launch in launches:
            shutil.copytree(self.population.run(best, 0, launch), staged / launch)

        def commands():
            groups: dict = {}
            for launch in launches:
                if not (staged / launch / "sim.mp4").is_file():
                    groups.setdefault(self.objects(launch), []).append(launch)
            return [self._command(some, best, staged, "--frames-only", "--film", "--objects", objects, "--jobs", 6)
                    for objects, some in groups.items()]
        self._until_done(commands)
        if any(not (staged / launch / name).is_file() for launch in launches for name in ("sim.mp4", "masks_real.npz")):
            raise RuntimeError(f"variant {best} could not be filmed")
        for launch in launches:
            old = self.population.root / "replaced"
            shutil.rmtree(old, ignore_errors=True)
            os.replace(self.live / launch, old)
            os.replace(staged / launch, self.live / launch)
            shutil.rmtree(old)
        shutil.rmtree(staged, ignore_errors=True)
        self.population.lead(best)
        return best
