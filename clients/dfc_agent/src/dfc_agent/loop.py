"""The agent loop: write a program, check it offline, run it, review, revise.

The loop never starts motion. Each run on the robot happens only when a person
starts an eval with the ``stream`` policy; until then the loop waits.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import prompts
from .execute import jsonable, preflight, run_episode
from .model import ModelError
from .rig import Rig, api_reference, camera_key


@dataclass
class Outcome:
    status: str
    """``success`` or ``failure`` (the model's verdict), ``checked`` (offline
    check only), ``gave_up`` (limits reached) or ``stopped`` (no run was started)."""
    note: str
    runs: int
    """How many programs were run on the robot."""
    program: Path | None
    """The last program that ran (or, for ``checked``, that passed the check)."""
    session_dir: Path


def _same_home(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(
        np.allclose(np.asarray(a[side]), np.asarray(b[side]), atol=1e-6) for side in a)


class Agent:
    def __init__(self, model, rig: Rig, *, system_prompt: str, open_streams, next_episode, out_dir,
                 max_runs: int = 5, max_repairs: int = 3, max_seconds: float = 120.0,
                 examples: dict[str, str] | None = None, check_only: bool = False,
                 api: str | None = None, say=print, runner=None):
        """
        ``open_streams()`` returns a context manager yielding the session's live
        streams (read-only). ``next_episode()`` blocks until a person starts a
        stream eval and returns its episode, or None to stop.

        ``runner(source, path)``, when given, runs a checked program instead (the
        program server: see :mod:`.server_runner`) and returns ``(result, home)``
        in the form :func:`.execute.run_episode` reports, or None to stop.
        """
        self.model, self.rig = model, rig
        self.system = system_prompt
        self.open_streams, self.next_episode = open_streams, next_episode
        self.out_dir = Path(out_dir).expanduser()
        self.max_runs, self.max_repairs = int(max_runs), int(max_repairs)
        self.max_seconds = float(max_seconds)
        self.examples = dict(examples or {})
        self.check_only = bool(check_only)
        self.api = api
        self.say = say
        self.runner = runner
        # Where a run starts each driven arm: the task's home pose when it has one.
        # Assumed from the rig's config until a run reports what the service used.
        self._home: dict = dict(rig.home)

    # -- session files -----------------------------------------------------------

    def _log(self, role: str, text: str) -> None:
        with open(self.session_dir / "transcript.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "role": role, "text": text}) + "\n")

    def _save_frames(self, stem: str, frames: dict) -> None:
        import cv2

        for name, frame in frames.items():
            cv2.imwrite(str(self.session_dir / f"{stem}.{name}.jpg"),
                        cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def _save_json(self, name: str, value) -> None:
        (self.session_dir / name).write_text(json.dumps(jsonable(value), indent=2) + "\n")

    # -- model turns -------------------------------------------------------------

    def _ask(self, content: list[dict]) -> prompts.Decision:
        """Send one user turn; return the model's decision (one retry if unreadable)."""
        for _ in range(2):
            self.messages.append({"role": "user", "content": content})
            self._log("user", "\n".join(b["text"] for b in content if b["type"] == "text"))
            reply = self.model.reply(self.system, self.messages)
            self.messages.append({"role": "assistant", "content": reply.content})
            self._log("assistant", reply.text)
            decision = prompts.parse_reply(reply.text)
            if decision.kind != "unclear":
                return decision
            content = prompts.format_reminder()
        raise ModelError("the model's reply was neither a program nor a verdict, twice")

    def _run_live(self, source: str, path: Path):
        """``(result, home)`` of one live run a person starts, or None to stop."""
        if self.runner is not None:
            return self.runner(source, path)
        episode = self.next_episode()
        if episode is None:
            return None
        try:
            result = run_episode(episode, self.rig, source, str(path))
            home = {}
            for side in self.rig.sides:
                try:
                    home[side] = episode.home(side)
                except KeyError:
                    pass
        finally:
            episode.close()
        return result, home

    def _observe(self, task: str) -> dict:
        with self.open_streams() as streams:
            return self.rig.observation(streams, task=task)

    # -- the loop ----------------------------------------------------------------

    def run(self, task: str) -> Outcome:
        slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")[:40] or "task"
        self.session_dir = self.out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
        self.session_dir.mkdir(parents=True)
        (self.session_dir / "task.txt").write_text(task + "\n")
        instructions = prompts.program_instructions(
            sides=self.rig.sides, rate_hz=self.rig.rate_hz, max_joint_vel=self.rig.max_joint_vel,
            max_seconds=self.max_seconds, cameras=[camera_key(c) for c in self.rig.cameras],
            api=self.api if self.api is not None else api_reference(self.rig.skills),
        )
        (self.session_dir / "system_prompt.md").write_text(self.system)
        self.say(f"[dfc-agent] skill library {self.rig.skills.digest()}: "
                 f"{len(self.rig.skills.names())} skills")
        self.messages: list[dict] = []
        runs = programs = repairs = 0
        last: Path | None = None

        def outcome(status: str, note: str) -> Outcome:
            if status == "success" and last is not None:
                shutil.copyfile(last, self.session_dir / "final.py")
            result = Outcome(status, note, runs, last, self.session_dir)
            self._save_json("outcome.json", {"status": status, "note": note, "runs": runs,
                                             "program": None if last is None else last.name,
                                             "skills": self.rig.skills.digest()})
            return result

        observation = self._observe(task)
        frames = {key[len("observation.images."):]: value for key, value in observation.items()
                  if key.startswith("observation.images.")}
        self._save_frames("scene", frames)
        state = observation["observation.state"]
        joints = {side: [round(float(v), 4) for v in state[self.rig.q_slices[side]]]
                  for side in self.rig.sides}
        message = prompts.task_message(
            task, frames=frames, joints=joints, parameters=self.rig.parameters,
            examples=self.examples, home=self._home)
        decision = self._ask([{"type": "text", "text": instructions}, *message])

        while True:
            if decision.kind == "done":
                return outcome("success" if decision.success else "failure", decision.note)

            programs += 1
            path = self.session_dir / f"program_{programs:02d}.py"
            path.write_text(decision.source)
            self.say(f"[dfc-agent] program {programs} written: {path}")
            if decision.note:
                (self.session_dir / f"program_{programs:02d}.notes.md").write_text(
                    decision.note + "\n")
                self.say("[dfc-agent] the model's notes on it:\n"
                         + "\n".join(f"    {line}" for line in decision.note.splitlines()))
            if runs >= self.max_runs:
                return outcome("gave_up", f"all {self.max_runs} runs are used and the task is not done")

            report = preflight(self.rig, decision.source, str(path), self._observe(task),
                               home=self._home, max_seconds=self.max_seconds)
            self._save_json(f"program_{programs:02d}.check.json", report)
            if not report["ok"]:
                self.say(f"[dfc-agent] offline check failed ({report['stage']}): {report['error']}")
                repairs += 1
                if repairs > self.max_repairs:
                    return outcome("gave_up", f"{repairs} programs in a row failed the offline "
                                              f"check; the last: {report['error']}")
                decision = self._ask(prompts.preflight_failed_message(
                    report, checks_left=self.max_repairs - repairs))
                continue
            repairs = 0
            last = path
            self.say(f"[dfc-agent] offline check passed: {report['rows']} rows, "
                     f"{report['seconds']:.1f} s of motion, peak joint speed "
                     f"{report['peak_joint_speed']:.2f} rad/s")
            caught = (report.get("results") or {}).get("error")
            if caught:
                # A program may catch a skill's error and return cleanly: the check then
                # passes although the task did not get done. Say so next to "passed".
                self.say(f"[dfc-agent] but the program stopped itself in the check: {caught}")
            if self.check_only:
                return outcome("checked", "the program passed the offline check; it was not run")

            self.say(f"[dfc-agent] read {path}, then start a stream eval in the dashboard to run "
                     f"it (run {runs + 1} of {self.max_runs}). Ctrl-C to stop without running.")
            ran = self._run_live(decision.source, path)
            if ran is None:
                return outcome("stopped", "no run was started")
            result, home = ran
            runs += 1
            stem = f"program_{programs:02d}.run"
            self._save_frames(f"{stem}.before", result["before"])
            self._save_frames(f"{stem}.after", result["after"])
            self._save_json(f"{stem}.json", {k: v for k, v in result.items()
                                             if k not in ("before", "after")})
            self.say(f"[dfc-agent] run {runs} ended: "
                     f"{result['error'] or 'program finished'} ({result['end_reason']})")
            content = prompts.run_message(result, runs_left=self.max_runs - runs)
            if not _same_home(home, self._home):
                # The run did not start where the check assumed (another task, or a
                # session configured differently): the service's word is the truth.
                self._home = home
                self.say("[dfc-agent] this run did not start from the pose the offline "
                         "check assumed; later checks use what the service reported")
                content.insert(0, {"type": "text", "text": (
                    "Correction to where runs start, as the control service reported it "
                    "for this run. " + prompts.start_note(home))})
            decision = self._ask(content)
