"""One operator-owned action stream with zero or one active generator.

Only the host owns the Episode. A skill can yield rows, return, raise or
offer a handoff. None of those operations completes the Episode.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np

from dfc_policy_client.session import CONTROL_CHOICES

from .catalog import Entry, EntryError, status_of
from .execute import describe_error, first_target_error, jsonable


@dataclass(frozen=True)
class Skill:
    entry: Entry
    call: dict
    arguments: dict
    program_sha256: str | None = None
    revision: int | None = None


def _failed_section(results, entry):
    """A sequence must not advance past a failure hidden by an earlier status."""
    allowed = (None, "ok", "success", *entry.success_status)
    for section in (results, *results.values()):
        if isinstance(section, dict) and (
                section.get("status") not in allowed or section.get("error")
                or section.get("success") is False or section.get("requires_operator") is True):
            return section
    return None


def compatible_skills(profile, catalog, sides):
    """Bind calls to one snapshot. Never reread HEAD, recalibrate or reconfigure the rig."""
    root = profile.entry
    options = {}
    for name, entry in catalog.entries.items():
        if name in CONTROL_CHOICES:
            continue
        # Cross-task swaps require an explicit shared group. The active
        # task, recording, camera views and arm permissions never change.
        if (root.rollout_group != entry.rollout_group
                or (root.task != entry.task and not root.rollout_group)):
            continue
        if (sides(entry, profile.parameters) != sides(root, profile.parameters)
                or entry.parameters_file != root.parameters_file
                or set(entry.cameras) != set(root.cameras) or entry.rate_hz != root.rate_hz):
            continue
        if entry is root:
            call, values = profile.call, profile.values
        else:
            try:
                call, values = entry.resolve({}, profile.parameters)
            except EntryError:
                continue  # An operator must supply these arguments before Run.
        options[name] = Skill(entry, call, values)
    return options


class Rollout:
    """Replaceable skills under a single sender, recording and operator stop."""

    def __init__(self, skills, decisions, rig, episode, home, streams, isolated,
                 held, stopped, report, progress, *, programs=None, designs=None):
        self.skills, self.decisions = skills, decisions
        self.rig, self.episode, self.home = rig, episode, home
        self.streams, self.isolated = streams, isolated
        self.programs = programs
        if designs is not None and not programs:
            raise ValueError("skill design requires the isolated program worker")
        self.designs = designs
        self.saved = designs.list() if designs is not None else {}
        self.remaining: list[Skill] = []
        self.exit_requested = False
        self.can_exit = getattr(episode, "info", {}).get("agent_exit") is True
        self.sequence_peer = self.check_error = None
        self.failed_checks: dict[tuple[str, int], int] = {}
        self.workspace = self.checked = self.remote = None
        self.held, self.stopped = held, stopped
        self.report, self.progress = report, progress
        self.report["attempts"] = []
        self.policy = self.robot = self.skill = None
        self.first = False
        self._state("holding", "Waiting for the first skill")

    def _state(self, state, reason):
        self.report["rollout"] = {
            "state": state, "reason": reason, "skills": [*self.skills, *self.saved],
            "skill": self.skill.entry.name if self.skill else None,
            "attempt": len(self.report["attempts"]),
            "remaining": [s.entry.name for s in self.remaining],
        }
        if self.check_error:
            self.report["rollout"]["check_error"] = self.check_error
        if self.designs is not None:
            self.report["designs"] = self.saved.copy()
        if self.progress:
            self.progress(self.report)

    def _offer(self):
        from dual_flexiv_control.policy.decisions import Decision
        from .decisions import request_for

        # Reconnecting or timing out also creates a new offer.
        self.checked = None
        self._drop_disconnected_steps()
        choices = ["hold", *self.skills, *self.saved]
        if self.policy is not None:
            choices.append("resume")
        if self.can_exit:
            choices.append("exit")
        context = {
            **self.report["rollout"], "task": self.episode.instruction,
            "options": {name: {"summary": option.entry.summary, "arguments": option.arguments}
                        for name, option in self.skills.items()},
            "target": jsonable(self.held),
            "q": {s: self.episode.q(s, max_age_s=0.2).tolist() for s in self.rig.sides},
        }
        context["skills"] = [*self.skills, *self.saved]
        for name, info in self.saved.items():
            context["options"][name] = {**info, "designed": True, "arguments": {}}
        try:
            # Include diagnostic detail for failed checks without making a
            # very long (or non-finite) log prevent the next decision.
            if len(json.dumps(self.report["results"], allow_nan=False)) <= 8192:
                context["results"] = self.report["results"]
            else:
                context["results_truncated"] = True
        except (TypeError, ValueError):
            context["results_truncated"] = True
        # Don't fill the agent socket or report with a high-rate sensor history.
        images = self.rig.frames(self.episode.streams)
        return request_for(Decision("What next?", choices, context, images, 60, "hold"))

    def _definition(self, name):
        """Read the exact revision advertised to this peer."""
        meta = self.saved.get(name)
        if not meta:
            raise ValueError(f"unknown design {name!r}")
        record = self.designs.get(name, revision=meta["revision"])
        if record["digest"] != meta["digest"]:
            raise ValueError(f"design {name!r} has changed")
        return record

    def _plan(self, choice):
        """Freeze all source revisions before starting the first step."""
        queue = []

        def expand(name, depth):
            if len(queue) >= 8 or depth > 8:
                raise ValueError("a sequence may expand to at most eight skills")
            if name in self.skills:
                queue.append(self.skills[name])
                return
            definition = self._definition(name)
            if "steps" in definition:
                for child in definition["steps"]:
                    expand(child, depth + 1)
                return
            source = definition["source"]
            if hashlib.sha256(source.encode()).hexdigest() != definition["digest"]:
                raise ValueError(f"source mismatch for {name!r}")
            entry = Entry(name, f"{name}.py", source, summary=definition["summary"])
            queue.append(Skill(entry, {}, {}, definition["digest"], definition["revision"]))

        for name in choice if isinstance(choice, list) else [choice]:
            expand(name, 0)
        if not queue:
            raise ValueError("empty sequence")
        return queue

    def _check(self, skill, rows):
        from .preflight import check_program

        rig, rig_name, entry = self.programs
        if skill.program_sha256:
            source = skill.entry.source
        else:
            # The catalogue launcher reads its resolved (including non-operator)
            # arguments from parameters. Do not include these in the model prompt.
            rig = copy.copy(rig)
            rig.parameters = {**rig.parameters, "_launch_arguments": copy.deepcopy(skill.call)}
            source, _ = skill.entry.program()
        return check_program(rig, self.episode, self.home, self.streams, (rig_name, entry),
                             self.held, self.stopped, source, rows)

    def _inspect(self, name):
        if name in self.saved:
            return self._definition(name)
        if name in self.skills:
            return {"name": name, "source": self.skills[name].entry.source, "read_only": True}
        if name in self.rig.skills.names():
            for source in self.rig.skills.files().values():
                if any(line.startswith(f"def {name}(") for line in source.splitlines()):
                    return {"name": name, "source": source, "read_only": True}
        raise ValueError(f"unknown skill {name!r}")

    def _tool(self, tool_name, **args):
        try:
            if self.designs is not None:
                if tool_name == "docs":
                    from .tool_docs import lookup

                    return lookup(self.programs[0].skills.image, **args)
                if tool_name == "design":
                    self.checked = None
                    if self.stopped():
                        raise ValueError("rollout stopped")
                    if args.get("name") in self.rig.skills.names():
                        raise ValueError("library skills are read-only, save a variant under a new name")
                    record = self.designs.save(**args)
                    record.pop("source", None)
                    name = record.pop("name")
                    self.saved[name] = record
                    self._state("holding", self.report["rollout"]["reason"])
                    return {"ok": True, "name": name, **record}
                if tool_name == "inspect" and "skill" in args:
                    return {"ok": True, **self._inspect(args["skill"])}
                if tool_name == "check" and "choice" in args:
                    self.checked = None
                    skill, *rest = self._plan(args["choice"])
                    rows = args.get("rows", 1)
                    result = self._check(skill, rows)
                    if skill.revision is not None:
                        key = (skill.entry.name, skill.revision)
                        required = self.failed_checks.get(key, 0)
                        if result.get("ok") is not True:
                            self.failed_checks[key] = max(required, rows)
                        elif required and result.get("rows", 0) >= required:
                            del self.failed_checks[key]
                        if key in self.failed_checks:
                            result = {**result, "recheck_rows": self.failed_checks[key]}
                    return {**result, "checked": skill.entry.name, "revision": skill.revision,
                            "untested": [s.entry.name for s in rest]}
            return self._program_tool(tool_name, **args)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)[:500]}

    def _program_tool(self, name, **args):
        from .preflight import check_program
        from .workspace import Workspace

        rig, rig_name, entry = self.programs
        if name in ("python", "inspect"):
            if self.workspace is None:
                self.workspace = Workspace(rig, self.episode, self.stopped)
            return self.workspace.python(**args)
        if name != "check":
            raise ValueError("unknown rollout tool")
        self.checked = None
        source = args["source"]
        result = check_program(rig, self.episode, self.home, self.streams, (rig_name, entry),
                               self.held, self.stopped, source, args.get("rows", 1))
        if result.get("ok") is True and not self.stopped():
            digest = hashlib.sha256(source.encode()).hexdigest()
            self.checked = digest, source
            return {**result, "digest": digest}
        return result

    def _refuse(self, error):
        self.check_error = str(error)[:1500]
        self._state("holding", self.check_error)

    def _drop_disconnected_steps(self):
        if self.remaining and self.sequence_peer is not self.decisions.ws:
            self.remaining.clear()
            self._state("holding", self.report["rollout"]["reason"])

    def _select(self):
        while not self.stopped():
            if self.report["results"].get("requires_operator") is True:
                time.sleep(0.02)
                continue
            self._drop_disconnected_steps()
            queued = self.policy is None and bool(self.remaining)
            if queued:
                skill, *rest = self.remaining
                peer = self.sequence_peer
            else:
                choice = self.decisions.wait_for_skill(
                    self._offer, self.stopped, tool=self._tool if self.programs else None,
                    designs=self.designs is not None)
                if self.stopped() or choice is None:
                    return
                peer = self.decisions.selected_peer
                if peer is None or self.decisions.ws is not peer:
                    continue
                if choice == "exit" and self.can_exit:
                    self.remaining.clear()
                    self.check_error = None
                    self.exit_requested = True
                    self._state("exiting", "Agent requested exit")
                    return
                if choice == "resume" and self.policy is not None:
                    self.first = True
                    self.check_error = None
                    self._state("running", "Resumed at handoff")
                    return
                if choice == "hold":
                    until = time.monotonic() + 10
                    while not self.stopped() and time.monotonic() < until:
                        time.sleep(0.02)
                    continue
                if isinstance(choice, dict):
                    if not self.programs or not self.checked or choice != {"digest": self.checked[0]}:
                        continue
                    digest, source = self.checked
                    self.checked = None
                    name = f"program-{digest[:12]}"
                    skill, rest = Skill(Entry(name, f"{name}.py", source), {}, {}, digest), []
                else:
                    try:
                        skill, *rest = self._plan(choice)
                    except ValueError as exc:
                        self._refuse(exc)
                        continue

            if skill.revision is not None:
                # A saved definition is never permission to execute. Test the
                # exact revision afresh at each step, from the current hold.
                key = (skill.entry.name, skill.revision)
                if key in self.failed_checks:
                    error = (f"previous check failed, recheck at least {self.failed_checks[key]} "
                             "rows or revise this skill")
                else:
                    result = self._check(skill, 1)
                    error = None if result.get("ok") is True else result.get("error") or "check failed"
                if self.stopped():
                    return
                if error:
                    if queued:
                        self.remaining.clear()
                    self._refuse(f"{skill.entry.name} revision {skill.revision}: {error}")
                    continue
            if peer is None or self.decisions.ws is not peer:
                self._drop_disconnected_steps()
                continue
            if self.policy is not None:
                self._finish("replaced")
                if reason := self.report["attempts"][-1].get("cleanup_error"):
                    self.remaining.clear()
                    self._refuse(f"Skill cleanup failed: {reason}")
                    continue
            if self.stopped():
                return
            if self.decisions.ws is not peer:
                self._drop_disconnected_steps()
                continue
            self.remaining, self.sequence_peer = rest, peer
            self.check_error = None
            self._start(skill)
            return

    def _start(self, skill):
        from dual_flexiv_control.policy.code import CodePolicy, compile_program

        self.skill = skill
        self.report["results"] = {}
        self.report["attempts"].append({
            "skill": skill.entry.name, "arguments": skill.arguments,
            "source_sha": skill.entry.source_sha, "started": time.time(),
            "start_row": self.report["rows"],
        })
        digest = skill.program_sha256
        if digest is not None:
            rig, rig_name, entry = self.programs
            self.remote = (rig_name, entry)
            self.source, self.filename = skill.entry.source, skill.entry.filename
            self.report["attempts"][-1]["program_sha256"] = digest
            key = skill.entry.name
            if skill.revision is not None:
                key = f"{key}-r{skill.revision}"
                self.report["attempts"][-1].update(design_revision=skill.revision,
                                                   source_file=f"{key}.source.py")
            self.report.setdefault("programs", {})[key] = self.source
        else:
            self.remote = self.isolated
            self.source, self.filename = skill.entry.program()
            rig = copy.copy(self.rig)
            rig.parameters = {**rig.parameters, "_launch_arguments": copy.deepcopy(skill.call)}
        self._state("running", "")
        self.robot = rig.robot(self.home, policy_streams=self.streams)
        if self.remote:
            from .isolated import RemotePolicy

            self.policy = RemotePolicy(rig, self.robot, self.episode, self.source, self.filename,
                                       self.home, *self.remote, None, self.stopped,
                                       seed=self.held, continuous=True)
        else:
            self.robot.seed_target(**self.held)
            self.policy = CodePolicy(compile_program(self.source, self.filename, skills=rig.skills),
                                     self.robot, chunk_steps=1, name=skill.entry.name, continuous=True)
        self.first = True

    def _finish(self, outcome, error=None):
        record = self.report["attempts"][-1]
        record.update(outcome=outcome, ended=time.time(), end_row=self.report["rows"],
                      results=self.report["results"], error=error, success=None,
                      status=status_of(self.report["results"]) or outcome)
        if outcome == "returned":
            record["success"] = self.skill.entry.judge({
                "finished": True, "results": record["results"], "error": error})
        elif outcome == "error":
            record["success"] = False
        policy, self.policy = self.policy, None
        if policy is not None:
            if self.remote and policy.latencies:
                record["target_ipc_ms"] = dict(zip(("median", "p99", "max"),
                    np.percentile(policy.latencies, [50, 99, 100]).tolist()))
            try:
                policy.close()
            except Exception as exc:
                if self.remote:
                    raise
                # A native skill's finally block may raise on generator.close().
                record["cleanup_error"] = str(exc)[:2000]

    def _first_target_error(self, row):
        # A new generator must enter from the pose being held. In particular,
        # restarting a pickup while holding a block must not open the fingers.
        return first_target_error(self.rig, self.held, self.robot, row)

    def step(self, observe):
        """Return a row for the host, or keep its complete command unchanged."""
        from dual_flexiv_control.policy.code import SkillError

        if self.policy is None or self.policy.handoff:
            self._select()
        if self.exit_requested or self.stopped() or self.policy is None:
            return None
        observation = {} if self.remote else observe()
        error = None
        try:
            row = self.policy.infer(observation)[0]
        except SkillError as exc:
            error = describe_error(exc, self.filename, self.source)[:2000]
        results = jsonable(self.robot.results)
        changed = self.report["results"] != results
        self.report["results"] = results
        if not error and not self.policy.finished and not self.policy.handoff:
            error = self.first and self._first_target_error(row)
            if not error:
                self.first = False
                if changed and self.progress:
                    self.progress(self.report)
                return row
        if not error and self.policy.handoff:
            self._state("holding", self.policy.handoff)
            return None
        failed = _failed_section(results, self.skill.entry)
        section = failed or next((s for s in results.values() if isinstance(s, dict) and "status" in s),
                                 results.get(self.skill.entry.name))
        reason = section.get("reason") if isinstance(section, dict) else None
        if failed:
            status = failed.get("status") or failed.get("error") or "failed"
        else:
            status = status_of(results)
        if status is None and isinstance(section, dict) and isinstance(section.get("returned"), str):
            status = section["returned"]
        reported = status or results.get("status")
        status = reported or "Skill returned"
        self._finish("error" if error else "returned", error)
        detail = error or (f"{status} — {reason}" if reason else str(status))[:2000]
        # A failure in any section prevents continuation, even if the
        # catalogue judged an earlier section successful.
        attempt = self.report["attempts"][-1]
        if failed and not error:
            attempt.update(success=False, status=status)
        success = attempt["success"]
        if (error or success is False
                or (success is None and reported not in (None, "ok", "success"))):
            self.remaining.clear()
        if results.get("requires_operator") is True:
            self.skills = {}
            self.saved = {}
            detail = f"Operator Stop required — {detail}"
        self._state("holding", detail)
        return None

    def close(self):
        try:
            if self.report["attempts"] and "outcome" not in self.report["attempts"][-1]:
                outcome = "agent_exit" if self.exit_requested and not self.report.get("error") else "interrupted"
                self._finish(outcome, self.report.get("error"))
        finally:
            if self.workspace is not None:
                self.workspace.close()
