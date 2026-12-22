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
from .rig import CameraPairUnavailable

_MAX_RESULTS_BYTES = 64 << 10


def _result_context(results):
    """Keep the full report on the server and send the most useful diagnostics that fit."""
    def size(value):
        try:
            return len(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError):
            return _MAX_RESULTS_BYTES + 1  # Recover other fields if a measurement is non-finite.

    if size(results) <= _MAX_RESULTS_BYTES:
        return {"results": results}

    # A skill may have logged an entire point cloud or a long history. Prefer
    # the planner failure, the skill's outcome and its most recent attempt.
    priority = ("planning_failure", "status", "error", "why", "reason", "attempts", "actions", "details")

    def compact(section, remaining):
        kept = {}
        for key in dict.fromkeys((*priority, *section)):
            if key not in section:
                continue
            value = section[key]
            budget = remaining - size({key: {}})
            if budget <= 0:
                continue
            if isinstance(value, dict):
                value = compact(value, budget)
            elif key in ("attempts", "actions") and isinstance(value, list) and value:
                last = value[-1]
                value = [compact(last, budget - 2) if isinstance(last, dict) else last]
            elif isinstance(value, str) and len(value) > 2048:
                value = value[:2048] + "…"
            cost = size({key: value})
            if cost <= remaining:
                remaining -= cost
                kept[key] = value
        return kept

    return {"results": compact(results, _MAX_RESULTS_BYTES), "results_truncated": True}


SCENE_RESET = "scene_reset"
_SCENE_NOTE = ("Simulated table: before the next skill starts, the arms return home with open grippers "
               "and every object is put back where this run found it.")


def _homing_program(home):
    """Open the grippers, lift each tool clear, then take one arm at a time to its home joints."""
    return f"""def run(robot):
    home = {json.dumps({side: np.asarray(q, dtype=float).tolist() for side, q in home.items()})}
    Q = {{side: robot.target(side) for side in robot.sides}}
    yield robot.action(Q)
    grip = {{side: 0. for side in robot.sides}}
    for _ in range(robot.steps(.8)):
        yield robot.action(Q, grip)

    def follow(side, path, seconds):
        path = np.array(path)
        n = len(path) - 1
        count = robot.steps(seconds)
        for t in np.arange(1, count + 1) / count:
            u = n * t * t * (3 - 2 * t)
            i = min(n - 1, int(u))
            Q[side] = path[i] + (u - i) * (path[i + 1] - path[i])
            yield robot.action(Q, grip)

    for side in home:
        base = robot.base_pose(side)
        tool = base @ robot.kinematics.fk(side, Q[side])
        path = [Q[side]]
        try:
            for rise in np.linspace(0, .10, 9)[1:]:
                step = tool.copy()
                step[2, 3] += rise
                path.append(robot.kinematics.ik(side, np.linalg.inv(base) @ step, path[-1], max_joint_delta=.3).q)
        except Exception:
            path = path[:1]  # no straight lift from here: the joint move below starts where the arm is
        if len(path) > 1:
            yield from follow(side, path, 1.2)
    for side, goal in home.items():
        span = float(np.max(np.abs(np.array(goal) - Q[side])))
        if span > 1e-4:
            yield from follow(side, [Q[side], goal], max(.5, span / .5))
"""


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
                or section.get("success") is False):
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
                 held, stopped, report, progress, *, programs=None, designs=None, task_arguments=None, skill_bank=None,
                 scene=None):
        self.skills, self.decisions = skills, decisions
        # A simulated table can be put back: there, every edited skill is tried from the starting scene.
        self.scene, self.scene_stale = scene, False
        self.task_arguments = task_arguments
        self.rig, self.episode, self.home = rig, episode, home
        self.streams, self.isolated = streams, isolated
        self.programs = programs
        if designs is not None and not programs:
            raise ValueError("skill design requires the isolated program worker")
        self.designs = designs
        self.skill_bank = skill_bank
        self.source_enabled = False
        self.simulate_enabled = False
        self.simulations = None
        if designs is not None and (image := getattr(programs[0].skills, "image", None)):
            from .tool_docs import project_available, project_image, simulation_available, source_available

            self.source_enabled = source_available(image)
            self.simulate_enabled = (
                programs[2].task in ("jenga_reset", "wooden_jenga_handoff", "jenga_layer_bimanual",
                                     "jenga_tower_bimanual")
                and programs[0].workspace_file is not None
                and simulation_available(image)
            )
            if project_available(image):
                from .simulation_service import SimulationService

                self.simulations = SimulationService(designs, project_image(image))
        self.saved = designs.list() if designs is not None else {}
        self.remaining: list[Skill] = []
        self.sequence_peer = self.check_error = None
        self.failed_checks: dict[tuple[str, int], int] = {}
        self.workspace = self.checked = self.remote = None
        self.held, self.stopped = held, stopped
        self.report, self.progress = report, progress
        self.report["attempts"] = []
        self.replay = None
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
        if self.skill and self.skill.revision is not None:
            # The agent can edit a saved skill while the original revision is paused.
            self.report["rollout"]["design_revision"] = self.skill.revision
        if self.check_error:
            self.report["rollout"]["check_error"] = self.check_error
        if self.designs is not None:
            self.report["designs"] = self.saved.copy()
        if self.progress:
            self.progress(self.report)

    def _video(self):
        if self.replay is None:
            from .replay import Replay

            self.replay = Replay.open(self.designs.path.parent.parent, self.decisions.launch_id, self.rig)
        return self.replay

    def _offer(self):
        from dual_flexiv_control.policy.decisions import Decision
        from .decisions import request_for

        # Reconnecting or timing out also creates a new offer.
        self.checked = None
        self._drop_disconnected_steps()
        self._reload()
        choices = ["hold", *self.skills, *self.saved]
        if self.policy is not None:
            choices.append("resume")
        context = {
            **self.report["rollout"], "task": self.episode.instruction,
            "options": {name: {"summary": option.entry.summary, "arguments": option.arguments}
                        for name, option in self.skills.items()},
            "target": jsonable(self.held),
            "q": {s: self.episode.q(s, max_age_s=0.2).tolist() for s in self.rig.sides},
        }
        context["skills"] = [*self.skills, *self.saved]
        if self.designs is not None and self.decisions.replay_enabled:
            # The first offer can arrive just before the first recorded row.
            video = self._video()
            context["replay"] = (video.context(self.report["attempts"]) if video is not None
                                 else {"status": "No live recording index yet"})
        if self.simulations:
            context.update(self.simulations.offer(self.simulate_enabled))
        if self.designs is not None and self.decisions.memories_enabled:
            notes = self.designs.memory_index() if self.decisions.indexed_memories else self.designs.memories()
            if notes:
                context["memories"] = notes
        if self.task_arguments:
            context["task_arguments"] = self.task_arguments
        for name, info in self.saved.items():
            context["options"][name] = {**info, "designed": True, "arguments": {}}
        context.update(_result_context(self.report["results"]))
        # Don't fill the agent socket or report with a high-rate sensor history.
        images = self.rig.frames(self.episode.streams)
        timeout = self.decisions.channel.decision_timeout_s
        return request_for(Decision("What next?", choices, context, images, timeout, "hold"))

    def _reload(self):
        """Take the bank as it is now: a skill saved since the launch began is offered at its new revision.

        Only between skills, when an offer is made. A sequence already planned keeps the revisions it froze.
        """
        if self.designs is None:
            return
        try:
            saved = self.designs.list()
        except Exception:  # noqa: BLE001 - a bank that cannot be read leaves the launch what it had
            return
        if saved == self.saved:
            return
        self.saved = saved
        self.report["designs"] = saved.copy()
        if isinstance(self.report.get("rollout"), dict):
            self.report["rollout"]["skills"] = [*self.skills, *saved]
        if self.progress:
            self.progress(self.report)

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
            entry = Entry(name, f"{name}.py", source, summary=definition["summary"])
            queue.append(Skill(entry, {}, {}, definition["digest"], definition["revision"]))

        for name in choice if isinstance(choice, list) else [choice]:
            expand(name, 0)
        if not queue:
            raise ValueError("empty sequence")
        return queue

    def _candidate(self, skill):
        rig = self.programs[0]
        if skill.program_sha256:
            source = skill.entry.source
        else:
            # The catalogue launcher reads its resolved (including non-operator)
            # arguments from parameters. Do not include these in the model prompt.
            rig = copy.copy(rig)
            rig.parameters = {**rig.parameters, "_launch_arguments": copy.deepcopy(skill.call)}
            source, _ = skill.entry.program()
        return rig, source

    def _check(self, skill, rows):
        from .preflight import check_program

        _, rig_name, entry = self.programs
        rig, source = self._candidate(skill)
        return check_program(rig, self.episode, self.home, self.streams, (rig_name, entry),
                             self.held, self.stopped, source, rows)

    def simulation_inputs(self, args):
        rig = self.programs[0]
        source = args.get("source")
        identity = {}
        if choice := args.get("choice"):
            if "steps" in self.saved.get(choice, {}):
                raise ValueError("simulate one skill at a time, not a sequence")
            skill, = self._plan(choice)
            rig, source = self._candidate(skill)
            identity = {"skill": choice, "revision": skill.revision}
        return rig, source, identity

    def _simulate(self, **args):
        from dfc_policy_client.session import validate_simulation

        from .preflight import MAX_ROWS, check_program

        validate_simulation(args, [*self.skills, *self.saved])
        _, rig_name, entry = self.programs
        rig, source, identity = self.simulation_inputs(args)
        simulation = {"blocks": args.get("blocks")}
        if "simulation" in args:
            if self.simulations is None:
                raise ValueError("worker image does not support saved simulation projects")
            simulation["files"], identity["project"] = self.simulations.select(
                args["simulation"], args.get("revision"))
            identity["project"]["image"] = self.simulations.image
            rig = copy.copy(rig)
            rig.skills = copy.copy(rig.skills)
            rig.skills.image = self.simulations.image
        elif not self.simulate_enabled:
            raise ValueError("this task needs a named simulation project")
        result = check_program(rig, self.episode, self.home, self.streams, (rig_name, entry),
                               self.held, self.stopped, source, args.get("rows", MAX_ROWS),
                               simulation=simulation)
        return {**result, **identity}

    def _inspect(self, name):
        from .declarations import describe

        if name in self.saved:
            return describe(self._definition(name))
        if name in self.skills:
            entry = self.skills[name].entry
            return describe({"name": name, "source": entry.source, "read_only": True}, entry)
        if name in self.rig.skills.names():
            for source in self.rig.skills.files().values():
                if any(line.startswith(f"def {name}(") for line in source.splitlines()):
                    return describe({"name": name, "source": source, "read_only": True})
        raise ValueError(f"unknown skill {name!r}")

    def _endpoint(self, name):
        if name.startswith("skill:"):
            result = self._inspect(name[6:])
        elif name.startswith("bank:"):
            profile, _, skill = name[5:].partition("/")
            if not profile or not skill or not self.decisions.memories_enabled:
                raise ValueError("expected an available bank:profile/skill")
            result = self._tool("skill_bank", profile=profile, skill=skill, declaration_only=True)
        else:
            result = self._tool("docs", topic=name)
        if "declaration" not in result:
            raise ValueError(f"no declaration for {name!r}")
        return result

    def _tool(self, tool_name, **args):
        try:
            if self.designs is not None:
                if tool_name == "check_wiring":
                    from dfc_policy_client.declarations import check_edge

                    src, dst = (self._endpoint(args[k]) for k in ("producer", "consumer"))
                    check = check_edge(src["declaration"], args["output"], dst["declaration"], args["input"])
                    return {"ok": True, **check, "origins": [src["declaration_origin"], dst["declaration_origin"]],
                            "revisions": [src.get("revision"), dst.get("revision")]}
                if tool_name == "replay":
                    if not self.decisions.replay_enabled or self.stopped():
                        raise ValueError("Replay is unavailable for this offer.")
                    video = self._video()
                    if video is None:
                        raise ValueError("No active video index. Replay requires a local live MP4 recording.")
                    return video.read(self.report["attempts"], **args)
                if self.simulations and tool_name in ("list_simulations", "inspect_simulation",
                                                      "save_simulation", "develop_simulation", "simulation_job"):
                    return self.simulations.call(tool_name, self, **args)
                if tool_name == "simulate" and (self.simulate_enabled or self.simulations):
                    return self._simulate(**args)
                if tool_name == "docs" or (tool_name == "source" and self.source_enabled):
                    from .tool_docs import lookup, lookup_source

                    read = lookup_source if tool_name == "source" else lookup
                    return read(self.programs[0].skills.image, **args)
                if tool_name in ("recall", "experiments", "skill_bank"):
                    if self.stopped() or not self.decisions.indexed_memories:
                        raise ValueError("memory offer is no longer active")
                    if tool_name == "skill_bank":
                        if self.skill_bank is None:
                            raise ValueError("skill bank unavailable")
                        return {"ok": True, **self.skill_bank(**args)}
                    if tool_name == "experiments":
                        return {"ok": True, **self.designs.experiments(**args)}
                    return {"ok": True, "memories": self.designs.recall(**args)}
                if tool_name == "remember":
                    if self.stopped() or not self.decisions.memories_enabled:
                        raise ValueError("memory offer is no longer active")
                    note = self.designs.remember(**args, launch_id=self.decisions.launch_id)
                    return {"ok": True, **note}
                if tool_name == "design":
                    self.checked = None
                    if self.stopped():
                        raise ValueError("rollout stopped")
                    if args.get("name") in self.rig.skills.names():
                        raise ValueError("library skills are read-only, save a variant under a new name")
                    from .declarations import describe

                    record = describe(self.designs.save(**args))
                    record.pop("source", None)
                    name = record.pop("name")
                    self.saved[name] = {k: v for k, v in record.items() if not k.startswith("declaration")}
                    self._state("holding", self.report["rollout"]["reason"])
                    if self.scene is not None and self.programs:
                        self.scene_stale = True
                        return {"ok": True, "name": name, **record, "scene": _SCENE_NOTE}
                    return {"ok": True, "name": name, **record}
                if tool_name == "inspect" and "skill" in args:
                    result = self._inspect(args["skill"])
                    if args.get("declaration_only"):
                        result.pop("source", None)
                        result.pop("steps", None)
                    return {"ok": True, **result}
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
                self.workspace = Workspace(rig, self.episode, self.stopped,
                                           depth=entry.stream_names, home=self.home)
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
            self._drop_disconnected_steps()
            queued = self.policy is None and bool(self.remaining)
            if queued:
                skill, *rest = self.remaining
                peer = self.sequence_peer
                if self.scene_stale and self.report["attempts"][-1]["skill"] == SCENE_RESET:
                    self._state("holding", "Resetting the simulated scene")
                    try:
                        self.scene.reset(self.stopped)
                    except (OSError, RuntimeError) as exc:
                        self.remaining.clear()
                        self._refuse(f"Scene reset failed: {exc}")
                        continue
                    if self.stopped():
                        return
                    self.scene_stale = False
            else:
                choice = self.decisions.wait_for_skill(
                    self._offer, self.stopped, tool=self._tool if self.programs else None,
                    designs=self.designs is not None, source_enabled=self.source_enabled,
                    skill_bank=self.skill_bank is not None,
                    simulate_enabled=self.simulate_enabled,
                    simulation_library=self.simulations is not None)
                if self.stopped() or choice is None:
                    return
                peer = self.decisions.selected_peer
                if peer is None or self.decisions.ws is not peer:
                    continue
                if choice == "resume" and self.policy is not None:
                    self.report["attempts"][-1].pop("handoff_ns", None)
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
                if self.scene_stale:
                    source = _homing_program(self.home)
                    homing = Skill(Entry(SCENE_RESET, f"{SCENE_RESET}.py", source), {}, {},
                                   hashlib.sha256(source.encode()).hexdigest())
                    skill, rest = homing, [skill, *rest]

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
            "started_ns": time.monotonic_ns(),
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
        self._take_interrupt()  # a stop sent while nothing ran does not reach this skill
        self._state("running", "")
        self.robot = rig.robot(self.home, policy_streams=self.streams,
                               native_streams=None if self.remote else self.episode.streams)
        if self.remote:
            from .isolated import RemotePolicy

            self.policy = RemotePolicy(rig, self.robot, self.episode, self.source, self.filename,
                                       self.home, *self.remote, None, self.stopped,
                                       seed=self.held, continuous=True)
        else:
            self.robot.seed_target(**self.held)
            run = compile_program(self.source, self.filename, skills=rig.skills, robot=self.robot)
            self.policy = CodePolicy(run, self.robot, chunk_steps=1, name=skill.entry.name, continuous=True)
        self.first = True

    def _finish(self, outcome, error=None):
        record = self.report["attempts"][-1]
        record.update(outcome=outcome, ended=time.time(), ended_ns=time.monotonic_ns(),
                      end_row=self.report["rows"],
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

    def interrupt_skill(self, detail):
        """An expired or refused command invalidates the remaining generator and sequence."""
        self.remaining.clear()
        self._finish("error", detail)
        self._state("holding", detail)

    def _take_interrupt(self):
        take = getattr(self.decisions, "take_interrupt", None)
        return bool(take and take())

    def stop_skill(self, window, detail="Stopped by the operator"):
        """A person's Stop: end this skill and its sequence, and hold the confirmed command."""
        from dual_flexiv_control.policy.code import SkillError

        if window is not None:
            try:
                window.drain()
            except SkillError as exc:
                self.interrupt_skill(str(exc))
                return
            if self.stopped():
                return
        self.remaining.clear()
        self._finish("interrupted", detail)
        self._state("holding", detail)

    def step(self, observe, *, window=None):
        """Return a row for the host, or keep its complete command unchanged."""
        from dual_flexiv_control.policy.code import SkillError

        if self.policy is None or self.policy.handoff:
            self._select()
        if self.stopped() or self.policy is None:
            return None
        if self._take_interrupt():
            self.stop_skill(window)
            return None
        if window is not None:
            try:
                window.wait_for_room()
            except SkillError as exc:
                self.interrupt_skill(str(exc))
                return None
            if self.stopped():
                return None
        error = None
        try:
            observation = {} if self.remote else observe()
            row = self.policy.infer(observation)[0]
        except (SkillError, CameraPairUnavailable) as exc:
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
        # Handoff, success and recoverable exceptions must all see the
        # confirmed command, never a future row in the validation window.
        if window is not None:
            try:
                window.drain()
            except SkillError as exc:
                self.interrupt_skill(str(exc))
                return None
            if self.stopped():
                return None
        if not error and self.policy.handoff:
            self.report["attempts"][-1]["handoff_ns"] = time.monotonic_ns()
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
        self._state("holding", detail)
        return None

    def close(self):
        try:
            if self.report["attempts"] and "outcome" not in self.report["attempts"][-1]:
                self._finish("interrupted", self.report.get("error"))
        finally:
            if self.workspace is not None:
                self.workspace.close()
