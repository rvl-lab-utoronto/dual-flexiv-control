"""Run a program two ways: offline against a frozen scene, and on the robot.

``preflight`` never sends actions. ``run_episode`` drives an eval run that a
person has already started, through the streaming policy client.
"""

from __future__ import annotations

import threading
import time
import traceback
from pathlib import Path

import numpy as np

from .rig import Rig, camera_key


def jsonable(value):
    """``robot.results`` and friends, with NumPy values made plain."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def describe_error(exc: BaseException, filename: str, source: str) -> str:
    """The program's own exception and the program line it came from."""
    cause = exc.__cause__ or exc
    text = f"{type(cause).__name__}: {cause}"
    lineno = None
    if isinstance(cause, SyntaxError) and cause.filename == filename:
        lineno = cause.lineno
    else:
        frames = [f for f in traceback.extract_tb(cause.__traceback__) if f.filename == filename]
        if frames:
            lineno = frames[-1].lineno
    lines = source.splitlines()
    if lineno and 1 <= lineno <= len(lines):
        text += f" (program line {lineno}: {lines[lineno - 1].strip()})"
    return text


def _images(observation: dict) -> dict:
    prefix = "observation.images."
    return {key[len(prefix):]: value for key, value in observation.items() if key.startswith(prefix)}


def first_target_error(rig, held, robot, row):
    """Check the transition from a held command, both offline and in a rollout."""
    for side, command in rig.layout.split(row).items():
        q = command[rig.layout.field(side)]
        if np.max(np.abs(q - held["q"][side])) > rig.max_joint_vel / rig.rate_hz + 1e-8:
            return f"{side} first target jumps from held position"
        previous = (held["gripper"] or {}).get(side)
        if previous is not None and abs(command["gripper"] - previous) > 1e-6:
            return f"{side} first target changes the held gripper"
        if previous is not None and (held["gripper_force"] or {}).get(side) != (
                robot.grip_force_limits.get(side)):
            return f"{side} first target changes the held grip force"
    return None


class RowRefused(RuntimeError):
    """A simulation's stand-in for the control service refused a row, as its workspace gate would."""

    stage = "workspace_gate"


def preflight(rig: Rig, source: str, filename: str, observation: dict, *, home: dict | None = None,
              max_seconds: float = 120.0, wall_timeout_s: float = 600.0,
              stop_after_rows: int | None = None, policy_streams=None, held: dict | None = None,
              simulation=None, sensors=None, model_query=None) -> dict:
    """Run the program to completion without a robot.

    By default the arm reaches every target exactly. An offline simulation can
    instead advance the measured state and objects after every validated row.
    The camera frames stay as they were when the check started.
    An arm with a ``home`` pose starts there, as it will in a run; any other
    starts where the observation has it. For a continuous rollout, ``held``
    seeds the command independently of measured telemetry and configured home.
    Fails if the program does not load, raises, leaves the joint limits, moves a
    joint faster than the rig allows, or does not finish.

    With ``stop_after_rows`` the check passes once that many rows were checked
    (``report["first_target"]`` holds the first): a program that needs live
    contact or force to go on can still be checked up to its first move.
    """
    from dual_flexiv_control.policy.code import CodePolicy, CodePolicyError, compile_program

    report = {"ok": False, "stage": None, "error": None, "rows": 0, "seconds": 0.0,
              "peak_joint_speed": 0.0, "results": {}, "first_target": None}

    def fail(stage: str, error: str) -> dict:
        report.update(stage=stage, error=error)
        return report

    robot = rig.robot(home, policy_streams=policy_streams, sensors=sensors, model_query=model_query)
    try:
        run = compile_program(source, filename, skills=rig.skills, robot=robot)
    except CodePolicyError as exc:
        return fail("load", describe_error(exc, filename, source))
    if held is not None:
        robot.seed_target(**held)
    policy = CodePolicy(run, robot, chunk_steps=1, name=Path(filename).stem, continuous=held is not None)
    observation = dict(observation)
    state = np.array(observation["observation.state"], dtype=np.float64)
    if held is None:
        for side, q in (home or {}).items():
            if side in rig.q_slices:
                state[rig.q_slices[side]] = np.asarray(q, dtype=np.float64)
        previous = {side: state[rig.q_slices[side]].copy() for side in rig.sides}
    else:
        previous = {side: robot.target(side) for side in rig.sides}
    observation["observation.state"] = state
    limits = rig.joint_limits(robot)
    dt = 1.0 / rig.rate_hz
    max_rows = int(round(max_seconds * rig.rate_hz))
    started = time.monotonic()
    try:
        while True:
            try:
                row = policy.infer(observation)[0]
            except CodePolicyError as exc:
                return fail("run", describe_error(exc, filename, source))
            finally:
                report["results"] = jsonable(robot.results)
            if policy.finished:
                break
            if policy.handoff is not None:
                report["handoff"] = policy.handoff
                break
            if held is not None and not report["rows"]:
                error = first_target_error(rig, held, robot, row)
                if error:
                    return fail("first_target", error)
            report["rows"] += 1
            report["seconds"] = report["rows"] * dt
            where = f"row {report['rows']} ({report['seconds']:.2f} s)"
            commands = rig.layout.split(row)
            profiles = robot.controllers
            if profiles:
                report["controllers"] = profiles
                report["controller_rows"] = report.get("controller_rows", 0) + 1
                if simulation is not None:
                    report["controller_preview"] = (
                        "Validated controller requests. Physics preview models joint targets "
                        "only and cannot predict force control or gain changes."
                    )
            for side, command in commands.items():
                q = command[rig.layout.field(side)]
                lower, upper = limits[side]["lower"], limits[side]["upper"]
                # The control service compares targets strictly, even at a soft stop.
                outside = np.nonzero((q < lower) | (q > upper))[0]
                if outside.size:
                    j = int(outside[0])
                    return fail("limits", f"{where}: {side} joint {j + 1} target {q[j]:.9f} rad is "
                                          f"outside its limits [{lower[j]:.9f}, {upper[j]:.9f}]")
                speed = np.abs(q - previous[side]) / dt
                cap = np.minimum(limits[side]["velocity"], rig.max_joint_vel)
                j = int(np.argmax(speed - cap))
                report["peak_joint_speed"] = max(report["peak_joint_speed"], float(speed.max()))
                if speed[j] > cap[j] * 1.001 + 1e-9:
                    since = ("the measured position" if held is None and report["rows"] == 1
                             else "the previous target")
                    return fail("speed", f"{where}: {side} joint {j + 1} target is "
                                         f"{abs(q[j] - previous[side][j]):.4f} rad from {since}, "
                                         f"{speed[j]:.2f} rad/s at {rig.rate_hz:g} Hz; "
                                         f"the limit is {cap[j]:.2f} rad/s")
                if not 0.0 <= command["gripper"] <= 1.0:
                    return fail("limits", f"{where}: {side} gripper target {command['gripper']} "
                                          "is outside [0, 1]")
                previous[side] = q
            if report["rows"] == 1:
                report["first_target"] = {side: jsonable(command[rig.layout.field(side)])
                                          for side, command in commands.items()}
            if simulation is not None:
                try:
                    simulation.advance(commands, robot, observation)
                except RowRefused as exc:
                    # The arm holds the last accepted target, as on the rig.
                    return fail(exc.stage, f"{where}: {exc}")
            else:
                observation["observation.state"] = rig.pack_q(previous)
            if stop_after_rows is not None and report["rows"] >= stop_after_rows:
                break
            if report["rows"] >= max_rows:
                return fail("timeout", f"still commanding after {max_seconds:g} s of motion; "
                                       "a program must return when its task is done")
            if time.monotonic() - started > wall_timeout_s:
                return fail("timeout", f"the check itself took longer than {wall_timeout_s:g} s")
    finally:
        policy.close()
    report["ok"] = True
    return report


#: The longest error text sent to the service with ``done`` (its frame limit is 64 KiB).
ERROR_LIMIT = 4000

CONTROLLER_TIMEOUT_S = 4.0


def _settings(profiles):
    """Wrench changes are streamed. Mode, axis and gain changes require confirmation."""
    return {side: {key: value for key, value in profile.items() if key != "wrench"}
            for side, profile in profiles.items()}


def _await_control(episode, settings, stopped, deadline):
    """Wait for the arm owner's acknowledgement while the sender maintains zero wrench."""
    while not stopped():
        status = episode.status
        applied = status.get("controllers", {})
        if all(applied.get(side) == profile for side, profile in settings.items()):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"controller acknowledgement timed out for {sorted(settings)}")
        episode.wait_status(status, 0.01)


def run_episode(episode, rig: Rig, source: str = "", filename: str = "<rollout>", *, settle_s: float = 0.5,
                policy_streams=None, depth: bool = False, stop: threading.Event | None = None,
                on_progress=None, success=None, decisions=None, isolated=None, launch=None,
                skills=None, origin=None, programs=None, designs=None, task_arguments=None, skill_bank=None,
                on_first=None, scene=None) -> dict:
    """Drive one live eval run with the program and report what happened.

    Rows are dispatched at ``rig.rate_hz``. With ordered lookahead the generator
    can fill the negotiated window ahead of dispatch. A second thread keeps
    re-sending the last target while the program is busy (perception and
    planning take seconds), because the service ends a run that goes silent.
    With a catalogue of ``skills``, the host owns a continuous rollout, initially
    holding the measured origin. Standalone programs finish when they return.

    ``policy_streams`` is what ``robot.stream()`` reads; ``depth`` hands the
    program the rig's stereo depth (see :meth:`Rig.observation`). Setting
    ``stop`` ends the program and the run (reported as cancelled).
    ``on_progress(report)`` is called whenever ``robot.results`` changes.
    """
    from dual_flexiv_control.policy.code import CodePolicy, SkillError, compile_program, resting_controllers

    report = {"error": None, "finished": False, "rows": 0, "seconds": 0.0, "results": {},
              "dry_run": bool(episode.dry_run), "status": {}, "end_reason": None, "home": {},
              "q_before": {}, "q_after": {}, "before": {}, "after": {}}
    sides = list(rig.sides)
    missing = [side for side in sides if side not in episode.sides]
    if missing:  # arms the run drives but the program leaves out simply hold
        report["error"] = (f"the program drives {sides} but this run only lets a program "
                           f"command {episode.sides}")
        episode.done(success=False, note=report["error"][:500],
                     error=report["error"][:ERROR_LIMIT])
        report["end_reason"] = episode.end_reason
        return report

    policy = rollout = None
    cancel = stop
    stop = threading.Event()

    def stopped():
        return (stop.is_set() or not episode.active
                or (cancel is not None and cancel.is_set()))

    lock = threading.Lock()
    held: dict = {"q": None, "gripper": None, "gripper_force": None}
    sender_errors: list[str] = []
    window = None
    if skills is not None and getattr(episode, "info", {}).get("lookahead_steps"):
        from .window import CommandWindow

        window = CommandWindow(episode, held, stopped, report)
    # Without ordered dispatch the original sender still sets the cadence.
    published = threading.Event()
    generation = 0

    def publish(target, deadline=None):
        nonlocal generation
        if window is not None:
            window.submit(target, deadline=deadline)
            return
        with lock:
            generation += 1
            published.clear()
            held.update(target)
        report["rows"] += 1
        if skills is not None or target.get("controllers"):
            while not stopped() and not published.wait(0.01):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("controller transition timed out during publication")
        else:
            rate.sleep()

    def dispatch(target):
        profiles = target.get("controllers")
        if profiles:
            if getattr(episode, "info", {}).get("dynamic_control") != 1:
                raise RuntimeError("the eval service did not advertise dynamic control")
            desired = _settings(profiles)
            if desired != _settings(held.get("controllers", {})):
                # No preview may straddle a mode/gain change. A posted target
                # and a successful transition at the arm are separate events.
                deadline = time.monotonic() + CONTROLLER_TIMEOUT_S
                if window is not None:
                    window.drain(deadline=deadline)
                if stopped():
                    return
                zero = resting_controllers(profiles)
                publish(dict(target, controllers=zero), deadline)
                if window is not None:
                    window.drain(deadline=deadline)
                _await_control(episode, desired, stopped, deadline)
                if stopped() or zero == profiles:
                    return
        publish(target)

    def sender() -> None:
        rate = episode.rate(rig.rate_hz)
        try:
            while episode.active and not stop.is_set():
                if cancel is not None and cancel.is_set():
                    # End the run now, even while the program is busy in a long
                    # perception or planning call: the arm holds its last target.
                    episode.done(success=False, note="cancelled by the operator",
                                 error="the skill was cancelled during the run")
                    raise RuntimeError("cancelled by the operator")
                if window is not None:
                    window.idle()
                    rate.sleep()
                    continue
                with lock:
                    sending = generation
                    q = {side: value.copy() for side, value in held["q"].items()}
                    gripper = None if held["gripper"] is None else dict(held["gripper"])
                    force = None if held["gripper_force"] is None else dict(held["gripper_force"])
                    controllers = held.get("controllers")
                    if controllers:
                        # The next idle refresh must not extend contact while the
                        # generator is waiting, suspended, or has failed.
                        held["controllers"] = resting_controllers(controllers)
                for side in sides:
                    episode.q(side, max_age_s=0.2)  # never command on frozen telemetry
                if episode.rejected:
                    raise RuntimeError(f"the service rejected a target: "
                                       f"{episode.status.get('last_reject')}")
                if controllers:
                    episode.command(q, gripper, gripper_force=force, controllers=controllers)
                elif force:  # only once the program set one: an older service has no such field
                    episode.command(q, gripper, gripper_force=force)
                else:
                    episode.command(q, gripper)
                if skills is not None or controllers:
                    with lock:
                        if sending == generation:
                            published.set()
                rate.sleep()
        except Exception as exc:  # reported to the model; the run ends below
            sender_errors.append(f"{type(exc).__name__}: {exc}" if not str(exc).startswith("cancelled")
                                 else str(exc))
            stop.set()

    thread = threading.Thread(target=sender, name="dfc-agent-sender", daemon=True)
    started = time.monotonic()
    try:
        home = {}
        for side in sides:
            try:
                home[side] = episode.home(side)
            except KeyError:
                pass
        report["home"] = {side: jsonable(q) for side, q in home.items()}
        measured = {side: episode.wait_q(side) for side in sides}
        held["q"] = measured
        if origin is not None:
            held["q"] = {s: np.asarray(origin[s], dtype=float).copy() for s in sides}
            if any(q.shape != measured[s].shape or not np.isfinite(q).all()
                   for s, q in held["q"].items()):
                raise ValueError("invalid rollout origin")
        if skills is not None:
            thread.start()
        report["q_before"] = {side: q.tolist() for side, q in held["q"].items()}

        def observe():
            return rig.observation(episode.streams, task=episode.instruction, depth=depth)

        observation = observe()
        report["before"] = _images(observation)
        if on_first is not None:
            try:
                on_first(observation)  # the sim agent's copy of the starting scene
            except Exception:  # noqa: BLE001 - never a reason to stop a run
                pass

        def decide(decision):
            from .decisions import request_for

            choice = decisions.ask(request_for(decision), stopped)
            if not decision.notify and decisions.mode != "shadow":
                robot._observe(rig.observation(episode.streams, task=episode.instruction, depth=depth))
            return choice

        if skills is not None:
            from .rollout import Rollout

            rollout = Rollout(skills, decisions, rig, episode, home, policy_streams, isolated,
                              held, stopped, report, on_progress, programs=programs, designs=designs,
                              task_arguments=task_arguments, skill_bank=skill_bank, scene=scene)
        else:
            robot = rig.robot(home, policy_streams=policy_streams,
                              native_streams=None if isolated else episode.streams)
            if decisions:
                robot.agent.mode = decisions.mode
            if not isolated:
                policy = CodePolicy(compile_program(source, filename, skills=rig.skills, robot=robot), robot,
                                    chunk_steps=1, name=Path(filename).stem,
                                    **({"decide": decide} if decisions else {}))
            thread.start()
        if launch and decisions and decisions.mode in ("directed", "shadow"):
            # Even an unmodified skill can be selected as one complete operation.
            answer = decisions.ask({
                "question": "Execute the selected behaviour?",
                "context": {"task": episode.instruction, "skill": launch},
                "choices": [launch, "abort"], "images": {}, "timeout_s": 10,
                "default": launch if decisions.mode == "shadow" else "abort",
            }, stopped)
            if answer != launch:
                raise RuntimeError("agent declined or timed out before skill execution")
            if not isolated:
                observation = rig.observation(episode.streams, task=episode.instruction, depth=depth)
        if isolated and rollout is None:
            from .isolated import RemotePolicy

            policy = RemotePolicy(rig, robot, episode, source, filename, home, *isolated,
                                  decisions, stopped)
        rate = episode.rate(rig.rate_hz)
        gripper_sides = [side for side in sides if episode.has_gripper(side)]
        while episode.active and not stop.is_set():
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled by the operator")
            if rollout is not None:
                row = rollout.step(observe, window=window)
                if row is None:
                    continue
                robot = rollout.robot
            else:
                try:
                    row = policy.infer(observation)[0]
                finally:
                    results = jsonable(robot.results)
                    changed = results != report["results"]
                    report["results"] = results
                    if changed and on_progress is not None:
                        on_progress(report)
            if stopped():
                break
            if policy is not None and policy.finished:
                report["finished"] = True
                break
            command = rig.layout.split(row)
            grips = gripper_sides if rollout is None else (
                set(gripper_sides) & robot.commanded_grippers)
            target = {
                "q": {side: command[side][rig.layout.field(side)].copy() for side in sides},
                "gripper": {side: command[side]["gripper"] for side in grips} or None,
                "gripper_force": {side: force for side, force in getattr(robot, "grip_force_limits", {}).items()
                                  if side in grips} or None,
            }
            profiles = getattr(robot, "controllers", {})
            if profiles:
                target["controllers"] = profiles
            try:
                dispatch(target)
            except SkillError as exc:
                if rollout is None:
                    raise
                rollout.interrupt_skill(str(exc))
                continue
            if rollout is None and not isolated:
                observation = observe()
        if sender_errors:
            raise RuntimeError(sender_errors[0])
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled by operator or agent")
        if report["finished"]:
            time.sleep(settle_s)  # the sender is still holding the last target
            report["after"] = _images(rig.observation(episode.streams, task=episode.instruction))
        elif rollout is not None and episode.end_reason == "stopped":
            report["finished"] = True
        elif not episode.active:
            report["error"] = (f"the run ended before the program finished: "
                               f"{episode.end_reason} {episode.end_detail}".strip())
    except Exception as exc:
        report["error"] = sender_errors[0] if sender_errors else describe_error(exc, filename, source)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=2.0)
        if window is not None and not episode.active:
            try:
                window.finish()
            except (ValueError, TypeError, RuntimeError) as exc:
                report["finished"] = False
                report["error"] = report["error"] or f"invalid final command status: {exc}"
        if rollout is not None:
            rollout.close()
        if report["finished"] and (sender_errors or (cancel is not None and cancel.is_set())):
            report["finished"] = False
            report["error"] = sender_errors[0] if sender_errors else "cancelled during settle"
        if policy is not None:
            policy.close()
            if isolated and policy.latencies:
                report["target_ipc_ms"] = dict(zip(("median", "p99", "max"),
                                                   np.percentile(policy.latencies, [50, 99, 100]).tolist()))
        report["seconds"] = round(time.monotonic() - started, 2)
        if not report["after"]:
            try:  # still worth seeing where things were left
                report["after"] = {camera_key(name): frame
                                   for name, frame in rig.frames(episode.streams, max_age_s=2.0).items()}
            except Exception:
                pass
        for side in sides:
            try:  # where the arm actually is, whatever the program believes
                report["q_after"][side] = episode.q(side, max_age_s=2.0).tolist()
            except Exception:
                pass
        report["status"] = jsonable(dict(episode.status))
        if episode.active:
            judged = None if success is None else success(report)
            note = report["error"] or ("program finished; outcome judged afterwards" if judged is None
                                       else f"program finished; success={judged}")
            # An error goes to the service as one, so the run is reported as
            # failed there, not as a normal finish with success=false.
            episode.done(success=False if report["error"] else judged, note=note[:500],
                         error=report["error"][:ERROR_LIMIT] if report["error"] else None)
        report["end_reason"] = episode.end_reason
    return report
