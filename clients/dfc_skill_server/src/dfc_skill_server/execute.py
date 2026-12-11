"""Run a program two ways: offline against a frozen scene, and on the robot.

``preflight`` sends nothing anywhere. ``run_episode`` drives an eval run that a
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


def preflight(rig: Rig, source: str, filename: str, observation: dict, *, home: dict | None = None,
              max_seconds: float = 120.0, wall_timeout_s: float = 600.0,
              stop_after_rows: int | None = None) -> dict:
    """Run the program to completion without a robot.

    The arm is assumed to reach every target exactly and the camera frames stay
    as they were when the check started; perception tools are really called.
    An arm with a ``home`` pose starts there, as it will in a run; any other
    starts where the observation has it.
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

    try:
        run = compile_program(source, filename, skills=rig.skills)
    except CodePolicyError as exc:
        return fail("load", describe_error(exc, filename, source))
    robot = rig.robot(home)
    policy = CodePolicy(run, robot, chunk_steps=1, name=Path(filename).stem)
    observation = dict(observation)
    state = np.array(observation["observation.state"], dtype=np.float64)
    for side, q in (home or {}).items():
        if side in rig.q_slices:
            state[rig.q_slices[side]] = np.asarray(q, dtype=np.float64)
    observation["observation.state"] = state
    previous = {side: state[rig.q_slices[side]].copy() for side in rig.sides}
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
            report["rows"] += 1
            report["seconds"] = report["rows"] * dt
            where = f"row {report['rows']} ({report['seconds']:.2f} s)"
            for side, command in rig.layout.split(row).items():
                q = command[rig.layout.field(side)]
                lower, upper = limits[side]["lower"], limits[side]["upper"]
                outside = np.nonzero((q < lower - 1e-6) | (q > upper + 1e-6))[0]
                if outside.size:
                    j = int(outside[0])
                    return fail("limits", f"{where}: {side} joint {j + 1} target {q[j]:.4f} rad is "
                                          f"outside its limits [{lower[j]:.4f}, {upper[j]:.4f}]")
                speed = np.abs(q - previous[side]) / dt
                cap = np.minimum(limits[side]["velocity"], rig.max_joint_vel)
                j = int(np.argmax(speed - cap))
                report["peak_joint_speed"] = max(report["peak_joint_speed"], float(speed.max()))
                if speed[j] > cap[j] * 1.001 + 1e-9:
                    since = "the measured position" if report["rows"] == 1 else "the previous target"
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
                                          for side, command in rig.layout.split(row).items()}
            if stop_after_rows is not None and report["rows"] >= stop_after_rows:
                break
            observation["observation.state"] = rig.pack_q(previous)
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


def run_episode(episode, rig: Rig, source: str, filename: str, *, settle_s: float = 0.5,
                policy_streams=None, depth: bool = False, stop: threading.Event | None = None,
                on_progress=None, success=None) -> dict:
    """Drive one live eval run with the program and report what happened.

    Rows are produced and sent at ``rig.rate_hz``. A second thread keeps
    re-sending the last target while the program is busy (perception and
    planning take seconds), because the service ends a run that goes silent.
    The episode is finished here; whether the task succeeded is judged later,
    unless ``success(report) -> bool | None`` judges it now.

    ``policy_streams`` is what ``robot.stream()`` reads; ``depth`` hands the
    program the rig's stereo depth (see :meth:`Rig.observation`). Setting
    ``stop`` ends the program and the run (reported as cancelled).
    ``on_progress(report)`` is called whenever ``robot.results`` changes.
    """
    from dual_flexiv_control.policy.code import CodePolicy, compile_program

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

    policy = None
    cancel = stop
    stop = threading.Event()
    lock = threading.Lock()
    held: dict = {"q": None, "gripper": None, "gripper_force": None}
    sender_errors: list[str] = []

    def sender() -> None:
        rate = episode.rate(rig.rate_hz)
        try:
            while episode.active and not stop.is_set():
                with lock:
                    q = {side: value.copy() for side, value in held["q"].items()}
                    gripper = None if held["gripper"] is None else dict(held["gripper"])
                    force = None if held["gripper_force"] is None else dict(held["gripper_force"])
                for side in sides:
                    episode.q(side, max_age_s=0.2)  # never command on frozen telemetry
                if episode.rejected:
                    raise RuntimeError(f"the service rejected a target: "
                                       f"{episode.status.get('last_reject')}")
                if cancel is not None and cancel.is_set():
                    # End the run now, even while the program is busy in a long
                    # perception or planning call: the arm holds its last target.
                    episode.done(success=False, note="cancelled by the operator",
                                 error="the skill server was shut down during the run")
                    raise RuntimeError("cancelled by the operator")
                if force:  # only once the program set one: an older service has no such field
                    episode.command(q, gripper, gripper_force=force)
                else:
                    episode.command(q, gripper)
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
        robot = rig.robot(home, policy_streams=policy_streams)
        policy = CodePolicy(compile_program(source, filename, skills=rig.skills), robot, chunk_steps=1,
                            name=Path(filename).stem)
        held["q"] = {side: episode.wait_q(side) for side in sides}
        report["q_before"] = {side: q.tolist() for side, q in held["q"].items()}
        observation = rig.observation(episode.streams, task=episode.instruction, depth=depth)
        report["before"] = _images(observation)
        thread.start()
        rate = episode.rate(rig.rate_hz)
        gripper_sides = [side for side in sides if episode.has_gripper(side)]
        while episode.active and not stop.is_set():
            if cancel is not None and cancel.is_set():
                raise RuntimeError("cancelled by the operator")
            try:
                row = policy.infer(observation)[0]
            finally:
                results = jsonable(robot.results)
                changed = results != report["results"]
                report["results"] = results
                if changed and on_progress is not None:
                    on_progress(report)
            if policy.finished:
                report["finished"] = True
                break
            command = rig.layout.split(row)
            with lock:
                held["q"] = {side: command[side][rig.layout.field(side)] for side in sides}
                held["gripper"] = {side: command[side]["gripper"] for side in gripper_sides} or None
                held["gripper_force"] = {side: force for side, force in getattr(robot, "grip_force_limits", {}).items()
                                         if side in gripper_sides} or None
            report["rows"] += 1
            rate.sleep()
            observation = rig.observation(episode.streams, task=episode.instruction, depth=depth)
        if sender_errors:
            raise RuntimeError(sender_errors[0])
        if report["finished"]:
            time.sleep(settle_s)  # the sender is still holding the last target
            report["after"] = _images(rig.observation(episode.streams, task=episode.instruction))
        elif not episode.active:
            report["error"] = (f"the run ended before the program finished: "
                               f"{episode.end_reason} {episode.end_detail}".strip())
    except Exception as exc:
        report["error"] = sender_errors[0] if sender_errors else describe_error(exc, filename, source)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=2.0)
        if policy is not None:
            policy.close()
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
