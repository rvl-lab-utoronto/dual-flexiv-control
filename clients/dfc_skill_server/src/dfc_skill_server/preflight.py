"""Check a candidate against the current rollout without giving it live inputs."""

from __future__ import annotations

import io
import json
import time

import numpy as np

from dual_flexiv_control import sandbox

from . import model_rpc
from .designs import MAX_SOURCE_BYTES  # one bound for what the bank stores and what a rollout checks
from .execute import jsonable
from .frozen_sensors import save_sensors

MAX_REPORT_BYTES = 16 << 10
MAX_ROWS = 10_000
TIMEOUT_S = 30.0


def _freeze(rig, episode, depth, *, simulation=False):
    """Copy just the streams a live worker would receive. No callbacks or descriptors."""
    streams = episode.streams
    scene = "cam/static/depth" in depth.values() and "cam/static/left" in rig.cameras
    obs = rig.observation(streams, task=episode.instruction, depth=scene)
    if scene:
        shot = obs.pop("scene_depth")()
        if shot is not None:
            obs.update({"scene.left": shot.left, "scene.depth_m": shot.depth_m,
                        "scene.t_ns": shot.t_ns})

    # Aliases of a single stream must refer to the same sample, including its age.
    for name in dict.fromkeys(depth.values()):
        sample = streams.latest(name)
        if not sample.n:
            continue
        frame = sample.data[-1].reshape(streams.info(name).sample_shape)
        age = (time.monotonic_ns() - int(sample.t_ns[-1])) / 1e9
        for alias, stream in depth.items():
            if stream == name:
                obs[f"stream.{alias}"] = frame
                obs[f"stream_age_s.{alias}"] = age
    if simulation:
        for side in rig.sides:
            obs.pop(f"observation.wrench.{side}", None)
            obs.pop(f"observation.gripper_force.{side}", None)
    save_sensors(obs, streams, rig.sides, rig.cameras, depth, simulation=simulation)
    data = io.BytesIO()
    np.savez(data, **obs)
    return data.getvalue()


def prepare_inputs(rig, episode, home, isolated, held, stopped, source, rows, simulation):
    """Capture one reproducible input bundle for a trial or a coding job."""
    from .isolated import ProgramInputs, Snapshot

    preview = simulation is not None and source is None
    if not isolated or not isinstance(rig.skills, (ProgramInputs, Snapshot)):
        raise ValueError("program checks require an isolated worker")
    if not preview and (not isinstance(source, str) or not source.strip()
                        or len(source.encode()) > MAX_SOURCE_BYTES):
        raise ValueError(f"source must be a nonempty program of at most {MAX_SOURCE_BYTES >> 10} KiB")
    if type(rows) is not int or not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be an integer in 1..{MAX_ROWS}")
    if stopped():
        raise RuntimeError("preflight cancelled")
    rig_name, entry = isolated
    files = rig.skills.inputs()
    if rig.workspace_file and "workspace.json" not in files:
        raise ValueError("launch calibration missing from preflight inputs")
    job = {"rig": rig_name, "sides": rig.sides, "task": entry.task,
           "actions": rig.layout.action_names, "digest": rig.skills.digest(),
           "rate_hz": rig.rate_hz, "max_joint_vel": rig.max_joint_vel,
           "cameras": rig.cameras, "depth": entry.stream_names, "parameters": rig.parameters,
           "home": jsonable(home), "seed": jsonable(held), "rows": rows}
    if simulation is not None:
        job["simulation"] = simulation
    files["check.json"] = json.dumps(job, allow_nan=False).encode()
    if not preview:
        files["program.py"] = source.encode()
    files["observation.npz"] = _freeze(rig, episode, entry.stream_names, simulation=simulation is not None)
    if stopped():
        raise RuntimeError("preflight cancelled")
    return files


def run_frozen(image_id, files, *, deadline, stopped, query=None):
    """Run the sealed check only. Project workers never have a host RPC channel."""
    job = json.loads(files["check.json"])
    simulation, rows = job.get("simulation"), job["rows"]
    preview = "program.py" not in files
    project = simulation is not None and "files" in simulation
    report_limit = max_frame = MAX_REPORT_BYTES
    if simulation is not None:
        from .workspace import _MAX_JPEG, _result

        report_limit = 64 << 10
        max_frame = report_limit + _MAX_JPEG
    worker = sandbox.Worker(image_id, files, "check",
                            timeout_s=deadline - time.monotonic(), stopped=stopped)
    try:
        # Frozen q/dq or explicit numerical inputs only. No live readings,
        # robot methods, or perception requests are accepted on this channel.
        while True:
            report = worker.receive(deadline - time.monotonic(), max_frame=max_frame)
            if report.get("type") != "model":
                break
            if project:
                raise ValueError("simulation projects have no host model channel")
            model_rpc.respond(worker, query, report)
    finally:
        worker.close()
    if stopped():
        raise RuntimeError("preflight cancelled")
    if project and report.pop("project_version", None) != 1:
        raise ValueError("worker did not load the selected simulation project")
    if report.pop("continuous_version", None) != 2:
        raise ValueError("rebuild the worker image for continuous program checks")
    if type(report.get("ok")) is not bool or (not report["ok"] and not isinstance(report.get("error"), str)):
        raise ValueError("invalid preflight report")
    if simulation is not None:
        if not isinstance(report.get("simulation"), dict):
            raise ValueError("worker did not return a simulation")
        image = _result({"output": "", "image": report.pop("image")})["image"]
    if len(json.dumps(report, allow_nan=False)) > report_limit:
        raise ValueError(f"preflight report exceeds {report_limit // 1024} KiB")
    if report["ok"]:
        # A valid first command often just holds the current pose. Don't
        # present that as a check of the later plan or its live inputs.
        if type(report.get("rows")) is not int or not 0 <= report["rows"] <= rows:
            raise ValueError("invalid checked row count")
        if preview:
            scope = "scene"
        elif "handoff" in report:
            scope = "handoff"
        elif report["rows"] < rows:
            scope = "returned"
        else:
            scope = "first_target" if rows == 1 else "prefix"
        report["scope"] = scope
        report["note"] = "Frozen observation without perception services. Task feasibility is unverified."
        if scope == "first_target":
            report["note"] = "Only the first target was checked. " + report["note"]
    if simulation is not None:
        report["image"] = image
        report["note"] = ("Estimate only. Check the overlay for missed blocks, stacks and held objects. "
                          "Only pads, blocks and table interact. Images and depth are frozen, "
                          "force and torque readings are ideal estimates. Check dynamics for the model used. "
                          "Grasp and release are approximate. "
                          "No execution approval.")
    if project:
        report["note"] = ("Advisory result from untrusted simulator code on a frozen snapshot. "
                          "No execution approval.")
    return report


def check_program(rig, episode, home, streams, isolated, held, stopped, source: str | None,
                  rows: int, *, simulation=None) -> dict:
    """Use the pinned worker image and sources even when the catalogue runs natively.

    Like RemotePolicy, read from the episode's selected rings, independently of
    any native policy stream reader. Only immutable snapshots go to the worker.
    """
    from .timeouts import timeout_setting

    try:
        timeout = TIMEOUT_S if simulation is None else timeout_setting("DFC_CAP_STEP_TIMEOUT_S", 120.)
        deadline = time.monotonic() + timeout
        files = prepare_inputs(rig, episode, home, isolated, held, stopped, source, rows, simulation)
        project = simulation is not None and "files" in simulation
        query = None if project else model_rpc.host_query(episode.streams, rig.sides)
        return run_frozen(rig.skills.image, files, deadline=deadline, stopped=stopped, query=query)
    except Exception as exc:
        # Keep even an escaped non-ASCII error within the agent's response budget.
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1200]}
