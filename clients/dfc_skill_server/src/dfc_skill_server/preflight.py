"""Check a candidate against the current rollout without giving it live inputs."""

from __future__ import annotations

import io
import json
import time

import numpy as np

from dual_flexiv_control import sandbox

from .execute import jsonable

MAX_SOURCE_BYTES = 48 << 10
MAX_REPORT_BYTES = 16 << 10
MAX_ROWS = 10_000
TIMEOUT_S = 30.0


def _freeze(rig, episode, depth):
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
    data = io.BytesIO()
    np.savez(data, **obs)
    return data.getvalue()


def check_program(rig, episode, home, streams, isolated, held, stopped, source: str, rows: int) -> dict:
    """Use the pinned worker image and sources even when the catalogue runs natively.

    Like RemotePolicy, read from the episode's selected rings, independently of
    any native policy stream reader. Only immutable snapshots go to the worker.
    """
    from .isolated import ProgramInputs, Snapshot

    try:
        deadline = time.monotonic() + TIMEOUT_S
        if not isolated or not isinstance(rig.skills, (ProgramInputs, Snapshot)):
            raise ValueError("program checks require an isolated worker")
        if not isinstance(source, str) or not source.strip() or len(source.encode()) > MAX_SOURCE_BYTES:
            raise ValueError("source must be a nonempty program of at most 48 KiB")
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
        files["check.json"] = json.dumps(job, allow_nan=False).encode()
        files["program.py"] = source.encode()
        files["observation.npz"] = _freeze(rig, episode, entry.stream_names)
        if stopped():
            raise RuntimeError("preflight cancelled")
        worker = sandbox.Worker(rig.skills.image, files, "check",
                                timeout_s=deadline - time.monotonic(), stopped=stopped)
        try:
            report = worker.receive(deadline - time.monotonic(), max_frame=MAX_REPORT_BYTES)
        finally:
            worker.close()
        if stopped():
            raise RuntimeError("preflight cancelled")
        if report.pop("continuous_version", None) != 2:
            raise ValueError("rebuild the worker image for continuous program checks")
        if type(report.get("ok")) is not bool or (not report["ok"] and not isinstance(report.get("error"), str)):
            raise ValueError("invalid preflight report")
        if len(json.dumps(report, allow_nan=False)) > MAX_REPORT_BYTES:
            raise ValueError("preflight report exceeds 16 KiB")
        return report
    except Exception as exc:
        # Keep even an escaped non-ASCII error within the agent's response budget.
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1200]}
