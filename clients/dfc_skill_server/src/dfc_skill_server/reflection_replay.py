"""Build an offline preflight snapshot from a recorded continuous skill attempt."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np

from dual_flexiv_control import rig_calibration
from dual_flexiv_control.policy.code import SkillLibrary

from . import library
from .catalog import Entry, load_parameters
from .frozen_sensors import save_recorded_cameras
from .preflight import MAX_ROWS, MAX_SOURCE_BYTES
from .reflection_streams import EpisodeStreams
from .reflection_telemetry import _clock_offset
from .rig import camera_key
from .server import _default_calibration_file


def _snapshot(runtime, skills_dir, report):
    """Read source from Git without loading any historical program on the host."""
    commit, scope = report["commit"], report["memory_scope"]
    if not re.fullmatch("[0-9a-f]{40}", commit) or not re.fullmatch("[A-Za-z0-9_-]+", scope["rig"]):
        raise ValueError("Invalid skill commit or rig")
    repo = library.repo_root(skills_dir)
    profile = report["profile"]
    entry = Entry.profile(profile, "skills/profiles.json", library.profiles_at(repo, commit)[profile])
    if (scope["profile"] != profile or entry.task != report["task"] or scope["task"] != entry.task
            or (entry.sides and entry.sides != scope["sides"]) or sorted(entry.cameras) != scope["cameras"]):
        raise ValueError("Archived profile differs from launch scope")
    skills = SkillLibrary(repo / "skills", load=False)
    skills._files = library.files_at(repo, commit)
    if skills.digest() != report["library_sha"]:
        raise ValueError("Archived skill library digest mismatch")
    inputs = {path: text.encode() for path, text in skills.files().items()}

    # An arbitrary path from a historical report must never become a worker input.
    name = entry.parameters_file
    if name:
        folder = (runtime / "calibrations").resolve()
        path = Path(name).expanduser() if "/" in name or name.endswith(".json") else folder / f"{name}.parameters.json"
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Replay parameters must be in the runtime calibration directory")
        name = str(path.resolve())
    task, path = load_parameters(name, runtime)
    calibration_path = _default_calibration_file(scope["rig"], str(runtime))
    calibration = rig_calibration.read(calibration_path) if calibration_path else {}
    parameters = rig_calibration.compose(calibration, task, path or "parameters")
    if hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest() != report["parameters_sha256"]:
        raise ValueError("Calibration or task parameters changed since launch")
    if calibration:
        inputs["workspace.json"] = json.dumps(calibration, allow_nan=False).encode()
    return inputs, entry, parameters


def _program(folder, row):
    name = row.get("source_file") or ""
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.source\.py", name):
        raise ValueError("Attempt has no archived program")
    source = folder / name
    if (folder.is_symlink() or source.is_symlink() or not source.is_file()
            or not 0 < source.stat().st_size <= MAX_SOURCE_BYTES):
        raise ValueError("Invalid archived program")
    program = source.read_bytes()
    if hashlib.sha256(program).hexdigest() != row.get("program_sha256"):
        raise ValueError("Archived program digest mismatch")
    return program


def _held(report, number):
    """Use the actual handoff target, which can differ from measured joints."""
    for decision in reversed(report["decisions"]):
        context = decision.get("context") or {}
        if (decision.get("status") == "accepted" and context.get("attempt") == number - 1
                and context.get("target")):
            return context["target"]
    if number == 1:
        return {"q": report["q_before"], "gripper": None, "gripper_force": None}
    raise ValueError("No recorded handoff target for this attempt")


def _observation(streams, report, episode, row, entry, seed):
    stamp = row.get("started_ns")
    if stamp is None:
        # Older reports recorded only wall time. Anchor it to this recording.
        manifest = streams.root / "full_rate_proprio" / f"episode_{streams.index:06d}" / "manifest.json"
        start = json.loads(manifest.read_text())["episode_start_monotonic_ns"]
        offset = _clock_offset(episode, report, start)
        if offset is None:
            raise ValueError("No verified clock alignment for this attempt")
        stamp = round(row["started"] * 1e9) - offset
    sides = report["memory_scope"]["sides"]
    frame = streams.sample_at(stamp, ["observation.state", *(f"viz.{s}.gripper" for s in sides),
                                      "viz_meta.cam.static.left.timestamp_ns"])
    if not 0 <= stamp - frame["viz.tick_timestamp_ns"] <= 2e9 / streams.fps:
        raise ValueError("No aligned frame at the start of the attempt")
    features = json.loads((streams.root / "meta/info.json").read_text())["features"]
    names = features["observation.state"]["names"]
    state, actions = [], []
    obs = {"task": episode.get("task", {}).get("instruction") or entry.task or ""}
    for side in sides:
        dof = len(seed["q"][side])
        state.extend(frame["observation.state"][names.index(f"{side}.q.{i}")] for i in range(dof))
        actions.extend([*(f"{side}.q_d.{i}" for i in range(dof)), f"{side}.gripper"])
        grip = frame.get(f"viz.{side}.gripper")
        if grip and grip[0] is not None and math.isfinite(grip[0]):
            obs[f"observation.gripper.{side}"] = grip[0]
    obs["observation.state"] = np.asarray(state, dtype=float)
    if not state or not np.isfinite(obs["observation.state"]).all():
        raise ValueError("Invalid joint observation at start of attempt")
    tick, index = frame["viz.tick_timestamp_ns"], frame["frame_index"]
    captures = {}
    for stream in entry.images:
        key = camera_key(stream)
        name = "observation.images." + key
        # A single RGB view (e.g. wrist_right/color) has no view suffix on disk.
        single = "observation.images." + stream.split("/")[1]
        column = single if single in features and name not in features else name
        obs[name] = streams.rgb(column, index)
        captured = frame.get("viz_meta.cam.static.left.timestamp_ns") if stream == "cam/static/left" else None
        captures[stream] = (obs[name], captured or tick)
    for side in sides:
        column = f"observation.images.wrist_{side}"
        stream = f"cam/wrist_{side}/color"
        if stream not in captures and column in features:
            captures[stream] = (streams.rgb(column, index), tick)
    recorded = streams.catalog()["depth_mm"] if entry.stream_names else {}
    for alias, stream in entry.stream_names.items():
        if stream not in recorded:
            continue
        if stream not in captures:
            mm, captured = streams.depth_mm(stream, index, tick=tick)
            depth = mm.astype(np.float32) / 1000
            depth[mm == 0] = np.nan
            captures[stream] = (depth, captured)
        depth, captured = captures[stream]
        obs[f"stream.{alias}"] = depth
        obs[f"stream_age_s.{alias}"] = (stamp - captured) / 1e9
        if (stream == "cam/static/depth" and "cam/static/left" in captures
                and captured == frame.get("viz_meta.cam.static.left.timestamp_ns")):
            obs.update({"scene.left": captures["cam/static/left"][0], "scene.depth_m": depth,
                        "scene.t_ns": captured})
    if captures:
        save_recorded_cameras(obs, captures, sides, stamp, index)
    # Never substitute a live sensor, synthesize depth or replay measured forces
    # as simulated contacts.
    buffer = io.BytesIO()
    np.savez(buffer, **obs)
    return buffer.getvalue(), actions


def frozen_trial(runtime: Path, skills_dir: Path, report: dict, streams: EpisodeStreams,
                 attempt: int) -> tuple[dict[str, bytes], str, set[str]]:
    """Return worker inputs, immutable image ID and reserved skills for a 1-based attempt."""
    launch, image = report["launch_id"], report.get("agent_image") or ""
    if not re.fullmatch("[0-9a-f]{32}", launch) or streams.launch != launch:
        raise ValueError("Recording does not match the launch")
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("No pinned agent image for this launch")
    if type(attempt) is not int or not 1 <= attempt <= len(report["attempts"]):
        raise ValueError("Invalid attempt number")
    episode = json.loads((streams.root / "meta/dfc.json").read_text())["episodes"][str(streams.index)]
    server = episode["policy"]["server"]
    for key in ("launch_id", "profile", "commit", "library_sha", "parameters_sha256"):
        if server["skill"].get(key) != report[key]:
            raise ValueError("Episode and skill report disagree")
    row = report["attempts"][attempt - 1]
    inputs, entry, parameters = _snapshot(runtime, skills_dir, report)
    # Built-in skills use the Git library and have no independent program.
    if row.get("program_sha256") or row.get("source_file") or row.get("design_revision"):
        inputs["program.py"] = _program(runtime / "skill_runs" / launch, row)
    seed = _held(report, attempt)
    inputs["observation.npz"], actions = _observation(streams, report, episode, row, entry, seed)
    period = ((server.get("stream") or {}).get("lookahead") or {}).get("period_ms")
    # The recording frame rate is unrelated to command cadence. Older reports
    # omit the latter and the preflight speed cap, so use the server defaults.
    rate_hz = 1000 / period if period else 100.
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("Invalid recorded command period")
    scope = report["memory_scope"]
    job = {"rig": scope["rig"], "sides": scope["sides"], "task": entry.task,
           "actions": actions, "digest": report["library_sha"], "cameras": entry.images,
           "depth": entry.stream_names, "parameters": parameters, "home": report["home"],
           "seed": seed, "rows": MAX_ROWS, "simulation": {"blocks": None},
           "rate_hz": rate_hz, "max_joint_vel": 1.}
    inputs["check.json"] = json.dumps(job, allow_nan=False).encode()
    reserved = set(report["rollout"]["skills"]) - set(report.get("designs", {}))
    return inputs, image, reserved
