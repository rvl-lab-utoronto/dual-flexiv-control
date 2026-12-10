"""Rig workspace geometry shared by the control gateway and the viewer."""
from __future__ import annotations

import json
import os

import numpy as np

from .tools.kinematics import KinematicsError, transform
from .visualization import geometry


def revision(stat: os.stat_result) -> tuple[int, ...]:
    """Identity of the loaded file, including replacements and in-place edits."""
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _box(spec, where: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        pose = np.asarray(spec["pose"], dtype=float)
        size = np.asarray(spec["size"], dtype=float).reshape(-1)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where} needs a 4x4 pose and a size") from exc
    if pose.shape != (4, 4) or size.shape != (3,):
        raise ValueError(f"{where} needs a 4x4 pose and three sizes")
    if not np.isfinite(pose).all() or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError(f"{where} has a non-finite pose or a non-positive size")
    try:
        return transform(pose, where), size
    except KinematicsError as exc:
        raise ValueError(str(exc)) from exc


def parse_boxes(calibration: dict) -> dict:
    """``{"side", "table", "obstacles", "tool_boxes"}`` with each kind a list of (pose, size)."""
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be an object")
    side = calibration.get("side")
    if side not in geometry.MOUNTS:
        raise ValueError(f"calibration side {side!r} is not one of {sorted(geometry.MOUNTS)}")
    out = {"side": side, "table": [], "obstacles": [], "tool_boxes": []}
    if calibration.get("table") is not None:
        out["table"].append(_box(calibration["table"], "table"))
    for kind in ("obstacles", "tool_boxes"):
        specs = calibration.get(kind, [])
        if not isinstance(specs, list):
            raise ValueError(f"{kind} must be a list of boxes")
        for index, spec in enumerate(specs):
            out[kind].append(_box(spec, f"{kind}[{index}]"))
    return out


def load_boxes(path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return parse_boxes(json.load(handle))
