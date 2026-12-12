"""The rig's calibration: one file, and what a skill gets from it.

The rig config names one calibration file (``depth.<camera>.calibration_file``,
``runtime/calibrations/static_stereo.json`` on the real rig). It is the only
place calibration lives: the cameras (static ``K``, ``T_base_camera``,
baseline; each wrist camera's ``T_flange_camera`` and intrinsics), the tool
(``T_flange_tcp``, gripper boxes and opening) and the measured scene (table,
the other arms). The workspace gate, the planner's scene, the depth producer,
the 3D viewer and every skill read that file.

A skill's own ``parameters_file`` holds task settings only. One that carries
any of :data:`CALIBRATION_KEYS` is refused, so a second copy of a calibration
value cannot exist to drift. At each launch the skill server reads the rig
file afresh and gives the skill ``compose(calibration, task)``; a rig file
with any fault refuses every run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .camera_geometry import CameraGeometryError, cameras_from

# What only the rig calibration file may hold.
CALIBRATION_KEYS = frozenset({
    "side", "K", "image_size", "baseline_m", "left_camera", "right_camera", "T_base_camera",
    "wrist_cameras", "T_flange_tcp", "tool_boxes", "gripper_max_open_m", "table", "other_arms",
    "calibration_sources",
})


class CalibrationError(ValueError):
    pass


def check(data: dict, where: str = "calibration") -> dict:
    """``data`` when it is a usable rig calibration; raises ``CalibrationError`` at the first fault."""
    if not isinstance(data, dict):
        raise CalibrationError(f"{where} is not a JSON object")
    for key in ("side", "K", "image_size", "T_base_camera", "T_flange_tcp"):
        if key not in data:
            raise CalibrationError(f"{where} has no {key!r}")
    try:
        cameras_from(data, where)
    except CameraGeometryError as exc:
        raise CalibrationError(str(exc)) from None
    try:
        tcp = np.asarray(data["T_flange_tcp"], dtype=float).reshape(4, 4)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{where} T_flange_tcp: {exc}") from None
    if not np.isfinite(tcp).all():
        raise CalibrationError(f"{where} T_flange_tcp has non-finite values")
    for key, kind in (("tool_boxes", list), ("other_arms", list), ("table", dict)):
        if key in data and not isinstance(data[key], kind):
            raise CalibrationError(f"{where} {key} is not a JSON {kind.__name__}")
    return data


def read(path: str | os.PathLike) -> dict:
    """The checked content of the rig calibration file at ``path``."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise CalibrationError(f"cannot read rig calibration {path}: {exc}") from None
    return check(data, str(path))


def compose(calibration: dict, task: dict, where: str = "parameters") -> dict:
    """A skill's parameters: the rig ``calibration`` plus its ``task`` settings.

    ``task`` may not hold a calibration key: the rig file is the one place for those.
    Other keys in it override the rig file's (old task settings kept there).
    """
    copied = sorted(CALIBRATION_KEYS & set(task))
    if copied:
        raise CalibrationError(f"{where} holds calibration ({', '.join(copied)}): calibration lives "
                               "only in the rig's calibration file; take these out")
    return {**calibration, **task}
