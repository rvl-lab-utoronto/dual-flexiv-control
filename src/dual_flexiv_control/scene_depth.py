"""Scene geometry from the calibrated static stereo camera.

The static camera publishes two rectified RGB views and no depth. A calibration
file gives its intrinsics, baseline and the left eye's pose in one arm's base
frame. The rig config names it as the ``calibration_file`` of that camera's
entry under ``depth``; the session daemon's stereo depth producer for that
camera (:mod:`dual_flexiv_control.interfaces.stereo_depth`) reads its focal
length and baseline from it and publishes ``cam/<camera>/depth`` (float32
metres aligned to the left view, NaN where there is no match), stamped with
the time of the frames it was computed from.

Here: reading that file, the scene cloud the 3D viewer draws from the depth
(:func:`back_project`), and :func:`resting_depth_shot`, the frame a program's
``robot.scene_depth()`` gets.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .visualization import geometry

MAX_DEPTH_M = 3.0
MIN_DEPTH_M = 0.15
PIXEL_STRIDE = 3
_REQUIRED = ("side", "left_camera", "right_camera", "image_size", "K", "baseline_m", "T_base_camera")


@dataclass(frozen=True)
class SceneCloudCalibration:
    """Rectified stereo intrinsics and the left eye's pose in an arm base frame."""

    path: str
    side: str
    left_stream: str
    right_stream: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    rotation_world: np.ndarray  # (3, 3) camera optical frame -> viewer world
    translation_world: np.ndarray  # (3,)

    @property
    def stream_names(self) -> tuple[str, str]:
        return self.left_stream, self.right_stream

    @property
    def depth_stream(self) -> str:
        """``cam/<camera>/depth``: metric depth aligned to the left view."""
        return f"{self.left_stream.rsplit('/', 1)[0]}/depth"


def _stream_for(feature: str, cameras: dict) -> str:
    """``static_left`` -> ``cam/static/left``; ``wrist_right`` -> ``cam/wrist_right/color``."""
    for name, cam in cameras.items():
        views = [view for view in cam.views if view in ("left", "right", "color")]
        for view in views:
            if feature == (name if len(views) == 1 else f"{name}_{view}"):
                return f"cam/{name}/{view}"
    raise ValueError(f"calibrated camera {feature!r} is not an RGB view of this rig")


def load_calibration(path: str | os.PathLike, cameras: dict) -> SceneCloudCalibration:
    """Parse a calibration JSON; raise ``ValueError`` naming what is wrong with it."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    missing = [key for key in _REQUIRED if key not in data] if isinstance(data, dict) else list(_REQUIRED)
    if missing:
        raise ValueError(f"{path} lacks {', '.join(missing)}")
    side = str(data["side"])
    if side not in geometry.MOUNTS:
        raise ValueError(f"{path}: unknown arm side {side!r}")
    try:
        k = np.asarray(data["K"], dtype=float).reshape(3, 3)
        pose = np.asarray(data["T_base_camera"], dtype=float).reshape(4, 4)
        width, height = (int(v) for v in data["image_size"])
        baseline = float(data["baseline_m"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: malformed calibration values: {exc}") from exc
    if not (np.isfinite(k).all() and np.isfinite(pose).all() and baseline > 0 and k[0, 0] > 0 and k[1, 1] > 0):
        raise ValueError(f"{path}: calibration values must be finite and positive")
    mount = geometry.MOUNTS[side]
    mount_rot = np.asarray(mount["rot"], dtype=float)
    return SceneCloudCalibration(
        path=str(path), side=side,
        left_stream=_stream_for(str(data["left_camera"]), cameras),
        right_stream=_stream_for(str(data["right_camera"]), cameras),
        width=width, height=height,
        fx=float(k[0, 0]), fy=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]),
        baseline_m=baseline,
        rotation_world=mount_rot @ pose[:3, :3],
        translation_world=mount_rot @ pose[:3, 3] + np.asarray(mount["translation"], dtype=float),
    )


def calibration_path(cfg, runtime_dir: str) -> Path | None:
    """The configured calibration file (relative paths are under ``runtime_dir``)."""
    name = str(getattr(cfg, "calibration_file", "") or "").strip()
    if not name:
        return None
    path = Path(name).expanduser()
    return path if path.is_absolute() else Path(runtime_dir) / path


def scene_camera(depth: dict) -> str | None:
    """The camera under the rig's ``depth`` whose calibration is a file: the scene camera."""
    for camera, cfg in (depth or {}).items():
        if str(getattr(cfg, "calibration_file", "") or "").strip():
            return str(camera)
    return None


def scene_calibration_file(depth: dict, runtime_dir: str) -> Path | None:
    """The rig's calibration file (``depth`` is the rig config's mapping)."""
    camera = scene_camera(depth)
    return None if camera is None else calibration_path(depth[camera], runtime_dir)


def scene_calibration_path(config) -> Path | None:
    """The rig's calibration file: the workspace gate's scene and the viewer's cloud."""
    return scene_calibration_file(config.depth, config.runtime.runtime_dir)


def configured_calibration(depth: dict, runtime_dir: str, cameras: dict) -> tuple[SceneCloudCalibration | None, str]:
    """``(calibration or None, one line saying which file or why there is none)``.

    ``depth`` is the rig config's ``depth`` mapping.
    """
    camera = scene_camera(depth)
    if camera is None:
        return None, "no camera under the rig's `depth` has a `calibration_file`"
    path = calibration_path(depth[camera], runtime_dir)
    try:
        return load_calibration(path, cameras), f"calibration `{path}`"
    except ValueError as exc:
        return None, str(exc)


def stereo_numbers(path: str | os.PathLike) -> tuple[float, float, tuple[int, int] | None]:
    """``(focal length px, baseline m, (width, height) or None)`` of a calibration file.

    All a stereo depth producer needs from it; raises ``ValueError`` saying
    what is wrong.
    """
    try:
        data = json.loads(Path(path).read_text())
        k = np.asarray(data["K"], dtype=float).reshape(3, 3)
        baseline = float(data["baseline_m"])
        size = data.get("image_size")
        size = None if size is None else tuple(int(v) for v in size)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"cannot read the stereo calibration {path}: {exc}") from None
    focal = float(k[0, 0])
    if not (np.isfinite(focal) and np.isfinite(baseline) and focal > 0 and baseline > 0):
        raise ValueError(f"{path}: focal length and baseline must be finite and positive")
    return focal, baseline, size


def depth_from_disparity(calibration: SceneCloudCalibration, disparity: np.ndarray) -> np.ndarray:
    """Metric depth ``(H, W) float32``; NaN where the pair gives no usable match."""
    disparity = np.asarray(disparity, dtype=np.float32)
    columns = np.arange(disparity.shape[1], dtype=np.float32)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = calibration.fx * calibration.baseline_m / disparity
    valid = np.isfinite(depth) & (disparity > 0) & (columns - disparity >= 0)
    valid &= (depth >= MIN_DEPTH_M) & (depth <= MAX_DEPTH_M)
    return np.where(valid, depth, np.nan).astype(np.float32)


def back_project(
    calibration: SceneCloudCalibration, left: np.ndarray, depth: np.ndarray,
    *, stride: int = PIXEL_STRIDE,
) -> tuple[np.ndarray, np.ndarray]:
    """World-frame points ``(N, 3) float32`` and their colours ``(N, 3) uint8``."""
    depth = np.asarray(depth, dtype=np.float32)[::stride, ::stride]
    colors = np.asarray(left)[::stride, ::stride]
    vs, us = np.mgrid[0:calibration.height:stride, 0:calibration.width:stride]
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    camera = np.stack(
        ((us[valid] - calibration.cx) * z / calibration.fx,
         (vs[valid] - calibration.cy) * z / calibration.fy, z), axis=1,
    )
    points = camera @ calibration.rotation_world.T + calibration.translation_world
    return points.astype(np.float32), colors[valid].astype(np.uint8)


@dataclass(frozen=True)
class SceneDepthShot:
    """One published depth frame with the left image it was computed from."""

    left: np.ndarray       # (H, W, 3) uint8, the capture the depth belongs to
    depth_m: np.ndarray    # (H, W) float32 metric depth along the left camera's z
    valid: np.ndarray      # (H, W) bool
    t_ns: int              # capture time of both


def resting_depth_shot(
    streams,
    sides,
    *,
    camera: str = "static",
    max_age_s: float = 1.5,
    still_rad: float = 0.003,
) -> SceneDepthShot | None:
    """The newest ``cam/<camera>/depth`` frame, if it shows the scene as it is now.

    ``streams`` is a ``dfc_policy_client.Streams``. The depth producer runs a
    few hundred milliseconds behind the cameras, so a frame is only handed out
    when all of this holds, and ``None`` (use your own stereo call) otherwise:

    - the stream exists and its newest frame is younger than ``max_age_s``;
    - the left image with the *same* capture timestamp is still in its ring;
    - none of ``sides`` has moved more than ``still_rad`` on any joint since
      that capture, so the arm in the frame is the arm as it stands.
    """
    depth_name, left_name = f"cam/{camera}/depth", f"cam/{camera}/left"
    try:
        depth = streams.latest(depth_name)
        if not depth.n:
            return None
        t_ns = int(depth.t_ns[-1])
        if time.monotonic_ns() - t_ns > max_age_s * 1e9:
            return None
        for side in sides:
            name = f"{side}/q"
            q = streams.last(name, int(streams.info(name).capacity))
            if not q.n or int(q.t_ns[0]) > t_ns:
                return None  # joint history does not reach back to the capture
            since = q.data[q.t_ns >= t_ns]
            if since.size and float(np.max(np.abs(since - q.data[-1]))) > still_rad:
                return None
        left_info = streams.info(left_name)
        stamps = streams.timestamps(left_name, int(left_info.capacity))
        at = np.flatnonzero(stamps == t_ns)
        if not at.size:
            return None
        frames = streams.last(left_name, int(stamps.size - at[-1]))
        hit = np.flatnonzero(frames.t_ns == t_ns)
        if not hit.size:
            return None  # overwritten between the two reads
        left = frames.data[hit[-1]].reshape(left_info.sample_shape).copy()
        depth_m = depth.data[-1].reshape(streams.info(depth_name).sample_shape).astype(np.float32)
    except (KeyError, OSError, ValueError):
        return None  # no depth producer on this rig, or it is restarting
    valid = np.isfinite(depth_m) & (depth_m > 0)
    return SceneDepthShot(left=left, depth_m=depth_m, valid=valid, t_ns=t_ns)
