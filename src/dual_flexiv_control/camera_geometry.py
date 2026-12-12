"""Where a camera's pixels are: the rig's camera models and the one back-projection of depth.

Every camera that has a pose in the rig calibration file (the file the rig
config names as ``depth.<camera>.calibration_file``, the same one the
workspace gate, the planner's scene and the stereo depth producer read) gets
a :class:`CameraModel` here:

* the fixed stereo camera from the file's top level (``K`` at ``image_size``,
  ``T_base_camera`` in ``side``'s arm base frame), named after its camera
  (``left_camera`` ``static_left`` -> ``static``);
* each ``wrist_cameras.<name>`` entry (``T_flange_camera`` on the flange of
  the arm ``<name>`` ends in, intrinsics as ``K`` + ``image_size`` or as
  ``hfov_deg`` + ``principal_point``).

Everything that turns depth into 3D points uses this module: the 3D viewer's
wrist clouds and scene cloud, and programs through ``robot.camera_model``.
A program's ``skills.pixels_to_base`` takes the dict ``CameraModel.view``
gives and does the same pinhole step (``tests/test_camera_geometry.py`` holds
the two to each other).

Depth here is metres along the camera's optical axis (+z forward, +x right,
+y down), aligned to the image the intrinsics describe.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class CameraGeometryError(ValueError):
    pass


def _matrix(value, shape, what):
    try:
        array = np.asarray(value, dtype=float).reshape(shape)
    except (TypeError, ValueError) as exc:
        raise CameraGeometryError(f"{what} is not a {shape} matrix: {exc}") from None
    if not np.isfinite(array).all():
        raise CameraGeometryError(f"{what} has non-finite values")
    return array


@dataclass(frozen=True)
class CameraModel:
    """One calibrated camera: intrinsics and where it is."""

    name: str
    side: str                                # the arm whose base frame poses are in
    K: np.ndarray | None = None              # 3x3 at image_size
    image_size: tuple[int, int] | None = None  # (width, height) K is for
    hfov_deg: float | None = None
    principal_point: tuple[float, float] | None = None
    T_base_camera: np.ndarray | None = None  # a fixed camera
    T_flange_camera: np.ndarray | None = None  # a camera on the arm's flange

    @property
    def on_arm(self) -> bool:
        return self.T_flange_camera is not None

    def intrinsics(self, shape) -> np.ndarray:
        """3x3 K for an image of ``shape`` ((height, width), or an image/depth array).

        A calibrated ``K`` is scaled to the image if its size differs from
        ``image_size``; without one, the focal length comes from ``hfov_deg``
        (square pixels) and the centre from ``principal_point`` (else the
        image centre).
        """
        shape = tuple(np.shape(shape)) if not isinstance(shape, tuple) else shape
        height, width = int(shape[0]), int(shape[1])
        if self.K is not None:
            K = np.array(self.K, dtype=float)
            if self.image_size is not None and tuple(self.image_size) != (width, height):
                sx, sy = width / self.image_size[0], height / self.image_size[1]
                K[0, :] *= sx
                K[1, :] *= sy
            return K
        if self.hfov_deg is None:
            raise CameraGeometryError(f"camera {self.name!r} has neither K nor hfov_deg")
        focal = (width / 2.0) / math.tan(math.radians(float(self.hfov_deg)) / 2.0)
        cx, cy = (width / 2.0, height / 2.0) if self.principal_point is None else self.principal_point
        return np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])

    def pose(self, flange: np.ndarray | None = None) -> np.ndarray:
        """``T_base_camera`` in ``side``'s base frame; a wrist camera needs the flange pose
        (base frame) at the moment the image was taken."""
        if not self.on_arm:
            return np.array(self.T_base_camera, dtype=float)
        if flange is None:
            raise CameraGeometryError(f"camera {self.name!r} rides on the {self.side} flange: "
                                      "give the flange pose at the frame's time")
        return np.asarray(flange, dtype=float) @ self.T_flange_camera

    def view(self, shape, flange: np.ndarray | None = None) -> dict:
        """``{"name", "side", "K", "image_size", "T_base_camera"}`` for an image of ``shape``:
        what ``skills.pixels_to_base`` and the skills' look functions take."""
        shape = tuple(np.shape(shape)) if not isinstance(shape, tuple) else shape
        return {"name": self.name, "side": self.side, "K": self.intrinsics(shape).tolist(),
                "image_size": [int(shape[1]), int(shape[0])],
                "T_base_camera": self.pose(flange).tolist()}


def cameras_from(data: dict, where: str = "calibration") -> dict[str, CameraModel]:
    """Every camera ``data`` (a calibration file's content, or a program's parameters) places."""
    if not isinstance(data, dict):
        raise CameraGeometryError(f"{where} is not a JSON object")
    out: dict[str, CameraModel] = {}
    if all(key in data for key in ("K", "T_base_camera", "side")):
        left = str(data.get("left_camera") or "static_left")
        name = left.rsplit("_", 1)[0] if left.endswith(("_left", "_right")) else left
        size = data.get("image_size")
        out[name] = CameraModel(
            name=name, side=str(data["side"]), K=_matrix(data["K"], (3, 3), f"{where} K"),
            image_size=None if size is None else (int(size[0]), int(size[1])),
            T_base_camera=_matrix(data["T_base_camera"], (4, 4), f"{where} T_base_camera"))
    wrist = data.get("wrist_cameras", {})
    if not isinstance(wrist, dict):
        raise CameraGeometryError(f"{where} wrist_cameras is not an object")
    for name, entry in wrist.items():          # any unusable entry makes the whole file unusable
        name, what = str(name), f"{where} wrist_cameras.{name}"
        if not name.startswith("wrist_") or not isinstance(entry, dict):
            raise CameraGeometryError(f"{what}: not a wrist_<side> camera entry")
        try:
            pose = _matrix(entry["T_flange_camera"], (4, 4), f"{what}.T_flange_camera")
            K = None if entry.get("K") is None else _matrix(entry["K"], (3, 3), f"{what}.K")
            size = entry.get("image_size")
            size = None if size is None else (int(size[0]), int(size[1]))
            hfov = None if entry.get("hfov_deg") is None else float(entry["hfov_deg"])
            centre = entry.get("principal_point")
            centre = None if centre is None else (float(centre[0]), float(centre[1]))
        except KeyError as exc:
            raise CameraGeometryError(f"{what}: missing {exc}") from None
        except (TypeError, ValueError, IndexError) as exc:
            raise CameraGeometryError(f"{what}: {exc}") from None
        if K is None and hfov is None:
            raise CameraGeometryError(f"{what}: needs K or hfov_deg")
        out[name] = CameraModel(name=name, side=name[len("wrist_"):], K=K, image_size=size,
                                hfov_deg=hfov, principal_point=centre, T_flange_camera=pose)
    return out


def load_cameras(path: str | os.PathLike) -> dict[str, CameraModel]:
    """The camera models of a rig calibration file; raises ``CameraGeometryError``."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        raise CameraGeometryError(f"cannot read {path}: {exc}") from None
    return cameras_from(data, str(path))


class RigCameras:
    """A calibration file's camera models, read again when the file changes."""

    def __init__(self, path: str | os.PathLike | None) -> None:
        self.path = None if path is None else str(path)
        self.models: dict[str, CameraModel] = {}
        self.error: str | None = None
        self._stamp = None

    def current(self) -> dict[str, CameraModel]:
        if self.path is None:
            return {}
        try:
            stat = os.stat(self.path)
            stamp = (stat.st_mtime_ns, stat.st_size)
        except OSError as exc:
            self.models, self.error, self._stamp = {}, str(exc), None
            return self.models
        if stamp != self._stamp:
            self._stamp = stamp
            try:
                self.models, self.error = load_cameras(self.path), None
            except CameraGeometryError as exc:
                self.models, self.error = {}, str(exc)
        return self.models


def back_project(depth, K, mask=None, *, stride: int = 1, near_m: float = 0.0,
                 far_m: float = math.inf):
    """Camera-frame points ``(N, 3)`` of the valid depth pixels, and their ``(rows, cols)``.

    A pixel counts where ``mask`` (default: all) is set, on the ``stride`` grid,
    and its depth is finite and in ``(near_m, far_m]``.
    """
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2:
        raise CameraGeometryError(f"depth must be (H, W), not {depth.shape}")
    keep = np.zeros(depth.shape, dtype=bool)
    keep[::stride, ::stride] = True
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != depth.shape:
            raise CameraGeometryError(f"mask {mask.shape} does not match depth {depth.shape}")
        keep &= mask
    with np.errstate(invalid="ignore"):
        keep &= np.isfinite(depth) & (depth > near_m) & (depth <= far_m)
    rows, cols = np.nonzero(keep)
    z = depth[rows, cols]
    K = np.asarray(K, dtype=float)
    x = (cols - K[0, 2] - K[0, 1] * (rows - K[1, 2]) / K[1, 1]) * z / K[0, 0]
    y = (rows - K[1, 2]) * z / K[1, 1]
    return np.stack((x, y, z), axis=1), (rows, cols)


def transform_points(T, points) -> np.ndarray:
    """``points`` ``(N, 3)`` moved by the 4x4 ``T``."""
    T = np.asarray(T, dtype=float)
    return np.asarray(points, dtype=float) @ T[:3, :3].T + T[:3, 3]
