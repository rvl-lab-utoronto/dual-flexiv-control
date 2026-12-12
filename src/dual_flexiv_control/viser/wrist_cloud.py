"""Draw a wrist camera's depth as a point cloud that rides on the arm.

Two kinds of wrist camera are drawn. One the rig makes stereo depth for
(``depth.<name>`` in the rig config) is drawn from ``cam/<name>/depth``,
coloured with the image of the pair's left view (the grey ``ir_left`` imager),
which that depth is aligned to. That stream exists while the rig is idle and
during runs that read it; otherwise there is no cloud. A camera with ``color``
and its own ``depth`` view is drawn from those.

The points stay in the camera's own frame. The cloud node sits under the
measured arm's mount frame, at the flange pose of the moment the depth frame
was captured (the arm's joint readings at the frame's time) times the camera's
pose on the flange. It is not hung on the live flange: the stereo depth comes
a few hundred milliseconds late, and a late frame drawn on where the flange is
now slides with the camera instead of staying on the scene. The camera's pose
on the flange (``T_flange_camera``) comes from the rig's calibration file::

    "wrist_cameras": {"wrist_right": {"T_flange_camera": [[...4x4...]], "hfov_deg": 87.0}}

Without an entry for a camera its cloud is not drawn: a guessed pose would put
the points in the wrong place and look like data. For the same reason a frame
whose capture time has no joint reading around it is not drawn.
"""

from __future__ import annotations


import numpy as np

from .. import camera_geometry
from ..visualization import geometry

KEY = "wrist_cameras"


def wrist_cameras(cameras, depth=None) -> dict[str, dict]:
    """``{name: {"side", "hfov_deg", "image", "depth", "stereo"}}`` for the wrist cameras that can be drawn.

    ``image`` and ``depth`` are the views the cloud is made from; ``depth`` is
    the rig config's ``depth`` mapping (``stereo``: the rig makes this depth).
    """
    depth = depth or {}
    out = {}
    for name, cam in cameras.items():
        placement = str(getattr(cam, "placement", ""))
        if not placement.startswith("wrist_"):
            continue
        side = placement.split("_", 1)[1]
        if side not in geometry.MOUNTS:
            continue
        stereo = name in depth
        if stereo:
            views = (str(depth[name].left), "depth")
        elif "color" in cam.views and "depth" in cam.views:
            views = ("color", "depth")
        else:
            continue
        out[name] = {"side": side, "hfov_deg": float(cam.hfov_deg),
                     "image": views[0], "depth": views[1], "stereo": stereo}
    return out


def stream_names(cameras: dict) -> list[str]:
    return [f"cam/{name}/{meta[key]}" for name, meta in cameras.items()
            for key in ("image", "depth")]


def back_project(color, depth, intrinsics, *, stride: int = 3, near_m: float = 0.05,
                 far_m: float = 1.5, principal_point=None) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame points (+z forward, +x right, +y down) and their colours.

    ``color`` is RGB ``(H, W, 3)`` or a grey image ``(H, W)``. ``intrinsics`` is
    the 3x3 K for this image, or a horizontal field of view in degrees (with
    ``principal_point``, the lens centre, else the image centre). The projection
    is ``camera_geometry.back_project``, the one every depth user shares.
    """
    color, depth = np.asarray(color), np.asarray(depth, dtype=np.float32)
    if color.ndim == 2:
        color = np.repeat(color[:, :, None], 3, axis=2)
    if color.ndim != 3 or color.shape[-1] != 3 or depth.ndim != 2 or color.shape[:2] != depth.shape:
        raise ValueError(f"incompatible RGB-D shapes {color.shape} and {depth.shape}")
    if np.ndim(intrinsics) == 0:
        K = camera_geometry.CameraModel(name="", side="", hfov_deg=float(intrinsics),
                                        principal_point=principal_point).intrinsics(depth.shape)
    else:
        K = np.asarray(intrinsics, dtype=float)
    points, (rows, cols) = camera_geometry.back_project(depth, K, stride=stride, near_m=near_m, far_m=far_m)
    return points.astype(np.float32), color[rows, cols].astype(np.uint8)


class WristClouds:
    """One point-cloud node per wrist camera, under its arm's mount frame."""

    def __init__(self, server, models: dict) -> None:
        self.server, self.models = server, models
        self._handles: dict[str, object] = {}

    def update(self, name: str, side: str, pose: np.ndarray, points, colors, q=None) -> None:
        """Draw ``points`` (camera frame) seen at joints ``q``; ``pose`` is ``T_flange_camera``."""
        if points is None or not len(points) or q is None:
            self.hide(name)
            return
        model = self.models[side]
        try:
            flange = geometry.chain_link_pose(model.chain, q, "flange")
        except KeyError:
            return
        camera = flange @ np.asarray(pose, dtype=float)
        position, wxyz = camera[:3, 3], geometry.wxyz_from_rot(camera[:3, :3])
        handle = self._handles.get(name)
        if handle is None:
            self._handles[name] = self.server.scene.add_point_cloud(
                f"{model.root}/wrist_cloud/{name}", points, colors, point_size=0.002,
                precision="float32", position=position, wxyz=wxyz,
            )
        else:
            handle.points, handle.colors = points, colors
            handle.position, handle.wxyz, handle.visible = position, wxyz, True

    def hide(self, name: str | None = None) -> None:
        for key, handle in self._handles.items():
            if name is None or key == name:
                handle.visible = False


def q_at(samples, t_ns: int, *, tolerance_ns: int = 50_000_000):
    """Joint positions at ``t_ns``, interpolated from ``samples`` (oldest -> newest), or None.

    None when ``t_ns`` is outside the samples by more than ``tolerance_ns``.
    """
    if samples is None or not samples.n:
        return None
    times = np.asarray(samples.t_ns, dtype=np.int64)
    data = np.asarray(samples.data, dtype=float)
    if t_ns < times[0] - tolerance_ns or t_ns > times[-1] + tolerance_ns:
        return None
    k = int(np.searchsorted(times, t_ns))
    if k <= 0:
        return data[0].copy()
    if k >= len(times):
        return data[-1].copy()
    t0, t1 = times[k - 1], times[k]
    if t1 - t0 > tolerance_ns:                      # a gap in the readings: no reading near t_ns
        nearest = k - 1 if t_ns - t0 <= t1 - t_ns else k
        return data[nearest].copy() if abs(int(times[nearest]) - t_ns) <= tolerance_ns else None
    w = (t_ns - t0) / (t1 - t0) if t1 > t0 else 0.0
    return (1 - w) * data[k - 1] + w * data[k]


