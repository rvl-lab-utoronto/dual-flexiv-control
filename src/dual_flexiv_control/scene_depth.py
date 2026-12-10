"""Scene geometry from the calibrated static stereo camera.

The static camera publishes two rectified RGB views and no depth. A calibration
file gives its intrinsics, baseline and the left eye's pose in one arm's base
frame; a stereo-matching tool server turns a pair into disparity.

:class:`SceneDepthProducer` is a hardware producer like the camera nodes: the
session daemon builds it from ``scene_depth`` in the rig config, supervises it,
and stops it with the session. It publishes metric depth aligned to the left
view as ``cam/<camera>/depth`` (float32 metres, NaN where there is no match),
stamped with the time of the frames it was computed from. Programs and the 3D
viewer read that one stream; :func:`back_project` turns a depth frame into
world-frame points.

It reads two camera streams and adds one. It never touches the arms or the
camera drivers, and its absence or failure never blocks a run.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request
from urllib.request import urlopen

import numpy as np

from .process import ProcessNode
from .streams import StreamReader
from .streams import StreamRegistry
from .streams import StreamSpec
from .streams import StreamWriter
from .visualization import geometry

log = logging.getLogger(__name__)

MAX_DEPTH_M = 3.0
MIN_DEPTH_M = 0.15
PIXEL_STRIDE = 3
_META_KEY = "__metadata__"  # dfc-tool-server wire format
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


def configured_calibration(cfg, runtime_dir: str, cameras: dict) -> tuple[SceneCloudCalibration | None, str]:
    """``(calibration or None, one line saying which file or why there is none)``."""
    if not getattr(cfg, "enabled", False):
        return None, "scene depth is off (`scene_depth.enabled`)"
    path = calibration_path(cfg, runtime_dir)
    if path is None:
        return None, "no `scene_depth.calibration_file` is set for this rig"
    try:
        return load_calibration(path, cameras), f"calibration `{path}`"
    except ValueError as exc:
        return None, str(exc)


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


def stereo_disparity(url: str, tool: str, left: np.ndarray, right: np.ndarray, timeout_s: float = 10.0,
                     busy_wait_s: float = 0.5) -> np.ndarray:
    """Ask a dfc-tool-server for the disparity of one rectified pair.

    The server serves one call at a time and answers 503 to one that overlaps
    another; other depth streams share it, so that answer is retried for up to
    ``busy_wait_s``.
    """
    buffer = BytesIO()
    np.savez_compressed(
        buffer, left=left, right=right,
        **{_META_KEY: np.asarray(json.dumps({"tool": tool, "version": 1}))},
    )
    request = Request(
        f"{url.rstrip('/')}/infer", data=buffer.getvalue(),
        headers={"Content-Type": "application/x-npz"}, method="POST",
    )
    give_up = time.monotonic() + busy_wait_s
    while True:
        try:
            with urlopen(request, timeout=timeout_s) as response:
                data = response.read()
            break
        except HTTPError as exc:
            if exc.code != 503 or time.monotonic() >= give_up:
                raise
            time.sleep(0.02)
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return np.asarray(archive["disparity"], dtype=np.float32)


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


def _pid_is_live(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SceneDepthProducer(ProcessNode):
    """Publish ``cam/<camera>/depth`` for this session's run.

    The calibration is read in the child process, so a missing or broken file
    is this node's problem alone: it logs why and waits, and never takes the
    session down. Camera nodes can be respawned under it; it re-attaches.
    """

    def __init__(self, cfg, cameras: dict, runtime_dir: str, run_id: str, *, disparity=stereo_disparity) -> None:
        self.name = "scene-depth"
        self.cfg = cfg
        self.cameras = cameras
        self.runtime_dir = os.path.abspath(runtime_dir)
        self.run_id = run_id
        self.rate_hz = float(cfg.rate_hz)
        self._disparity = disparity

    def depth_stream(self) -> str | None:
        """The stream this node publishes, when its calibration loads."""
        calibration, _note = configured_calibration(self.cfg, self.runtime_dir, self.cameras)
        return None if calibration is None else calibration.depth_stream

    def declare_streams(self) -> list[StreamSpec]:
        calibration, _note = configured_calibration(self.cfg, self.runtime_dir, self.cameras)
        return [] if calibration is None else [self.spec(calibration)]

    def spec(self, cal: SceneCloudCalibration) -> StreamSpec:
        return StreamSpec(
            name=cal.depth_stream, dim=cal.width * cal.height, capacity=4,
            dtype="float32", rate_hz=self.rate_hz, sample_shape=(cal.height, cal.width),
        )

    def run(self, stop_event) -> None:
        calibration, note = configured_calibration(self.cfg, self.runtime_dir, self.cameras)
        if calibration is None:
            log.warning("[%s] not publishing depth: %s", self.name, note)
            stop_event.wait()
            return
        log.info("[%s] using %s", self.name, note)
        registry = StreamRegistry(self.runtime_dir, self.run_id)
        while not stop_event.is_set():
            entries = registry.discover()
            pair = [entries.get(name) for name in calibration.stream_names]
            if not all(entry is not None and _pid_is_live(entry.pid) for entry in pair):
                stop_event.wait(1.0)  # camera not up (yet, or being respawned)
                continue
            try:
                self._serve(calibration, registry, pair, stop_event)
            except Exception:  # noqa: BLE001 - keep serving the session
                log.exception("[%s] lost the stereo streams; re-attaching", self.name)
                stop_event.wait(1.0)

    def _serve(self, cal: SceneCloudCalibration, registry: StreamRegistry, pair: list, stop_event) -> None:
        expected = (cal.height, cal.width, 3)
        for entry in pair:
            if tuple(entry.sample_shape) != expected or entry.dtype != "uint8":
                log.warning(
                    "[%s] %s is %s, calibration is %dx%d; not publishing depth",
                    self.name, entry.name, tuple(entry.sample_shape), cal.width, cal.height,
                )
                stop_event.wait(5.0)
                return
        readers = [StreamReader.attach(entry) for entry in pair]
        writer = StreamWriter.create(self.spec(cal), self.run_id, registry)
        log.info("[%s] publishing %s at %.1f Hz", self.name, cal.depth_stream, self.rate_hz)
        period, last_t_ns, failing = 1.0 / self.rate_hz, None, False
        try:
            while not stop_event.is_set():
                started = time.monotonic()
                if not all(_pid_is_live(entry.pid) for entry in pair):
                    return
                left, right = (reader.latest() for reader in readers)
                # One camera tick stamps both views; never pair frames across ticks.
                if (
                    left.n and right.n and left.newest_t_ns == right.newest_t_ns
                    and left.newest_t_ns != last_t_ns
                ):
                    last_t_ns = int(left.newest_t_ns)
                    try:
                        disparity = self._disparity(
                            str(self.cfg.stereo_url), str(self.cfg.stereo_tool),
                            np.asarray(left.newest).reshape(expected).copy(),
                            np.asarray(right.newest).reshape(expected).copy(),
                        )
                        if disparity.shape != expected[:2]:
                            raise ValueError("stereo server returned a disparity of another size")
                    except Exception as exc:  # noqa: BLE001 - server down: keep trying quietly
                        if not failing:
                            log.warning("[%s] stereo depth unavailable: %s", self.name, exc)
                        failing = True
                    else:
                        if failing:
                            log.info("[%s] stereo depth is back", self.name)
                        failing = False
                        writer.write(depth_from_disparity(cal, disparity).ravel(), last_t_ns)
                stop_event.wait(max(0.01, period - (time.monotonic() - started)))
        finally:
            for reader in readers:
                reader.close()
            try:
                writer.close()
                writer.unlink()
            finally:
                registry.remove(cal.depth_stream)
