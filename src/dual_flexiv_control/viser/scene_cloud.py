"""Scene geometry from the calibrated static stereo camera.

The static camera publishes two rectified RGB views and no depth. A calibration
file gives its intrinsics, baseline and the left eye's pose in one arm's base
frame; a stereo-matching tool server turns a pair into disparity.

:class:`SceneDepthProducer` is the stream: its own process, attached to the
live run, publishing metric depth aligned to the left view as
``cam/<camera>/depth`` (float32 metres, NaN where there is no match), stamped
with the time of the frames it was computed from. It runs whether or not
anyone is watching. The 3D viewer and anything else read that one stream;
:func:`back_project` turns a depth frame into world-frame points.

Nothing here feeds control. The producer never touches the arms or the camera
drivers: it only reads two camera streams and adds one.
"""

from __future__ import annotations

import atexit
import json
import logging
import multiprocessing as mp
import os
import threading
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.request import Request
from urllib.request import urlopen

import numpy as np

from ..process import ProcessNode
from ..process import run_node
from ..process import stop_on_parent_exit
from ..streams import StreamReader
from ..streams import StreamRegistry
from ..streams import StreamSpec
from ..streams import StreamWriter
from ..visualization import geometry

log = logging.getLogger(__name__)

DEFAULT_STEREO_URL = "http://127.0.0.1:28093"
DEFAULT_STEREO_TOOL = "foundationstereo_fast"
DEFAULT_RATE_HZ = 2.0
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


def find_calibration(runtime_dir: str, cameras: dict) -> tuple[SceneCloudCalibration | None, str]:
    """``(calibration or None, one line saying which file or why there is none)``.

    ``DFC_SCENE_CLOUD_CALIBRATION`` names the file; otherwise the newest usable
    JSON under ``<runtime_dir>/calibrations`` is taken.
    """
    explicit = os.environ.get("DFC_SCENE_CLOUD_CALIBRATION", "").strip()
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        folder = Path(runtime_dir) / "calibrations"
        candidates = sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            return None, f"no calibration file in `{folder}`"
    reasons = []
    for candidate in candidates:
        try:
            return load_calibration(candidate, cameras), f"calibration `{candidate}`"
        except ValueError as exc:
            reasons.append(str(exc))
    return None, reasons[0]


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


def stereo_disparity(url: str, tool: str, left: np.ndarray, right: np.ndarray, timeout_s: float = 10.0) -> np.ndarray:
    """Ask a dfc-tool-server for the disparity of one rectified pair."""
    buffer = BytesIO()
    np.savez_compressed(
        buffer, left=left, right=right,
        **{_META_KEY: np.asarray(json.dumps({"tool": tool, "version": 1}))},
    )
    request = Request(
        f"{url.rstrip('/')}/infer", data=buffer.getvalue(),
        headers={"Content-Type": "application/x-npz"}, method="POST",
    )
    with urlopen(request, timeout=timeout_s) as response:
        data = response.read()
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return np.asarray(archive["disparity"], dtype=np.float32)


def _pid_is_live(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class SceneDepthProducer(ProcessNode):
    """Publish ``cam/<camera>/depth`` for whichever run is live.

    The session daemon owns the camera streams and replaces its run when it
    restarts, so this producer follows the newest run whose stereo streams are
    alive, and steps aside when another process already publishes the depth.
    """

    def __init__(
        self, runtime_dir: str, calibration: SceneCloudCalibration, *,
        url: str | None = None, tool: str | None = None, rate_hz: float | None = None,
        disparity=stereo_disparity,
    ) -> None:
        self.name = "scene-depth"
        self.runtime_dir = os.path.abspath(runtime_dir)
        self.calibration = calibration
        self.url = url or os.environ.get("DFC_SCENE_CLOUD_STEREO_URL", DEFAULT_STEREO_URL)
        self.tool = tool or os.environ.get("DFC_SCENE_CLOUD_STEREO_TOOL", DEFAULT_STEREO_TOOL)
        self.rate_hz = float(rate_hz or os.environ.get("DFC_SCENE_CLOUD_HZ", DEFAULT_RATE_HZ))
        self._disparity = disparity

    def spec(self) -> StreamSpec:
        cal = self.calibration
        return StreamSpec(
            name=cal.depth_stream, dim=cal.width * cal.height, capacity=4,
            dtype="float32", rate_hz=self.rate_hz, sample_shape=(cal.height, cal.width),
        )

    def live_run(self) -> tuple[str, StreamRegistry, dict] | None:
        """The newest run whose stereo pair is published by a live process."""
        root = Path(self.runtime_dir)
        try:
            runs = sorted(
                (path for path in root.iterdir() if (path / "streams").is_dir()),
                key=lambda path: (path / "streams").stat().st_mtime_ns, reverse=True,
            )
        except OSError:
            return None
        for run in runs:
            registry = StreamRegistry(root, run.name)
            entries = registry.discover()
            pair = [entries.get(name) for name in self.calibration.stream_names]
            if all(entry is not None and _pid_is_live(entry.pid) for entry in pair):
                return run.name, registry, entries
        return None

    def run(self, stop_event) -> None:
        while not stop_event.is_set():
            found = self.live_run()
            if found is None:
                stop_event.wait(1.0)
                continue
            run_id, registry, entries = found
            other = entries.get(self.calibration.depth_stream)
            if other is not None and other.pid != os.getpid() and _pid_is_live(other.pid):
                stop_event.wait(2.0)  # someone else already publishes it
                continue
            try:
                self._serve(run_id, registry, entries, stop_event)
            except Exception:  # noqa: BLE001 - keep following the session
                log.exception("[%s] lost run %s; looking for the next", self.name, run_id)
                stop_event.wait(1.0)

    def _serve(self, run_id: str, registry: StreamRegistry, entries: dict, stop_event) -> None:
        cal = self.calibration
        expected = (cal.height, cal.width, 3)
        pair = [entries[name] for name in cal.stream_names]
        for entry in pair:
            if tuple(entry.sample_shape) != expected or entry.dtype != "uint8":
                log.warning(
                    "[%s] %s is %s, calibration is %dx%d; not publishing depth",
                    self.name, entry.name, tuple(entry.sample_shape), cal.width, cal.height,
                )
                stop_event.wait(5.0)
                return
        readers = [StreamReader.attach(entry) for entry in pair]
        writer = StreamWriter.create(self.spec(), run_id, registry)
        log.info("[%s] publishing %s for run %s at %.1f Hz", self.name, cal.depth_stream, run_id, self.rate_hz)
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
                            self.url, self.tool,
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


def _run_isolated(node: ProcessNode, stop_event) -> None:
    stop_on_parent_exit(stop_event)
    try:
        os.setsid()
    except (AttributeError, OSError):
        pass
    run_node(node, stop_event)


_LOCK = threading.Lock()
_PRODUCER: tuple | None = None  # (process, stop_event)


def start_producer(runtime_dir: str, calibration: SceneCloudCalibration, **kwargs) -> None:
    """Start (once) the isolated depth producer for ``runtime_dir``."""
    global _PRODUCER
    with _LOCK:
        if _PRODUCER is not None and _PRODUCER[0].is_alive():
            return
        ctx = mp.get_context("spawn")
        stop_event = ctx.Event()
        node = SceneDepthProducer(runtime_dir, calibration, **kwargs)
        process = ctx.Process(target=_run_isolated, args=(node, stop_event), name=node.name)
        process.daemon = True
        process.start()
        _PRODUCER = (process, stop_event)
        atexit.register(stop_producer)


def stop_producer() -> None:
    global _PRODUCER
    with _LOCK:
        if _PRODUCER is None:
            return
        process, stop_event = _PRODUCER
        _PRODUCER = None
    stop_event.set()
    process.join(timeout=5.0)
    if process.is_alive():
        process.terminate()
