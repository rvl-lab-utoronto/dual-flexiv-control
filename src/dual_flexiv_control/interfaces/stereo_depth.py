"""Stereo depth as a stream: one camera's rectified pair in, metric depth out.

This producer owns no device. It reads two views of one camera from shared
memory, sends each new pair to a stereo model server (the same
``dfc-tool-server`` that ``robot.tools.foundationstereo_fast`` calls) and
publishes the depth image as ``cam/<camera>/<view>``. The session daemon runs
one per camera the rig makes depth for (``depth.<camera>``, published as
``cam/<camera>/depth``), and one per stream a policy asks for itself: see
:mod:`dual_flexiv_control.policy_streams`.

Its rate can be changed while it runs (``live_rate``, a shared value the daemon
sets), so a run that needs a faster depth keeps the producer that is running.

The depth is aligned to the left view and carries that frame's timestamp, not
the time the model finished, so a reader can tell how old the scene is.

A model server that is down or slow does not end the run. The stream simply
stops advancing, and a reader that insists on a fresh frame sees that it is
stale.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import numpy as np

from ..cameras import STEREO_CALIBRATION
from ..cameras import camera_stream_name
from ..cameras import reshape_stream_frame
from ..configs import CameraCfg
from ..configs import PolicyStreamCfg
from ..configs import RuntimeCfg
from ..process import StreamProducerNode
from ..streams.registry import AttachAborted
from ..streams.registry import StreamRegistry
from ..streams.spec import StreamSpec
from ..streams.stream import StreamReader
from ..tools.transport import ToolError

log = logging.getLogger(__name__)

#: How long to wait for the camera's own streams before giving up.
SOURCE_TIMEOUT_S = 30.0
#: With no new camera frame for this long, check whether the camera was restarted.
REATTACH_AFTER_S = 2.0
#: Seconds between repeats of the same "model call failed" warning.
_WARN_PERIOD_S = 5.0


def _sim_stereo(left, right, *, focal_length_px, baseline_m):
    """Stand-in for the model in sim: a flat surface one metre away."""
    return SimpleNamespace(depth_m=np.ones(left.shape[:2], dtype=np.float32))


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """The model takes RGB; an infrared view is one channel."""
    if image.ndim == 2:
        return np.repeat(image[:, :, None], 3, axis=2)
    return image


def depth_stream_spec(cam, request) -> StreamSpec:
    """``cam/<camera>/depth`` as the rig makes it: the one definition (also what the rig interface declares)."""
    shape = (int(cam.height), int(cam.width))
    return StreamSpec(
        name=camera_stream_name(request.camera, request.view),
        dim=shape[0] * shape[1],
        capacity=int(request.capacity),
        dtype="float32",
        rate_hz=min(float(request.rate_hz), float(cam.fps)),
        sample_shape=shape,
    )


class StereoDepthInterface(StreamProducerNode):
    """Publish ``cam/<camera>/<view>`` from a camera's rectified stereo pair."""

    def __init__(
        self,
        key: str,
        request: PolicyStreamCfg,
        cam: CameraCfg,
        runtime: RuntimeCfg,
        run_id: str,
    ) -> None:
        super().__init__(f"stream:{key}", runtime.runtime_dir, run_id, request.rate_hz)
        self.key = key
        self.request = request
        self.cam = cam
        self.sim = bool(runtime.sim)
        self.stream_name = camera_stream_name(request.camera, request.view)
        self._stop_event = None
        self._readers: dict[str, StreamReader] = {}
        self._stereo = None
        self._calibration: tuple[float, float] | None = None
        self._seen = -1
        self._t_ns = 0
        self._warned_at = 0.0
        self._failing = False
        self._fresh_at = time.monotonic()
        self._names: dict[str, str] = {}
        #: A ``multiprocessing.Value("d")`` the daemon sets to change the rate
        #: while the producer runs; None keeps ``request.rate_hz``.
        self.live_rate = None

    # -- producer contract ------------------------------------------------------

    def current_rate_hz(self) -> float:
        rate = getattr(self, "live_rate", None)
        if rate is None:
            return self.rate_hz
        value = float(rate.value)
        return value if value > 0 else self.rate_hz

    def declare_streams(self) -> list[StreamSpec]:
        return [depth_stream_spec(self.cam, self.request)]

    def run(self, stop_event) -> None:
        self._stop_event = stop_event
        try:
            super().run(stop_event)
        except AttachAborted:
            pass  # asked to stop while still waiting for the camera

    def open_source(self) -> None:
        request = self.request
        names = {
            "left": camera_stream_name(request.camera, request.left),
            "right": camera_stream_name(request.camera, request.right),
        }
        if request.focal_length_px > 0:
            self._calibration = (float(request.focal_length_px), float(request.baseline_m))
        elif getattr(request, "calibration_file", ""):
            from ..scene_depth import calibration_path
            from ..scene_depth import stereo_numbers

            path = calibration_path(request, self.runtime_dir)
            focal, baseline, _size = stereo_numbers(path)
            self._calibration = (focal, baseline)
            log.info("[%s] calibration from %s: focal %.2f px, baseline %.2f mm",
                     self.name, path, focal, baseline * 1e3)
        else:
            names["calibration"] = camera_stream_name(request.camera, STEREO_CALIBRATION)
        registry = StreamRegistry(self.runtime_dir, self.run_id)
        entries = registry.wait_for(
            list(names.values()), timeout_s=SOURCE_TIMEOUT_S, stop_event=self._stop_event
        )
        self._names = names
        for role, name in names.items():
            self._readers[role] = StreamReader.attach(entries[name])
        left, right = (self._readers[role].entry for role in ("left", "right"))
        declared = self.declare_streams()[0].sample_shape
        for entry in (left, right):
            shape = tuple(entry.sample_shape)
            if entry.dtype != "uint8" or shape[:2] != declared or shape[2:] not in ((), (3,)):
                raise ValueError(
                    f"[{self.name}] {entry.name} is {entry.dtype} {shape}; a stereo "
                    f"pair must be uint8 images of {declared[0]}x{declared[1]}"
                )
        if tuple(left.sample_shape) != tuple(right.sample_shape):
            raise ValueError(f"[{self.name}] {left.name} and {right.name} differ in shape")
        self._stereo = self._make_stereo()

    def _world_depth(self):
        """Depth rendered by the simulated table, when it owns this camera."""
        from pathlib import Path

        from ..real2sim import tower_world

        if tower_world.spec_path() is None:
            return None
        spec = tower_world.load_spec()
        if spec.get("camera") != self.request.camera:
            return None
        path = Path(spec["dir"]) / "depth.f32"

        def depth(left, right, *, focal_length_px, baseline_m):
            if not path.exists():
                return _sim_stereo(left, right, focal_length_px=focal_length_px, baseline_m=baseline_m)
            return SimpleNamespace(depth_m=np.array(np.load(path, mmap_mode="r"), dtype=np.float32))

        return depth

    def _make_stereo(self):
        if self.sim:
            return self._world_depth() or _sim_stereo
        from ..tools.perception import FastFoundationStereo
        from ..tools.perception import FoundationStereo

        model = {
            "foundationstereo_fast": FastFoundationStereo,
            "foundationstereo": FoundationStereo,
        }[self.request.model]
        tool = model(self.request.url, timeout_s=self.request.timeout_s)
        # The server serves one call at a time and turns away one that overlaps
        # another. Several depth streams share it, so wait for a turn (up to
        # two of this stream's periods) rather than lose the frame.
        tool._endpoint.busy_wait_s = min(1.0, 2.0 / float(self.request.rate_hz))
        return tool

    def poll(self) -> dict[str, np.ndarray] | None:
        pair = self._read_pair()
        if pair is None:
            if time.monotonic() - self._fresh_at > REATTACH_AFTER_S:
                self._follow_camera()
            return None
        self._fresh_at = time.monotonic()
        calibration = self._read_calibration()
        if calibration is None:
            return None
        left, right, t_ns = pair
        try:
            result = self._stereo(
                _as_rgb(left), _as_rgb(right),
                focal_length_px=calibration[0], baseline_m=calibration[1],
            )
        except ToolError as exc:
            self._report_failure(exc)
            return None
        if self._failing:
            self._failing = False
            log.info("[%s] stereo model is answering again", self.name)
        self._t_ns = t_ns
        depth = np.ascontiguousarray(result.depth_m, dtype=np.float32)
        low = float(getattr(self.request, "min_depth_m", 0.0) or 0.0)
        high = float(getattr(self.request, "max_depth_m", 0.0) or 0.0)
        if low or high:
            with np.errstate(invalid="ignore"):
                outside = (depth < low) | ((depth > high) if high else False)
            depth = np.where(outside, np.float32(np.nan), depth).astype(np.float32)
        return {self.stream_name: depth.reshape(-1)}

    def stamp_ns(self) -> int:
        return self._t_ns

    def _follow_camera(self) -> None:
        """Attach to the camera's streams again if it has been restarted.

        A restarted camera process publishes new streams under the same names;
        the readers held here would stay on the old, silent ones forever.
        """
        self._fresh_at = time.monotonic()
        registry = StreamRegistry(self.runtime_dir, self.run_id)
        entries = {role: registry.get(name) for role, name in self._names.items()}
        if any(entry is None for entry in entries.values()):
            return
        try:
            fresh = {role: StreamReader.attach(entry) for role, entry in entries.items()}
        except (OSError, ValueError):
            return  # caught mid-restart; try again later
        # The new streams may carry the old ones' names, so the names cannot
        # tell a restart from a pause: the frame count can.
        restarted = fresh["left"].write_count != self._readers["left"].write_count
        for reader in self._readers.values():
            reader.close()
        self._readers = fresh
        if restarted:
            self._seen = -1
            log.info("[%s] camera %s restarted; following its new streams",
                     self.name, self.request.camera)

    def close_source(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers = {}

    # -- inputs -----------------------------------------------------------------

    def _read_pair(self) -> tuple[np.ndarray, np.ndarray, int] | None:
        """The newest left/right frames of one camera tick, once per tick."""
        left_reader, right_reader = self._readers["left"], self._readers["right"]
        count = left_reader.write_count
        if count == self._seen:
            return None  # the camera has not produced a new frame
        # The camera stamps both views of a tick alike. Reading between its two
        # writes gives a mismatched pair, so look again.
        for _ in range(3):
            left, right = left_reader.latest(), right_reader.latest()
            if left.n == 0 or right.n == 0:
                return None
            if left.newest_t_ns == right.newest_t_ns:
                self._seen = count
                return (
                    reshape_stream_frame(left.newest, left_reader.entry),
                    reshape_stream_frame(right.newest, right_reader.entry),
                    int(left.newest_t_ns),
                )
        return None

    def _read_calibration(self) -> tuple[float, float] | None:
        if self._calibration is None:
            sample = self._readers["calibration"].latest()
            if sample.n == 0:
                return None
            focal, baseline = (float(v) for v in sample.newest)
            if not (np.isfinite(focal) and np.isfinite(baseline) and focal > 0 and baseline > 0):
                raise ValueError(
                    f"[{self.name}] camera {self.request.camera!r} publishes an "
                    f"unusable stereo calibration (focal {focal}, baseline {baseline})"
                )
            self._calibration = (focal, baseline)
            log.info(
                "[%s] calibration from the camera: focal %.2f px, baseline %.2f mm",
                self.name, focal, baseline * 1e3,
            )
        return self._calibration

    def _report_failure(self, exc: Exception) -> None:
        now = time.monotonic()
        if not self._failing or now - self._warned_at >= _WARN_PERIOD_S:
            log.warning("[%s] no depth this frame: %s", self.name, exc)
            self._warned_at = now
        self._failing = True
