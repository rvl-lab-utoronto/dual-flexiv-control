"""Depth the rig makes, and streams that exist only because a policy asked for them.

The rig's own streams always run: arm proprioception, every camera view, the
FACTR leaders. They are produced by the persistent hardware nodes and are there
whether or not anything is running.

**Rig depth.** How a camera's metric depth is made is said once, in the rig
config under ``depth.<camera>`` (pair, model, server, calibration source), and
published as ``cam/<camera>/depth``. A policy only names the cameras whose
depth it reads (``policy.depth``; a skill lists ``<camera>/depth`` among its
views) with the rate it needs. The session daemon keeps one producer per
camera: all of them while idle, and during a run those marked ``during_runs``
plus those the run asks for, at the asked rate. A producer that is already
running is kept (its rate changed in place), never started twice.

**Policy streams.** A policy can still ask for its own producers in its
config::

    streams:
      static_depth:
        kind: stereo_depth
        camera: static
        ...

Each entry becomes one producer process that lives exactly as long as a run of
that policy (published as ``cam/<camera>/<view>``, ``depth_fs`` by default).
Collection, skill replay and idle viewing never start them.

Readers are ordinary: the stream is in the same registry as every other, so an
external streaming policy reads it by name, and a code policy reads it as
``robot.stream("<key>")``.
"""

from __future__ import annotations

import logging
import re
import time

import numpy as np

from .cameras import CAMERA_VIEWS
from .cameras import IR_VIEWS
from .cameras import STEREO_CALIBRATION
from .cameras import VIEW_DEPTH
from .cameras import camera_stream_name
from .cameras import publishes_stereo_calibration
from .cameras import reshape_stream_frame
from .streams.registry import StreamRegistry
from .streams.stream import StreamReader

log = logging.getLogger(__name__)

_KEY = re.compile(r"^[a-z][a-z0-9_]*$")
_VIEW = re.compile(r"^[a-z][a-z0-9_]*$")


class PolicyStreamError(RuntimeError):
    """A requested stream is unknown, not yet published, or stale."""


def policy_stream_name(request) -> str:
    """The registry name a request is published under."""
    return camera_stream_name(request.camera, request.view)


def policy_stream_names(policy) -> dict[str, str]:
    """``key -> stream name`` for every stream ``policy`` (a ``PolicyCfg``) asks for."""
    return {key: policy_stream_name(request) for key, request in policy.streams.items()}


def validate_policy_streams(config) -> None:
    """Refuse a request this rig cannot serve, with the reason.

    Called before any process is started, so a bad request stops the run at
    launch instead of leaving a policy waiting for a stream that never comes.
    """
    _validate(config, config.policy.streams, "policy.streams")


# -- the rig's depth ------------------------------------------------------------


def depth_stream_name(camera: str) -> str:
    """``cam/<camera>/depth``: where the rig publishes a camera's metric depth."""
    return camera_stream_name(camera, VIEW_DEPTH)


def depth_request(config, camera: str, rate_hz: float = 0.0):
    """The producer request for ``cam/<camera>/depth`` (a ``PolicyStreamCfg``).

    Raises ``ValueError`` saying why this rig cannot make it: no ``depth``
    entry, a view the camera does not publish, no calibration, no server.
    """
    where = f"depth.{camera}"
    depth = (config.depth or {}).get(camera)
    if depth is None:
        raise ValueError(
            f"this rig makes no depth for camera {camera!r}: it has no {where} "
            f"(cameras with depth: {sorted(config.depth or {})})"
        )
    cam = config.cameras.get(camera)
    if cam is None:
        raise ValueError(
            f"{where}: this rig has no camera {camera!r} (cameras: {sorted(config.cameras)})"
        )
    for view in (depth.left, depth.right):
        if view not in cam.views:
            raise ValueError(
                f"{where}: camera {camera!r} does not publish the {view!r} view "
                f"(it publishes {list(cam.views)})"
            )
    if VIEW_DEPTH in cam.views:
        raise ValueError(
            f"{where}: camera {camera!r} publishes its own depth view; drop "
            f"{VIEW_DEPTH!r} from its views or this entry"
        )
    request = depth.stream(camera, rate_hz)
    if request.calibration_file:
        from .scene_depth import calibration_path
        from .scene_depth import stereo_numbers

        path = calibration_path(request, config.runtime.runtime_dir)
        _focal, _baseline, size = stereo_numbers(path)
        if size is not None and tuple(size) != (int(cam.width), int(cam.height)):
            raise ValueError(
                f"{where}: {path} is calibrated for {size[0]}x{size[1]}, camera "
                f"{camera!r} publishes {cam.width}x{cam.height}"
            )
        request.calibration_file = str(path.absolute())
    elif not (publishes_stereo_calibration(cam) and (depth.left, depth.right) == IR_VIEWS):
        raise ValueError(
            f"{where}: set calibration_file; camera {camera!r} publishes no "
            f"calibration for the {depth.left}/{depth.right} pair"
        )
    if not config.runtime.sim and not str(request.url).strip():
        raise ValueError(f"{where}: url is empty; point it at the {request.model} dfc-tool-server")
    return request


def build_depth_node(config, camera: str, run_id: str, rate_hz: float = 0.0):
    """The producer of ``cam/<camera>/depth`` (raises ``ValueError`` like :func:`depth_request`)."""
    from .interfaces.stereo_depth import StereoDepthInterface

    request = depth_request(config, camera, rate_hz)
    return StereoDepthInterface(
        f"{camera}_depth", request, config.cameras[camera], config.runtime, run_id
    )


def idle_depth_rates(config) -> dict[str, float]:
    """``camera -> Hz`` of the depth the rig makes while idle: all of it, at its own rate."""
    rig = getattr(config, "depth", None) or {}
    return {str(camera): float(depth.rate_hz) for camera, depth in rig.items()}


def run_depth_rates(config) -> dict[str, float]:
    """``camera -> Hz`` of the depth a run of ``config`` needs.

    The rig's ``during_runs`` cameras at their rate, and in an eval the
    cameras its policy reads (``policy.depth``) at the rate it gives, never
    slower than the rig's own for a ``during_runs`` one. Raises ``ValueError``
    when the policy reads a camera the rig makes no depth for.
    """
    rig = getattr(config, "depth", None) or {}
    rates = {str(camera): float(depth.rate_hz) for camera, depth in rig.items()
             if depth.during_runs}
    if config.runtime.phase != "eval":
        return rates
    for camera, wanted in (config.policy.depth or {}).items():
        camera, wanted = str(camera), float(wanted or 0.0)
        if camera not in rig:
            raise ValueError(
                f"policy {config.policy.name or config.policy.kind!r} reads {camera}/depth, "
                f"but this rig makes no depth for camera {camera!r} "
                f"(cameras with depth: {sorted(rig)})"
            )
        if wanted < 0 or wanted != wanted:
            raise ValueError(f"policy.depth.{camera} must be a rate in Hz, or 0 for the rig's")
        rate = wanted or float(rig[camera].rate_hz)
        rates[camera] = max(rate, rates.get(camera, 0.0))
    return rates


def build_run_depth_nodes(config, run_id: str) -> list:
    """The depth producers of a one-shot run (``run_system``; the daemon keeps its own).

    A ``during_runs`` camera this rig cannot serve is left out with a warning,
    as the session daemon does; one the policy reads refuses the run.
    """
    wanted = (config.policy.depth or {}) if config.runtime.phase == "eval" else {}
    nodes = []
    for camera, rate in run_depth_rates(config).items():
        try:
            nodes.append(build_depth_node(config, camera, run_id, rate))
        except ValueError as exc:
            if camera in wanted:
                raise
            log.warning("no depth for camera %s: %s", camera, exc)
    return nodes


# -- streams a policy starts itself ---------------------------------------------


def _validate(config, streams, group: str) -> None:
    taken: dict[str, str] = {}
    for key, request in streams.items():
        where = f"{group}.{key}"
        if not _KEY.match(key):
            raise ValueError(f"{where}: stream keys are lowercase identifiers")
        cam = config.cameras.get(request.camera)
        if cam is None:
            raise ValueError(
                f"{where}: this rig has no camera {request.camera!r} "
                f"(cameras: {sorted(config.cameras)})"
            )
        for view in (request.left, request.right):
            if view not in cam.views:
                raise ValueError(
                    f"{where}: camera {request.camera!r} does not publish the "
                    f"{view!r} view (it publishes {list(cam.views)})"
                )
        if (
            not _VIEW.match(request.view)
            or request.view in CAMERA_VIEWS
            or request.view == STEREO_CALIBRATION
        ):
            raise ValueError(
                f"{where}: view {request.view!r} is not a free stream name on a camera"
            )
        name = policy_stream_name(request)
        if name in taken:
            raise ValueError(f"{where}: {name} is already published by {taken[name]}")
        taken[name] = where
        if request.focal_length_px <= 0 and not request.calibration_file and not (
            publishes_stereo_calibration(cam)
            and (request.left, request.right) == IR_VIEWS
        ):
            raise ValueError(
                f"{where}: set focal_length_px and baseline_m; camera "
                f"{request.camera!r} publishes no calibration for the "
                f"{request.left}/{request.right} pair"
            )
        if not config.runtime.sim and not str(request.url).strip():
            raise ValueError(
                f"{where}: url is empty; point it at the {request.model} "
                "dfc-tool-server"
            )


def build_policy_stream_nodes(config, run_id: str) -> list:
    """One producer per stream the selected policy asks for; eval runs only."""
    if config.runtime.phase != "eval" or not config.policy.streams:
        return []
    validate_policy_streams(config)
    from .interfaces.stereo_depth import StereoDepthInterface

    return [
        StereoDepthInterface(
            key, request, config.cameras[request.camera], config.runtime, run_id
        )
        for key, request in config.policy.streams.items()
    ]


class PolicyStreamReader:
    """Newest sample of each stream a policy asked for, by its config key."""

    def __init__(self, runtime_dir: str, run_id: str, names: dict[str, str]) -> None:
        self._registry = StreamRegistry(runtime_dir, run_id)
        self._names = dict(names)
        self._readers: dict[str, StreamReader] = {}

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self._names)

    def _latest(self, key: str):
        try:
            name = self._names[key]
        except KeyError:
            raise PolicyStreamError(
                f"stream {key!r} was not requested; this policy's streams: "
                f"{list(self._names)}"
            ) from None
        reader = self._readers.get(key)
        if reader is None:
            entry = self._registry.get(name)
            if entry is None:
                return None, None
            reader = self._readers[key] = StreamReader.attach(entry)
        sample = reader.latest()
        if sample.n == 0:
            return None, reader
        return sample, reader

    def age_s(self, key: str) -> float | None:
        """Seconds since the newest sample's source frame; None before the first."""
        sample, _ = self._latest(key)
        if sample is None:
            return None
        return (time.monotonic_ns() - sample.newest_t_ns) * 1e-9

    def read(self, key: str, max_age_s: float = 1.0) -> np.ndarray:
        """The newest sample in its published shape, or raise if none is fresh."""
        sample, reader = self._latest(key)
        if sample is None:
            raise PolicyStreamError(
                f"stream {key!r} ({self._names[key]}) has not published a sample yet"
            )
        age = (time.monotonic_ns() - sample.newest_t_ns) * 1e-9
        if age > max_age_s:
            # A restarted producer publishes a new segment under the same name;
            # look it up again next time instead of reading the old one forever.
            self._readers.pop(key).close()
            raise PolicyStreamError(
                f"stream {key!r} ({self._names[key]}) is stale: newest sample is "
                f"{age:.2f} s old (limit {max_age_s:.2f} s)"
            )
        return reshape_stream_frame(sample.newest, reader.entry).copy()

    def close(self) -> None:
        for reader in self._readers.values():
            reader.close()
        self._readers = {}
