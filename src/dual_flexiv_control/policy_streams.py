"""Streams that exist only because a policy asked for them.

The rig's own streams always run: arm proprioception, every camera view, the
FACTR leaders. They are produced by the persistent hardware nodes and are there
whether or not anything is running.

A policy can ask for more in its config::

    streams:
      static_depth:
        kind: stereo_depth
        camera: static
        ...

Each entry becomes one producer process that lives exactly as long as a run of
that policy. The session daemon starts them with the run and stops them when it
ends, so a model server is only loaded while a policy that needs it is running,
and the live viewer only shows such a stream during that run. Collection, skill
replay and idle viewing never start them.

Readers are ordinary: the stream is in the same registry as every other, so an
external streaming policy reads it by name, and a code policy reads it as
``robot.stream("<key>")``.

A rig can list the same kind of request under ``viewing_streams``. Those run
while the rig is idle in viewing, so the live viewer shows them, and stop when
any run starts. During a run a stream is there only if that run's policy asks
for it; when the run ends the viewing streams come back.
"""

from __future__ import annotations

import re
import time

import numpy as np

from .cameras import CAMERA_VIEWS
from .cameras import IR_VIEWS
from .cameras import STEREO_CALIBRATION
from .cameras import camera_stream_name
from .cameras import publishes_stereo_calibration
from .cameras import reshape_stream_frame
from .streams.registry import StreamRegistry
from .streams.stream import StreamReader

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


def validate_viewing_streams(config) -> None:
    """The same checks for the rig's ``viewing_streams``."""
    _validate(config, config.viewing_streams, "viewing_streams")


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
        if request.focal_length_px <= 0 and not (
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


def build_viewing_stream_nodes(config, run_id: str) -> list:
    """One producer per stream the rig shows while idle in viewing."""
    if not config.viewing_streams:
        return []
    validate_viewing_streams(config)
    from .interfaces.stereo_depth import StereoDepthInterface

    return [
        StereoDepthInterface(
            key, request, config.cameras[request.camera], config.runtime, run_id
        )
        for key, request in config.viewing_streams.items()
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
