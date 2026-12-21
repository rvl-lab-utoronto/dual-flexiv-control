"""Canonical ZED camera view definitions and config -> StreamSpec builder.

Cameras are stream producers exactly like the Flexiv arms — this module is the
camera analogue of :mod:`dual_flexiv_control.proprio`. Each camera runs one
process and publishes one shared-memory stream per *view*. A frame is stored
flattened: the ring buffer holds fixed-dimension vectors, so an ``H×W×C`` frame
travels as an ``(H*W*C,)`` vector. The producer publishes the logical H×W×C
sample shape in its stream manifest, allowing generic consumers such as dataset
writers to recover it without reading camera rig configuration.

Six canonical views, mapped onto the camera SDKs:

    view     SDK source                  dtype     frame shape  channels
    -------  --------------------------  --------  -----------  --------
    left     ``VIEW.LEFT``  (RGB)        uint8     ``(H,W,3)``  3
    right    ``VIEW.RIGHT`` (RGB)        uint8     ``(H,W,3)``  3
    depth    ``MEASURE.DEPTH`` (metres)  float32   ``(H,W)``    1
    color    RealSense color (RGB)       uint8     ``(H,W,3)``  3
    ir_left  RealSense infrared 1 (Y8)   uint8     ``(H,W)``    1
    ir_right RealSense infrared 2 (Y8)   uint8     ``(H,W)``    1

The infrared pair is rectified by the camera and exists for stereo matching; it
is never recorded. A camera that knows its stereo calibration also publishes it
as ``cam/<camera>/stereo`` (see :func:`stereo_calibration_spec`).

Stream names are ``"cam/<camera>/<view>"`` (e.g. ``"cam/wrist_left/left"``); the
``cam/`` namespace keeps them clear of the arm ``left``/``right`` and ``factr``
namespaces. The registry sanitises them to POSIX-shm tokens.
"""

from __future__ import annotations

import numpy as np

from .streams.spec import StreamSpec

#: Top-level namespace prefix for every camera stream.
CAMERA_NS = "cam"

VIEW_LEFT = "left"
VIEW_RIGHT = "right"
VIEW_COLOR = "color"
VIEW_DEPTH = "depth"
VIEW_IR_LEFT = "ir_left"
VIEW_IR_RIGHT = "ir_right"
#: Not a view: the camera's own stereo calibration, ``[focal_length_px, baseline_m]``.
STEREO_CALIBRATION = "stereo"

#: RGB stereo views (uint8, 3 channels).
RGB_VIEWS: tuple[str, ...] = (VIEW_LEFT, VIEW_RIGHT, VIEW_COLOR)
#: Stable ordering / canonical set of camera views.
#: Rectified infrared pair (uint8, 1 channel); matched, never recorded.
IR_VIEWS: tuple[str, ...] = (VIEW_IR_LEFT, VIEW_IR_RIGHT)
CAMERA_VIEWS: tuple[str, ...] = (
    VIEW_LEFT, VIEW_RIGHT, VIEW_COLOR, VIEW_DEPTH, VIEW_IR_LEFT, VIEW_IR_RIGHT,
)


def view_channels(view: str) -> int:
    """Channels for a canonical view: RGB -> 3, depth and infrared -> 1."""
    if view in RGB_VIEWS:
        return 3
    if view == VIEW_DEPTH or view in IR_VIEWS:
        return 1
    raise ValueError(f"unknown camera view {view!r}; expected one of {CAMERA_VIEWS}")


def view_dtype(view: str) -> str:
    """Element dtype for a canonical view: RGB/infrared ``uint8``, depth ``float32``."""
    if view in RGB_VIEWS or view in IR_VIEWS:
        return "uint8"
    if view == VIEW_DEPTH:
        return "float32"
    raise ValueError(f"unknown camera view {view!r}; expected one of {CAMERA_VIEWS}")


def view_shape(cam, view: str) -> tuple[int, ...]:
    """Unflattened frame shape: ``(H, W, 3)`` RGB, ``(H, W)`` depth or infrared."""
    if view == VIEW_DEPTH or view in IR_VIEWS:
        return (int(cam.height), int(cam.width))
    return (int(cam.height), int(cam.width), view_channels(view))


def camera_prefix(name: str) -> str:
    """Stream-name prefix for a camera, e.g. ``"cam/wrist_left"``."""
    return f"{CAMERA_NS}/{name}"


def camera_stream_name(name: str, view: str) -> str:
    """Full stream name for a camera's view, e.g. ``"cam/wrist_left/left"``."""
    return f"{camera_prefix(name)}/{view}"


def camera_streams_to_specs(name: str, cam) -> list[StreamSpec]:
    """Build :class:`StreamSpec` objects for one camera's declared views.

    ``name`` is the camera's key in the config (e.g. ``"wrist_left"``); ``cam`` is
    a ``CameraCfg``. Per-view ``dim`` is derived as ``H*W*channels`` so it is
    always consistent with ``width``/``height`` and never hand-computed; dtype
    comes from the view (RGB uint8 / depth float32) and ``rate_hz`` from ``fps``.
    Insertion order follows ``cam.views``.
    """
    specs: list[StreamSpec] = []
    for view in cam.views:
        shape = view_shape(cam, view)
        specs.append(
            StreamSpec(
                name=camera_stream_name(name, view),
                dim=int(np.prod(shape)),
                capacity=int(cam.capacity),
                dtype=view_dtype(view),
                rate_hz=cam.fps,
                sample_shape=shape,
            )
        )
    return specs


def publishes_stereo_calibration(cam) -> bool:
    """Whether this camera publishes ``cam/<camera>/stereo``.

    Only a RealSense publishing its infrared pair does: its SDK reports the
    pair's focal length and baseline at the streamed resolution.
    """
    return cam.backend.lower() == "realsense" and all(v in cam.views for v in IR_VIEWS)


def stereo_calibration_spec(name: str, cam) -> StreamSpec:
    """``cam/<camera>/stereo``: ``[focal_length_px, baseline_m]``, one per frame."""
    return StreamSpec(
        name=camera_stream_name(name, STEREO_CALIBRATION),
        dim=2,
        capacity=4,
        dtype="float64",
        rate_hz=cam.fps,
    )


def camera_specs(name: str, cam) -> list[StreamSpec]:
    """Every stream one camera publishes: its views, and its stereo calibration when it has one."""
    specs = camera_streams_to_specs(name, cam)
    if publishes_stereo_calibration(cam):
        specs.append(stereo_calibration_spec(name, cam))
    return specs


def camera_stream_names(cameras) -> list[str]:
    """Every camera stream name across a ``cameras`` mapping (name -> CameraCfg).

    Handy for a brain subscription, e.g. ``brain.subscribe`` (cameras are not in
    the proprio default subscription — see ``brain.default_stream_names``).
    """
    names: list[str] = []
    for name, cam in cameras.items():
        names.extend(camera_stream_name(name, v) for v in cam.views)
    return names


def reshape_frame(vec: np.ndarray, cam, view: str) -> np.ndarray:
    """Reshape a flattened stream sample back to its image shape.

    ``vec`` is a 1-D sample as returned by a reader (one row of ``Samples.data``,
    or ``Samples.newest``); the result is ``(H, W, 3)`` for an RGB view or
    ``(H, W)`` for depth.
    """
    return np.asarray(vec).reshape(view_shape(cam, view))


def reshape_stream_frame(vec: np.ndarray, metadata) -> np.ndarray:
    """Reshape a consumed sample using its producer-published stream metadata.

    Runtime consumers must use this helper instead of recomputing a shape from
    their local camera config.  ``reshape_frame`` remains the producer-side
    config helper used while constructing/testing a camera stream contract.
    """
    shape = tuple(int(x) for x in metadata.sample_shape)
    dim = int(metadata.dim)
    if not shape or any(x <= 0 for x in shape) or int(np.prod(shape)) != dim:
        raise ValueError(
            f"stream {metadata.name!r} has invalid sample shape {shape} for dim {dim}"
        )
    sample = np.asarray(vec)
    if sample.size != dim:
        raise ValueError(
            f"stream {metadata.name!r} sample has {sample.size} values; expected {dim}"
        )
    return sample.reshape(shape)
