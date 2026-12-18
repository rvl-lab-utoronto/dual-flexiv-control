"""Read-only numerical RPC to host-selected model and planner endpoints."""

from __future__ import annotations

from functools import partial
from queue import Empty, Queue
import threading
import time

import numpy as np

from dual_flexiv_control.sandbox import receive, send
from dual_flexiv_control.tools import GPU_CLIENTS, SAM3, transport

NAMES = ("sam3", "foundationstereo", "foundationstereo_fast")
# Bound GPU work to the largest camera on the rig, including portrait crops.
MAX_PIXELS = 1280 * 720
MAX_REQUEST = 2 * MAX_PIXELS * 3 + 8192


def _shape(height, width):
    if (type(height) is not int or type(width) is not int or min(height, width) < 1
            or max(height, width) > 1280 or height * width > MAX_PIXELS):
        raise ValueError("expected an image up to 1280x720 or 720x1280")
    return height, width, 3


def _infer(tools, request):
    """Validate the worker's message before selecting a fixed host callable."""
    name = request["name"]
    if request.keys() == {"type", "name", "data"} and request["type"] == "perception":
        if name not in ("sam3", *GPU_CLIENTS) or not isinstance(request["data"], bytes):
            raise ValueError("unknown numerical tool")
        arrays, options = transport.decode(request["data"])
        options.pop("version")
        if name in ("sam3", "molmo"):
            if set(arrays) - {"image"} or set(options) - {
                    "op", "prompt", "threshold", "point", "box", "tracker_id"}:
                raise ValueError("invalid image request")
            if "image" in arrays:
                a = arrays["image"]
                if a.ndim != 3 or a.shape != _shape(*a.shape[:2]) or a.dtype != np.uint8:
                    raise ValueError("invalid RGB frame")
            prompt = options.get("prompt")
            if prompt is not None and (not isinstance(prompt, str) or
                                       len(prompt.encode()) > (1024 if name == "sam3" else 4096)):
                raise ValueError("invalid prompt")
        elif set(options) - {"side", "op", "axis", "approach", "retract", "particles", "steps", "motion"}:
            raise ValueError("invalid planning request")
        endpoint = getattr(tools, name)._endpoint
        return {"data": transport.encode(endpoint.infer(arrays, **options), {})}
    if name not in NAMES:
        raise ValueError("unknown inspection tool")
    keys = {"type", "name", "height", "width"}
    keys |= {"image", "prompt", "threshold"} if name == "sam3" else {
        "left", "right", "focal_length_px", "baseline_m"}
    if request.keys() != keys or request["type"] != "perception":
        raise ValueError("invalid perception request")
    shape = _shape(request["height"], request["width"])

    def image(key):
        raw = request[key]
        if not isinstance(raw, bytes) or len(raw) != shape[0] * shape[1] * 3:
            raise ValueError("expected packed RGB bytes")
        return np.frombuffer(raw, np.uint8).reshape(shape)

    if name == "sam3":
        prompt = request["prompt"]
        if not isinstance(prompt, str) or len(prompt.encode()) > 1024:
            raise ValueError("expected a text prompt up to 1024 bytes")
        rgb = image("image")
        result = tools.sam3(rgb, prompt, threshold=request["threshold"])
    else:
        left, right = image("left"), image("right")
        result = getattr(tools, name)(left, right, focal_length_px=request["focal_length_px"],
                                      baseline_m=request["baseline_m"])
    return {"arrays": {key: None if a is None else (a.dtype.str, a.shape, a.tobytes())
                       for key, a in vars(result).items()}}


def respond(worker, tools, request, deadline):
    """Keep Stop responsive even when a model server stalls. Only the owner writes the socket."""
    if worker.stopped() or time.monotonic() >= deadline:
        raise TimeoutError("inspection cancelled or expired")
    replies = Queue(maxsize=1)

    def run():
        try:
            replies.put(_infer(tools, request))
        except Exception as exc:
            replies.put({"error": str(exc)[:1000]})

    threading.Thread(target=run, daemon=True).start()
    while not worker.stopped() and worker.process.poll() is None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("inspection perception deadline exceeded")
        try:
            reply = replies.get(timeout=min(0.05, remaining))
        except Empty:
            continue
        send(worker.sock, reply)
        return
    raise RuntimeError("workspace stopped during perception")


class InspectionTools:
    """CPU clients send numerical requests over the existing worker connection."""

    names = (*NAMES, *GPU_CLIENTS)

    def __init__(self, sock):
        self._sock = sock
        self._lock = threading.Lock()
        for name, cls in {"sam3": SAM3, **GPU_CLIENTS}.items():
            client = cls()
            client._endpoint.infer = partial(self._numerical, name)
            setattr(self, name, client)

    def _numerical(self, name, arrays, **options):
        data = transport.encode(arrays, options)
        if len(data) > MAX_REQUEST - 1024:
            raise ValueError("oversized numerical request")
        with self._lock:
            send(self._sock, dict(type="perception", name=name, data=data))
            reply = receive(self._sock)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return transport.decode(reply["data"])[0]

    def call(self, name, *args, **kwargs):
        """Invoke a named perception tool using the same signature as robot.tools."""
        if name not in self.names:
            raise ValueError(f"unknown perception tool {name!r}")
        return getattr(self, name)(*args, **kwargs)

    def _call(self, name, images, **options):
        from dual_flexiv_control.tools import StereoResult

        first = np.asarray(next(iter(images.values())))
        if first.ndim != 3:
            raise ValueError("expected H x W x 3 uint8 RGB, repeat grayscale along the channel axis")
        shape = _shape(*first.shape[:2])
        for key, value in images.items():
            a = np.asarray(value)
            if a.shape != shape or a.dtype != np.uint8:
                raise ValueError("expected matching H x W x 3 uint8 RGB images")
            options[key] = a.tobytes()
        with self._lock:
            send(self._sock, dict(type="perception", name=name, height=shape[0], width=shape[1], **options))
            reply = receive(self._sock)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return StereoResult(**{
            key: None if item is None else np.frombuffer(item[2], item[0]).reshape(item[1]).copy()
            for key, item in reply["arrays"].items()})

    def foundationstereo(self, left, right, *, focal_length_px=None, baseline_m=None):
        return self._stereo("foundationstereo", left, right, focal_length_px, baseline_m)

    def foundationstereo_fast(self, left, right, *, focal_length_px=None, baseline_m=None):
        return self._stereo("foundationstereo_fast", left, right, focal_length_px, baseline_m)

    def _stereo(self, name, left, right, focal, baseline):
        return self._call(name, {"left": left, "right": right},
                          focal_length_px=None if focal is None else float(focal),
                          baseline_m=None if baseline is None else float(baseline))
