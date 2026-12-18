"""Local, read-only RDK model computations for one connected seven-axis arm.

The arm process owns the model for exactly one connection. During joint control
the C++ process owns the connection instead, and evaluates the same operations
on a private socketpair. Neither backend exposes a Robot or calls its methods.
"""

from __future__ import annotations

import math
import re
import socket
import sys
import threading
import time

import numpy as np

_SHAPES = {"g": (7,), "c": (7,), "M": (7, 7), "C": (7, 7),
           "J": (6, 7), "dJ": (6, 7), "T": (4, 4)}
_LINK_FIELDS = ("J", "dJ", "T")
_LINK = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_TIMEOUT_S = 0.4


def validate_request(request: dict) -> None:
    """Validate the entire JSON request before touching a model or socket."""
    if not isinstance(request, dict):
        raise ValueError("expected a Flexiv model request")
    if request == {"op": "link_names"}:
        return
    if (request.get("op") != "evaluate"
            or set(request) != {"op", "q", "dq", "link", "fields"}):
        raise ValueError("invalid Flexiv model operation or arguments")
    fields = request["fields"]
    if (not isinstance(fields, list) or not 1 <= len(fields) <= len(_SHAPES)
            or any(not isinstance(f, str) or f not in _SHAPES for f in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("expected distinct Flexiv model fields from g, c, M, C, J, dJ, T")
    if not isinstance(request["link"], str) or not _LINK.fullmatch(request["link"]):
        raise ValueError("invalid Flexiv model link")
    for key in ("q", "dq"):
        values = request[key]
        if (not isinstance(values, list) or len(values) != 7
                or any(type(x) not in (int, float) or abs(x) > sys.float_info.max
                       or not math.isfinite(x) for x in values)):
            raise ValueError(f"expected seven finite numbers for {key}")


def _links(names):
    if (not isinstance(names, list) or not 1 <= len(names) <= 64
            or any(not isinstance(n, str) or not _LINK.fullmatch(n) for n in names)):
        raise RuntimeError("invalid Flexiv model link names")
    return names


def _result(field, value):
    a = np.asarray(value)
    if (a.shape != _SHAPES[field] or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()):
        raise RuntimeError(f"invalid Flexiv model result for {field}")
    return a.tolist()


class FlexivModels:
    """Use a private RDK model, creating it lazily unless already loaded."""

    def __init__(self, robot, *, model=None):
        self._robot = robot
        self._lock = threading.Lock()
        self._model = model
        self._error = None

    def _get_model(self):
        if self._robot is None:
            raise RuntimeError("Flexiv model unavailable without a connected robot")
        if self._error:
            raise RuntimeError(self._error)
        if self._model is None:
            try:
                import flexivrdk

                self._model = flexivrdk.Model(self._robot)
            except Exception as exc:
                self._error = f"Flexiv model unavailable: {exc}"
                raise RuntimeError(self._error) from exc
        return self._model

    def query(self, request: dict) -> dict:
        validate_request(request)
        # Update mutates only this local model. Keep the entire prediction atomic.
        with self._lock:
            model = self._get_model()
            if request["op"] == "link_names":
                return {"link_names": _links(model.link_names())}
            fields, link = request["fields"], request["link"]
            if any(f in _LINK_FIELDS for f in fields) and link not in _links(model.link_names()):
                raise ValueError(f"unknown Flexiv model link {link!r}")
            model.Update(request["q"], request["dq"])
            results = {}
            for field in fields:
                if field == "T":
                    try:
                        value = model.T(link)
                    except TypeError as exc:
                        raise RuntimeError("Flexiv model T unavailable in this Python RDK binding") from exc
                elif field == "J":
                    value = model.J(link)
                elif field == "dJ":
                    value = model.dJ(link)
                elif field == "g":
                    value = model.g()
                elif field == "c":
                    value = model.c()
                elif field == "M":
                    value = model.M()
                elif field == "C":
                    value = model.C()
                else:
                    raise ValueError("unknown Flexiv model field")
                results[field] = _result(field, value)
            return results


class NativeModels:
    """Bounded adapter for the native RDK owner's private SOCK_SEQPACKET channel.

    Each ASCII packet starts with a request number. A late response from a
    previous request (including controller startup) cannot answer a newer one.
    """

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._lock = threading.Lock()
        self._seq = 0

    def query(self, request: dict) -> dict:
        validate_request(request)
        deadline = time.monotonic() + _TIMEOUT_S
        if not self._lock.acquire(timeout=_TIMEOUT_S):
            raise TimeoutError("native Flexiv model busy")
        try:
            self._seq += 1
            packet = [str(self._seq), request["op"]]
            if request["op"] == "evaluate":
                packet.append(request["link"])
                packet.extend(str(float(x)) for x in request["q"] + request["dq"])
                packet.extend(request["fields"])
            raw = " ".join(packet).encode("ascii")
            self._timeout(deadline)
            if self._sock.send(raw) != len(raw):
                raise ConnectionError("short native Flexiv model request")
            while True:
                self._timeout(deadline)
                raw = self._sock.recv(16385)
                if not raw or len(raw) > 16384:
                    raise ConnectionError("invalid or missing native Flexiv model response")
                seq, status, data = raw.decode("utf-8", errors="replace").split(" ", 2)
                if seq == packet[0]:
                    break
        finally:
            self._lock.release()
        if status != "OK":
            raise RuntimeError(f"native Flexiv model: {data[:512]}")
        if request["op"] == "link_names":
            return {"link_names": _links(data.split())}
        # Matrices arrive in request order, flattened row-major in the native worker.
        flat = np.asarray(data.split(), dtype=float)
        if flat.size != sum(math.prod(_SHAPES[f]) for f in request["fields"]):
            raise RuntimeError("invalid native Flexiv model response size")
        result = {}
        for field in request["fields"]:
            size = math.prod(_SHAPES[field])
            result[field] = _result(field, flat[:size].reshape(_SHAPES[field]))
            flat = flat[size:]
        return result

    def _timeout(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("native Flexiv model timed out")
        self._sock.settimeout(remaining)
