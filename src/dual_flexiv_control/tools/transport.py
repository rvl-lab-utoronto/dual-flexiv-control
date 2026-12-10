"""Versioned, pickle-free NumPy/JSON wire format for DFC perception services."""

from io import BytesIO
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
META_KEY = "__metadata__"


class ToolError(RuntimeError):
    """Tool input, server, or response failure; never silently returns fake results."""


class ToolUnavailable(ToolError):
    """Tool has no configured endpoint, or its service cannot be reached."""


def encode(arrays: dict, metadata: dict) -> bytes:
    payload = {name: np.asarray(value) for name, value in arrays.items()}
    if META_KEY in payload or any(a.dtype.hasobject for a in payload.values()):
        raise ToolError("reserved metadata key or object array in tool payload")
    if sum(a.nbytes for a in payload.values()) > MAX_BYTES:
        raise ToolError("tool payload is too large")
    payload[META_KEY] = np.asarray(json.dumps({**metadata, "version": 1}, allow_nan=False))
    buffer = BytesIO()
    # Stored, not deflated: compressing a camera pair cost several hundred
    # milliseconds a call, far more than sending it. decode() reads either.
    np.savez(buffer, **payload)
    data = buffer.getvalue()
    if len(data) > MAX_BYTES:
        raise ToolError("tool payload is too large")
    return data


def decode(data: bytes) -> tuple[dict, dict]:
    try:
        if len(data) > MAX_BYTES:
            raise ValueError("payload is too large")
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 32 or sum(e.file_size for e in entries) > MAX_BYTES:
                raise ValueError("expanded payload is too large")
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            metadata = json.loads(str(archive[META_KEY].item()))
            if not isinstance(metadata, dict) or metadata.get("version") != 1:
                raise ValueError("unsupported protocol version")
            arrays = {name: archive[name] for name in archive.files if name != META_KEY}
        return arrays, metadata
    except Exception as exc:
        raise ToolError(f"invalid tool payload: {exc}") from exc


class Endpoint:
    def __init__(self, url: str, tool: str, timeout_s: float = 60.0):
        self.url = str(url).strip().rstrip("/")
        self.tool = tool
        self.timeout_s = float(timeout_s)
        #: How long to keep asking a server that answers "model is busy" (it
        #: serves one call at a time). 0: fail at once, as a stream producer
        #: wants, since its next frame is the retry.
        self.busy_wait_s = 0.0
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("tool timeout_s must be finite and positive")
        if self.url:
            parsed = urlsplit(self.url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
                raise ValueError("tool URL must be an HTTP(S) service base URL")

    def infer(self, arrays: dict, **parameters) -> dict:
        if not self.url:
            raise ToolUnavailable(
                f"{self.tool} is not configured; set the program's {self.tool}_url "
                "to a dfc-tool-server base URL"
            )
        request = Request(
            f"{self.url}/infer", data=encode(arrays, {"tool": self.tool, **parameters}),
            headers={"Content-Type": "application/x-npz"}, method="POST",
        )
        give_up = time.monotonic() + self.busy_wait_s
        while True:
            try:
                with urlopen(request, timeout=self.timeout_s) as response:
                    data = response.read(MAX_BYTES + 1)
                break
            except HTTPError as exc:
                if exc.code == 503 and time.monotonic() < give_up:
                    time.sleep(0.02)  # another caller has the model; it is quick
                    continue
                detail = exc.read(4096).decode("utf-8", errors="replace")
                raise ToolError(f"{self.tool} service HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError, OSError) as exc:
                raise ToolUnavailable(f"{self.tool} service unavailable: {exc}") from exc
        arrays, metadata = decode(data)
        if metadata.get("tool") != self.tool:
            raise ToolError(f"expected {self.tool} result, got {metadata.get('tool')!r}")
        return arrays
