"""Messages between a stepped table and whoever steps it: a JSON header and raw arrays.

One message is a four-byte length, that many bytes of JSON, then the bytes of
each array the header lists under ``arrays`` as ``[name, dtype, shape]``, in
order. Both sides need only NumPy, so the simulator's interpreter and the rig's
can differ in everything else.
"""

from __future__ import annotations

import json
import struct

import numpy as np

MAX_HEADER = 4 << 20


def write(stream, header: dict, arrays: dict | None = None) -> None:
    arrays = {name: np.ascontiguousarray(value) for name, value in (arrays or {}).items()}
    header = {**header, "arrays": [[name, value.dtype.str, list(value.shape)] for name, value in arrays.items()]}
    text = json.dumps(header, allow_nan=False).encode()
    stream.write(struct.pack("!I", len(text)) + text)
    for value in arrays.values():
        stream.write(memoryview(value).cast("B"))
    stream.flush()


def _exactly(stream, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("the other side closed the connection")
    return data


def read(stream) -> tuple[dict, dict]:
    """The next message as ``(header, arrays)``; ``EOFError`` when the other side is gone."""
    size, = struct.unpack("!I", _exactly(stream, 4))
    if size > MAX_HEADER:
        raise ValueError("message header too large")
    header = json.loads(_exactly(stream, size))
    arrays = {}
    for name, dtype, shape in header.pop("arrays", []):
        count = int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize
        arrays[name] = np.frombuffer(_exactly(stream, count), dtype=dtype).reshape(shape)
    return header, arrays
