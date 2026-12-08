"""Shared fixtures: hand-built ring segments, so these tests need no control service."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dfc_policy_client.ring import RING_MAGIC  # noqa: E402
from dfc_policy_client.ring import RING_VERSION  # noqa: E402

_CODES = {"float32": 0, "float64": 1, "uint8": 2, "uint16": 3}


class FakeRing:
    """A producer for one ring file, following the control service's publish order."""

    def __init__(self, path, capacity: int, dim: int, dtype: str = "float64",
                 version: int = RING_VERSION, magic: int = RING_MAGIC) -> None:
        self.path = str(path)
        self.capacity, self.dim, self.dtype = capacity, dim, np.dtype(dtype)
        size = (8 + 2 * capacity) * 8 + capacity * dim * self.dtype.itemsize
        self._mm = np.memmap(self.path, dtype=np.uint8, mode="w+", shape=(size,))
        buf = self._mm
        self.header = np.ndarray((8,), dtype=np.int64, buffer=buf, offset=0)
        self.seq = np.ndarray((capacity,), dtype=np.int64, buffer=buf, offset=64)
        self.t_ns = np.ndarray((capacity,), dtype=np.int64, buffer=buf, offset=64 + capacity * 8)
        self.data = np.ndarray((capacity, dim), dtype=self.dtype, buffer=buf,
                               offset=64 + 2 * capacity * 8)
        self.header[:] = 0
        self.header[1:5] = [version, capacity, dim, _CODES[dtype]]
        self.seq[:] = -1
        self.header[0] = magic

    def append(self, vec, t_ns: int) -> int:
        idx = int(self.header[5])
        slot = idx % self.capacity
        self.seq[slot] = -1
        self.data[slot, :] = vec
        self.t_ns[slot] = t_ns
        self.seq[slot] = idx
        self.header[5] = idx + 1
        return idx


def publish_manifest(streams_dir, name: str, shm_name: str, ring: FakeRing,
                     sample_shape=None, rate_hz=None) -> None:
    os.makedirs(streams_dir, exist_ok=True)
    path = os.path.join(streams_dir, re.sub(r"[^A-Za-z0-9_]+", "_", name) + ".json")
    entry = {
        "name": name, "shm_name": shm_name, "dim": ring.dim, "capacity": ring.capacity,
        "dtype": str(ring.dtype), "rate_hz": rate_hz, "pid": os.getpid(),
        "sample_shape": list(sample_shape or [ring.dim]),
    }
    with open(path + ".tmp", "w") as f:
        json.dump(entry, f)
    os.replace(path + ".tmp", path)


@pytest.fixture
def shm_dir(tmp_path):
    d = tmp_path / "shm"
    d.mkdir()
    return d


@pytest.fixture
def make_ring(shm_dir):
    def make(name: str = "ring", capacity: int = 8, dim: int = 3, **kwargs) -> FakeRing:
        return FakeRing(shm_dir / name, capacity, dim, **kwargs)
    return make
