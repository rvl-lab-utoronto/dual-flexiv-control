"""Read-only reader for dual-flexiv-control's shared-memory ring buffers.

Every live stream of the control service (joint state, wrenches, camera frames,
leader samples) is a single-producer / multi-consumer ring in a POSIX
shared-memory segment under ``/dev/shm``. This module reads one such ring from
an unrelated process. It is an independent implementation of the reader half of
``dual_flexiv_control/streams/ring.py`` — the client package deliberately does
not import the control service — so the layout below is a contract, guarded by
the ring's magic number and version.

Segment layout (all regions 8-byte aligned)::

    [ header : int64[8]             ]  magic, version, capacity, dim, dtype code,
                                       write_count, 2 reserved
    [ seq    : int64[capacity]      ]  per-slot published global index (-1 = dirty)
    [ t_ns   : int64[capacity]      ]  per-slot CLOCK_MONOTONIC timestamp [ns]
    [ data   : dtype[capacity, dim] ]  per-slot sample payload

The producer publishes a sample by invalidating its slot, writing payload and
timestamp, stamping the slot with the sample's global index, and only then
advancing ``write_count``. A reader therefore snapshots the stamps, copies, and
re-reads the stamps: any slot recycled mid-copy fails that check and is dropped
(a *seqlock*). No locks, and the reader never writes — the segment is mapped
``PROT_READ``, so a misbehaving policy program cannot corrupt a stream.
"""

from __future__ import annotations

import mmap
import os
import time
from dataclasses import dataclass

import numpy as np

#: ``"DFBRRING"`` folded into the positive int64 range.
RING_MAGIC = 0x4446425252494E47 & 0x7FFFFFFFFFFFFFFF
#: The only ring layout version this reader understands.
RING_VERSION = 1

_HEADER_LEN = 8
_H_MAGIC = 0
_H_VERSION = 1
_H_CAPACITY = 2
_H_DIM = 3
_H_DTYPE_CODE = 4
_H_WRITE_COUNT = 5

#: Stable integer dtype codes persisted in the header (append-only upstream).
_CODE_TO_DTYPE = {
    0: np.dtype("float32"),
    1: np.dtype("float64"),
    2: np.dtype("uint8"),
    3: np.dtype("uint16"),
}

#: Re-snapshots attempted before returning only the newest validated suffix.
_READ_RETRIES = 4

#: Where POSIX shared-memory segments appear as files on Linux.
SHM_DIR = "/dev/shm"


class RingFormatError(ValueError):
    """The segment is not a ring this reader understands (wrong magic/version/size)."""


class RingNotReady(RingFormatError):
    """The segment exists but its producer has not finished initialising it."""


@dataclass(frozen=True)
class Samples:
    """A validated batch of recent samples, ordered oldest -> newest."""

    data: np.ndarray
    """Shape ``(n, dim)`` private copy of the samples."""

    t_ns: np.ndarray
    """Shape ``(n,)`` int64 ``CLOCK_MONOTONIC`` nanosecond timestamps."""

    seq: np.ndarray
    """Shape ``(n,)`` int64 global sequence index (gap-free unless ``overrun``)."""

    overrun: bool = False
    """True if the ring lapped this reader; only the newest valid suffix is returned."""

    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def newest(self) -> np.ndarray | None:
        """The most recent sample as a ``(dim,)`` array, or None if empty."""
        return self.data[-1] if self.n else None

    @property
    def newest_t_ns(self) -> int | None:
        return int(self.t_ns[-1]) if self.n else None

    def age_s(self, now_ns: int | None = None) -> float | None:
        """Seconds since the newest sample was produced, or None if empty.

        Timestamps are ``CLOCK_MONOTONIC`` on the producing machine, so this is
        only meaningful on that same machine (which is where this reader runs).
        """
        if not self.n:
            return None
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        return (now - int(self.t_ns[-1])) / 1e9


class RingReader:
    """A read-only view of one ring. Safe to use from several threads."""

    def __init__(self, shm_name: str, *, shm_dir: str = SHM_DIR) -> None:
        self.shm_name = shm_name.lstrip("/")
        self.path = os.path.join(shm_dir, self.shm_name)
        fd = os.open(self.path, os.O_RDONLY)
        try:
            self._map(fd)
        finally:
            os.close(fd)

    @classmethod
    def from_fd(cls, fd: int, name: str) -> RingReader:
        """Map a borrowed descriptor. The caller can close it after this call.

        This reader stays on the received segment for its lifetime. There is
        no path lookup, even when the producer is replaced.
        """
        reader = cls.__new__(cls)
        reader.shm_name = None
        reader.path = name  # diagnostic label only
        reader._map(fd)
        return reader

    def _map(self, fd: int) -> None:
        st = os.fstat(fd)
        if st.st_size < _HEADER_LEN * 8:
            raise RingNotReady(f"{self.path}: segment is smaller than a ring header")
        self._mm = mmap.mmap(fd, 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        self._identity = (st.st_dev, st.st_ino)
        try:
            self._bind(st.st_size)
        except Exception:
            self.close()
            raise

    def _bind(self, size: int) -> None:
        header = np.frombuffer(self._mm, dtype=np.int64, count=_HEADER_LEN, offset=0)
        magic = int(header[_H_MAGIC])
        if magic == 0:
            # The producer writes the magic last; zero means "still being set up".
            raise RingNotReady(f"{self.path}: ring is not initialised yet")
        if magic != RING_MAGIC:
            raise RingFormatError(f"{self.path}: bad magic, not a dual-flexiv-control ring")
        version = int(header[_H_VERSION])
        if version != RING_VERSION:
            raise RingFormatError(
                f"{self.path}: ring layout version {version}, but this client reads "
                f"version {RING_VERSION} — update dfc-policy-client"
            )
        capacity = int(header[_H_CAPACITY])
        dim = int(header[_H_DIM])
        code = int(header[_H_DTYPE_CODE])
        if code not in _CODE_TO_DTYPE:
            raise RingFormatError(f"{self.path}: unknown dtype code {code}")
        if capacity <= 0 or dim <= 0:
            raise RingFormatError(f"{self.path}: invalid capacity {capacity} / dim {dim}")
        dtype = _CODE_TO_DTYPE[code]
        seq_off = _HEADER_LEN * 8
        ts_off = seq_off + capacity * 8
        data_off = ts_off + capacity * 8
        needed = data_off + capacity * dim * dtype.itemsize
        if size < needed:
            raise RingFormatError(
                f"{self.path}: segment is {size} bytes but its header describes {needed}"
            )
        self._header = header
        self._seq = np.frombuffer(self._mm, dtype=np.int64, count=capacity, offset=seq_off)
        self._t_ns = np.frombuffer(self._mm, dtype=np.int64, count=capacity, offset=ts_off)
        self._data = np.frombuffer(
            self._mm, dtype=dtype, count=capacity * dim, offset=data_off
        ).reshape(capacity, dim)
        self.capacity = capacity
        self.dim = dim
        self.dtype = dtype

    # -- reading ----------------------------------------------------------------

    @property
    def write_count(self) -> int:
        """Total number of samples the producer has ever published."""
        return int(self._header[_H_WRITE_COUNT])

    def last(self, k: int) -> Samples:
        """Up to the newest ``k`` samples, oldest -> newest, as private copies."""
        if k <= 0:
            return self._empty()
        cap = self.capacity
        last_ok: Samples | None = None
        for _ in range(_READ_RETRIES):
            wc = int(self._header[_H_WRITE_COUNT])
            if wc <= 0:
                return self._empty()
            n = min(k, cap, wc)
            gidx = np.arange(wc - n, wc, dtype=np.int64)
            slots = gidx % cap

            s1 = self._seq[slots].copy()     # stamps before the copy
            data = self._data[slots].copy()  # fancy index -> private copy
            t_ns = self._t_ns[slots].copy()
            s2 = self._seq[slots]            # stamps after the copy

            ok = (s1 == gidx) & (s2 == gidx)
            if bool(ok.all()):
                return Samples(data=data, t_ns=t_ns, seq=gidx, overrun=False)

            # Slots are recycled oldest-first, so keep the newest run that held.
            bad = np.nonzero(~ok)[0]
            start = int(bad[-1]) + 1 if bad.size else 0
            if start < n:
                last_ok = Samples(
                    data=data[start:], t_ns=t_ns[start:], seq=gidx[start:], overrun=True
                )
        return last_ok if last_ok is not None else self._empty()

    def latest(self) -> Samples:
        """The single newest sample (``n`` is 0 or 1)."""
        return self.last(1)

    def frame_at(self, stamp_ns: int) -> np.ndarray | None:
        """Copy one exact capture, or return None if it was recycled during the read."""
        end = self.write_count
        # The stamp scan is only a hint. Verify both publication and timestamp
        # inside the sequence checks, including when the producer wraps the ring.
        for slot in np.flatnonzero(self._t_ns == stamp_ns):
            seq = int(self._seq[slot])
            if not max(0, end - self.capacity) <= seq < end or int(self._t_ns[slot]) != stamp_ns:
                continue
            frame = self._data[slot].copy()
            if int(self._seq[slot]) == seq:
                return frame
        return None

    def timestamps(self, k: int) -> np.ndarray:
        """Timestamps [ns] of up to the newest ``k`` samples, without their payload.

        Cheap even on camera streams, where :meth:`last` would copy whole frames.
        """
        cap = self.capacity
        best = np.empty((0,), dtype=np.int64)
        if k <= 0:
            return best
        for _ in range(_READ_RETRIES):
            wc = int(self._header[_H_WRITE_COUNT])
            if wc <= 0:
                return best
            n = min(k, cap, wc)
            gidx = np.arange(wc - n, wc, dtype=np.int64)
            slots = gidx % cap
            s1 = self._seq[slots].copy()
            t_ns = self._t_ns[slots].copy()
            ok = (s1 == gidx) & (self._seq[slots] == gidx)
            if bool(ok.all()):
                return t_ns
            bad = np.nonzero(~ok)[0]
            start = int(bad[-1]) + 1 if bad.size else 0
            if n - start > best.size:
                best = t_ns[start:]
        return best

    def _empty(self) -> Samples:
        return Samples(
            data=np.empty((0, self.dim), dtype=self.dtype),
            t_ns=np.empty((0,), dtype=np.int64),
            seq=np.empty((0,), dtype=np.int64),
        )

    # -- lifecycle ----------------------------------------------------------------

    def replaced(self) -> bool:
        """True once the producer's segment is gone or has been recreated.

        A producer that restarts (e.g. an arm node respawned after a fault)
        unlinks its segment and creates a new one under the same name. This
        mapping then still points at the old, frozen memory; the caller must
        open a new reader.
        """
        if self.shm_name is None:
            return False  # descriptor-backed readers have no path to reattach
        try:
            st = os.stat(self.path)
        except OSError:
            return True
        return (st.st_dev, st.st_ino) != self._identity

    def close(self) -> None:
        """Unmap the segment. Never destroys it (only its producer does)."""
        self._header = self._seq = self._t_ns = self._data = None  # drop buffer views first
        try:
            self._mm.close()
        except (BufferError, ValueError):
            pass  # a caller still holds a view / already closed: best effort
