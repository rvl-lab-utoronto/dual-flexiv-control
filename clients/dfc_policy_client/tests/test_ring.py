"""The read-only ring reader against hand-built segments."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

from dfc_policy_client.ring import RingFormatError
from dfc_policy_client.ring import RingNotReady
from dfc_policy_client.ring import RingReader


def test_empty_ring_reads_as_no_samples(make_ring, shm_dir):
    make_ring("r")
    reader = RingReader("r", shm_dir=str(shm_dir))
    assert reader.latest().n == 0
    assert reader.latest().newest is None
    assert reader.latest().age_s() is None
    assert reader.last(5).data.shape == (0, 3)
    assert reader.timestamps(5).size == 0
    assert (reader.capacity, reader.dim, reader.dtype) == (8, 3, np.dtype("float64"))


def test_reads_newest_samples_oldest_first(make_ring, shm_dir):
    ring = make_ring("r")
    for i in range(5):
        ring.append([i, i * 10, i * 100], t_ns=1000 + i)
    reader = RingReader("/r", shm_dir=str(shm_dir))  # a leading slash is tolerated
    got = reader.last(3)
    assert got.n == 3 and not got.overrun
    assert got.seq.tolist() == [2, 3, 4]
    assert got.t_ns.tolist() == [1002, 1003, 1004]
    assert got.data.tolist() == [[2, 20, 200], [3, 30, 300], [4, 40, 400]]
    assert got.newest.tolist() == [4, 40, 400] and got.newest_t_ns == 1004
    assert reader.last(100).n == 5  # asking for more than exists returns what exists
    assert reader.write_count == 5
    assert reader.timestamps(2).tolist() == [1003, 1004]


def test_wraparound_keeps_only_the_newest_capacity_samples(make_ring, shm_dir):
    ring = make_ring("r", capacity=4, dim=1)
    for i in range(11):
        ring.append([i], t_ns=i)
    got = RingReader("r", shm_dir=str(shm_dir)).last(10)
    assert got.seq.tolist() == [7, 8, 9, 10]
    assert got.data.ravel().tolist() == [7, 8, 9, 10]


def test_returned_arrays_are_private_copies(make_ring, shm_dir):
    ring = make_ring("r", dim=1)
    ring.append([1.0], t_ns=1)
    got = RingReader("r", shm_dir=str(shm_dir)).latest()
    ring.data[0, 0] = 99.0
    assert got.newest[0] == 1.0


def test_a_slot_being_rewritten_is_dropped_not_returned_torn(make_ring, shm_dir):
    ring = make_ring("r", capacity=4, dim=1)
    for i in range(4):
        ring.append([i], t_ns=i)
    reader = RingReader("r", shm_dir=str(shm_dir))
    ring.seq[1] = -1  # the producer is mid-write on the slot holding sample 1
    got = reader.last(4)
    assert got.overrun
    assert got.seq.tolist() == [2, 3]  # only the newest run that validated
    assert reader.timestamps(4).tolist() == [2, 3]
    ring.seq[3] = -1  # even the newest slot is dirty: nothing is trustworthy
    assert reader.last(4).n == 0


def test_the_mapping_is_read_only(make_ring, shm_dir):
    ring = make_ring("r", dim=1)
    ring.append([1.0], t_ns=1)
    reader = RingReader("r", shm_dir=str(shm_dir))
    with pytest.raises(ValueError):
        reader._data[0, 0] = 5.0  # noqa: SLF001 - the point of the test
    with pytest.raises(ValueError):
        reader._header[5] = 0  # noqa: SLF001


def test_rejects_a_ring_of_another_layout_version(make_ring, shm_dir):
    make_ring("r", version=2)
    with pytest.raises(RingFormatError, match="version 2"):
        RingReader("r", shm_dir=str(shm_dir))


def test_rejects_a_segment_that_is_not_a_ring(make_ring, shm_dir):
    make_ring("r", magic=12345)
    with pytest.raises(RingFormatError, match="bad magic"):
        RingReader("r", shm_dir=str(shm_dir))
    (shm_dir / "tiny").write_bytes(b"abc")
    with pytest.raises(RingNotReady):
        RingReader("tiny", shm_dir=str(shm_dir))


def test_a_ring_still_being_created_is_not_ready(make_ring, shm_dir):
    make_ring("r", magic=0)  # the producer publishes the magic last
    with pytest.raises(RingNotReady):
        RingReader("r", shm_dir=str(shm_dir))


def test_rejects_a_header_that_overstates_the_segment(make_ring, shm_dir):
    ring = make_ring("r", capacity=8)
    ring.header[2] = 4096  # capacity the file cannot hold: reading would run off the end
    with pytest.raises(RingFormatError, match="describes"):
        RingReader("r", shm_dir=str(shm_dir))
    ring.header[2] = 8
    ring.header[4] = 9
    with pytest.raises(RingFormatError, match="dtype code"):
        RingReader("r", shm_dir=str(shm_dir))


def test_missing_segment_raises_file_not_found(shm_dir):
    with pytest.raises(FileNotFoundError):
        RingReader("absent", shm_dir=str(shm_dir))


def test_detects_a_producer_that_recreated_its_segment(make_ring, shm_dir):
    ring = make_ring("r", dim=1)
    ring.append([1.0], t_ns=1)
    reader = RingReader("r", shm_dir=str(shm_dir))
    assert not reader.replaced()
    os.unlink(shm_dir / "r")
    assert reader.replaced()  # gone
    assert reader.latest().newest[0] == 1.0  # the old mapping still reads, frozen
    make_ring("r", dim=1)
    assert reader.replaced()  # same name, new segment


def test_age_is_measured_on_the_monotonic_clock(make_ring, shm_dir):
    ring = make_ring("r", dim=1)
    ring.append([0.0], t_ns=time.monotonic_ns() - 250_000_000)
    age = RingReader("r", shm_dir=str(shm_dir)).latest().age_s()
    assert 0.25 <= age < 1.0


def test_image_dtypes_round_trip(make_ring, shm_dir):
    ring = make_ring("img", capacity=2, dim=12, dtype="uint8")
    frame = np.arange(12, dtype=np.uint8)
    ring.append(frame, t_ns=1)
    got = RingReader("img", shm_dir=str(shm_dir)).latest()
    assert got.data.dtype == np.uint8 and got.newest.tolist() == frame.tolist()


def test_close_is_idempotent(make_ring, shm_dir):
    make_ring("r")
    reader = RingReader("r", shm_dir=str(shm_dir))
    reader.close()
    reader.close()
