"""Synthetic simulation ticks, with no device, motion or live shared memory."""

from types import SimpleNamespace

import numpy as np
import pytest

from dfc_policy_client import Samples, StreamInfo, StreamNotFound, Streams
from dfc_skill_server.sim_sensors import SimSensors
from dual_flexiv_control.policy.flexiv_model import FlexivModel


def test_aligned_read_only_samples_and_simulation_clock():
    history = SimSensors(60)
    streams = history.streams
    assert isinstance(streams, Streams) and not hasattr(streams, "append")
    q = np.arange(7.)
    history.append({"left/q": q, "left/dq": q * 2, "left/wrench_tcp": np.arange(6.)})
    q[:] = -1
    previous = streams.latest("left/q")
    np.testing.assert_array_equal(previous.newest, np.arange(7.))
    assert previous.age_s() == 0 and streams.rate_hz("left/q") is None
    assert streams.snapshot_ns == previous.newest_t_ns == 0
    for step in range(1, 61):
        history.append({"left/q": np.full(7, step), "left/dq": q, "left/wrench_tcp": np.zeros(6)})

    assert streams.names() == ["left/dq", "left/q", "left/wrench_tcp", "left/wrench_tcp_j7"]
    info = streams.info("left/q")
    assert (info.dim, info.sample_shape, info.rate_hz, info.dtype) == (7, (7,), 60, "float64")
    assert info.pid == 0 and not info.shm_name
    assert previous.age_s() == 1.0
    assert previous.age_s(10_000_000) == .01
    assert streams.snapshot_ns == 1_000_000_000
    assert streams.rate_hz("left/q") == pytest.approx(60)
    data = streams.last("left/q", 5)
    assert data.seq.tolist() == list(range(56, 61))
    assert data.data[:, 0].tolist() == data.seq.tolist()
    np.testing.assert_array_equal(data.t_ns, streams.timestamps("left/wrench_tcp", 5))
    data.data[:] = 0
    data.t_ns[:] = 0
    data.seq[:] = 0
    streams.value("left/q")[:] = 0
    latest = streams.latest("left/q")
    assert latest.seq[0] == 60 and latest.newest_t_ns == 1_000_000_000
    np.testing.assert_array_equal(streams.value("left/q", max_age_s=0), np.full(7, 60))
    assert not streams.has("right/q")
    with pytest.raises(StreamNotFound):
        streams.value("left/temperature")

    def evaluate(side, req):
        assert req["q"] == [60.] * 7 and req["dq"] == [-1.] * 7
        return {"g": [0.] * 7}

    FlexivModel(["left"], streams, evaluate).gravity("left")
    streams.close()
    assert not streams.names()


def test_wrap_and_empty_selection():
    history = SimSensors(200)
    streams = history.streams
    for i in range(4100):
        history.append({"right/tau_ext": np.full(7, i)})
    window = streams.last("right/tau_ext", 10000)
    assert window.n == streams.info("right/tau_ext").capacity == 4096
    np.testing.assert_array_equal(window.seq, np.arange(4, 4100))
    np.testing.assert_array_equal(window.data[:, 3], window.seq)
    np.testing.assert_array_equal(window.t_ns, window.seq * 5_000_000)
    assert streams.timestamps("right/tau_ext", 3).tolist() == window.t_ns[-3:].tolist()
    for k in (0, -3):
        empty = streams.last("right/tau_ext", k)
        assert empty.data.shape == (0, 7) and empty.age_s() is None
        assert streams.timestamps("right/tau_ext", k).size == 0


def test_only_camera_views_survive_and_age_from_snapshot():
    capture = np.arange(6, dtype=np.uint8).reshape(1, 6)
    name = "cam/static/left"

    def latest(key):
        assert key == name
        return Samples(capture.copy(), np.array([10_000_000]), np.array([40]))

    frozen = SimpleNamespace(snapshot_ns=30_000_000,
                             names=lambda: ["right/q", "left/wrench_world", "right/gripper", name],
                             latest=latest,
                             info=lambda k: StreamInfo(k, "host", 6, 10, "uint8", 30, 123, (1, 2, 3)))
    history = SimSensors(100, frozen)
    streams = history.streams
    assert streams.names() == [name]
    history.append({"right/q": np.zeros(7)})
    assert streams.names() == [name, "right/q"]
    assert not streams.info(name).shm_name and streams.info(name).pid == 0
    assert streams.info(name).capacity == 1
    frame = streams.image(name, max_age_s=.025)
    np.testing.assert_array_equal(frame, capture.reshape(1, 2, 3))
    frame[:] = 0
    history.append({"right/q": np.ones(7)})
    assert streams.image(name, max_age_s=.025) is None
    np.testing.assert_array_equal(streams.image(name), capture.reshape(1, 2, 3))
    assert streams.last(name, 100).seq.tolist() == [40]
    assert streams.timestamps(name, 100).tolist() == [10_000_000]
    assert streams.last(name, 0).n == 0


@pytest.mark.parametrize("rate", [0, -1., np.inf, np.nan])
def test_rate_validation(rate):
    with pytest.raises(ValueError):
        SimSensors(rate)


def test_invalid_tick_cannot_publish_a_partial_update():
    history = SimSensors(50)
    streams = history.streams
    valid = {"left/q": np.zeros(7), "left/tau": np.arange(7.)}
    with pytest.raises(ValueError):
        history.append({"cam/bad/left": np.ones(3)})
    assert not streams.names()
    history.append(valid)
    for tick in ({}, {"left/q": np.zeros(7)}, {**valid, "left/wrench": np.zeros(6)},
                 *({"left/q": np.ones(7), "left/tau": v}
                   for v in (np.zeros(6), np.zeros((7, 1)), [np.inf]*7, [np.nan]*7, ["a"]*7))):
        with pytest.raises(ValueError):
            history.append(tick)
    assert streams.snapshot_ns == 0
    assert streams.last("left/q", 10).n == 1
    np.testing.assert_array_equal(streams.value("left/q"), np.zeros(7))
