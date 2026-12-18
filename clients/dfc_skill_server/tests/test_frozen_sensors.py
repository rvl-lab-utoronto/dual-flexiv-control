"""Replay sensor reads from a numeric preflight archive, without a live source."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from test_shared import CAMERA, publish

from dfc_policy_client import Samples, StreamInfo, StreamNotFound, Streams
from dfc_skill_server import frozen_sensors
from dfc_skill_server.frozen_sensors import load_sensors, save_sensors
from dual_flexiv_control.policy.flexiv_model import FlexivModel


def test_filtered_round_trip_and_snapshot_age(tmp_path, monkeypatch):
    stamp = 10_000_000_000
    now = stamp + 20_000_000
    monkeypatch.setattr(frozen_sensors, "time", SimpleNamespace(monotonic_ns=lambda: now))
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    q = np.arange(7.0)
    publish(tmp_path, CAMERA, rgb, stamp)
    publish(tmp_path, "right/q", q, stamp)
    publish(tmp_path, "right/temperature", q + 40, stamp)
    publish(tmp_path, "left/q", q, stamp)
    publish(tmp_path, "right/command", q, stamp)
    publish(tmp_path, "cam/wrist_left/color", rgb, stamp)
    obs = {"observation.state": q}
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        save_sensors(obs, source, ["right"], [CAMERA], {})
    archive = io.BytesIO()
    np.savez(archive, **obs)
    archive.seek(0)
    with np.load(archive, allow_pickle=False) as data:
        assert all(not data[k].dtype.hasobject for k in data)
        assert "right_temperature" not in str(data["sensors.manifest"])
        streams = load_sensors(data)
    with streams:
        assert streams.snapshot_ns == now
        assert streams.names() == [CAMERA, "right/q", "right/temperature"]
        assert streams.info("right/temperature").shm_name == ""
        assert streams.info("right/temperature").pid == 0
        with pytest.raises(StreamNotFound):
            streams.value("left/q")
        assert streams.latest("right/q").age_s() == 0.02
        assert streams.latest("right/q").age_s(stamp) == 0
        assert streams.value("right/q", max_age_s=0.01) is None
        assert streams.image(CAMERA, max_age_s=0.01) is None
        np.testing.assert_array_equal(streams.image(CAMERA, max_age_s=0.05), rgb)
        assert not streams._reader("right/q").data.flags.writeable
        streams.value("right/q")[:] = -1
        np.testing.assert_array_equal(streams.value("right/q", max_age_s=0.05), q)
    assert not streams.names()
    assert load_sensors({"observation.state": q}) is None


def test_model_reads_only_the_time_matched_frozen_state(tmp_path, monkeypatch):
    stamp = 10_000_000_000
    monkeypatch.setattr(frozen_sensors, "time", SimpleNamespace(monotonic_ns=lambda: stamp + 1))
    q, dq = np.arange(7.0), np.arange(7.0) * 0.1
    publish(tmp_path, "right/q", q, stamp)
    publish(tmp_path, "right/dq", dq, stamp)
    obs = {}
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        save_sensors(obs, source, ["right"], (), {})

    def predict(side, request):
        assert side == "right"
        assert request["q"] == q.tolist() and request["dq"] == dq.tolist()
        return {"g": [0.0] * 7}

    with load_sensors(obs) as streams:
        model = FlexivModel(["right"], streams, predict)
        np.testing.assert_array_equal(model.gravity("right"), np.zeros(7))


def test_history_limits_and_sequence_numbers():
    class Ring:
        def last(self, count):
            idx = np.arange(1000 - count, 1000)
            return Samples(idx[:, None].astype(float), idx * 5_000_000, idx)

    def info(name):
        return StreamInfo(name, "private", 1, 1000, "float64", 200, 12, (1,))

    source = SimpleNamespace(names=("right/q", CAMERA), info=info, _entry=lambda n: (info(n), Ring()))
    obs = {}
    save_sensors(obs, source, ["right"], (CAMERA,), ())
    with load_sensors(obs) as streams:
        assert streams.last("right/q", 1000).n == 256
        assert streams.last(CAMERA, 1000).n == 1
        assert streams.last("right/q", 0).n == 0
        assert streams.timestamps("right/q", 0).size == 0
        assert streams.last("right/q", 2).seq.tolist() == [998, 999]
        assert streams.timestamps("right/q", 2).tolist() == [998 * 5_000_000, 999 * 5_000_000]
        assert streams.rate_hz("right/q") == 200


def test_sensor_budget_checked_before_copy(tmp_path, monkeypatch):
    publish(tmp_path, "right/q", np.arange(7.0), 1000)
    monkeypatch.setattr(frozen_sensors, "_MAX_BYTES", 32)
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        monkeypatch.setattr(source, "_entry", lambda name: pytest.fail("budget exceeded before read"))
        with pytest.raises(ValueError, match="exceeds"):
            save_sensors({}, source, ["right"], (), {})
