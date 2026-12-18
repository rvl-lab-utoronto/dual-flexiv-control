"""Source-rate recording tests independent of robot hardware."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dual_flexiv_control.collection.full_rate import FullRateProprioSidecar
from dual_flexiv_control.collection.full_rate import _setpoint_metadata
from dual_flexiv_control.recording import EpisodeRecorder
from dual_flexiv_control.recording import LiveVisualizationSchema
from dual_flexiv_control.streams.ring import Samples

pq = pytest.importorskip("pyarrow.parquet")


class _Reader:
    def __init__(self, name: str, dim: int, rate_hz: float) -> None:
        self.entry = SimpleNamespace(
            name=name,
            dtype="float64",
            sample_shape=(dim,),
            rate_hz=rate_hz,
        )
        self.capacity = 32
        self._data: list[np.ndarray] = []
        self._timestamps: list[int] = []

    @property
    def write_count(self) -> int:
        return len(self._data)

    def publish(self, values, timestamp_ns: int) -> None:
        self._data.append(np.asarray(values, dtype=np.float64))
        self._timestamps.append(int(timestamp_ns))

    def last(self, k: int) -> Samples:
        start = max(0, len(self._data) - k)
        return Samples(
            data=np.asarray(self._data[start:], dtype=np.float64),
            t_ns=np.asarray(self._timestamps[start:], dtype=np.int64),
            seq=np.arange(start, len(self._data), dtype=np.int64),
        )

    def latest(self) -> Samples:
        return self.last(1)


def test_full_rate_sidecar_drains_every_new_sample_and_keeps_native_timestamps(tmp_path):
    q = _Reader("left/q", 2, 200.0)
    q_d = _Reader("command/left/q_d", 2, 200.0)
    sources = {"left/q": q}

    # Samples from before the first committed 15 Hz frame do not become episode
    # history. The latest boundary sample is retained as the initial state.
    q.publish([0.0, 0.1], 900)
    q.publish([1.0, 1.1], 950)
    q.publish([2.0, 2.1], 990)
    sidecar = FullRateProprioSidecar(
        tmp_path,
        0,
        lambda: dict(sources),
        "run",
        episode_start_ns=1_000,
        lerobot_fps=15.0,
    )
    sidecar.capture()

    # All source-rate samples between LeRobot ticks survive the next drain.
    q.publish([3.0, 3.1], 1_010)
    q.publish([4.0, 4.1], 1_015)
    q.publish([5.0, 5.1], 1_020)
    sidecar.capture()

    # Streams that appear after control starts are discovered dynamically.
    q_d.publish([10.0, 11.0], 1_018)
    q_d.publish([12.0, 13.0], 1_020)
    sources["command/left/q_d"] = q_d
    sidecar.capture()
    sidecar.commit()

    table = pq.read_table(tmp_path / sidecar.relative_path / "samples.parquet")
    rows = table.to_pylist()
    q_rows = [row for row in rows if row["stream"] == "left/q"]
    q_d_rows = [row for row in rows if row["stream"] == "command/left/q_d"]

    assert [row["sequence_index"] for row in q_rows] == [2, 3, 4, 5]
    assert [row["timestamp_ns"] for row in q_rows] == [990, 1_010, 1_015, 1_020]
    assert [row["values"] for row in q_rows] == [
        [2.0, 2.1], [3.0, 3.1], [4.0, 4.1], [5.0, 5.1]
    ]
    assert [row["sequence_index"] for row in q_d_rows] == [1]
    assert q_d_rows[0]["values"] == [12.0, 13.0]

    manifest = json.loads(
        (tmp_path / sidecar.relative_path / "manifest.json").read_text()
    )
    assert manifest["lerobot_fps"] == 15.0
    assert manifest["streams"]["left/q"]["nominal_rate_hz"] == 200.0
    assert manifest["streams"]["left/q"]["samples"] == 4
    assert manifest["streams"]["command/left/q_d"]["samples"] == 1


def test_full_rate_buffers_batches_and_preserves_mixed_width_rows(tmp_path):
    q = _Reader("left/q", 2, 200.0)
    grip = _Reader("cmd/left/gripper", 1, 50.0)
    sidecar = FullRateProprioSidecar(
        tmp_path, 0, lambda: {"left/q": q, "cmd/left/gripper": grip}, "mixed",
        episode_start_ns=10, lerobot_fps=15.0,
    )
    sidecar._row_group_size = 5
    q.publish([1.0, -0.0], 10)
    grip.publish([0.5], 10)
    sidecar.capture()
    q.publish([2.0, np.nan], 15)
    q.publish([3.0, 4.0], 20)
    sidecar.capture()

    # Keep one numeric array per drain, even when a stream publishes several rows.
    assert [batch.shape for batch in sidecar._buffer_values] == [(1, 2), (1, 1), (2, 2)]
    grip.publish([0.25], 30)
    sidecar.capture()  # First group goes to the background writer.
    q.publish([5.0, 6.0], 35)
    grip.publish([0.0], 50)
    sidecar.commit()

    parquet = pq.ParquetFile(sidecar.final_dir / "samples.parquet")
    assert parquet.num_row_groups == 2
    table = parquet.read().combine_chunks()
    assert table["sequence_index"].to_pylist() == [0, 0, 1, 2, 1, 3, 2]
    values = table["values"].chunk(0)
    assert values.offsets.to_pylist() == [0, 2, 3, 5, 7, 8, 10, 11]
    assert values.null_count == values.values.null_count == 0
    expected = np.array([1.0, -0.0, 0.5, 2.0, np.nan, 3.0, 4.0, 0.25, 5.0, 6.0, 0.0])
    np.testing.assert_array_equal(values.values.to_numpy().view(np.uint64), expected.view(np.uint64))


def test_full_rate_sidecar_discard_removes_temporary_episode(tmp_path):
    q = _Reader("right/tau", 2, 200.0)
    q.publish([1.0, 2.0], 10)
    sidecar = FullRateProprioSidecar(
        tmp_path,
        3,
        lambda: {"right/tau": q},
        "discard",
        episode_start_ns=10,
        lerobot_fps=15.0,
    )
    temp_dir = sidecar.temp_dir
    sidecar.capture()
    sidecar.discard()

    assert not temp_dir.exists()
    assert not sidecar.final_dir.exists()


def test_episode_recorder_keeps_lerobot_rows_separate_from_source_rate_samples(tmp_path):
    class _Sink:
        def __init__(self) -> None:
            self.dataset_dir = str(tmp_path)
            self.dataset = SimpleNamespace(meta=SimpleNamespace(total_episodes=0))
            self.frames = []
            self.episodes = []

        def add_frame(self, frame) -> None:
            self.frames.append(frame)

        def save_episode(self, metadata) -> None:
            self.episodes.append(metadata)
            self.dataset.meta.total_episodes += 1

        def discard_episode(self) -> None:
            self.frames.clear()

        def finalize(self) -> None:
            pass

    q = _Reader("left/q", 1, 200.0)
    sink = _Sink()
    recorder = EpisodeRecorder(
        sink,
        LiveVisualizationSchema({
            "action": {"dtype": "float32", "shape": (1,), "names": ["a"]},
        }),
        full_rate_sources=lambda: {"left/q": q},
        run_id="integration",
        fps=15.0,
    )

    q.publish([1.0], 1_000)
    recorder.add_frame({"action": np.array([1.0])}, tick_timestamp_ns=1_000)
    q.publish([2.0], 1_010)
    q.publish([3.0], 1_020)
    recorder.add_frame({"action": np.array([2.0])}, tick_timestamp_ns=1_067)
    recorder.save_episode()

    # Policy learning still sees only the two 15 Hz LeRobot rows, while the
    # sidecar retains all three native-rate q samples.
    assert len(sink.frames) == 2
    episode = sink.episodes[0]["full_rate_proprio"]
    assert episode["lerobot_fps"] == 15.0
    assert episode["streams"] == {"left/q": 3}
    table = pq.read_table(tmp_path / episode["path"] / "samples.parquet")
    assert table.num_rows == 3


def test_gripper_command_with_force_cap_is_labelled():
    from dual_flexiv_control.collection.full_rate import _value_metadata

    assert _value_metadata("cmd/right/gripper", 2) == (["command", "force_cap"], ["normalized", "N"])
    assert _value_metadata("cmd/right/gripper", 1) == (["command"], ["normalized"])


def test_setpoint_units_follow_the_controller_layout():
    names, units = _setpoint_metadata([("q_d", 0, 7), ("dq_d", 7, 14)])
    assert names[0] == "q_d_0" and names[7] == "dq_d_0"
    assert units == ["rad"] * 7 + ["rad/s"] * 7
    names, units = _setpoint_metadata([("wrench_d", 0, 6), ("pose_d", 6, 13)])
    assert names[0] == "wrench_d_fx" and names[6] == "pose_d_x"
    assert units == ["N"] * 3 + ["N*m"] * 3 + ["m"] * 3 + ["1"] * 4
    names, units = _setpoint_metadata([("twist_d", 0, 6)])
    assert names[0] == "twist_d_vx"
    assert units == ["m/s"] * 3 + ["rad/s"] * 3


def test_capture_recovers_an_unread_sample_when_the_producer_advances(tmp_path):
    reader = _Reader("left/temperature", 7, 200)
    sidecar = FullRateProprioSidecar(
        tmp_path, 0, lambda: {"left/temperature": reader}, "run",
        episode_start_ns=10, lerobot_fps=15,
    )
    sidecar._row_group_size = 1  # Exercise multiple background writes.
    reader.publish([30] * 7, 10)
    sidecar.capture()
    reader.publish([31] * 7, 20)
    last = reader.last

    def publish_during_read(k):
        reader.last = last
        reader.publish([32] * 7, 30)
        return last(k)

    reader.last = publish_during_read
    sidecar.capture()
    reader.publish([33] * 7, 40)  # The final drain picks up the tail.
    sidecar.commit()
    table = pq.read_table(sidecar.final_dir / "samples.parquet")
    assert table["sequence_index"].to_pylist() == [0, 1, 2, 3]


def test_background_write_error_discards_episode(tmp_path, monkeypatch):
    def fail_write(*args):
        raise OSError("write failed")

    monkeypatch.setattr(FullRateProprioSidecar, "_write_group", fail_write)
    reader = _Reader("left/temperature", 7, 200)
    reader.publish([30] * 7, 10)
    sink = Mock(dataset_dir=str(tmp_path))
    sink.dataset.meta.total_episodes = 0
    recorder = EpisodeRecorder(
        sink, LiveVisualizationSchema({}),
        full_rate_sources=lambda: {"left/temperature": reader},
    )
    recorder.add_frame({}, tick_timestamp_ns=10)
    with pytest.raises(RuntimeError, match="full-rate proprio") as failure:
        recorder.save_episode()
    assert isinstance(failure.value.__cause__, OSError)
    sink.save_episode.assert_not_called()
    sink.discard_episode.assert_called_once()
    assert not list((tmp_path / "full_rate_proprio").iterdir())


def test_first_frame_includes_readings_during_video_startup(tmp_path):
    reader = _Reader("left/temperature", 7, 200)
    reader.publish([29] * 7, 5)  # Pre-episode history.
    reader.publish([30] * 7, 10)
    sink = Mock(dataset_dir=str(tmp_path))
    sink.dataset.meta.total_episodes = 0

    def start_encoder(_frame):
        reader.publish([31] * 7, 15)
        reader.publish([32] * 7, 20)

    sink.add_frame.side_effect = start_encoder
    recorder = EpisodeRecorder(
        sink, LiveVisualizationSchema({}),
        full_rate_sources=lambda: {"left/temperature": reader},
    )
    recorder.add_frame({}, tick_timestamp_ns=10)
    recorder.save_episode()
    sidecar = sink.save_episode.call_args.args[0]["full_rate_proprio"]
    table = pq.read_table(tmp_path / sidecar["path"] / "samples.parquet")
    assert table["timestamp_ns"].to_pylist() == [10, 15, 20]
