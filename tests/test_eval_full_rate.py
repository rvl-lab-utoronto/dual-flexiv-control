"""Offline evaluation recording with a synthetic arm and the local hold policy."""

import threading
import time
from contextlib import ExitStack
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from dual_flexiv_control import configs
from dual_flexiv_control.brain import Brain
from dual_flexiv_control.collection import recorder
from dual_flexiv_control.policy import EvalNode
from dual_flexiv_control.proprio import streams_to_specs
from dual_flexiv_control.streams.registry import StreamRegistry
from dual_flexiv_control.streams.stream import StreamWriter

pq = pytest.importorskip("pyarrow.parquet")


def test_eval_saves_temperature_and_force_between_policy_frames(tmp_path, monkeypatch):
    run_id = uuid4().hex
    registry = StreamRegistry(tmp_path, run_id)
    control = configs.ControlCfg(
        kind="qpos", command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"]
    )
    streams = {
        name: configs.StreamCfg(dim=dim, rate_hz=200.0, capacity=32, dummy=True)
        for name, dim in (("q", 7), ("temperature", 7), ("ft_sensor_raw", 6))
    }
    node = EvalNode(
        task=configs.TaskCfg(
            language_instruction="Hold", eval=configs.EvalCfg(num_timesteps=2)
        ),
        runtime=configs.RuntimeCfg(runtime_dir=str(tmp_path), sim=True, phase="eval"),
        policy=configs.PolicyCfg(kind="hold", control=control),
        brain=configs.BrainCfg(attach_timeout_s=0.5),
        recording=configs.RecordingCfg(root=str(tmp_path), video=False),
        run_id=run_id,
        arms={"left": configs.ArmCfg(streams=streams, control=control, control_enabled=False)},
        cameras={},
        factr=None,
    )
    sink = Mock(dataset_dir=str(tmp_path), last_saved_episode=None)
    sink.dataset.meta.total_episodes = 0
    create_sink = Mock(return_value=sink)
    monkeypatch.setattr(recorder, "LeRobotRecorder", create_sink)

    # Publish at the first frame boundary and then 13 more 200 Hz samples
    # before the second observation, with no wall-clock timing dependency.
    timestamps = time.monotonic_ns() + np.arange(14) * 5_000_000
    signals = {
        "left/q": np.zeros((14, 7)),
        "left/temperature": 30 + np.arange(14 * 7).reshape(14, 7) / 100,
        "left/ft_sensor_raw": np.arange(14 * 6).reshape(14, 6) / 10,
    }
    batches = iter((range(1), range(1, 14)))
    observe = Brain.observe
    writers = {}

    def observe_with_samples(brain):
        for index in next(batches):
            for name, values in signals.items():
                writers[name].write(values[index], t_ns=timestamps[index])
        return observe(brain)

    monkeypatch.setattr(Brain, "observe", observe_with_samples)
    with ExitStack() as cleanup:
        for spec in streams_to_specs("left", streams):
            writer = StreamWriter.create(spec, run_id, registry)
            cleanup.callback(writer.unlink)
            cleanup.callback(writer.close)
            writers[spec.name] = writer
        node.run(threading.Event())

    assert create_sink.call_args.kwargs["dataset_kind"] == "eval"
    features = create_sink.call_args.args[2]
    assert features["eval.controller_action.left"]["shape"] == (14,)
    assert features["eval.commanded.left"]["shape"] == (1,)
    assert not any("temperature" in key for key in features)
    frames = [call.args[0] for call in sink.add_frame.call_args_list]
    assert len(frames) == 2
    for frame, index in zip(frames, (0, 13)):
        assert frame["observation.state"].shape == (7,)
        assert frame["action"].shape == (8,)
        np.testing.assert_array_equal(frame["eval.controller_action.left"], np.zeros(14))
        np.testing.assert_array_equal(frame["eval.commanded.left"], [0])
        assert not any("temperature" in key for key in frame)
        np.testing.assert_array_equal(
            frame["viz.left.ft_sensor_raw"], signals["left/ft_sensor_raw"][index]
        )

    sink.save_episode.assert_called_once()
    episode = sink.save_episode.call_args.args[0]["full_rate_proprio"]
    assert episode["lerobot_fps"] == 15.0
    rows = pq.read_table(tmp_path / episode["path"] / "samples.parquet").to_pylist()
    for name, values in signals.items():
        samples = [row for row in rows if row["stream"] == name]
        assert [row["timestamp_ns"] for row in samples] == timestamps.tolist()
        np.testing.assert_array_equal([row["values"] for row in samples], values)
