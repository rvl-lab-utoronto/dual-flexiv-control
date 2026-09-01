"""Hardware-free tests for the eval path.

The ObservationBuilder, DFCStateActionLayout, and endpoint adapters are pure. The EvalLoop
is exercised with a fake Brain and a scripted Policy, so no shared memory, no
policy server is needed, and no ``msgpack`` codec is needed (the
msgpack round-trip test skips if ``msgpack`` is absent).
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose
from hydra import initialize_config_module
from omegaconf import OmegaConf

from dual_flexiv_control.collection import FrameBuilder
from dual_flexiv_control.cameras import view_shape
from dual_flexiv_control.configs import register_configs
from dual_flexiv_control.policy import DFCStateActionLayout
from dual_flexiv_control.policy import EvalLoop
from dual_flexiv_control.policy import EvalNode
from dual_flexiv_control.policy import EvalFrameBuilder
from dual_flexiv_control.policy import ObservationBuilder
from dual_flexiv_control.policy import PolicyError
from dual_flexiv_control.policy import build_policy
from dual_flexiv_control.policy import build_adapter
from dual_flexiv_control.policy import eval_repo_id
from dual_flexiv_control.policy import load_demo_initial_joint_positions
from dual_flexiv_control.policy.loop import _configured_visualization_stream_names
from dual_flexiv_control.policy.recording import LiveVisualizationSidecar
from dual_flexiv_control.streams.ring import Samples
from dual_flexiv_control.visualization import default_stream_names


def _config(*overrides: str):
    # Pin the full two-arm setup explicitly so this fixture is independent of the
    # shipped default.
    register_configs()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=["rig=bimanual", *overrides])
    return OmegaConf.to_object(cfg)


def _samples(vec, dtype=np.float64) -> Samples:
    data = np.asarray(vec, dtype=dtype).reshape(1, -1)
    return Samples(data=data, t_ns=np.array([1], np.int64), seq=np.array([0], np.int64))


def _empty_samples(dtype=np.float64) -> Samples:
    return Samples(
        data=np.empty((0, 0), dtype=dtype),
        t_ns=np.empty((0,), np.int64),
        seq=np.empty((0,), np.int64),
    )


def _observer(cfg) -> ObservationBuilder:
    observer = ObservationBuilder(
        cfg.arms, cfg.cameras,
        cfg.task.language_instruction, cfg.task.state_signals,
    )
    metadata = {}
    for name in observer.stream_names:
        parts = name.split("/")
        if parts[0] == "cam":
            shape = view_shape(cfg.cameras[parts[1]], parts[2])
            dim, dtype = int(np.prod(shape)), "uint8"
        else:
            stream_cfg = cfg.arms[parts[0]].streams[parts[1]]
            dim, dtype = int(stream_cfg.dim), stream_cfg.dtype
            shape = (dim,)
        metadata[name] = SimpleNamespace(
            dim=dim, dtype=dtype, sample_shape=shape
        )
    observer.bind_stream_metadata(metadata)
    return observer


def _layout(cfg, sides) -> DFCStateActionLayout:
    return DFCStateActionLayout.from_arms(cfg.arms, cfg.task.state_signals, sides)


def _full_observation(cfg):
    """A complete snapshot: q for both arms + every camera frame."""
    obs = {"left/q": _samples(np.arange(7.0)), "right/q": _samples(np.arange(7.0) + 10)}
    for name, cam in cfg.cameras.items():
        for view in cam.views:
            dim = int(np.prod(view_shape(cam, view)))
            obs[f"cam/{name}/{view}"] = _samples(np.zeros(dim, np.uint8), dtype=np.uint8)
    return obs


# --------------------------------------------------------------------------- #
# ObservationBuilder: the canonical (training-frame) observation
# --------------------------------------------------------------------------- #


def test_observation_matches_training_frame_schema():
    cfg = _config()
    ob = _observer(cfg)
    obs = ob.build(_full_observation(cfg))
    assert obs is not None
    assert "action" not in obs
    assert obs["observation.state"].shape == (14,)
    assert obs["task"] == cfg.task.language_instruction
    # Image keys are exactly what collection would record (schema parity).
    fb = FrameBuilder(cfg.arms, [], cfg.cameras,
                      cfg.task.language_instruction, cfg.task.state_signals)
    assert ob.image_keys == fb.image_keys
    assert obs["observation.images.static_left"].shape == (720, 1280, 3)


def test_observation_none_until_streams_warm():
    cfg = _config()
    ob = _observer(cfg)
    snapshot = _full_observation(cfg)
    snapshot["cam/static/left"] = _empty_samples(np.uint8)
    assert ob.build(snapshot) is None


def test_observation_state_slices():
    cfg = _config()
    ob = _observer(cfg)
    obs = ob.build(_full_observation(cfg))
    state = obs["observation.state"]
    np.testing.assert_allclose(state[ob.state_slice("left", "q")], np.arange(7.0))
    np.testing.assert_allclose(state[ob.state_slice("right", "q")], np.arange(7.0) + 10)
    with pytest.raises(KeyError):
        ob.state_slice("left", "tau")  # not among state_signals


# --------------------------------------------------------------------------- #
# DFCStateActionLayout: parity with the collection action feature
# --------------------------------------------------------------------------- #


def test_action_layout_matches_collection_action_schema():
    cfg = _config()
    layout = _layout(cfg, ["left", "right"])
    fb = FrameBuilder(cfg.arms, ["left", "right"], cfg.cameras,
                      cfg.task.language_instruction, cfg.task.state_signals)
    assert layout.names == fb.action_names
    assert layout.dim == fb.action_dim == 16


def test_action_layout_split():
    cfg = _config()
    layout = _layout(cfg, ["left", "right"])
    action = np.arange(16.0)
    targets = layout.split(action)
    np.testing.assert_allclose(targets["left"]["q_d"], np.arange(7.0))
    assert targets["left"]["gripper"] == pytest.approx(7.0)
    np.testing.assert_allclose(targets["right"]["q_d"], np.arange(8.0, 15.0))
    assert targets["right"]["gripper"] == pytest.approx(15.0)
    with pytest.raises(ValueError):
        layout.split(np.zeros(5))


# --------------------------------------------------------------------------- #
# OpenPIEndpointAdapter: request mapping + response parsing
# --------------------------------------------------------------------------- #


def test_openpi_adapter_request_keys():
    cfg = _config()
    obs = _observer(cfg).build(_full_observation(cfg))
    req = build_adapter(cfg.policy).encode_request(obs)
    assert req["prompt"] == cfg.task.language_instruction
    assert req["observation/state"].shape == (14,)
    assert req["observation/images/static_left"].shape == (720, 1280, 3)
    assert "observation/images/static_right" in req


def test_openpi_adapter_image_key_overrides_and_drops():
    cfg = _config()
    cfg.policy.openpi.request.image_keys = {
        "static_left": "observation/front_image",
        "static_right": "",  # checkpoint does not use this view: drop it
    }
    obs = _observer(cfg).build(_full_observation(cfg))
    req = build_adapter(cfg.policy).encode_request(obs)
    assert "observation/front_image" in req
    assert "observation/images/static_left" not in req
    assert "observation/images/static_right" not in req
    assert req["prompt"] == cfg.task.language_instruction


def test_openpi_adapter_actions_parsing():
    cfg = _config()
    adapter = build_adapter(cfg.policy)
    chunk = adapter.decode_actions({"actions": np.ones((5, 16))})
    assert chunk.shape == (5, 16)
    single = adapter.decode_actions({"actions": np.zeros(16)})  # single action -> chunk of one
    assert single.shape == (1, 16)
    with pytest.raises(PolicyError):
        adapter.decode_actions({"wrong_key": np.ones((5, 16))})


def test_unknown_adapter_rejected():
    cfg = _config()
    cfg.policy.adapter = "nonsense"
    with pytest.raises(ValueError):
        build_adapter(cfg.policy)


# --------------------------------------------------------------------------- #
# OpenPIEndpointAdapter: stock ALOHA wire contract + YAML-owned Flexiv mapping
# --------------------------------------------------------------------------- #


def test_aloha_adapter_request_drops_zero_based_l2_r2():
    cfg = _config("policy=pi05_aloha")
    obs = _observer(cfg).build(_full_observation(cfg))
    obs["observation.images.static_left"][0, 0] = [1, 2, 3]

    req = build_adapter(cfg.policy).encode_request(obs)

    assert set(req) == {"state", "images", "prompt"}
    assert set(req["images"]) == {"cam_high"}
    np.testing.assert_allclose(
        req["state"],
        [0, 1, 3, 4, 5, 6, 0, 10, 11, 13, 14, 15, 16, 0],
    )
    image = req["images"]["cam_high"]
    assert image.shape == (3, 720, 1280)
    assert image.dtype == np.uint8
    assert image.flags.c_contiguous
    np.testing.assert_array_equal(image[:, 0, 0], [1, 2, 3])
    assert req["prompt"] == cfg.task.language_instruction


def test_aloha_adapter_response_expands_to_16d_and_holds_l2_r2():
    cfg = _config("policy=pi05_aloha")
    obs = _observer(cfg).build(_full_observation(cfg))
    adapter = build_adapter(cfg.policy)
    adapter.encode_request(obs)  # caches the measured L2/R2 values used for the hold

    raw = np.vstack([np.arange(14.0), np.arange(14.0) + 100])
    chunk = adapter.decode_actions({"actions": raw})

    expected = np.array([
        [0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 12, 9, 10, 11, 12, 13],
        [100, 101, 2, 102, 103, 104, 105, 106,
         107, 108, 12, 109, 110, 111, 112, 113],
    ])
    np.testing.assert_allclose(chunk, expected)
    assert chunk.shape == (2, 16)


def test_aloha_mapping_requires_observation_before_action_hold():
    cfg = _config("policy=pi05_aloha")
    adapter = build_adapter(cfg.policy)
    with pytest.raises(PolicyError, match="before mapping a DFC observation"):
        adapter.decode_actions({"actions": np.zeros((1, 14))})


# --------------------------------------------------------------------------- #
# AcmeEndpointAdapter: single-arm multipart request mapping + response parsing
# --------------------------------------------------------------------------- #


def test_acme_adapter_request_structure():
    cfg = _config("policy=acme")
    obs = _observer(cfg).build(_full_observation(cfg))
    req = build_adapter(cfg.policy).encode_request(obs)
    assert set(req["images"]) == {
        "exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"
    }
    assert req["images"]["exterior_image_1_left"].shape == (720, 1280, 3)  # static_left
    assert req["images"]["wrist_image_left"].shape == (720, 1280, 3)       # static_left
    # qpos is the LEFT arm's 7 joints sliced out of the 14-dim state.
    np.testing.assert_allclose(req["lowdim"]["qpos"], np.arange(7.0))
    assert req["lowdim"]["qpos"].shape == (7,)
    assert req["form"]["prompt"] == cfg.task.language_instruction
    assert req["form"]["obs_steps"] == 1


def test_acme_schema_qpos_slice_selects_right_arm():
    cfg = _config("policy=acme", "policy.qpos_slice=[7,14]")
    obs = _observer(cfg).build(_full_observation(cfg))
    req = build_adapter(cfg.policy).encode_request(obs)
    np.testing.assert_allclose(req["lowdim"]["qpos"], np.arange(7.0) + 10)


def test_acme_schema_missing_camera_view_raises():
    cfg = _config("policy=acme")
    cfg.policy.acme_image_keys = {"wrist_image_left": "nonexistent_cam"}
    obs = _observer(cfg).build(_full_observation(cfg))
    with pytest.raises(PolicyError):
        build_adapter(cfg.policy).encode_request(obs)


def test_acme_adapter_actions_parsing():
    cfg = _config("policy=acme")
    adapter = build_adapter(cfg.policy)
    # (B, H, 8) batched -> the single item's (H, 8) chunk.
    chunk = adapter.decode_actions({"action": np.ones((1, 10, 8)), "success": True})
    assert chunk.shape == (10, 8)
    # (H, 8) already unbatched passes through.
    assert adapter.decode_actions({"action": np.zeros((4, 8))}).shape == (4, 8)
    with pytest.raises(PolicyError):
        adapter.decode_actions({"action": np.ones((2, 10, 8))})  # B != 1
    with pytest.raises(PolicyError):
        adapter.decode_actions({"wrong_key": np.ones((10, 8))})


def test_acme_transport_encodes_torch_and_npz():
    pytest.importorskip("torch")
    pytest.importorskip("requests")
    from dual_flexiv_control.policy.client import AcmeHttpTransport

    cfg = _config("policy=acme")
    obs = _observer(cfg).build(_full_observation(cfg))
    payload = build_adapter(cfg.policy).encode_request(obs)
    # Encode without constructing (no server contacted): exercises the wire format.
    transport = AcmeHttpTransport.__new__(AcmeHttpTransport)
    import torch

    transport._torch = torch
    files = transport._encode_files(payload)
    assert set(files) == {
        "exterior_image_1_left", "exterior_image_2_left", "wrist_image_left", "lowdim_data"
    }
    # Image part round-trips to a (B, T, C, H, W) uint8 tensor.
    import io

    name, data, _ = files["exterior_image_1_left"]
    assert name.endswith(".pt")
    tensor = torch.load(io.BytesIO(data))
    assert tuple(tensor.shape) == (1, 1, 3, 720, 1280)
    assert tensor.dtype == torch.uint8
    # lowdim npz carries qpos as (B, T, D).
    npz = np.load(io.BytesIO(files["lowdim_data"][1]))
    assert npz["qpos"].shape == (1, 1, 7)


# --------------------------------------------------------------------------- #
# msgpack-numpy wire format (openpi-compatible)
# --------------------------------------------------------------------------- #


def test_msgpack_numpy_roundtrip():
    msgpack = pytest.importorskip("msgpack")
    from dual_flexiv_control.policy.client import pack_array
    from dual_flexiv_control.policy.client import unpack_array

    payload = {
        "observation/state": np.linspace(0, 1, 14, dtype=np.float32),
        "observation/images/wrist_left": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        "prompt": "do the task",
    }
    packed = msgpack.packb(payload, default=pack_array)
    out = msgpack.unpackb(packed, object_hook=unpack_array)
    assert out["prompt"] == "do the task"
    for key in ("observation/state", "observation/images/wrist_left"):
        np.testing.assert_array_equal(out[key], payload[key])
        assert out[key].dtype == payload[key].dtype


# --------------------------------------------------------------------------- #
# HoldPolicy: serverless stand-still
# --------------------------------------------------------------------------- #


def test_hold_policy_repeats_measured_q():
    cfg = _config()
    cfg.policy.kind = "hold"
    ob = _observer(cfg)
    layout = _layout(cfg, ["left", "right"])
    policy = build_policy(cfg.policy, layout, ob)
    obs = ob.build(_full_observation(cfg))
    chunk = policy.infer(obs)
    assert chunk.ndim == 2 and chunk.shape[1] == layout.dim
    targets = layout.split(chunk[0])
    np.testing.assert_allclose(targets["left"]["q_d"], np.arange(7.0))
    np.testing.assert_allclose(targets["right"]["q_d"], np.arange(7.0) + 10)
    assert targets["left"]["gripper"] == 0.0


def test_build_policy_rejects_unknown_kind():
    cfg = _config()
    cfg.policy.kind = "nonsense"
    with pytest.raises(ValueError):
        build_policy(cfg.policy, _layout(cfg, ["left"]), _observer(cfg))


class _PassthroughAdapter:
    def encode_request(self, obs):
        return {"obs": obs}

    def decode_actions(self, response):
        return np.zeros((2, 3))


class _FakeTransport:
    def __init__(self):
        self.fail = False

    def infer(self, payload):
        if self.fail:
            raise PolicyError("server down")
        return {"actions": []}

    def close(self):
        pass


def test_remote_policy_emits_comm_events():
    """SENT then RECV per request (matching seq); a failed request emits ERROR."""
    from dual_flexiv_control.policy.client import COMM_ERROR
    from dual_flexiv_control.policy.client import COMM_RECV
    from dual_flexiv_control.policy.client import COMM_SENT
    from dual_flexiv_control.policy.client import RemotePolicy

    events = []
    transport = _FakeTransport()
    policy = RemotePolicy(
        _PassthroughAdapter(), transport,
        on_comm=lambda kind, seq, elapsed: events.append((kind, seq, elapsed)),
    )
    policy.infer({})
    assert [(k, s) for k, s, _ in events] == [(COMM_SENT, 1), (COMM_RECV, 1)]
    assert events[0][2] == 0.0 and events[1][2] >= 0.0

    transport.fail = True
    with pytest.raises(PolicyError):
        policy.infer({})
    assert [(k, s) for k, s, _ in events[2:]] == [(COMM_SENT, 2), (COMM_ERROR, 2)]


def test_remote_policy_comm_hook_failure_is_not_fatal():
    from dual_flexiv_control.policy.client import RemotePolicy

    def broken_hook(kind, seq, elapsed):
        raise RuntimeError("viz exploded")

    policy = RemotePolicy(_PassthroughAdapter(), _FakeTransport(), on_comm=broken_hook)
    chunk = policy.infer({})  # must not raise
    assert chunk.shape == (2, 3)


# --------------------------------------------------------------------------- #
# EvalLoop: end-to-end with fakes
# --------------------------------------------------------------------------- #


class _FakeBrain:
    def __init__(self, cfg):
        self._cfg = cfg
        self.commands = []
        self.gripper_commands = []

    def observe(self):
        return _full_observation(self._cfg)

    def command(self, side, setpoint):
        self.commands.append((side, np.asarray(setpoint)))

    def command_gripper(self, side, value):
        self.gripper_commands.append((side, float(value)))


class _ScriptedPolicy:
    """Returns a fixed (horizon, dim) chunk; optionally fails the first N calls."""

    def __init__(self, dim, horizon=4, fail_first=0):
        self.dim = dim
        self.horizon = horizon
        self.fail_first = fail_first
        self.calls = 0

    def infer(self, obs):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise PolicyError("scripted failure")
        return np.tile(np.arange(self.dim, dtype=np.float64), (self.horizon, 1))

    def close(self):
        pass


class _StopAfter:
    """Stop event that trips after N `is_set` checks (bounds the loop)."""

    def __init__(self, n):
        self._n = n

    def is_set(self):
        self._n -= 1
        return self._n < 0

    def set(self):
        self._n = 0


def test_eval_loop_records_every_executed_chunk_step():
    """Recording snapshots each executed action, including open-loop chunk rows."""
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def __init__(self):
            self.observations = 0

        def observe(self):
            self.observations += 1
            return {"sequence": self.observations}

        def command(self, side, setpoint):
            raise AssertionError("dry-run loop must not command an arm")

    class Observer:
        def build(self, snapshot):
            return {
                "observation.state": np.zeros(14, dtype=np.float32),
                "task": "test",
                "sequence": snapshot["sequence"],
            }

        def missing(self, snapshot):
            return []

    brain = Brain()
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    recorded = []
    recorded_with_snapshots = []
    loop = EvalLoop(
        brain,
        Observer(),
        policy,
        layout,
        control_arms={},
        frequency_hz=1000,
        num_timesteps=4,
        on_step=lambda *values: recorded.append(values),
        horizon_arms={},
        on_step_snapshot=lambda *values: recorded_with_snapshots.append(values),
    )

    loop.run(_StopAfter(100))

    assert brain.observations == len(recorded) == 4
    assert all(len(values) == 6 for values in recorded)
    assert len(recorded_with_snapshots) == 4
    assert all(len(values) == 7 for values in recorded_with_snapshots)
    assert [values[6]["sequence"] for values in recorded_with_snapshots] == [1, 2, 3, 4]
    assert [values[5] for values in recorded] == [0, 1, 2, 0]
    assert [values[4] for values in recorded] == [1, 1, 1, 2]
    np.testing.assert_array_equal(recorded[0][3], np.arange(layout.dim))


def test_eval_loop_smooths_actions_across_chunks_with_rollout_scoped_ema():
    """The first action seeds the EMA; later rows and replans share its state.

    Raw chunk endpoints remain untouched for prediction inspection, while the
    action handed to execution/recording is the filtered canonical row.
    """
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def __init__(self):
            self.commands = []
            self.gripper_commands = []

        def observe(self):
            return {}

        def command(self, side, setpoint):
            self.commands.append((side, setpoint.copy()))

        def command_gripper(self, side, value):
            self.gripper_commands.append((side, float(value)))

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    class ChunkPolicy:
        def __init__(self):
            self.chunks = [
                np.vstack((np.zeros(layout.dim), np.full(layout.dim, 10.0))),
                np.full((1, layout.dim), -10.0),
            ]

        def infer(self, observation):
            return self.chunks.pop(0)

    brain = Brain()
    recorded = []
    qpos_control = SimpleNamespace(
        kind="qpos",
        command={"q_d": 7, "dq_d": 7},
        streamed=["q_d", "dq_d"],
    )
    loop = EvalLoop(
        brain,
        Observer(),
        ChunkPolicy(),
        layout,
        control_arms={"left": SimpleNamespace(control=qpos_control)},
        horizon_arms={},
        frequency_hz=1000.0,
        num_timesteps=3,
        action_ema_beta=0.95,
        on_step=lambda *values: recorded.append(values),
    )

    loop.run(_StopAfter(100))

    executed = np.stack([values[1] for values in recorded])
    gripper_indices = [layout.gripper_index(side) for side in layout.sides]
    primary_indices = [i for i in range(layout.dim) if i not in gripper_indices]
    np.testing.assert_allclose(executed[0], 0.0)
    np.testing.assert_allclose(executed[1, primary_indices], 0.5)
    np.testing.assert_allclose(executed[2, primary_indices], -0.025)
    # Repeat is the execution ground truth: grippers are thresholded after the
    # continuous EMA, and eval records the canonical action actually dispatched.
    np.testing.assert_allclose(executed[:, gripper_indices], 0.0)
    np.testing.assert_allclose(recorded[0][3], 10.0)  # raw first-chunk endpoint
    np.testing.assert_allclose(recorded[2][3], -10.0)  # raw second-chunk endpoint
    assert [side for side, _command in brain.commands] == ["left"] * 3
    assert [side for side, _value in brain.gripper_commands] == ["left"] * 3
    np.testing.assert_allclose(
        [value for _side, value in brain.gripper_commands],
        [0.0, 0.0, 0.0],
    )
    np.testing.assert_allclose(
        np.stack([command[:7] for _side, command in brain.commands]),
        np.array([[0.0] * 7, [0.5] * 7, [-0.025] * 7]),
    )


def test_eval_moves_to_task_home_before_first_policy_inference():
    layout = DFCStateActionLayout.bimanual_qpos()
    target = np.linspace(-0.3, 0.3, 7)
    events = []

    class Brain:
        def __init__(self):
            self.q = np.zeros(7)
            self.commands = []

        def latest(self, name):
            assert name == "left/q"
            return _samples(self.q)

        def observe(self):
            return {}

        def command(self, side, setpoint):
            command = np.asarray(setpoint).copy()
            events.append(("command", command))
            self.commands.append((side, command))
            self.q = command[:7].copy()  # simulated follower reaches each target

        def command_gripper(self, side, value):
            pass

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    class Policy:
        def infer(self, observation):
            events.append(("infer", None))
            return np.zeros((1, layout.dim))

    control = SimpleNamespace(
        kind="qpos",
        command={"q_d": 7, "dq_d": 7},
        streamed=["q_d", "dq_d"],
    )
    brain = Brain()
    loop = EvalLoop(
        brain,
        Observer(),
        Policy(),
        layout,
        control_arms={"left": SimpleNamespace(control=control)},
        horizon_arms={},
        frequency_hz=1000.0,
        num_timesteps=1,
        initial_q={"left": target},
        initial_pose_settle_s=0.0,
    )

    loop.run(_StopAfter(100))

    assert [kind for kind, _value in events[:2]] == ["command", "infer"]
    np.testing.assert_allclose(events[0][1][:7], target)
    assert loop.timesteps_done == 1


def test_load_demo_initial_joint_positions_selects_random_episode_first_frame(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    repo_id = "dfc/start_pose"
    dataset = tmp_path / "dfc" / "start_pose"
    (dataset / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (dataset / "data" / "chunk-000").mkdir(parents=True)
    names = [
        *(f"left.q.{joint}" for joint in range(7)),
        *(f"right.q.{joint}" for joint in range(7)),
    ]
    (dataset / "meta" / "info.json").write_text(json.dumps({
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "observation.state": {
                "dtype": "float32", "shape": [14], "names": names,
            },
        },
    }))
    pq.write_table(
        pa.table({
            "episode_index": [1, 0],
            "data/chunk_index": [0, 0],
            "data/file_index": [3, 7],
        }),
        dataset / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table({
            "observation.state": [np.full(14, 50.0).tolist()],
            "episode_index": [1],
            "frame_index": [0],
        }),
        dataset / "data" / "chunk-000" / "file-003.parquet",
    )
    first = np.r_[np.arange(7.0), np.arange(7.0) + 10.0]
    pq.write_table(
        pa.table({
            # Deliberately store frame 1 first: selection must use frame_index.
            "observation.state": [(first + 100.0).tolist(), first.tolist()],
            "episode_index": [0, 0],
            "frame_index": [1, 0],
        }),
        dataset / "data" / "chunk-000" / "file-007.parquet",
    )

    class SelectEpisode:
        def __init__(self, episode_index):
            self.episode_index = episode_index

        def choice(self, episodes):
            return next(
                row for row in episodes
                if int(row["episode_index"]) == self.episode_index
            )

    selected0 = load_demo_initial_joint_positions(
        str(tmp_path), repo_id, rng=SelectEpisode(0)
    )
    selected1 = load_demo_initial_joint_positions(
        str(tmp_path), repo_id, rng=SelectEpisode(1)
    )

    assert (selected0.episode_index, selected0.frame_index) == (0, 0)
    np.testing.assert_array_equal(selected0.q["left"], np.arange(7.0))
    np.testing.assert_array_equal(selected0.q["right"], np.arange(7.0) + 10.0)
    assert (selected1.episode_index, selected1.frame_index) == (1, 0)
    np.testing.assert_array_equal(selected1.q["left"], np.full(7, 50.0))


def test_eval_node_uses_task_home_without_reading_demo_dataset(tmp_path):
    cfg = _config()
    cfg.recording.root = str(tmp_path)
    cfg.task.collection.repo_id = "dfc/dataset-that-does-not-exist"
    node = EvalNode(
        cfg.task, cfg.runtime, cfg.policy, cfg.brain, cfg.recording,
        "run", cfg.arms, cfg.cameras, factr=cfg.factr,
    )
    assert node.gripper_closed_threshold == pytest.approx(
        cfg.skill.gripper_closed_threshold
    )
    np.testing.assert_array_equal(
        node.initial_q["left"], cfg.task.collection.start_qpos["left"]
    )
    np.testing.assert_array_equal(
        node.initial_q["right"], cfg.task.collection.start_qpos["right"]
    )
    assert "left/dq" in node.live_visualization_stream_names
    assert "factr/left" in node.live_visualization_stream_names
    assert (
        "factr/telemetry/left/model_q_rad"
        in node.live_visualization_stream_names
    )
    assert "cam/static/depth" not in node.live_visualization_stream_names
    assert not any(
        name.startswith("eval/") for name in node.live_visualization_stream_names
    )


def test_eval_frame_keeps_raw_prediction_and_posted_controller_action():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Observer:
        def recording_features(self):
            return {
                "observation.state": {
                    "dtype": "float32",
                    "shape": (14,),
                    "names": layout.state_names,
                }
            }

    control = SimpleNamespace(
        command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"]
    )
    builder = EvalFrameBuilder(
        Observer(), layout, {"left": SimpleNamespace(control=control)}
    )
    features = builder.features()
    action = np.arange(layout.dim, dtype=float)
    raw = action + 100
    controller = np.arange(14, dtype=float) + 200

    frame = builder.build(
        {"observation.state": np.zeros(14), "task": "test"},
        action,
        {"left": controller},
        raw,
        inference_index=3,
        chunk_step=2,
    )

    assert features["eval.raw_prediction"]["shape"] == (layout.dim,)
    assert features["eval.controller_action.left"]["shape"] == (14,)
    np.testing.assert_array_equal(frame["action"], action)
    np.testing.assert_array_equal(frame["eval.raw_prediction"], raw)
    np.testing.assert_array_equal(frame["eval.controller_action.left"], controller)
    assert frame["eval.commanded.left"][0] == 1


def test_eval_frame_records_live_visualization_streams_and_timestamps():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Observer:
        def recording_features(self):
            return {
                "observation.state": {
                    "dtype": "float32",
                    "shape": (14,),
                    "names": layout.state_names,
                },
                "observation.images.static": {
                    "dtype": "image",
                    "shape": (2, 2, 3),
                    "names": ["height", "width", "channels"],
                },
            }

    metadata = {
        "left/dq": SimpleNamespace(sample_shape=(2,), dtype="float64"),
        "factr/left": SimpleNamespace(sample_shape=(3,), dtype="float64"),
        "cam/static/left": SimpleNamespace(
            sample_shape=(2, 2, 3), dtype="uint8"
        ),
        "cam/static/depth": SimpleNamespace(
            sample_shape=(2, 2), dtype="float32"
        ),
    }
    builder = EvalFrameBuilder(
        Observer(),
        layout,
        {},
        live_stream_metadata=metadata,
        live_stream_aliases={
            "cam/static/left": "observation.images.static",
        },
        eval_stream_shapes={
            "eval/left/raw_prediction": (8,),
            "eval/policy_comm": (3,),
        },
    )

    features = builder.features()
    assert features["viz.left.dq"]["shape"] == (2,)
    assert features["viz.left.dq"]["dtype"] == "float64"
    assert features["viz.cam.static.depth"]["shape"] == (2, 2)
    assert "viz.cam.static.left" not in features  # canonical RGB alias, no duplicate
    assert features["viz.eval.policy_comm"]["shape"] == (3,)
    manifest = builder.live_stream_manifest()["streams"]
    assert manifest["cam/static/left"]["feature"] == "observation.images.static"
    assert manifest["cam/static/left"]["feature_is_alias"] is True

    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    frame = builder.build(
        {"observation.state": np.zeros(14, dtype=np.float32),
         "observation.images.static": image,
         "task": "test"},
        np.zeros(layout.dim),
        {},
        np.ones(layout.dim),
        inference_index=1,
        chunk_step=0,
        live_snapshot={
            "left/dq": _samples([1.0, 2.0]),
            "factr/left": _empty_samples(),
            "cam/static/left": _samples(np.arange(12), np.uint8),
            "cam/static/depth": _samples(np.arange(4), np.float32),
        },
        live_values={
            "eval/left/raw_prediction": (np.arange(8), 7),
            "eval/policy_comm": (np.array([2.0, 1.0, 0.25]), 9),
        },
        tick_timestamp_ns=11,
    )

    np.testing.assert_array_equal(frame["viz.left.dq"], [1.0, 2.0])
    np.testing.assert_array_equal(
        frame["viz.cam.static.depth"], np.arange(4).reshape(2, 2)
    )
    np.testing.assert_array_equal(frame["viz.factr.left"], np.zeros(3))
    assert frame["viz_meta.factr.left.valid"][0] == 0
    assert frame["viz_meta.cam.static.left.valid"][0] == 1
    assert frame["viz_meta.eval.policy_comm.timestamp_ns"][0] == 9
    assert frame["viz.tick_timestamp_ns"][0] == 11
    np.testing.assert_array_equal(frame["observation.images.static"], image)
    from lerobot.datasets.feature_utils import validate_frame

    validate_frame(frame, features)


def test_eval_selects_every_configured_live_visualization_producer_stream():
    arms = {
        "left": SimpleNamespace(
            streams={name: object() for name in (
                "q", "dq", "tau", "tau_ext", "tau_interact", "ft_sensor_raw",
                "wrench", "eef", "eef_vel",
            )},
            gripper=SimpleNamespace(enabled=True),
        )
    }
    cameras = {
        "static": SimpleNamespace(views=["left", "right", "depth"]),
    }
    factr = SimpleNamespace(servers={"left": SimpleNamespace()})

    names = _configured_visualization_stream_names(arms, cameras, factr)
    expected = {
        name for name in default_stream_names(
            sides=("left",), camera_names=("static",)
        )
        if not name.startswith("eval/")
    }

    assert set(names) == expected
    assert "left/q" in names
    assert "left/gripper" in names
    assert "factr/left" in names
    assert "factr/raw/left" in names
    assert "factr/telemetry/left/model_q_rad" in names
    assert "factr/telemetry/left/leader_torque_gain" in names
    assert "cam/static/left" in names
    assert "cam/static/depth" in names
    assert "cam/static/right" not in names  # not consumed by either live viz backend


def test_eval_depth_sidecar_is_uint16_ffv1_aligned_and_rollback_safe(tmp_path):
    name = "cam/static/depth"
    metadata = {
        name: SimpleNamespace(sample_shape=(2, 3), dtype="float32"),
    }
    sidecar = LiveVisualizationSidecar(tmp_path, 4, metadata, "run/test")
    first = np.array(
        [[0.0, 0.125, np.nan], [np.inf, -1.0, 1234.5]], dtype=np.float32
    )
    removed = np.full((2, 3), 9.9, dtype=np.float32)
    final = np.arange(6, dtype=np.float32).reshape(2, 3)

    sidecar.add_frame({name: _samples(first, np.float32)}, 10)
    sidecar.add_frame({name: _samples(removed, np.float32)}, 20)
    sidecar.rollback_last_frame()
    sidecar.add_frame({name: _samples(final, np.float32)}, 30)
    sidecar.add_frame({}, 40)
    relative = sidecar.commit()

    episode_dir = tmp_path / relative
    manifest = json.loads((episode_dir / "manifest.json").read_text())
    stream = manifest["streams"][name]
    assert manifest["format"] == "dfc.live_visualization.v2"
    assert manifest["episode_index"] == 4
    assert manifest["frames"] == 3
    assert manifest["tick_timestamps_ns"] == [10, 30, 40]
    assert stream["timestamps_ns"] == [1, 1, -1]
    assert stream["valid"] == [True, True, False]
    assert stream["codec"] == "ffv1"
    assert stream["stored_dtype"] == "uint16"
    assert stream["stored_units"] == "millimetres"
    assert stream["scale_to_metres"] == pytest.approx(0.001)

    result = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(episode_dir / stream["file"]),
            "-f", "rawvideo", "-pix_fmt", "gray16le", "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    decoded = list(
        np.frombuffer(result.stdout, dtype="<u2").reshape(-1, 2, 3)
    )
    assert len(decoded) == 3
    np.testing.assert_array_equal(
        decoded[0], [[0, 125, 0], [0, 0, 0]]
    )
    np.testing.assert_array_equal(
        decoded[1], [[0, 1000, 2000], [3000, 4000, 5000]]
    )
    np.testing.assert_array_equal(decoded[2], np.zeros((2, 3), np.uint16))


def _loop(cfg, brain, policy, layout, num_timesteps, replan_steps=0):
    return EvalLoop(
        brain, _observer(cfg), policy, layout,
        control_arms={"left": cfg.arms["left"]},
        frequency_hz=1000.0, num_timesteps=num_timesteps, replan_steps=replan_steps,
    )


def test_loop_executes_chunk_and_replans():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=6, replan_steps=2)
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 6
    assert policy.calls == 3          # 2 executed actions per inference
    assert len(brain.commands) == 6
    assert brain.gripper_commands == [("left", 1.0)] * 6
    side, setpoint = brain.commands[0]
    assert side == "left"
    assert setpoint.shape == (14,)    # qpos: q_d(7) + dq_d(7)
    np.testing.assert_allclose(setpoint[:7], np.arange(7.0))   # q_d from the action
    np.testing.assert_allclose(setpoint[7:], 0.0)              # dq_d zeroed


def test_action_layout_is_control_kind_aware():
    # Each arm's control kind sets its action space (primary field + width).
    for kind, field, dim in [("qvel", "dq_d", 7), ("eef_vel", "twist_d", 6),
                             ("end_effector", "pose_d", 7), ("force", "wrench_d", 6)]:
        cfg = _config(f"control@policy.control={kind}")
        layout = _layout(cfg, ["left"])
        assert layout.field("left") == field
        assert layout.dim == dim + 1                         # primary + gripper
        assert layout.names[0] == f"left.{field}.0"
        assert layout.names[-1] == "left.gripper"
        split = layout.split(np.arange(float(layout.dim)))
        np.testing.assert_allclose(split["left"][field], np.arange(float(dim)))


def test_loop_executes_qvel_and_zero_fills_nothing():
    cfg = _config("control@policy.control=qvel")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0).run(_StopAfter(100))
    _, setpoint = brain.commands[0]
    assert setpoint.shape == (7,)                             # streamed [dq_d]
    np.testing.assert_allclose(setpoint, np.arange(7.0))      # dq_d = policy primary


def test_loop_executes_end_effector_zeros_feedforward_twist():
    cfg = _config("control@policy.control=end_effector")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0).run(_StopAfter(100))
    _, setpoint = brain.commands[0]
    assert setpoint.shape == (13,)                            # streamed [pose_d, twist_d]
    np.testing.assert_allclose(setpoint[:7], np.arange(7.0))  # pose_d from action
    np.testing.assert_allclose(setpoint[7:], 0.0)             # twist_d feedforward = 0


def test_loop_force_holds_measured_pose_from_eef():
    cfg = _config("control@policy.control=force")
    layout = _layout(cfg, ["left"])
    measured_pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])

    class _BrainWithEef(_FakeBrain):
        def observe(self):
            snap = _full_observation(self._cfg)
            snap["left/eef"] = _samples(measured_pose)        # arm's measured TCP pose
            return snap

    brain = _BrainWithEef(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0).run(_StopAfter(100))
    _, setpoint = brain.commands[0]
    assert setpoint.shape == (13,)                            # streamed [wrench_d, pose_d]
    np.testing.assert_allclose(setpoint[:6], np.arange(6.0))  # wrench_d = policy primary
    np.testing.assert_allclose(setpoint[6:], measured_pose)   # pose_d held at measured


def test_loop_force_holds_command_when_pose_unavailable():
    # No eef stream in the snapshot -> can't build a force setpoint -> hold (no command),
    # rather than silently commanding a zero pose.
    cfg = _config("control@policy.control=force")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)                                   # snapshot has no left/eef
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop.run(_StopAfter(100))
    assert brain.commands == []


def test_loop_consumes_full_chunk_when_replan_zero():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=8, replan_steps=0)
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 8
    assert policy.calls == 2


def test_loop_holds_on_policy_error_then_recovers():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4, fail_first=2)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=4)
    loop.run(_StopAfter(100))
    # Failed inferences hold (no command, timestep not counted), then recover.
    assert loop.timesteps_done == 4
    assert len(brain.commands) == 4
    assert policy.calls == 3  # 2 failures + 1 success


def test_loop_surfaces_persistent_policy_error_after_retry_budget():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4, fail_first=10)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=4)

    with pytest.raises(PolicyError, match="3 consecutive times") as error:
        loop.run(_StopAfter(100))

    assert "scripted failure" in str(error.value)
    assert policy.calls == 3
    assert brain.commands == []


def test_loop_policy_error_budget_resets_after_success():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)

    class AlternatingPolicy(_ScriptedPolicy):
        def infer(self, obs):
            self.calls += 1
            if self.calls % 2:
                raise PolicyError("intermittent failure")
            return np.tile(
                np.arange(self.dim, dtype=np.float64), (self.horizon, 1)
            )

    policy = AlternatingPolicy(layout.dim, horizon=1)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3)
    loop.run(_StopAfter(100))

    assert loop.timesteps_done == 3
    assert policy.calls == 6


def test_loop_announces_horizon_end_target_per_inference():
    """on_chunk gets the FULL chunk's estimated end state (policy intent), once per
    inference — even when replan_steps executes only a prefix of the chunk."""
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4)
    announced = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=6, replan_steps=2)
    loop._on_chunk = announced.append
    loop.run(_StopAfter(100))
    assert len(announced) == policy.calls == 3
    assert set(announced[0]) == {"left"}
    hk, vec = announced[0]["left"]
    assert hk == "q"
    # scripted chunk rows are all arange(dim): last row's q_d = first 7 values
    np.testing.assert_allclose(vec, np.arange(7.0))


def test_loop_announces_raw_horizon_endpoint_before_conversion():
    layout = DFCStateActionLayout.bimanual_qpos()
    announced = []
    loop = object.__new__(EvalLoop)
    loop.layout = layout
    loop._on_raw_prediction = announced.append
    chunk = np.vstack((
        np.arange(layout.dim, dtype=float),
        np.arange(layout.dim, dtype=float) + 100.0,
    ))

    loop._announce_raw_prediction(chunk)

    assert len(announced) == 1
    np.testing.assert_array_equal(
        announced[0]["left"], np.r_[np.arange(100.0, 107.0), 107.0]
    )
    np.testing.assert_array_equal(
        announced[0]["right"], np.r_[np.arange(108.0, 115.0), 115.0]
    )


def test_loop_announces_integrated_horizon_for_qvel():
    """qvel has no joint target in the chunk: the horizon estimate integrates the
    velocity actions forward from the measured q (Euler, one step per action)."""
    cfg = _config("control@policy.control=qvel")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    announced = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop._on_chunk = announced.append
    loop.run(_StopAfter(100))
    hk, vec = announced[0]["left"]
    assert hk == "q"
    # snapshot's left/q = arange(7); every dq_d row = arange(7); dt = 1/1000
    np.testing.assert_allclose(vec, np.arange(7.0) * (1.0 + 3 * 1e-3))


def test_loop_announces_full_integrated_qvel_trajectory():
    cfg = _config("control@policy.control=qvel")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    trajectories = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop._on_trajectory = trajectories.append
    loop.run(_StopAfter(100))

    kind, path = trajectories[0]["left"]
    assert kind == "q"
    assert path.shape == (3, 7)
    q0 = np.arange(7.0)
    dq = np.tile(np.arange(7.0), (3, 1))
    np.testing.assert_allclose(path, q0 + np.cumsum(dq, axis=0) / 1000.0)


def test_loop_announces_eef_horizon_for_end_effector():
    """Cartesian kinds predict a TCP position, not a joint config: the chunk-end
    pose_d's position is announced tagged \"eef\"."""
    cfg = _config("control@policy.control=end_effector")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    announced = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop._on_chunk = announced.append
    loop.run(_StopAfter(100))
    hk, vec = announced[0]["left"]
    assert hk == "eef"
    np.testing.assert_allclose(vec, np.arange(3.0))  # pose_d = arange(7): [x y z ...]


def test_loop_announces_nothing_for_force():
    """A wrench chunk implies no kinematic displacement: no horizon prediction
    (rather than a fabricated one)."""
    cfg = _config("control@policy.control=force")
    layout = _layout(cfg, ["left"])
    measured_pose = np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])

    class _BrainWithEef(_FakeBrain):
        def observe(self):
            snap = _full_observation(self._cfg)
            snap["left/eef"] = _samples(measured_pose)
            return snap

    brain = _BrainWithEef(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    announced = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop._on_chunk = announced.append
    loop.run(_StopAfter(100))
    assert announced == []


def test_loop_predicts_without_driving_when_no_control_arms():
    """Viz is decoupled from actuation: a dry run (no control-enabled arm) still
    announces horizon predictions for every layout side, but posts no setpoint."""
    cfg = _config()
    layout = _layout(cfg, ["left", "right"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4)
    announced = []
    loop = EvalLoop(
        brain, _observer(cfg), policy, layout,
        control_arms={},
        frequency_hz=1000.0, num_timesteps=4, replan_steps=0,
        on_chunk=announced.append,
        horizon_arms={"left": cfg.arms["left"], "right": cfg.arms["right"]},
    )
    loop.run(_StopAfter(100))
    assert brain.commands == []
    assert set(announced[0]) == {"left", "right"}
    hk, vec = announced[0]["right"]
    assert hk == "q"
    np.testing.assert_allclose(vec, np.arange(8.0, 15.0))  # right q_d slice of arange(16)


def test_loop_survives_failing_horizon_hook():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=4)

    def bad_hook(targets):
        raise RuntimeError("viz exploded")

    loop = _loop(cfg, brain, policy, layout, num_timesteps=4)
    loop._on_chunk = bad_hook
    loop.run(_StopAfter(100))  # must not raise
    assert loop.timesteps_done == 4


def test_loop_rejects_wrong_action_dim():
    cfg = _config()
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(dim=3, horizon=4)  # checkpoint/config mismatch
    loop = _loop(cfg, brain, policy, layout, num_timesteps=4)
    with pytest.raises(ValueError):
        loop.run(_StopAfter(100))


# --------------------------------------------------------------------------- #
# Config composition
# --------------------------------------------------------------------------- #


def test_policy_config_composes():
    cfg = _config()
    assert cfg.policy.name == "openpi"
    assert cfg.policy.kind == "remote"
    assert cfg.policy.adapter == "openpi"
    assert cfg.policy.port == 8000
    assert cfg.policy.action_ema_beta == pytest.approx(0.97)
    assert cfg.task.eval.move_to_home is True
    assert cfg.task.eval.home_tolerance == pytest.approx(0.05)
    assert cfg.task.eval.frequency_hz == pytest.approx(15.0)

    cfg2 = _config(
        "policy.kind=hold", "policy.replan_steps=8", "policy.host=jeju",
        "policy.action_ema_beta=0",
    )
    assert (
        cfg2.policy.kind,
        cfg2.policy.replan_steps,
        cfg2.policy.host,
        cfg2.policy.action_ema_beta,
    ) == ("hold", 8, "jeju", 0.0)


def test_policy_config_rejects_invalid_action_ema_beta():
    from dual_flexiv_control.configs import PolicyCfg

    with pytest.raises(ValueError, match="0 <= beta < 1"):
        PolicyCfg(action_ema_beta=1.0)


def test_eval_repo_defaults_beside_demo_and_can_be_overridden():
    cfg = _config()
    assert eval_repo_id(cfg.task) == f"{cfg.task.collection.repo_id}_eval"
    cfg.task.eval.repo_id = "dfc/custom_evals"
    assert eval_repo_id(cfg.task) == "dfc/custom_evals"


def test_pi05_aloha_policy_config_composes():
    cfg = _config("policy=pi05_aloha")
    assert cfg.policy.adapter == "openpi"
    assert cfg.policy.transport == "websocket"
    assert cfg.policy.host == "192.168.2.101"
    copies = cfg.policy.openpi.request.state.slices
    assert copies[0].source == [0, 1, 3, 4, 5, 6]
    assert copies[1].source == [7, 8, 10, 11, 12, 13]
    holds = cfg.policy.openpi.response.actions.state_holds
    assert holds[0].source == [2]
    assert holds[1].source == [9]
    assert cfg.policy.openpi.response.actions.dim == 16


def test_acme_policy_config_composes():
    cfg = _config("policy=acme")
    assert cfg.policy.adapter == "acme"
    assert cfg.policy.transport == "http"
    assert cfg.policy.port == 53805
    assert cfg.policy.qpos_slice == [0, 7]
    assert cfg.policy.acme_image_keys["exterior_image_1_left"] == "static_left"
    # acme.yaml overrides the wrist slot onto the static cam (default rigs have no
    # wrist camera); the merge keeps the exterior slots from the structured default.
    assert cfg.policy.acme_image_keys["wrist_image_left"] == "static_left"
    assert cfg.policy.acme_image_keys["exterior_image_2_left"] == "static_right"
