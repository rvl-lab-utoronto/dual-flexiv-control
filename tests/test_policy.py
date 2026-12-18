"""Hardware-free tests for the eval path.

The ObservationBuilder, DFCStateActionLayout, and endpoint adapters are pure. The EvalLoop
is exercised with a fake Brain and a scripted Policy, so no shared memory, no
policy server is needed, and no ``msgpack`` codec is needed (the
msgpack round-trip test skips if ``msgpack`` is absent).
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose
from hydra import initialize_config_module
from omegaconf import OmegaConf

from dual_flexiv_control.collection import FrameBuilder
from dual_flexiv_control.brain import Brain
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
from dual_flexiv_control.policy import policy_contract_from_metadata
from dual_flexiv_control.policy import validate_runtime_policy_contract
from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract
from dual_flexiv_control.policy.loop import _configured_visualization_stream_names
from dual_flexiv_control.policy.loop import _recording_stream_names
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


def _samples(vec, dtype=np.float64, t_ns: int = 1) -> Samples:
    data = np.asarray(vec, dtype=dtype).reshape(1, -1)
    return Samples(data=data, t_ns=np.array([t_ns], np.int64), seq=np.array([0], np.int64))


def _empty_samples(dtype=np.float64) -> Samples:
    return Samples(
        data=np.empty((0, 0), dtype=dtype),
        t_ns=np.empty((0,), np.int64),
        seq=np.empty((0,), np.int64),
    )


def _observer(cfg, **kwargs) -> ObservationBuilder:
    observer = ObservationBuilder(
        cfg.arms, cfg.cameras,
        cfg.task.language_instruction, cfg.task.state_signals,
        **kwargs,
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


def test_force_history_is_fixed_size_oldest_to_newest_and_sent_to_openpi():
    cfg = _config("policy=openpi_force_adaln")
    observer = _observer(
        cfg,
        wrench_history_stream="right/wrench",
        wrench_history_frames=15,
        wrench_history_hz=15.0,
    )
    snapshot = _full_observation(cfg)
    wrench = np.arange(15 * 6, dtype=np.float64).reshape(15, 6)
    snapshot["right/wrench"] = Samples(
        data=wrench,
        t_ns=np.arange(15, dtype=np.int64),
        seq=np.arange(15, dtype=np.int64),
    )

    observation = observer.build(snapshot)
    request = build_adapter(cfg.policy).encode_request(observation)

    assert observer.recording_features()["observation.force_history"]["shape"] == (15, 6)
    np.testing.assert_array_equal(request["observation/force_history"], wrench)
    np.testing.assert_array_equal(
        request["observation/force_history_valid"], np.ones(15, dtype=np.bool_)
    )


def test_brain_resamples_high_rate_wrench_over_a_real_one_second_window():
    timestamps = np.arange(200, dtype=np.int64) * 10_000_000  # 100 Hz
    samples = Samples(
        data=np.repeat(np.arange(200, dtype=np.float64)[:, None], 6, axis=1),
        t_ns=timestamps,
        seq=np.arange(200, dtype=np.int64),
    )

    class Reader:
        capacity = 200

        def last(self, count):
            assert count == self.capacity
            return samples

    brain = Brain.__new__(Brain)
    brain._readers = {"right/wrench": Reader()}
    history = brain.resample_history("right/wrench", 15, 15.0)

    assert history.data.shape == (15, 6)
    assert np.all(np.diff(history.t_ns) > 0)
    assert history.t_ns[-1] == timestamps[-1]
    assert 0.92 <= (history.t_ns[-1] - history.t_ns[0]) / 1e9 <= 0.94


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
# CosmosEndpointAdapter: bimanual JSON request + response parsing
# --------------------------------------------------------------------------- #


def test_cosmos_adapter_matches_replug_training_contract():
    cfg = _config("policy=cosmos")
    obs = _observer(cfg).build(_full_observation(cfg))
    request = build_adapter(cfg.policy).encode_request(obs)

    assert set(request) == {
        "task_description",
        "primary_image",
        "left_wrist_image",
        "right_wrist_image",
        "proprio",
        "return_all_query_results",
    }
    assert request["task_description"] == cfg.task.language_instruction
    assert request["proprio"].shape == (14,)
    assert request["proprio"].dtype == np.float32
    assert request["primary_image"].shape == (720, 1280, 3)
    assert request["left_wrist_image"].shape[-1] == 3
    assert request["right_wrist_image"].shape[-1] == 3

    adapter = build_adapter(cfg.policy)
    actions = adapter.decode_actions({"actions": np.zeros((1, 50, 16))})
    assert actions.shape == (50, 16)
    with pytest.raises(PolicyError, match="horizon, 16"):
        adapter.decode_actions({"actions": np.zeros((50, 14))})
    with pytest.raises(PolicyError, match="non-finite"):
        adapter.decode_actions({"actions": np.full((50, 16), np.nan)})


def test_cosmos_json_numpy_codec_roundtrip():
    from dual_flexiv_control.policy.client import _json_numpy_default
    from dual_flexiv_control.policy.client import _json_numpy_object_hook

    payload = {
        "primary_image": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
        "proprio": np.linspace(0, 1, 14, dtype=np.float32),
    }
    decoded = json.loads(
        json.dumps(payload, default=_json_numpy_default),
        object_hook=_json_numpy_object_hook,
    )

    for key in payload:
        np.testing.assert_array_equal(decoded[key], payload[key])
        assert decoded[key].dtype == payload[key].dtype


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


def test_remote_policy_sends_versioned_rtc_envelope():
    from dual_flexiv_control.policy.client import RemotePolicy

    class Transport(_FakeTransport):
        def infer(self, payload):
            self.payload = payload
            return {"actions": []}

    transport = Transport()
    policy = RemotePolicy(_PassthroughAdapter(), transport)
    previous = np.arange(12, dtype=np.float32).reshape(4, 3)

    policy.infer_rtc(
        {"frame": 5},
        previous_actions=previous,
        inference_delay=3,
        execution_horizon=10,
        max_guidance_weight=10.0,
        prefix_attention_schedule="exp",
    )

    assert transport.payload["obs"] == {"frame": 5}
    rtc = transport.payload["_rtc"]
    assert rtc["protocol_version"] == 1
    assert rtc["inference_delay"] == 3
    assert rtc["execution_horizon"] == 10
    assert rtc["prefix_attention_schedule"] == "exp"
    np.testing.assert_array_equal(rtc["previous_actions"], previous)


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


def test_eval_loop_executes_source_actions_without_filtering():
    """Source-rate recording retains the exact policy waypoints."""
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
            for row, value in zip([self.chunks[0][0], self.chunks[0][1], self.chunks[1][0]], [0.2, 0.65, 0.83]):
                for side in layout.sides:
                    row[layout.gripper_index(side)] = value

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
        on_step=lambda *values: recorded.append(values),
    )

    loop.run(_StopAfter(100))

    executed = np.stack([values[1] for values in recorded])
    gripper_indices = [layout.gripper_index(side) for side in layout.sides]
    primary_indices = [i for i in range(layout.dim) if i not in gripper_indices]
    np.testing.assert_allclose(executed[0, primary_indices], 0.0)
    np.testing.assert_allclose(executed[1, primary_indices], 10.0)
    np.testing.assert_allclose(executed[2, primary_indices], -10.0)
    np.testing.assert_allclose(
        executed[:, gripper_indices], np.array([[0.2, 0.2], [0.65, 0.65], [0.83, 0.83]])
    )
    np.testing.assert_allclose(recorded[0][3][primary_indices], 10.0)  # raw first-chunk endpoint
    np.testing.assert_allclose(recorded[2][3][primary_indices], -10.0)  # raw second-chunk endpoint
    assert [side for side, _command in brain.commands] == ["left"] * 3
    assert [side for side, _value in brain.gripper_commands] == ["left"] * 3
    np.testing.assert_allclose(
        [value for _side, value in brain.gripper_commands],
        [0.2, 0.65, 0.83],
    )
    np.testing.assert_allclose(
        np.stack([command[:7] for _side, command in brain.commands]),
        np.array([[0.0] * 7, [10.0] * 7, [-10.0] * 7]),
    )


def test_eval_loop_posts_qspace_interpolation_above_source_rate():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def __init__(self):
            self.commands = []
            self.gripper_commands = []

        def observe(self):
            return {}

        def command(self, side, setpoint):
            self.commands.append((side, np.asarray(setpoint).copy()))

        def command_gripper(self, side, value):
            self.gripper_commands.append((side, float(value)))

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    rows = np.zeros((3, layout.dim), dtype=np.float64)
    rows[1, layout.primary_slice("left")] = 1.0
    rows[2, layout.primary_slice("left")] = 2.0
    rows[1:, layout.gripper_index("left")] = 1.0

    class Policy:
        def infer(self, observation):
            return rows

    control = SimpleNamespace(
        kind="qpos",
        command={"q_d": 7, "dq_d": 7},
        streamed=["q_d", "dq_d"],
    )
    brain = Brain()
    recorded = []
    loop = EvalLoop(
        brain,
        Observer(),
        Policy(),
        layout,
        control_arms={"left": SimpleNamespace(control=control)},
        horizon_arms={},
        frequency_hz=20.0,
        command_frequency_hz=100.0,
        num_timesteps=3,
        on_step=lambda _obs, action, *_rest: recorded.append(action.copy()),
    )
    loop.run(threading.Event())

    np.testing.assert_allclose(
        np.stack(recorded)[:, layout.primary_slice("left")],
        np.array([[0.0] * 7, [1.0] * 7, [2.0] * 7]),
    )
    live_q = np.stack([command[:7] for _side, command in brain.commands])[:, 0]
    assert np.any((0.0 < live_q) & (live_q < 1.0))
    assert np.any((1.0 < live_q) & (live_q < 2.0))
    assert live_q[-1] == pytest.approx(2.0)


def test_rtc_loop_executes_while_guided_replacement_is_in_flight():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def observe(self):
            return {}

        def command(self, side, setpoint):
            raise AssertionError("dry-run RTC loop must not command an arm")

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    class Policy:
        def __init__(self):
            self.calls = []

        def infer_rtc(self, observation, **rtc):
            call = {
                "start": time.perf_counter(),
                "thread": threading.current_thread().name,
                "previous": np.asarray(rtc["previous_actions"]).copy(),
                "delay": rtc["inference_delay"],
            }
            self.calls.append(call)
            time.sleep(0.04)
            rows = np.zeros((12, layout.dim), dtype=np.float64)
            rows[:, 0] = len(self.calls) * 100 + np.arange(12)
            call["end"] = time.perf_counter()
            return rows

    rtc = SimpleNamespace(
        enabled=True,
        execution_horizon=3,
        max_guidance_weight=10.0,
        prefix_attention_schedule="exp",
        queue_threshold=8,
        latency_margin_steps=1,
        latency_window=3,
    )
    policy = Policy()
    executed_at = []
    loop = EvalLoop(
        Brain(),
        Observer(),
        policy,
        layout,
        control_arms={},
        horizon_arms={},
        frequency_hz=100.0,
        command_frequency_hz=100.0,
        num_timesteps=14,
        rtc_cfg=rtc,
        on_step=lambda _obs, action, *_rest: executed_at.append(
            (time.perf_counter(), action.copy())
        ),
    )

    loop.run(threading.Event())

    assert loop.timesteps_done == 14
    assert len(policy.calls) >= 2
    assert policy.calls[0]["previous"].shape == (0, layout.dim)
    assert policy.calls[1]["previous"].shape[0] > 0
    assert all(call["thread"].startswith("dfc-rtc") for call in policy.calls)
    second = policy.calls[1]
    assert any(second["start"] < timestamp < second["end"] for timestamp, _ in executed_at)


def test_replan_one_uses_chunk_lookahead_without_early_reinference():
    layout = DFCStateActionLayout.bimanual_qpos()

    class Brain:
        def __init__(self):
            self.commands = []

        def observe(self):
            return {}

        def command(self, side, setpoint):
            self.commands.append(np.asarray(setpoint).copy())

        def command_gripper(self, side, value):
            pass

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    class Policy:
        def __init__(self):
            self.calls = 0

        def infer(self, observation):
            base = float(self.calls)
            self.calls += 1
            rows = np.zeros((2, layout.dim))
            rows[0, layout.primary_slice("left")] = base
            rows[1, layout.primary_slice("left")] = base + 1.0
            return rows

    control = SimpleNamespace(
        kind="qpos",
        command={"q_d": 7, "dq_d": 7},
        streamed=["q_d", "dq_d"],
    )
    brain = Brain()
    policy = Policy()
    loop = EvalLoop(
        brain,
        Observer(),
        policy,
        layout,
        control_arms={"left": SimpleNamespace(control=control)},
        horizon_arms={},
        frequency_hz=20.0,
        command_frequency_hz=100.0,
        replan_steps=1,
        num_timesteps=2,
    )
    loop.run(threading.Event())

    assert policy.calls == 2
    live_q = np.stack(brain.commands)[:, 0]
    assert np.any((0.0 < live_q) & (live_q < 1.0))
    assert live_q[-1] == pytest.approx(1.0)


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
            return _samples(self.q, t_ns=time.monotonic_ns())  # a live arm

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


def test_home_is_not_reached_on_a_reading_from_before_the_controller_handover():
    """The arm sits at home, but its newest joint sample is a second old (the
    native controller has not started publishing): that is not "home reached"."""
    from dual_flexiv_control.policy.loop import joint_sample_is_live

    cfg = _config()
    layout = _layout(cfg, ["left", "right"])
    target = np.asarray(cfg.task.collection.start_qpos["left"], dtype=float)
    stamps = {"age_s": 1.0}

    class Brain:
        def latest(self, name):
            return _samples(target, t_ns=time.monotonic_ns() - int(stamps["age_s"] * 1e9))

        def observe(self):
            return {}

        def command(self, side, setpoint):
            pass

        def command_gripper(self, side, value):
            pass

    loop = EvalLoop(
        Brain(), None, None, layout,
        control_arms={"left": SimpleNamespace(control=SimpleNamespace(
            kind="qpos", command={"q_d": 7, "dq_d": 7}, streamed=["q_d", "dq_d"]))},
        horizon_arms={}, frequency_hz=200.0, num_timesteps=1,
        initial_q={"left": target}, initial_pose_settle_s=0.0, initial_pose_timeout_s=0.3,
    )
    with pytest.raises(RuntimeError, match="published no live joint positions"):
        loop._move_to_initial_pose(_StopAfter(10**6))
    stamps["age_s"] = 0.0
    assert loop._move_to_initial_pose(_StopAfter(10**6)) is True
    assert joint_sample_is_live(_samples(target, t_ns=0))  # unstamped: cannot be judged
    assert not joint_sample_is_live(_empty_samples())


def test_delta_qpos_eval_bootstraps_home_through_absolute_joint_setpoint():
    cfg = _config("control@policy.control=delta_qpos")
    layout = _layout(cfg, ["left", "right"])
    target = np.asarray(cfg.task.collection.start_qpos["left"], dtype=float)
    events = []

    class Brain:
        def latest(self, name):
            assert name == "left/q"
            return _samples(target, t_ns=time.monotonic_ns())  # a live arm

        def observe(self):
            return {}

        def command(self, side, setpoint):
            events.append(("command", side, np.asarray(setpoint).copy()))

        def command_gripper(self, side, value):
            pass

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(14), "task": "test"}

        def missing(self, snapshot):
            return []

    class Policy:
        def infer(self, observation):
            events.append(("infer", None, None))
            return np.zeros((1, layout.dim))

    loop = EvalLoop(
        Brain(),
        Observer(),
        Policy(),
        layout,
        control_arms={"left": cfg.arms["left"]},
        horizon_arms={},
        frequency_hz=1000.0,
        num_timesteps=1,
        initial_q={"left": target},
        initial_pose_settle_s=0.0,
    )
    loop.run(_StopAfter(100))

    assert events[0][0] == "command"
    np.testing.assert_allclose(events[0][2][:7], target)
    np.testing.assert_array_equal(events[0][2][7:], np.zeros(7))
    assert events[1][0] == "infer"


def test_server_contract_distinguishes_delta_qpos_from_same_width_qpos():
    contract = canonical_dfc_policy_contract(output_space="delta_qpos")
    parsed = policy_contract_from_metadata(
        {"policy_contract": contract.to_dict()}
    )
    assert parsed is not None and parsed.control_kind == "delta_qpos"

    cfg = _config("control@policy.control=delta_qpos")
    layout = _layout(cfg, ["left", "right"])
    validate_runtime_policy_contract(parsed, cfg.policy.control, layout)

    qpos_cfg = _config()
    qpos_layout = _layout(qpos_cfg, ["left", "right"])
    with pytest.raises(ValueError, match="controller kind.*qpos.*delta_qpos"):
        validate_runtime_policy_contract(
            parsed, qpos_cfg.policy.control, qpos_layout
        )


def test_advertised_noncanonical_contract_is_rejected():
    payload = canonical_dfc_policy_contract(output_space="delta_qpos").to_dict()
    payload["wire_action_representation"] = "absolute"
    with pytest.raises(ValueError, match="non-canonical"):
        policy_contract_from_metadata({"policy_contract": payload})


def test_build_policy_closes_transport_on_contract_mismatch(monkeypatch):
    from dual_flexiv_control.policy import PolicyUnavailable
    from dual_flexiv_control.policy import client as policy_client

    delta_qpos = canonical_dfc_policy_contract(output_space="delta_qpos")

    class Transport:
        server_metadata = {"policy_contract": delta_qpos.to_dict()}
        closed = False

        def close(self):
            self.closed = True

    transport = Transport()
    monkeypatch.setattr(policy_client, "_build_transport", lambda *_a, **_kw: transport)
    cfg = _config()  # configured qpos, advertised delta_qpos

    with pytest.raises(PolicyUnavailable, match="unsafe policy contract"):
        build_policy(cfg.policy, _layout(cfg, ["left", "right"]), _observer(cfg))
    assert transport.closed


def test_build_policy_requires_contract_after_metadata_driven_selection(monkeypatch):
    from dual_flexiv_control.policy import PolicyUnavailable
    from dual_flexiv_control.policy import client as policy_client

    class Transport:
        server_metadata = {}
        closed = False

        def close(self):
            self.closed = True

    transport = Transport()
    monkeypatch.setattr(
        policy_client, "_build_transport", lambda *_a, **_kw: transport
    )
    cfg = _config()
    cfg.policy.require_server_contract = True

    with pytest.raises(PolicyUnavailable, match="no policy_contract"):
        build_policy(cfg.policy, _layout(cfg, ["left", "right"]), _observer(cfg))
    assert transport.closed


def test_openpi_rtc_profile_rejects_standard_openpi_server(monkeypatch):
    from dual_flexiv_control.policy import PolicyUnavailable
    from dual_flexiv_control.policy import client as policy_client

    class Transport:
        server_metadata = {
            "policy_contract": canonical_dfc_policy_contract(
                output_space="qpos"
            ).to_dict()
        }
        closed = False

        def close(self):
            self.closed = True

    transport = Transport()
    monkeypatch.setattr(
        policy_client, "_build_transport", lambda *_a, **_kw: transport
    )
    cfg = _config("policy=openpi_rtc")

    with pytest.raises(PolicyUnavailable, match="did not advertise RTC support"):
        build_policy(
            cfg.policy,
            _layout(cfg, ["left", "right"]),
            _observer(cfg),
        )
    assert transport.closed


def test_openpi_rtc_profile_accepts_matching_rtc_server(monkeypatch):
    from dual_flexiv_control.policy import client as policy_client

    class Transport:
        server_metadata = {
            "policy_contract": canonical_dfc_policy_contract(
                output_space="qpos"
            ).to_dict(),
            "rtc": {
                "enabled": True,
                "protocol_version": 1,
                "execution_horizon": 10,
                "max_guidance_weight": 10.0,
                "prefix_attention_schedule": "exp",
            },
        }
        closed = False

        def infer(self, payload):
            return {"actions": np.zeros((2, 16))}

        def close(self):
            self.closed = True

    transport = Transport()
    monkeypatch.setattr(
        policy_client, "_build_transport", lambda *_a, **_kw: transport
    )
    cfg = _config("policy=openpi_rtc")

    policy = build_policy(
        cfg.policy,
        _layout(cfg, ["left", "right"]),
        _observer(cfg),
    )

    assert hasattr(policy, "infer_rtc")
    assert not transport.closed
    policy.close()


def test_eval_node_uses_task_home_without_reading_demo_dataset(tmp_path):
    cfg = _config()
    cfg.recording.root = str(tmp_path)
    cfg.task.collection.repo_id = "dfc/dataset-that-does-not-exist"
    node = EvalNode(
        cfg.task, cfg.runtime, cfg.policy, cfg.brain, cfg.recording,
        "run", cfg.arms, cfg.cameras, factr=cfg.factr,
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


def test_eval_records_depth_requested_by_resolved_profile():
    policy = _config().policy
    views = ["cam/static/left"]
    assert _recording_stream_names(views, policy) == views
    policy.depth = {"static": 10., "wrist_right": 10.}
    names = _recording_stream_names(views, policy)
    assert names == ["cam/static/left", "cam/static/depth", "cam/wrist_right/depth"]
    assert _recording_stream_names(names, policy) == names


def test_eval_node_selected_success_tolerates_pre_reload_instance():
    """A node created before the result field existed must still tear down."""
    node = object.__new__(EvalNode)

    assert node._selected_success() is None

    node.bind_eval_result(SimpleNamespace(value=-1))
    assert node._selected_success() is None
    node._eval_result.value = 1
    assert node._selected_success() is True
    node._eval_result.value = 0
    assert node._selected_success() is False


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
    assert features["reward"]["shape"] == (1,)
    np.testing.assert_array_equal(frame["action"], action)
    np.testing.assert_array_equal(frame["reward"], np.zeros(1, dtype=np.float32))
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
        # A policy's own depth stream is drawn live but is not a rig producer.
        and name != "cam/static/depth_fs"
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


def test_depth_encoder_failure_never_commits_incomplete_episode(tmp_path, monkeypatch):
    name = "cam/static/depth"
    metadata = {name: SimpleNamespace(sample_shape=(2, 3), dtype="float32")}
    writer = LiveVisualizationSidecar(tmp_path, 0, metadata, "broken")

    def fail(*args):
        raise BrokenPipeError("ffmpeg exited")

    monkeypatch.setattr(writer, "_write_all", fail)
    try:
        writer.add_frame({name: _samples(np.ones(6), np.float32)}, 10)
        with pytest.raises(RuntimeError, match="FFV1 encoder"):
            writer.commit()
    finally:
        writer.discard()
    assert not writer.temp_dir.exists() and not writer.final_dir.exists()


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
    class FractionalPolicy(_ScriptedPolicy):
        def infer(self, obs):
            rows = super().infer(obs)
            rows[:, layout.gripper_index("left")] = 0.42
            return rows

    policy = FractionalPolicy(layout.dim, horizon=4)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=6, replan_steps=2)
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 6
    assert policy.calls == 3          # 2 executed actions per inference
    assert len(brain.commands) == 6
    assert brain.gripper_commands == [("left", 0.42)] * 6
    side, setpoint = brain.commands[0]
    assert side == "left"
    assert setpoint.shape == (14,)    # qpos: q_d(7) + dq_d(7)
    np.testing.assert_allclose(setpoint[:7], np.arange(7.0))   # q_d from the action
    np.testing.assert_allclose(setpoint[7:], 0.0)              # dq_d zeroed


def test_action_layout_is_control_kind_aware():
    # Each arm's control kind sets its action space (primary field + width).
    for kind, field, dim in [("delta_qpos", "delta_q_d", 7), ("eef_vel", "twist_d", 6),
                             ("end_effector", "pose_d", 7), ("force", "wrench_d", 6)]:
        cfg = _config(f"control@policy.control={kind}")
        layout = _layout(cfg, ["left"])
        assert layout.field("left") == field
        assert layout.dim == dim + 1                         # primary + gripper
        assert layout.names[0] == f"left.{field}.0"
        assert layout.names[-1] == "left.gripper"
        split = layout.split(np.arange(float(layout.dim)))
        np.testing.assert_allclose(split["left"][field], np.arange(float(dim)))


def test_loop_accumulates_delta_qpos_before_shared_impedance_setpoint():
    cfg = _config("control@policy.control=delta_qpos")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0).run(_StopAfter(100))
    _, setpoint = brain.commands[0]
    assert setpoint.shape == (14,)
    q0 = np.arange(7.0)
    np.testing.assert_allclose(setpoint[:7], q0 + np.arange(7.0))
    np.testing.assert_allclose(setpoint[7:], 0.0)


def test_delta_qpos_is_accumulated_without_filtering():
    cfg = _config("control@policy.control=delta_qpos")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)

    class Policy:
        def infer(self, observation):
            first = np.zeros(layout.dim)
            second = np.zeros(layout.dim)
            first[:7] = 1.0
            second[:7] = 3.0
            return np.stack((first, second))

    applied = []
    loop = EvalLoop(
        brain,
        _observer(cfg),
        Policy(),
        layout,
        control_arms={"left": cfg.arms["left"]},
        frequency_hz=1.0,
        num_timesteps=2,
        on_step=lambda _obs, action, _commands, *_rest: applied.append(action.copy()),
    )
    loop.run(_StopAfter(100))

    # Accumulate source deltas exactly: targets [q0 + 1, q0 + 4].
    q0 = np.arange(7.0)
    np.testing.assert_allclose(brain.commands[0][1][:7], q0 + 1.0)
    np.testing.assert_allclose(brain.commands[1][1][:7], q0 + 4.0)
    np.testing.assert_allclose(brain.commands[0][1][7:], 0.0)
    np.testing.assert_allclose(brain.commands[1][1][7:], 0.0)
    # Canonical recording retains the policy's delta semantics.
    np.testing.assert_allclose(applied[0][:7], 1.0)
    np.testing.assert_allclose(applied[1][:7], 3.0)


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


def test_loop_announces_accumulated_horizon_for_delta_qpos():
    """Delta qpos reconstructs its target horizon from the measured q."""
    cfg = _config("control@policy.control=delta_qpos")
    layout = _layout(cfg, ["left"])
    brain = _FakeBrain(cfg)
    policy = _ScriptedPolicy(layout.dim, horizon=3)
    announced = []
    loop = _loop(cfg, brain, policy, layout, num_timesteps=3, replan_steps=0)
    loop._on_chunk = announced.append
    loop.run(_StopAfter(100))
    hk, vec = announced[0]["left"]
    assert hk == "q"
    # snapshot's left/q = arange(7); every delta_q_d row = arange(7)
    np.testing.assert_allclose(vec, np.arange(7.0) * 4.0)


def test_loop_announces_full_accumulated_delta_qpos_trajectory():
    cfg = _config("control@policy.control=delta_qpos")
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
    delta_q = np.tile(np.arange(7.0), (3, 1))
    np.testing.assert_allclose(path, q0 + np.cumsum(delta_q, axis=0))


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
    assert cfg.brain.rate_hz == pytest.approx(200.0)
    assert cfg.policy.require_server_contract is False
    assert cfg.task.eval.move_to_home is True
    assert cfg.task.eval.home_tolerance == pytest.approx(0.05)
    assert cfg.task.eval.frequency_hz == pytest.approx(15.0)

    cfg2 = _config(
        "policy.kind=hold", "policy.replan_steps=8", "policy.host=jeju",
        "brain.rate_hz=120",
    )
    assert (
        cfg2.policy.kind,
        cfg2.policy.replan_steps,
        cfg2.policy.host,
        cfg2.brain.rate_hz,
    ) == ("hold", 8, "jeju", 120.0)


def test_openpi_rtc_policy_config_composes():
    cfg = _config("policy=openpi_rtc")

    assert cfg.policy.name == "openpi_rtc"
    assert cfg.policy.adapter == "openpi"
    assert cfg.policy.transport == "websocket"
    assert cfg.policy.replan_steps == 0
    assert cfg.policy.rtc.enabled is True
    assert cfg.policy.rtc.execution_horizon == 10
    assert cfg.policy.rtc.prefix_attention_schedule == "exp"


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
