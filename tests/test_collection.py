"""Hardware-free tests for the teleoperated collection loop.

The FrameBuilder (schema + frame packing) is pure. The loop is exercised with a
fake Brain and a fake Recorder, so no shared memory, no FACTR server, no arms,
and no ``lerobot`` dependency are needed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose
from hydra import initialize_config_module
from omegaconf import OmegaConf

from dual_flexiv_control.collection import CollectionLoop
from dual_flexiv_control.collection import CollectionNode
from dual_flexiv_control.collection import FrameBuilder
from dual_flexiv_control.collection import keyboard
from dual_flexiv_control.collection.loop import _collection_visualization_stream_shapes
from dual_flexiv_control.cameras import view_shape
from dual_flexiv_control.configs import register_configs
from dual_flexiv_control.streams.ring import Samples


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
    """A never-produced stream: n == 0, so ``newest`` is None."""
    return Samples(
        data=np.empty((0, 0), dtype=dtype),
        t_ns=np.empty((0,), np.int64),
        seq=np.empty((0,), np.int64),
    )


def _builder(cfg, teleop_sides=("left",)):
    builder = FrameBuilder(
        cfg.arms, list(teleop_sides), cfg.cameras,
        cfg.task.language_instruction, cfg.task.state_signals,
        video=cfg.recording.video,
    )
    metadata = {}
    for name in builder.stream_names:
        parts = name.split("/")
        if parts[0] == "factr":
            side = parts[-1]
            dim = int(cfg.factr.servers[side].dof)
            shape, dtype = (dim,), "float64"
        elif parts[0] == "cam":
            cam_name, view = parts[1], parts[2]
            shape = view_shape(cfg.cameras[cam_name], view)
            dim, dtype = int(np.prod(shape)), "uint8"
        else:
            side, signal = parts
            stream_cfg = cfg.arms[side].streams[signal]
            dim, dtype = int(stream_cfg.dim), stream_cfg.dtype
            shape = (dim,)
        metadata[name] = SimpleNamespace(
            dim=dim, dtype=dtype, sample_shape=shape
        )
    builder.bind_stream_metadata(metadata)
    return builder


def test_collection_visualization_schema_is_stable_across_control_sides():
    cfg = _config()

    shapes = _collection_visualization_stream_shapes(
        cfg.arms,
        cfg.task.collection.start_qpos,
    )

    assert shapes == {
        "eval/left/q_horizon": (7,),
        "eval/left/eef_horizon": (7,),
        "eval/right/q_horizon": (7,),
        "eval/right/eef_horizon": (7,),
    }


# --------------------------------------------------------------------------- #
# FrameBuilder: schema
# --------------------------------------------------------------------------- #


def test_features_state_and_action_dims():
    cfg = _config()
    b = _builder(cfg, teleop_sides=("left", "right"))
    feats = b.features()
    # state = both arms' q (7 each); action = both arms' q_d(7)+gripper(1)
    assert feats["observation.state"]["shape"] == (14,)
    assert feats["action"]["shape"] == (16,)
    assert feats["observation.state"]["dtype"] == "float32"
    assert b.state_names[:2] == ["left.q.0", "left.q.1"]
    assert "left.gripper" in b.action_names and "right.gripper" in b.action_names


def test_features_require_and_follow_attached_stream_metadata():
    cfg = _config()
    builder = FrameBuilder(
        cfg.arms, ["left"], {}, cfg.task.language_instruction,
        cfg.task.state_signals, video=False,
    )
    with pytest.raises(RuntimeError, match="attached stream metadata"):
        builder.features()

    # Deliberately disagree with rig dimensions. These producer contracts must
    # be authoritative for the writer: state 3+5, FACTR 5 joints + gripper.
    metadata = {
        "left/q": SimpleNamespace(dim=3, dtype="float64", sample_shape=(3,)),
        "right/q": SimpleNamespace(dim=5, dtype="float64", sample_shape=(5,)),
        "factr/left": SimpleNamespace(dim=6, dtype="float64", sample_shape=(6,)),
        "factr/raw/left": SimpleNamespace(
            dim=6, dtype="float64", sample_shape=(6,)
        ),
    }
    builder.bind_stream_metadata(metadata)
    features = builder.features()

    assert features["observation.state"]["shape"] == (8,)
    assert features["action"]["shape"] == (6,)
    assert features["observation.factr.left"]["shape"] == (6,)


def test_features_image_keys_per_camera_view():
    cfg = _config()
    b = _builder(cfg)
    feats = b.features()
    # wrist cams publish only `left` (single view -> bare key); static publishes
    # left+right (view-suffixed keys).
    assert "observation.images.wrist_left" in feats
    assert "observation.images.wrist_right" in feats
    assert "observation.images.static_left" in feats
    assert "observation.images.static_right" in feats
    static_left = feats["observation.images.static_left"]
    assert static_left["dtype"] == "video"
    assert static_left["shape"] == (720, 1280, 3)


def test_stream_names_cover_state_and_cameras():
    cfg = _config()
    b = _builder(cfg)
    names = set(b.stream_names)
    assert {"left/q", "right/q"} <= names
    assert {"cam/wrist_left/color", "cam/static/right"} <= names


def test_collection_selects_complete_source_rate_state_and_commands():
    from dual_flexiv_control.proprio import FULL_RATE_PROPRIO_SIGNALS

    cfg = _config()
    node = CollectionNode(
        cfg.task,
        cfg.runtime,
        cfg.factr,
        cfg.brain,
        cfg.recording,
        "test-run",
        cfg.arms,
        cfg.cameras,
    )
    names = set(node.full_rate_stream_names)
    for side in ("left", "right"):
        assert {f"{side}/{signal}" for signal in FULL_RATE_PROPRIO_SIGNALS} <= names
        assert f"factr/{side}" in names
        assert f"factr/raw/{side}" in names


# --------------------------------------------------------------------------- #
# FrameBuilder: per-tick assembly
# --------------------------------------------------------------------------- #


def test_actions_from_leaders_uses_ingestion_converted_pose_and_extracts_gripper():
    cfg = _config()
    b = _builder(cfg)
    leader = np.linspace(0.1, 0.8, 8)  # dof+1: 7 joints + trailing gripper
    acts = b.actions_from_leaders({"left": leader})
    np.testing.assert_allclose(acts["q_d"]["left"], leader[:7])
    # FACTR ingestion has already normalized this trailing value.
    assert acts["gripper"]["left"] == pytest.approx(leader[-1])


def test_actions_from_leaders_preserves_ingestion_normalized_gripper():
    cfg = _config()
    b = _builder(cfg)
    leader = np.concatenate([np.zeros(7), [0.5]])
    acts = b.actions_from_leaders({"left": leader})
    assert acts["gripper"]["left"] == pytest.approx(0.5)


def _full_observation(cfg, b):
    """A complete observation snapshot: q for both arms + every camera frame."""
    obs = {"left/q": _samples(np.zeros(7)), "right/q": _samples(np.ones(7))}
    for side in b.action_sides:
        obs[f"factr/{side}"] = _samples(np.zeros(8))
        obs[f"factr/raw/{side}"] = _samples(np.zeros(8))
    for name, cam in cfg.cameras.items():
        for view in cam.views:
            dim = int(np.prod(view_shape(cam, view)))
            obs[f"cam/{name}/{view}"] = _samples(np.zeros(dim, np.uint8), dtype=np.uint8)
    return obs


def test_build_frame_shapes_and_task():
    cfg = _config()
    b = _builder(cfg)
    obs = _full_observation(cfg, b)
    frame = b.build(obs, {"left": np.arange(7.0)}, {"left": 0.5})
    assert frame is not None
    assert frame["observation.state"].shape == (14,)
    assert frame["action"].shape == (8,)  # left only teleop: q_d(7)+gripper(1)
    assert frame["action"][-1] == pytest.approx(0.5)
    assert frame["observation.factr.left"].shape == (8,)
    assert frame["observation.factr_raw.left"].shape == (8,)
    assert frame["task"] == cfg.task.language_instruction
    assert frame["observation.images.static_left"].shape == (720, 1280, 3)


def test_build_returns_none_when_camera_frame_missing():
    cfg = _config()
    b = _builder(cfg)
    obs = _full_observation(cfg, b)
    obs["cam/wrist_left/color"] = _empty_samples(np.uint8)  # camera hasn't produced yet
    assert b.build(obs, {"left": np.arange(7.0)}, {"left": 0.5}) is None


def test_build_returns_none_when_action_missing():
    cfg = _config()
    b = _builder(cfg)
    obs = _full_observation(cfg, b)
    assert b.build(obs, {}, {}) is None  # no q_d for teleop side 'left'


# --------------------------------------------------------------------------- #
# CollectionLoop: end-to-end with fakes
# --------------------------------------------------------------------------- #


class _FakeBrain:
    def __init__(self, cfg, builder):
        self._cfg = cfg
        self._builder = builder
        self.commands = []
        self.gripper_commands = []

    def factr_joint_positions(self):
        return {"left": np.linspace(0.1, 0.8, 8)}

    def observe(self):
        return _full_observation(self._cfg, self._builder)

    def command(self, side, setpoint):
        self.commands.append((side, np.asarray(setpoint)))

    def command_gripper(self, side, value):
        self.gripper_commands.append((side, float(value)))


class _FakeRecorder:
    def __init__(self):
        self.frames = 0
        self.pending = 0
        self.episodes = []
        self.discarded = 0
        self.finalized = False
        self.last_frame = None

    def add_frame(self, frame):
        self.last_frame = frame
        self.frames += 1
        self.pending += 1

    def save_episode(self):
        self.episodes.append(self.pending)
        self.pending = 0

    def discard_episode(self):
        self.discarded += 1
        self.pending = 0

    def finalize(self):
        self.finalized = True


class _StopAfter:
    """Stop event that trips after N `is_set` checks (bounds the loop)."""

    def __init__(self, n):
        self._n = n
        self._forced = False

    def is_set(self):
        if self._forced:
            return True
        self._n -= 1
        return self._n < 0

    def set(self):
        self._forced = True


def _loop(cfg, brain, recorder, events=None, num_episodes=1, leaders=None):
    return CollectionLoop(
        brain, brain._builder, recorder,
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=leaders if leaders is not None else brain.factr_joint_positions,
        frequency_hz=1000.0, command_frequency_hz=1000.0,
        num_episodes=num_episodes, events=events,
    )


def _rizon_joint_limits():
    return (
        np.array([-2.8798, -2.3562, -3.0543, -1.9548, -3.0543, -1.4835, -3.0543]),
        np.array([2.8798, 2.3562, 3.0543, 2.7751, 3.0543, 4.6251, 3.0543]),
    )


def test_loop_commands_arm_and_records_and_saves_on_stop():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    loop = _loop(cfg, brain, rec)
    loop.run(_StopAfter(5))
    assert rec.frames >= 5
    assert brain.commands and brain.commands[0][0] == "left"
    assert brain.commands[0][1].shape == (14,)  # qpos: q_d(7)+dq_d(7)
    # single-episode fallback saves the accumulated frames on stop
    assert rec.episodes and sum(rec.episodes) == rec.frames
    assert loop.episodes_done == 1
    assert rec.finalized


def test_collection_uses_configured_task_vector_for_null_space_lifecycle():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    task_target = np.array([0.1, -0.2, 0.3, 1.4, -0.1, 0.2, -0.3])
    calls = []

    def set_null_space(targets, *, enabled):
        calls.append((
            {side: np.asarray(q).copy() for side, q in targets.items()},
            enabled,
        ))

    loop = CollectionLoop(
        brain, b, rec,
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        # Deliberately different: activation must never snapshot this vector.
        leaders=lambda: {"left": np.concatenate((task_target + 0.4, [0.5]))},
        frequency_hz=1000.0,
        command_frequency_hz=1000.0,
        null_space_targets={"left": task_target},
        set_null_space=set_null_space,
    )

    loop.run(_StopAfter(3))

    assert [enabled for _, enabled in calls] == [True, False]
    np.testing.assert_allclose(calls[0][0]["left"], task_target)
    np.testing.assert_allclose(calls[1][0]["left"], task_target)


def test_null_space_disable_failure_does_not_invalidate_finalized_collection(caplog):
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    task_target = np.zeros(7)

    def set_null_space(_targets, *, enabled):
        if not enabled:
            raise FactrError("FACTR null space left failed: broken pipe")

    loop = CollectionLoop(
        brain,
        b,
        rec,
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=lambda: {"left": np.concatenate((task_target, [0.5]))},
        frequency_hz=1000.0,
        command_frequency_hz=1000.0,
        null_space_targets={"left": task_target},
        set_null_space=set_null_space,
    )

    loop.run(_StopAfter(3))

    assert rec.finalized
    assert loop.episodes_done == 1
    assert "leader torque state is unknown" in caplog.text


def test_loop_posts_gripper_command_from_leader():
    """The command worker posts the normalized leader gripper independently."""
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    loop = _loop(cfg, brain, rec)
    loop.run(_StopAfter(3))
    # leader sample is linspace(0.1, 0.8, 8): trailing gripper raw = 0.8, passed
    # through unchanged by an uncalibrated convention.
    assert brain.gripper_commands and brain.gripper_commands[0][0] == "left"
    assert brain.gripper_commands[0][1] == pytest.approx(0.8)


def test_recording_tick_does_not_throttle_or_post_follower_commands():
    """The 15 Hz recorder and 200 Hz follower command paths are independent."""
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    loop = CollectionLoop(
        brain, b, rec,
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=brain.factr_joint_positions,
        frequency_hz=15.0,
        command_frequency_hz=100.0,
    )

    assert loop.tick()
    assert rec.frames == 1
    assert brain.commands == []

    loop.command_tick()
    assert len(brain.commands) == 1
    assert brain.gripper_commands == [("left", pytest.approx(0.8))]


def test_recording_uses_follower_resolved_command_not_multiturn_leader_branch():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    leader_q = np.deg2rad([10.0, 316.0, 364.0, 20.0, 5.0, 401.0, 440.0])
    resolved_q = np.deg2rad([10.0, -44.0, 4.0, 20.0, 5.0, 41.0, 80.0])
    loop = CollectionLoop(
        brain,
        b,
        rec,
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=lambda: {"left": np.concatenate((leader_q, [0.6]))},
        commanded_q=lambda: {"left": resolved_q},
    )

    assert loop.tick()
    np.testing.assert_allclose(rec.last_frame["action"][:7], resolved_q)
    assert rec.last_frame["action"][7] == pytest.approx(0.6)


def test_loop_saves_and_discards_on_keyboard_events():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    scripted = [[], [keyboard.END], [], [keyboard.DISCARD], [keyboard.STOP]]
    events = lambda: scripted.pop(0) if scripted else []  # noqa: E731
    loop = _loop(cfg, brain, rec, events=events, num_episodes=5)
    loop.run(_StopAfter(50))
    assert loop.episodes_done == 1        # one END saved an episode
    assert rec.episodes == [2]            # 2 frames accrued before END
    # DISCARD dropped an in-progress episode; the tick recorded before STOP is
    # also dropped (operator-paced runs never half-save on stop) -> 2 discards.
    assert rec.discarded == 2
    assert rec.finalized


def test_loop_never_commands_before_first_real_leader_sample():
    """A side with no leader data yet is recorded (zeros fill) but NEVER commanded:
    a fabricated all-zeros q_d is the straight-up home pose — the arm must stay
    parked in its first-setpoint wait until real teleop data arrives."""
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    loop = _loop(cfg, brain, rec, leaders=lambda: {})  # leaders never fresh
    loop.run(_StopAfter(5))
    assert brain.commands == []          # no setpoint ever posted
    assert brain.gripper_commands == []  # no gripper target either
    assert rec.frames >= 5               # frames still record (zero-filled action)


def test_loop_holds_last_real_target_through_a_dropout():
    """After real leader data has flowed, a dropout holds the last REAL target
    (commands keep riding it) instead of stalling or fabricating."""
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    reads = {"n": 0}

    def flaky_leaders():
        reads["n"] += 1
        # One real sample, then a dropout for the rest of the run.
        if reads["n"] == 1:
            return {"left": np.linspace(0.1, 0.8, 8)}
        return {}

    loop = _loop(cfg, brain, rec, leaders=flaky_leaders)
    loop.command_tick()
    loop.command_tick()
    assert len(brain.commands) == 2  # kept commanding through the dropout
    held = brain.commands[0][1]
    for _, setpoint in brain.commands[1:]:
        np.testing.assert_allclose(setpoint, held)  # the held target, unchanged


def test_loop_stops_after_target_episode_count():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    scripted = [[keyboard.END], [keyboard.END]]
    events = lambda: scripted.pop(0) if scripted else []  # noqa: E731
    loop = _loop(cfg, brain, rec, events=events, num_episodes=2)
    loop.run(_StopAfter(1000))
    assert loop.episodes_done == 2  # reached num_episodes and exited


def test_episode_start_qpos_moves_follower_before_leader_control():
    """Only home reaches the follower until the commanded leader EEF matches."""
    cfg = _config()
    b = _builder(cfg)
    target = np.array([0.1, -0.2, 0.3, 1.4, -0.1, 0.2, -0.3])
    target_eef = np.array([0.5, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0])

    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    command_reads = {"n": 0}

    def leaders():
        # Deliberately nowhere near home in joint space: there is no joint guard.
        return {"left": np.concatenate((target + 1.0, [0.4]))}

    def commanded_eef():
        command_reads["n"] += 1
        pose = (
            np.array([0.9, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0])
            if command_reads["n"] < 3
            else target_eef
        )
        return {"left": pose}

    loop = CollectionLoop(
        brain, b, rec,
        command_arms={"left": cfg.arms["left"]},
        conventions={}, leaders=leaders,
        commanded_eef=commanded_eef,
        frequency_hz=1000.0, command_frequency_hz=1000.0,
        start_qpos={"left": target}, start_eef_pose={"left": target_eef},
        start_position_tolerance_m=0.05,  # The first two poses miss by 0.4 m.
        start_settle_s=0.0,
        start_control_ramp_s=0.0,
    )

    assert loop._prepare_episode(_StopAfter(1000))
    assert command_reads["n"] >= 3
    # Every command issued by the gate is the configured qpos, never a mismatched
    # leader sample. The first actual teleop tick is allowed only afterward.
    for side, setpoint in brain.commands:
        assert side == "left"
        np.testing.assert_allclose(setpoint[:7], target)
    teleop = target + 0.2
    loop._leaders = lambda: {"left": np.concatenate((teleop, [0.6]))}
    loop.command_tick()
    np.testing.assert_allclose(brain.commands[-1][1][:7], teleop)


def test_start_eef_errors_use_rdk_pose_position_and_shortest_quaternion_angle():
    target = np.array([0.5, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0])
    angle = 0.2
    measured = np.array([
        0.56,
        -0.1,
        0.3,
        np.cos(angle / 2.0),
        0.0,
        0.0,
        np.sin(angle / 2.0),
    ])

    position_error, rotation_error = CollectionLoop._eef_errors(measured, target)

    assert position_error == pytest.approx(0.06)
    assert rotation_error == pytest.approx(angle)
    # Quaternion sign is not an orientation difference.
    assert CollectionLoop._eef_errors(-target, target)[1] == pytest.approx(0.0)


def test_leader_control_blends_in_after_start_pose_match(monkeypatch):
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    home = np.zeros(7)
    leader = np.full(7, 0.2)
    now = {"value": 11.0}
    monkeypatch.setattr(
        "dual_flexiv_control.collection.loop.time.monotonic",
        lambda: now["value"],
    )
    loop = CollectionLoop(
        brain, b, _FakeRecorder(),
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=lambda: {"left": np.concatenate((leader, [0.4]))},
        commanded_eef=lambda: {
            "left": np.array([0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
        },
        start_qpos={"left": home},
        start_eef_pose={"left": [0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]},
        start_control_ramp_s=2.0,
        joint_limits={"left": _rizon_joint_limits()},
    )
    loop._control_ramp_from = {"left": home.copy()}
    loop._control_ramp_started_at = 10.0

    loop.command_tick()
    np.testing.assert_allclose(brain.commands[-1][1][:7], leader * 0.5)

    now["value"] = 12.0
    loop.command_tick()
    np.testing.assert_allclose(brain.commands[-1][1][:7], leader)
    assert loop._control_ramp_started_at is None


def test_start_ramp_resolves_multiturn_target_before_interpolation(monkeypatch):
    """Regression: never interpolate home directly toward 335°..513° encoders."""
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    home = np.deg2rad([31.83, -40.60, 1.54, 107.62, -49.93, 38.51, 151.37])
    leader = np.deg2rad([36.74, 335.63, 381.62, 462.30, -33.22, 5.80, 512.84])
    resolved = np.deg2rad([36.74, -24.37, 21.62, 102.30, -33.22, 5.80, 152.84])
    monkeypatch.setattr(
        "dual_flexiv_control.collection.loop.time.monotonic", lambda: 11.0
    )
    loop = CollectionLoop(
        brain,
        b,
        _FakeRecorder(),
        command_arms={"left": cfg.arms["left"]},
        conventions={},
        leaders=lambda: {"left": np.concatenate((leader, [0.4]))},
        commanded_eef=lambda: {
            "left": np.array([0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
        },
        start_qpos={"left": home},
        start_eef_pose={"left": [0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0]},
        start_control_ramp_s=2.0,
        joint_limits={"left": _rizon_joint_limits()},
    )
    loop._control_ramp_from = {"left": home.copy()}
    loop._control_ramp_started_at = 10.0

    loop.command_tick()

    np.testing.assert_allclose(
        brain.commands[-1][1][:7], home + 0.5 * (resolved - home), atol=1e-9
    )


def test_operator_episode_boundary_runs_start_gate_again():
    cfg = _config()
    b = _builder(cfg)
    brain = _FakeBrain(cfg, b)
    rec = _FakeRecorder()
    scripted = [[keyboard.END], [keyboard.END]]

    class CountingLoop(CollectionLoop):
        def __init__(self):
            super().__init__(
                brain, b, rec, command_arms={}, conventions={},
                leaders=brain.factr_joint_positions,
                frequency_hz=1000.0, command_frequency_hz=1000.0,
                num_episodes=2,
                events=lambda: scripted.pop(0) if scripted else [],
            )
            self.prepares = 0

        def _prepare_episode(self, stop_event):
            self.prepares += 1
            return True

    loop = CountingLoop()
    loop.run(_StopAfter(1000))

    assert loop.episodes_done == 2
    assert loop.prepares == 2
