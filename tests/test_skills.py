"""Teach-and-repeat skills: file format, episode extraction, and the replay loop.

The storage layer (save/load/discover/delete) and :class:`SkillLoop` run against
plain temp dirs and a scripted fake brain — no hardware, no processes. Teaching
from an episode is exercised against a real (tiny) LeRobot dataset, gated on
lerobot like ``test_replay``. The full skill *run* (daemon → EnterControl →
SkillNode → sim arm) is covered end-to-end in ``test_session.py``.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control import skills
from dual_flexiv_control.action_execution import ActionExecutor
from dual_flexiv_control.action_execution import interpolate_qpos_action
from dual_flexiv_control.configs import ArmCfg
from dual_flexiv_control.configs import ControlCfg
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.skills import Skill
from dual_flexiv_control.skills import SkillLoop
from dual_flexiv_control.policy import EvalLoop
from dual_flexiv_control.streams.ring import Samples


def _skill(name="demo", frames=4, dof=7, fps=15.0, sides=("left",)):
    q = {
        side: np.linspace(0.0, 0.3, frames)[:, None] * np.ones(dof) + i
        for i, side in enumerate(sides)
    }
    grip = {side: np.linspace(0.0, 1.0, frames) for side in sides}
    return Skill(name=name, fps=fps, q=q, gripper=grip, source={"type": "test"})


# --------------------------------------------------------------------------- #
# Storage: save / load / discover / delete
# --------------------------------------------------------------------------- #


def test_save_load_roundtrip(tmp_path):
    skill = _skill(sides=("left", "right"))
    skill.measured_q = {
        side: values + 0.01 for side, values in skill.q.items()
    }
    path = skills.save_skill(skill, tmp_path)
    assert path == tmp_path / "demo.json"

    loaded = skills.load_skill(tmp_path, "demo")
    assert loaded.name == "demo"
    assert loaded.fps == 15.0
    assert loaded.sides == ["left", "right"]
    assert loaded.frames == 4
    np.testing.assert_allclose(loaded.q["left"], skill.q["left"])
    np.testing.assert_allclose(loaded.q["right"], skill.q["right"])
    np.testing.assert_allclose(loaded.gripper["left"], skill.gripper["left"])
    np.testing.assert_allclose(loaded.measured_q["left"], skill.measured_q["left"])
    assert loaded.source == {"type": "test"}
    assert loaded.created  # stamped at save time


def test_load_legacy_skill_without_measured_reference(tmp_path):
    payload = {
        "version": 1,
        "name": "legacy",
        "fps": 15.0,
        "q": {"left": [[0.0] * 7]},
    }
    (tmp_path / "legacy.json").write_text(json.dumps(payload))

    loaded = skills.load_skill(tmp_path, "legacy")
    assert loaded.measured_q == {}
    np.testing.assert_allclose(loaded.q["left"], np.zeros((1, 7)))


def test_save_overwrites_same_name(tmp_path):
    skills.save_skill(_skill(frames=4), tmp_path)
    skills.save_skill(_skill(frames=9), tmp_path)
    assert skills.load_skill(tmp_path, "demo").frames == 9
    assert len(skills.discover_skills(tmp_path)) == 1


def test_discover_lists_and_skips_corrupt(tmp_path):
    skills.save_skill(_skill(name="a"), tmp_path)
    skills.save_skill(_skill(name="b", frames=6), tmp_path)
    (tmp_path / "broken.json").write_text("{not json")
    infos = skills.discover_skills(tmp_path)
    assert [i.name for i in infos] == ["a", "b"]
    b = infos[1]
    assert b.frames == 6 and b.sides == ("left",) and b.fps == 15.0
    assert b.duration_s == pytest.approx(6 / 15.0)


def test_discover_missing_root_is_empty(tmp_path):
    assert skills.discover_skills(tmp_path / "nope") == []


def test_delete_skill(tmp_path):
    skills.save_skill(_skill(), tmp_path)
    skills.delete_skill(tmp_path, "demo")
    assert skills.discover_skills(tmp_path) == []
    skills.delete_skill(tmp_path, "demo")  # idempotent


def test_rename_skill(tmp_path):
    skills.save_skill(_skill(name="old"), tmp_path)
    before = skills.load_skill(tmp_path, "old")
    path = skills.rename_skill(tmp_path, "old", "new")
    assert path == tmp_path / "new.json"
    assert [i.name for i in skills.discover_skills(tmp_path)] == ["new"]
    loaded = skills.load_skill(tmp_path, "new")
    assert loaded.name == "new"                    # embedded name follows the file
    assert loaded.created == before.created       # provenance preserved
    assert loaded.source == before.source
    np.testing.assert_allclose(loaded.q["left"], before.q["left"])
    # Same-name rename is a no-op; a missing source or taken target refuses.
    assert skills.rename_skill(tmp_path, "new", "new") == tmp_path / "new.json"
    skills.save_skill(_skill(name="other"), tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        skills.rename_skill(tmp_path, "new", "other")
    with pytest.raises(ValueError, match="not found"):
        skills.rename_skill(tmp_path, "ghost", "x")
    with pytest.raises(ValueError, match="invalid skill name"):
        skills.rename_skill(tmp_path, "new", "bad/name")
    assert sorted(i.name for i in skills.discover_skills(tmp_path)) == ["new", "other"]


def test_bad_names_and_bad_files_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="invalid skill name"):
        skills.save_skill(_skill(name="../evil"), tmp_path)
    with pytest.raises(ValueError, match="invalid skill name"):
        skills.load_skill(tmp_path, "a/b")
    with pytest.raises(ValueError, match="not found"):
        skills.load_skill(tmp_path, "ghost")
    with pytest.raises(ValueError, match="no skill selected"):
        skills.load_skill(tmp_path, None)
    # A future format version must refuse loudly, not half-load.
    payload = {"version": skills.FORMAT_VERSION + 1, "name": "future",
               "fps": 15.0, "q": {"left": [[0.0] * 7]}}
    (tmp_path / "future.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="format version"):
        skills.load_skill(tmp_path, "future")


def test_skill_validate_rejects_empty_and_bad_shapes():
    with pytest.raises(ValueError, match="no joint trajectory"):
        Skill(name="x", fps=15.0, q={}).validate()
    with pytest.raises(ValueError, match="fps"):
        Skill(name="x", fps=0.0, q={"left": np.zeros((2, 7))}).validate()
    with pytest.raises(ValueError, match="frames, dof"):
        Skill(name="x", fps=15.0, q={"left": np.zeros(7)}).validate()


# --------------------------------------------------------------------------- #
# Teach type 1: from a recorded episode
# --------------------------------------------------------------------------- #


def test_layout_parsing_from_stored_names():
    state_names = [f"left.q.{j}" for j in range(7)] + [f"right.q.{j}" for j in range(7)]
    q_index = skills._state_q_index(state_names)
    assert q_index["left"] == list(range(7))
    assert q_index["right"] == list(range(7, 14))
    action_names = [f"left.q_d.{j}" for j in range(7)] + ["left.gripper", "right.gripper"]
    assert skills._action_qd_index(action_names) == {"left": list(range(7))}
    assert skills._gripper_index(action_names) == {"left": 7, "right": 8}


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    pytest.importorskip("lerobot")
    from test_replay import _build_dataset

    from dual_flexiv_control.dashboard import storage

    root = str(tmp_path_factory.mktemp("skills_ds"))
    _build_dataset(root, "dfc/teach", n_episodes=2, frames_per_ep=6)
    return storage.discover_datasets(root)[0]


def test_skill_from_episode_extracts_commanded_qd_measured_q_and_gripper(dataset):
    skill = skills.skill_from_episode(dataset.path, dataset.repo_id, 0, "taught")
    assert skill.name == "taught"
    assert skill.fps == 15.0
    assert sorted(skill.sides) == ["left", "right"]
    assert skill.frames == 6
    # The fixture commands left q_d=0.01*i and right q_d=0.02*i.
    np.testing.assert_allclose(skill.q["left"][0], np.zeros(7))
    np.testing.assert_allclose(skill.q["left"][-1], np.full(7, 0.05))
    np.testing.assert_allclose(skill.q["right"][-1], np.full(7, 0.10))
    # Measured q remains available as a reference, not as the replay command.
    np.testing.assert_allclose(skill.measured_q["left"][0], np.arange(7.0))
    np.testing.assert_allclose(skill.measured_q["right"][-1], np.arange(7.0) + 10)
    # Gripper action was 0.1*i (left) / 0.2*i (right).
    np.testing.assert_allclose(skill.gripper["left"], 0.1 * np.arange(6.0), atol=1e-6)
    np.testing.assert_allclose(skill.gripper["right"], 0.2 * np.arange(6.0), atol=1e-6)
    assert skill.source["type"] == "episode"
    assert skill.source["repo_id"] == dataset.repo_id
    assert skill.source["episode_index"] == 0
    assert skill.source["joint_command_source"] == "action.q_d"


def test_skill_from_episode_roundtrips_through_disk(dataset, tmp_path):
    skill = skills.skill_from_episode(dataset.path, dataset.repo_id, 1, "taught2")
    skills.save_skill(skill, tmp_path)
    loaded = skills.load_skill(tmp_path, "taught2")
    np.testing.assert_allclose(loaded.q["left"], skill.q["left"])
    np.testing.assert_allclose(loaded.measured_q["left"], skill.measured_q["left"])
    assert loaded.frames == 6 and loaded.fps == 15.0


def test_skill_from_episode_accepts_canonical_reference(dataset):
    skill = skills.skill_from_episode_ref(dataset.episode_ref(0), "from-ref")
    assert skill.source["repo_id"] == dataset.repo_id
    assert skill.source["episode_index"] == 0


# --------------------------------------------------------------------------- #
# The replay loop (fake brain — no processes, no hardware)
# --------------------------------------------------------------------------- #


def _qpos_arm() -> ArmCfg:
    ctrl = ControlCfg(
        kind="qpos",
        mode="NRT_JOINT_IMPEDANCE",
        send_fn="SendJointPosition",
        command={"q_d": 7, "dq_d": 7, "dq_max": 7, "ddq_max": 7},
        streamed=["q_d", "dq_d"],
    )
    return ArmCfg(serial="sim", streams={}, control=ctrl, control_enabled=True)


class FakeBrain:
    """Scripted measured-q source + setpoint sink (the Brain surface SkillLoop uses)."""

    def __init__(self, q: dict[str, np.ndarray], track: bool = True):
        self.q = dict(q)          # side -> measured q returned by latest()
        self.track = track        # measured q instantly follows the last command
        self.commands: list[tuple[str, np.ndarray]] = []
        self.gripper_commands: list[tuple[str, float]] = []

    def latest(self, name: str) -> Samples:
        side = name.split("/")[0]
        q = self.q.get(side)
        if q is None:
            return Samples(np.zeros((0, 7)), np.zeros(0, np.int64), np.zeros(0, np.int64))
        return Samples(
            np.asarray(q, dtype=np.float64)[None, :],
            np.array([1], np.int64),
            np.array([0], np.int64),
        )

    def command(self, side: str, setpoint: np.ndarray) -> None:
        self.commands.append((side, np.asarray(setpoint, dtype=np.float64)))
        if self.track:  # like the sim arm: snap onto the commanded q_d
            self.q[side] = np.asarray(setpoint, dtype=np.float64)[:7]

    def command_gripper(self, side: str, value: float) -> None:
        self.gripper_commands.append((side, float(value)))


def test_qpos_interpolation_is_linear_and_holds_gripper():
    arm = _qpos_arm()
    layout = DFCStateActionLayout.from_arms({"left": arm}, [], ["left"])
    start = layout.pack_action(
        {"left": np.zeros(7)}, {"left": 0.0}, dtype=np.float64
    )
    end = layout.pack_action(
        {"left": np.ones(7)}, {"left": 1.0}, dtype=np.float64
    )

    quarter = interpolate_qpos_action(start, end, 0.25, layout, {"left": arm})
    np.testing.assert_allclose(quarter[:7], 0.25)
    assert quarter[layout.gripper_index("left")] == 0.0
    np.testing.assert_allclose(
        interpolate_qpos_action(start, end, 1.0, layout, {"left": arm}), end
    )


def test_skill_loop_replays_to_completion():
    skill = _skill(frames=5, fps=200.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_settle_s=0.0, settle_s=0.0
    )
    assert loop.run(threading.Event()) is True
    # Every posted setpoint is a full [q_d, dq_d] vector with zero feedforward.
    assert all(sp.shape == (14,) for _side, sp in brain.commands)
    assert all(np.all(sp[7:] == 0.0) for _side, sp in brain.commands)
    np.testing.assert_allclose(brain.commands[-1][1][:7], skill.q["left"][-1])
    assert brain.gripper_commands
    assert brain.gripper_commands[-1][0] == "left"
    assert brain.gripper_commands[-1][1] == 1.0
    assert loop.frames_posted >= skill.frames - 1


def test_skill_loop_reports_each_executed_replay_step():
    skill = _skill(frames=5, fps=200.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    recorded = []
    loop = SkillLoop(
        brain,
        skill,
        {"left": _qpos_arm()},
        start_settle_s=0.0,
        settle_s=0.0,
        on_step=lambda index, action: recorded.append((index, action.copy())),
    )

    assert loop.run(threading.Event()) is True
    assert [index for index, _action in recorded] == list(range(skill.frames))
    np.testing.assert_allclose(recorded[-1][1], loop._action(skill.frames - 1))


def test_skill_recording_schema_and_task_repo_identity():
    class Observer:
        def recording_features(self):
            return {
                "observation.state": {
                    "dtype": "float32", "shape": (7,),
                    "names": [f"left.q.{i}" for i in range(7)],
                }
            }

    from dual_flexiv_control.skills import SkillFrameBuilder
    from dual_flexiv_control.skills import skill_replay_metadata
    from dual_flexiv_control.skills import skill_replay_repo_id

    skill = _skill()
    task = SimpleNamespace(
        language_instruction="Pick the cube.",
        collection=SimpleNamespace(repo_id="dfc/pick"),
    )
    layout = DFCStateActionLayout.from_arms(
        {"left": _qpos_arm()}, [], ["left"]
    )
    builder = SkillFrameBuilder(Observer(), layout)
    features = builder.features()

    assert skill_replay_repo_id(task, skill) == "dfc/pick_skill_demo"
    assert features["action"]["names"] == layout.action_names
    assert features["skill.source_index"]["dtype"] == "int64"
    frame = builder.build(
        {"observation.state": np.arange(7), "task": "Pick the cube."},
        np.arange(layout.dim),
        source_index=3,
    )
    assert frame["action"].dtype == np.float32
    assert frame["skill.source_index"][0] == 3
    metadata = skill_replay_metadata(
        task=task,
        task_name="pick",
        skill=skill,
        run_id="r1",
        control_sides=["left"],
        frequency_hz=15.0,
        command_frequency_hz=100.0,
        recorded_frames=4,
        completed=True,
        error=None,
    )
    assert metadata["task"]["collection_repo_id"] == "dfc/pick"
    assert metadata["task"]["name"] == "pick"
    assert metadata["skill"]["name"] == "demo"
    assert metadata["replay"]["command_frequency_hz"] == pytest.approx(100.0)
    assert metadata["replay"]["joint_interpolation"] == "linear"
    assert metadata["replay"]["gripper_mode"] == "recorded"
    assert metadata["replay"]["gripper_closed_threshold"] is None
    assert metadata["replay"]["gripper_interpolation"] == "zero_order_hold"
    assert metadata["replay"]["completed"] is True


def test_skill_loop_replays_raw_source_endpoints():
    skill = _skill(frames=5, fps=200.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(
        brain,
        skill,
        {"left": _qpos_arm()},
        start_settle_s=0.0,
        settle_s=0.0,
    )

    assert loop.run(threading.Event()) is True
    np.testing.assert_allclose(brain.commands[-1][1][:7], skill.q["left"][-1])
    assert brain.gripper_commands[-1][0] == "left"
    assert brain.gripper_commands[-1][1] == pytest.approx(
        1.0
    )


def test_skill_loop_preserves_recorded_gripper_values_in_commands_and_recording():
    values = np.array([0.0, 0.2, 0.64, 0.65, 0.650001, 0.83, 1.0, 0.42])
    skill = _skill(frames=len(values))
    skill.gripper["left"] = values.copy()
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(brain, skill, {"left": _qpos_arm()})
    recorded = [loop._post(i)[loop.layout.gripper_index("left")]
                for i in range(skill.frames)]
    np.testing.assert_array_equal(recorded, values)
    np.testing.assert_array_equal([v for _, v in brain.gripper_commands], values)
    # Faster joint-command ticks must hold, rather than interpolate or threshold,
    # the original gripper command between source frames.
    midway = interpolate_qpos_action(loop._action(1), loop._action(2), 0.5,
                                    loop.layout, loop.control_arms)
    loop.action_executor.step(midway)
    assert brain.gripper_commands[-1] == ("left", 0.2)


def test_skill_loop_binarizes_gripper_strictly_above_threshold():
    skill = _skill(frames=2, fps=15.0)
    skill.gripper["left"] = np.array([0.65, 0.650001])
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()},
        gripper_closed_threshold=0.65,
    )

    loop._post(0)
    loop._post(1)

    assert brain.gripper_commands == [("left", 0.0), ("left", 1.0)]


def test_binary_repeat_and_eval_dispatch_identically_through_shared_executor():
    """Explicit binary replay and eval retain the same threshold semantics."""
    skill = _skill(frames=3, fps=15.0)
    skill.gripper["left"] = np.array([0.0, 1.0, 1.0])
    arm = _qpos_arm()

    repeat_brain = FakeBrain({"left": skill.q["left"][0].copy()})
    repeat = SkillLoop(
        repeat_brain,
        skill,
        {"left": arm},
        gripper_closed_threshold=0.65,
    )
    raw_actions = np.stack([repeat._action(index) for index in range(skill.frames)])
    for index in range(skill.frames):
        repeat._post(index)

    class EvalBrain(FakeBrain):
        def observe(self):
            return {}

    class Observer:
        def build(self, snapshot):
            return {"observation.state": np.zeros(7), "task": "test"}

        def missing(self, snapshot):
            return []

    class Policy:
        def infer(self, observation):
            return raw_actions

    eval_brain = EvalBrain({"left": skill.q["left"][0].copy()})
    evaluation = EvalLoop(
        eval_brain,
        Observer(),
        Policy(),
        repeat.layout,
        {"left": arm},
        num_timesteps=skill.frames,
        gripper_closed_threshold=0.65,
        horizon_arms={},
    )
    for _ in range(skill.frames):
        assert evaluation.tick() is True

    assert isinstance(repeat.action_executor, ActionExecutor)
    assert isinstance(evaluation.action_executor, ActionExecutor)
    assert [side for side, _ in repeat_brain.commands] == ["left"] * skill.frames
    assert [side for side, _ in eval_brain.commands] == ["left"] * skill.frames
    np.testing.assert_allclose(
        np.stack([command for _, command in repeat_brain.commands]),
        np.stack([command for _, command in eval_brain.commands]),
    )
    assert repeat_brain.gripper_commands == eval_brain.gripper_commands
    assert [value for _, value in eval_brain.gripper_commands] == [0.0, 1.0, 1.0]


def test_skill_loop_rejects_invalid_action_processing_settings():
    skill = _skill()
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    with pytest.raises(ValueError, match="command_frequency_hz"):
        SkillLoop(brain, skill, {"left": _qpos_arm()}, command_frequency_hz=0.0)

    with pytest.raises(ValueError, match="gripper_closed_threshold"):
        SkillLoop(
            brain, skill, {"left": _qpos_arm()}, gripper_closed_threshold=1.1
        )


def test_skill_loop_holds_first_target_until_converged():
    skill = _skill(frames=3, fps=200.0)
    # Start far away, and do NOT track commands: convergence must gate replay.
    brain = FakeBrain({"left": skill.q["left"][0] + 1.0}, track=False)
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_tolerance=0.05,
        start_timeout_s=0.5, settle_s=0.0,
    )
    with pytest.raises(RuntimeError, match="start pose"):
        loop.run(threading.Event())
    # Only the first frame's target was ever posted while (not) converging.
    first = skill.q["left"][0]
    assert brain.commands
    for _side, sp in brain.commands:
        np.testing.assert_allclose(sp[:7], first)


def test_skill_loop_missing_measured_q_times_out():
    skill = _skill(frames=3, fps=200.0)
    brain = FakeBrain({}, track=False)  # the q stream never produces
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_timeout_s=0.3, settle_s=0.0
    )
    with pytest.raises(RuntimeError, match="start pose"):
        loop.run(threading.Event())


def test_skill_loop_stop_event_aborts():
    skill = _skill(frames=3, fps=200.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    stop = threading.Event()
    stop.set()
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_settle_s=0.0, settle_s=0.0
    )
    assert loop.run(stop) is False


def test_skill_loop_drives_only_matching_sides():
    skill = _skill(frames=3, fps=200.0, sides=("left", "right"))
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    # Only the left arm is offered — the right side of the skill is ignored.
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_settle_s=0.0, settle_s=0.0
    )
    assert loop.run(threading.Event()) is True
    assert {side for side, _sp in brain.commands} == {"left"}
    with pytest.raises(ValueError, match="no driveable arm"):
        SkillLoop(brain, _skill(sides=("right",)), {"left": _qpos_arm()})


def test_skill_loop_low_fps_interpolates_for_the_deadman():
    # 3 frames at 5 fps = 0.4 s of trajectory; interpolated commands keep the
    # arm's staleness deadman fed while tracing each joint-space segment.
    skill = _skill(frames=3, fps=5.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(
        brain, skill, {"left": _qpos_arm()}, start_settle_s=0.0, settle_s=0.0
    )
    assert loop.run(threading.Event()) is True
    assert len(brain.commands) > skill.frames
    live_q = np.stack([setpoint[:7] for _side, setpoint in brain.commands])[:, 0]
    assert np.any((skill.q["left"][0, 0] < live_q) & (live_q < skill.q["left"][1, 0]))


def test_skill_loop_requires_continuous_start_settle():
    skill = _skill(frames=1, fps=50.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})
    loop = SkillLoop(
        brain,
        skill,
        {"left": _qpos_arm()},
        start_settle_s=0.05,
        settle_s=0.0,
    )

    started = time.monotonic()
    assert loop.run(threading.Event()) is True
    assert time.monotonic() - started >= 0.045


def test_skill_loop_aborts_instead_of_catch_up_posting():
    skill = _skill(frames=3, fps=20.0)
    brain = FakeBrain({"left": skill.q["left"][0].copy()})

    def block_first_record(index, _action):
        if index == 0:
            time.sleep(0.08)

    loop = SkillLoop(
        brain,
        skill,
        {"left": _qpos_arm()},
        start_settle_s=0.0,
        settle_s=0.0,
        on_step=block_first_record,
    )

    with pytest.raises(RuntimeError, match="aborting instead of skipping"):
        loop.run(threading.Event())
    assert loop.frames_posted == 1


def test_skill_recording_worker_does_not_block_command_thread():
    from dual_flexiv_control.skills import _SkillRecordingWorker

    entered = threading.Event()
    release = threading.Event()

    class Observer:
        def build(self, snapshot):
            return {"observation.state": snapshot["state"], "task": "test"}

        def missing(self, snapshot):
            return []

    class Brain:
        def observe(self):
            return {"state": np.zeros(1)}

    class FrameBuilder:
        def build(self, observation, action, source_index):
            return {"source_index": source_index, "action": action}

    class Recorder:
        def __init__(self):
            self.frames = []

        def add_frame(self, frame, **_kwargs):
            if not self.frames:
                entered.set()
                assert release.wait(1.0)
            self.frames.append(frame)

    recorder = Recorder()
    worker = _SkillRecordingWorker(recorder, Brain(), Observer(), FrameBuilder(), {})
    try:
        worker.submit(0, np.zeros(1), 10)
        assert entered.wait(1.0)
        started = time.monotonic()
        worker.submit(1, np.ones(1), 20)
        worker.submit(2, np.full(1, 2.0), 30)
        assert time.monotonic() - started < 0.05
    finally:
        release.set()
        worker.close()

    assert worker.recorded_frames == 3
    assert [frame["source_index"] for frame in recorder.frames] == [0, 1, 2]


def test_skill_recording_failure_is_reported_only_after_control():
    from dual_flexiv_control.skills import _SkillRecordingWorker

    attempted = threading.Event()

    class Brain:
        def observe(self):
            attempted.set()
            raise RuntimeError("camera unavailable")

    worker = _SkillRecordingWorker(
        SimpleNamespace(),
        Brain(),
        SimpleNamespace(),
        SimpleNamespace(),
        {},
    )
    # Enqueuing remains non-blocking and does not surface observation failures to
    # the command loop. Teardown reports the failure after control has ended.
    worker.submit(0, np.zeros(1), 10)
    assert attempted.wait(1.0)
    worker.submit(1, np.ones(1), 20)
    with pytest.raises(RuntimeError, match="recording failed"):
        worker.close()


# --------------------------------------------------------------------------- #
# Phase wiring: coeffs + consumer construction
# --------------------------------------------------------------------------- #


def _compose(overrides):
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from dual_flexiv_control.configs import register_configs

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    return OmegaConf.to_object(cfg)


@pytest.mark.parametrize("task", ["replug", "replug_right"])
@pytest.mark.parametrize("name", ["replug-ep30", "replug-ep19"])
def test_right_wrist_skill_replay_uses_separate_dataset(tmp_path, task, name):
    from dual_flexiv_control.system import build_consumer

    skills.save_skill(_skill(name=name, sides=("left", "right")), tmp_path)
    overrides = [
        f"task={task}", "runtime.phase=skill",
        f"skill.root={tmp_path}", f"skill.name={name}",
    ]
    original = build_consumer(_compose(["rig=bimanual", *overrides]), "old")
    wrist = build_consumer(_compose(["rig=right_wrist", *overrides]), "new")
    assert wrist.drive_sides == ["right"]
    assert wrist.recording_repo_id == f"dfc/{task}_skill_{name}_right_wrist"
    assert wrist.recording_repo_id != original.recording_repo_id
    assert wrist.skill.sides == ["left", "right"]
    assert list(wrist.cameras) == ["wrist_right"]


def test_skill_phase_coeffs_and_consumer(tmp_path):
    from dual_flexiv_control.skills import SkillNode
    from dual_flexiv_control.system import active_coeffs
    from dual_flexiv_control.system import build_consumer

    skills.save_skill(_skill(), tmp_path)
    config = _compose([
        "rig=bimanual", "runtime.phase=skill",
        f"skill.root={tmp_path}", "skill.name=demo",
        "arms.left.control_enabled=true",
    ])
    assert active_coeffs(config) is config.skill.coeffs
    consumer = build_consumer(config, "rid")
    assert isinstance(consumer, SkillNode)
    assert consumer.name == "skill"
    assert consumer.recording_repo_id == "dfc/bimanual_skill_demo"
    assert config.brain.rate_hz == pytest.approx(200.0)
    assert consumer.command_frequency_hz == pytest.approx(
        config.brain.rate_hz
    )
    assert config.skill.binarize_gripper is False
    assert consumer.gripper_closed_threshold is None
    assert consumer.task is config.task
    assert consumer.recording is config.recording
    assert consumer.cameras is config.cameras
    assert consumer.factr is config.factr
    assert "factr/left" in consumer.live_visualization_stream_names
    assert (
        "factr/telemetry/left/model_q_rad"
        in consumer.live_visualization_stream_names
    )
    assert "cam/static/depth" not in consumer.live_visualization_stream_names
    assert config.skill.gripper_closed_threshold == pytest.approx(0.65)
    # Only the taught side that is control-enabled with a qpos kind is driven.
    assert consumer.drive_sides == ["left"]


def test_skill_binary_replay_is_explicitly_opt_in(tmp_path):
    from dual_flexiv_control.system import build_consumer

    skills.save_skill(_skill(), tmp_path)
    config = _compose([
        "rig=bimanual", "runtime.phase=skill", f"skill.root={tmp_path}",
        "skill.name=demo", "skill.binarize_gripper=true",
        "skill.gripper_closed_threshold=0.7",
    ])
    consumer = build_consumer(config, "rid")
    assert consumer.gripper_closed_threshold == pytest.approx(0.7)


def test_skill_config_validates_replay_timing_settings():
    from dual_flexiv_control.configs import SkillCfg

    config = SkillCfg()
    assert config.start_tolerance == pytest.approx(0.02)
    assert config.start_settle_s == pytest.approx(0.5)
    assert config.settle_s == pytest.approx(0.1)

    with pytest.raises(ValueError, match="start_tolerance"):
        SkillCfg(start_tolerance=0.0)
    with pytest.raises(ValueError, match="start_settle_s"):
        SkillCfg(start_settle_s=-0.1)


def test_skill_control_matches_collection_and_eval():
    config = _compose(["rig=bimanual", "task=replug", "runtime.phase=skill"])

    # Replay must use the same qpos impedance controller and phase coefficients
    # as the trajectory's collection/eval paths, rather than a stiffer skill-only
    # preset that changes the demonstrated dynamics.
    assert config.skill.coeffs == config.task.collection.coeffs
    assert config.skill.coeffs == config.task.eval.coeffs
    assert config.policy.control.mode == "NRT_JOINT_IMPEDANCE"


def test_skill_phase_requires_an_existing_skill(tmp_path):
    from dual_flexiv_control.system import build_consumer

    config = _compose([
        "runtime.phase=skill", f"skill.root={tmp_path}", "skill.name=ghost",
    ])
    with pytest.raises(ValueError, match="not found"):
        build_consumer(config, "rid")
    config = _compose(["runtime.phase=skill", f"skill.root={tmp_path}"])
    with pytest.raises(ValueError, match="no skill selected"):
        build_consumer(config, "rid")


def test_task_configured_reset_skill_may_come_from_a_separate_task(tmp_path):
    from dual_flexiv_control.skills import SkillNode
    from dual_flexiv_control.system import build_consumer

    skill = _skill(name="reset-demo")
    skill.source["task_name"] = "reset-only-task"
    skills.save_skill(skill, tmp_path)
    common = [
        "rig=bimanual",
        "runtime.phase=skill",
        f"skill.root={tmp_path}",
        "skill.name=reset-demo",
        "arms.left.control_enabled=true",
    ]

    ordinary = _compose(common)
    with pytest.raises(ValueError, match="belongs to task"):
        build_consumer(ordinary, "rid", task_name="default")

    configured_reset = _compose([*common, "task.reset_skill=reset-demo"])
    consumer = build_consumer(configured_reset, "rid", task_name="default")
    assert isinstance(consumer, SkillNode)
    assert consumer.task_name == "default"
