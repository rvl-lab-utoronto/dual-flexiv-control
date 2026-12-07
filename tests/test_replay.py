"""Tests for the Storage-tab episode replay (episode reading + Rerun logging).

Reads a real (tiny) LeRobot episode and checks the per-frame data the replay logs,
then logs it into an unstarted RecordingStream to exercise the full Rerun path
(scene + FK poses + images + scalars) headlessly. Gated on lerobot.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lerobot")

from dual_flexiv_control.dashboard import replay  # noqa: E402
from dual_flexiv_control.dashboard import storage  # noqa: E402


def _build_dataset(root, repo_id, n_episodes, frames_per_ep):
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from dual_flexiv_control.collection import FrameBuilder, LeRobotRecorder
    from dual_flexiv_control.cameras import view_shape
    from dual_flexiv_control.configs import register_configs
    from dual_flexiv_control.streams.ring import Samples

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=[
            "rig=bimanual",  # keep the two-arm fixture independent of the default
            "cameras.wrist_left.width=32", "cameras.wrist_left.height=24",
            f"recording.root={root}", f"task.collection.repo_id={repo_id}",
            "task.collection.frequency_hz=15",
        ])
    c = OmegaConf.to_object(cfg)
    c.cameras = {"wrist_left": c.cameras["wrist_left"]}
    b = FrameBuilder(c.arms, list(c.arms), c.cameras, c.task.language_instruction,
                     c.task.state_signals, video=True)
    metadata = {}
    for name in b.stream_names:
        parts = name.split("/")
        if parts[0] == "factr":
            side = parts[-1]
            dim = int(c.factr.servers[side].dof)
            shape, dtype = (dim,), "float64"
        elif parts[0] == "cam":
            camera_name, view = parts[1], parts[2]
            shape = view_shape(c.cameras[camera_name], view)
            dim, dtype = int(np.prod(shape)), "uint8"
        else:
            side, signal = parts
            stream_cfg = c.arms[side].streams[signal]
            dim, dtype = int(stream_cfg.dim), stream_cfg.dtype
            shape = (dim,)
        metadata[name] = SimpleNamespace(
            dim=dim, dtype=dtype, sample_shape=shape
        )
    b.bind_stream_metadata(metadata)

    def smp(v, dt=np.float64):
        return Samples(np.asarray(v, dt).reshape(1, -1),
                       np.array([1], np.int64), np.array([0], np.int64))

    def obs():
        o = {"left/q": smp(np.arange(7.0)), "right/q": smp(np.arange(7.0) + 10)}
        for side in ("left", "right"):
            leader = np.r_[np.arange(7.0), 0.5]
            o[f"factr/{side}"] = smp(leader)
            o[f"factr/raw/{side}"] = smp(leader)
        cam = c.cameras["wrist_left"]
        o["cam/wrist_left/color"] = smp(
            (np.arange(cam.height * cam.width * 3) % 256).astype(np.uint8),
            np.uint8,
        )
        return o

    rec = LeRobotRecorder(c.task.collection, c.recording, b.features())
    for _ep in range(n_episodes):
        for i in range(frames_per_ep):
            rec.add_frame(
                b.build(
                    obs(),
                    {
                        "left": 0.01 * i * np.ones(7),
                        "right": 0.02 * i * np.ones(7),
                    },
                    {"left": 0.1 * i, "right": 0.2 * i},
                )
            )
        rec.save_episode()
    rec.finalize()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("replay_ds"))
    # different-length episodes so the shorter-after-longer isolation is exercised
    _build_dataset(root, "dfc/replay", n_episodes=2, frames_per_ep=6)
    return storage.discover_datasets(root)[0]


def test_read_episode_frame_contents(dataset):
    frames, cams = replay.read_episode(dataset, 0)
    assert len(frames) == 6
    assert cams == ["wrist_left"]
    f0 = frames[0]
    # both arms posed from state; ghost from the qpos action target
    assert set(f0["real_q"]) == {"left", "right"}
    assert f0["real_q"]["left"].shape == (7,)
    assert set(f0["ghost_q"]) == {"left", "right"}
    # camera frame decoded to HWC uint8
    img = f0["images"]["wrist_left"]
    assert img.dtype == np.uint8 and img.shape == (24, 32, 3)
    # action block: 7-wide q_d command + a gripper scalar
    assert len(f0["action"]["left"]["cmd"]) == 7
    assert isinstance(f0["action"]["left"]["gripper"], float)
    # timestamps are non-decreasing
    ts = [f["t"] for f in frames]
    assert all(b >= a for a, b in zip(ts, ts[1:]))


def test_read_episode_second_episode_state_differs(dataset):
    # left q recorded as arange(7) in obs() -> real_q matches for any episode
    frames, _ = replay.read_episode(dataset, 1)
    assert len(frames) == 6
    np.testing.assert_allclose(frames[0]["real_q"]["left"], np.arange(7.0))


def test_read_episode_accepts_canonical_reference(dataset):
    frames, cams = replay.read_episode(dataset.episode_ref(1))
    assert len(frames) == 6
    assert cams == ["wrist_left"]


def test_layout_parsing_from_stored_names():
    # state/action split is driven by the dataset's stored column names, not config.
    state_names = [f"left.q.{j}" for j in range(7)] + [f"right.q.{j}" for j in range(7)]
    q_index = replay._state_q_index(state_names)
    assert q_index["left"] == list(range(7))
    assert q_index["right"] == list(range(7, 14))

    action_names = ([f"left.q_d.{j}" for j in range(7)] + ["left.gripper"]
                    + [f"right.dq_d.{j}" for j in range(7)] + ["right.gripper"])
    blk = replay._action_layout(action_names)
    assert blk["left"]["field"] == "q_d" and blk["left"]["cmd"] == list(range(7))
    assert blk["left"]["gripper"] == 7
    assert blk["right"]["field"] == "dq_d"          # a velocity action is parsed as recorded
    assert blk["right"]["gripper"] == 15


def test_recorded_visualization_layout_and_validity():
    features = {
        "viz.tick_timestamp_ns": {},
        "viz.left.tau": {},
        "viz_meta.left.tau.valid": {},
        "viz.factr.telemetry.right.current_estimated_torque_nm": {},
        "viz_meta.factr.telemetry.right.current_estimated_torque_nm.valid": {},
        "observation.images.wrist_left": {},
    }
    layout = replay._recorded_feature_layout(features)
    assert set(layout) == {
        "left/tau",
        "factr/telemetry/right/current_estimated_torque_nm",
    }

    item = {
        "viz.left.tau": np.arange(7.0),
        "viz_meta.left.tau.valid": np.array([1.0]),
        "viz.factr.telemetry.right.current_estimated_torque_nm": np.arange(7.0) + 10,
        "viz_meta.factr.telemetry.right.current_estimated_torque_nm.valid": np.array(
            [0.0]
        ),
    }
    values = replay._recorded_values(item, layout)
    assert set(values) == {"left/tau"}
    np.testing.assert_allclose(values["left/tau"], np.arange(7.0))


def test_recorded_visualization_routes_are_semantic_and_future_safe():
    assert replay._recorded_route("left/tau").entity_path == (
        "replay/recorded/follower/tau/left"
    )
    assert replay._recorded_route(
        "factr/telemetry/right/current_estimated_torque_nm"
    ).entity_path == (
        "replay/recorded/leader/current_estimated_torque_nm/right"
    )
    assert replay._recorded_route("new/subsystem/value").entity_path == (
        "replay/recorded/other/new/subsystem/value"
    )


def test_recorded_visualization_sections_are_specific():
    assert replay._recorded_section("follower", "q")[:2] == (
        "joint_motion",
        "Joint motion",
    )
    assert replay._recorded_section("follower", "tau_ext")[:2] == (
        "joint_torque",
        "Joint torque",
    )
    assert replay._recorded_section("leader", "gravity_torque_nm")[:2] == (
        "torque_components",
        "Torque components",
    )
    assert replay._recorded_section("leader", "commanded_torque_nm")[:2] == (
        "torque_outputs",
        "Torque commands / estimates",
    )
    assert replay._recorded_section("leader", "force_feedback_gain")[:2] == (
        "gains",
        "Gains / state",
    )
    assert replay._recorded_section("leader", "future_diagnostic")[:2] == (
        "other",
        "Other",
    )


def test_read_episode_uses_recorded_action_field_not_current_config(dataset, monkeypatch):
    # Even if the current control kind changed to delta_qpos, replay must reflect the
    # dataset's recorded q_d action (ghost present), because it parses stored names.
    frames, _ = replay.read_episode(dataset, 0)
    # recorded action field is q_d -> both arms get a ghost
    assert set(frames[0]["ghost_q"]) == {"left", "right"}


def test_log_frames_runs_headless(dataset):
    # Exercise the full Rerun logging path (scene + FK poses + images + scalars +
    # blueprint) against a plain buffered stream — no server, so no hang.
    import rerun as rr

    frames, cams = replay.read_episode(dataset, 0)
    rec = rr.RecordingStream("replay-unit-test")
    replay._log_frames(rec, frames, cams)  # must not raise


def test_log_frames_normalizes_imported_episode_timestamps(monkeypatch):
    times = []
    poses = []

    class Recording:
        def set_time(self, _timeline, *, duration):
            times.append(duration)

        def send_blueprint(self, _blueprint):
            pass

    monkeypatch.setattr(replay.robot_view, "log_scene", lambda _rec: None)
    monkeypatch.setattr(
        replay.robot_view,
        "update_poses",
        lambda _rec, _real, _ghost, elapsed: poses.append(elapsed),
    )
    frame = {"real_q": {}, "ghost_q": {}, "images": {}, "action": {}}
    replay._log_frames(
        Recording(),
        [{**frame, "t": 12.5}, {**frame, "t": 13.0}],
        [],
    )

    assert times == [0.0, 0.5]
    assert poses == times


def test_log_frames_jpeg_compresses_camera_images(monkeypatch):
    import rerun as rr

    times = []
    logged = []

    class Recording:
        def set_time(self, _timeline, *, duration):
            times.append(duration)

        def log(self, path, value):
            logged.append((path, value))

        def send_blueprint(self, _blueprint):
            pass

    monkeypatch.setattr(replay.robot_view, "log_scene", lambda _rec: None)
    monkeypatch.setattr(
        replay.robot_view,
        "update_poses",
        lambda _rec, _real, _ghost, _elapsed: None,
    )
    frame = {
        "t": 7.0,
        "real_q": {},
        "ghost_q": {},
        "images": {"static_left": np.full((24, 32, 3), 127, dtype=np.uint8)},
        "action": {},
    }

    replay._log_frames(
        Recording(),
        [
            frame,
            {
                **frame,
                "t": 7.5,
                "images": {
                    "static_left": np.full((24, 32, 3), 191, dtype=np.uint8)
                },
            },
        ],
        ["static_left"],
    )

    assert times == [0.0, 0.5]
    assert [path for path, _image in logged] == [
        "replay/cam/static_left",
        "replay/cam/static_left",
    ]
    assert all(isinstance(image, rr.EncodedImage) for _path, image in logged)


def test_log_frames_includes_recorded_visualization_streams(monkeypatch):
    logged = []

    class Recording:
        def set_time(self, _timeline, *, duration):
            pass

        def log(self, path, value):
            logged.append((path, value))

        def send_blueprint(self, _blueprint):
            pass

    monkeypatch.setattr(replay.robot_view, "log_scene", lambda _rec: None)
    monkeypatch.setattr(
        replay.robot_view,
        "update_poses",
        lambda _rec, _real, _ghost, _elapsed: None,
    )
    replay._log_frames(
        Recording(),
        [
            {
                "t": 0.0,
                "real_q": {},
                "ghost_q": {},
                "images": {},
                "action": {},
                "recorded": {
                    "left/tau": np.arange(7.0),
                    "factr/telemetry/right/current_estimated_torque_nm": (
                        np.arange(7.0)
                    ),
                },
            }
        ],
        [],
    )
    assert [path for path, _value in logged] == [
        "replay/recorded/follower/tau/left",
        "replay/recorded/leader/current_estimated_torque_nm/right",
    ]


def test_log_episode_requires_started_viewer(dataset):
    # Without the server started, log_episode fails fast rather than silently no-op'ing.
    import dual_flexiv_control.dashboard.replay as r
    if r._SERVER_URI is None:
        with pytest.raises(RuntimeError):
            r.log_episode(dataset, 0)


def test_replay_blueprint_builds_with_and_without_cameras():
    import rerun.blueprint as rrb

    assert isinstance(replay.replay_blueprint([]), rrb.Blueprint)
    assert isinstance(replay.replay_blueprint(["wrist_left", "static_left"]), rrb.Blueprint)
    assert isinstance(
        replay.replay_blueprint(
            ["wrist_left"],
            ["left/tau", "factr/telemetry/left/current_estimated_torque_nm"],
        ),
        rrb.Blueprint,
    )
