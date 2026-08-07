"""Consumer regressions: attached manifests, not local rig dimensions, win."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np


def _qpos_control(dim: int):
    return SimpleNamespace(
        kind="qpos",
        command={"q_d": dim, "dq_d": dim},
        streamed=["q_d", "dq_d"],
    )


def test_policy_layout_uses_attached_state_and_action_dimensions():
    from dual_flexiv_control.policy.loop import _layout_from_stream_metadata

    arm = SimpleNamespace(
        streams={"q": SimpleNamespace(dim=99)},
        control=_qpos_control(99),
    )
    metadata = {
        "left/q": SimpleNamespace(dim=5, sample_shape=(5,)),
    }

    layout = _layout_from_stream_metadata(
        {"left": arm}, ["q"], ["left"], metadata
    )

    assert layout.state_dim == 5
    assert layout.action_dof("left") == 5
    assert layout.action_dim == 6  # five joints plus gripper


def test_factr_teleop_splits_joints_and_gripper_from_stream_payload():
    from dual_flexiv_control.brain import BrainNode

    class Sample:
        n = 1
        newest = np.array([1.0, 2.0, 3.0, 0.25])
        newest_t_ns = time.monotonic_ns()

    class Brain:
        def __init__(self):
            self.commands = []
            self.grippers = []

        def latest(self, name):
            assert name == "factr/left"
            return Sample()

        def command(self, side, value):
            self.commands.append((side, np.asarray(value)))

        def command_gripper(self, side, value):
            self.grippers.append((side, value))

    control = _qpos_control(3)
    arm = SimpleNamespace(control=control)  # deliberately has no rig ``dof``
    factr = SimpleNamespace(servers={"left": object()}, max_age_s=1.0)
    node = BrainNode(
        SimpleNamespace(), SimpleNamespace(), factr, "run", [], {"left": arm}
    )
    node._teleop = {"left": arm}
    node._leader_joint_dims = {"left": 3}
    node._brain = Brain()

    node.process({})

    side, setpoint = node._brain.commands[0]
    assert side == "left"
    np.testing.assert_array_equal(setpoint, [1, 2, 3, 0, 0, 0])
    assert node._brain.grippers == [("left", 0.25)]


def test_viser_rgbd_decode_uses_each_stream_manifest(monkeypatch):
    from dual_flexiv_control.viser import consumer as consumer_module

    monkeypatch.setattr(
        consumer_module.geometry,
        "camera_world_pose",
        lambda _cam: (np.eye(3), np.zeros(3)),
    )
    cam = SimpleNamespace(width=999, height=999, hfov_deg=90.0)
    consumer = consumer_module.ViserConsumer.__new__(consumer_module.ViserConsumer)
    consumer.cameras = {"static": cam}

    rgb_shape, depth_shape = (4, 5, 3), (4, 5)
    rgb_entry = SimpleNamespace(
        name="cam/static/left", dim=int(np.prod(rgb_shape)), sample_shape=rgb_shape
    )
    depth_entry = SimpleNamespace(
        name="cam/static/depth", dim=int(np.prod(depth_shape)), sample_shape=depth_shape
    )
    newest = {
        "cam/static/left": (
            np.arange(rgb_entry.dim, dtype=np.uint8), 0, rgb_entry,
        ),
        "cam/static/depth": (
            np.ones(depth_entry.dim, dtype=np.float32), 0, depth_entry,
        ),
    }

    class Scene:
        update = None

        def update_depth(self, points, colors):
            self.update = (points, colors)

    view = SimpleNamespace(scene=Scene())
    consumer._render_depth(view, newest)

    points, colors = view.scene.update
    assert points.shape == (2, 3)  # stride four over a 4x5 producer frame
    assert colors.shape == (2, 3)


def test_dashboard_camera_decode_uses_registry_shape(tmp_path):
    from dual_flexiv_control.dashboard.cameras import CameraView
    from dual_flexiv_control.dashboard.cameras import get_frame
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams import StreamSpec
    from dual_flexiv_control.streams import StreamWriter

    shape = (4, 5, 3)
    stream = "cam/static/left"
    registry = StreamRegistry(tmp_path, "run")
    writer = StreamWriter.create(
        StreamSpec(
            name=stream,
            dim=int(np.prod(shape)),
            capacity=2,
            dtype="uint8",
            sample_shape=shape,
        ),
        "run",
        registry,
    )
    try:
        writer.write(np.arange(writer.spec.dim, dtype=np.uint8))
        nominal = CameraView(
            key=stream,
            camera="static",
            view="left",
            width=999,
            height=999,
            channels=3,
            dtype="uint8",
        )

        frame, source = get_frame(nominal, runtime_dir=str(tmp_path))

        assert source == "live"
        assert frame.shape == shape
    finally:
        writer.close()
        writer.unlink()
