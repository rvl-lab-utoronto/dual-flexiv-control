"""A local socket pair and ordinary files with the producer's ring layout."""

import json
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_policy_client import RingFormatError, StreamNotFound, Streams
from dfc_policy_client.ring import RING_MAGIC, RING_VERSION
from dfc_skill_server.rig import Rig, StaleObservation
from dfc_skill_server.shared import (
    receive_streams,
    send_streams,
    send_workspace_streams,
    sensor_names,
    sensor_streams,
)
from dual_flexiv_control.policy.code import CodePolicyError, SkillLibrary

CAMERA = "cam/static/left"
DEPTH = {"wrist_depth": "cam/wrist_right/depth", "wrist_right_depth": "cam/wrist_right/depth"}


def publish(root, name, values, stamp):
    values = np.asarray(values)
    dim, capacity = values.size, 4
    dtype = values.dtype.name
    code = ["float32", "float64", "uint8", "uint16"].index(dtype)
    basename = name.replace("/", "_")
    segment = root / basename
    header = np.array([RING_MAGIC, RING_VERSION, capacity, dim, code, 1, 0, 0,
                       0, -1, -1, -1, stamp, 0, 0, 0], dtype=np.int64)
    segment.write_bytes(header.tobytes() + values.tobytes() * capacity)
    (root / f"{basename}.json").write_text(json.dumps({
        "name": name, "dim": dim, "shm_name": basename, "dtype": dtype,
        "capacity": capacity, "sample_shape": values.shape, "rate_hz": 100.0,
    }))
    return segment


def rig(cameras=()):
    layout = SimpleNamespace(sides=["right"], action_dof=lambda side: 7)
    return Rig(layout, cameras=cameras, skills=SkillLibrary(load=False))


def test_descriptor_handoff_live_updates_and_robot_inputs(tmp_path):
    r = rig([CAMERA])
    stamp = time.monotonic_ns()
    q = publish(tmp_path, "right/q", np.arange(7.0), stamp)
    publish(tmp_path, "right/gripper", [0.047, 1.5, 0.0], stamp)
    publish(tmp_path, "right/wrench_world", np.arange(6.0), stamp)
    publish(tmp_path, "left/q", np.arange(7.0), stamp)
    publish(tmp_path, CAMERA, np.zeros((3, 4, 3), dtype=np.uint8), stamp)
    publish(tmp_path, "cam/wrist_right/depth", np.ones((3, 4), dtype=np.float32), stamp)
    publish(tmp_path, "cam/static/right", np.ones((3, 4, 3), dtype=np.uint8), stamp)
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        send_streams(host, source, r.sides, r.cameras, DEPTH)
        host.sendall(b"rpc")
        writer = np.memmap(q, mode="r+", dtype=np.int64)
        q.unlink()  # a descriptor mapping must work without access to any host path
        streams, depth = receive_streams(worker, DEPTH)
        assert worker.recv(3) == b"rpc"
    with streams:
        assert set(streams.names()) == {"right/q", "right/gripper", "right/wrench_world",
                                        CAMERA, "cam/static/right", "cam/wrist_right/depth"}
        with pytest.raises(StreamNotFound):
            streams.value("left/q")
        assert streams.info(CAMERA).sample_shape == (3, 4, 3)
        assert streams.info(CAMERA).shm_name == ""
        assert streams.latest("right/q").newest_t_ns == stamp
        with pytest.raises(ValueError):
            streams._reader("right/q")._data[0, 0] = 123
        robot = r.robot(policy_streams=depth)
        robot._observe(r.observation(streams))
        assert robot.grip_force("right") == 1.5
        assert robot.gripper_width("right") == 0.047
        np.testing.assert_array_equal(robot.wrench("right"), np.arange(6.0))
        assert robot.camera("static_left").shape == (3, 4, 3)
        assert robot.streams == tuple(DEPTH)
        assert 0 <= robot.stream_age("wrist_depth") < 1
        for alias in DEPTH:
            image = robot.stream(alias)
            assert image.shape == (3, 4) and image.dtype == np.float32
            np.testing.assert_array_equal(image, 1)
        with pytest.raises(CodePolicyError, match="not requested"):
            robot.stream("static_depth")
        with pytest.raises(CodePolicyError, match="stale"):
            robot.stream("wrist_depth", max_age_s=0)
        writer.view(np.float64)[23:30] = 4.5
        writer[13] = stamp + 1
        writer[9] = 1
        writer[5] = 2
        np.testing.assert_array_equal(streams.value("right/q"), np.full(7, 4.5))
        assert streams.timestamps("right/q", 2).tolist() == [stamp, stamp + 1]
        depth.close()
    assert not streams.names()


def test_same_sensor_history_for_inspection_live_and_native(tmp_path):
    selected = {"right/q", "right/temperature", "right/dq", "right/ft_sensor_raw",
                "right/wrench_tcp_raw", "right/tau_ext", "right/joint_limits", "right/status",
                CAMERA, "cam/static/right", "cam/wrist_right/color", "cam/wrist_right/stereo",
                "cam/overhead/depth", "cam/overhead/left"}
    excluded = {"left/q", "left/temperature", "cam/wrist_left/color", "cam/other/left",
                "right/command", "cam/static/command", "policy/actions"}
    depth = {"overhead": "cam/overhead/depth"}
    stamp = time.monotonic_ns()
    for name in selected | excluded:
        publish(tmp_path, name, np.arange(7.0), stamp)
    with Streams(tmp_path, shm_dir=tmp_path) as source:
        launch = (source, ["right"], [CAMERA], depth)
        native = sensor_streams(*launch)
        for send in (send_workspace_streams, send_streams):
            host, worker = socket.socketpair()
            with host, worker:
                send(host, *launch)
                mapped, _ = receive_streams(worker, depth)
            with mapped:
                assert mapped.names() == native.names() == sorted(selected)
                for streams in (native, mapped):
                    assert streams.info("right/temperature").shm_name == ""
                    assert streams.latest("right/temperature").newest_t_ns == stamp
                    np.testing.assert_array_equal(streams.last("right/tau_ext", 10).data,
                                                  np.arange(7.0)[None])
                    for name in excluded:
                        assert not streams.has(name)
                        with pytest.raises(StreamNotFound):
                            streams.value(name)
        native.close()
        assert source.latest("left/q").newest_t_ns == stamp


def test_full_bimanual_sensor_set_and_descriptor_budget(tmp_path, monkeypatch):
    sides = ["left", "right"]
    names = sensor_names(sides)
    assert {"left/temperature", "right/temperature", "cam/wrist_left/ir_right",
            "cam/wrist_right/stereo"} <= names
    for name in names:
        publish(tmp_path, name, np.zeros(1), time.monotonic_ns())
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        send_streams(host, source, sides, [], {})
        mapped, _ = receive_streams(worker, {})
        with mapped:
            assert set(mapped.names()) == names
        monkeypatch.setattr("dfc_skill_server.shared._MAX_RINGS", len(names) - 1)
        with pytest.raises(ValueError, match="too many streams"):
            send_streams(host, source, sides, [], {})


def test_inspection_can_diagnose_missing_launch_views(tmp_path):
    publish(tmp_path, "right/q", np.zeros(7), time.monotonic_ns())
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        send_workspace_streams(host, source, ["right"], [CAMERA], DEPTH)
        mapped, _ = receive_streams(worker, {})
        with mapped:
            assert mapped.names() == ["right/q"]


@pytest.mark.parametrize("view", ["right/q", "cam/static/command", "cam/../left"])
def test_reject_non_sensor_views_even_if_requested(view):
    with pytest.raises(ValueError, match="camera selection"):
        sensor_names(["right"], [view])
    with pytest.raises(ValueError, match="camera selection"):
        sensor_names(["right"], depth={"alias": view})


def test_absent_optional_streams_and_stale_required_telemetry(tmp_path):
    publish(tmp_path, "right/q", np.zeros(7), time.monotonic_ns() - 1_000_000_000)
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        send_streams(host, source, ["right"], [], {})
        streams, depth = receive_streams(worker, {})
    with streams:
        assert depth is None
        r = rig()
        with pytest.raises(StaleObservation, match="stale"):
            r.observation(streams)
        obs = r.observation(streams, max_age_s=10)
        assert set(obs) == {"task", "observation.state"}


@pytest.mark.parametrize("missing", ["right/q", CAMERA, "cam/wrist_right/depth"])
def test_missing_required_stream_refuses_entire_handoff(tmp_path, missing):
    for name in {"right/q", CAMERA, "cam/wrist_right/depth"} - {missing}:
        publish(tmp_path, name, np.ones(7), time.monotonic_ns())
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        with pytest.raises(StreamNotFound, match=missing):
            send_streams(host, source, ["right"], [CAMERA], DEPTH)
        worker.setblocking(False)
        with pytest.raises(BlockingIOError):
            worker.recv(1)


def test_reject_segment_escape_or_inconsistent_manifest(tmp_path):
    publish(tmp_path, "right/q", np.ones(7), time.monotonic_ns())
    path = tmp_path / "right_q.json"
    info = json.loads(path.read_text())
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as source:
        path.write_text(json.dumps(dict(info, shm_name="../outside")))
        with pytest.raises(ValueError, match="invalid shared-memory"):
            send_streams(host, source, ["right"], [], {})
        path.write_text(json.dumps(dict(info, sample_shape=[8])))
        with pytest.raises(RingFormatError):
            send_streams(host, source, ["right"], [], {})


def test_reject_writable_descriptor(tmp_path):
    segment = publish(tmp_path, "right/q", np.ones(7), time.monotonic_ns())
    manifest = (tmp_path / "right_q.json").read_bytes()
    raw = b"[" + manifest + b"]"
    host, worker = socket.socketpair()
    with host, worker, segment.open("r+b") as f:
        socket.send_fds(host, [b"R"], [f.fileno()])
        host.sendall(len(raw).to_bytes(4, "big") + raw)
        with pytest.raises(ValueError, match="read-only"):
            receive_streams(worker, {})
