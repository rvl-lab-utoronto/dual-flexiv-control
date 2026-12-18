"""Streams a policy asks for: config, the stereo depth producer, lifetime."""

import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.cameras import camera_streams_to_specs
from dual_flexiv_control.cameras import publishes_stereo_calibration
from dual_flexiv_control.cameras import stereo_calibration_spec
from dual_flexiv_control.configs import PolicyStreamCfg
from dual_flexiv_control.interfaces.realsense import FakeRealSenseSource
from dual_flexiv_control.interfaces.realsense import RealSenseInterface
from dual_flexiv_control.interfaces.stereo_depth import StereoDepthInterface
from dual_flexiv_control.policy_streams import PolicyStreamError
from dual_flexiv_control.policy_streams import PolicyStreamReader
from dual_flexiv_control.policy_streams import build_policy_stream_nodes
from dual_flexiv_control.policy_streams import policy_stream_names
from dual_flexiv_control.session import compose_config
from dual_flexiv_control.streams import StreamReader
from dual_flexiv_control.streams import StreamRegistry
from dual_flexiv_control.streams import StreamSpec
from dual_flexiv_control.streams import StreamWriter
from dual_flexiv_control.system import build_nodes
from dual_flexiv_control.tools.transport import ToolUnavailable

WOODEN = ["rig=right_wrist", "policy=wooden_jenga", "task=wooden_jenga"]


def _compose(*extra, sim=True, phase="eval"):
    return compose_config(
        [*WOODEN, f"runtime.sim={'true' if sim else 'false'}", f"runtime.phase={phase}", *extra]
    )


# -- config ---------------------------------------------------------------------


def test_wooden_jenga_asks_for_static_and_wrist_depth():
    cfg = _compose()
    assert policy_stream_names(cfg.policy) == {
        "static_depth": "cam/static/depth_fs",
        "wrist_depth": "cam/wrist_right/depth_fs",
    }
    assert {r.model for r in cfg.policy.streams.values()} == {"foundationstereo_fast"}
    nodes = build_policy_stream_nodes(cfg, "run")
    assert [node.name for node in nodes] == ["stream:static_depth", "stream:wrist_depth"]
    static, wrist = (node.declare_streams()[0] for node in nodes)
    assert (static.dtype, static.sample_shape) == ("float32", (720, 1280))
    assert (wrist.dtype, wrist.sample_shape) == ("float32", (480, 640))


def test_other_policies_ask_for_no_streams():
    for policy in ("openpi", "stream"):
        cfg = compose_config(["rig=right_wrist", f"policy={policy}", "runtime.phase=eval"])
        assert cfg.policy.streams == {}
        assert build_policy_stream_nodes(cfg, "run") == []


def test_requested_streams_run_only_in_eval():
    # The calibrated rig can also publish cam/static/depth during collection.
    # Identify the legacy requests by their output rings, not the process label
    # shared by the rig and policy static-depth producers.
    def requested(cfg):
        streams = set(policy_stream_names(cfg.policy).values())
        return [node.stream_name for node in build_nodes(cfg, "run")
                if node.name.startswith("stream:") and node.stream_name in streams]

    assert requested(_compose()) == ["cam/static/depth_fs", "cam/wrist_right/depth_fs"]
    assert requested(_compose(phase="collection")) == []


def test_wooden_jenga_is_a_streaming_policy_pointed_at_the_local_fast_stereo_server():
    cfg = _compose(sim=False)
    assert cfg.policy.kind == "stream"
    assert {r.url for r in cfg.policy.streams.values()} == {"http://127.0.0.1:28093"}
    assert len(build_policy_stream_nodes(cfg, "run")) == 2


@pytest.mark.parametrize(
    ("overrides", "sim", "message"),
    [
        (("policy.streams.static_depth.url=''",), False, "url is empty"),
        (("policy.streams.static_depth.camera=overhead",), True, "no camera 'overhead'"),
        (("policy.streams.static_depth.right=depth",), True, "does not publish the 'depth' view"),
        (("policy.streams.static_depth.view=left",), True, "not a free stream name"),
        (("policy.streams.static_depth.focal_length_px=0",
          "policy.streams.static_depth.baseline_m=0"), True, "set focal_length_px and baseline_m"),
        (("policy.streams.wrist_depth.camera=static",
          "policy.streams.wrist_depth.left=left",
          "policy.streams.wrist_depth.right=right",
          "policy.streams.wrist_depth.focal_length_px=900",
          "policy.streams.wrist_depth.baseline_m=0.12"), True, "already published"),
    ],
)
def test_a_request_the_rig_cannot_serve_is_refused(overrides, sim, message):
    with pytest.raises(ValueError, match=message):
        build_policy_stream_nodes(_compose(*overrides, sim=sim), "run")


def test_wrist_depth_needs_the_infrared_pair_on_the_rig():
    # A wrist RealSense set to colour + depth (bimanual's right wrist gives the IR pair).
    cfg = compose_config(["rig=bimanual", "policy=wooden_jenga", "runtime.sim=true",
                          "runtime.phase=eval", "cameras.wrist_right.views=[color,depth]"])
    with pytest.raises(ValueError, match="does not publish the 'ir_left' view"):
        build_policy_stream_nodes(cfg, "run")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "pointcloud"}, {"model": "raft"}, {"right": "left"}, {"rate_hz": 0.0},
        {"focal_length_px": 900.0}, {"baseline_m": -0.1, "focal_length_px": 900.0},
    ],
)
def test_stream_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        PolicyStreamCfg(camera="static", **kwargs)


# -- RealSense infrared pair ------------------------------------------------------


def test_realsense_infrared_pair_and_calibration_streams():
    cam = _compose().cameras["wrist_right"]
    assert publishes_stereo_calibration(cam)
    specs = {spec.name: spec for spec in camera_streams_to_specs("wrist_right", cam)}
    ir = specs["cam/wrist_right/ir_left"]
    assert (ir.dtype, ir.sample_shape) == ("uint8", (480, 640))
    source = FakeRealSenseSource(cam)
    source.open()
    frames = source.read()
    assert frames["ir_left"].shape == frames["ir_right"].shape == (480, 640)
    assert frames["ir_left"].dtype == np.uint8
    focal, baseline = source.stereo_calibration()
    assert focal > 0 and baseline > 0

    cfg = _compose()
    node = RealSenseInterface("wrist_right", cam, cfg.runtime, "run")
    declared = [spec.name for spec in node.declare_streams()]
    assert declared[-1] == stereo_calibration_spec("wrist_right", cam).name == "cam/wrist_right/stereo"
    node.open_source()
    sample = node.poll()
    assert set(sample) == set(declared)
    np.testing.assert_allclose(sample["cam/wrist_right/stereo"], [focal, baseline])


def test_a_colour_only_realsense_publishes_no_calibration():
    from dataclasses import replace

    # Neither wrist on bimanual is colour-only any more (both feed FS-Fast), so make one.
    cam = replace(compose_config(["rig=bimanual"]).cameras["wrist_left"], views=["color", "depth"])
    assert not publishes_stereo_calibration(cam)
    assert FakeRealSenseSource(cam).stereo_calibration() is None


# -- the producer -----------------------------------------------------------------


class _Camera:
    """A stand-in camera producer writing a stereo pair into a registry."""

    def __init__(self, tmp_path, cam, views, calibration=None):
        self.run_id = f"t{uuid.uuid4().hex[:8]}"
        self.runtime_dir = str(tmp_path)
        self.registry = StreamRegistry(self.runtime_dir, self.run_id)
        self.cam = cam
        self.writers = {}
        shape = (cam.height, cam.width) if views[0].startswith("ir") else (cam.height, cam.width, 3)
        for view in views:
            spec = StreamSpec(
                name=f"cam/c/{view}", dim=int(np.prod(shape)), capacity=4, dtype="uint8",
                rate_hz=30, sample_shape=shape,
            )
            self.writers[view] = StreamWriter.create(spec, self.run_id, self.registry)
        if calibration is not None:
            spec = StreamSpec(name="cam/c/stereo", dim=2, capacity=4, dtype="float64")
            self.writers["stereo"] = StreamWriter.create(spec, self.run_id, self.registry)
            self.writers["stereo"].write(np.asarray(calibration, dtype=np.float64))
        self.shape = shape

    def frame(self, value: int) -> int:
        t_ns = time.monotonic_ns()
        for view, writer in self.writers.items():
            if view != "stereo":
                writer.write(np.full(int(np.prod(self.shape)), value, dtype=np.uint8), t_ns)
        return t_ns

    def close(self):
        for writer in self.writers.values():
            writer.close()
            writer.unlink()


def _depth_node(camera, request, stereo):
    runtime = SimpleNamespace(runtime_dir=camera.runtime_dir, sim=False)
    node = StereoDepthInterface("depth", request, camera.cam, runtime, camera.run_id)
    node._make_stereo = lambda: stereo
    return node


def _run(node):
    stop = threading.Event()
    thread = threading.Thread(target=node.run, args=(stop,), daemon=True)
    thread.start()
    return stop, thread


def _wait_sample(registry, name, after_count=0, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        entry = registry.get(name)
        if entry is not None:
            reader = StreamReader.attach(entry)
            try:
                if reader.write_count > after_count:
                    return reader.latest(), entry, reader.write_count
            finally:
                reader.close()
        time.sleep(0.02)
    raise AssertionError(f"no new sample on {name}")


def test_depth_stream_carries_the_source_frame_time_and_calibration(tmp_path):
    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, cam, ("left", "right"))
    calls = []

    def stereo(left, right, *, focal_length_px, baseline_m):
        calls.append((left.shape, right.shape, focal_length_px, baseline_m))
        depth = np.full(left.shape[:2], float(left[0, 0, 0]) / 10.0, dtype=np.float32)
        depth[0, 0] = np.nan
        return SimpleNamespace(depth_m=depth)

    request = PolicyStreamCfg(camera="c", rate_hz=200.0, focal_length_px=500.0, baseline_m=0.1)
    node = _depth_node(camera, request, stereo)
    stop, thread = _run(node)
    try:
        t_first = camera.frame(20)
        sample, entry, count = _wait_sample(camera.registry, "cam/c/depth_fs")
        assert (entry.dtype, tuple(entry.sample_shape)) == ("float32", (6, 8))
        depth = sample.newest.reshape(6, 8)
        assert np.isnan(depth[0, 0]) and depth[1, 1] == pytest.approx(2.0)
        assert sample.newest_t_ns == t_first  # the frame's time, not the model's
        assert calls[-1] == ((6, 8, 3), (6, 8, 3), 500.0, 0.1)

        # No new camera frame, no new depth frame.
        time.sleep(0.1)
        assert len(calls) == 1
        t_second = camera.frame(30)
        sample, _, _ = _wait_sample(camera.registry, "cam/c/depth_fs", after_count=count)
        assert sample.newest_t_ns == t_second
        assert sample.newest.reshape(6, 8)[1, 1] == pytest.approx(3.0)
    finally:
        stop.set()
        thread.join(timeout=5.0)
        camera.close()
    assert not thread.is_alive()
    assert camera.registry.get("cam/c/depth_fs") is None  # gone with its producer


def test_depth_from_a_calibration_file_reads_its_numbers_and_keeps_the_range(tmp_path):
    """The rig's static depth: focal length and baseline from the calibration file
    when the producer starts (no copy of them anywhere else), depth outside
    ``min_depth_m``/``max_depth_m`` published as NaN."""
    import json

    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, cam, ("left", "right"))
    (tmp_path / "calibrations").mkdir()
    (tmp_path / "calibrations" / "stereo.json").write_text(json.dumps({
        "K": [[989.5, 0, 4], [0, 989.5, 3], [0, 0, 1]], "baseline_m": 0.12,
        "image_size": [8, 6]}))
    calls = []

    def stereo(left, right, *, focal_length_px, baseline_m):
        calls.append((focal_length_px, baseline_m))
        depth = np.full(left.shape[:2], 1.0, dtype=np.float32)
        depth[0, :2] = (0.1, 5.0)  # too near, too far
        return SimpleNamespace(depth_m=depth)

    request = PolicyStreamCfg(camera="c", view="depth", rate_hz=200.0,
                              calibration_file="calibrations/stereo.json",
                              min_depth_m=0.15, max_depth_m=3.0)
    node = _depth_node(camera, request, stereo)
    stop, thread = _run(node)
    try:
        camera.frame(1)
        sample, _, _ = _wait_sample(camera.registry, "cam/c/depth")
        depth = sample.newest.reshape(6, 8)
        assert np.isnan(depth[0, 0]) and np.isnan(depth[0, 1]) and depth[1, 1] == 1.0
        assert calls[-1] == (989.5, 0.12)
    finally:
        stop.set()
        thread.join(timeout=5.0)
        camera.close()


def test_the_rig_says_how_each_cameras_depth_is_made(tmp_path):
    import json

    from dual_flexiv_control.policy_streams import depth_request
    from dual_flexiv_control.policy_streams import idle_depth_rates
    from dual_flexiv_control.policy_streams import run_depth_rates

    cfg = compose_config(["rig=bimanual", "runtime.sim=false", f"runtime.runtime_dir={tmp_path}"])
    assert sorted(cfg.depth) == ["static", "wrist_left", "wrist_right"]
    assert idle_depth_rates(cfg) == {"static": 2.0, "wrist_left": 2.0, "wrist_right": 2.0}
    assert run_depth_rates(cfg) == {"static": 2.0}  # only the scene depth runs through runs
    wrist = depth_request(cfg, "wrist_right", 10.0)
    assert (wrist.left, wrist.right, wrist.view, wrist.rate_hz) == ("ir_left", "ir_right",
                                                                     "depth", 10.0)
    assert wrist.focal_length_px == 0 and not wrist.calibration_file  # the camera's own
    with pytest.raises(ValueError, match="static_stereo.json"):
        depth_request(cfg, "static")  # no calibration file in this runtime
    (tmp_path / "calibrations").mkdir()
    (tmp_path / "calibrations" / "static_stereo.json").write_text(json.dumps({
        "K": [[989.6, 0, 640], [0, 989.6, 360], [0, 0, 1]], "baseline_m": 0.12,
        "image_size": [1280, 720]}))
    static = depth_request(cfg, "static")
    assert static.calibration_file == str(tmp_path / "calibrations" / "static_stereo.json")
    assert (static.min_depth_m, static.max_depth_m) == (0.15, 3.0)
    cfg.cameras["static"].width = 640
    with pytest.raises(ValueError, match="calibrated for 1280x720"):
        depth_request(cfg, "static")
    with pytest.raises(ValueError, match="no depth for camera 'overhead'"):
        depth_request(cfg, "overhead")
    cfg.depth["wrist_right"].url = ""
    with pytest.raises(ValueError, match="url is empty"):
        depth_request(cfg, "wrist_right")
    cfg.cameras["wrist_left"].views = ["color", "depth", "ir_left", "ir_right"]
    with pytest.raises(ValueError, match="publishes its own depth"):
        depth_request(cfg, "wrist_left")


def test_infrared_pair_uses_the_cameras_own_calibration(tmp_path):
    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, cam, ("ir_left", "ir_right"), calibration=(380.0, 0.05))
    calls = []

    def stereo(left, right, *, focal_length_px, baseline_m):
        calls.append((left.shape, focal_length_px, baseline_m))
        return SimpleNamespace(depth_m=np.ones(left.shape[:2], dtype=np.float32))

    request = PolicyStreamCfg(camera="c", left="ir_left", right="ir_right", rate_hz=200.0)
    node = _depth_node(camera, request, stereo)
    stop, thread = _run(node)
    try:
        camera.frame(7)
        _wait_sample(camera.registry, "cam/c/depth_fs")
        assert calls == [((6, 8, 3), 380.0, 0.05)]  # grey repeated to RGB
    finally:
        stop.set()
        thread.join(timeout=5.0)
        camera.close()


def test_a_failing_model_server_does_not_end_the_stream(tmp_path):
    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, cam, ("left", "right"))
    down = [True]

    def stereo(left, right, *, focal_length_px, baseline_m):
        if down[0]:
            raise ToolUnavailable("connection refused")
        return SimpleNamespace(depth_m=np.ones(left.shape[:2], dtype=np.float32))

    request = PolicyStreamCfg(camera="c", rate_hz=200.0, focal_length_px=500.0, baseline_m=0.1)
    node = _depth_node(camera, request, stereo)
    stop, thread = _run(node)
    try:
        camera.frame(1)
        time.sleep(0.2)
        assert thread.is_alive()
        entry = camera.registry.get("cam/c/depth_fs")
        reader = StreamReader.attach(entry)
        assert reader.write_count == 0
        reader.close()
        down[0] = False
        camera.frame(2)
        _wait_sample(camera.registry, "cam/c/depth_fs")
    finally:
        stop.set()
        thread.join(timeout=5.0)
        camera.close()


def test_mismatched_pair_is_refused(tmp_path):
    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, SimpleNamespace(height=4, width=8, fps=30.0), ("left", "right"))
    camera.cam = cam  # the depth stream is declared at the configured size
    request = PolicyStreamCfg(camera="c", focal_length_px=500.0, baseline_m=0.1)
    node = _depth_node(camera, request, None)
    try:
        with pytest.raises(ValueError, match="stereo pair must be uint8 images of 6x8"):
            node.run(threading.Event())
    finally:
        camera.close()


# -- reading a requested stream -----------------------------------------------------


def test_policy_stream_reader_reads_fresh_and_refuses_stale(tmp_path):
    run_id = f"t{uuid.uuid4().hex[:8]}"
    registry = StreamRegistry(tmp_path, run_id)
    reader = PolicyStreamReader(str(tmp_path), run_id, {"static_depth": "cam/static/depth_fs"})
    assert reader.keys == ("static_depth",)
    assert reader.age_s("static_depth") is None
    with pytest.raises(PolicyStreamError, match="has not published"):
        reader.read("static_depth")
    with pytest.raises(PolicyStreamError, match="was not requested"):
        reader.read("wrist_depth")

    spec = StreamSpec(name="cam/static/depth_fs", dim=6, capacity=4, dtype="float32",
                      sample_shape=(2, 3))
    writer = StreamWriter.create(spec, run_id, registry)
    try:
        assert reader.age_s("static_depth") is None  # published, no sample yet
        writer.write(np.arange(6, dtype=np.float32), time.monotonic_ns())
        depth = reader.read("static_depth")
        assert depth.shape == (2, 3) and depth[1, 2] == 5.0
        assert 0 <= reader.age_s("static_depth") < 1.0
        writer.write(np.zeros(6, dtype=np.float32), time.monotonic_ns() - int(5e9))
        with pytest.raises(PolicyStreamError, match="stale"):
            reader.read("static_depth", max_age_s=1.0)
        writer.write(np.ones(6, dtype=np.float32), time.monotonic_ns())
        assert reader.read("static_depth")[0, 0] == 1.0  # attaches again
    finally:
        reader.close()
        writer.close()
        writer.unlink()


def test_depth_streams_follow_viewing_and_each_runs_policy(tmp_path):
    from dual_flexiv_control.session_socket import SessionClient

    runtime_dir = tmp_path / "runtime"
    overrides = [
        "rig=right_wrist", "runtime.sim=true", f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={tmp_path / 'datasets'}", f"skill.root={tmp_path / 'skills'}",
        "runtime.save_grace_s=60",
        "arms.right.rate_hz=200", "arms.right.control_attach_timeout_s=5",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
        "task.eval.num_timesteps=90",  # 6 s at 15 Hz
        "policy.stream.ready_timeout_s=30",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        daemon = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", "--detached",
             "--on-orphan=shutdown", *overrides],
            stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
        )
    owner = None
    depth = ("cam/static/depth_fs", "cam/wrist_right/depth_fs")

    def tail() -> str:
        return log_path.read_text()[-5000:]

    def start(policy: str, task: str) -> dict:
        deadline = time.monotonic() + 90.0
        while True:  # the arm and cameras may still be starting or winding down
            reply = owner.request(
                {"cmd": "start", "phase": "eval", "task": task, "policy": policy},
                timeout_s=30.0,
            )
            if reply["state"]["state"] == "eval":
                return reply["state"]
            assert time.monotonic() < deadline, (reply, tail())
            time.sleep(1.0)

    def wait_ended(run_seq: int) -> dict:
        state = owner.wait_state(
            lambda s: s.get("state") == "viewing"
            and (s.get("last_outcome") or {}).get("run_seq") == run_seq,
            120.0,
        )
        assert state is not None, tail()
        return state

    try:
        deadline = time.monotonic() + 90.0
        while True:
            assert daemon.poll() is None, tail()
            owner = SessionClient(runtime_dir, owner=True, ping_period_s=0.5)
            if owner.connect():
                break
            assert time.monotonic() < deadline, tail()
            time.sleep(0.2)
        viewing = owner.wait_state(lambda s: s.get("state") == "viewing", 90.0)
        assert viewing, tail()
        registry = StreamRegistry(runtime_dir, viewing["run_id"])

        static_fs, wrist_fs = depth
        wrist = "cam/wrist_right/depth"  # the rig's own (`depth.wrist_right`)

        def wrist_depth_flows() -> None:
            sample, entry, _ = _wait_sample(registry, wrist, timeout_s=60.0)
            assert entry.dtype == "float32" and tuple(entry.sample_shape) == (48, 64)

        # Viewing: the rig's own streams, the infrared pair among them, and the
        # rig's wrist depth. The static camera has no calibration file in this
        # runtime, so the rig makes no static depth.
        registry.wait_for(["cam/wrist_right/ir_left", "cam/wrist_right/stereo",
                           "cam/static/left", "right/q"], timeout_s=60.0)
        assert viewing["policy_streams"] == []
        assert viewing["depth_streams"] == [wrist]
        wrist_depth_flows()
        assert "cam/static/depth" not in registry.discover()
        assert static_fs not in registry.discover()

        # A run whose policy reads no depth: the wrist depth (not a `during_runs`
        # one) is gone for as long as it runs, and back afterwards.
        state = start("stream", "default")
        assert state["policy_streams"] == [] and state["depth_streams"] == []
        assert not ({*depth, wrist} & set(registry.discover()))
        owner.request({"cmd": "stop"}, timeout_s=30.0)  # no program connects; end it
        state = wait_ended(state["run_seq"])
        assert state["depth_streams"] == [wrist]
        wrist_depth_flows()

        # Wooden Jenga starts its own two producers; they flow while it runs.
        state = start("wooden_jenga", "wooden_jenga")
        assert state["policy_streams"] == list(depth), tail()
        for name in depth:
            sample, entry, _ = _wait_sample(registry, name, timeout_s=30.0)
            assert entry.dtype == "float32" and tuple(entry.sample_shape) == (48, 64)
            assert np.all(sample.newest == 1.0)  # the sim stand-in for the model
        # No program is attached to this streaming policy: stop the run.
        owner.request({"cmd": "stop"}, timeout_s=30.0)
        state = wait_ended(state["run_seq"])

        # When it ends its producers are gone and the rig's wrist depth is back.
        assert state["policy_streams"] == [] and state["depth_streams"] == [wrist]
        wrist_depth_flows()
        found = set(registry.discover())
        assert not set(depth) & found
        assert {"cam/wrist_right/ir_left", "cam/static/left", "right/q"} <= found
    finally:
        if owner is not None:
            owner.close()
        daemon.terminate()
        try:
            daemon.wait(timeout=60)
        except subprocess.TimeoutExpired:
            daemon.kill()


def test_depth_stream_follows_a_restarted_camera(tmp_path, monkeypatch):
    from dual_flexiv_control.interfaces import stereo_depth

    monkeypatch.setattr(stereo_depth, "REATTACH_AFTER_S", 0.1)
    cam = SimpleNamespace(height=6, width=8, fps=30.0)
    camera = _Camera(tmp_path, cam, ("left", "right"))

    def stereo(left, right, *, focal_length_px, baseline_m):
        return SimpleNamespace(depth_m=np.full(left.shape[:2], float(left[0, 0, 0]), dtype=np.float32))

    request = PolicyStreamCfg(camera="c", rate_hz=200.0, focal_length_px=500.0, baseline_m=0.1)
    stop, thread = _run(_depth_node(camera, request, stereo))
    try:
        camera.frame(20)
        _, _, count = _wait_sample(camera.registry, "cam/c/depth_fs")
        # The camera process dies and comes back: same names, new streams.
        old = dict(camera.writers)
        shape = (cam.height, cam.width, 3)
        for view in ("left", "right"):
            old[view].close()
            old[view].unlink()
            spec = StreamSpec(name=f"cam/c/{view}", dim=int(np.prod(shape)), capacity=4,
                              dtype="uint8", rate_hz=30, sample_shape=shape)
            camera.writers[view] = StreamWriter.create(spec, camera.run_id, camera.registry)
        deadline = time.monotonic() + 10.0
        seen = None
        while time.monotonic() < deadline and seen != 70.0:
            camera.frame(70)
            time.sleep(0.05)
            entry = camera.registry.get("cam/c/depth_fs")
            reader = StreamReader.attach(entry)
            try:
                if reader.write_count > count:
                    seen = float(reader.latest().newest[0])
            finally:
                reader.close()
        assert seen == 70.0
    finally:
        stop.set()
        thread.join(timeout=5.0)
        camera.close()
