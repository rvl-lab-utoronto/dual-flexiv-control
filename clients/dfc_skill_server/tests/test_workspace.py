"""Synthetic file-backed rings and a separate, opt-in Docker Python test."""

import base64
import os
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest
from test_shared import publish

from dfc_policy_client import Streams
from dfc_skill_server import inspection_tools, tool_docs, workspace
from dfc_skill_server.shared import receive_streams, send_workspace_streams
from dual_flexiv_control import sandbox


def test_only_sensor_descriptors_for_this_launch(tmp_path):
    sensors = {"right/q", "right/dq", "right/gripper", "right/ft_sensor_raw",
               "right/wrench_tcp_raw", "right/wrench_world_raw", "right/tau_ext",
               "cam/static/left", "cam/static/right", "cam/static/depth",
               "cam/wrist_right/color", "cam/wrist_right/depth", "cam/wrist_right/ir_left",
               "cam/wrist_right/stereo", "cam/extra/left", "cam/extra/right"}
    excluded = {"left/q", "left/ft_sensor_raw", "cam/wrist_left/color", "cam/other/left",
                "right/command", "cam/static/command", "control/right", "policy/actions"}
    for name in sensors | excluded:
        publish(tmp_path, name, np.arange(6.0), time.monotonic_ns())
    host, worker = socket.socketpair()
    with host, worker, Streams(tmp_path, shm_dir=tmp_path) as streams:
        send_workspace_streams(host, streams, ["right"], ["cam/extra/left"])
        received, _ = receive_streams(worker, {})
    with received:
        assert set(received.names()) == sensors
        np.testing.assert_array_equal(received.value("right/ft_sensor_raw"), np.arange(6.0))
        assert not received.info("cam/static/left").shm_name
        assert not received._reader("right/gripper")._data.flags.writeable


def test_frame_limit_rejects_a_large_claim_before_reading_any_payload():
    host, worker = socket.socketpair()
    with host, worker:
        worker.sendall((workspace._MAX_FRAME + 1).to_bytes(4, "big"))
        with pytest.raises(ValueError, match="too large"):
            sandbox.receive(host, 0.5, max_frame=workspace._MAX_FRAME)


def test_inspection_tool_docs_match_executable_skills():
    from inspect import signature
    from dual_flexiv_control.tools import build_tools

    clients = build_tools(SimpleNamespace(sam3_url="", foundationstereo_url="",
                                          foundationstereo_fast_url="", timeout_s=2))

    def inputs(fn):
        return [(p.name, p.kind, p.default) for p in signature(fn).parameters.values()]

    topics = tool_docs.reference()
    for name in inspection_tools.NAMES:
        api = topics["tools." + name]
        proxy = getattr(inspection_tools.InspectionTools(None), name)
        assert inputs(proxy) == inputs(getattr(clients, name))
        assert api["signature"] == "tools." + name + str(signature(proxy))
        assert "source" not in api


def test_review_reference_requires_matching_digest_and_supports_docs_only(monkeypatch):
    image = "sha256:" + "1" * 64
    bundle = {"image_id": image, "topics": {"robot": {"members": ["robot.hold"]}}}
    monkeypatch.setattr(tool_docs, "_reference", lambda _: bundle)
    for invalid in (None, "latest", "sha256:" + "2" * 64):
        assert tool_docs.review_reference(invalid) == {}
    reference = tool_docs.review_reference(image)
    assert set(reference) == {"docs"}
    assert reference["docs"][""]["topics"] == ["robot"]
    assert reference["docs"]["robot"] == tool_docs.lookup(image, "robot")
    monkeypatch.setattr(tool_docs, "_reference", lambda _: pytest.fail("must not probe mutable tags"))
    assert tool_docs.review_reference("worker:latest") == {}


def test_source_index_is_cached_per_image_and_never_falls_back_to_local_source(monkeypatch):
    calls = []

    def offline(image, inputs, job, timeout_s):
        assert inputs == {} and job == "docs"
        calls.append(image)
        data = {"image_id": image, "topics": {"robot.hold": {"doc": "hold"}}}
        if image != "old":
            data["sources"] = {"robot.hold": {"source": image, "related": []}}
        return data

    monkeypatch.setattr(sandbox, "offline", offline)
    tool_docs._reference.cache_clear()
    try:
        assert not tool_docs.source_available("old")
        assert tool_docs.lookup("old", "robot.hold")["ok"]
        assert not tool_docs.lookup_source("old", "robot.hold")["ok"]
        for image in ("first", "second"):
            assert tool_docs.source_available(image)
            assert "source" not in tool_docs.lookup(image, "robot.hold")
            assert tool_docs.lookup_source(image, "robot.hold")["source"] == image
            for topic in ("../private.py", "/etc/passwd", "robot.kinematics.ik", "robot.hold.__globals__"):
                assert not tool_docs.lookup_source(image, topic)["ok"]
        assert calls == ["old", "first", "second"]
    finally:
        tool_docs._reference.cache_clear()


@pytest.mark.parametrize("change", [
    {"name": "action"}, {"type": "target"}, {"height": -1}, {"width": 2000},
    {"image": b"short"}, {"url": "http://other"}, {"prompt": "a" * 1025},
])
def test_inspection_rejects_invalid_calls_before_dispatch(change):
    request = dict(type="perception", name="sam3", image=b"rgb", height=1, width=1,
                   prompt="block", threshold=0.3)
    with pytest.raises(ValueError):
        inspection_tools._infer(None, {**request, **change})


@pytest.mark.parametrize("reply", [
    None, {}, {"output": 1}, {"output": "x" * (workspace._MAX_OUTPUT + 1)},
    {"output": "", "error": ["bad"]}, {"output": "", "error": "x" * (workspace._MAX_ERROR + 1)},
    {"output": "", "image": b"x"}, {"output": "", "image": "not binary"},
    {"output": "", "image": b"\xff\xd8\xff" + b"x" * workspace._MAX_JPEG + b"\xff\xd9"},
    {"output": "", "type": "target", "row": []},
], ids=["null", "empty", "type", "output-size", "error-type", "error-size", "jpeg",
        "jpeg-type", "jpeg-size", "action"])
def test_untrusted_replies_must_be_bounded_results(reply):
    with pytest.raises(ValueError):
        workspace._result(reply)


def test_large_output_and_images_are_bounded():
    log = workspace._Output()
    log.write("x" * 65_535)
    assert log.getvalue() == "x" * 65_535
    for _ in range(30):
        log.write("x" * 5000)
    assert len(log.getvalue()) == workspace._MAX_OUTPUT
    assert log.getvalue().endswith("[output truncated]")
    rgb = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
    image = workspace._result({"output": "", "image": workspace._jpeg(rgb)})["image"]
    assert len(image) <= 384 * 1024
    assert base64.b64decode(image, validate=True).startswith(b"\xff\xd8")


def test_lazy_pinned_worker_reuse_failure_and_close(monkeypatch, tmp_path):
    workers = []
    files = {"skills/test.py": b"# pinned", "workspace.json": b"{}"}
    parameters = {"side": "right"}
    skills = SimpleNamespace(image="pinned-image", inputs=lambda: files, digest=lambda: "pinned")
    rig = SimpleNamespace(skills=skills, sides=["right"], cameras=[], parameters=parameters)
    publish(tmp_path, "right/q", np.zeros(7), time.monotonic_ns())

    class FakeWorker:
        def __init__(self, image, inputs, job, timeout_s, stopped):
            assert (image, inputs, job) == ("pinned-image", files, "workspace")
            assert 0 < timeout_s <= 20 and not stopped()
            self.sock, self.other = socket.socketpair()
            self.streams = None
            workers.append(self)

        def receive(self, timeout, *, max_frame):
            assert max_frame <= workspace._MAX_FRAME
            message = sandbox.receive(self.other, timeout=1)
            if self.streams is None:
                assert 0 < timeout <= 20
                assert message == {"digest": "pinned", "parameters": parameters,
                                   "rate_hz": 100.0, "sides": ["right"], "cameras": [],
                                   "instruction": "", "home": {}, "depth": {}}
                self.streams, _ = receive_streams(self.other, {})
                return {"type": "ready", "read_api": 1}
            assert 100 < timeout <= 120
            if message["code"] == "stall":
                raise TimeoutError("slow response")
            if message["code"] == "malformed":
                return {"type": "target"}
            return {"output": message["code"]}

        def close(self):
            self.sock.close()
            self.other.close()
            if self.streams is not None:
                self.streams.close()

    monkeypatch.setattr(workspace, "Worker", FakeWorker)
    with Streams(tmp_path, shm_dir=tmp_path) as streams:
        tool = workspace.Workspace(rig, SimpleNamespace(streams=streams), lambda: False)
        assert "error" in tool.python("x" * (workspace._MAX_CODE + 1))
        assert "error" in tool.python("\ud800")
        assert "error" in tool.python("é" * workspace._MAX_CODE)
        assert "error" in tool.python(None)
        assert not workers
        assert tool.python("one") == {"output": "one"}
        assert tool.python("two") == {"output": "two"}
        assert len(workers) == 1
        assert "TimeoutError" in tool.python("stall")["error"]
        assert workers[-1].sock.fileno() == -1
        assert "error" in tool.python("malformed")
        assert len(workers) == 2 and workers[-1].sock.fileno() == -1
        assert tool.python("again") == {"output": "again"}
        tool.close()
        tool.close()
        assert workers[-1].sock.fileno() == -1
        assert "error" in tool.python("closed")
        assert len(workers) == 3


@pytest.mark.skipif(not os.getenv("DFC_TEST_WORKER_IMAGE"), reason="requires a local Docker worker")
def test_workspace_docker_persistent_python_and_source(tmp_path):
    from dual_flexiv_control.policy.code import SkillLibrary
    from dual_flexiv_control.tools import build_tools

    source = b"def inspect_block(robot):\n    'A test skill.'\n    return 1\n"
    (tmp_path / "inspect.py").write_bytes(source)
    snapshot = SimpleNamespace(image=os.environ["DFC_TEST_WORKER_IMAGE"],
                               inputs=lambda: {"skills/inspect.py": source},
                               digest=SkillLibrary(tmp_path).digest)
    publish(tmp_path, "right/q", np.zeros(7), time.monotonic_ns())
    publish(tmp_path, "cam/static/left", np.full((16, 16, 3), 42, np.uint8), time.monotonic_ns())
    publish(tmp_path, "cam/wrist_right/depth", np.full((4, 4), 0.75, np.float32), time.monotonic_ns())
    episode = SimpleNamespace(streams=Streams(tmp_path, shm_dir=tmp_path))

    tools = build_tools(SimpleNamespace(sam3_url="", foundationstereo_url="",
                                       foundationstereo_fast_url="", timeout_s=2))

    def segment(arrays, prompt, threshold):
        assert prompt == "block" and threshold == 0.25
        return {"boxes": np.zeros((1, 4)), "masks": arrays["image"][None, ..., 0] > 0,
                "scores": np.array([0.8])}

    tools.sam3._endpoint.infer = segment
    tools.molmo._endpoint.infer = lambda arrays, prompt: {"text": "Yes."}
    tools.curobo._endpoint.infer = lambda arrays, **kw: {"valid": np.ones(len(arrays["q"]), bool)}
    tools.cutamp._endpoint.infer = lambda arrays, **kw: {"satisfying": 0}
    tools.foundationstereo._endpoint.infer = lambda arrays: {
        "disparity": np.full(arrays["left"].shape[:2], 4.0)}
    tools.foundationstereo_fast._endpoint.infer = lambda arrays: {
        "disparity": np.full(arrays["left"].shape[:2], 2.0)}
    rig = SimpleNamespace(skills=snapshot, sides=["right"], cameras=["cam/static/left"],
                          parameters={"rows": 3}, tools=tools)
    publish(tmp_path, "right/ft_sensor_raw", np.arange(6.0), time.monotonic_ns())
    tool = workspace.Workspace(rig, episode, lambda: False)
    try:
        first = tool.python("""
import inspect
from pathlib import Path
from importlib.util import find_spec
assert not list(Path('/opt/dfc/dual_flexiv_control/tools/_reference').iterdir())
assert not list(Path('/opt/dfc').rglob('_api_sources.json'))
assert find_spec('dual_flexiv_control.tools.planning') is not None
assert find_spec('flexivrdk') is None
assert not [p for p in Path('/opt/dfc').rglob('*.py') if p.stat().st_size]
assert inspect.getsource(skills.inspect_block) in Path('/inputs/skills/inspect.py').read_text()
assert 'episode' not in globals()
assert robot.sensors is streams and robot.parameters is parameters and robot.tools is tools
assert robot.kinematics.fk("right", np.zeros(7)).shape == (4, 4)
assert robot.planning is not None
assert not any(hasattr(robot, key) for key in ("action", "hold", "agent", "set_grip_force", "arm"))
assert not streams._reader('right/q')._data.flags.writeable
assert streams.image('cam/wrist_right/depth')[0,0] == 0.75
force = streams.last('right/ft_sensor_raw', 10).data
print(force.shape)
show(streams.image('cam/static/left'))
""")
        assert "error" not in first, first.get("error")
        assert first["output"] == "(1, 6)\n"
        assert base64.b64decode(first["image"], validate=True).startswith(b"\xff\xd8")
        assert tool.python("""
rgb = np.ones((720,1280,3), np.uint8)
seg = tools.sam3(rgb, "block", threshold=0.25)
assert tools.molmo.query_yes_no("Visible?", rgb)
assert tools.curobo.validate_joint_trajectory_robot("right", np.zeros((3,7)), obstacles=[]).all()
box = dict(pose=np.eye(4), size=[.1]*3)
assert not tools.cutamp.plan("right", np.zeros(7), [box], [box], {0:0})["satisfying"]
assert seg.masks.all() and seg.boxes.shape == (1,4) and np.isclose(seg.scores[0], 0.8)
fast = tools.foundationstereo_fast(rgb, rgb, focal_length_px=100, baseline_m=0.01)
assert fast.valid[0,2] and fast.depth_m[0,2] == 0.5
assert tools.foundationstereo(rgb, rgb).depth_m is None
""") == {"output": ""}
        assert "provide both" in tool.python("tools.foundationstereo(rgb, rgb, baseline_m=1)")["error"]
        assert tool.python("int(fast.disparity[0,2])") == {"output": "2\n"}
        bad = tool.python("print('before'); raise ValueError('expected')")
        assert "ValueError: expected" in bad["error"] and bad["output"] == "before\n"
        assert tool.python("int(np.sum(force)) + parameters['rows']") == {"output": "18\n"}
    finally:
        tool.close()
        episode.streams.close()
