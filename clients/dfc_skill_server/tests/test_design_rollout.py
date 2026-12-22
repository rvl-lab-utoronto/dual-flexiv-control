"""A real local agent socket and Docker workers on file-backed synthetic sensors."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

import numpy as np
import pytest
from test_decisions import Episode
from test_isolated import SKILL, episode  # noqa: F401 - synthetic ring fixture

from dfc_policy_client import Session
from dfc_skill_server.catalog import Catalog, Entry
from dfc_skill_server.decisions import AgentChannel
from dfc_skill_server.designs import DesignStore
from dfc_skill_server.execute import run_episode
from dfc_skill_server.isolated import program_rig
from dfc_skill_server.rig import Rig
from dfc_skill_server.rollout import Skill
from dfc_skill_server.shared import _DepthView
from dual_flexiv_control.policy.code import SkillLibrary

IMAGE = os.getenv("DFC_TEST_WORKER_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="requires a local Docker worker")

SCAN = """
def run(robot):
    robot.results["depth"] = robot.stream("wrist_depth")[0, 0]
    yield from robot.hold(0.01)
    yield from robot.handoff("sample again")
    robot.results["scan"] = {"status": "ok", "force": robot.grip_force("right")}
    yield from robot.hold(0.01)
"""
QUICK_SCAN = """
def run(robot):
    robot.results["pixel"] = robot.camera("static_left")[0, 0, 0]
    yield from robot.hold(0.01)
"""
JUMP = """
def run(robot):
    yield robot.action({"right": np.ones(7)})
"""


@contextmanager
def launch(tmp_path, streams, launch_id, *, preload=True, calibration=None):
    ep = Episode()
    ep.info = {"agent_exit": True}
    ep.streams, ep.sides = streams, ["right"]
    library = SkillLibrary(load=False)
    if preload:
        library.add_source(SKILL, "inspect.py")
        entry = Catalog.build(library).get("inspect_block")
        options = {entry.name: Skill(entry, *entry.resolve({}, {}))}
    else:
        # Only the profile describes the synthetic sensors. It cannot be selected.
        entry = Entry("jenga_reset", "", "", task="jenga_reset", sides=["right"],
                      cameras=["static/left", "wrist_right/depth"])
        options = {}
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=library, workspace_file=None)
    if calibration:
        rig.parameters = {**calibration, "block_size_m": [.15, .05, .03]}
    programs = (program_rig(rig, IMAGE, calibration), "bimanual", entry)
    designs = DesignStore(tmp_path / "designs", {"profile": entry.name}, set(options))
    depth = _DepthView(streams, entry.stream_names)
    with TemporaryDirectory() as root, ThreadPoolExecutor(1) as pool:
        channel = AgentChannel(Path(root) / "agent.sock", "continuous", None)
        channel.start()
        decisions = channel.begin(launch_id, threading.Event())

        def run():
            try:
                return run_episode(ep, rig, policy_streams=depth, skills=options, decisions=decisions,
                                   programs=programs, designs=designs, settle_s=0,
                                   task_arguments=None if preload else {"layers": 7})
            finally:
                decisions.end("stopped")

        result = pool.submit(run)
        try:
            with Session.attach(channel.path, launch_id=launch_id, timeout_s=35) as client:
                yield client.events(), ep, result
        finally:
            ep.end_reason, ep.active = "stopped", False
            try:
                report = result.result(timeout=10)
                assert report["finished"] and report["error"] is None, report["error"]
            finally:
                channel.close()


def test_empty_library_can_save_check_and_reuse_a_design(tmp_path, episode):  # noqa: F811
    source = """
def run(robot):
    robot.results["library"] = {"names": skills.names(), "files": skills.files()}
    robot.results["pixel"] = robot.camera("static_left")[0, 0, 0]
    yield from robot.hold(0.01)
"""
    expected = {"library": {"names": [], "files": {}}, "pixel": 42}
    with launch(tmp_path, episode.streams, "empty", preload=False) as (events, _, saved):
        first = next(events)
        assert first.data["choices"] == ["hold"]
        if "list_simulations" in first.data["tools"]:
            assert "simulate" in first.data["tools"]
            assert first.data["context"]["simulation_default"] is None
            with pytest.raises(ValueError, match="select a saved simulation"):
                first.tool("simulate")
        else:
            assert "simulate" not in first.data["tools"]
        assert first.data["context"]["task_arguments"] == {"layers": 7}
        assert first.data["context"]["options"] == {}
        assert not first.tool("inspect", skill="jenga_reset")["ok"]
        inspected = first.tool("inspect", code="""
from pathlib import Path
assert not skills.names() and not skills.files()
assert not list(Path('/inputs/skills').rglob('*'))
""")
        assert inspected == {"output": ""}
        design = first.tool("design", name="scan", source=source)
        assert design["ok"] and design["revision"] == 1, design
        checked = first.tool("check", choice="scan")
        assert checked["ok"] and checked["results"] == expected, checked
    assert saved.result()["attempts"] == []

    with launch(tmp_path, episode.streams, "reuse", preload=False) as (events, _, result):
        offered = next(events)
        assert offered.data["choices"] == ["hold", "scan"]
        assert offered.data["context"]["options"]["scan"]["digest"] == design["digest"]
        assert offered.tool("inspect", skill="scan")["source"] == source
        offered.respond("scan")
        assert next(events).data["context"]["results"] == expected
    attempt, = result.result()["attempts"]
    assert attempt["outcome"] == "returned" and attempt["design_revision"] == 1
    assert attempt["program_sha256"] == design["digest"]


def test_simulate_preview_draft_and_design_in_isolated_worker(tmp_path, episode, monkeypatch):  # noqa: F811
    # Exercise all three routes even if the host has Studio running.
    monkeypatch.setenv("DFC_STUDIO_SOCKET", str(tmp_path / "absent.sock"))
    table = np.eye(4)
    table[2, 3] = -.5
    calibration = {
        "side": "right", "T_flange_tcp": np.eye(4).tolist(), "gripper_max_open_m": .1,
        "table": {"pose": table.tolist(), "size": [1.6, .96, .1]},
        "K": [[700, 0, 320], [0, 700, 240], [0, 0, 1]], "image_size": [640, 480],
        "T_base_camera": np.diag([1., -1., -1., 1.]).tolist(),
    }
    draft = """
def run(robot):
    robot.results["before"] = robot.gripper_width("right")
    assert streams is robot.sensors
    assert np.all(robot.wrench("right") == 0.) and robot.grip_force("right") == 0.
    assert np.all(streams.value("right/wrench_world") == robot.wrench("right"))
    assert np.all(streams.value("right/tau_ext") == 0.)
    assert np.allclose(streams.value("right/tau"), robot.model.gravity("right"))
    assert np.linalg.norm(streams.value("right/ft_sensor_raw")[:3]) > 10.
    assert streams.image("cam/static/left")[0, 0, 0] == 42
    assert streams.last("right/q", 100).n == 1
    yield from robot.hold(0.3, gripper=0.0)
    assert np.allclose(streams.value("right/q", max_age_s=0.001), robot.q("right"))
    assert streams.last("right/tau", 100).n == 31
    assert np.allclose(streams.value("right/tau"), robot.model.gravity("right"))
    assert tuple(streams.value("right/gripper")[:2]) == (robot.gripper_width("right"), robot.grip_force("right"))
    robot.results["after"] = robot.gripper_width("right")
    robot.results["force"] = robot.grip_force("right")
"""
    with launch(tmp_path, episode.streams, "sim", preload=False, calibration=calibration) as (events, ep, saved):
        first = next(events)
        assert "simulate" in first.data["tools"]
        assert first.tool("docs", topic="simulate")["ok"]
        preview = first.tool("simulate")
        assert preview["ok"] and preview["scope"] == "scene" and preview["rows"] == 0, preview.get("error")
        assert preview["simulation"]["initial"] == [] and preview["image"].startswith("/9j/")
        assert first.tool("simulate", source=draft)["stage"] == "registration"
        if "save_simulation" in first.data["tools"]:
            # The template can retain an entire arrangement including a block on edge.
            poses = [[(i % 7 - 3) * .18, (i // 7 - 1) * .14, .015, 0.] for i in range(21)]
            poses[0] = [*poses[0][:2], .025, .5**.5, .5**.5, 0., 0.]
            saved_scene = first.tool("save_simulation", name="full_table", summary="21 pieces",
                                     template="jenga", blocks=poses)
            assert saved_scene["ok"], saved_scene
            scene = first.tool("simulate", simulation="full_table", revision=1)
            assert scene["ok"], scene
            assert scene["simulation"]["registration"] == "saved_scene"
            assert len(scene["simulation"]["initial_xyz_wxyz"]) == 21
            assert scene["simulation"]["initial_xyz_wxyz"][0] == pytest.approx(poses[0])
            override = first.tool("simulate", simulation="full_table", blocks=[])
            assert override["simulation"]["initial"] == []
        block = [[0., 0., .015, 0.]]
        result = first.tool("simulate", source=draft, blocks=block)
        assert result["ok"] and result["rows"] == 30 and result["scope"] == "returned", result.get("error")
        assert result["results"]["before"] == pytest.approx(.044)
        assert result["results"]["after"] == pytest.approx(.1, abs=.001)
        assert result["results"]["force"] == 0. and result["simulation"]["initial"] == block
        assert result["simulation"]["dynamics"]["right"]["backend"] == "rizon_urdf"
        assert "digest" not in result and first.data["choices"] == ["hold"]
        assert first.tool("design", name="open_hand", source=draft)["ok"]
        result = first.tool("simulate", choice="open_hand", rows=1, blocks=[])
        assert result["ok"] and result["skill"] == "open_hand" and result["revision"] == 1
        assert .044 < result["simulation"]["final_gap_m"]["right"] < .047
        assert first.tool("design", name="pair", steps=["open_hand", "open_hand"])["ok"]
        assert not first.tool("simulate", choice="pair")["ok"]

        # Exercise the worker -> host model protocol on simulated q/dq. The
        # episode has no dq ring, and its q ring stays zero throughout.
        calls = []

        def evaluate(name, request):
            assert name == ep.streams.info("right/q").shm_name
            calls.append(request)
            values = dict(g=np.full(7, 3.), c=np.zeros(7), M=np.eye(7) * 2,
                          J=np.eye(6, 7), dJ=np.zeros((6, 7)))
            return {key: values[key].tolist() for key in request["fields"]}

        monkeypatch.setattr("dual_flexiv_control.interfaces.flexiv.model_service.query_model", evaluate)
        moving = """
def run(robot):
    assert np.all(streams.value("right/tau") == 3.)
    yield from robot.hold(.01)
    yield robot.action({"right": robot.target("right") + .002})
    assert np.all(robot.model.gravity("right") == 3.)
    assert np.all(robot.q("right") > 0.)
    dq = streams.value("right/dq")
    assert np.all(dq > 0.)
    assert np.allclose(streams.value("right/tau"), 3. + 200. * dq)
"""
        result = first.tool("simulate", source=moving, blocks=[])
        assert result["ok"], result.get("error")
        assert result["simulation"]["dynamics"]["right"]["backend"] == "flexiv_rdk"
        assert any(min(call["dq"]) > 0 and "dJ" in call["fields"] for call in calls)
        count = len(calls)

        def studio(side, request):
            assert side == "right"
            fields = dict(g=np.full(7, 6.), c=np.zeros(7), M=np.eye(7), J=np.eye(6, 7), dJ=np.zeros((6, 7)))
            return {key: fields[key].tolist() for key in request["fields"]}

        monkeypatch.setattr("dual_flexiv_control.interfaces.flexiv.studio_service.query_studio", studio)
        virtual = """
def run(robot):
    assert np.all(streams.value("right/tau") == 6.)
    assert np.all(robot.model.studio.gravity("right") == robot.model.gravity("right"))
    yield from robot.hold(.02)
"""
        result = first.tool("simulate", source=virtual, blocks=[])
        assert result["ok"], result.get("error")
        assert result["simulation"]["dynamics"]["right"]["backend"] == "flexiv_studio"
        assert len(calls) == count
        assert all(np.all(q["right"] == 0) and grip is force is None for q, grip, force in ep.commands)
    assert saved.result()["attempts"] == []


def test_read_only_source_in_pinned_worker(tmp_path, episode):  # noqa: F811
    from dual_flexiv_control.sandbox import image_id

    with launch(tmp_path, episode.streams, "source") as (events, _, report):
        first = next(events)
        assert "source" in first.data["tools"]
        choices = list(first.data["choices"])
        assert "rdk" in first.tool("docs")["topics"]
        controller = first.tool("docs", topic="robot.switch_controller")
        entry = controller["rdk"]["entries"]["Robot.SwitchMode"]
        assert entry["doc"].endswith("automatically stop before making the mode transition.")
        assert first.tool("docs", topic="rdk.Robot.SwitchMode")["doc"] == entry["doc"]
        assert not first.tool("source", topic="rdk.Robot.SwitchMode")["ok"]
        assert "Model.J" in first.tool("docs", topic="robot.model.studio.jacobian")["rdk"]["entries"]
        assert "RobotStates.tcp_pose" in first.tool("docs", topic="rdk.signals.eef")["rdk"]["entries"]
        info = first.tool("docs", topic="robot.kinematics.ik")
        assert info["declaration"]["outputs"]["q"] == {"type": "JointVector", "unit": "rad"}
        assert first.tool("check_wiring", producer="robot.kinematics.ik", output="q",
                          consumer="robot.planning.joint_path", input="goal")["compatible"]
        assert "source" not in info and "tool=None" in info["details"]
        ik = first.tool("source", topic="robot.kinematics.ik")
        assert ik["image_id"] == image_id(IMAGE) and "self.model.ik(" in ik["source"]
        assert ik["implementation"]["topic"] == "ArmKinematics.ik"
        assert "np.eye(4) if tool is None" in ik["implementation"]["source"]
        assert {"ArmKinematics.__init__", "IKResult"} <= set(ik["related"])
        assert 'tip_link="flange"' in first.tool("source", topic="ArmKinematics.__init__")["source"]
        plan = first.tool("source", topic="robot.planning.joint_path")
        assert plan["implementation"]["topic"] == "JointPlanner.plan"
        assert "JointPlan.sample" in plan["related"]
        sample = first.tool("source", topic="JointPlan.sample")
        assert "JointPlan._sample_continuous" in sample["related"]
        assert "_toppra_rows" in first.tool("source", topic="JointPlan._sample_continuous")["source"]
        assert "self.rings" in first.tool("source", topic="streams.names")["source"]
        for name in ("robot.hold", "robot.arm().action", "robot.camera_model",
                     "streams.image", "tools.sam3", "robot.tools.foundationstereo"):
            assert first.tool("source", topic=name)["ok"]
        for name in ("inspect_block", "skills.inspect_block", "skills.add_source", "jenga_reset",
                     "robot.__dict__", "os.environ", "dfc_skill_server.server", "unknown"):
            denied = first.tool("source", topic=name)
            assert not denied["ok"] and "source" not in denied
        assert first.data["choices"] == choices
        assert first.tool("inspect", skill="inspect_block")["ok"]
    assert report.result()["attempts"] == []


def test_design_check_choose_refused_replacement_resume_and_edit(tmp_path, episode):  # noqa: F811
    with launch(tmp_path, episode.streams, "design") as (events, ep, result):
        first = next(events)
        assert {"design", "inspect", "check", "docs", "compose"} <= set(first.data["tools"])
        assert "robot.tools" in first.tool("docs")["topics"]
        assert "robot.tools.sam3" in first.tool("docs", topic="robot.tools")["members"]
        api = first.tool("docs", topic="robot.tools.sam3")
        assert "threshold" in api["signature"] and "masks" in api["returns"] and "source" not in api
        assert "signature" in first.tool("docs", topic="robot.planning.joint_path")
        assert "signature" in first.tool("docs", topic="robot.kinematics.ik")
        image_api = first.tool("docs", topic="streams.image")
        assert "cam/static/depth" in image_api["doc"] and "None" in image_api["signature"]
        assert not first.tool("docs", topic="robot.tools.sam3.__call__")["ok"]
        saved = first.tool("design", name="scan", source=SCAN, summary="Read wrist depth")
        assert saved["ok"] and saved["revision"] == 1 and "source" not in saved, saved
        assert saved["digest"] == hashlib.sha256(SCAN.encode()).hexdigest()
        assert first.data["context"]["options"]["scan"]["summary"] == "Read wrist depth"
        assert first.tool("inspect", skill="scan")["source"] == SCAN
        checked = first.tool("check", choice="scan", rows=4)
        assert checked["ok"] and checked["checked"] == "scan" and checked["revision"] == 1, checked
        assert checked["results"]["depth"] == 0.75 and checked["handoff"] == "sample again"
        with pytest.raises(ValueError, match="successful check"):
            first.run_program(saved["digest"])
        first.respond("scan")
        paused = next(events)
        assert paused.data["context"]["reason"] == "sample again"
        assert "resume" in paused.data["choices"]

        # No explicit check. The automatic one must leave the original worker suspended.
        assert paused.tool("design", name="jump", source=JUMP)["ok"]
        paused.respond("jump")
        refused = next(events)
        context = refused.data["context"]
        assert "jumps from held position" in context["check_error"]
        assert context["attempt"] == 1 and context["skill"] == "scan"
        assert "resume" in refused.data["choices"]
        assert ep.commands and all(np.all(q["right"] == 0) and grip is force is None
                                   for q, grip, force in ep.commands)
        grip = np.memmap(tmp_path / "right_gripper", mode="r+", dtype=np.float64,
                         offset=16 * 8, shape=(3,))
        grip[1] = 4.5
        refused.respond("resume")
        returned = next(events)
        assert returned.data["context"]["results"]["scan"]["force"] == 4.5
        assert not returned.data["context"].get("check_error")

        edit = returned.tool("design", name="scan", revision=1, source=QUICK_SCAN)
        assert edit["ok"] and edit["revision"] == 2, edit
        assert returned.tool("inspect", skill="scan")["source"] == QUICK_SCAN
        returned.respond(["scan", "inspect_block"])
        assert next(events).data["context"]["reason"] == "inspected"
        assert ep.active and not result.done()

    report = result.result(timeout=1)
    assert report["rows"] == 23
    assert report["programs"] == {"scan-r1": SCAN, "scan-r2": QUICK_SCAN}
    assert [(a["skill"], a.get("design_revision")) for a in report["attempts"]] == [
        ("scan", 1), ("scan", 2), ("inspect_block", None)]
    assert all(a["outcome"] == "returned" for a in report["attempts"])
    assert report["attempts"][0]["source_file"] == "scan-r1.source.py"
    assert report["attempts"][1]["results"] == {"pixel": 42}


def test_worker_exception_returns_control_even_with_legacy_result_flag(tmp_path, episode):
    source = """
def run(robot):
    robot.set_grip_force("right", 8)
    yield robot.action({"right": robot.target("right") + 0.002}, gripper=0.75)
    robot.set_grip_force("right", 40)
    robot.results["requires_operator"] = True
    robot.results["move"] = {"phase": "approach", "status": "aborted"}
    raise RuntimeError("transfer aborted: arm tracking error")
"""
    with launch(tmp_path, episode.streams, "skill-error") as (events, ep, result):
        first = next(events)
        assert first.tool("design", name="move", source=source)["ok"]
        first.respond(["move", "inspect_block"])
        recovered = next(events)
        context = recovered.data["context"]
        assert context["skill"] == "move" and context["remaining"] == []
        assert "arm tracking error" in context["reason"]
        assert context["results"]["move"]["phase"] == "approach"
        assert context["results"]["requires_operator"] is True
        assert {"move", "inspect_block"} <= set(recovered.data["choices"])
        assert "exit" not in recovered.data["choices"]
        assert "resume" not in recovered.data["choices"]
        held = context["target"]
        np.testing.assert_allclose(held["q"]["right"], 0.002)
        assert held["gripper"] == {"right": 0.75} and held["gripper_force"] == {"right": 8}
        assert ep.active and not result.done()
        assert recovered.tool("inspect", skill="move")["source"] == source
        # A fresh decision still cannot change the inherited grip force on entry.
        recovered.respond("inspect_block")
        refused = next(events)
        assert "changes the held grip force" in refused.data["context"]["reason"]
        assert refused.tool("design", name="fresh_scan", source=QUICK_SCAN)["ok"]
        refused.respond("fresh_scan")
        assert next(events).data["context"]["results"]["pixel"] == 42
    assert [(a["skill"], a["outcome"]) for a in result.result(timeout=1)["attempts"]] == [
        ("move", "error"), ("inspect_block", "error"), ("fresh_scan", "returned")]


def test_step_timeout_returns_to_agent_and_cancels_queue(tmp_path, episode, monkeypatch):
    monkeypatch.setenv("DFC_CAP_STEP_TIMEOUT_S", "2.5")
    slow = """
def run(robot):
    yield from robot.hold(0.01)
    while True:
        pass
"""
    with launch(tmp_path, episode.streams, "timeout") as (events, ep, result):
        first = next(events)
        assert first.tool("design", name="slow", source=slow)["ok"]
        first.respond(["slow", "inspect_block"])
        recovered = next(events)
        context = recovered.data["context"]
        assert context["skill"] == "slow" and context["remaining"] == []
        assert "timed out after 2.5 seconds" in context["reason"]
        assert "resume" not in recovered.data["choices"]
        assert ep.active and not result.done()
        assert ep.commands and all(np.allclose(q["right"], 0) for q, _, _ in ep.commands)
        assert recovered.tool("design", name="slow", revision=1, source=QUICK_SCAN)["ok"]
        recovered.respond("slow")
        assert next(events).data["context"]["results"]["pixel"] == 42
    report = result.result(timeout=1)
    assert [(a["skill"], a["outcome"]) for a in report["attempts"]] == [
        ("slow", "error"), ("slow", "returned")]
    assert report["attempts"][0]["error"] == context["reason"]


def test_stale_worker_target_holds_last_command_and_cancels_queue(tmp_path, episode, monkeypatch):
    from dfc_skill_server.isolated import Worker

    receive = Worker.receive
    targets = 0

    def delay_second_target(worker, *args, **kwargs):
        nonlocal targets
        message = receive(worker, *args, **kwargs)
        if message.get("type") == "target":
            targets += 1
            if targets == 2:
                # Inject latency without a flaky sleep or slowing the host sender.
                message["t_ns"] -= 55_000_000
        return message

    monkeypatch.setattr(Worker, "receive", delay_second_target)
    source = """
def run(robot):
    robot.set_grip_force("right", 8)
    yield robot.action({"right": robot.target("right") + 0.002}, gripper=0.75)
    robot.set_grip_force("right", 40)
    yield robot.action({"right": robot.target("right") + 0.002}, gripper=0.25)
"""
    with launch(tmp_path, episode.streams, "stale") as (events, ep, result):
        first = next(events)
        assert first.tool("design", name="two_steps", source=source)["ok"]
        first.respond(["two_steps", "inspect_block"])
        recovered = next(events)
        context = recovered.data["context"]
        assert targets == 2 and ep.active and not result.done()
        assert context["skill"] == "two_steps" and context["remaining"] == []
        assert "stale worker target" in context["reason"].lower()
        assert "resume" not in recovered.data["choices"]
        held = context["target"]
        np.testing.assert_allclose(held["q"]["right"], 0.002)
        assert held["gripper"] == {"right": 0.75} and held["gripper_force"] == {"right": 8}
        assert recovered.tool("design", name="fresh_scan", source=QUICK_SCAN)["ok"]
        recovered.respond("fresh_scan")
        assert next(events).data["context"]["results"]["pixel"] == 42

    report = result.result(timeout=1)
    assert [(a["skill"], a["outcome"]) for a in report["attempts"]] == [
        ("two_steps", "error"), ("fresh_scan", "returned")]
    assert report["attempts"][0]["end_row"] == 1
    start = next(i for i, (_, grip, _) in enumerate(ep.commands) if grip is not None)
    assert all(np.allclose(q["right"], 0.002) and grip == {"right": 0.75}
               and force == {"right": 8} for q, grip, force in ep.commands[start:])


def test_saved_sequence_reopens_and_resumes_remaining_steps(tmp_path, episode):  # noqa: F811
    steps = ["scan", "inspect_block"]
    with launch(tmp_path, episode.streams, "save") as (events, _, saved):
        first = next(events)
        assert first.tool("design", name="scan", source=SCAN)["ok"]
        plan = first.tool("design", name="pair", steps=steps)
        assert plan["ok"] and plan["steps"] == steps, plan
        preview = first.tool("check", choice="pair")
        assert preview["ok"] and preview["checked"] == "scan", preview
        assert preview["rows"] == 1 and preview["untested"] == ["inspect_block"]
    assert saved.result(timeout=1)["attempts"] == []

    # Fresh session, episode, catalogue and store sharing only the profile and synthetic streams.
    with launch(tmp_path, episode.streams, "reopen") as (events, _, result):
        offered = next(events)
        assert offered.data["context"]["options"]["pair"]["steps"] == steps
        assert offered.tool("inspect", skill="scan")["source"] == SCAN
        offered.respond("pair")
        paused = next(events)
        assert paused.data["context"]["remaining"] == ["inspect_block"]
        assert paused.data["context"]["reason"] == "sample again"
        paused.respond("resume")
        done = next(events)
        assert done.data["context"]["reason"] == "inspected"
        assert not done.data["context"].get("remaining")
        assert "resume" not in done.data["choices"]
    report = result.result(timeout=1)
    assert [a["skill"] for a in report["attempts"]] == steps
    assert report["attempts"][0]["design_revision"] == 1
    assert report["attempts"][1]["success"] is True
    assert report["programs"] == {"scan-r1": SCAN}


def test_queued_step_is_checked_again_from_the_new_hold(tmp_path, episode):  # noqa: F811
    source = "def run(robot):\n    yield from robot.hold(0.01, gripper=0.0)"
    with launch(tmp_path, episode.streams, "recheck") as (events, ep, result):
        first = next(events)
        assert first.tool("design", name="open_hand", source=source)["ok"]
        # At the initial hold there is no previous gripper target.
        assert first.tool("check", choice="open_hand")["ok"]
        first.respond(["inspect_block", "open_hand", "inspect_block"])
        # The first step established a target of 0.75. An earlier successful
        # preview cannot bypass this check or advance past the refused step.
        refused = next(events).data["context"]
        assert "changes the held gripper" in refused["check_error"]
        assert refused["attempt"] == 1 and not refused.get("remaining")
        assert refused["target"]["gripper"] == {"right": 0.75}
        assert all(grip in (None, {"right": 0.75}) for _, grip, _ in ep.commands)
    report = result.result(timeout=1)
    assert [a["skill"] for a in report["attempts"]] == ["inspect_block"]
    assert "programs" not in report


@pytest.mark.skipif(not os.getenv("DFC_TEST_STUDIO"), reason="requires the isolated Studio service")
def test_studio_tool_and_simulation_against_virtual_rizon(tmp_path, episode):  # noqa: F811
    """End to end, from synthetic streams through a Docker worker to the virtual RDK."""
    from dual_flexiv_control.real2sim.studio import studio_model
    from dual_flexiv_control.sandbox import execute

    table = np.eye(4)
    table[2, 3] = -.5
    calibration = {
        "side": "right", "T_flange_tcp": np.eye(4).tolist(), "gripper_max_open_m": .1,
        "table": {"pose": table.tolist(), "size": [1.6, .96, .1]},
        "K": [[700, 0, 320], [0, 700, 240], [0, 0, 1]], "image_size": [640, 480],
        "T_base_camera": np.diag([1., -1., -1., 1.]).tolist(),
    }
    expected = studio_model().gravity("right", np.zeros(7))
    with launch(tmp_path, episode.streams, "studio", preload=False, calibration=calibration) as (events, _, _):
        first = next(events)
        code = 'float(robot.model.studio.gravity("right", q=robot.q("right"))[0])'
        reading = first.tool("inspect", code=code)
        assert float(reading["output"]) == pytest.approx(expected[0])
        assert first.tool("docs", topic="robot.model.studio")["ok"]
        source = """
def run(robot):
    vals = robot.model.studio.evaluate("right", fields=["g", "M", "J", "dJ", "C", "c"])
    assert np.allclose(vals["g"], robot.model.gravity("right"))
    assert np.allclose(vals["g"], streams.value("right/tau"))
    assert np.allclose(vals["C"] @ streams.value("right/dq"), vals["c"])
    robot.results["gravity"] = vals["g"].tolist()
    yield from robot.hold(.02)
"""
        result = first.tool("simulate", source=source, blocks=[])
        assert result["ok"], result.get("error")
        assert result["simulation"]["dynamics"]["right"]["backend"] == "flexiv_studio"
        np.testing.assert_allclose(result["results"]["gravity"], expected)
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "empty.py").write_text("# offline check")
    program = """
def run(robot):
    robot.results["gravity"] = robot.model.studio.gravity("right", q=robot.q("right")).tolist()
    yield from robot.hold(.02)
"""
    result = execute(program, {"observation.state": np.zeros(7)}, skills=skills, image=IMAGE)
    assert result["ok"], result
    np.testing.assert_allclose(result["results"]["gravity"], expected)


def test_an_offer_takes_the_bank_as_it_is_now():
    from types import SimpleNamespace

    from dfc_skill_server.rollout import Rollout

    bank = {"build": {"revision": 1, "digest": "a"}}
    told = []
    rollout = SimpleNamespace(designs=SimpleNamespace(list=lambda: {k: dict(v) for k, v in bank.items()}),
                              saved={"build": {"revision": 1, "digest": "a"}}, skills={"wave": None},
                              report={"rollout": {"skills": ["wave", "build"]}},
                              progress=lambda report: told.append(report["designs"]["build"]["revision"]))
    Rollout._reload(rollout)
    assert told == []                                         # nothing was saved since: nothing to say
    bank["build"] = {"revision": 2, "digest": "b"}             # somebody saved the skill while the rollout held
    bank["aside"] = {"revision": 1, "digest": "c"}
    Rollout._reload(rollout)
    assert rollout.saved["build"]["revision"] == 2 and told == [2]
    assert rollout.report["rollout"]["skills"] == ["wave", "build", "aside"]

    def broken():
        raise OSError("bank unreadable")

    rollout.designs.list = broken
    Rollout._reload(rollout)                                  # keeps what it had
    assert rollout.saved["build"]["revision"] == 2
    rollout.designs = None
    Rollout._reload(rollout)
