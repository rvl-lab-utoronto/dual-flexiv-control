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
from dfc_skill_server.catalog import Catalog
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
def launch(tmp_path, streams, launch_id):
    ep = Episode()
    ep.info = {"agent_exit": True}
    ep.streams, ep.sides = streams, ["right"]
    library = SkillLibrary(load=False)
    library.add_source(SKILL, "inspect.py")
    entry = Catalog.build(library).get("inspect_block")
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=library, workspace_file=None)
    options = {entry.name: Skill(entry, *entry.resolve({}, {}))}
    programs = (program_rig(rig, IMAGE, calibration=None), "bimanual", entry)
    designs = DesignStore(tmp_path / "designs", {"profile": entry.name}, set(options))
    depth = _DepthView(streams, entry.stream_names)
    with TemporaryDirectory() as root, ThreadPoolExecutor(1) as pool:
        channel = AgentChannel(Path(root) / "agent.sock", "continuous", None)
        channel.start()
        decisions = channel.begin(launch_id, threading.Event())

        def run():
            try:
                return run_episode(ep, rig, policy_streams=depth, skills=options, decisions=decisions,
                                   programs=programs, designs=designs, settle_s=0)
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


def test_step_timeout_returns_to_agent_and_cancels_queue(tmp_path, episode, monkeypatch):
    from dfc_skill_server import isolated

    monkeypatch.setattr(isolated, "_STEP_TIMEOUT_S", 2.5)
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
