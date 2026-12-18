"""An attached client, native catalogue and isolated agent programs on synthetic sensors."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

import numpy as np
import pytest
from test_isolated import SKILL, episode  # noqa: F401 - file-backed synthetic rings

from dfc_policy_client import Session
from dfc_skill_server.catalog import Catalog
from dfc_skill_server.decisions import AgentChannel
from dfc_skill_server.execute import run_episode
from dfc_skill_server.isolated import program_rig
from dfc_skill_server.rig import Rig
from dfc_skill_server.rollout import Skill
from dfc_skill_server.shared import _DepthView
from dual_flexiv_control.policy.code import SkillLibrary

IMAGE = os.getenv("DFC_TEST_WORKER_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="requires a local Docker worker")

PROGRAM = """
def run(robot):
    robot.results["depth"] = robot.stream("wrist_depth")[0, 0]
    yield from robot.hold(0.02)
    yield from robot.handoff("read the new force")
    robot.results["sample"] = {"status": "observed", "force": robot.grip_force("right")}
    yield from robot.hold(0.01)
"""


def test_native_rollout_checks_runs_and_resumes_an_isolated_program(episode, tmp_path):  # noqa: F811
    library = SkillLibrary(load=False)
    library.add_source(SKILL, "inspect.py")
    entry = Catalog.build(library).get("inspect_block")
    rig = Rig.from_config("bimanual", entry.sides, cameras=entry.images,
                          depth=list(entry.stream_names.values()), skills=library, workspace_file=None)
    programs = (program_rig(rig, IMAGE, calibration=None), "bimanual", entry)
    options = {entry.name: Skill(entry, *entry.resolve({}, {}))}
    depth = _DepthView(episode.streams, entry.stream_names)
    digest = hashlib.sha256(PROGRAM.encode()).hexdigest()
    with TemporaryDirectory() as root, ThreadPoolExecutor(1) as pool:
        channel = AgentChannel(Path(root) / "agent.sock", "continuous", None)
        channel.start()
        decisions = channel.begin("test-program", threading.Event())

        def run():
            try:
                return run_episode(episode, rig, policy_streams=depth, skills=options,
                                   decisions=decisions, programs=programs, isolated=None, settle_s=0)
            finally:
                decisions.end("stopped")

        result = pool.submit(run)
        try:
            with Session.attach(channel.path, launch_id="test-program", timeout_s=35) as client:
                events = client.events()
                first = next(events)
                assert first.data["tools"] == ["python", "check", "run"]
                saved = first.tool("python", code="before = streams.value('right/gripper')[1]")
                assert saved == {"output": ""}
                bad = first.tool("check", source="def run(robot):\n    yield robot.action({'right': np.ones(7)})")
                assert not bad["ok"] and bad["stage"] == "first_target", bad
                with pytest.raises(ValueError, match="successful check"):
                    first.run_program(digest)
                checked = first.tool("check", source=PROGRAM, rows=4)
                assert checked["ok"] and checked["digest"] == digest, checked
                assert checked["results"]["depth"] == 0.75 and checked["rows"] == 2
                assert episode.commands and all(g is None and f is None for _, g, f in episode.commands)
                first.run_program(digest)

                paused = next(events)
                assert paused.data["context"]["reason"] == "read the new force"
                assert "resume" in paused.data["choices"]
                with pytest.raises(ValueError, match="successful check"):
                    paused.run_program(digest)  # The earlier offer's authorization expired.
                grip = np.memmap(tmp_path / "right_gripper", mode="r+", dtype=np.float64,
                                 offset=16 * 8, shape=(3,))
                grip[1] = 4.5
                assert paused.tool("python", code="float(streams.value('right/gripper')[1] - before)") == {
                    "output": "3.0\n"}
                paused.respond("resume")
                returned = next(events)
                assert returned.data["context"]["results"]["sample"]["force"] == 4.5
                assert "resume" not in returned.data["choices"]
                returned.respond("inspect_block")
                assert next(events).data["context"]["reason"] == "inspected"
                assert episode.active and not result.done()
        finally:
            episode.end_reason, episode.active = "stopped", False
            try:
                report = result.result(timeout=10)
            finally:
                channel.close()

    assert report["finished"] and report["error"] is None and report["rows"] == 23
    generated, native = report["attempts"]
    assert generated["outcome"] == "returned" and generated["program_sha256"] == digest
    assert report["programs"] == {generated["skill"]: PROGRAM}
    assert generated["target_ipc_ms"]["max"] <= 50
    assert native["skill"] == "inspect_block" and native["success"] is True
    assert "target_ipc_ms" not in native and "program_sha256" not in native
