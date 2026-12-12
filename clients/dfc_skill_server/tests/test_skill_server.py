"""The skill server against a throwaway skill repository and the real control-service gate.

The control-service end is the real :class:`SkillGateway` (the gate every target
passes); the server's robot side is replaced: no rig config, and the executor
is a stand-in that sends a few targets through the real ``Episode``.
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server import execute
from dfc_skill_server.catalog import Catalog, literal_launch
from dfc_skill_server.library import load_at, state
from dfc_skill_server.server import SkillServer, serve

DEMO = '''"""Demo skills."""

LAUNCH = {
    "wave": {
        "summary": "Wave the arm a little",
        "task": "demo_task",
        "sides": ["right"],
        "arguments": {
            "amplitude": {"type": "float", "default": 0.01, "min": 0.0, "max": 0.05, "unit": "rad"},
            "side": {"from": "literal", "value": "right"},
        },
    },
}


def offset(q, amount):
    """``q`` with ``amount`` added to every joint."""
    return [x + amount for x in q]


def wave(robot, side, amplitude=0.01):
    """Move every joint by ``amplitude`` and back."""
    yield from robot.hold(0.01)
'''

HOME = [0.0, -0.7, 0.0, 1.57, 0.0, 0.7, 0.0]

EYE = np.eye(4).tolist()
RIG_CALIBRATION = {
    "side": "right", "K": [[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1]], "image_size": [1280, 720],
    "T_base_camera": EYE, "T_flange_tcp": EYE, "table": {"height_m": 0.0},
    "wrist_cameras": {"wrist_right": {"T_flange_camera": EYE, "hfov_deg": 80.0}},
}


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "skills-repo"
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "demo.py").write_text(DEMO)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "demo")
    return root


def _commit(repo, message="change"):
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", message)


@pytest.fixture
def server(repo, tmp_path):
    made = []

    def rig_factory(rig_name, sides, **kwargs):
        made.append((rig_name, list(sides), kwargs))
        return SimpleNamespace(name=rig_name, sides=tuple(sides), **kwargs)

    calibration = tmp_path / "runtime" / "calibrations" / "static_stereo.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(json.dumps(RIG_CALIBRATION))
    srv = SkillServer(tmp_path / "runtime", skills_dir=repo / "skills", rig="test_rig",
                      rig_factory=rig_factory, policy_streams_factory=lambda *a: None,
                      calibration_file=lambda rig, runtime: str(calibration))
    srv.rigs = made
    srv.calibration = calibration
    return srv


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def served(server):
    port = _free_port()
    thread = threading.Thread(target=serve, args=(server,), kwargs={"port": port}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    yield server, port
    server.close()


# -- the library and its catalog -------------------------------------------------------


def test_launch_is_read_without_running_the_file():
    assert literal_launch("LAUNCH = {'a': {}}\nraise SystemExit", "x.py") == {"a": {}}


def test_catalog_lists_behaviours_with_their_contract_and_helpers_by_name(server):
    catalog = server.catalog_json()
    assert catalog["library"]["commit"] == state(server.repo).commit
    assert catalog["library"]["dirty"] is False
    (wave,) = catalog["skills"]
    assert wave["name"] == "wave" and wave["task"] == "demo_task" and wave["sides"] == ["right"]
    # Only what the operator sets becomes the form; literals and parameters stay inside.
    assert [a["name"] for a in wave["arguments"]] == ["amplitude"]
    assert [h["name"] for h in catalog["helpers"]] == ["offset"]


def test_skills_are_loaded_from_the_commit_not_the_files_on_disk(server, repo):
    (repo / "skills" / "demo.py").write_text(DEMO.replace("Wave the arm a little", "EDITED"))
    server.refresh()
    assert server.metadata()["library"]["dirty"] is True
    assert server.catalog_json()["skills"][0]["summary"] == "Wave the arm a little"
    assert "EDITED" not in server.resolve("wave", {}).entry.source


def test_a_new_commit_is_picked_up_and_named_in_the_metadata(server, repo):
    before = server.metadata()["library"]["commit"]
    (repo / "skills" / "demo.py").write_text(DEMO.replace("Wave the arm a little", "Wave more"))
    _commit(repo)
    assert server.refresh() is True
    meta = server.metadata()
    assert meta["library"]["commit"] != before and meta["library"]["dirty"] is False
    assert server.catalog_json()["skills"][0]["summary"] == "Wave more"


def test_a_bad_declaration_is_reported_and_the_rest_still_loads(repo):
    (repo / "skills" / "more.py").write_text(
        'LAUNCH = {"offset2": {}, "missing": {}}\n\n\n'
        'def offset2(q):\n    """Not a behaviour."""\n    return q\n')
    _git(repo, "add", ".")
    _commit(repo)
    catalog = Catalog.build(load_at(repo, state(repo).commit))
    assert sorted(catalog.entries) == ["wave"]
    assert any("offset2 does not yield" in p for p in catalog.problems)
    assert any("'missing'" in p for p in catalog.problems)


def test_operator_arguments_are_checked_and_defaults_filled(server):
    resolved = server.resolve("wave", {})
    assert resolved.values == {"amplitude": 0.01}
    assert resolved.call == {"amplitude": 0.01, "side": "right"}
    with pytest.raises(Exception, match="outside"):
        server.resolve("wave", {"amplitude": 0.5})
    with pytest.raises(Exception, match="no operator argument"):
        server.resolve("wave", {"side": "left"})


def test_a_skill_gets_calibration_only_from_the_rig_file(server, repo):
    resolved = server.resolve("wave", {})
    assert resolved.parameters == RIG_CALIBRATION
    assert resolved.to_json("resolved")["calibration_file"] == str(server.calibration)
    # A task parameters file adds its settings; one carrying calibration is refused.
    params = Path(server.runtime_dir) / "calibrations" / "waving.parameters.json"
    params.write_text(json.dumps({"speed": 0.5}))
    (repo / "skills" / "demo.py").write_text(DEMO.replace('"sides": ["right"],',
                                                          '"sides": ["right"], "parameters_file": "waving",'))
    _commit(repo)
    server.refresh()
    assert server.resolve("wave", {}).parameters == {**RIG_CALIBRATION, "speed": 0.5}
    params.write_text(json.dumps({"speed": 0.5, "T_base_camera": EYE}))
    with pytest.raises(Exception, match="T_base_camera.*only in the rig"):
        server.resolve("wave", {})


def test_any_fault_in_the_rig_calibration_refuses_every_skill(server):
    broken = dict(RIG_CALIBRATION, wrist_cameras={**RIG_CALIBRATION["wrist_cameras"],
                                                  "wrist_left": {"T_flange_camera": [[1, 0], [0, 1]]}})
    server.calibration.write_text(json.dumps(broken))
    with pytest.raises(Exception, match="wrist_left"):          # a right-arm skill, a left-camera fault
        server.resolve("wave", {})
    server.calibration.unlink()
    with pytest.raises(Exception, match="cannot read rig calibration"):
        server.resolve("wave", {})


# -- the protocol ---------------------------------------------------------------------


def test_http_reads_and_the_metadata_frame_name_the_server(served):
    import urllib.request

    from dual_flexiv_control.policy.profiles import probe_server
    from dual_flexiv_control.policy.skill_server import check_skill

    server, port = served
    metadata, transport = probe_server("127.0.0.1", port)
    assert transport == "websocket" and metadata["serving_backend"] == "dfc-skill-server"
    catalog = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/catalog").read())
    assert catalog["skills"][0]["name"] == "wave"
    source = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/skills/wave/source").read())
    assert "def wave(robot" in source["source"]
    _meta, resolved = check_skill("127.0.0.1", port, "wave", {"amplitude": 0.02})
    assert resolved["arguments"] == {"amplitude": 0.02}
    assert resolved["needs"]["task"] == "demo_task"
    with pytest.raises(Exception, match="no launchable skill"):
        check_skill("127.0.0.1", port, "nope", {})


def _gateway(port, tmp_path, **kwargs):
    from dual_flexiv_control.policy.stream_gateway import SkillGateway

    defaults = dict(skill="wave", arguments={"amplitude": 0.02}, sides=["right"], dof={"right": 7},
                    home={"right": HOME}, run_id="run_test", task_name="demo_task",
                    streams_dir=str(tmp_path / "runtime" / "run_test" / "streams"),
                    max_joint_vel=1.0)
    defaults.update(kwargs)
    return SkillGateway(f"ws://127.0.0.1:{port}", **defaults)


def _wait(predicate, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_a_run_is_accepted_its_targets_pass_the_gate_and_it_lands_in_the_ledger(
        served, tmp_path, monkeypatch):
    server, port = served

    def fake_run_episode(episode, rig, source, filename, *, on_progress=None, success=None, **_):
        assert "skills.wave(robot" in source
        assert rig.parameters["_launch_arguments"] == {"amplitude": 0.02, "side": "right"}
        q = np.array(HOME)
        for i in range(5):
            episode.command({"right": q + 0.001 * i})
            time.sleep(0.01)
        report = {"error": None, "finished": True, "results": {"wave": {"status": "waved"}}}
        on_progress(report)
        episode.done(success=True, note="waved")
        return report

    monkeypatch.setattr(execute, "run_episode", fake_run_episode)
    gateway = _gateway(port, tmp_path)
    gateway.start({"right": np.array(HOME)})
    try:
        assert gateway.connected
        assert gateway.accepted_run["skill"] == "wave"
        assert gateway.accepted_run["commit"] == state(server.repo).commit
        assert _wait(lambda: gateway.done is not None)
        assert gateway.accepted == 5 and gateway.rejected == 0
        assert gateway.done["success"] is True
        assert _wait(lambda: gateway.progress == {"wave": {"status": "waved"}})
    finally:
        gateway.end("done")
        gateway.close()
    assert _wait(lambda: server.ledger.records())
    (record,) = server.ledger.records()
    assert record["skill"] == "wave" and record["run_id"] == "run_test"
    assert record["arguments"] == {"amplitude": 0.02}
    assert Path(record["folder"], "wave.source.py").is_file()
    assert server.rigs[0][0] == "test_rig" and server.rigs[0][1] == ["right"]


def test_a_target_that_jumps_is_rejected_by_the_gate_not_the_server(served, tmp_path, monkeypatch):
    server, port = served

    def jumping(episode, rig, source, filename, **_):
        episode.command({"right": np.array(HOME) + 1.0})
        time.sleep(0.2)
        episode.done(success=False)
        return {"error": None, "finished": True, "results": {}}

    monkeypatch.setattr(execute, "run_episode", jumping)
    gateway = _gateway(port, tmp_path)
    gateway.start({"right": np.array(HOME)})
    try:
        assert _wait(lambda: gateway.done is not None)
        assert gateway.accepted == 0 and gateway.rejected == 1
        assert "jumps" in gateway.last_reject
    finally:
        gateway.end("done")
        gateway.close()


@pytest.mark.parametrize("kwargs, reason", [
    ({"commit": "0" * 40}, "moved from 0000000"),
    ({"task_name": "other_task"}, "is for task 'demo_task'"),
    ({"skill": "nope"}, "no launchable skill"),
    ({"sides": ["left"], "dof": {"left": 7}, "home": {}}, "drives ['right']"),
])
def test_a_run_the_server_cannot_do_is_refused_before_the_arm_is_handed_over(
        served, tmp_path, kwargs, reason):
    from dual_flexiv_control.policy.stream_gateway import SkillRefused

    _server, port = served
    gateway = _gateway(port, tmp_path, **kwargs)
    origin = {side: np.array(HOME) for side in gateway.sides}
    with pytest.raises(SkillRefused, match=re.escape(reason)):
        gateway.start(origin)
    assert not gateway.connected


def test_an_unreachable_server_is_a_refusal_with_the_address(tmp_path):
    from dual_flexiv_control.policy.stream_gateway import SkillRefused

    gateway = _gateway(_free_port(), tmp_path, connect_timeout_s=0.5)
    with pytest.raises(SkillRefused, match="not reachable"):
        gateway.start({"right": np.array(HOME)})


def test_a_second_run_while_one_is_going_is_refused_as_busy(served, tmp_path, monkeypatch):
    from dual_flexiv_control.policy.stream_gateway import SkillRefused

    _server, port = served
    release = threading.Event()

    def slow(episode, rig, source, filename, **_):
        release.wait(5)
        episode.done(success=None)
        return {"error": None, "finished": True, "results": {}}

    monkeypatch.setattr(execute, "run_episode", slow)
    first = _gateway(port, tmp_path)
    first.start({"right": np.array(HOME)})
    try:
        second = _gateway(port, tmp_path, run_id="run_two")
        with pytest.raises(SkillRefused, match="busy"):
            second.start({"right": np.array(HOME)})
    finally:
        release.set()
        first.end("stopped")
        first.close()


def test_the_observation_carries_the_measured_finger_opening(tmp_path):
    """``robot.gripper_width`` needs it: without it a program cannot tell the fingers closed
    (the Jenga sweep ran on 2026-12-10 with that check silently skipped)."""
    from dfc_skill_server.rig import Rig

    published = {"right/q": np.zeros(7), "right/wrench_world": np.zeros(6),
                 "right/gripper": np.array([0.0998, 0.0, 0.0])}

    def value(name, max_age_s=None):
        if name not in published:
            raise KeyError(name)
        return published[name]

    streams = SimpleNamespace(value=value)
    layout = SimpleNamespace(sides=("right",), action_dof=lambda side: 7)
    rig = Rig(layout, skills=str(tmp_path))
    observation = rig.observation(streams)
    assert observation["observation.gripper.right"] == pytest.approx(0.0998)
    published["right/gripper"] = np.array([0.021, 48.5, 0.0])
    assert rig.observation(streams)["observation.gripper_force.right"] == pytest.approx(48.5)
    del published["right/gripper"]
    observation = rig.observation(streams)
    assert "observation.gripper.right" not in observation
    assert "observation.gripper_force.right" not in observation

