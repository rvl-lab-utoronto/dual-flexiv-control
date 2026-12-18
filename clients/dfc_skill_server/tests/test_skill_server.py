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
from tempfile import TemporaryDirectory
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
    private = TemporaryDirectory()
    server.agent.path = Path(private.name) / "agent.sock"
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
    private.cleanup()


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


def test_task_profile_without_preloaded_skills_supports_persistent_designs(server, repo):
    (repo / "skills" / "demo.py").unlink()
    profile = {"task": "demo_task", "sides": ["right"], "cameras": ["static/left"],
               "arguments": {"layers": {"type": "int", "default": 7, "min": 1},
                             "blocks_per_layer": {"from": "literal", "value": 3}}}
    path = repo / "skills" / "profiles.json"
    path.write_text(json.dumps({"tower": profile}))
    _git(repo, "add", "skills")
    _commit(repo)
    path.write_text("{}")
    server.agent_image = "synthetic"
    assert server.refresh()
    catalog = server.catalog_json()
    assert catalog["files"] == catalog["helpers"] == catalog["skills"] == []
    assert [e["name"] for e in catalog["profiles"]] == ["tower"]
    assert server.http("/skills/tower/source")[0] == server.http("/files/demo.py")[0] == 404
    resolution = server.resolve("tower", {"layers": 4})
    assert not resolution.skills.names() and not resolution.skills.files()
    assert resolution.options == {} and resolution.calibration == RIG_CALIBRATION
    assert resolution.task_arguments == {"layers": 4, "blocks_per_layer": 3}
    assert server._check({"skill": "tower"})["offered_skills"] == []
    assert server._check({"skill": "tower", "arguments": {"layers": 0}})["type"] == "refused"
    store = server._design_store("test_rig", resolution)
    assert store.list() == {}
    store.save("scan", source="def run(robot):\n    yield from robot.hold(0.1)")
    saved = server.status()["saved_skills"]
    assert saved["tower"]["scan"]["revision"] == 1
    assert saved == server.inspection()["saved_skills"]


def test_skills_are_loaded_from_the_commit_not_the_files_on_disk(server, repo):
    (repo / "skills" / "demo.py").write_text(DEMO.replace("Wave the arm a little", "EDITED"))
    server.refresh()
    assert server.metadata()["library"]["dirty"] is True
    assert server.catalog_json()["skills"][0]["summary"] == "Wave the arm a little"
    assert "EDITED" not in server.resolve("wave", {}).entry.source
    assert server.http("/files/demo.py") == (200, {
        "file": "demo.py", "source": DEMO, "commit": state(repo).commit,
        "source_sha": server.source("wave")["source_sha"],
    })


def test_file_browser_includes_only_loaded_modules(server, repo):
    helper = 'def distance(a, b):\n    """Absolute difference."""\n    return abs(a - b)\n'
    (repo / "skills" / "helper.py").write_text(helper)
    (repo / "skills" / "_private.py").write_text("private = True")
    (repo / "outside.py").write_text("private = True")
    _git(repo, "add", ".")
    _commit(repo)
    server.refresh()
    (repo / "skills" / "local.py").write_text("local = True")
    assert server.catalog_json()["files"] == ["demo.py", "helper.py"]
    code, result = server.http("/files/helper.py")
    assert code == 200 and result["source"] == helper
    assert result["commit"] == state(repo).commit
    for name in ("local.py", "_private.py", "outside.py", "../outside.py", "..%2Fdemo.py"):
        assert server.http(f"/files/{name}")[0] == 404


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


def test_choices_share_the_checked_resources_and_never_follow_a_new_commit(server, repo):
    module = repo / "skills" / "demo.py"
    text = DEMO.replace('"task": "demo_task",', '"task": "demo_task", "rollout_group": "arms",')
    extra = {
        "inspect": {"task": "other", "rollout_group": "arms", "sides": ["right"]},
        "unrelated": {"task": "other", "sides": ["right"]},
        "other_arm": {"task": "other", "rollout_group": "arms", "sides": ["left"]},
        "needs_depth": {"rollout_group": "arms", "sides": ["right"], "cameras": ["static/depth"]},
        "needs_input": {"rollout_group": "arms", "sides": ["right"],
                        "arguments": {"n": {"type": "int"}}},
    }
    for name, spec in extra.items():
        text = text.replace("LAUNCH = {", "LAUNCH = {\n    %r: %r," % (name, spec))
        args = "robot, n" if name == "needs_input" else "robot"
        text += f'\ndef {name}({args}):\n    "Test."\n    yield from robot.hold(0.01)\n'
    module.write_text(text)
    _commit(repo)
    server.refresh()
    profile = server.resolve("wave", {})
    assert sorted(profile.options) == ["inspect", "wave"]
    module.write_text(DEMO)
    _commit(repo)
    server.refresh()
    assert "inspect" not in server.resolve("wave", {}).options
    assert "inspect" in profile.options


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

    defaults = dict(skill="wave", continuous=True, arguments={"amplitude": 0.02}, sides=["right"], dof={"right": 7},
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

    def fake_run_episode(episode, rig, *, skills, origin, on_progress=None, **_):
        assert "_launch_arguments" not in rig.parameters
        assert skills["wave"].call == {"amplitude": 0.02, "side": "right"}
        assert origin == {"right": HOME}
        q = np.array(HOME)
        for i in range(5):
            episode.command({"right": q + 0.001 * i})
            time.sleep(0.01)
        report = {"error": None, "finished": True, "results": {"wave": {"status": "waved"}},
                  "attempts": [{"skill": "wave"}]}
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
    assert record["profile"] == "wave" and record["run_id"] == "run_test"
    assert record["skill"] is None and record["attempt_count"] == 1
    assert record["arguments"] == {"amplitude": 0.02}
    assert Path(record["folder"], "wave.source.py").is_file()
    assert server.rigs[0][0] == "test_rig" and server.rigs[0][1] == ["right"]


def test_a_target_that_jumps_is_rejected_by_the_gate_not_the_server(served, tmp_path, monkeypatch):
    server, port = served

    def jumping(episode, rig, **_):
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


def test_ordered_gateway_expires_one_skill_then_runs_another(served, tmp_path, monkeypatch):
    """Only the plant and collision cost are synthetic. Use both real sockets."""
    from dfc_policy_client import Episode, Session
    from dfc_skill_server.rig import Rig

    server, port = served
    # Each attempt moves by 6 mrad relative to the last acknowledged hold.
    (server.repo / "skills" / "demo.py").write_text(DEMO.replace(
        "yield from robot.hold(0.01)",
        """q = robot.target(side)
    for i in range(1, 7):
        yield robot.action({side: q + i * 0.001})"""))
    _commit(server.repo)
    server.refresh()
    measured = np.asarray(HOME)
    monkeypatch.setattr(Episode, "q", lambda self, side, **kw: measured.copy())
    monkeypatch.setattr(Episode, "wait_q", lambda self, side: measured.copy())
    rig = Rig.from_config("bimanual", ["right"], skills=server.skills, workspace_file=None)
    rig.observation = lambda *a, **kw: {"observation.state": measured}
    server._rig_factory = lambda *a, **kw: rig
    stalled = threading.Event()

    def check(q, previous):
        if not stalled.is_set() and q["right"][0] >= 0.002:
            stalled.set()
            assert _wait(lambda: gateway.lookahead.order[0] > 0)

    gate = SimpleNamespace(sides=rig.sides, rig_sides=rig.sides, check=check)
    gateway = _gateway(port, tmp_path, workspace_gate=gate, max_age_ms=150)
    gateway.start({"right": measured})
    posted = []
    stop = threading.Event()

    def dispatch():
        last = {"right": measured}
        while not stop.wait(0.005):
            target = gateway.for_dispatch(len(posted) - 1, last)
            if target is not None:
                last = target.q
                posted.append(last["right"][0])
                gateway.lookahead.posted(target)

    thread = threading.Thread(target=dispatch, daemon=True)
    thread.start()
    try:
        assert gateway.lookahead.capacity == 3
        assert _wait(lambda: gateway.accepted > 1)
        assert server.status()["current"]["lookahead_steps"] == 3
        assert gateway.server_metadata["ordered_targets"] is True
        with Session.attach(server.agent.path, timeout_s=3) as peer:
            peer.observe()
            failed = peer.run("wave")["context"]
            assert stalled.is_set() and "expired" in failed["reason"]
            assert failed["target"]["q"]["right"][0] == pytest.approx(0.001)
            assert max(posted) == pytest.approx(0.001)
            recovered = peer.run("wave")["context"]
            assert recovered["attempt"] == 2 and recovered["state"] == "holding"
            assert recovered["target"]["q"]["right"][0] == pytest.approx(0.007)
            np.testing.assert_allclose(np.unique(posted), np.arange(8) * 0.001)
            assert gateway.late == 1 and not gateway.rejected
    finally:
        stop.set()
        thread.join(timeout=1)
        gateway.close()


def test_real_gateway_starts_without_agent_and_holds_after_return(served, tmp_path, monkeypatch):
    """Use the actual rollout, local decision channel and gateway, substituting only sensors."""
    from dfc_policy_client import Episode, Session
    from dfc_skill_server.rig import Rig

    server, port = served
    measured = np.asarray(HOME) + 0.001
    monkeypatch.setattr(Episode, "q", lambda self, side, **kw: measured.copy())
    monkeypatch.setattr(Episode, "wait_q", lambda self, side: measured.copy())
    robot_rig = Rig.from_config("bimanual", ["right"], skills=server.skills, workspace_file=None)
    robot_rig.observation = lambda *a, **kw: {"observation.state": measured}
    server._rig_factory = lambda *a, **kw: robot_rig
    gateway = _gateway(port, tmp_path, commit=server.state.commit)
    gateway.start({"right": np.asarray(HOME)})
    try:
        assert _wait(lambda: gateway.accepted >= 4)
        assert gateway.done is None and gateway.rejected == 0
        assert server.status()["current"]["rollout"]["attempt"] == 0
        with Session.attach(server.agent.path, timeout_s=3) as peer:
            first = peer.observe()
            assert first["context"]["target"]["q"]["right"] == HOME
            assert first["context"]["skill"] is None
            assert first["context"]["options"]["wave"]["arguments"] == {"amplitude": 0.02}
            next_offer = peer.run("wave")
            assert next_offer["context"]["attempt"] == 1
            assert next_offer["context"]["state"] == "holding"
            assert next_offer["run_id"] == first["run_id"]
            assert peer.run("wave")["context"]["attempt"] == 2
        count = gateway.accepted
        assert _wait(lambda: gateway.accepted >= count + 3)
        assert gateway.done is None and gateway.rejected == 0
    finally:
        gateway.end("stopped")
        gateway.close()
    assert _wait(lambda: server.current is None)
    record, = server.ledger.records("wave")
    assert record["profile"] == "wave" and record["success"] is None
    assert record["attempt_count"] == 2 and record["error"] is None
    assert server.ledger.summary()["wave"]["runs"] == 2


@pytest.mark.parametrize("kwargs, reason", [
    ({"continuous": False}, "requires a continuous rollout profile"),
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



def test_reused_run_id_keeps_both_reports(served, tmp_path, monkeypatch):
    server, port = served

    def finish(episode, *args, **kwargs):
        episode.done(success=True, note="done")
        return {"error": None, "finished": True, "results": {}}

    monkeypatch.setattr(execute, "run_episode", finish)
    ids = []
    for index in range(2):
        gateway = _gateway(port, tmp_path)
        gateway.start({"right": np.array(HOME)})
        try:
            ids.append(gateway.accepted_run["launch_id"])
            assert _wait(lambda: gateway.done is not None)
        finally:
            gateway.end("done")
            gateway.close()
        assert _wait(lambda: len(server.ledger.records()) > index and server.current is None)
        last = server.inspection()["last_run"]
        assert last["agent_mode"] == "continuous" and last["agent_model"] is None
        assert last["decisions"] == []
    assert len(set(ids)) == 2
    for launch_id in ids:
        report = json.loads((server.runs_dir / launch_id / "report.json").read_text())
        assert report["run_id"] == "run_test" and report["launch_id"] == launch_id
        assert len(report["parameters_sha256"]) == 64


@pytest.mark.parametrize("announced", [None, "provider:agent 1"])
def test_inspection_tracks_the_launch_through_attach_decision_and_end(
        served, tmp_path, monkeypatch, announced):
    import urllib.request

    from dfc_policy_client import Session
    from dfc_skill_server.decisions import AgentChannel

    server, port = served

    def inspect():
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/inspection", timeout=2) as response:
            return json.load(response)

    def ask(episode, *args, decisions, stop, on_progress, **kwargs):
        on_progress({"results": {"wave": {"status": "observing"}}})
        common = {"images": {"front": "camera-payload"}, "timeout_s": 3}
        decisions.ask({**common, "question": "Observe", "context": {"data": "x" * 5000},
                       "choices": ["ack"], "default": "ack", "notify": True}, stop.is_set)
        answer = decisions.ask({**common, "question": "Continue?", "choices": ["go", "stop"],
                                "context": {"step": 2}, "default": "stop"}, stop.is_set)
        episode.done(success=True)
        return {"error": None, "finished": True, "results": {"answer": answer}}

    monkeypatch.setattr(execute, "run_episode", ask)
    with TemporaryDirectory() as directory:
        server.agent.close()
        server.agent = AgentChannel(Path(directory) / "agent.sock", "assisted", "wave")
        server.agent.start()
        with Session.attach(server.agent.path, model=announced, timeout_s=3) as client:
            assert _wait(lambda: server.agent.peer is not None)
            assert inspect()["agent"] == {"mode": "assisted", "skill": "wave", "skills": ["wave"],
                                          "attached": True, "model": announced}
            gateway = _gateway(port, tmp_path)
            gateway.start({"right": np.array(HOME)})
            try:
                events = client.events()
                message = next(events)
                assert message.data["notify"]
                message.respond("ack", model="local")
                request = next(events)
                assert request.data["question"] == "Continue?"
                assert _wait(lambda: server.inspection()["current"]["decisions"][0]["status"] == "accepted")
                active = inspect()["current"]
                assert active["agent_model"] == announced and active["agent_attached"]
                assert active["status"] == "observing"
                assert active["task"] == "demo_task" and active["profile"] == "wave"
                assert "decisions" not in server.status()["current"]
                notice, pending = active["decisions"]
                assert notice["truncated"] and not notice["context"]
                assert notice["model"] == "local" and notice["notify"]
                assert pending["status"] == "pending" and pending["context"] == {"step": 2}
                assert "camera-payload" not in json.dumps(active)
                request.respond("go", model="custom")
                assert _wait(lambda: gateway.done is not None)
                answered = inspect()
                assert answered["current"]["agent_model"] == (announced or "custom")
                assert answered["agent"]["model"] == (announced or "custom")
            finally:
                gateway.end("done")
                gateway.close()
            assert not list(events)
            assert _wait(lambda: server.current is None)

        with Session.attach(server.agent.path, model="next"):
            assert _wait(lambda: server.agent.peer is not None)
            status = inspect()
            assert status["current"] is None and status["agent"]["model"] == "next"
            last = status["last_run"]
            assert last["agent_model"] == (announced or "custom")
            assert last["launch_id"] == active["launch_id"]
            assert "decisions" not in server.status()["last_run"]
            answered = last["decisions"][1]
            assert answered["id"] == pending["id"] and answered["status"] == "accepted"
            assert answered["reply"] == answered["selected"] == "go"
            assert answered["latency_ms"] >= 0 and "images" not in answered
            report = json.loads(Path(last["folder"], "report.json").read_text())
            assert report["decisions"][1]["images"] == {"front": "camera-payload"}


def test_inspection_distinguishes_holding_from_a_selected_skill(served, tmp_path, monkeypatch):
    from dfc_policy_client import Session

    server, port = served

    def rollout(episode, rig, *, decisions, skills, on_progress, **kwargs):
        on_progress({"rollout": {"state": "holding", "skill": None}})
        skill = decisions.wait_for_skill({
            "question": "Select a skill", "choices": ["hold", *skills], "timeout_s": 5,
            "context": {}, "images": {"front": "camera-payload"},
        }, lambda: not episode.active)
        on_progress({"rollout": {"state": "running", "skill": skill}})
        _wait(lambda: not episode.active)
        return {"finished": True, "attempts": [{"skill": skill}] if skill else []}

    monkeypatch.setattr(execute, "run_episode", rollout)
    gateway = _gateway(port, tmp_path, continuous=True)
    gateway.start({"right": np.array(HOME)})
    try:
        with Session.attach(server.agent.path, model="operator", timeout_s=3) as client:
            offer = next(client.events())
            current = server.inspection()["current"]
            assert current["agent_mode"] == "continuous" and current["agent_model"] == "operator"
            assert current["profile"] == "wave" and current["skill"] is None
            pending, = current["decisions"]
            assert pending["status"] == "pending" and pending["default"] is None
            assert "images" not in pending
            offer.respond("wave")
            assert _wait(lambda: server.inspection()["current"]["skill"] == "wave")
            gateway.end("stopped")
            assert client.observe()["type"] == "end"
    finally:
        gateway.close()
    assert _wait(lambda: server.current is None)
    last = server.inspection()["last_run"]
    assert last["launch_id"] == current["launch_id"] and last["agent_model"] == "operator"
    answered, = last["decisions"]
    assert answered["id"] == pending["id"] and answered["selected"] == "wave"


def test_program_snapshot_and_report_share_the_launch_inputs(server, repo):
    import hashlib
    from dfc_skill_server.isolated import program_rig
    from dfc_skill_server.rig import Rig
    from dual_flexiv_control.layout import DFCStateActionLayout

    launch = server.resolve("wave", {})
    (repo / "skills" / "demo.py").write_text("broken dirty file")
    server.calibration.write_text("{}")
    rig = Rig(DFCStateActionLayout.bimanual_qpos(), parameters=launch.parameters, skills=launch.skills)
    isolated = program_rig(rig, "image", launch.calibration)
    inputs = isolated.skills.inputs()
    assert inputs["skills/demo.py"].decode() == DEMO
    assert isolated.skills.digest() == launch.skills.digest()
    assert json.loads(inputs["workspace.json"]) == RIG_CALIBRATION
    assert isolated.parameters["T_base_camera"] == RIG_CALIBRATION["T_base_camera"]
    assert rig.skills is launch.skills

    source = 'def run(robot):\n    yield from robot.handoff("check")'
    digest = hashlib.sha256(source.encode()).hexdigest()
    name = "program-" + digest[:12]
    attempt = {"skill": name, "source_sha": digest[:12], "program_sha256": digest}
    report = {"launch_id": "example", "agent_mode": "continuous", "agent_model": "test",
              "attempts": [attempt], "programs": {name: source}}
    server._record("example-run", {}, launch, report, time.time(), execute.jsonable)
    folder = server.runs_dir / "example"
    saved = json.loads((folder / "report.json").read_text())
    assert saved["attempts"][0]["program_sha256"] == digest
    assert (folder / f"{name}.source.py").read_text() == source
    assert "programs" not in saved and len(server.ledger.records(name)) == 1


@pytest.mark.parametrize("write_failure", [False, True])
def test_target_rejection_then_agent_detach_keeps_fault_report(server, monkeypatch, write_failure):
    """Simulate the decision peer disappearing before the server finalizes the failed run."""
    from dfc_skill_server.designs import DesignStore

    server.agent_image = "test-worker"
    profile = server.resolve("wave", {})
    launch_id = "a" * 32
    reject = "right: workspace gate: would come within 5 mm of the table"
    error = f"RuntimeError: the service rejected a target: {reject}"
    status = {"accepted": 200, "rejected": 1, "last_reject": reject}

    def choose(raw):
        with server.agent.lock:
            server.agent.active.receive({"type": "choice", "id": json.loads(raw)["id"], "choice": "wave"})

    headers = SimpleNamespace(get_all=lambda key: ["1"] if key == "X-DFC-Agent-Memories" else [])
    peer = SimpleNamespace(request=SimpleNamespace(headers=headers), send=choose, close=lambda: None)
    server.agent.peer = peer

    def rejected(episode, rig, *, decisions, **kwargs):
        request = {"question": "What next?", "choices": ["hold", "wave"], "context": {},
                   "images": {}, "timeout_s": 2, "default": None}
        assert decisions.ask(request, lambda: False, peer=peer, tool=lambda *_: None, designs=True) == "wave"
        with server.agent.lock:
            server.agent.peer = None
            decisions.detach()
        assert not decisions.memories_enabled
        return {"error": error, "status": status, "finished": False, "end_reason": "error",
                "attempts": [{"skill": "wave", "outcome": "interrupted", "start_row": 0,
                              "end_row": 17, "error": error}]}

    attempts = []
    save = DesignStore.remember_failure

    def record_failure(store, report):
        attempts.append((server.agent.active, report["launch_id"]))
        if write_failure:
            raise OSError("memory storage unavailable")
        save(store, report)

    monkeypatch.setattr(DesignStore, "remember_failure", record_failure)
    monkeypatch.setattr(execute, "run_episode", rejected)
    server._run(SimpleNamespace(active=False), {}, "test-run", profile, SimpleNamespace(skills=profile.skills),
                launch_id, server.agent, "test_rig", {})

    assert attempts == [(None, launch_id)]
    report = json.loads((server.runs_dir / launch_id / "report.json").read_text())
    assert report["error"] == error and report["status"] == status
    assert report["attempts"][0]["error"] == error
    assert report["memory_scope"]["rig"] == "test_rig" and report["memory_scope"]["profile"] == "wave"
    assert report["decisions"][0]["status"] == "accepted"
    assert server.ledger.records("wave")[0]["error"] == error
    notes = server._design_store("test_rig", profile, read_only=True).memories()
    if write_failure:
        assert not notes
    else:
        note, = notes
        assert note["key"] == "system.last_failure" and note["launch_id"] == launch_id
        assert "wave" in note["text"] and "5 mm" in note["text"]


def test_design_inspection_reloads_revisions_and_archives_executed_sources(server, repo):
    server.agent_image = "test-worker"
    assert server.inspection()["saved_skills"] == {}
    profile = server.resolve("wave", {})
    storage = server._design_store("test_rig", profile)
    source1 = "def run(robot):\n    yield from robot.hold(.01)"
    source2 = source1.replace(".01", ".05")
    first = storage.save("scan", source=source1, summary="Inspect")
    second = storage.save("scan", source=source2, revision=1)
    fresh = SkillServer(server.runtime_dir, skills_dir=repo / "skills", rig="test_rig",
                        calibration_file=lambda *args: str(server.calibration))
    fresh.agent_image = "test-worker"
    snapshot = fresh.inspection()["saved_skills"]
    assert snapshot["wave"]["scan"]["revision"] == 2
    assert "source" not in snapshot["wave"]["scan"]
    attempts = [{"skill": "scan", "design_revision": record["revision"], "program_sha256": record["digest"]}
                for record in (first, second)]
    report = {"launch_id": "saved", "agent_mode": "continuous", "agent_model": "test",
              "attempts": attempts, "programs": {"scan-r1": source1, "scan-r2": source2}}
    fresh._record("rollout", {}, profile, report, time.time(), execute.jsonable)
    assert (fresh.runs_dir / "saved/scan-r1.source.py").read_text() == source1
    assert (fresh.runs_dir / "saved/scan-r2.source.py").read_text() == source2
    assert [a["design_revision"] for a in fresh.ledger.records("scan")[0]["attempts"]] == [1, 2]


def test_selective_model_prewarm(monkeypatch):
    from dfc_skill_server.server import _prewarm
    from dual_flexiv_control.tools import Molmo, SAM3, ToolLibrary

    calls = []

    def capture(req, timeout):
        calls.append((req.get_method(), req.full_url, timeout))
        raise ConnectionRefusedError

    monkeypatch.setattr("urllib.request.urlopen", capture)
    tools = ToolLibrary()
    tools.register("sam3", SAM3("http://127.0.0.1:28091", timeout_s=15))
    tools.register("molmo", Molmo())
    _prewarm(tools, "unknown molmo sam3")
    assert calls == [("POST", "http://127.0.0.1:28091/warmup", 15)]
