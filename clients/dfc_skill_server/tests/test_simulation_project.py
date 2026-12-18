"""Offline check-worker integration with synthetic snapshots and trusted test fixtures."""

import json
import sys

import numpy as np
import pytest

from dfc_skill_server import simulation_project as project, tool_docs, worker
from dfc_skill_server.rig import Rig
from dual_flexiv_control.policy.code import SkillLibrary


@pytest.fixture
def check(tmp_path, monkeypatch):
    skills = SkillLibrary(load=False)
    rig = Rig.from_config("bimanual", ["right"], skills=skills)
    q = [.6, -.5, .3, -1.1, .7, .8, -.2]
    job = {"seed": {"q": {"right": q}, "gripper": {"right": .5}, "gripper_force": {}},
           "rig": "bimanual", "sides": ["right"], "actions": rig.layout.action_names,
           "rate_hz": 100, "max_joint_vel": .5, "rows": 10, "cameras": [], "depth": {},
           "digest": skills.digest(), "parameters": {}}
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker.model_rpc, "worker_query", lambda *args: pytest.fail("unexpected host model RPC"))
    obs = {"observation.state": np.array(q), "observation.gripper.right": .05,
           "observation.wrench.right": np.full(6, 500.)}
    np.savez(tmp_path / "observation.npz", **obs)

    def run(files, *, skill=None, parameters=None, **kwargs):
        if skill is not None:
            (tmp_path / "program.py").write_text(skill)
        job.update(parameters=parameters or {}, simulation={"files": files, **kwargs})
        (tmp_path / "check.json").write_text(json.dumps(job))
        result = worker.check(skills, sock=object())
        assert result["project_version"] == 1 and result["continuous_version"] == 2
        assert result["image"].startswith(b"\xff\xd8\xff")
        assert not any(key.startswith("dual_flexiv_control.simulation_") for key in sys.modules)
        return result

    return run


def test_project_hash_and_file_validation():
    files = {**project.template_files("empty"), "data.json": "[]"}
    assert project.digest(files) == project.digest(dict(reversed(files.items())))
    assert project.digest(files) != project.digest({**files, "data.json": "[1]"})
    for invalid in ({}, {**files, "../foo.py": "pass"}, {**files, "big.obj": "é" * 131072}):
        with pytest.raises(ValueError):
            project.digest(invalid)
    with pytest.raises(ValueError):
        project.template_files("unknown")


def test_empty_template_advances_skill_and_simulated_streams(check):
    result = check(project.template_files("empty"), skill="""
def run(robot):
    yield from robot.hold(.02)
    robot.results["samples"] = streams.last("right/q", 6).n
""", experiment='result = {"steps": sim.ticks, "reading": sim.state[0]}')
    assert result["ok"], result
    assert result["results"] == {"samples": 3}
    assert result["simulation"]["experiment"] == {"steps": 2, "reading": pytest.approx(.6)}


def test_custom_project_can_use_relative_imports_assets_and_feedback(check):
    source = """
from .object_model import Model

def build(rig, obs, held, blocks, sensors):
    assert "observation.wrench.right" not in obs
    return Model()
"""
    model = """
import json
from pathlib import Path
import numpy as np

class Model:
    def advance(self, commands, robot, obs):
        obs["observation.wrench.right"] = np.full(6, self.metrics()["force"])

    def metrics(self):
        return json.loads(Path(__file__).with_name("contact.json").read_text())

    def image(self):
        return np.full((24, 24, 3), 45, np.uint8)
"""
    files = {"simulator.py": source, "object_model.py": model, "contact.json": '{"force": 3.2}'}
    preview = check(files)
    assert preview["ok"] and preview["rows"] == 0 and preview["simulation"] == {"force": 3.2}
    result = check({**files, "contact.json": '{"force": 7.8}'}, skill="""
def run(robot):
    yield from robot.hold(.01)
    robot.results["force"] = robot.wrench("right")[0]
""")
    assert result["ok"], result
    assert result["rows"] == 1 and result["results"]["force"] == pytest.approx(7.8)


@pytest.mark.parametrize("source,experiment,reason", [
    ("!", None, "SyntaxError"),
    ("def build(*a): return None", None, "must return a simulation"),
    ("raise ValueError('x' * 10000)", None, "ValueError"),
    ("def build(*a):\n    raise SystemExit(1)", None, "simulator.py:2 SystemExit"),
    (None, "pass", "must set result"),
    (None, "result = {}\n1/0", "<experiment>:2 ZeroDivisionError"),
    (None, "result={'x': np.nan}", "JSON"),
    (None, "result={'x': 'a' * 65536}", "64 KiB"),
])
def test_bad_project_returns_bounded_error(check, source, experiment, reason):
    files = {"simulator.py": source} if source else project.template_files("empty")
    result = check(files, **({"experiment": experiment} if experiment else {}))
    assert not result["ok"] and result["simulation"] == {}
    assert reason in result["error"] and len(result["error"]) <= 3000


@pytest.mark.parametrize("registration", ["provided", "static_rgb"])
def test_jenga_project_full_poses_and_local_dynamics(check, registration):
    pytest.importorskip("mujoco")
    files = project.template_files("jenga")
    assert {"manipulation.py", "registration.py", "simulator.py"} <= files.keys()
    table = np.eye(4)
    table[2, 3] = -2.
    parameters = {"table": {"pose": table.tolist(), "size": [1.6, .96, .1]},
                  "T_flange_tcp": np.eye(4).tolist(), "gripper_max_open_m": .1,
                  "side": "right", "block_size_m": [.15, .05, .03]}
    pose = [0., 0., .025, .5**.5, .5**.5, 0., 0.]
    blocks = [pose]
    if registration == "static_rgb":
        # The detector returns a NumPy array, whose truth value is ambiguous.
        files["registration.py"] = f"import numpy as np\ndef detect_blocks(*args): return np.array({blocks})"
        blocks = None
    result = check(files, blocks=blocks, parameters=parameters,
                   skill="def run(robot):\n    yield from robot.hold(.02)")
    assert result["ok"], result
    metrics = result["simulation"]
    assert metrics["initial_xyz_wxyz"][0] == pytest.approx(pose)
    assert metrics["dynamics"]["right"]["backend"] == "rizon_urdf"
    assert metrics["registration"] == registration


def test_legacy_image_does_not_advertise_project_support(monkeypatch):
    monkeypatch.setattr(tool_docs, "_reference", lambda image: {"topics": {"simulate": {}}})
    assert not tool_docs.project_available("old")
    monkeypatch.setattr(tool_docs, "_reference", lambda image: {"topics": tool_docs.reference()})
    assert tool_docs.project_available("new")
    assert "simulation_project" in tool_docs.lookup("new")["topics"]
