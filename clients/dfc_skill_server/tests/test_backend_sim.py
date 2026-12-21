"""A program checked against a backend on the host: rows out, streams back, its own clock.

No simulator, Docker or robot here: the backend is a few lines in a thread on
the other end of a socket pair, as the host's table is to a worker.
"""

import json
import socket
import threading

import numpy as np
import pytest

from dfc_skill_server import backend_sim, sim_trials
from dfc_skill_server.execute import preflight
from dfc_skill_server.rig import Rig
from dfc_skill_server.sim_sensors import SimSensors
from dfc_policy_client import StreamInfo
from dual_flexiv_control.policy.code import SkillLibrary
from dual_flexiv_control.sandbox import receive, send

Q = np.array([.6, -.5, .3, 1.1, .7, .8, -.2])
RATE = 100.


class Host:
    """What a table backend does, without a table: the arm is wherever it was last sent."""

    def __init__(self, sock, *, start_rows=0, refuse_below=None):
        self.sock, self.rows, self.refuse_below = sock, start_rows, refuse_below
        self.q, self.grip = Q.copy(), 0.
        self.steps, self.draws, self.stamp_reads = [], 0, 0
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def streams(self):
        return {"right/q": self.q.tolist(), "right/dq": [0.] * 7, "right/wrench_world": [0.] * 6,
                "right/gripper": [.1 * (1 - self.grip), 20. * self.grip, 0.]}

    def reply(self, message):
        op = message["op"]
        if op == "start":
            return {"t_ns": round(self.rows * 1e9 / RATE), "streams": self.streams(),
                    "on_demand": {"cam/static/depth": {"shape": [4, 6], "dtype": "float32", "rate_hz": 2., "capacity": 8}}}
        if op == "step":
            self.steps.append(message)
            q = np.array(message["q"]["right"])
            if self.refuse_below is not None and q[3] < self.refuse_below:
                return {"refused": "right: workspace gate: the right arm's link5 and the table would touch"}
            self.q, self.grip = q, message["gripper"].get("right", self.grip)
            self.rows += 1
            return {"streams": self.streams()}
        if op == "samples":
            assert message["name"] == "cam/static/depth"
            frame = int(self.rows / RATE * 2.)  # the newest moment the camera was due
            reply = {"t_ns": [round(frame / 2. * 1e9)], "seq": [frame]}
            if message["payload"]:
                self.draws += 1
                reply["data"] = np.full((1, 4, 6), frame, dtype=np.float32).tobytes()
            else:
                self.stamp_reads += 1
            return reply
        if op == "metrics":
            return {"rows": self.rows}
        raise ValueError(f"unknown backend request {op!r}")

    def serve(self):
        try:
            while True:
                message = receive(self.sock, timeout=30)
                if message.get("type") != "backend":
                    return
                try:
                    send(self.sock, {"backend": self.reply(message)})
                except ValueError as exc:
                    send(self.sock, {"backend_error": str(exc)})
        except (RuntimeError, OSError, TimeoutError):
            pass


@pytest.fixture
def ends():
    ours, theirs = socket.socketpair()
    yield ours, theirs
    ours.close()
    theirs.close()


def rig():
    return Rig.from_config("bimanual", ["right"], parameters={}, skills=SkillLibrary(load=False), rate_hz=RATE)


def run(tmp_path, ends, source, held, **host):
    worker, far = ends
    backend = Host(far, **host)
    program = tmp_path / "program.py"
    program.write_text(source)
    options = {"held": held, "home": {}, "stop_after_rows": 5000, "max_seconds": 50.}
    report = backend_sim.run(rig(), {"task": ""}, program, options, {"static/depth": "cam/static/depth",
                                                                    "wrist_right/depth": "cam/wrist_right/depth"},
                             worker, threading.Lock())
    return report, backend


def held():
    return {"q": {"right": Q.tolist()}, "gripper": None, "gripper_force": None}


def test_rows_go_out_and_the_backends_streams_come_back(tmp_path, ends):
    source = """
def run(robot):
    q = robot.q("right")
    for i in range(50):
        q[3] -= .002
        yield robot.action({"right": q})
    yield from robot.hold(.25, gripper={"right": 1.})
    history = robot.sensors.last("right/q", 1000)
    robot.results["samples"] = int(history.n)
    robot.results["first"], robot.results["last"] = float(history.data[0, 3]), float(history.data[-1, 3])
    robot.results["span_s"] = float((history.t_ns[-1] - history.t_ns[0]) / 1e9)
    robot.results["measured"] = float(robot.q("right")[3])
    robot.results["width"] = robot.gripper_width("right")
    robot.results["jaw"] = robot.sensors.last("right/gripper", 1).newest.tolist()
"""
    report, backend = run(tmp_path, ends, source, held())
    assert report["ok"], report
    assert report["rows"] == 75 == backend.rows and report["simulation"] == {"rows": 75}
    results = report["results"]
    # One sample at the start and one per row, a period apart on the backend's clock.
    assert results["samples"] == 76 and results["span_s"] == pytest.approx(.75)
    assert results["first"] == pytest.approx(Q[3]) and results["last"] == pytest.approx(Q[3] - .1)
    assert results["measured"] == pytest.approx(Q[3] - .1)
    assert results["width"] == pytest.approx(0.) and results["jaw"] == pytest.approx([0., 20., 0.])
    # A gripper the program has not commanded is not sent: the backend leaves it as it is.
    assert all(step["gripper"] == {} for step in backend.steps[:50])
    assert all(step["gripper"] == {"right": 1.} for step in backend.steps[50:])


def test_a_camera_is_made_only_when_the_program_reads_it(tmp_path, ends):
    source = """
def run(robot):
    yield from robot.hold(1.26)
    stamps = robot.sensors.timestamps("cam/static/depth", 1)
    robot.results["stamp_s"] = float(stamps[-1] / 1e9)
    depth = robot.sensors.image("cam/static/depth")
    robot.results["shape"], robot.results["value"] = list(depth.shape), float(depth[0, 0])
    robot.results["age_s"] = float(robot.sensors.latest("cam/static/depth").age_s())
    robot.results["stream"] = float(robot.stream("static/depth", max_age_s=.5)[0, 0])
    robot.results["stream_age_s"] = float(robot.stream_age("static/depth"))
    try:
        robot.stream("wrist_right/depth")
    except Exception as exc:
        robot.results["wrist"] = str(exc)
    yield from robot.hold(.5)
"""
    report, backend = run(tmp_path, ends, source, held())
    assert report["ok"], report
    results = report["results"]
    # 1.26 s in, the 2 Hz camera's newest frame is the one from 1.0 s: 0.26 s old on the backend's clock.
    assert results["stamp_s"] == pytest.approx(1.0) and results["age_s"] == pytest.approx(.26)
    assert results["shape"] == [4, 6] and results["value"] == 2. == results["stream"]
    assert results["stream_age_s"] == pytest.approx(.26)
    assert "not simulated" in results["wrist"]
    # Read four times and asked for its time twice, the one frame was made and sent once.
    assert backend.rows == 176 and backend.draws == 1 and backend.stamp_reads == 5


def test_a_refused_row_ends_the_program_as_the_gate_would(tmp_path, ends):
    source = """
def run(robot):
    q = robot.q("right")
    while True:
        q[3] -= .002
        yield robot.action({"right": q})
"""
    report, backend = run(tmp_path, ends, source, held(), refuse_below=Q[3] - .0401)
    assert not report["ok"] and report["stage"] == "workspace_gate"
    assert "row 21" in report["error"] and "would touch" in report["error"]
    # The refused row moved nothing: the arm is where the last accepted row put it.
    assert backend.rows == 20 and backend.q[3] == pytest.approx(Q[3] - .04)


def test_a_later_program_starts_on_the_backends_clock_with_the_held_grip(tmp_path, ends):
    source = """
def run(robot):
    yield from robot.hold(.1)
    history = robot.sensors.last("right/q", 100)
    robot.results["first_s"], robot.results["last_s"] = float(history.t_ns[0] / 1e9), float(history.t_ns[-1] / 1e9)
"""
    command = {"q": {"right": Q.tolist()}, "gripper": {"right": 1.}, "gripper_force": {"right": 12.}}
    report, backend = run(tmp_path, ends, source, command, start_rows=4200)
    assert report["ok"], report
    assert report["results"] == pytest.approx({"first_s": 42.0, "last_s": 42.1})
    # The grip the earlier program left is commanded again from the first row, with its force.
    assert backend.steps[0]["gripper"] == {"right": 1.} and backend.steps[0]["gripper_force"] == {"right": 12.}


def test_a_backend_fault_fails_the_check_instead_of_passing_for_a_result(tmp_path, ends):
    worker, far = ends
    backend = Host(far)
    backend.reply = lambda message: (_ for _ in ()).throw(ValueError("the simulated table stopped"))
    with pytest.raises(RuntimeError, match="the simulated table stopped"):
        backend_sim.BackendSimulation(rig(), backend_sim.Link(worker, threading.Lock()), {})


def test_on_demand_streams_join_the_simulated_sensors_without_replacing_any():
    sensors = SimSensors(RATE)
    sensors.append({"right/q": Q})
    info = StreamInfo("cam/static/left", "", 12, 8, "uint8", 30., 0, (2, 2, 3))
    stamps, seq = np.array([0], dtype=np.int64), np.array([0], dtype=np.int64)
    sensors.on_demand(info, lambda k, payload: (np.zeros((1, 12), dtype=np.uint8), stamps, seq))
    assert sensors.streams.names() == ["cam/static/left", "right/q"]
    assert sensors.streams.image("cam/static/left").shape == (2, 2, 3)
    with pytest.raises(ValueError, match="already exists"):
        sensors.on_demand(info, lambda k, payload: None)
    with pytest.raises(ValueError, match="already exists"):
        sensors.on_demand(StreamInfo("right/q", "", 7, 8, "float64", RATE, 0, (7,)), lambda k, payload: None)


def test_skills_from_a_folder_and_the_order_a_sequence_runs_in(tmp_path):
    (tmp_path / "edges.r47.py").write_text("def run(robot):\n    yield from robot.hold(.1)\n")
    (tmp_path / "edges.r48.py").write_text("def run(robot):\n    yield from robot.hold(.2)\n")
    (tmp_path / "crown.py").write_text("def run(robot):\n    yield from robot.hold(.3)\n")
    (tmp_path / "top.json").write_text(json.dumps(["edges", "crown"]))
    (tmp_path / "build.r3.json").write_text(json.dumps(["edges", "top", "crown"]))
    (tmp_path / "notes.txt").write_text("not a skill")
    found = sim_trials.folder_definitions(tmp_path)
    assert sorted(found) == ["build", "crown", "edges", "top"]
    assert found["edges"]["revision"] == 48 and ".2" in found["edges"]["source"] and found["crown"]["revision"] == 0
    programs = sim_trials.plan("build", found.__getitem__)
    assert [(p["name"], p["revision"]) for p in programs] == [("edges", 48), ("edges", 48), ("crown", 0), ("crown", 0)]
    assert all(set(p) == {"name", "revision", "digest", "source"} for p in programs)
    found["loop"] = {"name": "loop", "revision": 1, "digest": "", "steps": ["build", "build", "build"]}
    with pytest.raises(ValueError, match="at most eight"):
        sim_trials.plan("loop", found.__getitem__)
    with pytest.raises(KeyError):
        sim_trials.plan("missing", found.__getitem__)
