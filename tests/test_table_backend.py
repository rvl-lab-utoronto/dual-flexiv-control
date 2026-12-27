"""The simulated table as a backend of the rig interface: a real table, stepped on its own time.

Needs RoboSimStudio (``~/dfc-sim/.venv``); nothing else runs: no session, no worker, no clock.
"""

import copy
import json
import shutil

import numpy as np
import pytest

from dual_flexiv_control import rig_interface
from dual_flexiv_control.real2sim import table_backend, tower_world
from dual_flexiv_control.real2sim.table_backend import InterfaceMismatch, TableBackend

try:
    tower_world.sim_python()
    SIMULATOR = True
except tower_world.SimulatorMissing:
    SIMULATOR = False
needs_simulator = pytest.mark.skipif(not SIMULATOR, reason="RoboSimStudio is not installed (~/dfc-sim/.venv)")

PARAMETERS = {
    "side": "right", "left_camera": "left", "right_camera": "right", "image_size": [1280, 720], "baseline_m": .12,
    "gripper_max_open_m": .1, "block_size_m": [.15, .05, .03],
    "T_flange_tcp": [[1., 0, 0, 0], [0, 1., 0, 0], [0, 0, 1., .19], [0, 0, 0, 1]],
    "K": [[990., 0, 667.], [0, 990., 344.], [0, 0, 1]],
    "T_base_camera": [[-.0061, -.7071, .7071, .1394], [-.7071, -.4969, -.5031, .3449],
                      [.7071, -.5031, -.4969, -.0522], [0, 0, 0, 1]],
    "table": {"pose": [[.0001, .9999, -.0134, .6507], [-.7104, .0095, .7037, .0069],
                       [.7038, .0095, .7104, -.3079], [0, 0, 0, 1]], "size": [1.6, .96, .1]},
}
RATE = 100.


@pytest.fixture(scope="module")
def interface(tmp_path_factory):
    runtime = tmp_path_factory.mktemp("runtime")
    (runtime / "calibrations").mkdir()
    (runtime / "calibrations" / "static_stereo.json").write_text(json.dumps(
        {**PARAMETERS, "calibration_sources": {"static": "a test"}}))
    return rig_interface.load("bimanual", runtime)


def blocks():
    """Three blocks lying flat at the site, where the task builds."""
    u, v = tower_world.site(PARAMETERS)
    return [[u + dx, v, .015, 1., 0., 0., 0.] for dx in (-.08, 0., .08)]


def table(interface, **options):
    return TableBackend(interface, PARAMETERS, blocks(), sides=["left", "right"], rate_hz=RATE, **options)


def rows(backend, count, joint=3, step=-.002, gripper=None):
    q = {side: np.array(value) for side, value in backend.held()["q"].items()}
    reply = None
    for _ in range(count):
        q["right"][joint] += step
        reply = backend.serve({"op": "step", "q": {side: value.tolist() for side, value in q.items()},
                               "gripper": gripper or {}, "gripper_force": {}})
        assert "streams" in reply, reply
    return q, reply


def test_a_stream_the_rig_declares_otherwise_stops_the_backend_before_anything_starts(interface, monkeypatch):
    started = []
    monkeypatch.setattr(table_backend.subprocess, "Popen", lambda *a, **k: started.append(a) or 1 / 0)
    wrong = copy.deepcopy(interface)
    wrong["streams"]["cam/static/depth"]["shape"] = [360, 640]
    with pytest.raises(InterfaceMismatch, match="cam/static/depth"):
        TableBackend(wrong, PARAMETERS, blocks(), sides=["left", "right"], rate_hz=RATE)
    assert not started


@needs_simulator
def test_rows_move_the_arm_on_the_tables_own_time_and_streams_are_the_declared_ones(interface):
    backend = table(interface)
    try:
        declared = interface["streams"]
        start = backend.serve({"op": "start"})
        assert start["t_ns"] == 0
        assert set(start["streams"]) | set(start["on_demand"]) == set(backend.supplied) <= set(declared)
        assert all(declared[name]["shape"] == [len(value)] for name, value in start["streams"].items())
        assert start["on_demand"]["cam/static/depth"] == {"shape": [720, 1280], "dtype": "float32", "rate_hz": 2.,
                                                          "capacity": table_backend.FRAMES_KEPT}
        # What the rig declares and this table cannot make is named, never made up.
        assert "cam/wrist_right/depth" in backend.missing and "right/temperature" in backend.missing
        assert not set(backend.missing) & set(backend.supplied)
        assert backend.physics == {"device": "cpu", "control_hz": 100, "physics_hz": 3000}

        q0 = np.array(start["streams"]["right/q"])
        target, reply = rows(backend, 60)
        streams = reply["streams"]
        assert backend.rows == 60 and backend.t_ns == 600_000_000
        assert backend.serve({"op": "metrics"})["seconds"] == pytest.approx(.6)
        # The arm follows its target with the lag of a driven joint, and the other arm stays put.
        moved = np.array(streams["right/q"])
        # Behind its target by what the rig's arm would be, and no more.
        assert moved[3] < q0[3] - .08 and .01 < abs(moved[3] - target["right"][3]) < .04
        assert np.allclose(streams["left/q"], start["streams"]["left/q"], atol=2e-3)
        assert streams["right/dq"][3] < -.1 and np.isfinite(streams["right/tau"]).all()
        assert streams["left/gripper"] == [0., 0., 0.]  # this rig's left arm has no jaw on the table
        assert backend.held()["q"]["right"] == pytest.approx(target["right"].tolist())
        # The jaw stays as the table had it until a row commands it, then opens toward the command.
        assert streams["right/gripper"][0] == pytest.approx(0., abs=1e-3) and backend.held()["gripper"] is None
        _, reply = rows(backend, 40, step=0., gripper={"right": 0.})
        # .4 s on: a third of a second of waiting, as the rig's jaw does, and the first millimetres.
        assert .003 < reply["streams"]["right/gripper"][0] < .02 and backend.held()["gripper"] == {"right": 0.}

        # Cameras: frames are due at their rates on the table's clock, and drawn only when read.
        stamps = backend.serve({"op": "samples", "name": "cam/static/left", "count": 3, "payload": False})
        assert stamps["seq"] == [28, 29, 30] and stamps["t_ns"][-1] == 1_000_000_000 and "data" not in stamps
        depth = backend.serve({"op": "samples", "name": "cam/static/depth", "count": 1, "payload": True})
        assert depth["seq"] == [2] and depth["t_ns"] == [1_000_000_000]
        image = np.frombuffer(depth["data"], dtype=np.float32).reshape(720, 1280)
        seen = image[np.isfinite(image)]
        assert seen.size > image.size // 2 and .2 < seen.min() and seen.max() < 2.
        with pytest.raises(KeyError):
            backend.serve({"op": "samples", "name": "cam/wrist_right/depth", "count": 1, "payload": False})
    finally:
        backend.close()


@needs_simulator
def test_a_row_the_gate_refuses_moves_nothing_and_the_same_rows_give_the_same_table(interface):
    class Gate:
        def __init__(self):
            self.refuse, self.asked = False, []

        def check(self, q, previous):
            self.asked.append((q, previous))
            return "right: workspace gate: the right arm's link5 and the table would touch" if self.refuse else None

        def close(self):
            pass

    finals = []
    for _ in range(2):
        backend = table(interface)
        try:
            backend.gate = gate = Gate()
            gate.rig_sides = list(backend.sides)
            target, reply = rows(backend, 25)
            # The gate sees each target with the last accepted one, as the control service's does.
            assert len(gate.asked) == 25 and gate.asked[-1][0]["right"][3] == pytest.approx(target["right"][3])
            assert gate.asked[-1][1]["right"][3] == pytest.approx(target["right"][3] + .002)
            # A row that repeats the targets just passed is not asked again, and still moves the clock.
            same = {"op": "step", "q": {side: q.tolist() for side, q in target.items()},
                    "gripper": {}, "gripper_force": {}}
            assert "streams" in backend.serve(same) and len(gate.asked) == 25 and backend.rows == 26
            backend.rows -= 1  # leave the count as the checks below expect it
            gate.refuse = True
            refused = backend.serve({"op": "step", "q": {"right": (target["right"] - .01).tolist(),
                                                         "left": target["left"].tolist()},
                                     "gripper": {}, "gripper_force": {}})
            assert "would touch" in refused["refused"] and backend.rows == 25
            assert backend.held()["q"]["right"] == pytest.approx(target["right"].tolist())
            assert backend.serve({"op": "metrics"})["refused"] == refused["refused"]
            backend.hold(.5)
            assert backend.rows == 75
            finals.append((backend.blocks, backend.serve({"op": "start"})["streams"]["right/q"]))
        finally:
            backend.close()
    assert finals[0] == finals[1]  # no clock and no chance in it: the same rows give the same table


@needs_simulator
@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="the contact estimate runs on the GPU engine")
def test_an_arm_on_its_way_through_the_air_reads_next_to_no_contact(interface):
    backend = table(interface, device="cuda", contact=True)
    read, whole = [], backend.arms["right"].contact
    backend.arms["right"].contact = lambda *a: read.append(whole(*a)) or read[-1]
    try:
        backend.serve({"op": "start"})
        rows(backend, 60)
    finally:
        backend.close()
    assert max(np.linalg.norm(load[:3]) for load in read) < 5.
