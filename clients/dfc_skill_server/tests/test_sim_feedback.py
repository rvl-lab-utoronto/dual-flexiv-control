"""A generator acts on the loads from an actual virtual grasp."""

import numpy as np
import pytest

pytest.importorskip("mujoco")

from dfc_skill_server.execute import preflight
from dfc_skill_server.rig import Rig
from dfc_skill_server.sim_sensors import SimSensors
from dual_flexiv_control.policy.code import SkillLibrary
from dual_flexiv_control.real2sim.dynamics import controller_world_from_base
from dual_flexiv_control.real2sim.manipulation import Simulation
from dual_flexiv_control.tools.kinematics import ArmKinematics


def test_skill_senses_block_and_releases_it():
    q = np.array([.6, -.5, .3, -1.1, .7, .8, -.2])
    flange = ArmKinematics().fk(q)
    # Arrange a test tabletop with its Y axis along the opening jaws and
    # a lightly held block 10 cm above it. The grasp is 1 cm off-center.
    grasp = np.eye(4)
    grasp[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
    grasp[:3, 3] = flange[:3, 3] + flange[:3, 2] * .190
    table = np.linalg.inv(controller_world_from_base("right"))
    grasp[:3, :3] = table[:3, :3] @ grasp[:3, :3]
    table[:3, 3] = grasp[:3, 3] - table[:3, 2] * .150
    params = dict(T_flange_tcp=np.linalg.inv(flange) @ grasp, side="right",
                  table=dict(pose=table, size=[1.6, .96, .1]),
                  gripper_max_open_m=.1, block_size_m=[.15, .05, .03])
    rig = Rig.from_config("bimanual", ["right"], parameters=params, skills=SkillLibrary(load=False))
    obs = {"observation.state": q, "observation.gripper.right": .0497,
           "observation.wrench.right": np.full(6, 75.), "observation.gripper_force.right": 75.}
    held = {"q": {"right": q}, "gripper": {"right": 1.}, "gripper_force": {"right": 6.}}
    writer = SimSensors(rig.rate_hz)
    sim = Simulation(rig, obs, held, [[.01, 0., .1, 0.]], sensors=writer)
    source = """
def run(robot):
    for _ in range(30):
        yield from robot.hold(.01)
        f = robot.wrench("right")
        if robot.grip_force("right") > 5. and abs(f[2] + 1.1772) < .01:
            robot.results["weight"] = -f[2]
            assert np.allclose(f, streams.value("right/wrench_world"))
            assert np.array_equal(robot.wrench_tcp_j7("right"), streams.value("right/wrench_tcp"))
            assert np.linalg.norm(robot.wrench_tcp_j7("right")[:3]) > 1.
            assert np.allclose(robot.model.jacobian("right", link="tool").T @ f, streams.value("right/tau_ext"))
            assert np.allclose(streams.value("right/tau") + streams.value("right/tau_ext"),
                               robot.model.gravity("right"))
            yield from robot.hold(.5, gripper=0.)
            robot.results["released"] = robot.grip_force("right") == 0. and not np.any(robot.wrench("right"))
            return
    raise RuntimeError("never sensed the load")
"""
    report = preflight(rig, source, "trial.py", obs, held=held, simulation=sim,
                       sensors=writer.streams, model_query=sim.query)
    assert report["ok"], report
    assert report["results"]["weight"] == pytest.approx(.12 * 9.81, abs=.01)
    assert report["results"]["released"] and sim.world.blocks[0, 2] < .016
    assert not writer.streams.has("right/temperature")
    assert writer.streams.last("right/wrench_world", 200).n == report["rows"] + 1


def test_bimanual_rollout_keeps_independent_backends_and_aligned_ticks():
    from dual_flexiv_control.tools.rig_model import base_in_mount

    table = np.linalg.inv(base_in_mount("right"))
    table[:3, 3] -= table[:3, 2]
    params = dict(T_flange_tcp=np.eye(4), side="right", table=dict(pose=table, size=[2., 2., .1]),
                  gripper_max_open_m=.1, block_size_m=[.15, .05, .03])
    rig = Rig.from_config("bimanual", ["left", "right"], parameters=params, skills=SkillLibrary(load=False))
    q = {side: np.zeros(7) for side in rig.sides}
    obs = {"observation.state": rig.pack_q(q), "observation.gripper.right": .06}
    held = {"q": q, "gripper": {}, "gripper_force": {}}
    writer = SimSensors(rig.rate_hz)
    calls = []

    def predict(side, req):
        calls.append(side)
        if side == "right":
            raise RuntimeError("model unavailable")
        if req["fields"] == ["T"]:
            raise RuntimeError("no T binding")
        fields = dict(g=np.full(7, 2.), c=np.zeros(7), M=np.eye(7),
                      J=np.eye(6, 7), dJ=np.zeros((6, 7)))
        return {key: fields[key] for key in req["fields"]}

    sim = Simulation(rig, obs, held, [], sensors=writer, model_query=predict)
    source = """
def run(robot):
    yield from robot.hold(.1)
    for side in robot.sides:
        assert np.allclose(streams.value(side + "/tau"), robot.model.gravity(side))
        assert np.allclose(robot.wrench(side), 0.)
        assert np.array_equal(robot.wrench_tcp_j7(side), streams.value(side + "/wrench_tcp"))
"""
    report = preflight(rig, source, "trial.py", obs, held=held, simulation=sim,
                       sensors=writer.streams, model_query=sim.query)
    assert report["ok"], report
    assert sim.arms["left"].report["backend"] == "flexiv_rdk"
    assert sim.arms["right"].report["backend"] == "rizon_urdf"
    assert calls.count("right") == 1
    assert not np.allclose(writer.streams.value("left/tau"), writer.streams.value("right/tau"))
    np.testing.assert_array_equal(writer.streams.timestamps("left/tau", 11),
                                  writer.streams.timestamps("right/ft_sensor_raw", 11))
