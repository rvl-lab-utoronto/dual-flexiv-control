"""Numerical RDK bridge, load frames and model selection without any hardware."""

import numpy as np
import pytest

from dual_flexiv_control.real2sim.dynamics import ArmDynamics
from dual_flexiv_control.tools.kinematics import ArmKinematics

SERIAL = "Rizon4s-062837"
ZERO = np.zeros(7)


def prediction(side, request):
    if request["fields"] == ["T"]:
        raise RuntimeError("T unavailable in this binding")
    assert side == "right" and request["link"] == "flange"
    assert request["q"] == ZERO.tolist()
    values = dict(g=np.arange(7.), M=np.eye(7) * 2, c=np.ones(7) * .2,
                  J=np.eye(6, 7), dJ=np.zeros((6, 7)))
    return {key: values[key].tolist() for key in request["fields"]}


@pytest.mark.parametrize("frame", ["local", "world"])
def test_moment_shift_from_grasp_to_rdk_tcp_and_flange(frame):
    table = np.eye(4)
    table[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    flange = table.copy()
    grasp = np.eye(4)
    grasp[2, 3] = .190
    arm = ArmDynamics("right", None, grasp, table, .01, serial=SERIAL, wrench_frame=frame,
                      model_query=prediction)
    # Table Y is base X. The table moment rotates to base Y. A 10 N
    # load has a further 4 cm lever at the RDK tool and 19 cm at the flange.
    contact = np.array([0., 10., 0., -.2, 0., 0.])
    state = arm.sample(ZERO, ZERO, ZERO, flange, contact)
    assert arm.report["backend"] == "flexiv_rdk"
    np.testing.assert_allclose(state["wrench_world"], [10., 0., 0., 0., .6, 0.])
    np.testing.assert_allclose(state["wrench_tcp"], [0., -10., 0., .6, 0., 0.])
    alias = "wrench_tcp" if frame == "local" else "wrench_world"
    np.testing.assert_array_equal(state["wrench"], state[alias])
    np.testing.assert_array_equal(state["wrench_tcp_raw"], state["wrench_tcp"])
    np.testing.assert_array_equal(state["wrench_world_raw"], state["wrench_world"])
    external = np.array([10., 0., 0., 0., 2.1, 0., 0.])
    np.testing.assert_allclose(state["tau_ext"], external)
    np.testing.assert_allclose(state["tau_interact"], external)
    np.testing.assert_allclose(state["tau"], np.arange(7.) + .2 - external)
    np.testing.assert_array_equal(state["tau_dot"], ZERO)
    unloaded = arm.sample(ZERO, ZERO, ZERO, flange, np.zeros(6))
    np.testing.assert_allclose(unloaded["tau_dot"], external * 100.)
    np.testing.assert_allclose(state["ft_sensor_raw"] - unloaded["ft_sensor_raw"],
                               [0., -10., 0., 2.1, 0., 0.], atol=1e-12)


def test_accelerating_transducer_includes_jacobian_derivative_and_inertia():
    def moving(side, request):
        values = prediction(side, request)
        values["dJ"][0][6] = 1.5
        return values

    arm = ArmDynamics("right", None, np.eye(4), np.eye(4), .01, serial=SERIAL, model_query=moving)
    dq, ddq = np.eye(7)[6] * 2, np.eye(7)[1] * 4
    reading = arm.sample(ZERO, dq, ddq, np.eye(4), np.zeros(6))
    load = arm.mass * np.array([-3., -4., -9.81])
    np.testing.assert_allclose(reading["ft_sensor_raw"], np.r_[load, np.cross(arm.com, load)])
    np.testing.assert_allclose(reading["tau"], 2 * ddq + .2 + np.arange(7.))
    np.testing.assert_array_equal(reading["wrench_world"], np.zeros(6))


def test_unavailable_at_start_selects_offline_once_but_an_outage_during_motion_fails():
    kin = ArmKinematics()
    args = (ZERO, ZERO, ZERO, kin.fk(ZERO), np.zeros(6))
    calls = []

    def unavailable(side, request):
        calls.append(side)
        raise RuntimeError("service unavailable")

    arm = ArmDynamics("right", kin, np.eye(4), np.eye(4), .01, model_query=unavailable)
    arm.sample(*args)
    result = arm.sample(*args)
    assert arm.report["backend"] == "rizon_urdf" and "unavailable" in arm.report["fallback_reason"]
    assert np.isfinite(result["tau"]).all()
    assert "flange" in arm.query({"op": "link_names"})["link_names"]
    assert calls == ["right"]

    def disconnect(side, request):
        return prediction(side, request) if not calls else unavailable(side, request)

    calls.clear()
    arm = ArmDynamics("right", kin, np.eye(4), np.eye(4), .01, model_query=disconnect)
    arm.sample(*args)
    calls.append("disconnected")
    with pytest.raises(RuntimeError, match="service unavailable"):
        arm.sample(*args)
    assert arm.report["backend"] == "flexiv_rdk"


@pytest.mark.parametrize("bad", [np.zeros((7, 6)), np.full((6, 7), np.nan)])
def test_invalid_jacobian_fails_without_substituting_another_model(bad):
    arm = ArmDynamics("right", None, np.eye(4), np.eye(4), .01,
                      model_query=lambda s, req: {**prediction(s, req), "J": bad})
    with pytest.raises(RuntimeError, match="dynamics result for J"):
        arm.sample(ZERO, ZERO, ZERO, np.eye(4), np.zeros(6))


@pytest.mark.parametrize("side, sign", [("right", 1.), ("left", -1.)])
def test_tilted_mount_gravity_and_level_wrench(side, sign):
    from dual_flexiv_control.real2sim.dynamics import controller_world_from_base

    kin = ArmKinematics()
    level = controller_world_from_base(side)
    # A downward 1 N load in world has equal Y and Z projections in the tilted base.
    np.testing.assert_allclose(level[:3, :3].T @ [0., 0., -1.],
                               [0., -sign * np.sqrt(.5), -np.sqrt(.5)], atol=1e-12)
    arm = ArmDynamics(side, kin, np.eye(4), level, .01, world_from_base=level)
    q = np.array([.1, -.3, .5, -.5, .7, -.9, 1.])
    flange = kin.fk(q)
    load = np.array([0., 0., -1., 0., 0., 0.])
    sample = arm.sample(q, ZERO, ZERO, flange, load)
    np.testing.assert_allclose(sample["wrench_world"], load, atol=1e-12)
    pose = level @ flange
    np.testing.assert_allclose(sample["flange_pose"][:3], pose[:3, 3])
    expected_raw = pose[:3, :3].T @ [0., 0., -arm.mass * 9.81 - 1.]
    np.testing.assert_allclose(sample["ft_sensor_raw"][:3], expected_raw)
    model = arm.query(dict(op="evaluate", q=q.tolist(), dq=ZERO.tolist(), link="flange",
                           fields=["T", "J"]))
    np.testing.assert_allclose(model["T"], pose, atol=1e-12)
    np.testing.assert_allclose(model["J"][:3], level[:3, :3] @ kin.jacobian(q)[:3], atol=1e-12)
    np.testing.assert_allclose(sample["tau_ext"], model["J"].T @ load, atol=1e-12)


def test_available_rdk_transforms_set_world_and_tcp_once():
    transforms = []
    level = np.eye(4)
    level[:3, :3] = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]
    tool = np.eye(4)
    tool[2, 3] = .12
    flange = np.eye(4)
    flange[:3, 3] = [.3, .2, .1]

    def active(side, request):
        if request["fields"] == ["T"]:
            link = request["link"]
            transforms.append(link)
            frame = level @ flange
            return {"T": (frame if link == "flange" else frame @ tool).tolist()}
        return prediction(side, request)

    arm = ArmDynamics("right", None, np.eye(4), np.eye(4), .01, serial=SERIAL, model_query=active)
    for _ in range(3):
        state = arm.sample(ZERO, ZERO, ZERO, flange, np.array([10., 0., 0., 0., 0., 0.]))
        np.testing.assert_allclose(state["wrench_world"], [0., 10., 0., 1.2, 0., 0.])
        np.testing.assert_allclose(state["wrench_tcp"], [10., 0., 0., 0., -1.2, 0.])
        np.testing.assert_allclose(state["eef"][:3], (level @ flange @ tool)[:3, 3])
    assert transforms == ["flange", "tool"]
    assert arm.report["tcp"] == arm.report["world"] == "flexiv_rdk"
