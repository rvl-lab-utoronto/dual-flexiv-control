"""Check the offline Flexiv model against the arm geometry and rigid-body identities."""

import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest

from dual_flexiv_control.real2sim.dynamics import ArmDynamics
from dual_flexiv_control.real2sim.urdf_dynamics import UrdfDynamics, _arm_model, gn01_inertia, gn01_tcp
from dual_flexiv_control.tools.kinematics import ArmKinematics, DEFAULT_URDF

SERIAL = "Rizon4s-062837"
Q = np.array([.6, -.5, .3, -1.1, .7, .8, -.2])
DQ = np.array([-.25, .16, -.19, .32, -.15, -.86, .41])
STEP = 1e-6


def evaluate(model, *fields, q=Q, dq=DQ, link="flange"):
    return model.query(dict(op="evaluate", q=q, dq=dq, link=link, fields=list(fields)))


@pytest.mark.parametrize("serial,mass,com", [
    (SERIAL, 1.223860383, [-.000687582, -.003842608, .060718317]),
    ("Rizon4s-062841", 1.231185436, [.000036445, -.000756725, .062857136]),
    ("unknown", 1.186, [0., 0., .057]),
])
def test_flange_payload_parameters(serial, mass, com):
    actual_mass, actual_com, tensor = gn01_inertia(serial)
    assert actual_mass == pytest.approx(mass)
    np.testing.assert_allclose(actual_com, com, atol=1e-9)
    np.testing.assert_allclose(tensor, np.diag([.003, .003, .001]))
    if serial == "unknown":
        assert gn01_tcp(serial) is None
    else:
        tcp = np.eye(4)
        tcp[2, 3] = .150
        np.testing.assert_allclose(gn01_tcp(serial), tcp)


def test_link_frames_and_jacobians_use_base_axes(tmp_path):
    # Give the URDF root a nontrivial transform relative to the robot base.
    tree = ET.parse(DEFAULT_URDF)
    origin = tree.find("joint[@name='base_joint']/origin")
    origin.set("rpy", ".3 .5 .6")
    origin.set("xyz", ".15 -.4 .01")
    path = tmp_path / "mounted.urdf"
    tree.write(path)
    kin = ArmKinematics(path)
    tool = gn01_tcp(SERIAL)
    tool[:2, 3] = [.01, -.03]
    model = UrdfDynamics(kin, tool, SERIAL)
    poses = kin.link_poses(Q)
    poses["tool"] = kin.fk(Q, tool=tool)
    assert model.query({"op": "link_names"}) == {"link_names": list(poses)}
    for link, pose in poses.items():
        result = evaluate(model, "T", link=link)
        assert list(result) == ["T"]
        np.testing.assert_allclose(result["T"], pose, atol=1e-12)
    for link, offset in (("flange", None), ("tool", tool)):
        out = evaluate(model, "J", "dJ", link=link)
        np.testing.assert_allclose(out["J"], kin.jacobian(Q, tool=offset), atol=1e-12)
        a = kin.jacobian(Q - STEP * DQ, tool=offset)
        b = kin.jacobian(Q + STEP * DQ, tool=offset)
        np.testing.assert_allclose(out["dJ"], (b - a) / (2 * STEP), atol=1e-8)
    reference = UrdfDynamics(ArmKinematics(), tool, SERIAL)
    np.testing.assert_allclose(evaluate(model, "g")["g"], evaluate(reference, "g")["g"], atol=1e-12)


def test_gravity_is_potential_gradient_with_arm_and_payload():
    kin = ArmKinematics()
    model = UrdfDynamics(kin, gn01_tcp(SERIAL), SERIAL)
    mass, com, _ = gn01_inertia(SERIAL)
    bodies = {"flange": (mass, np.r_[com, 1.])}
    for joint in kin.joints:
        if joint.axis is None:
            continue
        link = kin.root.find(f"link[@name='{joint.child}']")
        com = np.fromstring(link.find("origin").get("xyz"), sep=" ")
        bodies[joint.child] = (float(link.find("mass").get("value")), np.r_[com, 1.])

    def potential(q):
        poses = kin.link_poses(q)
        return 9.81 * sum(m * (poses[name][2] @ c) for name, (m, c) in bodies.items())

    gradient = [(potential(Q + dx) - potential(Q - dx)) / (2 * STEP)
                for dx in STEP * np.eye(7)]
    np.testing.assert_allclose(evaluate(model, "g")["g"], gradient, atol=1e-7)


def test_mass_and_coriolis_are_consistent_and_private():
    kin = ArmKinematics()
    masses = [body.mass for body in kin.pin_model.inertias]
    frames = kin.pin_model.nframes
    model = UrdfDynamics(kin, np.eye(4))
    out = evaluate(model, "M", "C", "c", q=Q.tolist(), dq=DQ.tolist())
    np.testing.assert_allclose(out["M"], out["M"].T)
    assert np.linalg.eigvalsh(out["M"])[0] > 0.
    np.testing.assert_allclose(out["C"] @ DQ, out["c"])
    a = evaluate(model, "M", q=Q - STEP * DQ)["M"]
    b = evaluate(model, "M", q=Q + STEP * DQ)["M"]
    np.testing.assert_allclose((b - a) / (2 * STEP), out["C"] + out["C"].T, atol=1e-8)
    out["M"][:] = np.nan
    assert np.isfinite(evaluate(model, "M")["M"]).all()
    assert [body.mass for body in kin.pin_model.inertias] == masses
    assert kin.pin_model.nframes == frames


def test_raw_flange_load_explains_joint_torque_with_moving_payload():
    kin = ArmKinematics()
    grasp = np.eye(4)
    grasp[:3, 3] = [.002, .017, .190]
    arm = ArmDynamics("left", kin, grasp, np.eye(4), .01, serial=SERIAL)
    ddq = np.array([-.8, 1., .7, -.6, .2, .3, -.9])
    contact = np.array([2., 5., -1., .08, -.11, .01])
    flange = kin.fk(Q)
    sample = arm.sample(Q, DQ, ddq, flange, contact)
    # Treat the entire hand and its contact as a load on a bare arm. This
    # checks both the raw sensor's moment reference and the reported torque.
    bare = _arm_model(kin)
    unloaded = pin.rnea(bare, bare.createData(), Q, DQ, ddq)
    load = sample["ft_sensor_raw"].reshape(2, 3) @ flange[:3, :3].T
    expected = unloaded - kin.jacobian(Q).T @ load.ravel()
    np.testing.assert_allclose(sample["tau"], expected, atol=1e-10)


def test_invalid_requests_rejected():
    model = UrdfDynamics(ArmKinematics(), np.eye(4))
    for changes in ({"link": "world"}, {"link": "joint1"}, {"q": Q[:4]},
                    {"dq": [np.nan] * 7}, {"fields": ["J", "J"]}, {"fields": ["Update"]}):
        request = dict(op="evaluate", q=Q, dq=DQ, link="flange", fields=["J"])
        with pytest.raises(ValueError):
            model.query({**request, **changes})
