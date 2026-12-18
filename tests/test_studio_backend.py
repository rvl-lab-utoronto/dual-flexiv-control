"""Exercise Studio startup and read-only predictions using a fake SDK only."""

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from dual_flexiv_control.interfaces.flexiv import studio_backend as studio
from dual_flexiv_control.real2sim.dynamics import controller_world_from_base
from dual_flexiv_control.real2sim.urdf_dynamics import gn01_inertia

SIM = "Rizon4s-PyfVkW"


@pytest.fixture
def private_network(monkeypatch, tmp_path):
    log = tmp_path / "studio.log"
    log.write_text("robot[[SIM]A02LS-05-M1-PyfVkW]'s isRemoteMode = true\n")
    monkeypatch.setenv("DFC_STUDIO_LOG", str(log))
    monkeypatch.setenv("DFC_STUDIO_HOST_UID", "1000")
    monkeypatch.setenv("DFC_STUDIO_SERIAL", SIM)
    uid_map = tmp_path / "uid_map"
    uid_map.write_text("0 1000 1")
    monkeypatch.setattr(studio, "Path", lambda p: uid_map if p == "/proc/self/uid_map" else log)
    monkeypatch.setattr(studio, "os", SimpleNamespace(
        environ=os.environ, geteuid=lambda: 0, path=SimpleNamespace(samefile=lambda a, b: True)))
    sock = MagicMock()
    sock.if_nameindex.return_value = [(1, "lo"), (2, "studio0")]
    monkeypatch.setattr(studio, "socket", sock)
    cmd = MagicMock()
    cmd.check_output.return_value = b'[{"linkinfo":{"info_kind":"dummy"}}]'
    monkeypatch.setattr(studio, "subprocess", cmd)
    return SimpleNamespace(log=log, uid=uid_map, socket=sock, cmd=cmd)


def test_requires_private_simulator_before_sdk_discovery(private_network, monkeypatch):
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, "flexivrdk", sdk)

    def rejected(why, serial=SIM):
        with pytest.raises(RuntimeError, match=why), studio.open_studio_models(serial):
            pytest.fail("Expected to reject Studio environment")
        sdk.Robot.assert_not_called()

    env = private_network
    for serial in [*studio.STUDIO_SERIALS.values(), "Rizon4s-123456", "Rizon4s-AbCdEf", ""]:
        monkeypatch.setenv("DFC_STUDIO_SERIAL", serial if serial != "Rizon4s-AbCdEf" else SIM)
        rejected("serial", serial)
    monkeypatch.setenv("DFC_STUDIO_SERIAL", SIM)
    studio._require_simulator(SIM)
    env.socket.socket.return_value.__enter__.return_value.bind.assert_called_once_with(("192.0.2.10", 0))
    env.log.write_text("robot[[SIM]A02LS-05-M1-OtherX]'s isRemoteMode = true\n")
    rejected("SIM-tagged")
    env.cmd.check_output.return_value = b'[{"linkinfo":{"info_kind":"veth"}}]'
    rejected("dummy")
    env.socket.if_nameindex.return_value.append((3, "eth0"))
    rejected("interfaces")
    env.uid.write_text("0 0 4294967295")
    rejected("namespaces")


class _Tools:
    def __init__(self):
        self.active = "Flange"
        self.profiles = {"Flange": SimpleNamespace(mass=0)}

    def Add(self, name, params):
        assert name not in self.profiles
        self.profiles[name] = params

    def Switch(self, name):
        assert name in self.profiles
        self.active = name

    def Remove(self, name):
        assert name != self.active
        del self.profiles[name]

    def name(self):
        return self.active

    def params(self):
        return self.profiles[self.active]


class _Model:
    def __init__(self, robot, gravity):
        self.robot, self.gravity = robot, gravity
        self.payload = None
        robot.models.append(self)

    def Reload(self):
        self.payload = self.robot.tool.params()

    def link_names(self):
        return ["flange", "tool"] if self.payload else ["flange"]

    def Update(self, q, dq):
        self.q, self.dq = np.asarray(q), np.asarray(dq)

    def g(self):
        return self.q + self.payload.mass

    def c(self):
        return self.dq

    def M(self):
        return np.diag(self.q)

    def C(self):
        return np.eye(7)

    def J(self, link):
        return np.arange(42).reshape(6, 7) + (1 if link == "tool" else 0)

    def dJ(self, link):
        return -self.J(link)

    def T(self, link):
        t = np.eye(4)
        t[:3, 3] = self.q[:3]
        return t


@pytest.fixture
def robot(private_network, monkeypatch):
    info = SimpleNamespace(serial_num=SIM, model_name="Rizon4s", DoF=7)
    robot = SimpleNamespace(info=lambda: info, mode=lambda: "IDLE", connected=lambda: True,
                            models=[], tool=_Tools(), connections=[])

    def connect(serial):
        assert serial == SIM
        robot.connections.append(serial)
        return robot

    sdk = SimpleNamespace(Robot=connect, Mode=SimpleNamespace(IDLE="IDLE"),
                          Tool=lambda r: r.tool, Model=_Model, ToolParams=SimpleNamespace)
    monkeypatch.setitem(sys.modules, "flexivrdk", sdk)
    return robot


def _request(*fields):
    return dict(op="evaluate", q=list(range(7)), dq=[.3] * 7, link="tool", fields=list(fields))


def test_independent_payloads_and_mounts(robot):
    with studio.open_studio_models(SIM) as query:
        assert robot.connections == [SIM]
        assert robot.tool.name() == "Flange" and list(robot.tool.profiles) == ["Flange"]
        for model, side in zip(robot.models, ("left", "right"), strict=True):
            frame = controller_world_from_base(side)
            rotation = frame[:3, :3]
            np.testing.assert_allclose(model.gravity, rotation.T @ [0, 0, -9.81])
            mass, com, _ = gn01_inertia(studio.STUDIO_SERIALS[side])
            assert model.payload.mass == mass
            np.testing.assert_allclose(model.payload.CoM, com)
            np.testing.assert_allclose(model.payload.inertia, [.003, .003, .001, 0, 0, 0])
            np.testing.assert_allclose(model.payload.tcp_location, [0, 0, .15, 1, 0, 0, 0])
            assert query(side, {"op": "link_names"}) == {"link_names": ["flange", "tool"]}
            req = _request("M", "C", "c", "g", "J", "dJ", "T")
            result = json.loads(json.dumps(query(side, req), allow_nan=False))
            np.testing.assert_allclose(result["g"], np.arange(7) + mass)
            np.testing.assert_allclose(result["c"], req["dq"])
            np.testing.assert_allclose(result["C"], np.eye(7))
            np.testing.assert_allclose(result["M"], np.diag(req["q"]))
            jacobian = model.J("tool")
            expected = np.vstack((rotation @ jacobian[:3], rotation @ jacobian[3:]))
            np.testing.assert_allclose(result["J"], expected)
            np.testing.assert_allclose(result["dJ"], -expected)
            np.testing.assert_allclose(result["T"], frame @ model.T("tool"))
    with pytest.raises(RuntimeError, match="closed"):
        query("left", _request("g"))


def test_reject_wrong_identity_or_mode(robot):
    robot.info().serial_num = "Rizon4s-062837"
    with pytest.raises(RuntimeError, match="identity"), studio.open_studio_models(SIM):
        pytest.fail()
    robot.info().serial_num = SIM
    robot.mode = lambda: "OTHER"
    with pytest.raises(RuntimeError, match="mode"), studio.open_studio_models(SIM):
        pytest.fail()
    assert not robot.models


def test_restore_virtual_flange_on_error(robot, monkeypatch):
    def unavailable(model):
        raise RuntimeError("reload failure")

    monkeypatch.setattr(_Model, "Reload", unavailable)
    with pytest.raises(RuntimeError, match="reload failure"), studio.open_studio_models(SIM):
        pytest.fail()
    assert robot.tool.name() == "Flange" and list(robot.tool.profiles) == ["Flange"]


def test_read_only_requests_and_sdk_failure(robot):
    with studio.open_studio_models(SIM) as query:
        with pytest.raises(ValueError, match="side"):
            query("other", _request("g"))
        for req in [_request("Reload"), {"op": "Switch"}, _request("g") | {"link": "", "q": []}]:
            with pytest.raises(ValueError):
                query("right", req)
        robot.models[1].T = lambda link: float(None)
        with pytest.raises(RuntimeError, match="T unavailable"):
            query("right", _request("T"))
        assert list(query("right", _request("M"))) == ["M"]
        robot.connected = lambda: False
        with pytest.raises(RuntimeError, match="disconnected"):
            query("right", _request("g"))
