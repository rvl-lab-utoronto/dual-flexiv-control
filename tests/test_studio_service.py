"""Studio socket, offline tool and simulation provider selection without hardware."""

from concurrent.futures import ThreadPoolExecutor
import json
import socket

import numpy as np
import pytest

from dual_flexiv_control.interfaces.flexiv import studio_service as studio
from dual_flexiv_control.real2sim.dynamics import ArmDynamics, controller_world_from_base
from dual_flexiv_control.real2sim.studio import studio_model
from dual_flexiv_control.real2sim.urdf_dynamics import STUDIO_SERIALS
from dual_flexiv_control.tools.kinematics import ArmKinematics

ZERO = np.zeros(7)


@pytest.fixture
def endpoint(tmp_path, monkeypatch):
    path = tmp_path / "model.sock"
    monkeypatch.setenv("DFC_STUDIO_SOCKET", str(path))
    return path


def predict(side, request):
    if request["op"] == "link_names":
        return {"link_names": ["flange", "tool"]}
    gain = 2 if side == "left" else 3
    values = dict(g=np.asarray(request["q"]) + gain, c=np.zeros(7), M=np.eye(7), C=np.zeros((7, 7)),
                  J=np.eye(6, 7) * (2 if request["link"] == "tool" else 1), dJ=np.zeros((6, 7)))
    return {key: values[key].tolist() for key in request["fields"]}


def test_private_socket_two_arms_and_shutdown(endpoint):
    model = studio_model()
    with studio.serve(predict):
        assert endpoint.stat().st_mode & 0o777 == 0o600
        with pytest.raises(BlockingIOError), studio.serve(predict):
            pytest.fail("second server took the socket")
        assert model.link_names("right") == ("flange", "tool")
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(lambda side: model.gravity(side, ZERO), ["left", "right"] * 8))
        for i, result in enumerate(results):
            np.testing.assert_array_equal(result, 2 + i % 2)
        with pytest.raises(RuntimeError, match="telemetry"):
            model.gravity("right")
        with pytest.raises(ValueError):
            model.evaluate("right", ZERO, fields=["Update"])
    assert not endpoint.exists()
    with pytest.raises(RuntimeError, match="Studio"):
        model.studio.gravity("right", ZERO)


def test_untrusted_packets_cannot_change_the_endpoint_or_call_the_sdk(endpoint):
    calls = []
    with studio.serve(lambda s, r: calls.append(s) or predict(s, r)):
        for packet in [
            {"side": "left", "request": {"op": "Reload"}},
            {"side": "other", "request": {"op": "link_names"}},
            {"side": "right", "request": {"op": "link_names"}, "socket": "other"},
        ]:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
                client.settimeout(1)
                client.connect(str(endpoint))
                client.sendall(json.dumps(packet).encode())
                assert "error" in json.loads(client.recv(4096))
        route = studio.model_router(["right"], lambda *_: pytest.fail("live service touched"))
        for request in [{"op": "Stop", "source": "studio"}, {"op": "link_names", "source": "other"},
                        {"op": "link_names", "source": "studio", "serial": "x"}]:
            with pytest.raises(ValueError):
                route("right", request)
        with pytest.raises(ValueError, match="outside"):
            route("left", {"op": "link_names", "source": "studio"})
        assert not calls
        route("right", {"op": "link_names", "source": "studio"})
        assert calls == ["right"]


def arm(**options):
    kin = ArmKinematics()
    return ArmDynamics("right", kin, np.eye(4), np.eye(4), .005, serial=STUDIO_SERIALS["right"],
                       world_from_base=controller_world_from_base("right"), **options)


def test_studio_default_matches_tcp_virtual_work_and_pins_through_outage(endpoint):
    a = arm()
    contact = np.arange(6.) + 1
    args = (ZERO, ZERO, ZERO, np.eye(4), contact)
    with studio.serve(predict):
        sample = a.sample(*args)
        assert a.report["backend"] == "flexiv_studio"
        jac = studio_model().jacobian("right", ZERO, link="tool")
        np.testing.assert_allclose(sample["tau_ext"], jac.T @ sample["wrench_world"])
        np.testing.assert_allclose(sample["tau"] + sample["tau_ext"], 3.)
    with pytest.raises(RuntimeError, match="Studio"):
        a.sample(*args)
    assert a.report["backend"] == "flexiv_studio"


def test_preference_fallback_and_explicit_model_request(endpoint):
    args = (ZERO, ZERO, ZERO, np.eye(4), np.zeros(6))

    def live(side, request):
        if request["fields"] == ["T"]:
            raise RuntimeError("T unavailable")
        return predict(side, request)

    first = arm(model_query=live, studio_query=studio.query_studio)
    first.sample(*args)
    assert first.report["backend"] == "flexiv_rdk" and "Studio" in first.report["fallback_reason"]
    local = arm()
    local.sample(*args)
    assert local.report["backend"] == "rizon_urdf"
    with pytest.raises(RuntimeError, match="Studio"):
        local.query({"op": "link_names", "source": "studio"})
    with studio.serve(predict):
        # Availability changes cannot change existing rollouts.
        local.sample(*args)
        assert local.report["backend"] == "rizon_urdf"
        both = arm(model_query=lambda *_: pytest.fail("live used"), studio_query=studio.query_studio)
        both.sample(*args)
        assert both.report["backend"] == "flexiv_studio"
