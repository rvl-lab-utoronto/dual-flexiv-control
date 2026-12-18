"""Hardware-free model routing, including a substitute native controller."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import socket
import sys
import threading
import uuid
from types import SimpleNamespace

import pytest

from dual_flexiv_control.interfaces.flexiv import interface
from dual_flexiv_control.interfaces.flexiv import model_service as service
from dual_flexiv_control.interfaces.flexiv.native_rt import run_controller
from dual_flexiv_control.interfaces.flexiv.source import FlexivSource


@pytest.fixture
def ring():
    return f"dfc_{uuid.uuid4().hex}_left_q"


LINKS = {"op": "link_names"}


def test_query_routes_to_matching_owner_and_closes(ring):
    calls = []

    def query(request):
        calls.append((request, threading.get_ident()))
        return {"link_names": ["flange"]}

    server = service.ModelService(ring, SimpleNamespace(query=query))
    try:
        with pytest.raises(ValueError):
            service.query_model(ring, {"op": "Stop"})
        with pytest.raises(RuntimeError, match="unavailable"):
            service.query_model(ring + "_other", LINKS)
        assert service.query_model("/" + ring, LINKS) == {"link_names": ["flange"]}
        assert len(calls) == 1
        assert calls[0][0] == LINKS
        assert calls[0][1] != threading.get_ident()
    finally:
        server.close()
    with pytest.raises(RuntimeError, match="unavailable"):
        service.query_model(ring, LINKS)


def test_owner_rejects_invalid_packets_and_survives_model_failures(ring):
    class Backend:
        def query(self, request):
            service.validate_request(request)
            raise RuntimeError("RDK model unavailable on this arm")

    server = service.ModelService(ring, Backend())
    try:
        for raw in (b"wrong", b"[]", b" " * 5000, b'{"op":"Stop"}'):
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
                sock.settimeout(1)
                sock.connect(service._address(ring))
                sock.sendall(raw)
                assert "error" in json.loads(sock.recv(1000))
        with pytest.raises(RuntimeError, match="RDK model unavailable"):
            service.query_model(ring, LINKS)
    finally:
        server.close()


def test_service_optional_when_socket_conflicts(ring):
    original = service.ModelService(ring, SimpleNamespace(query=lambda request: {"ok": True}))
    try:
        assert service.ModelService.start(ring, None) is None
        assert service.query_model(ring, LINKS) == {"ok": True}
    finally:
        original.close()


def test_owner_rebuilds_model_after_tool_change_and_releases_before_close(ring, monkeypatch):
    arm = interface.FlexivInterface.__new__(interface.FlexivInterface)
    arm.side = "left"
    arm._writers = {"left/q": SimpleNamespace(shm_name=ring)}
    arm.arm = SimpleNamespace(tool_name="new_tool")
    source = arm._source = FlexivSource("fake")
    robot = source._robot = SimpleNamespace(tool="old_tool")
    changes = []

    class Model:
        def __init__(self, rdk):
            assert rdk is robot
            self.tool = rdk.tool

        def link_names(self):
            return [self.tool]

    def change(tool):
        with pytest.raises(RuntimeError, match="unavailable"):
            service.query_model(ring, LINKS)
        robot.tool = tool
        changes.append(tool)

    monkeypatch.setitem(sys.modules, "flexivrdk", SimpleNamespace(Model=Model))
    monkeypatch.setattr(source, "ensure_tool", change)
    monkeypatch.setattr(source, "close", lambda: change(None))
    arm._start_models()
    try:
        assert service.query_model(ring, LINKS) == {"link_names": ["old_tool"]}
        arm._ensure_tool()
        assert service.query_model(ring, LINKS) == {"link_names": ["new_tool"]}
    finally:
        arm.close_source()
    assert changes == ["new_tool", None]


def test_native_controller_inherits_only_model_channel(ring):
    # A stand-in child speaks the same single-request native wire protocol,
    # without asking the controller binary to establish any RDK connection.
    program = """
import socket, sys
assert sys.argv[1] == "--model-fd"
with socket.socket(fileno=int(sys.argv[2])) as sock:
    assert sock.type == socket.SOCK_SEQPACKET
    sock.settimeout(2)
    n, op = sock.recv(1024).split()
    assert op == b"link_names"
    sock.sendall(n + b" OK flange tool")
"""
    with service.native_model_channel(ring) as child:
        assert child is not None
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(service.query_model, ring, LINKS)
            run_controller([sys.executable, "-c", program], threading.Event(), model_socket=child)
            assert result.result(timeout=1) == {"link_names": ["flange", "tool"]}
        assert child.fileno() == -1
    with pytest.raises(RuntimeError, match="unavailable"):
        service.query_model(ring, LINKS)


def test_arm_handoff_restores_python_service_after_native_failure(ring, monkeypatch):
    arm = interface.FlexivInterface.__new__(interface.FlexivInterface)
    arm.name, arm.side = "test", "left"
    arm.sim = False
    arm._writers = {
        "left/q": SimpleNamespace(shm_name=ring),
        "left/status": SimpleNamespace(shm_name=ring + "_status"),
    }
    arm.arm = SimpleNamespace(
        streams={"q": None}, gripper=SimpleNamespace(enabled=False), dof=7,
        serial="test", require_operational=False, verbose_rdk=False,
    )

    def open_stub(self):
        self._robot = object()

    def native_stub(args, stop_event, *, model_socket):
        assert arm._source is None
        model_socket.settimeout(1)
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(service.query_model, ring, LINKS)
            n, op = model_socket.recv(1024).split()
            assert op == b"link_names"
            model_socket.sendall(n + b" OK native")
            assert result.result(timeout=1) == {"link_names": ["native"]}
        raise RuntimeError("mock controller failure")

    monkeypatch.setattr(FlexivSource, "open", open_stub)
    monkeypatch.setattr(interface, "find_controller", lambda: "/mock")
    monkeypatch.setattr(interface, "controller_args", lambda *a, **kw: [])
    monkeypatch.setattr(interface, "run_controller", native_stub)
    monkeypatch.setitem(sys.modules, "flexivrdk", SimpleNamespace(
        Model=lambda _: SimpleNamespace(link_names=lambda: ["python"])))
    arm.open_source()
    try:
        assert service.query_model(ring, LINKS) == {"link_names": ["python"]}
        with pytest.raises(RuntimeError, match="mock controller failure"):
            arm._run_native_rt(threading.Event(), None, None, "", "", None, None, None, None)
        assert service.query_model(ring, LINKS) == {"link_names": ["python"]}
    finally:
        arm.close_source()
