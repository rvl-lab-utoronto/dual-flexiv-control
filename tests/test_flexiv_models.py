"""Read-only RDK model tests. Both the Python and native peers use fake models."""

import contextlib
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.interfaces.flexiv import models


def request(**changes):
    return {"op": "evaluate", "q": [0.3 * i for i in range(7)], "dq": [6 - i for i in range(7)],
            "link": "tool", "fields": ["g", "c", "J", "dJ", "C", "M", "T"], **changes}


class FakeModel:
    def link_names(self):
        return ["flange", "tool"]

    def Update(self, q, dq):
        self.q, self.dq = np.asarray(q), np.asarray(dq)
        time.sleep(0.001)  # allow a second thread to attempt Update

    def g(self):
        return self.q

    def c(self):
        return self.dq

    def M(self):
        return np.diag(self.q)

    def C(self):
        return np.outer(self.q, self.dq)

    def J(self, link):
        return self.C()[:6]

    def dJ(self, link):
        return -self.J(link)

    def T(self, link):
        result = np.eye(4)
        result[:3, 3] = self.dq[:3] if link == "tool" else self.q[:3]
        return result


@pytest.fixture
def arm(monkeypatch):
    robot = object()  # no robot methods, not even states()
    created = []

    def create(handle):
        assert handle is robot
        created.append(FakeModel())
        return created[-1]

    monkeypatch.setitem(sys.modules, "flexivrdk", SimpleNamespace(Model=create))
    return models.FlexivModels(robot), created


def check_all_fields(backend):
    assert backend.query({"op": "link_names"}) == {"link_names": ["flange", "tool"]}
    req = request()
    result = backend.query(req)
    assert list(result) == req["fields"]
    assert result["g"] == req["q"]
    assert result["c"] == req["dq"]
    matrix = np.outer(req["q"], req["dq"])
    np.testing.assert_allclose(result["M"], np.diag(req["q"]))
    np.testing.assert_allclose(result["C"], matrix)
    np.testing.assert_allclose(result["J"], matrix[:6])
    np.testing.assert_allclose(result["dJ"], -matrix[:6])
    np.testing.assert_allclose(np.asarray(result["T"])[:3, 3], req["dq"][:3])
    with pytest.raises((RuntimeError, ValueError), match="unknown Flexiv model link"):
        backend.query(request(link="unknown"))

    # Every prediction gets its own q and dq, even with two simultaneous callers.
    def predict(i):
        return backend.query(request(q=[i] * 7, fields=["g"]))

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(predict, range(6))) == [{"g": [i] * 7} for i in range(6)]


def test_python_model_lazy_and_reused(arm):
    backend, created = arm
    assert not created
    check_all_fields(backend)
    assert len(created) == 1


@pytest.mark.parametrize("bad", [
    None, [], {"op": "link_names", "path": "x"}, {"op": "evaluate"}, {"op": "Reload"},
    request(fields=[]), request(fields=["g", "g"]), request(fields=[{}]), request(fields="g"),
    request(fields=["Update"]), request(fields=["SyncURDF"]), request(fields=["configuration_score"]),
    request(link="tool\n1 link_names"), request(link=""), request(dq=[None] * 7),
    request(q=[0] * 6), request(q=[True] * 7), request(q=[1e309] * 7),
    request(q=[float("nan")] * 7), request(dq=[10**600] * 7), request(extra=True),
])
def test_invalid_requests_rejected_before_sdk_or_ipc(arm, bad):
    backend, created = arm
    for service in (backend, models.NativeModels(None)):
        with pytest.raises(ValueError):
            service.query(bad)
    assert not created


def test_no_model_is_fabricated_when_unavailable(monkeypatch):
    with pytest.raises(RuntimeError, match="without a connected robot"):
        models.FlexivModels(None).query(request())
    called = []

    def unavailable(robot):
        called.append(robot)
        raise RuntimeError("Requires RDK professional license")

    monkeypatch.setitem(sys.modules, "flexivrdk", SimpleNamespace(Model=unavailable))
    backend = models.FlexivModels(object())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="professional license"):
            backend.query(request())
    assert len(called) == 1


def test_python_model_validates_results(arm):
    backend, created = arm
    backend.query({"op": "link_names"})
    for result in (np.zeros(6), np.full(7, np.nan)):
        created[0].g = lambda: result
        with pytest.raises(RuntimeError, match="invalid Flexiv model result"):
            backend.query(request(fields=["g"]))


@pytest.fixture(scope="module")
def native_peer(tmp_path_factory):
    compiler = shutil.which("c++")
    eigen = Path("/usr/include/eigen3")
    if not compiler or not (eigen / "Eigen/Geometry").exists():
        pytest.skip("native model tests need C++20 and Eigen3")
    exe = tmp_path_factory.mktemp("native-models") / "peer"
    source = Path(__file__).parents[1] / "native/flexiv_rt_controller/test_model_queries.cpp"
    subprocess.run([compiler, "-std=c++20", f"-I{eigen}", source, "-o", exe], check=True)

    @contextlib.contextmanager
    def run(*args):
        host, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        process = subprocess.Popen([exe, str(child.fileno()), *args], pass_fds=(child.fileno(),))
        child.close()
        try:
            with host:
                yield host
        finally:
            assert process.wait(timeout=2) == 0

    return run


def test_real_cpp_protocol_with_fake_model(native_peer):
    with native_peer() as host:
        backend = models.NativeModels(host)
        check_all_fields(backend)
        host.send(b"33 evaluate tool " + b"0 " * 14 + b"SyncURDF")
        assert host.recv(1024).startswith(b"33 ERROR ")
        assert backend.query(request(fields=["c"]))["c"] == request()["dq"]
    with native_peer("unlicensed") as host:
        with pytest.raises(RuntimeError, match="missing test license"):
            models.NativeModels(host).query(request())


def test_native_timeout_cannot_return_a_previous_prediction(monkeypatch):
    host, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with host, peer:
        backend = models.NativeModels(host)
        with monkeypatch.context() as patch:
            patch.setattr(models, "_TIMEOUT_S", 0.01)
            with pytest.raises(TimeoutError):
                backend.query(request(fields=["g"]))
        old_id = peer.recv(1024).split()[0]
        peer.send(old_id + b" OK 9 9 9 9 9 9 9")

        def respond():
            seq = peer.recv(1024).split()[0]
            peer.send(seq + b" OK 1 2 3 4 5 6 7")

        thread = threading.Thread(target=respond)
        thread.start()
        assert backend.query(request(fields=["g"])) == {"g": [1, 2, 3, 4, 5, 6, 7]}
        thread.join(timeout=1)
