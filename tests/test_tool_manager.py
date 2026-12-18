"""Host-side residency, failure isolation and the real client/worker protocol without a GPU."""

import json
from multiprocessing.connection import Connection
import socket
import threading
import time
from urllib.request import Request, urlopen

import numpy as np
import pytest

from dual_flexiv_control.tools import Molmo, ToolError, ToolUnavailable
from dual_flexiv_control.tools.manager import Backend, Pool
from dual_flexiv_control.tools.server import make_server, serve_pipe
from dual_flexiv_control.tools.transport import decode, encode


class Fake:
    def __init__(self, launcher, name, fraction):
        self.pid = id(self)
        self.stopped = False
        self.calls = 0
        self.fraction = fraction

    def alive(self):
        return not self.stopped

    def start(self, deadline):
        pass

    def infer(self, arrays, params, deadline):
        self.calls += 1
        return {"tracker_id": np.array("abc"), "text": np.array("OK")}

    def stop(self):
        self.stopped = True


def pool(available=16000):
    return Pool(None, factory=Fake, memory=lambda: (32000, available, {}), idle=10)


def test_lru_and_idle():
    gpu = pool(20000)
    sam, plan, stereo = [Backend(gpu, n) for n in ("sam3", "curobo", "foundationstereo")]
    plan.warmup()
    sam.warmup()
    assert sam.child.fraction == .32
    old = sam.child
    plan({}, {})
    stereo.warmup()
    assert old.stopped and plan.status()["ready"]
    stereo.last_used -= 11
    with gpu.lock:
        gpu.expire()
        assert stereo.child
    gpu.expire()
    assert stereo.child is None and plan.child


def test_trackers_pin_until_close_or_expiry():
    gpu = pool()
    sam, plan = Backend(gpu, "sam3"), Backend(gpu, "curobo")
    sam({}, {"op": "init"})
    sam({}, {"op": "update", "tracker_id": "abc"})
    sam.last_used -= 20
    gpu.expire()
    with pytest.raises(ToolUnavailable, match="insufficient VRAM"):
        plan.warmup()
    assert sam.status()["pinned"] and sam.child.calls == 2
    sam({}, {"op": "close", "tracker_id": "abc"})
    plan.warmup()
    assert sam.child is None
    sam({}, {"op": "close", "tracker_id": "abc"})
    assert sam.child is None
    sam({}, {"op": "init"})
    sam.trackers["abc"] = time.monotonic() - 1
    plan.warmup()
    with pytest.raises(ToolError, match="expired"):
        sam({}, {"op": "update", "tracker_id": "abc"})
    assert sam.child is None and plan.child


def test_cpu_independent_and_room_for_other_applications():
    cpu = Pool(None, factory=Fake, memory=lambda: pytest.fail("queried GPU for Molmo"))
    gpu = pool(11000)
    with gpu.lock:
        Backend(cpu, "molmo").warmup()
    with pytest.raises(ToolUnavailable):
        Backend(gpu, "sam3").warmup()


def test_restart_failed_worker_and_no_replay_on_disconnect():
    b = Backend(pool(), "cutamp")
    b.warmup()
    first = b.child

    def broken(*args):
        raise EOFError

    first.infer = broken
    with pytest.raises(ToolUnavailable):
        b({}, {})
    assert first.stopped and b.child is None
    b({}, {})
    assert b.child.calls == 1
    b.child.stopped = True
    b.warmup()
    assert b.status()["ready"] and b.child.calls == 0


def test_pipe_roundtrip_and_recoverable_input_error():
    def echo(arrays, params):
        if not arrays:
            raise ValueError("missing image")
        return arrays

    left, right = socket.socketpair()
    thread = threading.Thread(target=serve_pipe, args=(right.detach(), "sam3", echo))
    thread.start()
    with Connection(left.detach()) as pipe:
        assert pipe.poll(2) and pipe.recv_bytes() == b"ready"
        for arrays in [{}, {"image": np.zeros((8, 9, 3), dtype=np.uint8)}]:
            pipe.send_bytes(encode(arrays, {"tool": "sam3"}))
            assert pipe.poll(2)
            result, meta = decode(pipe.recv_bytes())
            if arrays:
                np.testing.assert_array_equal(result["image"], arrays["image"])
            else:
                assert meta["error"] == "missing image"
    thread.join(2)
    assert not thread.is_alive()


def test_managed_http_and_prewarm():
    backend = Backend(pool(), "molmo")
    with make_server(("127.0.0.1", 0), "molmo", backend, managed=True) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        molmo = Molmo(url, timeout_s=2)
        try:
            with urlopen(url + "/health", timeout=2) as response:
                assert json.load(response)["state"] == "cold"
            with urlopen(Request(url + "/warmup", data=b""), timeout=2) as response:
                assert json.load(response)["ready"]
            child = backend.child
            assert child and not child.calls
            assert molmo.query("test") == "OK"
            assert child.calls == 1
            backend.last_used -= 11
            backend.pool.expire()
            assert child.stopped
            assert molmo.query("test") == "OK"
            assert backend.child is not child
        finally:
            server.shutdown()
            thread.join()


def test_admission_counts_only_unused_part_of_resident_budget():
    gpu = pool(19000)
    sam, planner = Backend(gpu, "sam3"), Backend(gpu, "curobo")
    sam.warmup()
    first = sam.child
    # 6000 MiB are already counted against device free memory. The remaining
    # 4240 MiB of SAM's budget must stay available while starting the planner.
    gpu.memory = lambda: (32000, 13000, {first.pid: 6000})
    planner.warmup()
    assert sam.child is first
    planner.unload()
    gpu.memory = lambda: (32000, 12000, {first.pid: 6000} if first.alive() else {})
    planner.warmup()
    assert first.stopped and planner.child.alive()


def test_failed_start_reaps_child_and_releases_lock():
    class Slow(Fake):
        def start(self, deadline):
            raise TimeoutError

    gpu = pool()
    failed = Slow(None, "curobo", 0.2)
    gpu.factory = lambda *args: failed
    planner = Backend(gpu, "curobo")
    with pytest.raises(ToolUnavailable, match="TimeoutError"):
        planner.warmup()
    assert failed.stopped and planner.status()["state"] == "cold"
    assert not gpu.lock.locked()
    gpu.factory = Fake
    planner.warmup()
    assert planner.status()["ready"]
