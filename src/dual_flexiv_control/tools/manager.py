"""On-demand host workers for DFC. Fast stereo stays on its independent depth service."""

import argparse
from contextlib import ExitStack
import logging
from multiprocessing.connection import Connection
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from .sam_tracking import TRACKER_TTL_S
from .server import make_server
from .transport import MAX_BYTES, ToolError, ToolUnavailable, decode, encode

log = logging.getLogger(__name__)
# Loopback port and peak budget in MiB. Zero selects the independent CPU queue.
TOOLS = {"sam3": (28091, 10240), "foundationstereo": (28092, 9216),
         "molmo": (28194, 0), "curobo": (28195, 6144), "cutamp": (28196, 10240)}


def gpu_memory():
    """Count other applications and leave room for warm children to reach their budgets."""
    def query(field):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-" + field, "--format=csv,noheader,nounits"],
            text=True, timeout=3)
        return [tuple(map(int, line.split(","))) for line in out.splitlines() if line.strip()]

    try:
        usage = dict(query("compute-apps=pid,used_memory"))
        total, free = query("gpu=memory.total,memory.free")[0]
        return total, free, usage
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise ToolUnavailable("cannot verify GPU 0 memory, refusing to start a model") from exc


class Child:
    """One private worker in the tool's own Python/CUDA environment."""

    def __init__(self, launcher, name, fraction):
        parent, child = socket.socketpair()
        with parent, child:
            command = [str(launcher), name, "--worker-fd", str(child.fileno())]
            if fraction:
                command.extend(["--gpu-memory-fraction", str(fraction)])
            self.process = subprocess.Popen(command, pass_fds=(child.fileno(),),
                                            stdin=subprocess.DEVNULL)
            self.pipe = Connection(parent.detach())
        self.pid = self.process.pid

    def alive(self):
        return self.process.poll() is None

    def receive(self, deadline):
        if not self.pipe.poll(max(0., deadline - time.monotonic())):
            raise TimeoutError("tool deadline exceeded")
        return self.pipe.recv_bytes(MAX_BYTES)

    def start(self, deadline):
        if self.receive(deadline) != b"ready":
            raise OSError("missing tool startup handshake")

    def infer(self, arrays, params, deadline):
        self.pipe.send_bytes(encode(arrays, params))
        result, metadata = decode(self.receive(deadline))
        if "error" in metadata:
            raise ToolError(metadata["error"])
        if metadata.get("tool") != params["tool"]:
            raise OSError("wrong tool in reply")
        return result

    def stop(self):
        self.pipe.close()
        if self.alive():
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class Pool:
    """Serialize managed GPU work. Molmo uses a separate pool and never evicts GPU tools."""

    def __init__(self, launcher, *, reserve=2048, idle=180, memory=gpu_memory, factory=Child):
        self.launcher = launcher
        self.reserve = reserve
        self.idle = idle
        self.memory = memory
        self.factory = factory
        self.lock = threading.Lock()
        self.backends = []

    def expire(self):
        # Never interrupt an active request, even if it takes longer than the idle period.
        if not self.lock.acquire(blocking=False):
            return
        try:
            now = time.monotonic()
            for b in self.backends:
                if b.child and (not b.child.alive() or
                                (now - b.last_used >= self.idle and not b.pinned())):
                    b.unload()
        finally:
            self.lock.release()

    def admit(self, budget):
        if not budget:
            return None
        while True:
            total, free, usage = self.memory()
            resident = [b for b in self.backends if b.child and b.child.alive()]
            growth = sum(max(0, b.budget - usage.get(b.child.pid, 0)) for b in resident)
            if free - growth >= budget + self.reserve:
                return budget / total
            victim = min((b for b in resident if not b.pinned()),
                         key=lambda b: b.last_used, default=None)
            if victim is None:
                raise ToolUnavailable(f"insufficient VRAM ({free} MiB free, {budget} MiB requested, "
                                      f"{self.reserve} MiB reserved, {growth} MiB committed)")
            victim.unload()


class Backend:
    def __init__(self, pool, name):
        self.pool, self.name = pool, name
        self.budget = TOOLS[name][1]
        self.child = None
        self.last_used = 0.
        self.trackers = {}
        self.state = "cold"
        pool.backends.append(self)

    def pinned(self):
        return any(expiry > time.monotonic() for expiry in self.trackers.values())

    def status(self):
        child = self.child
        alive = child is not None and child.alive()
        return dict(ready=alive and self.state == "warm", state=self.state if alive else "cold",
                    pid=child.pid if alive else None, budget_mib=self.budget,
                    idle_timeout_s=self.pool.idle, pinned=alive and self.pinned())

    def unload(self):
        if self.child:
            log.info("unloading %s pid=%d", self.name, self.child.pid)
            self.child.stop()
            self.child = None
        self.state = "cold"
        self.trackers = {}

    def warmup(self):
        self._run(None, {})

    def __call__(self, arrays, params):
        return self._run(arrays, params)

    def _run(self, arrays, params):
        deadline = time.monotonic() + 110
        if not self.pool.lock.acquire(timeout=60):
            raise ToolUnavailable("model manager busy")
        try:
            if self.child and not self.child.alive():
                self.unload()
            op = params.get("op") if self.name == "sam3" else None
            token = params.get("tracker_id")
            if op in ("close", "update") and self.trackers.get(token, 0) <= time.monotonic():
                if op == "close":
                    return {}
                raise ToolError("unknown or expired SAM3 tracker")
            if not self.child:
                fraction = self.pool.admit(self.budget)
                log.info("starting %s", self.name)
                self.state = "loading"
                self.child = self.pool.factory(self.pool.launcher, self.name, fraction)
                self.child.start(deadline)
                self.state = "warm"
                log.info("%s ready pid=%d", self.name, self.child.pid)
            if arrays is None:
                return
            result = self.child.infer(arrays, params, deadline)
            if self.name == "sam3":
                now = time.monotonic()
                self.trackers = {k: v for k, v in self.trackers.items() if v > now}
                if op == "init":
                    token = str(result["tracker_id"].item())
                if op in ("init", "update"):
                    self.trackers[token] = now + TRACKER_TTL_S
                elif op == "close":
                    self.trackers.pop(token, None)
            return result
        except (OSError, EOFError, subprocess.SubprocessError) as exc:
            self.unload()
            raise ToolUnavailable(f"{self.name} worker failed ({type(exc).__name__}), "
                                  "check dfc-tool-manager logs") from exc
        finally:
            self.last_used = time.monotonic()
            self.pool.lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", required=True, type=Path)
    parser.add_argument("--idle-seconds", type=int, default=180)
    parser.add_argument("--reserve-mib", type=int, default=2048)
    args = parser.parse_args()
    if args.idle_seconds <= 0 or args.reserve_mib < 0 or not args.launcher.is_file():
        parser.error("invalid launcher, idle timeout or GPU reserve")
    logging.basicConfig(level=logging.INFO)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    cpu = Pool(args.launcher, idle=args.idle_seconds)
    gpu = Pool(args.launcher, idle=args.idle_seconds, reserve=args.reserve_mib)
    with ExitStack() as stack:
        servers = []
        for name, (port, budget) in TOOLS.items():
            backend = Backend(gpu if budget else cpu, name)
            stack.callback(backend.unload)
            server = make_server(("127.0.0.1", port), name, backend, managed=True)
            servers.append(stack.enter_context(server))
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        log.info("ready on loopback, idle=%ds reserve=%d MiB", gpu.idle, gpu.reserve)
        while not stop.wait(min(5, gpu.idle)):
            cpu.expire()
            gpu.expire()


if __name__ == "__main__":
    main()
