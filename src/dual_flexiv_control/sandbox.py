"""Docker lifecycle and bounded local IPC. Offline jobs never receive live streams."""

from __future__ import annotations

import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import uuid

import msgpack

DEFAULT_IMAGE = "dfc-policy:local"
MAX_FRAME = 130 << 20


def send(sock, data):
    payload = msgpack.packb(data, use_bin_type=True)
    if len(payload) > MAX_FRAME:
        raise ValueError("sandbox message too large")
    sock.settimeout(5)  # independent of the previous receive poll
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def receive(sock, timeout=120, *, stopped=lambda: False, process=None, max_frame=MAX_FRAME):
    deadline = time.monotonic() + timeout

    def read(size):
        data = bytearray()
        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("sandbox response deadline exceeded")
            if stopped():
                raise RuntimeError("sandbox cancelled")
            sock.settimeout(min(remaining, 0.2))
            try:
                chunk = sock.recv(size - len(data))
            except TimeoutError:
                if process is not None and process.poll() is not None:
                    raise RuntimeError(f"sandbox exited with code {process.returncode}") from None
                continue
            if not chunk:
                raise RuntimeError("sandbox disconnected")
            data.extend(chunk)
        return data

    size, = struct.unpack("!I", read(4))
    if size > min(max_frame, MAX_FRAME):
        raise ValueError("sandbox message too large")
    data = msgpack.unpackb(read(size), raw=False)
    if not isinstance(data, dict):
        raise ValueError("invalid sandbox reply")
    if "worker_error" in data:
        raise RuntimeError(str(data["worker_error"])[:4000])
    return data


def image_id(image):
    try:
        return subprocess.run(["docker", "image", "inspect", "--format={{.Id}}", "--", image],
                              check=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"cannot inspect local Docker image {image!r}: {exc}") from exc


def command(name, directory, image, job):
    # Both workers use compiled kinematics and planning. Only the separate docs
    # job should read the source index. Old workspaces fail the read_api handshake.
    workspace = job == "workspace"
    options = (["--tmpfs=/opt/dfc/dual_flexiv_control/tools/_reference:ro,noexec,nosuid,nodev,size=4k",
                "--entrypoint=python"] if workspace else [])
    args = ["-m", "dfc_skill_server.workspace"] if workspace else [job]
    return ["docker", "run", "--rm", "--pull=never", "--name", name,
            "--network=none", "--ipc=private", "--read-only", "--user=65534:65534",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=96",
            "--memory=4g", "--cpus=2", "--log-driver=none",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=256m,mode=1777",
            "--mount", f"type=bind,src={directory},dst=/inputs,readonly",
            *options, image, *args]


class Worker:
    """One private socket, immutable input snapshot, disposable non-root process."""

    def __init__(self, image, files, job, timeout_s=30, stopped=lambda: False):
        self.name = "dfc-" + uuid.uuid4().hex
        self.temp = tempfile.TemporaryDirectory(prefix="dfc-")
        self.process = self.sock = None
        self.stopped = stopped
        try:
            directory = Path(self.temp.name) / "inputs"
            directory.mkdir()
            directory.chmod(0o755)  # private outer directory stays 0700 on the host
            for key, data in files.items():
                if Path(key).is_absolute() or ".." in Path(key).parts or len(Path(key).parts) > 2:
                    raise ValueError("invalid input filename")
                dest = directory / key
                dest.parent.mkdir(exist_ok=True)
                dest.parent.chmod(0o755)
                dest.write_bytes(data)
                dest.chmod(0o444)
            with socket.socket(socket.AF_UNIX) as listener:
                path = directory / "worker.sock"
                listener.bind(str(path))
                path.chmod(0o666)
                listener.listen(1)
                listener.settimeout(0.1)
                deadline = time.monotonic() + timeout_s
                self.process = subprocess.Popen(command(self.name, directory, image, job),
                                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                                stderr=subprocess.DEVNULL)
                while True:
                    if stopped() or self.process.poll() is not None:
                        raise RuntimeError(f"Docker worker unavailable (exit {self.process.returncode})")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Docker worker start timed out")
                    try:
                        self.sock, _ = listener.accept()
                        self.sock.settimeout(5)
                        break
                    except TimeoutError:
                        continue
        except BaseException:
            self.close()
            raise

    def receive(self, timeout=120, *, max_frame=MAX_FRAME):
        return receive(self.sock, timeout, stopped=self.stopped, process=self.process,
                       max_frame=max_frame)

    def close(self):
        if self.sock:
            self.sock.close()
        if self.process:
            try:
                self.process.wait(timeout=0.4)
            except subprocess.TimeoutExpired:
                try:
                    subprocess.run(["docker", "rm", "-f", self.name], capture_output=True, timeout=5)
                finally:
                    if self.process.poll() is None:
                        self.process.kill()
                    self.process.wait()
        self.temp.cleanup()


def respond_model(worker, query, message):
    """Only bounded numerical predictions are allowed on the model channel."""
    if set(message) != {"type", "side", "request"} or message["type"] != "model":
        raise ValueError("invalid model request")
    try:
        reply = {"model": query(message["side"], message["request"])}
    except (ValueError, KeyError, RuntimeError, OSError) as exc:
        reply = {"model_error": str(exc)[:500]}
    send(worker.sock, reply)


def offline(image, files, job, timeout_s):
    if job not in ("probe", "catalog", "check", "docs") or not 0 < timeout_s < math.inf:
        raise ValueError("invalid offline job or timeout")
    digest = image_id(image)
    deadline = time.monotonic() + timeout_s
    worker = Worker(digest, files, job, timeout_s)
    try:
        query = None
        while True:
            reply = worker.receive(deadline - time.monotonic())
            if job != "check" or reply.get("type") != "model":
                return {**reply, "image_id": digest}
            if query is None:
                import json
                from .interfaces.flexiv.studio_service import model_router

                # No sensor rings, live service, or worker-selected addresses.
                query = model_router(json.loads(files["check.json"])["sides"])
            respond_model(worker, query, reply)
    finally:
        worker.close()


def skill_files(directory):
    """Take a read-only snapshot of public Python files. Never import from this location."""
    from .refine import _read, _skill

    files = {"skills/" + p.name: _read(p) for p in Path(directory).iterdir() if _skill(p.name)}
    if not files:
        raise ValueError("empty skills directory")
    return files


def execute(source, observation, *, skills, rig="bimanual", sides=("right",), task=None,
            parameters=None, calibration=None, rows=1, image=DEFAULT_IMAGE, timeout_s=60):
    """Preflight a candidate generator inside Docker on a frozen observation dict or NPZ bytes.

    Supply raw task settings and an optional rig calibration separately. No host client,
    camera, tool endpoint or credential is passed through. Defaults to the first target.
    """
    import io
    import json

    import numpy as np

    if not isinstance(observation, bytes):
        buffer = io.BytesIO()
        np.savez(buffer, **observation)
        observation = buffer.getvalue()
    if rows < 1:
        raise ValueError("rows must be positive")
    files = skill_files(skills)
    files["program.py"] = source.encode()
    files["observation.npz"] = observation
    if calibration is not None:
        files["workspace.json"] = json.dumps(calibration, allow_nan=False).encode()
    files["check.json"] = json.dumps({"rig": rig, "task": task, "sides": sides, "rows": rows,
                                      "parameters": parameters or {}}, allow_nan=False).encode()
    return offline(image, files, "check", timeout_s)
