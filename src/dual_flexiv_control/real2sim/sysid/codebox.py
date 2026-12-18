"""Run untrusted simulator edits in a fresh, offline container with JSON-only I/O."""

import json
import math
import os
import re
import selectors
import subprocess
import tempfile
import time
import uuid

_IMAGE = re.compile(r"sha256:[0-9a-f]{64}")
_SOURCE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*\.py")
_RESULT_LIMIT = 8 << 20
_LOG_LIMIT = 128 << 10

# This bootstrap runs only in the disposable container. Route diagnostic prints
# (including native-library writes) to stderr and reserve stdout for the reply.
_BOOTSTRAP = """
import json, os, sys
reply = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
request = json.load(sys.stdin)
for name, text in request["sources"].items():
    with open(name, "x", encoding="utf-8") as file:
        file.write(text)
sys.path.insert(0, os.getcwd())
scope = {"__name__": "__main__", "inputs": request["inputs"]}
exec(compile(request["program"], "<replay>", "exec"), scope)
with reply:
    json.dump(scope["result"], reply, allow_nan=False)
"""


def resolve_image(name="dfc-policy:agent") -> str:
    """Pin an already installed, trusted runtime. Never pull or build an image."""
    if not isinstance(name, str) or not name or name.startswith("-") or "\0" in name:
        raise ValueError("invalid local image name")
    try:
        with tempfile.TemporaryDirectory() as config:
            response = subprocess.run(
                ["docker", "--config", config, "image", "inspect",
                 "--format", '{{if not (index .Config "Volumes")}}{{.Id}}{{end}}', "--", name],
                check=True, capture_output=True, text=True, timeout=10,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Cannot inspect local sysid image. Check Docker access and image tag") from exc
    image = response.stdout.strip()
    if not _IMAGE.fullmatch(image):
        raise RuntimeError("Expected one local sysid image without declared volumes")
    return image


def _exchange(process, payload, timeout_s):
    """Bound both streams during execution, even if the code bypasses Python's stdout."""
    deadline = time.monotonic() + timeout_s
    pending = memoryview(payload)
    buffers = {process.stdout: bytearray(), process.stderr: bytearray()}
    with selectors.DefaultSelector() as selector:
        os.set_blocking(process.stdin.fileno(), False)
        selector.register(process.stdin, selectors.EVENT_WRITE)
        for stream in buffers:
            selector.register(stream, selectors.EVENT_READ)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("simulator timed out")
            for key, _ in selector.select(remaining):
                stream = key.fileobj
                if stream is process.stdin:
                    try:
                        pending = pending[os.write(key.fd, pending[:65536]):]
                    except BrokenPipeError:
                        pending = b""
                    if not pending:
                        selector.unregister(stream)
                        stream.close()
                else:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(stream)
                        continue
                    buffers[stream].extend(chunk)
                    limit = _RESULT_LIMIT if stream is process.stdout else _LOG_LIMIT
                    if len(buffers[stream]) > limit:
                        raise ValueError("simulator output exceeded limit")
    try:
        status = process.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        raise ValueError("simulator timed out") from None
    if status:
        tail = buffers[process.stderr][-3000:].decode("utf-8", "replace")
        message = "".join(c for c in tail if c.isprintable() or c == "\n").strip()
        raise ValueError(f"simulator exited with code {status}\n{message}")
    try:
        result = json.loads(buffers[process.stdout])
        if not isinstance(result, dict):
            raise TypeError
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("simulator must return one finite JSON object") from None
    return result


def execute(image: str, sources: dict[str, str], program: str, inputs: dict,
            *, timeout_s: int = 90) -> dict:
    """Run program with imports of sources and a global inputs dict. Return its result dict."""
    if not isinstance(image, str) or not _IMAGE.fullmatch(image):
        raise ValueError("use resolve_image to pin a local image before execution")
    if not isinstance(sources, dict) or any(
        not isinstance(k, str) or not _SOURCE.fullmatch(k) or not isinstance(v, str)
        for k, v in sources.items()
    ):
        raise ValueError("expected flat Python source filenames and text")
    if not isinstance(program, str) or not isinstance(inputs, dict):
        raise TypeError("expected a Python program and JSON input object")
    if type(timeout_s) not in (int, float) or not 0 < timeout_s < math.inf:
        raise ValueError("expected a positive finite timeout")
    payload = json.dumps({"sources": sources, "program": program, "inputs": inputs},
                         allow_nan=False, separators=(",", ":")).encode()
    if len(payload) > 64 << 20:
        raise ValueError("simulator request exceeds 64 MiB")

    name = "dfc-sysid-" + uuid.uuid4().hex
    # An empty CLI config prevents Docker from injecting the user's HTTP proxy credentials.
    with tempfile.TemporaryDirectory() as config:
        docker = ["docker", "--config", config]
        cmd = [
            *docker, "run", "--rm", "-i", "--pull=never", "--name", name,
            "--network=none", "--ipc=private", "--read-only", "--user=65534:65534",
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=64",
            "--memory=2g", "--memory-swap=2g", "--cpus=2", "--log-driver=none",
            "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777", "--workdir=/tmp",
            "--env=NVIDIA_VISIBLE_DEVICES=void", "--env=OPENBLAS_NUM_THREADS=1",
            "--env=OMP_NUM_THREADS=1", "--env=MUJOCO_GL=disable",
            "--entrypoint=python", image, "-IBu", "-c", _BOOTSTRAP,
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as process:
            try:
                return _exchange(process, payload, timeout_s)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                    # Stopping the CLI alone can leave its container running.
                    subprocess.run([*docker, "rm", "-f", name], timeout=10, check=False,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
