"""One decision workspace per rollout. Only the Docker worker evaluates Python."""

from __future__ import annotations

import base64
import contextlib
import io
import logging
import threading
import time

from dual_flexiv_control.sandbox import Worker, receive, send

from . import inspection_tools
from .shared import receive_streams, send_workspace_streams

_MAX_CODE = 32 << 10
_MAX_OUTPUT = 12_000
_MAX_ERROR = 3_000
_MAX_JPEG = 288 << 10
_MAX_FRAME = inspection_tools.MAX_REQUEST
_STARTUP_S = 20
_CELL_S = 10


def _result(reply):
    """Treat even a reply from the expected worker as untrusted data."""
    if (not isinstance(reply, dict) or set(reply) - {"output", "error", "image"}
            or not isinstance(reply.get("output"), str) or len(reply["output"]) > _MAX_OUTPUT
            or ("error" in reply and (not isinstance(reply["error"], str)
                                      or len(reply["error"]) > _MAX_ERROR))):
        raise ValueError("invalid Python workspace response")
    if "image" in reply:
        jpeg = reply["image"]
        if (not isinstance(jpeg, bytes) or len(jpeg) > _MAX_JPEG
                or not jpeg.startswith(b"\xff\xd8\xff") or not jpeg.endswith(b"\xff\xd9")):
            raise ValueError("invalid workspace JPEG")
        reply["image"] = base64.b64encode(jpeg).decode("ascii")
    return reply


class Workspace:
    """Start lazily, keep variables between calls, and never fall back to host execution."""

    def __init__(self, rig, episode, stopped):
        self.rig = rig
        self.streams = episode.streams
        self.stopped = stopped
        self.worker = None
        self._closed = threading.Event()
        self._busy = threading.Lock()

    def _cancelled(self):
        return self._closed.is_set() or self.stopped()

    def _start(self):
        skills = self.rig.skills
        if not getattr(skills, "image", None):
            raise RuntimeError("Python inspection requires a Docker skill worker")
        deadline = time.monotonic() + _STARTUP_S
        self.worker = Worker(skills.image, skills.inputs(), "workspace",
                             timeout_s=_STARTUP_S, stopped=self._cancelled)
        send(self.worker.sock, {"digest": skills.digest(), "parameters": self.rig.parameters})
        send_workspace_streams(self.worker.sock, self.streams, self.rig.sides, self.rig.cameras)
        if self.worker.receive(deadline - time.monotonic(), max_frame=8192) != {"type": "ready"}:
            raise RuntimeError("Python workspace did not become ready")

    def python(self, code: str) -> dict:
        try:
            if not isinstance(code, str) or len(code) > _MAX_CODE or len(code.encode()) > _MAX_CODE:
                raise ValueError
        except ValueError:
            return {"output": "", "error": "Python code must be valid UTF-8 of at most 32 KiB"}
        if not self._busy.acquire(blocking=False):
            return {"output": "", "error": "Python workspace is busy"}
        try:
            if self._cancelled():
                return {"output": "", "error": "Python workspace is closed"}
            if self.worker is None:
                self._start()
            deadline = time.monotonic() + _CELL_S
            send(self.worker.sock, {"code": code})
            while True:
                reply = self.worker.receive(deadline - time.monotonic(), max_frame=_MAX_FRAME)
                if reply.get("type") != "perception":
                    return _result(reply)
                inspection_tools.respond(self.worker, self.rig.tools, reply, deadline)
        except Exception as exc:
            self._discard()
            return {"output": "", "error": f"Workspace reset: {type(exc).__name__}: {exc}"[:_MAX_ERROR]}
        finally:
            self._busy.release()

    def _discard(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            try:
                worker.close()
            except Exception:
                # A Docker cleanup failure must not interrupt episode teardown.
                logging.getLogger(__name__).exception("Could not close the Python workspace")

    def close(self):
        self._closed.set()
        with self._busy:
            self._discard()


# Everything below runs in the disposable worker. It has no Episode, live policy
# worker socket, broker connection, credentials or writable host filesystem.
class _Output(io.StringIO):
    def write(self, text):
        remaining = _MAX_OUTPUT - self.tell()
        if len(text) > remaining:
            super().write(text[:remaining])
            marker = "\n[output truncated]"
            self.seek(_MAX_OUTPUT - len(marker))
            super().write(marker)
        else:
            super().write(text)
        return len(text)


def _jpeg(rgb):
    import cv2
    import numpy as np

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise ValueError("show expects an H x W x 3 uint8 RGB array")
    h, w = rgb.shape[:2]
    scale = 960 / max(h, w)
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    for quality in (85, 65, 35, 15):
        ok, data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and data.nbytes <= _MAX_JPEG:
            return data.tobytes()
    raise ValueError("could not encode a bounded JPEG")


def _cell(code, namespace):
    import ast
    import traceback

    output = _Output()
    result = {}

    def show(rgb):
        result["image"] = _jpeg(rgb)

    namespace["show"] = show
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        try:
            tree = ast.parse(code, filename="<workspace>")
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<workspace>", "exec"), namespace)  # noqa: S102
            if last is not None:
                value = eval(compile(ast.Expression(last.value), "<workspace>", "eval"), namespace)  # noqa: S307
                if value is not None:
                    print(repr(value))
        except BaseException:
            result["error"] = traceback.format_exc(limit=6)[-_MAX_ERROR:]
    result["output"] = output.getvalue()
    return result


def serve(sock, skills):
    """Worker entrypoint. Only perception requests and cell results leave the workspace."""
    import numpy as np

    job = receive(sock, timeout=5)
    if job["digest"] != skills.digest():
        raise ValueError("workspace library digest mismatch")
    sock.settimeout(5)
    streams, _ = receive_streams(sock, {})
    with streams:
        namespace = {"__name__": "__main__", "np": np, "streams": streams,
                     "skills": skills, "parameters": job["parameters"],
                     "tools": inspection_tools.InspectionTools(sock)}
        send(sock, {"type": "ready"})
        while True:
            request = receive(sock, float("inf"), max_frame=_MAX_CODE + 32)
            send(sock, _cell(request["code"], namespace))


if __name__ == "__main__":
    import socket

    from dual_flexiv_control.policy.code import load_skill_library

    with socket.socket(socket.AF_UNIX) as channel:
        channel.connect("/inputs/worker.sock")
        serve(channel, load_skill_library("/inputs/skills"))
