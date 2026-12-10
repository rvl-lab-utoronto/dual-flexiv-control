"""Run the agent's checked programs through the program server.

The agent submits its program, arms it, and waits while a person starts a
stream eval from the dashboard; then it reads the server's run report. The
agent never starts an eval, and a submitted program never enters the library.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_URL = "http://127.0.0.1:28100"


class ProgramServerError(RuntimeError):
    """The program server refused a request or cannot be reached."""


def _call(url: str, path: str, body: dict | None = None, timeout_s: float = 30.0):
    request = urllib.request.Request(
        url + path, data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read()).get("error")
        except ValueError:
            detail = str(exc)
        raise ProgramServerError(f"program server: {detail}") from None
    except OSError as exc:
        raise ProgramServerError(
            f"cannot reach the program server at {url} ({exc}); start it with "
            "`clients/dfc_program_server/serve.sh start`, or run the agent with --runner direct"
        ) from None


def _load_frames(folder: str | None, when: str) -> dict:
    """``{camera_key: RGB frame}`` the server saved for one run."""
    if not folder:
        return {}
    try:
        import cv2
    except ImportError:
        return {}
    frames = {}
    for path in sorted(Path(folder).glob(f"{when}_*.jpg")):
        image = cv2.imread(str(path))
        if image is not None:
            frames[path.stem[len(when) + 1:]] = np.ascontiguousarray(image[..., ::-1])
    return frames


class ServerRunner:
    """``runner(source, path) -> (result, home) | None`` for :class:`~.loop.Agent`."""

    def __init__(self, url: str = DEFAULT_URL, *, session: str, sides, parameters_file: str | None,
                 say=print, poll_s: float = 0.5, wait_s: float | None = None):
        self.url = url.rstrip("/")
        self.session = "".join(c if c.isalnum() else "_" for c in session)
        self.sides = list(sides)
        self.parameters_file = parameters_file
        self.say = say
        self.poll_s = float(poll_s)
        self.wait_s = wait_s
        self.count = 0
        _call(self.url, "/status", timeout_s=3.0)  # fail early, with the hint

    def __call__(self, source: str, path: Path):
        self.count += 1
        name = f"agent_{self.session}_{self.count:02d}"
        _call(self.url, "/programs", {"name": name, "source": source})
        before = (_call(self.url, "/status").get("last_run") or {}).get("run_id")
        _call(self.url, "/select", {"entry": name, "parameters_file": self.parameters_file,
                                    "sides": self.sides})
        self.say(f"[dfc-agent] armed {name} on the program server; start a stream eval in the "
                 "dashboard to run it. Ctrl-C to stop without running.")
        deadline = None if self.wait_s is None else time.monotonic() + self.wait_s
        try:
            while True:
                status = _call(self.url, "/status")
                last = status.get("last_run") or {}
                if last.get("run_id") and last["run_id"] != before and last.get("entry") == name:
                    break
                selection = status.get("selection") or {}
                if status["state"] != "running" and selection.get("entry") != name:
                    self.say(f"[dfc-agent] {name} was disarmed on the program server")
                    return None
                if deadline is not None and time.monotonic() > deadline:
                    return None
                time.sleep(self.poll_s)
        except KeyboardInterrupt:
            try:
                _call(self.url, "/deselect", {})
            except ProgramServerError:
                pass
            return None
        report = _call(self.url, f"/runs/{last['run_id']}")
        result = {key: report.get(key) for key in (
            "error", "finished", "rows", "seconds", "results", "dry_run", "status", "end_reason",
            "q_before", "q_after")}
        result["results"] = result["results"] or {}
        result["status"] = result["status"] or {}
        result["q_before"] = result["q_before"] or {}
        result["q_after"] = result["q_after"] or {}
        result["before"] = _load_frames(report.get("folder") or last.get("folder"), "before")
        result["after"] = _load_frames(report.get("folder") or last.get("folder"), "after")
        home = {side: np.asarray(q, dtype=np.float64) for side, q in (report.get("home") or {}).items()}
        return result, home
