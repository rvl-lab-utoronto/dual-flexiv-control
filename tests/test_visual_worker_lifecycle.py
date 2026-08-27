"""Regression tests for dashboard visualization-process ownership."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
import time
from pathlib import Path

import pytest

from dual_flexiv_control.process import ProcessNode


class _WaitForParentNode(ProcessNode):
    """Minimal node that records when its parent-death stop event fires."""

    name = "parent-death-test"

    def __init__(self, pid_path: str, stopped_path: str) -> None:
        self.pid_path = pid_path
        self.stopped_path = stopped_path

    def run(self, stop_event) -> None:
        Path(self.pid_path).write_text(str(os.getpid()))
        stop_event.wait()
        Path(self.stopped_path).write_text("stopped")


def _spawn_visual_child(kind: str, pid_path: str, stopped_path: str) -> None:
    """Act as the dashboard parent, then wait to be killed by the test."""
    if kind == "plotly":
        from dual_flexiv_control.plotly_dash.consumer import _run_isolated
    else:
        from dual_flexiv_control.viser.consumer import _run_isolated

    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    node = _WaitForParentNode(pid_path, stopped_path)
    child = ctx.Process(target=_run_isolated, args=(node, stop_event))
    child.start()
    while True:
        time.sleep(1.0)


def _wait_for(path: Path, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return True
        time.sleep(0.05)
    return path.exists()


def _pid_running(pid: int) -> bool:
    """Whether ``pid`` is running (a not-yet-reaped zombie counts as exited)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
    except FileNotFoundError:
        return False
    return state != "Z"


@pytest.mark.skipif(os.name != "posix", reason="dashboard deployment is POSIX")
@pytest.mark.parametrize("kind", ["plotly", "viser"])
def test_visual_worker_stops_when_dashboard_parent_is_killed(tmp_path, kind):
    """A detached visualization child must not survive an abrupt parent death."""
    pid_path = tmp_path / f"{kind}.pid"
    stopped_path = tmp_path / f"{kind}.stopped"
    ctx = mp.get_context("spawn")
    parent = ctx.Process(
        target=_spawn_visual_child,
        args=(kind, str(pid_path), str(stopped_path)),
    )
    child_pid = None
    parent.start()
    try:
        assert _wait_for(pid_path), "visual worker never started"
        child_pid = int(pid_path.read_text())

        os.kill(parent.pid, signal.SIGKILL)
        parent.join(timeout=5.0)
        assert not parent.is_alive()

        assert _wait_for(stopped_path), "visual worker did not observe parent death"
        deadline = time.monotonic() + 5.0
        while _pid_running(child_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_running(child_pid), "visual worker became an orphan"
    finally:
        if parent.is_alive():
            parent.kill()
            parent.join(timeout=5.0)
        if child_pid is not None and _pid_running(child_pid):
            os.kill(child_pid, signal.SIGKILL)

