"""Concurrent background checkpoint pulls for the Policy Learning dashboard."""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace


@dataclass(frozen=True)
class PolicyPullStatus:
    """UI-safe snapshot of one background checkpoint transfer."""

    job_id: str
    state: str
    started_at: str
    finished_at: str | None = None
    transferred_bytes: int = 0
    fraction: float = 0.0
    rate: str = ""
    elapsed: str = ""
    checkpoint: str = ""
    detail: str = ""

    @property
    def running(self) -> bool:
        return self.state == "running"


_LOCK = threading.Lock()
_PULLS: dict[str, PolicyPullStatus] = {}
_THREADS: dict[str, threading.Thread] = {}


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def status(job_id: str) -> PolicyPullStatus | None:
    """Return the latest immutable status for one job's checkpoint pull."""
    with _LOCK:
        return _PULLS.get(str(job_id))


def _update_progress(job_id: str, update) -> None:
    with _LOCK:
        current = _PULLS.get(job_id)
        if current is None or not current.running:
            return
        _PULLS[job_id] = replace(
            current,
            transferred_bytes=max(0, int(update.transferred_bytes)),
            fraction=min(1.0, max(0.0, float(update.fraction))),
            rate=str(update.rate),
            elapsed=str(update.elapsed),
        )


def _run(
    job_id: str,
    pull: Callable[[Callable[[object], None]], object],
) -> None:
    try:
        policy = pull(lambda update: _update_progress(job_id, update))
    except Exception as exc:  # noqa: BLE001 - preserve failure for the dashboard
        with _LOCK:
            current = _PULLS[job_id]
            _PULLS[job_id] = replace(
                current,
                state="failed",
                finished_at=_now(),
                detail=str(exc) or type(exc).__name__,
            )
        return

    checkpoint = str(getattr(policy, "checkpoint", ""))
    with _LOCK:
        current = _PULLS[job_id]
        _PULLS[job_id] = replace(
            current,
            state="succeeded",
            finished_at=_now(),
            fraction=1.0,
            checkpoint=checkpoint,
            detail="Checkpoint pull complete.",
        )


def start(
    job_id: str,
    pull: Callable[[Callable[[object], None]], object],
) -> PolicyPullStatus:
    """Start one pull without blocking other jobs or the dashboard render.

    A second request for the same job is deduplicated while it is active. A
    completed or failed job can be started again, while different job IDs each
    receive an independent daemon worker and may transfer concurrently.
    """
    job_id = str(job_id)
    with _LOCK:
        existing = _PULLS.get(job_id)
        if existing is not None and existing.running:
            return existing
        current = PolicyPullStatus(
            job_id=job_id,
            state="running",
            started_at=_now(),
        )
        thread = threading.Thread(
            target=_run,
            args=(job_id, pull),
            name=f"dfc-policy-pull-{job_id}",
            daemon=True,
        )
        _PULLS[job_id] = current
        _THREADS[job_id] = thread
        thread.start()
        return current


def wait(job_id: str, timeout: float | None = None) -> PolicyPullStatus | None:
    """Wait for one transfer worker; primarily useful for orderly callers/tests."""
    with _LOCK:
        thread = _THREADS.get(str(job_id))
    if thread is not None:
        thread.join(timeout)
    return status(job_id)
