"""Small cross-process run reports under ``<runtime_dir>/<run_id>/reports/``.

Nodes are spawned processes, so a fact one of them learns late in a run (which
episode the recorder committed, why an arm left control) cannot be handed back
to the session daemon as a Python object. Each report is one atomically
replaced JSON file with a single writer, the same pattern as the stream
registry, and carries the wall-clock time it was written so a reader can reject
a report left behind by an earlier run.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .streams.registry import sanitize

#: The eval episode a rollout consumer committed: where it lives and its index.
SAVED_EPISODE = "eval_saved_episode"

#: How an eval rollout ended, as its consumer saw it: ``failure`` (why it failed,
#: e.g. the error a skill ended with; None when it did not), ``skill`` (the skill
#: a skill run launched, else None) and ``stop_reason``. A failed rollout still
#: exits cleanly, so the session cannot tell it from its exit code.
EVAL_END = "eval_end"


def arm_fault_report(side: str) -> str:
    """Report name for the reason arm ``side`` last left control on its own."""
    return f"arm_fault_{side}"


def arm_control_report(side: str, consumer_pid: int) -> str:
    """The setpoint writer identifies a single run within a persistent session.

    A later consumer can take control while the previous one finishes encoding.
    Their reports must remain independent even though they share a run_id.
    """
    return f"arm_control_{side}_{consumer_pid}"


def report_path(runtime_dir, run_id: str, name: str) -> Path:
    return Path(runtime_dir) / run_id / "reports" / f"{sanitize(name)}.json"


def write_report(runtime_dir, run_id: str, name: str, payload: dict) -> None:
    """Atomically publish ``payload`` (plus a ``ts`` stamp) as report ``name``."""
    path = report_path(runtime_dir, run_id, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**payload, "ts": time.time()}))
    os.replace(tmp, path)


def read_report(
    runtime_dir, run_id: str, name: str, since_ts: float | None = None
) -> dict | None:
    """Return report ``name``, or None when absent, torn, or older than ``since_ts``."""
    try:
        value = json.loads(report_path(runtime_dir, run_id, name).read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    if since_ts is not None:
        try:
            if float(value.get("ts")) < since_ts:
                return None
        except (TypeError, ValueError):
            return None
    return value


def clear_report(runtime_dir, run_id: str, name: str) -> None:
    """Forget report ``name`` so the next run cannot read a stale one."""
    try:
        report_path(runtime_dir, run_id, name).unlink()
    except OSError:
        pass
