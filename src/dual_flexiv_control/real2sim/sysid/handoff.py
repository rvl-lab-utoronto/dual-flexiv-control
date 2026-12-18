"""Read a local Opus request without passing launch or report data to a provider."""

import fcntl
import json
import re
import sys
import time
from pathlib import Path


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _verify_report(runtime: Path, launch: str) -> None:
    # The skill server writes this artifact only after the rollout ends. A fault can
    # leave finished=false, and the bounded decision log can omit older requests.
    path = runtime.expanduser().resolve() / "skill_runs" / launch / "report.json"
    try:
        if not path.is_file() or path.resolve(strict=True) != path:
            raise ValueError("missing or linked report")
        report = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError):
        raise ValueError(
            "No readable final skill report. Wait for the episode to end and check the runtime."
        ) from None
    if (
        not isinstance(report, dict)
        or report.get("launch_id") != launch
        or report.get("agent_mode") != "continuous"
        or type(report.get("finished")) is not bool
    ):
        raise ValueError("Expected a final continuous skill report for the handoff launch")


def _note(path: Path) -> dict:
    try:
        path = path.expanduser()
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024:
            raise ValueError("expected a small regular file")
        note = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    except (OSError, ValueError, RecursionError):
        raise ValueError("Expected a readable JSON handoff file without duplicate fields") from None
    fields = {"version", "launch_id", "decision_id", "focus", "hypothesis"}
    if (not isinstance(note, dict) or set(note) != fields
            or type(note["version"]) is not int or note["version"] != 1):
        raise ValueError("Expected a version 1 queue_sysid handoff")
    launch, decision = note["launch_id"], note["decision_id"]
    if not isinstance(launch, str) or not re.fullmatch("[a-f0-9]{32}", launch):
        raise ValueError("Invalid handoff launch ID")
    if not isinstance(decision, str) or not decision.strip() or not decision.isprintable():
        raise ValueError("Invalid handoff decision ID")
    if note["focus"] not in ("impact", "release", "sliding", "general"):
        raise ValueError("Invalid handoff focus")
    hypothesis = note["hypothesis"]
    if (not isinstance(hypothesis, str) or not hypothesis.strip()
            or len(hypothesis) > 500 or not hypothesis.isprintable()):
        raise ValueError("Expected a one-line hypothesis of 1–500 characters")
    return note


def read_handoff(
    path: Path, *, runtime: Path | None = None, share_hypothesis: bool = False
) -> dict[str, str]:
    """Validate the outbox record. Omit runtime only when previewing locally."""
    note = _note(path)
    if runtime is not None:
        _verify_report(runtime, note["launch_id"])
    context = {"focus": note["focus"]}
    if share_hypothesis is True:
        context["hypothesis"] = note["hypothesis"].strip()
    return context


def wait_for_opus(outbox: Path, runtime: Path, timeout_s: int) -> Path:
    """Arm a single job. Ignore old requests and wait for the selected rollout to end."""
    if timeout_s <= 0:
        raise ValueError("expected a positive timeout for Opus")
    outbox = outbox.expanduser()
    outbox.mkdir(mode=0o700, parents=True, exist_ok=True)
    if outbox.is_symlink():
        raise ValueError("expected an outbox directory without a symlink")
    deadline = time.monotonic() + timeout_s
    with (outbox / ".listener.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another listener is waiting in this outbox") from None
        existing = set(outbox.glob("*.json"))
        print(f"Waiting for one new Opus request in {outbox}", file=sys.stderr, flush=True)
        pending = None
        while time.monotonic() < deadline:
            if pending is None:
                for path in sorted(set(outbox.glob("*.json")) - existing):
                    if re.fullmatch(r"[0-9a-f]{32}-[0-9a-f]{32}\.json", path.name):
                        launch = _note(path)["launch_id"]
                        if not path.name.startswith(launch + "-"):
                            raise ValueError("Opus request filename and launch ID disagree")
                        pending = path
                        break
            if pending is not None:
                try:
                    # The server writes report.json in place. It may still be incomplete.
                    _verify_report(runtime, launch)
                except ValueError:
                    pass
                else:
                    return pending
            time.sleep(0.5)
    raise ValueError("timed out waiting for an Opus request and its matching final report")
