"""Local requests for offline replay after a rollout."""

import json
import re
import tempfile
import uuid
from pathlib import Path

FOCI = ("impact", "release", "sliding", "general")


def queue_sysid(outbox: Path, launch_id: str, decision_id: str, args: dict) -> dict:
    """Atomically publish a small JSON note. Only the operator supplies the directory."""
    if not isinstance(launch_id, str) or not re.fullmatch(r"[0-9a-f]{32}", launch_id):
        raise ValueError("queue_sysid requires a valid launch ID")
    if not isinstance(decision_id, str) or not decision_id.strip() or not decision_id.isprintable():
        raise ValueError("queue_sysid requires a valid decision ID")
    if not isinstance(args, dict) or set(args) != {"focus", "hypothesis"} or args["focus"] not in FOCI:
        raise ValueError("Supply only a focus (impact, release, sliding or general) and hypothesis")
    hypothesis = args["hypothesis"]
    if (not isinstance(hypothesis, str) or not hypothesis.strip()
            or len(hypothesis) > 500 or not hypothesis.isprintable()):
        raise ValueError("Provide a one-line physical hypothesis of 1–500 characters")
    note = {"version": 1, "launch_id": launch_id, "decision_id": decision_id,
            "focus": args["focus"], "hypothesis": hypothesis.strip()}
    try:
        outbox.mkdir(mode=0o700, parents=True, exist_ok=True)
        if outbox.is_symlink():
            raise ValueError("The system identification outbox cannot be a symbolic link")
        draft = None
        try:
            with tempfile.NamedTemporaryFile("w", dir=outbox, prefix=".sysid-", delete=False) as file:
                draft = Path(file.name)
                json.dump(note, file, allow_nan=False)
            draft.rename(outbox / f"{launch_id}-{uuid.uuid4().hex}.json")
        finally:
            if draft is not None:
                draft.unlink(missing_ok=True)
    except OSError:
        raise ValueError("Could not save the local system identification request") from None
    return {"queued": True, "focus": note["focus"], "status": "saved for offline replay"}
