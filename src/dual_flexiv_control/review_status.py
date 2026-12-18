"""Shared on-disk handoff between the session and the offline reviewer."""

import fcntl
import json
import os
import re
import stat
import time
from pathlib import Path

LAUNCH_ID = re.compile(r"[0-9a-f]{32}")


def private_directory(path):
    path.mkdir(parents=True, mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("review directory must be private")
    return path


def write_json(path, data):
    """An interrupted write must never look like a successful review."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def skip_review(runtime_dir, launch_id):
    """Claim this launch before stopping it, using the worker's own lock and terminal state."""
    if not isinstance(launch_id, str) or not LAUNCH_ID.fullmatch(launch_id):
        raise ValueError("invalid review launch")
    root = private_directory(Path(runtime_dir) / "agent")
    folder = private_directory(private_directory(root / "reflections") / launch_id)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = folder / "status.json"
        if status.exists():
            raise ValueError("review already registered")
        write_json(status, {"launch_id": launch_id, "updated_at": time.time(), "status": "skipped",
                            "reason": "Operator cancelled episode and excluded it from review"})
