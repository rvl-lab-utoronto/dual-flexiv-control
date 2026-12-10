"""Each arm's last measured joint positions, kept across session restarts.

The session daemon writes ``<runtime_dir>/last_seen.json`` while an arm
publishes; the dashboards read it when the arm is down, to say when it was last
seen and to draw it where it was. The pose is history, not a measurement: the
arm may have been moved by hand or from the pendant since.
"""

from __future__ import annotations

import json
import os
import time

FILE = "last_seen.json"


def path(runtime_dir: str) -> str:
    return os.path.join(runtime_dir, FILE)


def read(runtime_dir: str) -> dict[str, dict]:
    """``{side: {"q": [7 floats], "t": wall-clock seconds}}``; ``{}`` when absent or unreadable."""
    try:
        with open(path(runtime_dir), encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, ValueError):
        return {}
    out = {}
    for side, entry in (raw.items() if isinstance(raw, dict) else ()):
        try:
            q, t = [float(x) for x in entry["q"]], float(entry["t"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(q) >= 7 and all(x == x and abs(x) < 1e3 for x in q):
            out[str(side)] = {"q": q, "t": t}
    return out


def write(runtime_dir: str, side: str, q, t: float | None = None) -> None:
    """Record ``side``'s joint positions (atomic replace; other sides are kept)."""
    entries = read(runtime_dir)
    entries[side] = {"q": [round(float(x), 6) for x in q], "t": time.time() if t is None else float(t)}
    target = path(runtime_dir)
    tmp = f"{target}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(entries, handle)
    os.replace(tmp, target)


def age_text(t: float, now: float | None = None) -> str:
    """``"01:54 (3 h ago)"`` — the local clock time, the date when not today, and the age."""
    now = time.time() if now is None else now
    age = max(0.0, now - t)
    if age < 90:
        ago = f"{int(age)} s ago"
    elif age < 90 * 60:
        ago = f"{int(age // 60)} min ago"
    elif age < 36 * 3600:
        ago = f"{int(age // 3600)} h ago"
    else:
        ago = f"{int(age // 86400)} d ago"
    then, today = time.localtime(t), time.localtime(now)
    fmt = "%H:%M" if then[:3] == today[:3] else "%b %d %H:%M"
    return f"{time.strftime(fmt, then)} ({ago})"


class Cache:
    """``read`` that only re-opens the file when it changed."""

    def __init__(self, runtime_dir: str) -> None:
        self.runtime_dir, self._stamp, self._entries = runtime_dir, None, {}

    def current(self) -> dict[str, dict]:
        try:
            stat = os.stat(path(self.runtime_dir))
            stamp = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            stamp = None
        if stamp != self._stamp:
            self._stamp, self._entries = stamp, (read(self.runtime_dir) if stamp else {})
        return self._entries
