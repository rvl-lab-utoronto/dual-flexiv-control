"""The run ledger: one JSON line per run, kept outside git.

It is what lets the catalog say how a skill has done ("3 of 5 at 8c27236"):
skill, commit, arguments, outcome and the run folder, appended when a run ends.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path


class Ledger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        line = json.dumps(record, default=str, sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as handle:
                handle.write(line + "\n")

    def records(self, skill: str | None = None, limit: int | None = None) -> list[dict]:
        """Newest last; a line that does not parse is skipped."""
        try:
            lines = self.path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict):
                continue
            if (skill is None or record.get("skill") == skill
                    or any(a.get("skill") == skill for a in record.get("attempts", []))):
                out.append(record)
        return out[-limit:] if limit else out

    def summary(self, commit: str | None = None) -> dict[str, dict]:
        """``{skill: {runs, successes, failures, at_commit: {...}, last}}``.

        Dry runs are counted apart (``dry_runs``): they never touched the tower.
        """
        out: dict[str, dict] = {}
        def attempts():
            for run in self.records():
                if "attempts" not in run:
                    yield run
                for attempt in run.get("attempts", []):
                    yield {**run, **attempt}

        for record in attempts():
            name = record.get("skill")
            if not name:
                continue
            item = out.setdefault(name, {"runs": 0, "successes": 0, "failures": 0, "dry_runs": 0,
                                         "at_commit": {"runs": 0, "successes": 0}, "last": None})
            if record.get("dry_run"):
                item["dry_runs"] += 1
            else:
                item["runs"] += 1
                item["successes"] += record.get("success") is True
                item["failures"] += record.get("success") is False
                if commit and record.get("commit") == commit:
                    item["at_commit"]["runs"] += 1
                    item["at_commit"]["successes"] += record.get("success") is True
            item["last"] = {key: record.get(key) for key in
                            ("t", "run_id", "commit", "success", "status", "error", "dry_run")}
        return out
