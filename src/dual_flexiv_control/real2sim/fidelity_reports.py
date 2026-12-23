"""Where the fidelity measurements of real rollouts are kept, and what they add up to.

``scripts/sim_fidelity.py`` writes one folder per measured launch (``report.json``, ``start.png``,
``looks/NN.png``); this module is the one place that knows where those folders are and how to read
them, for the page that shows them and for whatever reads them next. It needs neither the
simulator nor a recording.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

_LAUNCH = re.compile(r"[0-9A-Za-z_-]{1,64}")
_PICTURE = re.compile(r"start\.png|looks/\d{2,4}(_put_right)?\.png")


def folder(runtime) -> Path:
    """The folder under a runtime folder that holds one folder per measured launch."""
    return Path(runtime) / "agent" / "sim" / "fidelity"


def index(runtime) -> list:
    """Every measured launch with the time its report was written (ns), in the folder's own order."""
    found = []
    try:
        entries = sorted(folder(runtime).iterdir())
    except OSError:
        return found
    for entry in entries:
        try:
            found.append((entry.name, (entry / "report.json").stat().st_mtime_ns))
        except OSError:
            continue
    return found


def read(runtime, launch: str) -> dict | None:
    """One launch's report, or None where there is none that can be read."""
    if not _LAUNCH.fullmatch(launch):
        return None
    path = folder(runtime) / launch / "report.json"
    try:
        report = json.loads(path.read_text())
        report["summary"]["grasps"], report["spans"], report["start"]["of"], report["recording"]["seconds"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    report.setdefault("measured_at", path.stat().st_mtime)
    return report


def picture(runtime, launch: str, name: str) -> Path | None:
    """The file of one of a launch's pictures (``start.png``, ``looks/07.png``), if it is there."""
    if not _LAUNCH.fullmatch(launch) or not _PICTURE.fullmatch(name):
        return None
    path = folder(runtime) / launch / name
    return path if path.is_file() else None


def span_pictures(runtime, report: dict, row: dict) -> dict:
    """The names of the pictures of the table as a span began and as it ended.

    It began with the simulated blocks put right, where any had to be; it ended as the simulation
    left them."""
    looks = row.get("looks") or {}
    names = {}
    before, after = looks.get("before"), looks.get("after")
    if before is not None:
        for name in (f"looks/{before:02d}_put_right.png", f"looks/{before:02d}.png"):
            if picture(runtime, report["launch"], name):
                names["before"] = name
                break
    if after is not None and picture(runtime, report["launch"], f"looks/{after:02d}.png"):
        names["after"] = f"looks/{after:02d}.png"
    return names


def _middle(values):
    values = [value for value in values if value is not None]
    return None if not values else round(float(statistics.median(values)), 2)


def held(row: dict) -> bool:
    """Whether the recording's jaw had something between its pads in this grasp."""
    return row["jaw"]["real"]["gripped"] != "nothing"


def totals(reports: list) -> dict:
    """What a task's measured rollouts add up to. Counts are sums; a real-against-simulated number
    is the middle one of the rollouts' own."""
    grasps = [row for report in reports for row in report["spans"] if row["kind"] == "grasp"]
    kept = [row for row in grasps if held(row)]
    rests = [report["summary"].get("start_at_rest") for report in reports]
    sides = sorted({side for report in reports for side in report["summary"]["arm"]})
    return {
        "rollouts": len(reports),
        "seconds": round(sum(report["recording"]["seconds"] for report in reports), 1),
        "grasps": {"same": sum(bool(row["same_outcome"]) for row in grasps), "of": len(grasps)},
        # The grasps that say most: an empty jaw closing on nothing comes out the same in any simulator.
        "grasps_that_held": {"same": sum(bool(row["same_outcome"]) for row in kept), "of": len(kept)},
        "start_blocks": {"placed": sum(report["start"]["blocks"] for report in reports),
                         "of": sum(report["start"]["of"] for report in reports)},
        "starts_at_rest": {"rested": sum(rest["blocks_moved"] == 0 for rest in rests if rest),
                           "of": sum(rest is not None for rest in rests)},
        "arm": {side: {
            "behind_targets_ms": {name: _middle(report["summary"]["arm"].get(side, {}).get("behind_targets_ms", {}).get(name)
                                                for report in reports) for name in ("real", "sim")},
            "tool_apart_rms_mm": _middle(report["summary"]["arm"].get(side, {}).get("tool_apart_rms_mm")
                                         for report in reports)} for side in sides},
        "jaw": {key: {name: _middle(report["summary"]["jaw"][key][name] for report in reports)
                      for name in ("real", "sim")} for key in ("close_s", "open_s", "width_mm", "force_n")},
        "table_apart_after_a_span": _middle(report["summary"]["table_apart_blocks"]["after_a_span"]
                                            for report in reports),
        "blocks_drifted": {"blocks": sum(report["summary"]["blocks_drifted"]["blocks"] for report in reports),
                           "spans": sum(report["summary"]["spans"] for report in reports)},
    }
