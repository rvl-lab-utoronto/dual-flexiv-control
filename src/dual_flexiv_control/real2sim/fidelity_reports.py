"""Where the fidelity measurements of real rollouts are kept, and what they add up to.

``scripts/sim_fidelity.py`` writes one folder per measured launch (``report.json``, the simulated
replay ``bodies.npz``, pictures); this module is the one place that knows where those folders are
and how to read them, for the page that plays them back and for whatever reads them next. It needs
neither the simulator nor a recording.
"""

from __future__ import annotations

import json
import re
import statistics
import zipfile
from pathlib import Path

import numpy as np

_LAUNCH = re.compile(r"[0-9A-Za-z_-]{1,64}")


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


def bodies(runtime, launch: str) -> Path | None:
    """The file of a launch's simulated replay (every body's pose over time), if it was recorded."""
    if not _LAUNCH.fullmatch(launch):
        return None
    path = folder(runtime) / launch / "bodies.npz"
    return path if path.is_file() else None


def overlap_at(runtime, launch: str) -> int | None:
    """When a launch's replay was scored against its video (ns), or None. A score older than the replay is
    of an earlier one, and does not count."""
    replay = bodies(runtime, launch)
    if replay is None:
        return None
    try:
        scored = replay.with_name("iou.npz").stat().st_mtime_ns
    except OSError:
        return None
    return scored if scored >= replay.stat().st_mtime_ns else None


def overlap(runtime, launch: str) -> dict | None:
    """How far the task's objects overlap in the simulated and the real picture over a rollout: ``t`` (seconds
    into it) and ``iou`` (1 is every object where it was), or None where it was not scored. ``dists`` is how
    different the same two pictures look (DISTS, 0 is identical), where that was scored too."""
    if overlap_at(runtime, launch) is None:
        return None
    try:
        with np.load(folder(runtime) / launch / "iou.npz") as scored:
            t, iou = scored["t"], scored["iou"]
            dists = scored["dists"] if "dists" in scored else None
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None
    if not len(t) or len(t) != len(iou):
        return None
    return {"t": t, "iou": iou, **({"dists": dists} if dists is not None and len(dists) == len(t) else {})}


def video(report: dict) -> dict | None:
    """The recording's own video of a measured launch: its file, and ``offsets``, how far a second in
    the file is ahead of the report's time (``[from this second in the file, by this much]``, in
    order; more than one where the recorder stalled). None where the report names none, or the file
    is no longer there."""
    recording = report.get("recording") or {}
    named = recording.get("video") or {}
    try:
        path, dataset = Path(named["path"]), Path(recording["dataset"])
        offsets = [[float(at), float(by)] for at, by in named.get("offsets") or [[0., named["at_trace_start_s"]]]]
    except (KeyError, TypeError, ValueError):
        return None
    if not offsets or any(later[0] <= earlier[0] for earlier, later in zip(offsets, offsets[1:])):
        return None
    # Only a video inside the dataset the report itself was measured from.
    if path.suffix != ".mp4" or not path.is_absolute() or ".." in path.parts \
            or not path.is_relative_to(dataset / "videos") or not path.is_file():
        return None
    return {"path": path, "offsets": offsets}


def video_frames(report: dict) -> tuple | None:
    """The frames of the recording's video that fall inside the rollout: the number of the first one in the
    file, and the rollout's time (s) at each. None where they are not one piece."""
    noted = (report.get("recording") or {}).get("video") or {}
    try:
        fps, begins, seconds = (float(noted[name]) for name in ("fps", "begins_s", "seconds"))
        offsets = np.array(noted.get("offsets") or [[0., noted["at_trace_start_s"]]], dtype=float)
        until = float(report["recording"]["seconds"])
    except (KeyError, TypeError, ValueError):
        return None
    in_file = begins + np.arange(round(seconds * fps)) / fps
    t = in_file - offsets[np.clip(np.searchsorted(offsets[:, 0], in_file + 1e-6, side="right") - 1, 0, None), 1]
    inside = np.flatnonzero((t >= -.5 / fps) & (t <= until))
    if not len(inside) or np.any(np.diff(inside) != 1):
        return None
    return round(begins * fps) + int(inside[0]), t[inside].clip(0.)


def film(runtime, report: dict) -> dict | None:
    """The replay as the simulator's static camera films it, one frame for each of the recording's video:
    its file, and ``behind``, the second of that video its first frame belongs to. None where there is no
    film, or it is of an earlier replay."""
    replay = bodies(runtime, report["launch"])
    frames = video_frames(report)
    if replay is None or frames is None:
        return None
    path = replay.with_name("sim.mp4")
    try:
        if path.stat().st_mtime_ns < replay.stat().st_mtime_ns:
            return None
    except OSError:
        return None
    return {"path": path, "behind": round(frames[0] / float(report["recording"]["video"]["fps"]), 4)}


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
        "blocks_drifted": {"blocks": sum((report["summary"]["blocks_drifted"] or {"blocks": 0})["blocks"]
                                         for report in reports),
                           "spans": sum(report["summary"]["spans"] for report in reports)},
    }
