"""Read Jeju evaluation exports. Pair high-right camera frames with measured arm state."""

import hashlib
import io
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..pipeline import digest, source_hash
from ..records import split_for
from . import geometry, recordings, vision


def load_export(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        result = {
            key: z[key]
            for key in (
                "q",
                "q_cmd",
                "eef",
                "t",
                "t_len",
                "frame_index",
                "first",
                "src",
                "n_missing",
            )
        }
    n = len(result["q"])
    if (
        n < 2
        or result["q"].shape != (n, 7)
        or result["q_cmd"].shape not in ((n, 7), (n, 14))
        or result["eef"].shape != (n, 7)
        or result["t_len"].shape != (n,)
        or result["t"].ndim != 2
        or result["t"].shape[1] != 2
        or not np.issubdtype(result["t_len"].dtype, np.integer)
        or not np.array_equal(result["frame_index"], np.arange(n))
        or int(result["n_missing"]) != 0
    ):
        raise ValueError("incomplete or misaligned Jeju arrays")
    # Exports with a parked second arm include another seven columns.
    result["q_cmd"] = result["q_cmd"][:, :7]
    for key in ("q", "q_cmd", "eef", "t"):
        if not np.all(np.isfinite(result[key])):
            raise ValueError(f"non-finite {key}")
    return result


def complete_groups(labels, available, cohort):
    """Group before filtering dates or local files. A partial export can never pass."""
    groups = defaultdict(list)
    for key, row in labels.items():
        if row["metric_success"] is not None:
            groups[key[0], tuple(row["cond"] or [])].append(key)
    eligible = set()
    expected = set(range(cohort["positions"]))
    for keys in groups.values():
        if len(keys) != len(expected) or {labels[k]["pos"] for k in keys} != expected:
            continue
        if not all(k in available and labels[k]["at"] for k in keys):
            continue
        completed = max(labels[k]["at"] for k in keys)
        if completed[:7] in cohort["completion_months"]:
            eligible.update(keys)
    return eligible


def index(root, config):
    outcomes = json.loads((root / "jeju_outcomes.json").read_text())
    paths = sorted((root / "ex").glob("pusht*/ep[0-9]*.npz"))
    if not paths:
        raise ValueError(f"no Jeju evaluation exports in {root}/ex")
    labels = {}
    for group, record in outcomes.items():
        for row in record["eps"]:
            key = (group, row["ep"])
            if key in labels:
                raise ValueError(f"duplicate outcome for {key}")
            labels[key] = row
    local = {(path.parent.name, int(path.stem[2:])): path for path in paths}
    if len(local) != len(paths):
        raise ValueError("duplicate Jeju episode export")
    eligible = complete_groups(labels, local, config["cohort"]) if "cohort" in config else local
    for (group, episode), path in local.items():
        if (group, episode) not in labels:
            raise ValueError(f"missing Jeju outcome for {group} episode {episode}")
        if (group, episode) not in eligible:
            continue
        row = labels[group, episode]
        yield (
            path,
            {
                "id": f"{group}/{path.name}",
                "split": split_for(group, config),
                "conditions": row["cond"],
                "condition": "+".join(row["cond"]) or "default",
                "position": row["pos"],
                "success": row["metric_success"],
                "annotation": row["ann_success"],
                "steps": row["steps"],
                "at": row["at"],
            },
        )


def prepare(root, output, config, jobs):
    files = list(index(root, config))
    anchor = config["calibration"]["episode"]
    if not any(e["id"] == anchor and e["split"] == "train" for _, e in files):
        raise ValueError("camera calibration requires its training episode")
    camera = geometry.calibrate(config["calibration"])
    cache = output / "observations"
    cache.mkdir(exist_ok=True, parents=True)
    version = digest(
        [
            camera,
            config["calibration"],
            *[source_hash(p) for p in (__file__, geometry.__file__, vision.__file__)],
        ]
    )

    use_video = config.get("track_recordings", False)
    if use_video:
        tracks, views = recordings.prepare(
            root / "camera", output, files, camera["pixel_to_xy"], config["fps"], jobs
        )

    def process(item):
        path, entry = item
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        inputs = [version, checksum]
        if use_video:
            video, indices, slot = views[entry["id"]]
            with np.load(tracks / entry["id"]) as track:
                detections = track["track"]
                entry.update(
                    video=video.relative_to(root).as_posix(),
                    video_sha256=str(track["sha256"]),
                    synchronized=int(np.sum(indices >= 0)),
                )
            inputs.extend(
                [
                    tracks.name,
                    entry["video_sha256"],
                    indices.tolist(),
                    source_hash(recordings.__file__),
                ]
            )
        name = digest(inputs)[:24] + ".npz"
        target = cache / name
        if not target.exists():
            z = load_export(raw)
            labels = vision.track(z["t"], z["t_len"], camera["pixel_to_xy"])
            extra = {}
            if use_video:
                if str(z["src"]) != slot:
                    raise ValueError(f"High-right camera source mismatch for {path}")
                labels, fallback = recordings.combine(labels, detections, indices)
                extra = {"video_index": indices, "sparse_fallback": fallback}
            tip = geometry.tool(z["eef"], config["calibration"]["tool_extension_m"])
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
                np.savez(
                    tmp,
                    pose=labels[:, :3],
                    confidence=labels[:, 3],
                    tip=tip,
                    eef_y_m=z["eef"][:, 1],
                    q=z["q"],
                    target=z["q_cmd"],
                    first=z["first"],
                    source=z["src"],
                    **extra,
                )
            os.replace(tmp.name, target)
        with np.load(target) as z:
            confidence = z["confidence"]
            entry.update(
                sha256=checksum,
                file=name,
                frames=len(confidence),
                source=str(z["source"]),
                labels=int((confidence >= 0.72).sum()),
            )
        if entry["steps"] is not None and entry["frames"] != entry["steps"]:
            raise ValueError(f"Jeju outcome length mismatch for {entry['id']}")
        return entry

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        entries = list(pool.map(process, files))
    return {"episodes": entries, "camera": camera, "config": config}
