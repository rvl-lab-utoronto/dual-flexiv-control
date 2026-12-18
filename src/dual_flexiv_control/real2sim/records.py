"""Read only committed DFC LeRobot v3 rows. No decoder, Hub or robot connection."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..collection.dataset_metadata import read_dataset_metadata
from ..datasets import EpisodeRef


@dataclass
class Motion:
    side: str
    start: int
    q: np.ndarray
    target: np.ndarray
    axial: np.ndarray
    time: np.ndarray


def split_for(run_id, config):
    if not all(isinstance(r, str) for r in config["test"] + config["val"]):
        raise ValueError("quote DFC run IDs as strings in the split configuration")
    if set(config["test"]) & set(config["val"]):
        raise ValueError("validation and test sessions overlap")
    if not run_id:
        raise ValueError("missing DFC run_id")
    return next((s for s in ("val", "test") if run_id in config[s]), "train")


def segments(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [slice(int(i), int(j)) for i, j in edges.reshape(-1, 2)]


def motions(data, features):
    """Cut at stale samples, clock discontinuities and gaps in command coverage."""
    tick = data["viz.tick_timestamp_ns"].reshape(-1)
    time = (tick - tick[0]) * 1e-9
    for side in ("left", "right"):

        def select(key, field, side=side):
            names = features[key]["names"]
            return data[key][:, [names.index(f"{side}.{field}.{j}") for j in range(7)]]

        if f"{side}.q.0" not in features["observation.state"]["names"]:
            continue
        q = select("observation.state", "q")
        target = select("action", "q_d")
        valid = np.isfinite(q).all(axis=1) & np.isfinite(target).all(axis=1)
        valid &= data[f"eval.commanded.{side}"].reshape(-1) == 1
        dt = np.diff(time, prepend=time[0] - 1 / 15)
        valid &= (dt > 0.035) & (dt < 0.1)

        def fresh(key, side=side):
            prefix = f"viz_meta.{side}.{key}"
            age = (tick - data[prefix + ".timestamp_ns"].reshape(-1)) * 1e-9
            return (data[prefix + ".valid"].reshape(-1) == 1) & (age >= -0.005) & (age < 0.05)

        valid &= fresh("q")
        # Local TCP z, positive when the tip is resisted. Keep arm data if FT is absent.
        force = np.full(len(q), np.nan)
        if f"viz.{side}.wrench" in data:
            force = np.where(fresh("wrench"), -data[f"viz.{side}.wrench"][:, 2], np.nan)
        for interval in segments(valid):
            if interval.stop - interval.start < 16:
                continue
            if np.ptp(target[interval], axis=0).max() < 0.01:
                continue
            yield Motion(
                side, interval.start, q[interval], target[interval], force[interval], time[interval]
            )


def read_rows(ref, row, info):
    relative = info["data_path"].format(
        chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
    )
    path = ref.dataset_path / relative
    columns = ["frame_index", "observation.state", "action", "viz.tick_timestamp_ns"]
    for side in ("left", "right"):
        if f"{side}.q.0" not in info["features"]["observation.state"]["names"]:
            continue
        columns.append(f"eval.commanded.{side}")
        for signal in ("q", "wrench"):
            if signal == "wrench":
                if f"viz.{side}.wrench" not in info["features"]:
                    continue
                columns.append(f"viz.{side}.wrench")
            for field in ("valid", "timestamp_ns"):
                columns.append(f"viz_meta.{side}.{signal}.{field}")
    table = pq.read_table(path, columns=columns, filters=[("episode_index", "=", ref.episode_index)])
    data = {k: np.asarray(table[k].to_pylist()) for k in columns}
    if len(table) != row["length"] or not np.array_equal(
        data["frame_index"].ravel(), np.arange(row["length"])
    ):
        raise ValueError(f"{ref.label}: incomplete or out-of-order frames")
    return data


def discover(root: Path, config):
    """Join by dataset and episode, never by parquet filename or the latest run report."""
    for path in sorted(root.glob("*jenga*/meta/info.json")):
        directory = path.parents[1]
        info = json.loads(path.read_text())
        episodes = read_dataset_metadata(directory).get("episodes", {})
        rows = {}
        for index in sorted(path.parent.glob("episodes/*/*.parquet")):
            keys = ["episode_index", "length", "data/chunk_index", "data/file_index"]
            for row in pq.read_table(index, columns=keys).to_pylist():
                i = row["episode_index"]
                if i in rows:
                    raise ValueError(f"duplicate episode {directory.name}#{i}")
                rows[i] = row
        for i in range(info["total_episodes"]):
            ref = EpisodeRef(directory, f"dfc/{directory.name}", i)
            episode = episodes.get(str(i))
            entry = {"id": ref.label}
            if not episode or i not in rows:
                entry["excluded"] = "pending metadata"
                yield entry, [], {}
                continue
            rollout, policy = episode["rollout"], episode["policy"]
            entry.update(
                run_id=episode["run_id"],
                split=split_for(episode["run_id"], config),
                frames=rows[i]["length"],
                recorded_at=episode.get("recorded_at"),
                stop=rollout.get("stop_reason"),
            )
            if rollout.get("dry_run") or policy.get("control_kind") != "qpos" or info["fps"] != 15:
                entry["excluded"] = "requires hardware qpos at 15 Hz"
                yield entry, [], {}
                continue
            if rollout.get("recorded_timesteps") != rows[i]["length"]:
                raise ValueError(f"{ref.label}: DFC and LeRobot frame counts differ")
            data = read_rows(ref, rows[i], info)
            skill = (policy.get("server") or {}).get("skill") or {}
            result = (skill.get("results") or {}).get("jenga") or {}
            digest = hashlib.sha256(json.dumps([episode, info["features"]], sort_keys=True).encode())
            for name, values in data.items():
                digest.update(name.encode())
                digest.update(values.tobytes())
            entry.update(
                sha256=digest.hexdigest(), skill=skill.get("commit"), status=result.get("status")
            )
            tracks = list(motions(data, info["features"]))
            entry["motion_frames"] = {
                side: sum(len(t.q) for t in tracks if t.side == side)
                for side in sorted({t.side for t in tracks})
            }
            if not tracks:
                entry["excluded"] = "no continuous 16-frame arm motion spanning 0.01 rad"
            yield entry, tracks, result
