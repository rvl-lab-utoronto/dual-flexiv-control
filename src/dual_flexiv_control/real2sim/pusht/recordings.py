"""Index the original high-right camera and pair exposures with Jeju robot ticks."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as pq

from ..pipeline import digest, source_hash
from . import camera, geometry, vision


def pair_frames(ticks, exposures, fps):
    """Nearest exposure per robot tick. Never reuse a stale image to prove a return."""
    t, s = np.asarray(ticks, dtype=np.int64), np.asarray(exposures, dtype=np.int64)
    if (
        t.ndim != 1
        or s.shape != t.shape
        or not len(t)
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(s) < 0)
    ):
        raise ValueError("invalid high-right timestamps")
    # A repeated timestamp in the live recording is the same camera image.
    stamps, first = np.unique(s, return_index=True)
    right = np.searchsorted(stamps, t).clip(max=len(stamps) - 1)
    left = np.maximum(right - 1, 0)
    index = np.where(np.abs(stamps[left] - t) <= np.abs(stamps[right] - t), left, right)
    error = np.abs(stamps[index] - t)
    keep = error <= 1e9 / (2 * fps)
    duplicate = np.flatnonzero(np.diff(index) == 0)
    if len(duplicate):
        losers = duplicate + (error[duplicate] <= error[duplicate + 1])
        keep[losers] = False
    return np.where(keep, first[index], -1)


def video_files(folder, files, fps):
    """The static slot holds the policy view. Use the unmodified live view if augmented."""
    result = {}
    for ds in sorted({p.parent.name for p, _ in files}):
        base = folder / ds
        meta = json.loads((base / "meta/dfc.json").read_text())
        k = "videos/observation.images.static_left/"
        columns = [
            "episode_index",
            "length",
            "data/chunk_index",
            "data/file_index",
            k + "chunk_index",
            k + "file_index",
            k + "from_timestamp",
        ]
        index = {
            r["episode_index"]: r
            for part in sorted((base / "meta/episodes").glob("chunk-*/*.parquet"))
            for r in pq.read_table(part, columns=columns).to_pylist()
        }
        for path, e in files:
            if path.parent.name != ds:
                continue
            i = int(path.stem[2:])
            row = meta["episodes"][str(i)]
            n = row["rollout"]["recorded_timesteps"]
            if (
                n != e["steps"]
                or row["rollout"]["position"]["index"] != e["position"]
                or [c["name"] for c in row["rollout"]["conditions"]] != e["conditions"]
                or row["metrics"]["success"] != e["success"]
                or row["recorded_at"][:16] != e["at"]
                or row["policy"]["name"] != ds.removeprefix("pusht_bw_eval_")
            ):
                raise ValueError(f"Jeju episode mismatch for {path}")
            r = index[i]
            data = (
                base
                / "data"
                / f"chunk-{r['data/chunk_index']:03d}"
                / f"file-{r['data/file_index']:03d}.parquet"
            )
            log = pq.read_table(
                data,
                columns=["episode_index", "frame_index", "viz.tick_timestamp_ns", "viz.left.eef"],
            )
            with np.load(path) as z:
                if not (
                    np.all(log["episode_index"].to_numpy() == i)
                    and np.array_equal(log["frame_index"].to_numpy(), z["frame_index"])
                    and np.array_equal(np.stack(log["viz.left.eef"].to_numpy()), z["eef"])
                ):
                    raise ValueError(f"Robot record mismatch for {path}")
            if row["policy"]["camera_slots"]["static"] == "cam/high_right/color":
                if r["length"] != n or r[k + "from_timestamp"] != 0:
                    raise ValueError(f"Expected a single-episode MP4 for {path}")
                video = (
                    base
                    / k
                    / f"chunk-{r[k + 'chunk_index']:03d}"
                    / f"file-{r[k + 'file_index']:03d}.mp4"
                )
                indices = np.arange(n)
                slot = "static"
            else:
                live = base / "live_visualization" / f"episode-{i:06d}"
                j = json.loads((live / "manifest.json").read_text())
                stream = j["streams"]["cam/high_right/color"]
                video = live / stream["file"]
                # The archive can be reindexed while manifest episode counters
                # keep their original value. Require every robot tick to match.
                if (
                    not np.array_equal(
                        j["tick_timestamps_ns"], log["viz.tick_timestamp_ns"].to_numpy()
                    )
                    or j["frames"] != n
                    or j["fps"] != fps
                ):
                    raise ValueError(f"High-right video mismatch for {path}")
                indices = pair_frames(j["tick_timestamps_ns"], stream["timestamps_ns"], fps)
                slot = "live"
            if not video.is_relative_to(base) or ".." in video.parts:
                raise ValueError(f"Invalid camera path {video}")
            result[e["id"]] = (video, indices, slot)
    return result


def prepare(folder, output, files, plane, fps, jobs):
    views = video_files(folder, files, fps)
    version = digest(
        [
            plane,
            cv2.__version__,
            *[source_hash(p) for p in (camera.__file__, vision.__file__, geometry.__file__)],
        ]
    )[:16]
    cache = output / "camera_tracks" / version
    with ProcessPoolExecutor(jobs) as pool:
        tasks = {
            key: pool.submit(camera.extract, video, cache / key, plane)
            for key, (video, _, _) in views.items()
        }
        for key, task in tasks.items():
            if task.result() != len(views[key][1]):
                raise ValueError(f"Decoded frame count mismatch for {key}")
    return cache, views


def combine(sparse, video, indices):
    """Prefer the full video. Use the sparse mask only on its matching tick."""
    if len(sparse) != len(video) or len(indices) != len(video):
        raise ValueError("camera and export lengths differ")
    fresh = indices >= 0
    result = np.zeros_like(sparse)
    result[fresh] = video[indices[fresh]]
    fallback = fresh & (result[:, 3] < 0.72) & (sparse[:, 3] >= 0.72)
    result[fallback] = sparse[fallback]
    return result, fallback
