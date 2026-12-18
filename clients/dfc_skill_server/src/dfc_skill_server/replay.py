"""Read the active recorder's MP4s at skill checkpoints, never a live camera."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import time

import numpy as np

from dfc_policy_client.session import validate_replay

# Never silently bridge a camera outage with a distant scene.
_MAX_DISTANCE_NS = 150_000_000
_HEADER_LIMIT = 64 << 10


def _seconds(ns):
    return round(int(ns) / 1e9, 6)


def _video(path, fps, wanted):
    """Return the number of published frames and the requested BGR images.

    FFmpeg exposes only complete fragments. Frame numbers come from presentation
    timestamps, independent of capture jitter, codec reordering and seek rounding.
    """
    import av

    frames = {}
    count = 0
    try:
        with av.open(str(path), format="mp4") as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            if stream.duration is None or stream.time_base is None:
                return 0, frames
            count = round(stream.duration * stream.time_base * fps)
            first = stream.start_time or 0
            for target in sorted(set(wanted)):
                if target >= count:
                    continue
                container.seek(first + int(target / fps / stream.time_base), stream=stream)
                for frame in container.decode(stream):
                    if frame.pts is None:
                        continue
                    index = round((frame.pts - first) * stream.time_base * fps)
                    if index == target:
                        frames[index] = frame.to_ndarray(format="bgr24")
                    if index >= target:
                        break
    except (av.error.FFmpegError, OSError, IndexError, EOFError):
        # Opening the file can race the first fragment or the final rename.
        # Never fill in a missing timestamp with a live or unrelated image.
        pass
    return count, frames


class Replay:
    """A read-only view keyed by the host's unique launch ID."""

    def __init__(self, path, header, cameras):
        self.path = path
        self.header = header
        self.cameras = cameras
        self.origin_ns = header["origin_ns"]

    @classmethod
    def open(cls, directory, launch_id, rig):
        from .shared import sensor_names

        if not isinstance(launch_id, str) or not re.fullmatch("[0-9a-f]{32}", launch_id):
            return None
        path = directory / f"video-{launch_id}.idx"
        try:
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077):
                return None
            with path.open("rb") as f:
                header = json.loads(f.readline(_HEADER_LIMIT))
            if (header["launch_id"] != launch_id or type(header["origin_ns"]) is not int
                    or type(header["fps"]) is not int or header["fps"] <= 0):
                return None
            allowed = sensor_names(rig.sides, rig.cameras, rig.depth)
            cameras = sorted(name for name, filename in header["cameras"].items()
                             if name in allowed and name.startswith("cam/")
                             and Path(filename).is_absolute() and filename.endswith("_streaming.mp4"))
            return cls(path, header, cameras) if cameras else None
        except (OSError, AttributeError, KeyError, TypeError, ValueError):
            return None

    def _rows(self):
        try:
            with self.path.open("rb") as f:
                if json.loads(f.readline(_HEADER_LIMIT)) != self.header:
                    raise ValueError("Recording changed.")
                width = len(self.header["cameras"])
                # Snapshot complete rows. The writer may append another while we read.
                n = (os.fstat(f.fileno()).st_size - f.tell()) // (8 * width)
                return np.fromfile(f, dtype="<i8", count=n * width).reshape(n, width)
        except (OSError, ValueError) as exc:
            raise ValueError("The active recording is no longer available.") from exc

    def _attempt(self, attempts, number, now):
        if not 1 <= number <= len(attempts):
            raise ValueError(f"No such skill attempt. This rollout has {len(attempts)} attempts.")
        item = attempts[number - 1]
        # A replaced skill can be suspended for minutes after its last motion.
        end = item.get("handoff_ns", item.get("ended_ns", now))
        return {"attempt": number, "skill": item["skill"], "revision": item.get("design_revision"),
                "start_s": _seconds(item["started_ns"] - self.origin_ns),
                "end_s": _seconds(end - self.origin_ns)}

    def context(self, attempts):
        now = time.monotonic_ns()
        info = {"cameras": self.cameras, "now_s": _seconds(now - self.origin_ns)}
        if attempts:
            info["latest_attempt"] = self._attempt(attempts, len(attempts), now)
        return info

    def _frames(self, rows, camera, origin, upper, targets, *, skill=False):
        tracks = self.header["cameras"]
        stamps = rows[:, list(tracks).index(camera)]
        # Zero denotes a dropped submission. Unknown capture times (-1) still
        # consume an encoded frame number, but cannot answer a time query.
        row_numbers = np.flatnonzero(stamps)
        stamps = stamps[row_numbers]
        # The first recorded image is often captured just before tick zero.
        # Only a skill query must strictly exclude pre-start observations.
        lower = origin if skill else max(1, origin - _MAX_DISTANCE_NS)
        valid = np.flatnonzero((stamps >= lower) & (stamps <= upper))
        nearest = []
        for t in targets:
            if not len(valid):
                nearest.append(None)
                continue
            distance = np.abs(stamps[valid] - (origin + round(t * 1e9)))
            i = int(distance.argmin())
            nearest.append(int(valid[i]) if distance[i] <= _MAX_DISTANCE_NS else None)
        count, images = _video(tracks[camera], self.header["fps"], [i for i in nearest if i is not None])
        ready = valid[valid < count]
        bounds = ([max(0, _seconds(stamps[ready[0]] - origin)), max(0, _seconds(stamps[ready[-1]] - origin))]
                  if len(ready) else None)
        frames, indices, pending, missing = [], [], [], []
        for t, i in zip(targets, nearest):
            if i is None:
                missing.append(t)
            elif i >= count:
                pending.append(t)
            elif i not in images:
                missing.append(t)
            else:
                indices.append(int(row_numbers[i]))
                frames.append((_seconds(stamps[i] - origin), images[i]))
        lag = _seconds(stamps[valid[-1]] - stamps[ready[-1]]) if len(ready) else None
        details = {"available_s": bounds, "pending_frames": len(valid) - len(ready),
                   "encoding_lag_s": lag}
        if targets:
            details.update(timestamps_s=[stamp for stamp, _ in frames], episode_rows=indices)
            if pending:
                details["pending_s"] = pending
            if missing:
                details["unavailable_s"] = missing
        return details, frames

    def read(self, attempts, **args):
        validate_replay(args)
        camera = args.get("camera", self.cameras[0])
        if camera not in self.cameras:
            raise ValueError("Camera unavailable. Call replay() to list this episode's cameras.")
        rows = self._rows()
        now = time.monotonic_ns()
        origin = self.origin_ns
        result = {"ok": True, "clock": "seconds from episode start"}
        if not args.keys() & {"attempt", "timestamps_s", "start_s"}:
            cameras = [camera] if "camera" in args else self.cameras
            return {**result, "cameras": {c: self._frames(rows, c, origin, now, [])[0] for c in cameras},
                    "attempt_count": len(attempts),
                    "recent_attempts": [self._attempt(attempts, i, now)
                                        for i in range(max(1, len(attempts) - 31), len(attempts) + 1)]}

        selected = args.get("attempt")
        upper = now
        if selected is not None:
            result["skill_attempt"] = self._attempt(attempts, selected, now)
            item = attempts[selected - 1]
            origin = item["started_ns"]
            upper = item.get("handoff_ns", item.get("ended_ns", now))
            result["clock"] = "seconds from skill start"
        limit = _seconds(upper - origin)
        targets = args.get("timestamps_s")
        if targets is None:
            start, end = args.get("start_s", 0), args.get("end_s", limit)
            count = args.get("count", 6)
            if end > limit:
                raise ValueError(f"Requested range exceeds {limit} s on the selected clock.")
            targets = ([start] if start == end or count == 1 else
                       [start + (end - start) * i / (count - 1) for i in range(count)])
        elif max(targets) > limit:
            raise ValueError(f"Requested timestamp exceeds {limit} s on the selected clock.")

        details, frames = self._frames(rows, camera, origin, upper, targets, skill=selected is not None)
        result.update(camera=camera, **details)
        if frames:
            from .replay_image import render_frames

            result["image"] = render_frames(frames)
        else:
            reason = ("Frames still encoding. Check replay() and retry." if details.get("pending_s")
                      else "No matching video frames within 150 ms. Check replay() for available times.")
            result.update(ok=False, error=reason)
        return result
