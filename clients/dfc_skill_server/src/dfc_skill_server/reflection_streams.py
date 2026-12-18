"""Read the committed recording for one launch. No camera, control or live stream access."""

from __future__ import annotations

import base64
import json
import math
import re
from contextlib import closing
from pathlib import Path

import numpy as np

from dual_flexiv_control.episodes import _asset, _clean

from .reflection_telemetry import _FORMAT
from .replay import _video
from .replay_image import render_frames

_TICK = "viz.tick_timestamp_ns"


def _validity(name):
    prefix = name.replace("viz.", "viz_meta.", 1)
    return prefix + ".valid", prefix + ".timestamp_ns"


def _number(value):
    if not re.fullmatch(r"[0-9]{1,12}", str(value)):
        raise ValueError("Expected a nonnegative integer")
    return int(value)


def _samples(path, stream, indices):
    """Page by ordinal within one stream. Skip values in unrelated row groups."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    rows = []
    offset = 0
    with closing(pq.ParquetFile(path)) as reader:
        for group in range(reader.num_row_groups):
            names = reader.read_row_group(group, columns=["stream"], use_threads=False)["stream"]
            matches = np.flatnonzero(pc.equal(names, stream).to_numpy())
            take = []
            while len(rows) + len(take) < len(indices):
                i = indices[len(rows) + len(take)] - offset
                if i >= len(matches):
                    break
                take.append(int(matches[i]))
            offset += len(matches)
            if take:
                columns = ["timestamp_ns", "episode_time_s", "sequence_index", "values"]
                rows.extend(reader.read_row_group(group, columns=columns, use_threads=False).take(take).to_pylist())
            if len(rows) == len(indices):
                return rows
    raise ValueError("Full-rate sample count disagrees with manifest")


class EpisodeStreams:
    """Expose each recorded column and full-rate channel, plus timestamped video frames."""

    def __init__(self, root: Path, index: int, launch: str):
        import pyarrow.dataset as ds

        self.root = Path(root).resolve(strict=True)
        self.index, self.launch = index, launch
        if (type(index) is not int or index < 0 or not isinstance(launch, str)
                or not re.fullmatch("[0-9a-f]{32}", launch)):
            raise ValueError("Invalid recording identity")
        episode = json.loads(self._file("meta/dfc.json").read_text())["episodes"][str(index)]
        server = episode["policy"]["server"]
        program = (server.get("stream") or {}).get("program_entry") or {}
        if server["skill"]["launch_id"] != launch or program.get("launch_id", launch) != launch:
            raise ValueError("Recording does not match launch")
        self._info = json.loads(self._file("meta/info.json").read_text())
        self.fps = float(self._info["fps"])
        paths = [self._file(p) for p in (self.root / "meta/episodes").rglob("*.parquet")]
        meta = ds.dataset(paths, format="parquet")
        self._match = ds.field("episode_index") == index
        keys = [k for k in meta.schema.names if not k.startswith("stats/")]
        rows = meta.to_table(columns=keys, filter=self._match, use_threads=False).to_pylist()
        if len(rows) != 1:
            raise ValueError("Expected a single matching episode")
        self._row = rows[0]
        self.length = self._row["length"]
        if (not math.isfinite(self.fps) or self.fps <= 0 or self.length <= 0
                or episode.get("rollout", {}).get("recorded_timesteps", self.length) != self.length):
            raise ValueError("Invalid recording length or rate")
        data = self._file(_asset(self.root, self._info, self._row))
        self._data = ds.dataset(data, format="parquet")
        self._columns = [k for k in self._data.schema.names if not k.startswith("observation.images.")]
        self._cameras = [k for k, f in self._info["features"].items() if f["dtype"] == "video"]
        self._depth = {}
        self._depth_info = {}
        if ref := episode.get("live_visualization"):
            self._open_depth(ref)
        self._rates = {}
        if ref := episode.get("full_rate_proprio"):
            folder = Path("full_rate_proprio") / f"episode_{index:06d}"
            manifest = json.loads(self._file(folder / "manifest.json").read_text())
            if (ref["path"] != folder.as_posix() or ref["format"] != _FORMAT or manifest["format"] != _FORMAT
                    or manifest["episode_index"] != index or manifest["samples"] != ref["samples"]
                    or {k: v["samples"] for k, v in manifest["streams"].items()} != ref["streams"]):
                raise ValueError("Inconsistent full-rate recording")
            self._rates = manifest["streams"]
            self._samples = self._file(folder / "samples.parquet")

    def _file(self, name):
        path = self.root / name
        if not path.is_relative_to(self.root) or path.resolve() != path or not path.is_file():
            raise ValueError("Missing or unsafe recording file")
        return path

    def _open_depth(self, ref):
        from dual_flexiv_control.recording import LiveVisualizationSidecar

        folder = Path("live_visualization") / f"episode-{self.index:06d}"
        if ref.get("format") != LiveVisualizationSidecar.FORMAT:
            return  # Legacy visualization archives do not contain FFV1.
        if ref["path"] != folder.as_posix() or ref["frames"] != self.length:
            raise ValueError("Inconsistent depth recording")
        manifest = json.loads(self._file(folder / "manifest.json").read_text())
        ticks = manifest["tick_timestamps_ns"]
        if (manifest["episode_index"] != self.index or manifest["format"] != ref["format"]
                or manifest["frames"] != self.length or manifest["fps"] != self.fps
                or len(ticks) != self.length or _TICK not in self._columns):
            raise ValueError("Inconsistent depth timeline")
        self._ticks = ticks
        for name, spec in manifest["streams"].items():
            if (not re.fullmatch(r"cam/\w+/depth", name)
                    or spec["file"] != name.replace("/", "_") + ".uint16_mm.ffv1.mkv"
                    or spec["codec"] != "ffv1" or spec["pixel_format"] != "gray16le"
                    or spec["stored_dtype"] != "uint16" or spec["scale_to_metres"] != 0.001
                    or spec["invalid_value"] != 0 or len(spec["shape"]) != 2
                    or any(type(n) is not int or not 0 < n <= 8192 for n in spec["shape"])
                    or any(len(spec[k]) != self.length for k in ("valid", "timestamps_ns"))):
                raise ValueError("Invalid depth stream")
            self._depth[name] = (self._file(folder / spec["file"]), spec)
            ages = [(t - stamp) / 1e9 for t, stamp, ok in zip(ticks, spec["timestamps_ns"], spec["valid"])
                    if ok and type(stamp) is int and 0 < stamp <= t]
            self._depth_info[name] = {
                "shape": spec["shape"], "invalid_pixel": 0, "missing_frames": self.length - len(ages),
                "max_age_s": max(ages, default=None), "frames_older_than_1s": sum(age > 1 for age in ages),
            }

    def depth_mm(self, name, index, *, tick=None):
        """Seek by the encoded frame position. Return the original sensor clock separately."""
        import av

        index = _number(index)
        if name not in self._depth or index >= self.length:
            raise ValueError("Unknown depth stream or frame outside episode")
        path, spec = self._depth[name]
        stamp = spec["timestamps_ns"][index]
        if tick is not None and tick != self._ticks[index]:
            raise ValueError("Depth and recording ticks disagree")
        if spec["valid"][index] is not True or type(stamp) is not int or not 0 < stamp <= self._ticks[index]:
            raise ValueError("No valid depth sample for this frame")
        with av.open(str(path), format="matroska") as video:
            stream = video.streams.video[0]
            if stream.codec_context.name != "ffv1" or [stream.height, stream.width] != spec["shape"]:
                raise ValueError("Depth video does not match manifest")
            stream.thread_count = 1
            video.seek(int(index / self.fps / stream.time_base), stream=stream)
            for frame in video.decode(stream):
                pos = round(frame.pts * frame.time_base * self.fps)
                if pos == index and frame.format.name == "gray16le":
                    return frame.to_ndarray(), stamp
                if pos >= index:
                    break
        raise ValueError("Depth frame unavailable")

    def catalog(self) -> dict:
        return {"episode_index": self.index, "frames": self.length, "fps": self.fps,
                "cameras": self._cameras, "frame_columns": self._columns,
                "depth_mm": self._depth_info,
                "full_rate": {k: v["samples"] for k, v in self._rates.items()}}

    def _frames(self, columns, condition):
        return self._data.to_table(columns=list(dict.fromkeys(["frame_index", *columns])),
                                   filter=self._match & condition, use_threads=False)

    def sample_at(self, timestamp_ns: int, fields: list[str]) -> dict:
        """Get the most recent aligned observation at or before a skill attempt."""
        import pyarrow.dataset as ds

        if _TICK not in self._columns:
            raise ValueError("Recording has no monotonic tick timestamps")
        tick = ds.field(_TICK)
        signals = [k for k in fields if k.startswith("viz.") and k != _TICK]
        metadata = [key for k in signals for key in _validity(k)]
        columns = [_TICK, *(k for k in [*fields, *metadata] if k in self._columns)]
        rows = self._frames(columns, (tick > 0) & (tick <= timestamp_ns))
        if not len(rows):
            raise ValueError("No recorded frame before the attempt")
        row = rows.slice(len(rows) - 1).to_pylist()[0]
        for key in signals:
            valid, stamp = _validity(key)
            if row.get(valid, 1) != 1 or (stamp in row and not 0 < (row[stamp] or 0) <= timestamp_ns):
                row.pop(key, None)
        return _clean({k: row[k] for k in ("frame_index", _TICK, *fields) if k in row})

    def read(self, stream: str, start="0", count="50", stride="1") -> dict:
        import pyarrow.dataset as ds

        start, count, stride = map(_number, (start, count, stride))
        if not 1 <= count <= 200 or stride < 1:
            raise ValueError("Expected count in 1..200 and positive stride")
        if stream in self._depth:
            if start >= self.length:
                raise ValueError("Depth frame outside episode")
            _, spec = self._depth[stream]
            rows = []
            for i in range(start, min(self.length, start + count * stride), stride):
                stamp = spec["timestamps_ns"][i]
                valid = spec["valid"][i] is True and type(stamp) is int and 0 < stamp <= self._ticks[i]
                rows.append({"frame_index": i, _TICK: self._ticks[i], "timestamp_ns": stamp,
                             "valid": valid, "age_s": (self._ticks[i] - stamp) / 1e9 if valid else None})
            return {"stream": stream, "shape": spec["shape"], "rows": rows}
        if stream in self._rates:
            meta = self._rates[stream]
            total = meta["samples"]
        elif stream in self._columns:
            meta = self._info["features"].get(stream, {})
            total = self.length
        else:
            raise ValueError("Unknown stream. See the recording catalog.")
        if start >= total:
            raise ValueError(f"Stream has {total} samples")
        indices = range(start, min(total, start + count * stride), stride)
        if stream in self._rates:
            rows = _samples(self._samples, stream, indices)
        else:
            meta_keys = _validity(stream) if stream.startswith("viz.") and stream != _TICK else ()
            columns = [k for k in ("timestamp", _TICK, stream, *meta_keys) if k in self._columns]
            rows = self._frames(columns, ds.field("frame_index").isin(list(indices))).to_pylist()
            if [r["frame_index"] for r in rows] != list(indices):
                raise ValueError("Missing or out-of-order recording rows")
        return _clean({"stream": stream, "metadata": meta, "start": start, "stride": stride, "rows": rows})

    def _bgr(self, camera, index):
        """Episode times can be offset within a shared MP4."""
        index = _number(index)
        if camera not in self._cameras or index >= self.length:
            raise ValueError("Unknown camera or frame outside the episode")
        path = self._file(_asset(self.root, self._info, self._row, camera))
        prefix = f"videos/{camera}/"
        offset = float(self._row[prefix + "from_timestamp"])
        end = self._row.get(prefix + "to_timestamp", offset + self.length / self.fps)
        if not 0 <= offset + index / self.fps < end or offset < 0:
            raise ValueError("Frame outside recorded video interval")
        target = round(offset * self.fps) + index
        _, images = _video(path, self.fps, [target])
        if target not in images:
            raise ValueError("Recorded frame unavailable")
        return images[target]

    def rgb(self, camera: str, index: int) -> np.ndarray:
        """Keep the native recorded resolution for frozen simulator observations."""
        return self._bgr(camera, index)[..., ::-1].copy()

    def frame(self, camera: str, index: str) -> bytes:
        """Return one size-bounded JPEG for the review conversation."""
        if camera in self._depth:
            import cv2

            mm, _ = self.depth_mm(camera, index)
            valid = mm > 0
            if not valid.any():
                raise ValueError("No valid depth pixels")
            near, far = np.percentile(mm[valid], [1, 99])
            image = np.clip((far - mm.astype(float)) * 230 / max(1, far - near) + 20, 1, 255).astype(np.uint8)
            image[~valid] = 0
            return base64.b64decode(render_frames([(0., cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))]))
        return base64.b64decode(render_frames([(0., self._bgr(camera, index))]))

    def depth_patch(self, camera, index, x, y, width="1", height="1"):
        x, y, width, height = map(_number, (x, y, width, height))
        mm, stamp = self.depth_mm(camera, index)
        if not (1 <= width <= 32 and 1 <= height <= 32 and x + width <= mm.shape[1] and y + height <= mm.shape[0]):
            raise ValueError("Expected an in-frame patch up to 32 by 32")
        return {"timestamp_ns": stamp, "age_s": (self._ticks[int(index)] - stamp) / 1e9,
                "invalid": 0, "mm": mm[y:y + height, x:x + width].tolist()}
