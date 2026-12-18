"""Shared recording engine for collection, policy eval, and skill replay.

Mode-specific frame builders own only fields with mode-specific semantics. This
module owns the common recording contract: live-visualization snapshots,
per-source validity/timestamps, RGB feature aliases, compact depth sidecars,
and transactional episode lifecycle around the common LeRobot sink.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .cameras import camera_stream_name
from .interfaces.factr.interface import TELEMETRY_SCALAR_FIELDS
from .interfaces.factr.interface import TELEMETRY_VECTOR_FIELDS
from .interfaces.factr.interface import factr_stream_name
from .interfaces.factr.interface import factr_telemetry_stream_name
from .interfaces.factr.interface import raw_factr_stream_name
from .proprio import GRIPPER_STATE_SIGNAL
from .visualization import default_stream_names as visualization_stream_names

if TYPE_CHECKING:
    from .collection.provenance import RecordingProvenance


def configured_full_rate_stream_names(arms, factr) -> list[str]:
    """Numeric producer streams shared by demonstrations and evaluations."""
    names = []
    for side, arm in arms.items():
        names.extend(f"{side}/{signal}" for signal in arm.streams)
        if arm.gripper.enabled:
            names.append(f"{side}/{GRIPPER_STATE_SIGNAL}")
        if factr is not None and side in factr.servers:
            names.extend((factr_stream_name(side), raw_factr_stream_name(side)))
    return list(dict.fromkeys(names))


def configured_visualization_stream_names(arms, cameras, factr) -> list[str]:
    """Configured producer streams consumed by either live visualization.

    The visualization schema names optional streams for both canonical sides.
    Intersecting it with this rig's producer declarations keeps absent hardware
    optional while ensuring every stream that can appear live is recorded.
    Eval/skill/collection-owned horizon streams are supplied separately by each
    mode because they do not exist when the producer subscriptions attach.
    """
    declared: set[str] = set()
    for side, arm in arms.items():
        declared.update(f"{side}/{signal}" for signal in arm.streams)
        if arm.gripper.enabled:
            declared.add(f"{side}/{GRIPPER_STATE_SIGNAL}")
    if factr is not None:
        for side in factr.servers:
            declared.add(factr_stream_name(side))
            declared.add(raw_factr_stream_name(side))
            declared.update(
                factr_telemetry_stream_name(side, field)
                for field in TELEMETRY_VECTOR_FIELDS + TELEMETRY_SCALAR_FIELDS
            )
    for name, camera in cameras.items():
        declared.update(camera_stream_name(name, view) for view in camera.views)

    desired = visualization_stream_names(camera_names=tuple(cameras))
    return [
        name
        for name in desired
        if name in declared and not name.startswith("eval/")
    ]


def _viz_feature_key(stream_name: str) -> str:
    return "viz." + str(stream_name).replace("/", ".")


def _viz_meta_key(stream_name: str, field: str) -> str:
    return "viz_meta." + str(stream_name).replace("/", ".") + f".{field}"


@dataclass(frozen=True)
class _LiveRecordingSpec:
    stream_name: str
    shape: tuple[int, ...]
    dtype: str
    feature_key: str
    aliased: bool

    @property
    def valid_key(self) -> str:
        return _viz_meta_key(self.stream_name, "valid")

    @property
    def timestamp_key(self) -> str:
        return _viz_meta_key(self.stream_name, "timestamp_ns")


class LiveVisualizationSchema:
    """Add synchronized live-view fields to any mode-specific base frame."""

    def __init__(
        self,
        base_features: dict,
        *,
        live_stream_metadata: dict | None = None,
        live_stream_aliases: dict[str, str] | None = None,
        derived_stream_shapes: dict[str, tuple[int, ...]] | None = None,
    ) -> None:
        self._base_features = dict(base_features)
        aliases = dict(live_stream_aliases or {})
        self._live_specs: dict[str, _LiveRecordingSpec] = {}
        for name, entry in (live_stream_metadata or {}).items():
            self._add_spec(
                name,
                tuple(int(x) for x in entry.sample_shape),
                str(entry.dtype),
                aliases.get(name),
            )
        for name, shape in (derived_stream_shapes or {}).items():
            self._add_spec(name, tuple(int(x) for x in shape), "float64", None)

    def _add_spec(
        self,
        stream_name: str,
        shape: tuple[int, ...],
        dtype: str,
        alias: str | None,
    ) -> None:
        if stream_name in self._live_specs:
            raise ValueError(f"duplicate live recording stream {stream_name!r}")
        if not shape or any(size <= 0 for size in shape):
            raise ValueError(
                f"live recording stream {stream_name!r} has invalid shape {shape}"
            )
        key = alias or _viz_feature_key(stream_name)
        if alias is not None and alias not in self._base_features:
            raise ValueError(
                f"live recording stream {stream_name!r} aliases missing feature "
                f"{alias!r}"
            )
        if key in self._base_features and alias is None:
            raise ValueError(f"live recording feature key collision at {key!r}")
        if any(spec.feature_key == key for spec in self._live_specs.values()):
            raise ValueError(f"live recording feature key collision at {key!r}")
        self._live_specs[stream_name] = _LiveRecordingSpec(
            stream_name=stream_name,
            shape=shape,
            dtype=dtype,
            feature_key=key,
            aliased=alias is not None,
        )

    @property
    def stream_names(self) -> list[str]:
        return list(self._live_specs)

    def features(self) -> dict:
        features = dict(self._base_features)
        if self._live_specs:
            features["viz.tick_timestamp_ns"] = {
                "dtype": "int64",
                "shape": (1,),
                "names": ["monotonic_ns"],
            }
        for spec in self._live_specs.values():
            if not spec.aliased:
                features[spec.feature_key] = {
                    "dtype": spec.dtype,
                    "shape": spec.shape,
                }
            features[spec.valid_key] = {
                "dtype": "float32",
                "shape": (1,),
                "names": ["valid"],
            }
            features[spec.timestamp_key] = {
                "dtype": "int64",
                "shape": (1,),
                "names": ["monotonic_ns"],
            }
        return features

    def manifest(self) -> dict:
        return {
            "sampling": "newest sample synchronized to each recorded frame",
            "tick_timestamp_feature": "viz.tick_timestamp_ns",
            "streams": {
                name: {
                    "feature": spec.feature_key,
                    "feature_is_alias": spec.aliased,
                    "shape": list(spec.shape),
                    "dtype": spec.dtype,
                    "valid_feature": spec.valid_key,
                    "timestamp_feature": spec.timestamp_key,
                }
                for name, spec in self._live_specs.items()
            },
        }

    def enrich(
        self,
        frame: dict,
        *,
        live_snapshot: dict | None = None,
        live_values: dict[str, tuple[np.ndarray, int]] | None = None,
        tick_timestamp_ns: int | None = None,
    ) -> dict:
        """Return ``frame`` plus common visualization fields."""
        enriched = dict(frame)
        if not self._live_specs:
            return enriched
        tick_ns = (
            int(tick_timestamp_ns)
            if tick_timestamp_ns is not None
            else time.monotonic_ns()
        )
        enriched["viz.tick_timestamp_ns"] = np.array([tick_ns], dtype=np.int64)
        snapshot = live_snapshot or {}
        values = live_values or {}
        for name, spec in self._live_specs.items():
            value = None
            timestamp_ns = -1
            supplied = values.get(name)
            if supplied is not None:
                value, timestamp_ns = supplied
            else:
                samples = snapshot.get(name)
                if samples is not None and samples.newest is not None:
                    value = samples.newest
                    timestamp_ns = int(samples.newest_t_ns)
            valid = value is not None
            if not spec.aliased:
                if valid:
                    array = np.asarray(value, dtype=spec.dtype)
                    expected = int(np.prod(spec.shape))
                    if array.size != expected:
                        raise ValueError(
                            f"live stream {name!r} produced {array.size} values; "
                            f"expected {expected} for shape {spec.shape}"
                        )
                    array = array.reshape(spec.shape)
                else:
                    array = np.zeros(spec.shape, dtype=spec.dtype)
                enriched[spec.feature_key] = array
            enriched[spec.valid_key] = np.array([float(valid)], dtype=np.float32)
            enriched[spec.timestamp_key] = np.array(
                [int(timestamp_ns)], dtype=np.int64
            )
        return enriched


_SIDECAR_TOKEN = re.compile(r"[^A-Za-z0-9_.-]+")


class LiveVisualizationSidecar:
    """Incremental FFV1 storage for millimetre-quantized depth streams.

    Source float32 metres are rounded to uint16 millimetres (zero represents an
    invalid pixel), then each camera is encoded as one lossless FFV1/Matroska
    stream.  FFV1 is lossless relative to those uint16 frames; the only source
    loss is the documented sub-millimetre quantization.

    One frame remains staged until the next frame arrives.  This small delay
    preserves the recorder transaction: if the paired LeRobot ``add_frame``
    fails, :meth:`rollback_last_frame` can drop the staged depth without trying
    to rewind a stateful video encoder.
    """

    FORMAT = "dfc.live_visualization.v2"
    STORAGE_DTYPE = np.dtype("<u2")
    SCALE_TO_METRES = 0.001
    INVALID_VALUE = 0

    def __init__(
        self,
        dataset_dir: str | os.PathLike[str],
        episode_index: int,
        stream_metadata: dict,
        run_id: str,
        fps: float = 15.0,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.episode_index = int(episode_index)
        self.stream_metadata = dict(stream_metadata)
        self.fps = float(fps)
        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"depth sidecar fps must be positive, got {fps!r}")
        parent = self.dataset_dir / "live_visualization"
        parent.mkdir(parents=True, exist_ok=True)
        self.final_dir = parent / f"episode-{self.episode_index:06d}"
        token = _SIDECAR_TOKEN.sub("_", str(run_id))
        self.temp_dir = parent / f".episode-{self.episode_index:06d}-{token}.tmp"
        if self.final_dir.exists() or self.temp_dir.exists():
            raise FileExistsError(
                "live visualization sidecar already exists for episode "
                f"{self.episode_index} at {self.final_dir}"
            )

        stream_specs = {}
        used_tokens: set[str] = set()
        for name, entry in self.stream_metadata.items():
            stream_token = _SIDECAR_TOKEN.sub("_", name).strip("_")
            if not stream_token or stream_token in used_tokens:
                raise ValueError(f"sidecar stream-name collision for {name!r}")
            used_tokens.add(stream_token)
            source_dtype = np.dtype(entry.dtype)
            shape = tuple(int(x) for x in entry.sample_shape)
            if len(shape) != 2 or any(size <= 0 for size in shape):
                raise ValueError(
                    f"depth sidecar stream {name!r} must have a positive HxW "
                    f"shape, got {shape}"
                )
            if source_dtype != np.dtype("float32"):
                raise ValueError(
                    f"depth sidecar stream {name!r} must be float32 metres, "
                    f"got {source_dtype}"
                )
            filename = f"{stream_token}.uint16_mm.ffv1.mkv"
            stream_specs[name] = (filename, source_dtype, shape)

        self.temp_dir.mkdir()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            raise RuntimeError(
                "recording depth as FFV1 requires the ffmpeg executable on PATH"
            )
        self._encoders: dict[str, subprocess.Popen] = {}
        try:
            for name, (filename, _dtype, shape) in stream_specs.items():
                height, width = shape
                self._encoders[name] = subprocess.Popen(
                    [
                        ffmpeg,
                        "-hide_banner",
                        "-loglevel", "error",
                        "-y",
                        "-f", "rawvideo",
                        "-pix_fmt", "gray16le",
                        "-video_size", f"{width}x{height}",
                        "-framerate", f"{self.fps:g}",
                        "-i", "pipe:0",
                        "-an",
                        "-c:v", "ffv1",
                        "-threads", "1",
                        "-pix_fmt", "gray16le",
                        "-f", "matroska",
                        str(self.temp_dir / filename),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
        except Exception:
            self._abort_encoders()
            shutil.rmtree(self.temp_dir, ignore_errors=True)
            raise
        self._stream_records = {
            name: {
                "file": filename,
                "source_dtype": str(source_dtype),
                "stored_dtype": "uint16",
                "shape": list(shape),
                "source_units": "metres",
                "stored_units": "millimetres",
                "scale_to_metres": self.SCALE_TO_METRES,
                "invalid_value": self.INVALID_VALUE,
                "quantization": "round_to_nearest_millimetre",
                "max_quantization_error_metres": 0.0005,
                "codec": "ffv1",
                "container": "matroska",
                "pixel_format": "gray16le",
                "timestamps_ns": [],
                "valid": [],
            }
            for name, (filename, source_dtype, shape) in stream_specs.items()
        }
        self._tick_timestamps: list[int] = []
        # At most one frame in flight and one staged for rollback. Never let
        # slow disk I/O grow an unbounded backlog or silently skip frames.
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth")
        self._writing = None
        self._pending = None
        self._closed = False
        self._committed = False

    @classmethod
    def dataset_manifest(cls, stream_metadata: dict, fps: float = 15.0) -> dict:
        return {
            "format": cls.FORMAT,
            "sampling": "newest sample synchronized to each recorded frame",
            "fps": float(fps),
            "directory_template": "live_visualization/episode-{episode_index:06d}",
            "episode_manifest": "manifest.json",
            "tick_timestamps": "manifest.json:tick_timestamps_ns",
            "streams": {
                name: {
                    "source_dtype": str(entry.dtype),
                    "stored_dtype": "uint16",
                    "shape": [int(x) for x in entry.sample_shape],
                    "source_units": "metres",
                    "stored_units": "millimetres",
                    "scale_to_metres": cls.SCALE_TO_METRES,
                    "invalid_value": cls.INVALID_VALUE,
                    "quantization": "round_to_nearest_millimetre",
                    "max_quantization_error_metres": 0.0005,
                    "codec": "ffv1",
                    "container": "matroska",
                    "pixel_format": "gray16le",
                    "valid": f"manifest.json:streams.{name}.valid",
                    "timestamps": f"manifest.json:streams.{name}.timestamps_ns",
                }
                for name, entry in stream_metadata.items()
            },
        }

    def add_frame(self, snapshot: dict, tick_timestamp_ns: int) -> None:
        if self._closed:
            raise RuntimeError("cannot add a frame to a closed visualization sidecar")
        # The prior frame's paired LeRobot row has already succeeded, so it can
        # now enter the stateful encoder. Keep this frame staged until its own row
        # succeeds (or rollback_last_frame drops it).
        self._commit_pending_frame()
        frames = {}
        frame_records: dict[str, tuple[int, bool]] = {}
        for name, entry in self.stream_metadata.items():
            samples = snapshot.get(name)
            value = None
            timestamp_ns = -1
            if samples is not None and samples.newest is not None:
                value = samples.newest
                timestamp_ns = int(samples.newest_t_ns)
            shape = tuple(int(x) for x in entry.sample_shape)
            if value is None:
                depth = np.zeros(shape, dtype=np.float32)
            else:
                depth = np.asarray(value, dtype=np.float32)
                expected = int(np.prod(shape))
                if depth.size != expected:
                    raise ValueError(
                        f"sidecar stream {name!r} produced {depth.size} values; "
                        f"expected {expected} for shape {shape}"
                    )
                depth = depth.reshape(shape)
            frames[name] = depth.copy()
            frame_records[name] = (timestamp_ns, value is not None)
        self._pending = (frames, frame_records, int(tick_timestamp_ns))

    def rollback_last_frame(self) -> None:
        if self._closed:
            return
        self._pending = None

    @staticmethod
    def _write_all(handle, payload: bytes) -> None:
        view = memoryview(payload)
        while view:
            written = handle.write(view)
            if not written:
                raise BrokenPipeError("FFV1 encoder closed its input pipe")
            view = view[written:]

    def _encoder_error(self, name: str, process: subprocess.Popen) -> RuntimeError:
        detail = b""
        if process.stderr is not None and process.poll() is not None:
            detail = process.stderr.read()
        message = detail.decode(errors="replace").strip()
        suffix = f": {message}" if message else ""
        return RuntimeError(f"depth FFV1 encoder for {name!r} failed{suffix}")

    def _commit_pending_frame(self) -> None:
        if self._pending is None:
            return
        if self._writing is not None:
            self._writing.result()
        self._writing = self._writer.submit(self._encode, *self._pending)
        self._pending = None

    def _encode(self, frames, frame_records, tick_timestamp_ns):
        for name, depth in frames.items():
            valid = (depth > 0) & (depth <= np.float32(65.535))
            depth[~valid] = 0
            millimetres = np.rint(depth * 1000).astype(self.STORAGE_DTYPE)
            process = self._encoders[name]
            if process.poll() is not None or process.stdin is None:
                raise self._encoder_error(name, process)
            try:
                self._write_all(process.stdin, millimetres.tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise self._encoder_error(name, process) from exc
        self._tick_timestamps.append(tick_timestamp_ns)
        for name, (timestamp_ns, valid) in frame_records.items():
            record = self._stream_records[name]
            record["timestamps_ns"].append(timestamp_ns)
            record["valid"].append(valid)

    def _finish_encoders(self) -> None:
        for process in self._encoders.values():
            if process.stdin is not None:
                process.stdin.close()
        failures = []
        for name, process in self._encoders.items():
            stderr = process.stderr.read() if process.stderr is not None else b""
            returncode = process.wait()
            if returncode:
                detail = stderr.decode(errors="replace").strip()
                failures.append(f"{name} (code {returncode}): {detail or 'no diagnostics'}")
            if process.stderr is not None:
                process.stderr.close()
        if failures:
            raise RuntimeError("depth FFV1 encoding failed: " + "; ".join(failures))

    def _abort_encoders(self) -> None:
        for process in self._encoders.values():
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if process.poll() is None:
                process.terminate()
        for process in self._encoders.values():
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            if process.stderr is not None:
                process.stderr.close()

    def close(self) -> None:
        if self._closed:
            return
        self._commit_pending_frame()
        self._writer.shutdown(wait=True)
        if self._writing is not None:
            self._writing.result()
        self._finish_encoders()
        manifest = {
            "format": self.FORMAT,
            "episode_index": self.episode_index,
            "fps": self.fps,
            "frames": len(self._tick_timestamps),
            "tick_timestamps_ns": self._tick_timestamps,
            "streams": self._stream_records,
        }
        (self.temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        self._closed = True

    def commit(self) -> str:
        self.close()
        os.replace(self.temp_dir, self.final_dir)
        self._committed = True
        return self.relative_path

    @property
    def relative_path(self) -> str:
        return str(self.final_dir.relative_to(self.dataset_dir))

    def discard(self) -> None:
        try:
            if not self._closed:
                self._pending = None
                self._writer.shutdown(wait=True)
                self._abort_encoders()
                self._closed = True
        finally:
            if not self._committed:
                shutil.rmtree(self.temp_dir, ignore_errors=True)


class EpisodeRecorder:
    """One shared recorder transaction layer for every recording mode."""

    def __init__(
        self,
        sink,
        live_schema: LiveVisualizationSchema,
        *,
        depth_stream_metadata: dict | None = None,
        full_rate_sources=None,
        provenance: RecordingProvenance | None = None,
        run_id: str = "",
        fps: float = 15.0,
    ) -> None:
        self.sink = sink
        self.live_schema = live_schema
        self.depth_stream_metadata = dict(depth_stream_metadata or {})
        self.full_rate_sources = full_rate_sources
        self.provenance = provenance
        self.run_id = str(run_id)
        self.fps = float(fps)
        self._sidecar: LiveVisualizationSidecar | None = None
        self._full_rate_sidecar = None
        self._frames_in_episode = 0
        self._failed: BaseException | None = None

    @classmethod
    def create(
        cls,
        cfg,
        recording,
        base_features: dict,
        *,
        dataset_kind: str,
        dataset_metadata: dict | None,
        run_id: str,
        live_stream_metadata: dict | None = None,
        live_stream_aliases: dict[str, str] | None = None,
        derived_stream_shapes: dict[str, tuple[int, ...]] | None = None,
        full_rate_sources=None,
        provenance: RecordingProvenance | None = None,
    ) -> "EpisodeRecorder":
        # Local import keeps the shared top-level module independently importable:
        # ``collection.__init__`` re-exports its loop, and that loop consumes this
        # recorder.  The sink itself still performs its heavy LeRobot import lazily.
        from .collection.recorder import LeRobotRecorder

        all_metadata = dict(live_stream_metadata or {})
        depth_metadata = {
            name: entry
            for name, entry in all_metadata.items()
            if name.startswith("cam/") and name.endswith("/depth")
        }
        inline_metadata = {
            name: entry
            for name, entry in all_metadata.items()
            if name not in depth_metadata
        }
        schema = LiveVisualizationSchema(
            base_features,
            live_stream_metadata=inline_metadata,
            live_stream_aliases=live_stream_aliases,
            derived_stream_shapes=derived_stream_shapes,
        )
        live_manifest = schema.manifest()
        if depth_metadata:
            live_manifest["sidecar"] = LiveVisualizationSidecar.dataset_manifest(
                depth_metadata, fps=float(cfg.frequency_hz)
            )
        metadata = dict(dataset_metadata or {})
        metadata["live_visualization"] = live_manifest
        if full_rate_sources is not None:
            from .collection.full_rate import FullRateProprioSidecar

            metadata["full_rate_proprio"] = FullRateProprioSidecar.dataset_manifest(
                float(cfg.frequency_hz)
            )
        sink = LeRobotRecorder(
            cfg,
            recording,
            schema.features(),
            dataset_kind=dataset_kind,
            dataset_metadata=metadata,
        )
        return cls(
            sink,
            schema,
            depth_stream_metadata=depth_metadata,
            full_rate_sources=full_rate_sources,
            provenance=provenance,
            run_id=run_id,
            fps=float(cfg.frequency_hz),
        )

    @property
    def dataset(self):
        return self.sink.dataset

    @property
    def dataset_dir(self) -> str:
        return self.sink.dataset_dir

    @property
    def episodes_saved(self) -> int:
        return self.sink.episodes_saved

    @property
    def frames_in_episode(self) -> int:
        return self._frames_in_episode

    def _ensure_sidecar(self) -> LiveVisualizationSidecar | None:
        if not self.depth_stream_metadata:
            return None
        if self._sidecar is None:
            episode_index = int(getattr(self.dataset.meta, "total_episodes", 0))
            self._sidecar = LiveVisualizationSidecar(
                self.dataset_dir,
                episode_index,
                self.depth_stream_metadata,
                self.run_id,
                fps=self.fps,
            )
        return self._sidecar

    def _ensure_full_rate_sidecar(
        self, tick_timestamp_ns: int
    ) -> object | None:
        if self.full_rate_sources is None:
            return None
        if self._full_rate_sidecar is None:
            from .collection.full_rate import FullRateProprioSidecar

            episode_index = int(getattr(self.dataset.meta, "total_episodes", 0))
            self._full_rate_sidecar = FullRateProprioSidecar(
                self.dataset_dir,
                episode_index,
                self.full_rate_sources,
                self.run_id,
                episode_start_ns=tick_timestamp_ns,
                lerobot_fps=self.fps,
            )
        return self._full_rate_sidecar

    def add_frame(
        self,
        frame: dict,
        *,
        live_snapshot: dict | None = None,
        live_values: dict[str, tuple[np.ndarray, int]] | None = None,
        tick_timestamp_ns: int | None = None,
    ) -> None:
        tick_ns = (
            int(tick_timestamp_ns)
            if tick_timestamp_ns is not None
            else time.monotonic_ns()
        )
        enriched = self.live_schema.enrich(
            frame,
            live_snapshot=live_snapshot,
            live_values=live_values,
            tick_timestamp_ns=tick_ns,
        )
        try:
            # Establish the first sensor cursors before video encoders start.
            # The next drain will include samples published during startup.
            full_rate_sidecar = self._ensure_full_rate_sidecar(tick_ns)
            if full_rate_sidecar is not None:
                full_rate_sidecar.capture()
            sidecar = self._ensure_sidecar()
            if sidecar is not None:
                sidecar.add_frame(live_snapshot or {}, tick_ns)
        except Exception as exc:
            # A failed sidecar would leave the episode incomplete. Discard
            # the paired LeRobot buffer on save.
            self._failed = exc
            raise
        try:
            self.sink.add_frame(enriched)
        except Exception:
            if sidecar is not None:
                sidecar.rollback_last_frame()
            if not self._frames_in_episode and full_rate_sidecar is not None:
                full_rate_sidecar.discard()
                self._full_rate_sidecar = None
            raise
        self._frames_in_episode += 1

    def add_synchronized_frame(self, frame: dict, **kwargs) -> None:
        """Explicit shared-engine entry point used by legacy-compatible loops."""
        self.add_frame(frame, **kwargs)

    def save_episode(self, metadata: dict | None = None) -> None:
        if self._failed is not None:
            failure = self._failed
            self.discard_episode()
            raise RuntimeError(
                "recording episode discarded after an auxiliary sidecar failed"
            ) from failure
        episode_metadata = dict(metadata or {})
        if self.provenance is not None:
            self.provenance.annotate(episode_metadata)
        sidecar = self._sidecar
        full_rate_sidecar = self._full_rate_sidecar
        if sidecar is not None:
            try:
                sidecar.close()
            except Exception as exc:
                self._failed = exc
                self.discard_episode()
                raise RuntimeError(
                    "recording episode discarded because depth FFV1 finalization failed"
                ) from exc
            episode_metadata["live_visualization"] = {
                "format": sidecar.FORMAT,
                "path": sidecar.relative_path,
                "frames": self._frames_in_episode,
            }
        if full_rate_sidecar is not None:
            try:
                full_rate_sidecar.close()
            except Exception as exc:
                self._failed = exc
                self.discard_episode()
                raise RuntimeError(
                    "recording episode discarded because full-rate proprio "
                    "finalization failed"
                ) from exc
            episode_metadata["full_rate_proprio"] = {
                "format": full_rate_sidecar.FORMAT,
                "path": full_rate_sidecar.relative_path,
                "samples": full_rate_sidecar.sample_count,
                "streams": full_rate_sidecar.stream_counts,
                "lerobot_fps": self.fps,
            }
            if full_rate_sidecar.controller_events:
                from .control.dynamic import MAX_FORCE_N, MAX_ROTATION_RAD, MAX_TRAVEL_M, force_limits

                control = episode_metadata.setdefault("control", {})
                control["events"] = full_rate_sidecar.controller_events
                control["force_frame"] = "WORLD"
                control["controller_protocol"] = 1
                if "coeffs" in control:
                    control["force_limits"] = {
                        **force_limits(control["coeffs"]),
                        "max_command_norm_N": MAX_FORCE_N,
                        "max_travel_m": MAX_TRAVEL_M,
                        "max_rotation_rad": MAX_ROTATION_RAD,
                    }
                for event in control["events"]:
                    if event["mode"] == "joint_impedance":
                        relative = event["event"] == "requested" or control.get("sim")
                        event["stiffness_unit"] = "startup_scale" if relative else "Nm/rad"
                    else:
                        event["stiffness_unit"] = ["N/m"] * 3 + ["Nm/rad"] * 3
        self.sink.save_episode(episode_metadata)
        if sidecar is not None:
            sidecar.commit()
        if full_rate_sidecar is not None:
            full_rate_sidecar.commit()
        self._sidecar = None
        self._full_rate_sidecar = None
        self._frames_in_episode = 0
        self._failed = None

    @property
    def last_saved_episode(self) -> dict | None:
        return getattr(self.sink, "last_saved_episode", None)

    def discard_episode(self) -> None:
        try:
            self.sink.discard_episode()
        finally:
            if self._sidecar is not None:
                self._sidecar.discard()
            if self._full_rate_sidecar is not None:
                self._full_rate_sidecar.discard()
            self._sidecar = None
            self._full_rate_sidecar = None
            self._frames_in_episode = 0
            self._failed = None

    def finalize(self) -> None:
        if self._sidecar is not None:
            self._sidecar.discard()
            self._sidecar = None
        if self._full_rate_sidecar is not None:
            self._full_rate_sidecar.discard()
            self._full_rate_sidecar = None
        self._frames_in_episode = 0
        self._failed = None
        self.sink.finalize()
