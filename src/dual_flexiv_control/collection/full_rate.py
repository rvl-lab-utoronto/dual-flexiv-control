"""Lossless, source-rate numeric stream sidecar for collection episodes.

LeRobot rows intentionally remain camera/policy aligned (15 Hz by default).  The
shared-memory rings retain every numeric producer sample between those rows, so
collection can drain them into this Parquet sidecar without polling the robot a
second time or changing the policy dataset cadence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Callable

import numpy as np

from ..streams.stream import StreamReader


def _value_metadata(stream_name: str, dim: int) -> tuple[list[str], list[str]]:
    """Human-readable component names and units for the recorded vector."""
    signal = stream_name.rsplit("/", 1)[-1]
    joints = [f"joint_{index}" for index in range(dim)]
    if stream_name.startswith("cmd/") and signal == "setpoint" and dim % 2 == 0:
        dof = dim // 2
        return (
            [f"q_d_{index}" for index in range(dof)]
            + [f"dq_d_{index}" for index in range(dof)],
            ["rad"] * dof + ["rad/s"] * dof,
        )
    if stream_name.startswith("cmd/") and signal == "gripper" and dim == 1:
        return ["command"], ["normalized"]
    if stream_name.startswith("cmd/") and signal == "gripper" and dim == 2:
        return ["command", "force_cap"], ["normalized", "N"]
    if stream_name.startswith(("factr/", "factr/raw/")):
        return (
            [f"joint_{index}" for index in range(max(0, dim - 1))] + ["gripper"],
            ["rad"] * max(0, dim - 1) + ["normalized"],
        )
    if signal == "robot_timestamp" and dim == 2:
        return ["seconds_since_epoch", "nanoseconds"], ["s", "ns"]
    if signal in {"q", "theta", "q_d"}:
        return joints, ["rad"] * dim
    if signal in {"dq", "dtheta"}:
        return joints, ["rad/s"] * dim
    if signal in {"tau", "tau_des", "tau_ext", "tau_interact"}:
        return joints, ["N*m"] * dim
    if signal == "tau_dot":
        return joints, ["N*m/s"] * dim
    if signal == "temperature":
        return joints, ["degC"] * dim
    if signal in {
        "ft_sensor_raw",
        "wrench",
        "wrench_tcp",
        "wrench_world",
        "wrench_tcp_raw",
        "wrench_world_raw",
    } and dim == 6:
        return ["fx", "fy", "fz", "mx", "my", "mz"], [
            "N", "N", "N", "N*m", "N*m", "N*m",
        ]
    if signal in {"eef", "flange_pose"} and dim == 7:
        return ["x", "y", "z", "qw", "qx", "qy", "qz"], [
            "m", "m", "m", "1", "1", "1", "1",
        ]
    if signal == "eef_vel" and dim == 6:
        return ["vx", "vy", "vz", "wx", "wy", "wz"], [
            "m/s", "m/s", "m/s", "rad/s", "rad/s", "rad/s",
        ]
    if signal == "gripper" and dim == 3:
        return ["width", "force", "is_moving"], ["m", "N", "bool"]
    return [f"value_{index}" for index in range(dim)], ["unknown"] * dim


class FullRateProprioSidecar:
    """Incrementally persist all newly published samples from numeric streams."""

    FORMAT = "dfc.full_rate_proprio.v1"
    ROOT = "full_rate_proprio"

    def __init__(
        self,
        dataset_dir: str | os.PathLike[str],
        episode_index: int,
        sources: Callable[[], dict[str, StreamReader]],
        run_id: str,
        *,
        episode_start_ns: int,
        lerobot_fps: float,
    ) -> None:
        import pyarrow as pa  # noqa: PLC0415 - supplied by the LeRobot dependency
        import pyarrow.parquet as pq  # noqa: PLC0415

        self._pa = pa
        self._sources = sources
        self.episode_index = int(episode_index)
        self.episode_start_ns = int(episode_start_ns)
        self.lerobot_fps = float(lerobot_fps)
        self.dataset_dir = Path(dataset_dir)
        self.final_dir = (
            self.dataset_dir / self.ROOT / f"episode_{self.episode_index:06d}"
        )
        safe_run_id = "".join(c if c.isalnum() else "_" for c in str(run_id))
        self.temp_dir = self.final_dir.with_name(
            f".{self.final_dir.name}.{safe_run_id or os.getpid()}.tmp"
        )
        if self.final_dir.exists():
            raise FileExistsError(
                f"full-rate proprio sidecar already exists: {self.final_dir}"
            )
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        self.temp_dir.mkdir(parents=True)

        self._schema = pa.schema((
            pa.field("stream", pa.string(), nullable=False),
            pa.field("timestamp_ns", pa.int64(), nullable=False),
            pa.field("episode_time_s", pa.float64(), nullable=False),
            pa.field("sequence_index", pa.int64(), nullable=False),
            pa.field("values", pa.list_(pa.float64()), nullable=False),
        ))
        self._writer = pq.ParquetWriter(
            self.temp_dir / "samples.parquet",
            self._schema,
            compression="zstd",
            use_dictionary=["stream"],
        )
        self._last_seq: dict[str, int] = {}
        self._streams: dict[str, dict] = {}
        self._buffer_stream: list[str] = []
        self._buffer_t_ns: list[int] = []
        self._buffer_seq: list[int] = []
        self._buffer_values: list[list[float]] = []
        self._row_group_size = 4096
        self._closed = False
        self._committed = False

    @classmethod
    def dataset_manifest(cls, lerobot_fps: float) -> dict:
        return {
            "format": cls.FORMAT,
            "storage": f"{cls.ROOT}/episode_XXXXXX/samples.parquet",
            "manifest": f"{cls.ROOT}/episode_XXXXXX/manifest.json",
            "sampling": "native source rate; independent of LeRobot frame rate",
            "lerobot_fps": float(lerobot_fps),
            "columns": [
                "stream",
                "timestamp_ns",
                "episode_time_s",
                "sequence_index",
                "values",
            ],
        }

    def _record_stream_metadata(self, name: str, reader: StreamReader) -> dict:
        record = self._streams.get(name)
        if record is not None:
            return record
        entry = reader.entry
        dim = int(np.prod(entry.sample_shape))
        names, units = _value_metadata(name, dim)
        record = {
            "dtype": str(entry.dtype),
            "shape": [int(value) for value in entry.sample_shape],
            "names": names,
            "units": units,
            "nominal_rate_hz": (
                None if entry.rate_hz is None else float(entry.rate_hz)
            ),
            "samples": 0,
            "first_timestamp_ns": None,
            "last_timestamp_ns": None,
            "dropped_samples": 0,
        }
        self._streams[name] = record
        return record

    def _write(self, name: str, reader: StreamReader, samples) -> None:
        if samples.n == 0:
            return
        record = self._record_stream_metadata(name, reader)
        previous = self._last_seq.get(name)
        first_seq = int(samples.seq[0])
        if previous is not None and first_seq > previous + 1:
            record["dropped_samples"] += first_seq - previous - 1
        if samples.overrun:
            # ``first_seq - previous - 1`` already captures the exact missing
            # count whenever a prior cursor exists. The flag remains useful for
            # the initial read, where no earlier sequence belongs to the episode.
            record["overrun_observed"] = True

        n = samples.n
        self._buffer_stream.extend([name] * n)
        self._buffer_t_ns.extend(int(value) for value in samples.t_ns)
        self._buffer_seq.extend(int(value) for value in samples.seq)
        self._buffer_values.extend(
            np.asarray(samples.data, dtype=np.float64).tolist()
        )
        record["samples"] += n
        first_timestamp = int(samples.t_ns[0])
        last_timestamp = int(samples.t_ns[-1])
        if record["first_timestamp_ns"] is None:
            record["first_timestamp_ns"] = first_timestamp
        record["last_timestamp_ns"] = last_timestamp
        self._last_seq[name] = int(samples.seq[-1])

    def _flush(self) -> None:
        if not self._buffer_stream:
            return
        pa = self._pa
        timestamps = np.asarray(self._buffer_t_ns, dtype=np.int64)
        table = pa.Table.from_arrays(
            [
                pa.array(self._buffer_stream, type=pa.string()),
                pa.array(timestamps, type=pa.int64()),
                pa.array(
                    (timestamps.astype(np.float64) - self.episode_start_ns) / 1e9,
                    type=pa.float64(),
                ),
                pa.array(self._buffer_seq, type=pa.int64()),
                pa.array(self._buffer_values, type=pa.list_(pa.float64())),
            ],
            schema=self._schema,
        )
        self._writer.write_table(table)
        self._buffer_stream.clear()
        self._buffer_t_ns.clear()
        self._buffer_seq.clear()
        self._buffer_values.clear()

    def capture(self) -> None:
        """Drain every sample published since the preceding capture."""
        if self._closed:
            raise RuntimeError("cannot capture into a closed full-rate sidecar")
        for name, reader in self._sources().items():
            previous = self._last_seq.get(name)
            if previous is None:
                # Define episode membership at the first committed LeRobot row:
                # retain one coherent source sample at that boundary, not the
                # ring's pre-episode history.
                samples = reader.latest()
            else:
                pending = int(reader.write_count) - (previous + 1)
                if pending <= 0:
                    continue
                samples = reader.last(min(pending, reader.capacity))
                if samples.n:
                    keep = samples.seq > previous
                    if not bool(np.all(keep)):
                        samples = type(samples)(
                            data=samples.data[keep],
                            t_ns=samples.t_ns[keep],
                            seq=samples.seq[keep],
                            overrun=samples.overrun,
                        )
            self._write(name, reader, samples)
        if len(self._buffer_stream) >= self._row_group_size:
            self._flush()

    def close(self) -> None:
        if self._closed:
            return
        self.capture()
        self._flush()
        self._writer.close()
        for record in self._streams.values():
            elapsed_ns = (
                int(record["last_timestamp_ns"])
                - int(record["first_timestamp_ns"])
                if record["samples"] > 1
                else 0
            )
            record["observed_rate_hz"] = (
                (int(record["samples"]) - 1) * 1e9 / elapsed_ns
                if elapsed_ns > 0
                else None
            )
        manifest = {
            "format": self.FORMAT,
            "episode_index": self.episode_index,
            "episode_start_monotonic_ns": self.episode_start_ns,
            "lerobot_fps": self.lerobot_fps,
            "samples": sum(int(item["samples"]) for item in self._streams.values()),
            "streams": self._streams,
        }
        (self.temp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        self._closed = True

    @property
    def relative_path(self) -> str:
        return str(self.final_dir.relative_to(self.dataset_dir))

    @property
    def sample_count(self) -> int:
        return sum(int(item["samples"]) for item in self._streams.values())

    @property
    def stream_counts(self) -> dict[str, int]:
        return {
            name: int(record["samples"])
            for name, record in self._streams.items()
        }

    def commit(self) -> str:
        self.close()
        os.replace(self.temp_dir, self.final_dir)
        self._committed = True
        return self.relative_path

    def discard(self) -> None:
        try:
            if not self._closed:
                self._writer.close()
                self._closed = True
        finally:
            if not self._committed:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
