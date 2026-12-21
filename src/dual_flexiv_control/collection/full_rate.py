"""Source-rate numeric stream sidecar for demonstrations and evaluations.

LeRobot rows intentionally remain camera/policy aligned (15 Hz by default).  The
shared-memory rings retain every numeric producer sample between those rows, so
recorders can drain them into this Parquet sidecar without polling the robot a
second time or changing the policy dataset cadence.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from ..control import GRIPPER
from ..control import SETPOINT
from ..control import streamed_layout
from ..control.dynamic import APPLIED, REQUEST
from ..interfaces.flexiv import commanded_joint_stream_name
from ..streams.stream import StreamReader

log = logging.getLogger(__name__)


class FullRateSources:
    """Borrow sensor readers from the brain and own read-only command views."""

    def __init__(self, brain, stream_names, registry, control_arms) -> None:
        self._sensors = {name: brain.reader(name) for name in stream_names}
        self._registry = registry
        self._controls = {side: arm.control for side, arm in control_arms.items()}
        self._inputs: dict[str, StreamReader] = {}
        self._joints: dict[str, StreamReader] = {}
        self.setpoint_layouts: dict[str, list[tuple[str, int, int]]] = {}

    def attach_inputs(self, control_registry, specs_by_side) -> None:
        """Attach only channels opened by this run, excluding discrete events."""
        for side, specs in specs_by_side.items():
            for key in (SETPOINT, GRIPPER, REQUEST, APPLIED):
                if key not in specs:
                    continue
                name = specs[key].name
                entry = control_registry.get(name)
                if entry is None:
                    raise RuntimeError(f"control input stream {name!r} disappeared")
                self._inputs[name] = StreamReader.attach(entry)
                if key == SETPOINT:
                    self.setpoint_layouts[name] = streamed_layout(self._controls[side])

    def commanded_joints(self) -> dict[str, StreamReader]:
        # The follower can start publishing after the first home setpoint.
        # Waiting during startup for this optional output would block homing.
        for side, ctrl in self._controls.items():
            if side in self._joints or ctrl.kind not in {"qpos", "delta_qpos"}:
                continue
            entry = self._registry.get(commanded_joint_stream_name(side))
            if entry is not None:
                try:
                    self._joints[side] = StreamReader.attach(entry)
                except FileNotFoundError:
                    # The arm may unlink its output while the episode is closing.
                    continue
        return self._joints

    def __call__(self) -> dict[str, StreamReader]:
        outputs = {
            commanded_joint_stream_name(side): reader
            for side, reader in self.commanded_joints().items()
        }
        return {**self._sensors, **self._inputs, **outputs}

    def close(self) -> None:
        for readers in (self._inputs, self._joints):
            for reader in readers.values():
                try:
                    reader.close()
                except Exception:  # noqa: BLE001 - release all remaining readers
                    log.exception("error closing full-rate command reader")
            readers.clear()


def _value_metadata(stream_name: str, dim: int) -> tuple[list[str], list[str]]:
    """Human-readable component names and units for the recorded vector."""
    signal = stream_name.rsplit("/", 1)[-1]
    if signal in (REQUEST, APPLIED):
        names = ["revision", "mode"]
        names += [f"stiffness_{i}" for i in range(7)] + [f"damping_ratio_{i}" for i in range(7)]
        names += [f"force_axis_{axis}" for axis in ("x", "y", "z", "rx", "ry", "rz")]
        names += ["fx", "fy", "fz", "mx", "my", "mz"]
        units = ["index", "enum"] + ["mode_dependent"] * 7 + ["ratio"] * 7 + ["bool"] * 6
        units += ["N"] * 3 + ["Nm"] * 3
        if signal == APPLIED:
            names += [f"anchor_{axis}" for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")]
            units += ["m"] * 3 + ["unitless"] * 4
        return names, units
    joints = [f"joint_{index}" for index in range(dim)]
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
    if signal in {"dq", "dtheta", "dq_d"}:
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
        "wrench_d",
        "wrench_tcp",
        "wrench_world",
        "wrench_tcp_raw",
        "wrench_world_raw",
    } and dim == 6:
        return ["fx", "fy", "fz", "mx", "my", "mz"], [
            "N", "N", "N", "N*m", "N*m", "N*m",
        ]
    if signal in {"eef", "flange_pose", "pose_d"} and dim == 7:
        return ["x", "y", "z", "qw", "qx", "qy", "qz"], [
            "m", "m", "m", "1", "1", "1", "1",
        ]
    if signal in {"eef_vel", "twist_d"} and dim == 6:
        return ["vx", "vy", "vz", "wx", "wy", "wz"], [
            "m/s", "m/s", "m/s", "rad/s", "rad/s", "rad/s",
        ]
    if signal == "gripper" and dim == 3:
        return ["width", "force", "is_moving"], ["m", "N", "bool"]
    return [f"value_{index}" for index in range(dim)], ["unknown"] * dim


#: The one table of element names and units (also what the rig interface declares).
value_metadata = _value_metadata


def _setpoint_metadata(layout: list[tuple[str, int, int]]) -> tuple[list[str], list[str]]:
    """Use the configured field order, since pose and force can both be 13-wide."""
    names, units = [], []
    for field, start, end in layout:
        components, field_units = _value_metadata(field, end - start)
        if field in {"q_d", "dq_d"}:
            components = [str(i) for i in range(end - start)]
        names.extend(f"{field}_{component}" for component in components)
        units.extend(field_units)
    return names, units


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
        self._last_revision: dict[str, int] = {}
        self.controller_events: list[dict] = []
        self._streams: dict[str, dict] = {}
        self._buffer_stream: list[str] = []
        self._buffer_t_ns: list[int] = []
        self._buffer_seq: list[int] = []
        self._buffer_values: list[np.ndarray] = []
        self._row_group_size = 4096
        # Stream policies record a frame on their command thread. Hand off
        # complete buffers so Arrow conversion, compression and disk I/O can
        # run independently. A single pending write bounds the backlog.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="proprio")
        self._pending: Future[None] | None = None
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
        if isinstance(self._sources, FullRateSources) and name in self._sources.setpoint_layouts:
            names, units = _setpoint_metadata(self._sources.setpoint_layouts[name])
        else:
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
        signal = name.rsplit("/", 1)[-1]
        if signal in (REQUEST, APPLIED):
            revisions = samples.data[:, 0]
            changes = np.flatnonzero(np.diff(revisions, prepend=self._last_revision.get(name, 0)))
            for index in changes:
                row = samples.data[index]
                joint = row[1] == 0
                width = 7 if joint else 6
                event = {
                    "side": name.split("/")[1],
                    "event": "requested" if signal == REQUEST else "applied",
                    "timestamp_ns": int(samples.t_ns[index]),
                    "sequence_index": int(samples.seq[index]),
                    "revision": int(row[0]),
                    "mode": "joint_impedance" if joint else "cartesian_force",
                    "stiffness": row[2:2 + width].tolist(),
                    "damping_ratio": row[9:9 + width].tolist(),
                }
                if joint and signal == REQUEST and not row[9:16].any():
                    event["damping_ratio"] = "startup"
                if not joint:
                    event["axes"] = row[16:22].astype(bool).tolist()
                    if signal == APPLIED:
                        event["anchor"] = row[28:35].tolist()
                self.controller_events.append(event)
            self._last_revision[name] = int(revisions[-1])
            if previous is None:
                record["dropped_samples"] += first_seq
        self._buffer_stream.extend([name] * n)
        self._buffer_t_ns.extend(int(value) for value in samples.t_ns)
        self._buffer_seq.extend(int(value) for value in samples.seq)
        # StreamReader returns a private batch. Keep it contiguous by stream,
        # avoiding one Python list allocation per sample on the command thread.
        self._buffer_values.append(np.asarray(samples.data, dtype=np.float64))
        record["samples"] += n
        first_timestamp = int(samples.t_ns[0])
        last_timestamp = int(samples.t_ns[-1])
        if record["first_timestamp_ns"] is None:
            record["first_timestamp_ns"] = first_timestamp
        record["last_timestamp_ns"] = last_timestamp
        self._last_seq[name] = int(samples.seq[-1])

    def _write_group(self, streams, times, sequences, values) -> None:
        pa = self._pa
        timestamps = np.asarray(times, dtype=np.int64)
        # Preserve the variable-width values column without building per-row objects.
        offsets = np.empty(len(streams) + 1, dtype=np.int32)
        offsets[0] = 0
        start = 1
        for batch in values:
            stop = start + len(batch)
            offsets[start:stop] = batch.shape[1]
            start = stop
        np.cumsum(offsets, out=offsets)
        flat = np.concatenate([batch.reshape(-1) for batch in values])
        value_lists = pa.ListArray.from_arrays(offsets, pa.array(flat, type=pa.float64()))
        table = pa.Table.from_arrays(
            [
                pa.array(streams, type=pa.string()),
                pa.array(timestamps, type=pa.int64()),
                pa.array(
                    (timestamps.astype(np.float64) - self.episode_start_ns) / 1e9,
                    type=pa.float64(),
                ),
                pa.array(sequences, type=pa.int64()),
                value_lists,
            ],
            schema=self._schema,
        )
        self._writer.write_table(table)

    def _flush(self, *, final: bool = False) -> None:
        if self._pending is not None:
            # Allow a slow group to finish while the next one accumulates.
            # Apply backpressure only if the buffer grows to two groups.
            if (not final and not self._pending.done()
                    and len(self._buffer_stream) < 2 * self._row_group_size):
                return
            self._pending.result()
            self._pending = None
        if self._buffer_stream and (final or len(self._buffer_stream) >= self._row_group_size):
            self._pending = self._executor.submit(
                self._write_group, self._buffer_stream, self._buffer_t_ns,
                self._buffer_seq, self._buffer_values,
            )
            self._buffer_stream = []
            self._buffer_t_ns = []
            self._buffer_seq = []
            self._buffer_values = []

    def capture(self) -> None:
        """Drain every sample published since the preceding capture."""
        if self._closed:
            raise RuntimeError("cannot capture into a closed full-rate sidecar")
        for name, reader in self._sources().items():
            previous = self._last_seq.get(name)
            if previous is None and name.rsplit("/", 1)[-1] in (REQUEST, APPLIED):
                # These rings are born with this rollout. Preserve transitions
                # between the first command and the first camera frame.
                samples = reader.last(reader.capacity)
            elif previous is None:
                # Define episode membership at the first committed LeRobot row:
                # retain one coherent source sample at that boundary, not the
                # ring's pre-episode history.
                samples = reader.latest()
            else:
                pending = int(reader.write_count) - (previous + 1)
                if pending <= 0:
                    continue
                samples = reader.last(min(pending, reader.capacity))
                # last() snapshots the producer cursor again. If it advanced
                # between reads, recover the skipped prefix while still in-ring.
                if samples.n and samples.seq[0] > previous + 1 and pending < reader.capacity:
                    samples = reader.last(reader.capacity)
                if samples.n and samples.seq[0] <= previous:
                    keep = samples.seq > previous
                    samples = type(samples)(
                        data=samples.data[keep],
                        t_ns=samples.t_ns[keep],
                        seq=samples.seq[keep],
                        overrun=samples.overrun,
                    )
            self._write(name, reader, samples)
        self._flush()

    def close(self) -> None:
        if self._closed:
            return
        self.capture()
        self._flush(final=True)
        self._executor.shutdown()
        if self._pending is not None:
            self._pending.result()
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
        if self.controller_events:
            self.controller_events.sort(key=lambda e: e["timestamp_ns"])
            manifest["controller_protocol"] = {
                "version": 1, "modes": {"0": "joint_impedance", "1": "cartesian_force"},
                "force_frame": "WORLD", "anchor": "TCP xyz wxyz",
                "joint_request": "scale relative to startup K_q; zero damping selects startup Z_q",
                "joint_applied": "Nm/rad on hardware; scale in simulation",
                "cartesian": "N/m for xyz, Nm/rad for rotation, seventh slot unused",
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
                self._executor.shutdown(cancel_futures=True)
                self._writer.close()
                self._closed = True
        finally:
            if not self._committed:
                shutil.rmtree(self.temp_dir, ignore_errors=True)
