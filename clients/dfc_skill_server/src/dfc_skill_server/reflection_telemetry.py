"""Read bounded timing and force evidence from a completed, launch-matched episode."""

from __future__ import annotations

from collections import deque
from contextlib import closing
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

_SIDES = ("left", "right")
_FORMAT = "dfc.full_rate_proprio.v1"
_BATCH = 32_768
_MAX_GAPS = 4096
_PAIR_NS = 5_000_000
_ALIGN_NS = 50_000_000


def _numbers(source, *keys):
    return {k: source[k] for k in keys
            if type(source.get(k)) in (int, float) and math.isfinite(source[k])}


def _diagnostics(episode, stream):
    result = _numbers(stream, "accepted_targets", "rejected_targets", "late_targets", "max_age_ms",
                      "max_late_ms", "slow_command_ticks", "max_command_gap_ms")
    result["lookahead"] = _numbers(stream.get("lookahead") or {}, "capacity", "discarded",
                                    "expired_windows", "workspace_rejections", "max_check_ms", "peak_ready", "period_ms")
    rollout = episode.get("rollout") or {}
    result.update(_numbers(rollout, "recorded_timesteps", "frequency_hz"))
    # Keep free-form failures, task instructions and program output out of telemetry.
    reason = rollout.get("stop_reason") or ""
    if reason.startswith("stale joint telemetry during ordered motion:"):
        result["stale_joint_telemetry"] = [s for s in _SIDES if repr(s) in reason]
    result["channels"] = {
        side: _numbers(arm.get("controller", {}).get("channel", {}),
                       "rate_hz", "deadman_ms", "deadman_hard_ms")
        for side, arm in episode.get("control", {}).get("arms", {}).items() if side in _SIDES
    }
    return result


@dataclass
class _Trace:
    samples: int = 0
    first: int = 0
    last: int = 0
    max_gap: int = 0
    gap_count: int = 0
    gaps: deque = field(default_factory=lambda: deque(maxlen=_MAX_GAPS))
    forces: dict = field(default_factory=dict)
    motion: list = field(default_factory=list)

    def add(self, timestamps, limit_ns):
        if not self.samples:
            self.first = self.last = int(timestamps[0])
        delta = np.diff(timestamps, prepend=np.int64(self.last))
        if self.first <= 0 or delta.min() < 0:
            raise ValueError("Invalid stream timestamps")
        self.samples += len(timestamps)
        self.last = int(timestamps[-1])
        self.max_gap = max(self.max_gap, int(delta.max()))
        if limit_ns is not None:
            for i in np.flatnonzero(delta > limit_ns):
                self.gap_count += 1
                self.gaps.append((int(timestamps[i] - delta[i]), int(timestamps[i])))

    def record_force(self, name, values, indices):
        # The v1 sidecar stores mixed-width rows as list<double>. Gather only
        # the relevant columns, avoiding materializing millions of Python lists.
        grip = name.endswith("/gripper")
        dim = 2 if grip else 3
        offsets = values.offsets.to_numpy()
        starts = offsets[indices]
        if np.any(offsets[indices + 1] - starts < dim):
            raise ValueError("Missing force columns")
        data = values.values.to_numpy(zero_copy_only=False)
        rows = data[starts[:, None] + np.arange(dim)]
        rows = rows[np.isfinite(rows).all(axis=1)]
        if not len(rows):
            return
        if grip:
            width = rows[:, 0] * 1000
            self.forces["min_width_mm"] = min(self.forces.get("min_width_mm", math.inf), float(width.min()))
            self.forces["max_width_mm"] = max(self.forces.get("max_width_mm", -math.inf), float(width.max()))
            peak = np.abs(rows[:, 1]).max()
        else:
            peak = np.linalg.norm(rows, axis=1).max()
        if math.isfinite(peak):
            self.forces["peak_force_N"] = max(self.forces.get("peak_force_N", 0.), float(peak))


def _scan(path, manifest, limit_ns, *, layer=False):
    import pyarrow.parquet as pq  # Optional in a standalone skill server.

    info = manifest["streams"]
    keys = [key for side in _SIDES for key in
            (f"cmd/{side}/setpoint", f"{side}/q", f"{side}/gripper", f"{side}/wrench") if key in info]
    if layer:
        keys.extend(f"{side}/eef_vel" for side in _SIDES if f"{side}/eef_vel" in info)
    traces = {name: _Trace() for name in keys}
    with closing(pq.ParquetFile(path, read_dictionary=["stream"])) as reader:
        if reader.metadata.num_rows != manifest["samples"]:
            raise ValueError("Mismatched sidecar length")
        columns = ["stream", "timestamp_ns"]
        if "values" in reader.schema_arrow.names:
            columns.append("values")
        for batch in reader.iter_batches(batch_size=_BATCH, columns=columns, use_threads=False):
            names, stamps = batch.column(0), batch.column(1).to_numpy()
            ids = {name: i for i, name in enumerate(names.dictionary.to_pylist())}
            codes = names.indices.to_numpy()
            for name, trace in traces.items():
                if name not in ids:
                    continue
                indices = np.flatnonzero(codes == ids[name])
                if not len(indices):
                    continue
                trace.add(stamps[indices], limit_ns if name.startswith("cmd/") else None)
                if len(columns) == 3 and name.endswith(("/gripper", "/wrench")):
                    trace.record_force(name, batch.column(2), indices)
                if len(columns) == 3 and name.endswith("/eef_vel"):
                    values = batch.column(2)
                    offsets = values.offsets.to_numpy()
                    valid = indices[offsets[indices + 1] - offsets[indices] == 6]
                    data = values.values.to_numpy(zero_copy_only=False)
                    rows = data[offsets[valid, None] + np.arange(6)]
                    finite = np.isfinite(rows).all(axis=1)
                    if finite.any():
                        times = stamps[valid[finite]] - manifest["episode_start_monotonic_ns"]
                        trace.motion.append((times // 100_000_000, rows[finite]))
    for name, trace in traces.items():
        record = info[name]
        if (trace.samples != record["samples"] or
                (trace.samples and (trace.first != record.get("first_timestamp_ns", trace.first)
                                    or trace.last != record.get("last_timestamp_ns", trace.last)))):
            raise ValueError("Stream and manifest disagree")
    return {name: trace for name, trace in traces.items() if trace.samples}


def _summarize(traces, manifest, caveats):
    streams = {}
    start = manifest["episode_start_monotonic_ns"]
    for name, trace in traces.items():
        record = manifest["streams"][name]
        row = _numbers(record, "nominal_rate_hz", "observed_rate_hz", "dropped_samples")
        row.update(samples=trace.samples, last_s=round((trace.last - start) / 1e9, 6),
                   max_gap_ms=round(trace.max_gap / 1e6, 3) if trace.samples > 1 else None)
        if name.startswith("cmd/"):
            row["gaps_over_limit"] = trace.gap_count
        if name.endswith(("/gripper", "/wrench")):
            row.update({k: round(v, 3) for k, v in trace.forces.items() if math.isfinite(v)})
            if not trace.forces:
                caveats.append(f"No usable force measurements for {name}.")
        if name.endswith("/eef_vel"):
            from .layer_evidence import motion_summary

            row["motion"] = motion_summary(trace.motion)
        streams[name] = row
    for side in _SIDES:
        cmd, q = f"cmd/{side}/setpoint", f"{side}/q"
        if cmd in streams and q in streams:
            last_q = traces[q].last
            streams[q]["last_setpoint_minus_last_q_ms"] = round((traces[cmd].last - last_q) / 1e6, 3)
            if traces[cmd].gaps:
                before, after = traces[cmd].gaps[-1]
                if before <= last_q <= after:
                    streams[q]["last_q_ms_into_final_setpoint_gap"] = round((last_q - before) / 1e6, 3)
        else:
            caveats.append(f"Setpoint or joint telemetry missing for {side}.")
        if q in streams:
            for measure in ("gripper", "wrench"):
                if f"{side}/{measure}" not in streams:
                    caveats.append(f"No recorded {measure} stream for {side}.")
    if any(row.get("dropped_samples") for row in streams.values()):
        caveats.append("Recorder sample loss can inflate observed gaps.")
    return streams


def _pairs(traces):
    left = iter(traces["cmd/left/setpoint"].gaps)
    right = iter(traces["cmd/right/setpoint"].gaps)
    a, b = next(left, None), next(right, None)
    while a and b:
        if max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= _PAIR_NS:
            yield a, b
            a, b = next(left, None), next(right, None)
        elif a < b:
            a = next(left, None)
        else:
            b = next(right, None)


def _clock_offset(episode, report, start):
    # The native control report sampled wall and monotonic clocks together.
    # A reading from this analysis process might come from another boot.
    offsets = []
    for arm in episode.get("control", {}).get("arms", {}).values():
        stamp = _numbers(arm.get("applied") or {}, "ts", "timestamp_ns")
        if len(stamp) == 2 and abs(stamp["timestamp_ns"] - start) <= 10_000_000_000:
            offsets.append(round(stamp["ts"] * 1e9) - stamp["timestamp_ns"])
    if not offsets or max(offsets) - min(offsets) > 5_000_000:
        return None
    times = _numbers(report, "started", "seconds", "t")
    if "started" in times and abs(times["started"] - (start + offsets[0]) / 1e9) > 10:
        return None
    # A large difference between the reported elapsed time and wall duration
    # makes it unsafe to place individual attempts on the monotonic timeline.
    if len(times) == 3 and abs(times["t"] - times["started"] - times["seconds"]) > 2:
        return None
    return offsets[0]


def _correlate(report, gaps, offset):
    attempts = [(i, a) for i, a in enumerate(report.get("attempts", []), 1)
                if (a.get("error") or "").startswith("A queued target expired before dispatch")]
    result = {"expired_attempts": len(attempts)}
    if offset is None or gaps is None:
        result["unavailable"] = "Needs paired setpoints and consistent recorded clock anchors from this launch."
        return result
    matched = []
    pending = 0
    for i, attempt in attempts:
        times = _numbers(attempt, "started", "ended")
        if len(times) != 2 or times["started"] > times["ended"]:
            pending += 1
            continue
        begin, end = (round(times[k] * 1e9) - offset for k in ("started", "ended"))
        if any(begin <= a[1] <= end + 5_000_000 and abs(end - a[1]) <= _ALIGN_NS for a, _ in gaps):
            matched.append(i)
    if pending:
        result["missing_attempt_timestamps"] = pending
    result.update(near_paired_gap=len(matched), recent_attempt_numbers=matched[-8:],
                  method="Approximate. Attempt end within 50 ms of a paired gap ending during the attempt.")
    return result


def telemetry_evidence(dataset: Path, episode_index: int, report: dict) -> dict:
    """Collect local evidence only after the episode's launch ID and profile match."""
    caveats = []
    out = {"episode_index": episode_index, "matched": False, "caveats": caveats}
    try:
        if type(episode_index) is not int or episode_index < 0:
            raise ValueError("Invalid episode")
        dataset = Path(dataset)
        episodes = json.loads((dataset / "meta/dfc.json").read_text())["episodes"]
        episode = episodes[str(episode_index)]
        server = episode["policy"]["server"]
        stream = server.get("stream") or {}
        for key in ("launch_id", "profile"):
            value = report.get(key)
            if (not isinstance(value, str) or not value or server["skill"].get(key) != value
                    or (stream.get("program_entry") or {}).get(key, value) != value):
                return {**out, "error": "Episode launch or profile mismatch."}
        out["matched"] = True
        # Outcome labels belong to the episode, independent of skill returns or
        # full-rate recording availability. Never coerce an absent or bad label.
        metrics = episode.get("metrics")
        if isinstance(metrics, dict) and isinstance(metrics.get("success"), bool):
            out["metrics"] = {"success": metrics["success"]}
            if metrics.get("success_source") in ("operator", "policy"):
                out["metrics"]["success_source"] = metrics["success_source"]
        out["diagnostics"] = _diagnostics(episode, stream)
        root = Path("full_rate_proprio") / f"episode_{episode_index:06d}"
        reference = episode["full_rate_proprio"]
        # Do not follow arbitrary paths in imported metadata.
        if reference["path"] != root.as_posix():
            raise ValueError("Unexpected sidecar path")
        folder = dataset / root
        manifest = json.loads((folder / "manifest.json").read_text())
        start = manifest["episode_start_monotonic_ns"]
        if (manifest["episode_index"] != episode_index or manifest["format"] != _FORMAT
                or reference["format"] != _FORMAT or manifest["samples"] != reference["samples"]
                or type(start) is not int or start <= 0
                or {k: v["samples"] for k, v in manifest["streams"].items()} != reference["streams"]):
            raise ValueError("Sidecar metadata mismatch")
        out["episode_start_monotonic_ns"] = start
        limit = out["diagnostics"].get("max_age_ms")
        if not limit or limit <= 0:
            limit = 50
            caveats.append("No runtime deadline recorded. Using 50 ms only as a gap comparison threshold.")
        out["gap_threshold_ms"] = limit
        traces = _scan(folder / "samples.parquet", manifest, round(limit * 1e6),
                       layer=report.get("task") == "jenga_layer_bimanual")
        out["streams"] = _summarize(traces, manifest, caveats)
        gaps = None
        if all(f"cmd/{side}/setpoint" in traces for side in _SIDES):
            gaps = list(_pairs(traces))
            if any(t.gap_count > _MAX_GAPS for t in traces.values()):
                caveats.append(f"Pairing limited to the last {_MAX_GAPS} gaps per side.")
            out["coincident_setpoint_gaps"] = {
                "count": len(gaps), "endpoint_tolerance_ms": _PAIR_NS / 1e6,
                "latest": [{"end_s": round((a[1] - start) / 1e9, 6),
                            "left_ms": round((a[1] - a[0]) / 1e6, 3),
                            "right_ms": round((b[1] - b[0]) / 1e6, 3)}
                           for a, b in gaps[-3:]],
            }
        out["expiry_correlation"] = _correlate(report, gaps, _clock_offset(episode, report, start))
        caveats.append("Times are episode-relative. Gaps measure host publications. Timing and force extrema "
                       "alone cannot establish a cause or physical contact.")
    except ImportError:
        out["error"] = "Full-rate analysis requires PyArrow."
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
        out["error"] = ("Full-rate data unavailable or inconsistent with episode metadata." if out["matched"]
                        else "Episode metadata unavailable or invalid. Launch identity unverified.")
    return out
