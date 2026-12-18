"""Synthetic, offline launch matching, timing, force and failure summaries."""

import json

import pytest

from dfc_skill_server import reflection_telemetry as telemetry


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def episode(tmp_path):
    report = {"launch_id": "a" * 32, "profile": "tower", "run_id": "reused",
              "started": 1_700_000_000, "attempts": []}
    for ms in (226, 600):
        report["attempts"].append({"started": report["started"] + (ms - 50) / 1000,
                                   "ended": report["started"] + ms / 1000,
                                   "error": "A queued target expired before dispatch. More detail."})
    report["attempts"].append({"error": "Unrelated failure"})
    ident = {k: report[k] for k in ("launch_id", "profile")}
    stream = {"program_entry": ident.copy(), "max_age_ms": 50.0, "accepted_targets": 123,
              "lookahead": {"expired_windows": 3, "max_check_ms": 55.2, "other": "private"},
              "error": "private", "note": "private"}
    start = 100_000_000_000
    record = {"run_id": report["run_id"], "policy": {"server": {"skill": ident, "stream": stream}},
              "rollout": {"stop_reason": "stale joint telemetry during ordered motion: ['left']"},
              "control": {"arms": {
                  side: {"applied": {"ts": report["started"], "timestamp_ns": start},
                         "controller": {"channel": {"deadman_hard_ms": 500.0}}}
                  for side in ("left", "right")
              }}}
    path = tmp_path / "meta/dfc.json"
    data = {"episodes": {"4": record}}
    _save(path, data)
    return report, record, data, path, start


def _write_streams(episode, *, force=True, drops=0, right=True, motion=False):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    _, record, data, path, start = episode
    rows = {
        "cmd/left/setpoint": [(ms, [0.0]) for ms in (0, 5, 55, 225, 230, 290)],
        "left/q": [(ms, [0.0]) for ms in range(0, 241, 5)],
        "right/gripper": [(0, [.045, 1, 0]), (50, [.02, -10.25, 1])],
        "right/wrench": [(0, [3, 4, 0, 100, 0, 0]), (5, [float("nan"), 0, 8, 0, 0, 0])],
    }
    if motion:
        rows["left/eef_vel"] = [(ms, [0., 0., 0., 0., 0., 0.]) for ms in range(0, 1000, 5)]
        rows["right/eef_vel"] = [(ms, [.1 if ms < 200 or ms >= 800 else 0., 0., 0., 0., 0., 0.])
                                  for ms in range(0, 1000, 5)]
    if right:
        rows.update({"cmd/right/setpoint": [(ms, [0.0]) for ms in (1, 6, 56, 226, 231, 310)],
                     "right/q": [(ms, [0.0]) for ms in range(1, 247, 5)]})
    streams = {k: {"samples": len(v), "dropped_samples": drops} for k, v in rows.items()}
    folder = path.parent.parent / "full_rate_proprio" / "episode_000004"
    common = {"format": "dfc.full_rate_proprio.v1", "samples": sum(map(len, rows.values()))}
    record["full_rate_proprio"] = {**common, "path": "full_rate_proprio/episode_000004",
                                   "streams": {k: len(v) for k, v in rows.items()}}
    _save(path, data)
    _save(folder / "manifest.json", {**common, "episode_start_monotonic_ns": start,
                                     "episode_index": 4, "streams": streams})
    samples = [{"stream": name, "timestamp_ns": start + 1_000_000 * ms,
                **({"values": row} if force else {})}
               for name, values in rows.items() for ms, row in values]
    pq.write_table(pa.Table.from_pylist(samples), folder / "samples.parquet", row_group_size=7)


def test_launch_id_profile_and_exact_episode_required(tmp_path, episode):
    report, record, data, path, _ = episode
    record["metrics"] = {"success": True, "success_source": "operator"}
    _save(path, data)
    for bad in [dict(report, launch_id="b" * 32), dict(report, profile="other"), dict(report, launch_id=None)]:
        result = telemetry.telemetry_evidence(tmp_path, 4, bad)
        assert not result["matched"] and "diagnostics" not in result and "metrics" not in result
    assert not telemetry.telemetry_evidence(tmp_path, 3, report)["matched"]
    record["policy"]["server"]["stream"]["program_entry"]["launch_id"] = "other"
    _save(path, data)
    result = telemetry.telemetry_evidence(tmp_path, 4, report)
    assert not result["matched"] and "metrics" not in result


@pytest.mark.parametrize(("metrics", "expected"), [
    ({"success": False, "success_source": "operator", "extra": "private"},
     {"success": False, "success_source": "operator"}),
    ({"success": True, "success_source": "policy"}, {"success": True, "success_source": "policy"}),
    ({"success": True, "success_source": "private"}, {"success": True}),
    ({"success": "false"}, None), ({"success": 0}, None), ({"success": 1}, None),
    ({"success": None}, None), ({"success_source": "operator"}, None), (None, None),
])
def test_only_explicit_boolean_task_labels_even_without_sidecar(tmp_path, episode, metrics, expected):
    report, record, data, path, _ = episode
    record["metrics"] = metrics
    _save(path, data)
    result = telemetry.telemetry_evidence(tmp_path, 4, report)
    assert result["matched"] and "error" in result
    assert result.get("metrics") == expected


def test_missing_sidecar_reports_only_selected_diagnostics(tmp_path, episode):
    result = telemetry.telemetry_evidence(tmp_path, 4, episode[0])
    assert result["matched"] and "error" in result
    assert result["diagnostics"]["accepted_targets"] == 123
    assert result["diagnostics"]["lookahead"]["expired_windows"] == 3
    assert result["diagnostics"]["stale_joint_telemetry"] == ["left"]
    assert "streams" not in result and "private" not in json.dumps(result, allow_nan=False)


def test_gap_crosses_batches_force_and_clock_alignment(tmp_path, episode, monkeypatch):
    # The first command gap straddles the boundary between batches 1 and 2.
    monkeypatch.setattr(telemetry, "_BATCH", 3)
    _write_streams(episode)
    result = telemetry.telemetry_evidence(tmp_path, 4, episode[0])
    assert "error" not in result and result["matched"]
    rows = result["streams"]
    assert rows["cmd/left/setpoint"]["max_gap_ms"] == 170
    assert rows["cmd/left/setpoint"]["gaps_over_limit"] == 2  # exactly 50 ms is allowed
    assert rows["left/q"]["max_gap_ms"] == 5
    assert rows["left/q"]["last_setpoint_minus_last_q_ms"] == 50
    assert rows["left/q"]["last_q_ms_into_final_setpoint_gap"] == 10
    assert rows["right/gripper"]["min_width_mm"] == 20
    assert rows["right/gripper"]["max_width_mm"] == 45
    assert rows["right/gripper"]["peak_force_N"] == 10.25
    assert rows["right/wrench"]["peak_force_N"] == 5
    assert result["coincident_setpoint_gaps"]["count"] == 1
    assert result["coincident_setpoint_gaps"]["latest"][0]["end_s"] == .225
    correlation = result["expiry_correlation"]
    assert correlation["expired_attempts"] == 2 and correlation["near_paired_gap"] == 1
    assert correlation["recent_attempt_numbers"] == [1]
    assert "private" not in json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("corrupt", ["timestamps", "missing", "started", "disagree", "jump"])
def test_no_alignment_without_consistent_recorded_timebase(tmp_path, episode, corrupt):
    report, record, *_ = episode
    arms = record["control"]["arms"]
    if corrupt == "missing":
        record.pop("control")
    elif corrupt == "timestamps":
        for arm in arms.values():
            arm["applied"]["timestamp_ns"] = 1
    elif corrupt == "disagree":
        arms["left"]["applied"]["ts"] += 5
    elif corrupt == "jump":
        report.update(t=report["started"] + 10, seconds=0.5)
    else:
        report["started"] += 1000
    _write_streams(episode)
    result = telemetry.telemetry_evidence(tmp_path, 4, report)
    assert result["coincident_setpoint_gaps"]["count"] == 1
    assert "unavailable" in result["expiry_correlation"]


def test_unavailable_attempt_timing_is_explicit(tmp_path, episode):
    episode[0]["attempts"][0].pop("started")
    _write_streams(episode)
    result = telemetry.telemetry_evidence(tmp_path, 4, episode[0])
    assert result["expiry_correlation"]["missing_attempt_timestamps"] == 1
    assert result["expiry_correlation"]["near_paired_gap"] == 0


def test_missing_optional_measurements_and_dropped_samples(tmp_path, episode):
    _write_streams(episode, force=False, drops=2, right=False)
    result = telemetry.telemetry_evidence(tmp_path, 4, episode[0])
    assert "coincident_setpoint_gaps" not in result
    assert "unavailable" in result["expiry_correlation"]
    text = " ".join(result["caveats"])
    assert "missing for right" in text and "force measurements" in text and "sample loss" in text


@pytest.mark.parametrize("mismatch", ["path", "count", "manifest", "parquet"])
def test_no_streams_when_sidecar_is_inconsistent(tmp_path, episode, mismatch):
    _write_streams(episode)
    report, record, data, path, _ = episode
    manifest = tmp_path / "full_rate_proprio/episode_000004/manifest.json"
    if mismatch == "path":
        record["full_rate_proprio"]["path"] = "../another_episode"
    elif mismatch == "count":
        record["full_rate_proprio"]["streams"]["left/q"] += 1
    elif mismatch == "parquet":
        (manifest.parent / "samples.parquet").write_bytes(b"corrupt")
    else:
        _save(manifest, {**json.loads(manifest.read_text()), "episode_index": 3})
    _save(path, data)
    result = telemetry.telemetry_evidence(tmp_path, 4, report)
    assert result["matched"] and "error" in result and "streams" not in result


def test_layer_velocities_are_from_the_matched_recording_and_task_scoped(tmp_path, episode, monkeypatch):
    monkeypatch.setattr(telemetry, "_BATCH", 21)
    _write_streams(episode, motion=True)
    report = episode[0]
    assert "left/eef_vel" not in telemetry.telemetry_evidence(tmp_path, 4, report)["streams"]
    report["task"] = "jenga_layer_bimanual"
    rows = telemetry.telemetry_evidence(tmp_path, 4, report)["streams"]
    assert rows["left/eef_vel"]["motion"]["active_s"] == 0
    assert rows["right/eef_vel"]["motion"]["internal_pauses_ge_0_5s"] == 1
    assert rows["right/eef_vel"]["motion"]["paused_s"] == .6
