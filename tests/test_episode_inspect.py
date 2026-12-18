"""Offline inspection of a DFC dataset where two launches share a run and files."""

import base64
import hashlib
import json

import numpy as np
import pytest

from dual_flexiv_control.episodes import inspect_episode, main

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

CAMERA = "observation.images.wrist_right"
LAUNCH = "a" * 32
IMAGE = b"\xff\xd8fixture\xff\xd9"


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "runtime" / "skill_runs" / LAUNCH / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "launch_id": LAUNCH, "commit": "b", "skill": "take", "run_id": "same",
        "decisions": [{"run_id": LAUNCH, "selected": "retry", "t_ns": 1234,
                       "images": {"../wrist": base64.b64encode(IMAGE).decode()}}],
    }))
    return path


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dfc" / "test"
    meta = root / "meta"
    episodes = meta / "episodes" / "chunk-000"
    episodes.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({
        "fps": 10, "data_path": "data-{file_index}.parquet",
        "video_path": "video-{file_index}.mp4",
        "features": {CAMERA: {"dtype": "video"}},
    }))
    (meta / "dfc.json").write_text(json.dumps({"episodes": {
        "0": {"run_id": "same", "metrics": {"success": False},
              "policy": {"server": {"stream": {"reported_success": False}}}},
        "1": {"run_id": "same", "metrics": {"success": True, "success_source": "operator"},
              "policy": {"server": {"skill": {"commit": "b", "parameters_sha256": "p",
                                              "name": "take", "launch_id": LAUNCH,
                                              "arguments": {"n": 2}},
                                    "stream": {"reported_success": False}}}},
    }}))
    pq.write_table(pa.table({
        "episode_index": [0, 1], "length": [3, 3],
        "data/chunk_index": [0, 0], "data/file_index": [2, 2],
        f"videos/{CAMERA}/chunk_index": [0, 0], f"videos/{CAMERA}/file_index": [3, 3],
        f"videos/{CAMERA}/from_timestamp": [0., .3],
    }), episodes / "file-000.parquet")
    pq.write_table(pa.table({
        "episode_index": [0, 0, 0, 1, 1, 1], "frame_index": [0, 1, 2] * 2,
        "viz.tick_timestamp_ns": [10_000_000] * 6,
        "viz_meta.right.gripper.valid": [1, 1, 1, 0, 1, 1],
        "viz_meta.right.gripper.timestamp_ns": [8_500_000] * 6,
        "viz.right.gripper": [[0.], [0.], [0.], [float("nan")], [.04], [.06]],
    }), root / "data-2.parquet")
    return root


def test_export_uses_episode_identity_and_keeps_label_origins(dataset, tmp_path, report):
    out = tmp_path / "evidence"
    assert main(["inspect", "dfc/test#1", "--datasets", str(tmp_path), "--out", str(out),
                 "--runtime-dir", str(tmp_path / "runtime"),
                 "--frame", "1", "--radius-s", "0.1", "--no-images"]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["episode"] == {
        "dataset_path": str(dataset), "repo_id": "dfc/test", "episode_index": 1,
    }
    assert manifest["launch_id"] == LAUNCH
    assert manifest["skill_report"]["source_sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    exported = json.loads((out / "skill_report.json").read_text())
    assert exported["decisions"] == [{"run_id": LAUNCH, "selected": "retry", "t_ns": 1234}]
    assert not list(out.rglob("*.jpg"))
    assert manifest["metadata"]["policy"]["server"]["skill"]["arguments"] == {"n": 2}
    assert manifest["outcome"] == {
        "success": True, "source": "operator", "policy_reported_success": False,
    }
    assert not manifest["gaps"]
    data = (out / "signals.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["signals_sha256"]
    samples = [json.loads(row) for row in data.splitlines()]
    assert [s["viz.right.gripper"] for s in samples] == [[None], [.04], [.06]]
    assert [s["age_ms"]["right.gripper"] for s in samples] == [None, 1.5, 1.5]
    with pytest.raises(ValueError, match="nonempty"):
        inspect_episode(f"{dataset}#1", out)


def test_old_episode_with_missing_camera_keeps_ambiguous_label(dataset, tmp_path):
    out = tmp_path / "evidence"
    manifest = inspect_episode(f"{dataset}#0", out, radius_s=0)
    assert manifest["launch_id"] is None
    assert manifest["outcome"]["source"] == "unknown"
    assert manifest["outcome"]["policy_reported_success"] is False
    assert any("run_id" in gap for gap in manifest["gaps"])
    assert any(CAMERA in gap for gap in manifest["gaps"])
    assert json.loads((out / "signals.jsonl").read_text())["frame_index"] == 2


@pytest.fixture
def continuous_report(dataset, report):
    sidecar = dataset / "meta/dfc.json"
    meta = json.loads(sidecar.read_text())
    skill = meta["episodes"]["1"]["policy"]["server"]["skill"]
    skill.update(agent_mode="continuous", profile="table", name=None)
    sidecar.write_text(json.dumps(meta))
    record = json.loads(report.read_text())
    record.update(agent_mode="continuous", profile="table", skill=None, attempt_count=2,
                  attempts=[{"skill": "inspect", "outcome": "returned"},
                            {"skill": "take", "outcome": "replaced"}])
    report.write_text(json.dumps(record))
    return report


def test_continuous_inspect_matches_profile_and_preserves_attempts(dataset, tmp_path, continuous_report):
    out = tmp_path / "evidence"
    result = inspect_episode(f"{dataset}#1", out, images=False, runtime_dir=tmp_path / "runtime")
    joined = result["skill_report"]
    assert not result["gaps"] and joined["attempt_count"] == 2
    assert joined["matched"] == {"agent_mode": "continuous", "profile": "table",
                                 "launch_id": LAUNCH, "commit": "b", "run_id": "same"}
    exported = json.loads((out / "skill_report.json").read_text())
    assert exported["skill"] is None
    assert exported["attempts"] == json.loads(continuous_report.read_text())["attempts"]
    assert "images" not in exported["decisions"][0]


@pytest.mark.parametrize("field", ["profile", "commit", "run_id", "launch_id", "agent_mode",
                                   "attempt_count", "skill"])
def test_continuous_inspect_never_joins_mismatched_report(dataset, tmp_path, continuous_report, field):
    record = json.loads(continuous_report.read_text())
    record[field] = "other"
    continuous_report.write_text(json.dumps(record))
    out = tmp_path / "evidence"
    result = inspect_episode(f"{dataset}#1", out, images=False, runtime_dir=tmp_path / "runtime")
    assert result["skill_report"] is None
    assert any("mismatch" in gap for gap in result["gaps"])
    assert not (out / "skill_report.json").exists()


def test_camera_uses_recorded_file_and_episode_offset(dataset, tmp_path, report):
    av = pytest.importorskip("av")
    image = pytest.importorskip("PIL.Image")
    with av.open(str(dataset / "video-3.mp4"), "w") as output:
        stream = output.add_stream("mpeg4", rate=10)
        stream.width = stream.height = 64
        for level in [0, 0, 0, 220, 220, 220]:
            data = np.full((64, 64, 3), level, np.uint8)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(data, format="rgb24")))
        output.mux(stream.encode())
    out = tmp_path / "evidence"
    manifest = inspect_episode(f"{dataset}#1", out, frame=1, runtime_dir=tmp_path / "runtime")
    assert not manifest["gaps"]
    files = manifest["camera_frames"][CAMERA]
    assert set(files) == {0, 1, 2}
    for name in files.values():
        with image.open(out / name) as rgb:
            assert np.asarray(rgb).mean() > 200
    assert manifest["skill_report"]["decision_count"] == 1
    decision = json.loads((out / "skill_report.json").read_text())["decisions"][0]
    jpeg = out / decision["image_files"]["../wrist"]
    assert jpeg.parent == out and jpeg.read_bytes() == IMAGE


@pytest.mark.parametrize("field", ["commit", "launch_id", "skill", "run_id", "decisions"])
def test_mismatched_report_is_never_joined(dataset, tmp_path, report, field):
    record = json.loads(report.read_text())
    if field == "decisions":
        record["decisions"][0]["run_id"] = "another launch"
    else:
        record[field] = "wrong"
    report.write_text(json.dumps(record))
    out = tmp_path / "evidence"
    result = inspect_episode(f"{dataset}#1", out, runtime_dir=tmp_path / "runtime")
    assert result["skill_report"] is None
    assert any("mismatch" in gap for gap in result["gaps"])
    assert not (out / "skill_report.json").exists()
    assert not list(out.glob("decision-*.jpg"))


@pytest.mark.parametrize("condition", ["missing", "link", "bad_id"])
def test_never_falls_back_to_run_id_or_follows_report_links(dataset, tmp_path, report, condition):
    old_path = tmp_path / "runtime/skill_runs/same/report.json"
    old_path.parent.mkdir()
    report.rename(old_path)
    if condition == "link":
        report.symlink_to(old_path)
    if condition == "bad_id":
        sidecar = dataset / "meta/dfc.json"
        sidecar.write_text(sidecar.read_text().replace(LAUNCH, "../skill_runs/same"))
    result = inspect_episode(f"{dataset}#1", tmp_path / "out", images=False,
                             runtime_dir=tmp_path / "runtime")
    assert result["skill_report"] is None and result["gaps"]
    assert not (tmp_path / "out/skill_report.json").exists()


def test_refuses_invalid_window_and_dataset_writes(dataset, tmp_path):
    with pytest.raises(ValueError, match="expected one episode"):
        inspect_episode(f"{dataset}#2", tmp_path / "out")
    with pytest.raises(ValueError, match="frame must be"):
        inspect_episode(f"{dataset}#1", tmp_path / "out", frame=3)
    with pytest.raises(ValueError, match="outside the dataset"):
        inspect_episode(f"{dataset}#1", dataset / "out")
    assert not (dataset / "out").exists()
