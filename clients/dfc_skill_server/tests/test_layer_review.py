"""Offline single-layer grading from synthetic launch, motion and review data."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from dfc_agent import layer_review as layer
from dfc_agent.reflection import REVIEWER_PROMPT, validate_review
from dfc_skill_server import layer_evidence, reflection_codex, reflection_worker
from dfc_skill_server.designs import DesignStore
from test_reflection_worker import LAUNCH, recorded_run, write  # noqa: F401

OBS = dict(hands="both", offset_mm="8", completion_s="97", smoothness="4",
           recommendation_axis="correctness",
           recommendation="The layer was aligned but off target. The next experiment should keep the "
                          "group centered even when the blocks start farther to one side.",
           correctness="4", correctness_evidence="The blocks lined up, but the layer was slightly off center.",
           generality="3", generality_evidence="The first pick adapts, but the second assumes a fixed spot. "
                                             "If the second block starts farther left, the hand could miss it.",
           efficiency_evidence="Both hands helped finish the layer in just over a minute and a half.",
           smoothness_evidence="The right hand paused once during a reach.")
EVIDENCE = {"report": {"task": layer.TASK, "seconds": 420}, "telemetry": {},
            "call_ids": [], "attempt_count": 0, "memories": []}


def scores(**observations):
    review = {**OBS, **observations, "summary": "Layer review"}
    return [v["score"] for v in validate_review(review, EVIDENCE).values()]


def test_metrics_separate_quality_transfer_time_and_motion_from_label():
    assert scores(correctness="5", offset_mm="5", completion_s="60",
                  recommendation_axis="generality") == [5, 3, 5, 4]
    assert scores(offset_mm="5.1", completion_s="60.1") == [4, 3, 4, 4]
    assert scores(generality="1", completion_s="400", smoothness="1") == [4, 1, 1, 1]
    assert scores(correctness="2", offset_mm="incomplete", completion_s="incomplete") == [2, 3, 0, 4]
    assert scores(correctness="3", hands="right", completion_s="unknown") == [3, 3, 0, 4]
    assert scores(correctness="3", offset_mm="0", completion_s="incomplete") == [3, 3, 0, 4]
    assert scores(completion_s="unknown") == [4, 3, None, 4]
    assert scores(hands="unknown", offset_mm="unknown", completion_s="unknown",
                  correctness="unknown", generality="unknown", smoothness="unknown") == [None] * 4


@pytest.mark.parametrize("bad", [dict(offset_mm="nan"), dict(offset_mm="-1"), dict(hands="left"),
                                 dict(completion_s="infinity"), dict(completion_s="0"),
                                 dict(completion_s="500"), dict(smoothness="6"),
                                 dict(correctness="5"), dict(correctness="3"), dict(correctness="unknown"),
                                 dict(offset_mm="10.1"), dict(offset_mm="unknown"),
                                 dict(correctness="6"), dict(generality="-1"), dict(generality="3.5"),
                                 dict(offset_mm="incomplete"), dict(completion_s="incomplete"),
                                 dict(correctness_evidence=" "), dict(generality_evidence=""),
                                 dict(smoothness_evidence=0)])
def test_invalid_or_unsupported_grades_rejected(bad):
    with pytest.raises(ValueError):
        scores(**bad)


def test_grade_limits_are_utf8_bytes_and_report_all_oversized_fields_without_text():
    assert scores(correctness_evidence="界" * 200) == [4, 3, 4, 4]
    with pytest.raises(layer.ReviewInputError) as error:
        scores(correctness_evidence="界" * 201, smoothness_evidence="x" * 601)
    assert "correctness_evidence uses 603 UTF-8 bytes" in str(error.value)
    assert "smoothness_evidence uses 601 UTF-8 bytes" in str(error.value)
    assert "界" not in str(error.value)


def test_priority_requires_bounded_advice():
    for value in (None, "  ", "界" * 201):
        with pytest.raises(layer.ReviewInputError, match="recommendation"):
            scores(recommendation=value)


@pytest.mark.parametrize("axis,overrides", [
    ("correctness", {"generality": "0"}),
    ("generality", {"correctness": "5", "offset_mm": "2", "generality": "unknown"}),
    ("generality", {"correctness": "5", "offset_mm": "2", "smoothness": "0"}),
    ("efficiency", {"correctness": "5", "offset_mm": "2", "generality": "5", "completion_s": "60.1"}),
    ("efficiency", {"correctness": "5", "offset_mm": "2", "generality": "5", "completion_s": "unknown"}),
    ("smoothness", {"correctness": "5", "offset_mm": "2", "generality": "5", "completion_s": "60"}),
    ("none", {"correctness": "5", "offset_mm": "2", "generality": "5", "completion_s": "60", "smoothness": "5"}),
])
def test_advice_follows_priority_in_grades_and_next_episode(axis, overrides):
    review = dict(OBS, summary="One layer.", **overrides, recommendation_axis=axis,
                  recommendation="" if axis == "none" else f"Focus on {axis}.")
    grades = validate_review(review, EVIDENCE)
    expected = [] if axis == "none" else [axis]
    assert [k for k, row in grades.items() if "recommendation" in row] == expected
    text = reflection_worker._review_text(review, grades, EVIDENCE, codex=True)
    assert layer.planning_priority(text) == ("maintain" if axis == "none" else axis)
    assert text.count("Recommendation —") == len(expected)
    assert all(row["evidence"] in text for row in grades.values())
    with pytest.raises(layer.ReviewInputError, match="recommendation_axis"):
        validate_review(dict(review, recommendation_axis="generality" if axis == "correctness" else "correctness",
                             recommendation="Wrong target."), EVIDENCE)
    if axis == "none":
        with pytest.raises(layer.ReviewInputError, match="empty recommendation"):
            validate_review(dict(review, recommendation="Keep improving."), EVIDENCE)


def test_valid_graded_review_passes_on_first_submission(run):
    data = {"evidence": EVIDENCE, "attempts": [],
            "transcript": run.runtime / "agent" / "transcripts" / f"{LAUNCH}.sqlite3"}
    workspace = reflection_codex.ReviewWorkspace(data, run.store, None, None)
    workspace.call("read_exchange", call_id="1")
    events = []
    workspace.on_tool = events.append
    args = {**OBS, "summary": "One layer."}
    result = reflection_codex.code_mcp._call(workspace, {"name": "finish_review", "arguments": args})
    assert json.loads(result)["submitted"] and "changes" not in workspace.result
    assert events == [{"tools": ["finish_review"], "ok": True}]


def test_static_reference_uses_top_of_first_layer_and_projected_mount_origin(monkeypatch):
    from dual_flexiv_control.tools import rig_model

    monkeypatch.setattr(rig_model, "base_in_mount", lambda side: np.eye(4))
    pose = np.eye(4)
    pose[:3, 3] = [.3, .7, .92]
    p = {"side": "right", "table": {"pose": pose.tolist(), "size": [1.6, 1., .1]},
         "block_size_m": [.15, .05, .03], "left_camera": "static_left", "image_size": [1280, 720],
         "T_base_camera": np.eye(4).tolist(), "K": [[500., 0, 640], [0, 500., 360], [0, 0, 1]]}
    reference = layer_evidence.target_reference(p, [-10, 500])
    assert reference["top_face_target_px"] == [635, 610]
    assert reference["plus_50mm_x_px"] == [660, 610]
    assert reference["plus_50mm_y_px"] == [635, 635]


def test_only_sustained_internal_pauses_count_and_gaps_are_unknown():
    bins = np.arange(40)
    velocities = np.zeros((40, 6))
    velocities[6:10, 0] = .1
    velocities[15:20, 4] = .2  # rotation is motion
    velocities[24:26, 0] = -.1  # four idle windows are too short
    summary = layer_evidence.motion_summary([(bins[:12], velocities[:12]), (bins[12:], velocities[12:])])
    assert summary["internal_pauses_ge_0_5s"] == 1 and summary["paused_s"] == .5
    assert summary["active_s"] == 1.1 and summary["p95_linear_velocity_change_m_s_per_100ms"] > 0
    gap = layer_evidence.motion_summary([(bins[:10], velocities[:10]), (bins[15:], velocities[15:])])
    assert gap["missing_windows"] == 5 and gap["internal_pauses_ge_0_5s"] == 0


def test_codex_graded_finish_and_worker_persistence(run, monkeypatch):
    run.live, run.codex = False, True
    scope = {**run.report["memory_scope"], "task": layer.TASK, "sides": ["left", "right"]}
    run.report.update(task=layer.TASK, memory_scope=scope, seconds=120)
    run.report["decisions"][0]["context"] = {
        "task": "One layer", "task_arguments": {"layers": 1, "target_xy_mm": [-11, 529]}}
    write(run.folder / "report.json", run.report)
    streams = Mock()
    streams.frame.return_value = b"jpeg"
    monkeypatch.setattr("dfc_skill_server.reflection_streams.EpisodeStreams", Mock(return_value=streams))

    def scripted_review(provider, prompt, server, **kwargs):
        assert layer.RUBRIC in prompt and '"target_xy_mm": [-11, 529]' in prompt
        assert REVIEWER_PROMPT in prompt and "Reference call," not in prompt
        assert "Could not verify the launch calibration" in prompt
        workspace = scripted_review.workspace
        finish = next(t for t in kwargs["review_tools"] if t["name"] == "finish_review")
        assert set(finish["inputSchema"]["required"]) == {"summary", *layer.FIELDS}
        assert "600 UTF-8 bytes" in prompt and "600 UTF-8 bytes" in finish["description"]
        props = finish["inputSchema"]["properties"]
        assert props["summary"]["maxLength"] == 6000
        assert "Leave the method open" in props["recommendation"]["description"]
        assert props["recommendation"]["maxLength"] == 600
        assert props["recommendation_axis"]["enum"] == [*layer.PRIORITY, "none"]
        for axis in ("correctness", "generality", "efficiency", "smoothness"):
            assert "one or two short sentences" in props[f"{axis}_evidence"]["description"]
            assert f"{axis}_recommendation" not in props
            assert props[f"{axis}_evidence"]["maxLength"] == 600
            assert "600 UTF-8 bytes" in props[f"{axis}_evidence"]["description"]
        assert "counterexample" in prompt and "fixed task target" in prompt
        assert "concrete layout change" in props["generality_evidence"]["description"]
        assert "whole class" in prompt and "priority order" in prompt
        assert "hands" not in reflection_codex._TOOLS[-1]["inputSchema"]["properties"]
        workspace.call("read_exchange", call_id="1")
        workspace.call("read_attempt", attempt="1")
        workspace.call("frame", camera="static_left", index="1")
        assert "save_lesson" not in {tool["name"] for tool in workspace.tools}
        with pytest.raises(ValueError):
            workspace.call("finish_review", summary="Missing grades")
        with pytest.raises(ValueError, match="generality_evidence uses"):
            workspace.call("finish_review", summary="One layer.", **dict(OBS, generality_evidence="private" * 100))
        with pytest.raises(ValueError, match="number without units"):
            workspace.call("finish_review", summary="One layer.", **dict(OBS, completion_s="private"))
        assert workspace.result is None
        workspace.call("finish_review", summary="One layer.", **OBS)
        assert "changes" not in workspace.result
        return {"usage": {}}

    from contextlib import contextmanager

    @contextmanager
    def server(workspace):
        scripted_review.workspace = workspace
        yield []

    monkeypatch.setattr(reflection_codex.code_agents, "drive", scripted_review)
    monkeypatch.setattr(reflection_codex.code_mcp, "server", server)
    result = reflection_worker.process(run, LAUNCH)
    assert result["status"] == "completed", result
    trace = (run.job / "trace.jsonl").read_text()
    assert "private" not in trace and "generality_evidence uses 700 UTF-8 bytes" in trace
    assert "number without units" in trace
    saved = json.loads((run.job / "review.json").read_text())
    assert saved["grades"]["correctness"] == {
        "score": 4, "detail": "8 mm", "evidence": OBS["correctness_evidence"],
        "recommendation": OBS["recommendation"]}
    assert saved["grades"]["generality"]["score"] == 3
    assert saved["grades"]["efficiency"]["detail"] == "97 s"
    assert saved["grades"]["smoothness"]["score"] == 4
    store = DesignStore(run.runtime / "agent/designs", scope, set())
    full = next(n["text"] for n in store.memories() if n["key"] == "system.last_review")
    assert "correctness 4/5, generality 3/5, efficiency 4/5, smoothness 4/5" in full
    assert all(row["evidence"] in full for row in saved["grades"].values())
    assert "8 mm" in full and "97 s" in full and "hands — both" in full
    assert [k for k, row in saved["grades"].items() if "recommendation" in row] == ["correctness"]
    assert full.count("Recommendation —") == 1 and OBS["recommendation"] in full
    indexed = store.experiments(launch_id=LAUNCH)["experiment"]
    assert indexed["review"] == full
    assert indexed["scores"] == {"correctness": 4, "generality": 3, "efficiency": 4, "smoothness": 4}
    assert "notes" not in saved["review"] and "Lesson " not in full
