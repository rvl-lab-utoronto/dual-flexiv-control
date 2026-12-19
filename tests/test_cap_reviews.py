"""Agent Manager shows trusted local review results, keeping project source private."""
import json

from dual_flexiv_control.dashboard.cap_reviews import _history


def _job(tmp_path, status, **extras):
    launch = "a" * 32
    folder = tmp_path / "agent" / "reflections" / launch
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps(
        dict(status=status, updated_at=30, launch_id=launch, **extras)))
    (folder / "evidence.json").write_text(json.dumps({
        "report": {"profile": "example", "launch_id": launch},
        "telemetry": {"episode_index": 11}, "task_outcome": "failure"}))
    (folder / "summary.json").write_text(json.dumps({"launch_id": launch, "summary": "Statistics only"}))
    return folder


def test_local_summary_is_distinct_from_a_successful_review(tmp_path):
    folder = _job(tmp_path, "local")
    choices, html = _history(tmp_path, "latest")
    assert folder.name in choices and "Local summary only" in html and "Statistics only" in html
    assert "Episode 11" in html and "Failure" in html and "Lessons saved" not in html
    _job(tmp_path, "reviewing", reviewer="codex")
    assert "Local Codex · reviewing" in _history(tmp_path, folder.name)[1]


def test_show_only_committed_revisions_and_escape_evidence(tmp_path):
    folder = _job(tmp_path, "failed", reviewer="codex")
    (folder / "review.json").write_text(json.dumps({
        "review": {"summary": "A <script> failed.", "notes": [
            {"key": "timing", "text": "<img>", "evidence": ["call:2", "attempt:1"]}]},
        "changes": {"skill": {"revision": 5, "name": "pick", "source": "private", "summary": "Improve timing"}},
        "requests": [{"tools": ["read_stream"]}]}))
    assert "pick r6" not in _history(tmp_path, "latest")[1]
    _job(tmp_path, "completed", reviewer="codex")
    _, html = _history(tmp_path, "latest")
    assert "Assessment" not in html and "A &lt;script&gt; failed." not in html
    assert "Recorded facts" not in html and "Statistics only" not in html
    assert "pick r6" in html and "Improve timing" in html and "private" not in html
    assert "call:2" in html and "&lt;img&gt;" in html and "<script>" not in html
    assert "1 stream read ·" in html and "separate account" in html


def test_unmatched_and_linked_reviews_ignored(tmp_path):
    folder = _job(tmp_path, "local")
    (folder.parent / ("b" * 32)).symlink_to(folder)
    (folder / "status.json").write_text(json.dumps({"launch_id": "b" * 32, "updated_at": 50}))
    assert not _history(tmp_path, "latest")[1]


def test_live_summary_message_and_tool_trace_stay_scoped(tmp_path):
    folder = _job(tmp_path, "reviewing", reviewer="codex")
    (folder / "evidence.json").write_text(json.dumps({"report": {"instruction": "Move <tower> to center."}}))
    events = [{"kind": "summary", "text": "Compare <frames>."},
              {"kind": "tool", "request": {"tools": ["frame"], "index": "40", "source": "private"}},
              {"kind": "message", "text": "Image unclear."},
              {"kind": "tool", "request": {"tools": ["finish_review"], "ok": False,
                                           "reason": "Check <offset_mm>", "summary": "private"}},
              {"kind": "raw_reasoning", "text": "private"},
              {"kind": "summary", "launch_id": "other", "text": "private"}]
    path = folder / "trace.jsonl"
    path.write_text("".join(json.dumps({"launch_id": folder.name, **entry}) + "\n" for entry in events)
                    + '{"kind":"summary","text":"private"')
    _, html = _history(tmp_path, "latest")
    assert "Review timeline · Live" in html and "Reasoning summary" in html
    assert html.count("View full summary") == 1
    assert '<div class="cap-reason-text">Compare &lt;frames&gt;.</div>' in html
    assert "Task at launch" in html and "Move &lt;tower&gt; to center." in html
    assert html.index("Compare &lt;frames&gt;") < html.index("index 40") < html.index("Image unclear")
    assert "private" not in html
    assert "Check &lt;offset_mm&gt;" in html and "Failed" in html
    _job(tmp_path, "failed", reviewer="codex")
    assert "Image unclear" in _history(tmp_path, "latest")[1]
    path.unlink()
    path.symlink_to(folder / "summary.json")
    assert "Review timeline" not in _history(tmp_path, "latest")[1]


def test_grades_show_only_on_completed_reviews_with_escaped_evidence(tmp_path):
    folder = _job(tmp_path, "reviewing", reviewer="codex")
    (folder / "review.json").write_text(json.dumps({"grades": {
        "precision": {"score": 5, "detail": "3 mm", "evidence": "Three <blocks>."},
        "efficiency": {"score": 0, "detail": "Incomplete", "evidence": "Only one hand."},
        "smoothness": {"score": None, "evidence": "Missing velocity."}}}))
    assert "Rollout grades" not in _history(tmp_path, "latest")[1]
    _job(tmp_path, "completed", reviewer="codex")
    html = _history(tmp_path, "latest")[1]
    assert "Precision · 5/5 · 3 mm" in html and "Three &lt;blocks&gt;" in html
    assert "Efficiency · 0/5 · Incomplete" in html and "Smoothness · Unknown" in html


def test_prompt_defined_grade_names_scales_and_order(tmp_path):
    folder = _job(tmp_path, "completed", reviewer="codex")
    (folder / "review.json").write_text(json.dumps({"grades": {
        "robustness": {"score": 8.5, "out_of": 10, "evidence": "Recovered."},
        "assembly_quality": {"score": 1, "out_of": 1, "evidence": "Complete."},
    }}))
    html = _history(tmp_path, "latest")[1]
    assert html.index("Robustness · 8.5/10") < html.index("Assembly Quality · 1/1")
    assert "Generality" not in html


def test_grades_preserve_the_reviewers_order(tmp_path):
    folder = _job(tmp_path, "completed", reviewer="codex")
    (folder / "review.json").write_text(json.dumps({"grades": {
        "correctness": {"score": 5, "detail": "3 mm", "evidence": "Verified after release."},
        "generality": {"score": 3, "evidence": "Replans from <detections>.",
                       "recommendation": "Test <swapped> layouts."},
        "efficiency": {"score": 4, "detail": "96 s", "evidence": "Both hands helped."},
        "smoothness": {"score": None, "evidence": "Missing velocity."}}}))
    html = _history(tmp_path, "latest")[1]
    labels = ("Correctness · 5/5 · 3 mm", "Generality · 3/5", "Efficiency · 4/5 · 96 s",
              "Smoothness · Unknown")
    positions = [html.index(label) for label in labels]
    assert positions == sorted(positions)
    assert positions[1] < html.index("Recommendation") < html.index("Test &lt;swapped&gt;") < positions[2]
    assert "Lessons saved" not in html and "Revisions published" not in html
    assert "Replans from &lt;detections&gt;." in html and "Precision" not in html


def test_follow_up_only_fills_missing_advice_for_the_same_review(tmp_path):
    folder = _job(tmp_path, "completed", reviewer="codex")
    grades = {key: {"score": 3, "evidence": "Measured."}
              for key in ("correctness", "generality", "efficiency", "smoothness")}
    grades["generality"]["recommendation"] = "Original advice"
    (folder / "review.json").write_text(json.dumps({"grades": grades}))
    extra = folder / "recommendations.json"
    advice = {"correctness": "Check <ends>.", "generality": "Ignored", "smoothness": 1}
    for content in ("{", json.dumps({"launch_id": "b" * 32, "recommendations": advice})):
        extra.write_text(content)
        html = _history(tmp_path, folder.name)[1]
        assert "Original advice" in html and "follow-up" not in html
    extra.write_text(json.dumps({"launch_id": folder.name, "recommendations": advice}))
    html = _history(tmp_path, folder.name)[1]
    assert html.count("Recommendation (follow-up)") == 1
    assert html.index("Correctness") < html.index("Check &lt;ends&gt;.") < html.index("Generality")
    assert "Original advice" in html and "Ignored" not in html


def test_review_leads_with_plain_observations_and_preserves_the_record(tmp_path):
    folder = _job(tmp_path, "completed", reviewer="codex")
    grades = {key: {"score": 4, "evidence": "Frame 42 <original>"}
              for key in ("correctness", "generality", "efficiency", "smoothness")}
    grades["smoothness"].update(evidence="Both hands moved together.", recommendation="Keep the same rhythm.")
    (folder / "review.json").write_text(json.dumps({"grades": grades}))
    (folder / "recommendations.json").write_text(json.dumps({
        "launch_id": folder.name,
        "observations": {"correctness": "One <block> stuck out.", "smoothness": "Ignore this."},
        "recommendations": {"correctness": "Aim for even ends."}}))
    html = _history(tmp_path, "latest")[1]
    main, details = html.split('<details class="cap-review-details">')
    assert "One &lt;block&gt; stuck out." in main and "Aim for even ends." in main
    assert "Both hands moved together." in main and "Ignore this" not in html
    assert "Original evidence" in details and "Frame 42 &lt;original&gt;" in details
    assert "<summary>Review details</summary>" in details and html.endswith("</details>")
