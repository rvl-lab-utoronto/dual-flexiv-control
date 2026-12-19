"""Prompt-defined grading. The task name adds nothing to the evidence."""

import json
from unittest.mock import Mock

import pytest

from dfc_skill_server import reflection_codex, reflection_worker
from dfc_skill_server.designs import DesignStore
from test_reflection_worker import LAUNCH, recorded_run, write  # noqa: F401


@pytest.mark.parametrize("task", ["jenga_layer_bimanual", "jenga_tower_bimanual", "replug"])
def test_codex_graded_finish_and_worker_persistence(run, monkeypatch, task):
    run.live, run.codex = False, True
    scope = {**run.report["memory_scope"], "task": task, "sides": ["left", "right"]}
    run.report.update(task=task, memory_scope=scope, seconds=120)
    run.report["decisions"][0]["context"] = {
        "task": "Build", "task_arguments": {"layers": 3, "target_xy_mm": [-11, 529]}}
    write(run.folder / "report.json", run.report)
    streams = Mock()
    streams.frame.return_value = b"jpeg"
    monkeypatch.setattr("dfc_skill_server.reflection_streams.EpisodeStreams", Mock(return_value=streams))

    path = run.runtime / "agent" / "reviewer_prompt.txt"
    path.write_text("Grade efficiency by wasted movements and robustness by intervention count.")
    path.chmod(0o600)
    grades = {"efficiency": {"score": 9, "out_of": 10, "evidence": "Only one repeat."},
              "robustness": {"score": None, "out_of": 5, "evidence": "Insufficient evidence.",
                             "recommendation": "Check recovery."}}

    def scripted_review(provider, prompt, server, **kwargs):
        assert prompt.startswith(path.read_text() + "\n\n" + reflection_codex._PROMPT + reflection_codex.API_GUIDANCE)
        assert '"target_xy_mm": [-11, 529]' in prompt
        assert "Dashboard grading policy." not in prompt and "completion_s" not in prompt
        assert "layer_reference" not in prompt and "top_face_target_px" not in prompt
        workspace = scripted_review.workspace
        finish = next(t for t in kwargs["review_tools"] if t["name"] == "finish_review")
        assert set(finish["inputSchema"]["properties"]) == {"summary", "grades"}
        workspace.call("read_exchange", call_id="1")
        workspace.call("read_attempt", attempt="1")
        workspace.call("frame", camera="static_left", index="1")
        with pytest.raises(ValueError, match="JSON object"):
            workspace.call("finish_review", summary="Invalid", grades="private")
        assert workspace.result is None
        args = {"summary": "Reviewed.", "grades": json.dumps(grades)}
        result = reflection_codex.code_mcp._call(workspace, {"name": "finish_review", "arguments": args})
        assert json.loads(result)["submitted"] and "changes" not in workspace.result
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
    assert "private" not in trace and "JSON object" in trace
    saved = json.loads((run.job / "review.json").read_text())
    assert saved["grades"] == grades
    store = DesignStore(run.runtime / "agent/designs", scope, set())
    full = next(n["text"] for n in store.memories() if n["key"] == "system.last_review")
    assert "efficiency 9/10, robustness unknown)" in full and "[priority" not in full
    assert "Check recovery." in full
    indexed, = store.experiments(axis="efficiency", score=9)["experiments"]
    assert indexed["scores"] == {"efficiency": 9, "robustness": None}
    assert store.experiments(launch_id=LAUNCH)["experiment"]["review"] == full
