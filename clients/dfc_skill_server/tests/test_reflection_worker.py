"""Completed episode -> private evidence -> isolated reviewer -> scoped feedback, with no live client."""

import hashlib
import io
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import time
from unittest.mock import Mock

import pytest

from dfc_agent.transcript import Transcript
from dfc_skill_server.designs import DesignStore
from dfc_skill_server import reflection_worker as worker

LAUNCH = "a" * 32
SCOPE = {"rig": "rig", "profile": "reset", "task": "blocks", "sides": ["right"], "cameras": []}
RESULT = {"review": {"summary": "Only one attempt ran."},
          "requests": [{"tools": ["finish_review"]}]}


def test_design_consultation_is_isolated_from_grading(monkeypatch, tmp_path, capsys):
    from dual_flexiv_control.real2sim.sysid import codex

    run = Mock(return_value={"advice": "Consider an offset starting position."})
    monkeypatch.setattr(codex, "propose", run)
    context = {"task": "Place three blocks.", "question": "What assumption is fragile?"}
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO(json.dumps(context)))
    args = ["--runtime", str(tmp_path), "--design", "30"]
    with pytest.raises(SystemExit):
        worker.main(args)
    run.assert_not_called()
    assert worker.main([*args, "--codex"]) == 0
    assert json.loads(capsys.readouterr().out) == run.return_value
    run.assert_called_once()
    assert run.call_args.args[0] == context
    assert run.call_args.args[1]["required"] == ["advice"]
    assert run.call_args.kwargs["timeout_s"] == 30
    assert "independent design reviewer" in run.call_args.kwargs["instruction"]
    assert not list(tmp_path.iterdir())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture(name="run")
def recorded_run(tmp_path):
    runtime = tmp_path / "runtime"
    agent = runtime / "agent"
    agent.mkdir(parents=True, mode=0o700)
    prompt = agent / "reviewer_prompt.txt"
    prompt.write_text("Dashboard grading policy.")
    prompt.chmod(0o600)
    folder = runtime / "skill_runs" / LAUNCH
    folder.mkdir(parents=True)
    source = b"def run(robot): pass"
    (folder / "transfer-r1.source.py").write_bytes(source)
    report = {"agent_mode": "continuous", "agent_model": "anthropic:claude-opus-5-5",
              "launch_id": LAUNCH, "run_id": "session", "task": "blocks", "profile": "reset",
              "memory_scope": SCOPE, "dry_run": False, "t": time.time(), "started": time.time() - 60,
              "decisions": [{"tools": ["remember"]}],
              "attempts": [{"skill": "transfer", "source_file": "transfer-r1.source.py",
                            "program_sha256": hashlib.sha256(source).hexdigest(),
                            "results": {"status": "slip"}, "outcome": "returned"}]}
    write(folder / "report.json", report)
    log = Transcript(agent / "agent.sock")
    log.begin(LAUNCH, "one")
    request = {"messages": [{"role": "user", "content": [{"type": "text", "text": "stack the blocks"}]}],
               "tools": [{"name": "inspect", "description": "Use robot.planning.bimanual_path",
                          "input_schema": {"description": "hidden schema"}}]}
    log.request(SimpleNamespace(method="POST", url=SimpleNamespace(path="/v1/messages"),
                                content=json.dumps(request).encode()))
    reply = {"content": [{"type": "tool_use", "input": {"choice": "transfer"}, "id": "t1", "name": "choose"}],
             "stop_reason": "tool_use"}
    log.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(reply).encode()))
    log.result({"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "ack"}]})
    datasets = tmp_path / "datasets"
    metadata = datasets / "dfc" / "blocks" / "meta" / "dfc.json"
    write(metadata, {"episodes": {"3": {"policy": {"server": {"skill": {"launch_id": LAUNCH,
                                                                          "profile": "reset"}}}}}})
    return SimpleNamespace(runtime=runtime, datasets=datasets, python=Path("test-python"),
                           live=True, skills_dir=tmp_path, metadata=metadata, report=report, folder=folder,
                           job=agent / "reflections" / LAUNCH,
                           store=DesignStore(agent / "designs", SCOPE, set()))


@pytest.mark.parametrize("spec", [
    "anthropic:claude-opus-5-5", "openai:gpt-6-astra", "openai:gpt-6.2-astra", "openai:gpt-6.3-astra",
])
def test_preview_then_one_paid_review_even_after_reopen(run, spec):
    write(run.folder / "report.json", {**run.report, "agent_model": spec})
    provider = Mock(return_value=RESULT)
    run.live = False
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "preview"
    assert not provider.called and not run.store.memories()
    run.live = True
    result = worker.process(run, LAUNCH, invoke=provider)
    assert result["status"] == "completed" and result["keys"] == []
    data = provider.call_args.args[0]
    assert data["reviewer_prompt"] == "Dashboard grading policy." and "reviewer_prompt" not in data["evidence"]
    assert "memories" not in data["evidence"]
    assert data["agent_model"] == spec
    assert data["evidence"]["transcript"]["calls"] == 1
    assert data["evidence"]["acting_tools"] == {"inspect": "Use robot.planning.bimanual_path"}
    assert data["api_reference"] == {}
    assert data["attempts"][0]["source"].startswith("def run")
    assert data["evidence"]["telemetry"]["episode_index"] == 3
    assert "error" in data["evidence"]["telemetry"]  # missing full-rate sidecar is explicit
    assert run.store.memories()[0]["launch_id"] == LAUNCH
    assert json.loads((run.job / "review.json").read_text()) == RESULT
    assert worker.process(run, LAUNCH, invoke=provider) == result
    (run.job / "status.json").unlink()
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "completed"
    assert provider.call_count == 1


def test_offline_index_does_not_regrade_or_disclose_the_transcript(run):
    write(run.job / "status.json", {"launch_id": LAUNCH, "status": "completed", "reviewer": "codex"})
    write(run.job / "review.json", {**RESULT, "requests": ["private"]})
    write(run.job / "evidence.json", {"report": {"launch_id": LAUNCH}, "telemetry": {"episode_index": 0},
                                      "attempts": [{"skill": "align", "design_revision": 7, "error": "private"}]})
    assert worker.index_history(run) == {"indexed": 0, "skipped": 1}
    run.store.apply_reflection([], launch_id=LAUNCH, previous=[], started=run.report["started"])
    for _ in range(2):
        assert worker.index_history(run) == {"indexed": 1, "skipped": 0}
    entry, = run.store.experiments()["experiments"]
    assert entry["episode"] == 0 and not {"plan", "strategy"} & entry.keys()
    assert entry["skills"] == [{"name": "align", "revision": 7}] and not run.store.memories()
    detail = run.store.experiments(launch_id=LAUNCH)["experiment"]
    assert "Only one attempt ran." in detail["review"] and "private" not in str(detail)
    assert "plan" not in detail


def test_recap_and_review_state_the_measured_interventions():
    count = {"first_launch": {"call_id": 4, "skill": "layer"}, "skill_edits_before_first_launch": 0,
             "interventions": 3, "relaunches": 2, "resumes": 1, "skill_edits_after_first_launch": 1,
             "agent_calls_after_first_launch": {"choose": 3, "design": 1, "inspect": 6}}
    evidence = {"attempt_count": 3, "transcript": {"calls": 14}, "report": {}, "interventions": count,
                "telemetry": {"episode_index": 4}}
    line = "Interventions — 3 after the first launch (2 relaunches, 1 resume, 1 skill edit)."
    assert line in worker.local_summary(evidence)
    text = worker._review_text({"summary": "Reviewed."}, None, evidence, codex=True)
    assert text.split("\n\n")[1] == line and "[priority" not in text
    evidence["interventions"] = dict(count, first_launch=None)
    assert "Interventions — the agent launched no skill." in worker.local_summary(evidence)
    del evidence["interventions"]  # Evidence saved before the count existed.
    assert "Interventions" not in worker.local_summary(evidence)


def test_reviewer_reads_fresh_private_prompt_without_following_links(run):
    root = run.runtime / "agent"
    agent = root / "system_prompt.txt"
    agent.write_text("acting agent")
    path = root / "reviewer_prompt.txt"
    path.unlink()
    with pytest.raises(ValueError, match="Agent Manager → Reviewer"):
        worker.read_prompt(root, reviewer=True)
    path.symlink_to(agent)
    with pytest.raises(ValueError):
        worker.read_prompt(root, reviewer=True)
    path.unlink()
    path.write_text("first review")
    path.chmod(0o600)
    assert worker.read_prompt(root, reviewer=True) == "first review"
    path.write_text("second review")
    assert worker.read_prompt(root, reviewer=True) == "second review"


def test_missing_dashboard_review_prompt_stops_before_provider_call(run):
    (run.runtime / "agent/reviewer_prompt.txt").unlink()
    invoke = Mock()
    result = worker.process(run, LAUNCH, invoke=invoke)
    assert result["status"] == "failed" and "Agent Manager → Reviewer" in result["reason"]
    invoke.assert_not_called()


def test_cancelled_episode_is_skipped_before_reading_evidence_in_every_mode(run, monkeypatch):
    from dual_flexiv_control.review_status import skip_review

    skip_review(run.runtime, LAUNCH)
    provider = Mock()
    build = Mock(side_effect=AssertionError("must not build evidence"))
    monkeypatch.setattr(worker, "_build", build)
    for mode in ("codex", "live", "local", "preview"):
        run.codex, run.live, run.local = mode == "codex", mode == "live", mode == "local"
        assert worker.process(run, LAUNCH, invoke=provider)["status"] == "skipped"
    assert not build.called and not provider.called and not run.store.memories()
    assert {p.name for p in run.job.iterdir()} == {"status.json", "lock"}
    assert run.metadata.is_file() and (run.folder / "report.json").is_file()


def test_cancel_does_not_race_an_active_reviewer(run):
    import fcntl
    from dual_flexiv_control.review_status import skip_review

    run.job.parent.mkdir(mode=0o700)
    run.job.mkdir(mode=0o700)
    with (run.job / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            skip_review(run.runtime, LAUNCH)
    assert not (run.job / "status.json").exists()


def test_cancel_does_not_overwrite_existing_review(run):
    from dual_flexiv_control.review_status import skip_review

    result = worker.process(run, LAUNCH, invoke=Mock(return_value=RESULT))
    assert result["status"] == "completed"
    with pytest.raises(ValueError, match="already registered"):
        skip_review(run.runtime, LAUNCH)
    assert worker.process(run, LAUNCH) == result


def test_exact_launch_and_wait_for_metadata(run):
    original = run.metadata.read_text()
    run.metadata.write_text(original.replace(LAUNCH, "b" * 32))
    provider = Mock(return_value=RESULT)
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "waiting"
    assert not provider.called
    run.metadata.write_text(original)
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "completed"


@pytest.mark.parametrize("change", [
    {"agent_model": "other"}, {"dry_run": True}, {"decisions": [{"tools": []}]},
    {"decisions": [{"tools": ["remember"]}, {"tools": []}]}, {"agent_mode": "shadow"},
    {"launch_id": "b" * 32},
])
def test_no_sharing_of_ineligible_runs(run, change):
    write(run.folder / "report.json", {**run.report, **change})
    provider = Mock()
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "skipped"
    assert not provider.called


def test_review_in_progress_cannot_double_bill_and_recovers_saved_answer(run):
    def respond(*_):
        assert worker.process(run, LAUNCH)["status"] == "busy"
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        worker.process(run, LAUNCH, invoke=respond)
    assert [n["key"] for n in run.store.memories()] == ["system.last_review"]
    write(run.job / "review.json", RESULT)
    provider = Mock()
    assert worker.process(run, LAUNCH, invoke=provider)["keys"] == []
    assert not provider.called


def test_unknown_billing_state_never_retries(run):
    invoke = Mock(side_effect=KeyboardInterrupt)
    with pytest.raises(KeyboardInterrupt):
        worker.process(run, LAUNCH, invoke=invoke)
    assert worker.process(run, LAUNCH, invoke=invoke)["status"] == "interrupted"
    assert invoke.call_count == 1 and [n["key"] for n in run.store.memories()] == ["system.last_review"]


def test_archived_source_is_bound_to_the_executed_hash(run):
    (run.folder / "transfer-r1.source.py").write_text("different")
    provider = Mock(return_value=RESULT)
    worker.process(run, LAUNCH, invoke=provider)
    assert "source" not in provider.call_args.args[0]["attempts"][0]


def test_local_writes_win_even_when_review_finishes_later(run):
    def respond(*_):
        run.store.remember("transfer", "new evidence", launch_id="new")
        return RESULT

    assert worker.process(run, LAUNCH, invoke=respond)["status"] == "completed"
    assert {n["key"]: n["text"] for n in run.store.memories()}["transfer"] == "new evidence"
    assert run.store.reflection_receipt(LAUNCH) == []


@pytest.mark.parametrize("extra", [
    {"changes": {"skill": {"name": "transfer", "source": "edit", "revision": 1}}},
    {"review": {"summary": "Review", "notes": [{"key": "old", "text": "write"}]}},
])
def test_recovery_rejects_saved_modifications(run, extra):
    run.live, run.codex = False, True
    run.store.save("transfer", source="original")
    run.job.parent.mkdir(mode=0o700)
    run.job.mkdir(mode=0o700)
    write(run.job / "status.json", {"status": "reviewing", "reviewer": "codex",
                                    "scope_sha256": run.store.scope.hex()})
    write(run.job / "review.json", {**RESULT, **extra})
    write(run.job / "evidence.json", {"report": run.report})
    assert worker.process(run, LAUNCH)["status"] == "failed"
    assert run.store.get("transfer")["source"] == "original"
    assert not run.store.memories() and run.store.reflection_receipt(LAUNCH) is None


def test_watcher_boundary_and_partial_tail(run):
    ledger = run.runtime / "skill_runs" / "ledger.jsonl"
    ledger.write_text(json.dumps({**run.report, "t": 1, "launch_id": "d" * 32}) + "\n"
                      + json.dumps(run.report) + '\n{"launch_id":"unfinished')
    assert list(worker.pending(run.runtime, 2)) == [LAUNCH]


def test_local_summary_is_scoped_reserved_and_does_not_consume_paid_review(run):
    run.local, run.live = True, False
    provider = Mock(return_value=RESULT)
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "local"
    note, = run.store.memories()
    assert note["key"] == "system.last_review" and "Episode 3" in note["text"]
    assert "incomplete" in note["text"] and not provider.called
    assert run.store.reflection_receipt(LAUNCH) is None
    run.store.remember_review({"t": 5, "launch_id": "old"}, "out of order")
    assert run.store.memories() == [note]
    run.local, run.live = False, True
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "completed"
    assert provider.call_count == 1


@pytest.mark.parametrize(("value", "outcome"), [(True, "success"), (False, "failure"), (None, "unscored")])
def test_task_outcome_comes_from_matched_episode_only(run, value, outcome):
    data = json.loads(run.metadata.read_text())
    episode = data["episodes"]["3"]
    episode["metrics"] = {"success": value, "success_source": "operator"}
    episode["policy"]["server"]["stream"] = {"rejected_targets": 0}
    write(run.metadata, data)
    attempt = run.report["attempts"][0]
    attempt.update(design_revision=45, success=True, results={"planning_failure": "private details"})
    write(run.folder / "report.json", {**run.report, "end_reason": "stopped", "success": True})
    run.local, run.live = True, False
    assert worker.process(run, LAUNCH)["status"] == "local"
    evidence = json.loads((run.job / "evidence.json").read_text())
    assert evidence["task_outcome"] == outcome
    text = run.store.memories()[0]["text"]
    assert "Episode 3" in text and outcome in text
    assert ("operator" in text) == (value is not None)
    assert "transfer revision 45" in text and "returned" in text and "stopped" in text
    assert "planning failure" in text and "private details" not in text


def test_model_assessment_reaches_next_episode_without_writable_notes(run):
    data = json.loads(run.metadata.read_text())
    data["episodes"]["3"]["metrics"] = {"success": False, "success_source": "operator"}
    write(run.metadata, data)
    result = {"review": {"summary": "Slip observed. " + "界" * 500}, "requests": []}
    assert worker.process(run, LAUNCH, invoke=Mock(return_value=result))["status"] == "completed"
    note, = run.store.memories()
    assert note["key"] == "system.last_review"
    assert all(part in note["text"] for part in ("Episode 3", "failure", "operator", "Slip observed."))
    assert result["review"]["summary"] in note["text"]
    assert len(note["text"].encode()) > 1024
    assert json.loads((run.job / "review.json").read_text()) == result


def test_local_summary_omits_free_form_attempt_output():
    row = {"skill": "private details", "outcome": "interrupted", "result_excerpt": "private details"}
    summary = worker.local_summary({"attempt_count": 1, "attempts": [row], "transcript": {"calls": 1},
                                    "report": {"end_reason": "private details"}, "telemetry": {}})
    assert "unscored" in summary and "interrupted" in summary and "private" not in summary


def test_summary_distinguishes_startup_gaps_from_interrupted_skills():
    telemetry = {"episode_index": 14, "diagnostics": {"late_targets": 3},
                 "coincident_setpoint_gaps": {"latest": [{"end_s": .127}, {"end_s": .378787}]}}
    evidence = {"attempt_count": 1, "transcript": {"calls": 29}, "report": {}, "telemetry": telemetry}
    assert "No skill reported" not in worker.local_summary(evidence)
    telemetry["expiry_correlation"] = {"expired_attempts": 0}
    summary = worker.local_summary(evidence)
    assert "3 targets expired." in summary and "No skill reported stopping" in summary
    assert "0.379 s into the recording" in summary


def test_factual_summary_distinguishes_staleness_and_contact():
    telemetry = {"episode_index": 8, "diagnostics": {"stale_joint_telemetry": ["left"],
                     "max_command_gap_ms": 528.4, "rejected_targets": 0, "late_targets": 104},
                 "expiry_correlation": {"near_paired_gap": 25, "expired_attempts": 25},
                 "streams": {"left/q": {"last_q_ms_into_final_setpoint_gap": 501}}}
    summary = worker.local_summary({"attempt_count": 51, "transcript": {"calls": 280},
                                    "report": {"error": "untrusted text"}, "telemetry": telemetry})
    assert "25 of 25" in summary and "501.0 ms" in summary and "528.4 ms" in summary
    assert "does not establish contact" in summary and "untrusted" not in summary


def test_foreign_metadata_and_provider_errors_do_not_write(run):
    run.metadata.write_text(run.metadata.read_text().replace("reset", "other"))
    provider = Mock()
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "failed"
    assert not provider.called and not run.store.memories()


def test_no_provider_diagnostics_in_status(run):
    provider = Mock(side_effect=ValueError("secret credential"))
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "failed"
    assert "secret" not in (run.job / "status.json").read_text()
    assert worker.process(run, LAUNCH, invoke=provider)["status"] == "failed"
    assert provider.call_count == 1
