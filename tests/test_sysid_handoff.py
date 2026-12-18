"""Local requests and simulated end-of-rollout reports. No model or agent is needed."""

import json

import pytest

from dual_flexiv_control.real2sim.sysid.handoff import read_handoff

NOTE = {"version": 1, "launch_id": "a" * 32, "decision_id": "early-offer",
        "focus": "impact", "hypothesis": "Private note about first touch."}
REPORT = {"launch_id": NOTE["launch_id"], "agent_mode": "continuous", "finished": False,
          "end_reason": "fault", "decisions": [{"id": "later-offer"}],
          "results": {"private": "sensitive data"}}


@pytest.fixture
def files(tmp_path):
    path = tmp_path / "request.json"
    path.write_text(json.dumps(NOTE))
    report = tmp_path / "skill_runs" / NOTE["launch_id"] / "report.json"
    report.parent.mkdir(parents=True)
    return path, report


def test_preview_needs_no_report_but_provider_handoff_does(files, tmp_path):
    path, report = files
    assert read_handoff(path) == {"focus": "impact"}
    with pytest.raises(ValueError, match="final skill report"):
        read_handoff(path, runtime=tmp_path)
    # The rollout ended with a fault and the early offer has rolled out of the decision log.
    report.write_text(json.dumps(REPORT))
    assert read_handoff(path, runtime=tmp_path) == {"focus": "impact"}
    assert read_handoff(path, runtime=tmp_path, share_hypothesis=True) == {
        "focus": "impact", "hypothesis": NOTE["hypothesis"]}
    report.write_text(json.dumps(dict(REPORT, finished=True, end_reason="stopped")))
    assert read_handoff(path, runtime=tmp_path) == {"focus": "impact"}


@pytest.mark.parametrize("change", [
    {"version": True}, {"version": 1.0}, {"version": 2}, {"launch_id": "../other"},
    {"decision_id": None}, {"decision_id": ""}, {"focus": "task"}, {"focus": []},
    {"hypothesis": " "}, {"hypothesis": "x" * 501}, {"hypothesis": "x\ny"},
    {"hypothesis": {"image": "private"}}, {"transcript": "private"},
])
def test_invalid_request_fails_even_in_preview(files, change):
    path, _ = files
    path.write_text(json.dumps({**NOTE, **change}))
    with pytest.raises(ValueError) as exc:
        read_handoff(path)
    assert "private" not in str(exc.value).lower()


@pytest.mark.parametrize("bad", ["{", "[]", "{}", '{"focus":"sliding",' + json.dumps(NOTE)[1:]])
def test_malformed_or_ambiguous_handoff(files, bad):
    path, _ = files
    path.write_text(bad)
    with pytest.raises(ValueError):
        read_handoff(path)


@pytest.mark.parametrize("data", [
    "{", "[]", "{}", json.dumps(dict(REPORT, launch_id="b" * 32)),
    json.dumps(dict(REPORT, agent_mode="shadow")), json.dumps(dict(REPORT, finished="true")),
])
def test_report_must_match_the_requested_continuous_launch(files, tmp_path, data):
    path, report = files
    report.write_text(data)
    with pytest.raises(ValueError):
        read_handoff(path, runtime=tmp_path)


def test_reject_linked_request_or_report(files, tmp_path):
    path, report = files
    link = tmp_path / "pointer.json"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        read_handoff(link)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text(json.dumps(REPORT))
    report.symlink_to(elsewhere)
    with pytest.raises(ValueError):
        read_handoff(path, runtime=tmp_path)
