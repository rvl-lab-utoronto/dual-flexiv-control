"""Daemon side of the eval foot pedal: next_episode and relabeling a saved episode."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dual_flexiv_control.collection.dataset_metadata import add_episode_metadata
from dual_flexiv_control.collection.dataset_metadata import initialize_dataset_metadata
from dual_flexiv_control.collection.dataset_metadata import read_dataset_metadata
from dual_flexiv_control.collection.dataset_metadata import set_episode_metric
from dual_flexiv_control.session import EVAL
from dual_flexiv_control.session import SessionDaemon
from dual_flexiv_control.session import SessionState


def _daemon(*, run=None, run_seq=3, saved=None, eval_next=False, last_start=None):
    daemon = SessionDaemon.__new__(SessionDaemon)
    daemon.run, daemon.pending = run, None
    daemon.state = SessionState(pid=1, run_id="r", rig="bimanual", sim=True,
                                run_seq=run_seq)
    daemon.state.eval_saved_episode = saved
    daemon.state.eval_next = eval_next
    daemon._last_eval_start = last_start
    daemon.calls = []
    daemon._handle_restart = lambda: daemon.calls.append("restart")
    daemon._handle_start = lambda cmd: daemon.calls.append(("start", cmd))
    return daemon


def _eval_run(phase=EVAL):
    return SimpleNamespace(phase=phase, eval_result=SimpleNamespace(value=-1),
                           start_cmd={"cmd": "start", "phase": phase})


def test_next_episode_restarts_a_running_eval():
    daemon = _daemon(run=_eval_run())
    daemon._handle_next_episode({"cmd": "next_episode", "run_seq": 3})
    assert daemon.calls == ["restart"]


def test_next_episode_replays_the_last_finished_eval():
    start = {"cmd": "start", "phase": EVAL, "task": "replug", "policy": "p"}
    daemon = _daemon(eval_next=True, last_start=start)
    daemon._handle_next_episode({"cmd": "next_episode", "run_seq": 3})
    assert daemon.calls == [("start", start)]


@pytest.mark.parametrize(
    ("kwargs", "cmd", "expected"),
    [
        ({}, {"run_seq": 2}, "has ended"),
        ({}, {"run_seq": 3}, "no finished eval"),
        ({"run": _eval_run("collection")}, {"run_seq": 3}, "only for eval"),
    ],
)
def test_next_episode_refusals(kwargs, cmd, expected):
    daemon = _daemon(**kwargs)
    daemon._handle_next_episode({"cmd": "next_episode", **cmd})
    assert daemon.calls == []
    assert expected in daemon.state.message


def test_eval_success_sets_the_running_outcome():
    run = _eval_run()
    daemon = _daemon(run=run)
    daemon._handle_eval_success({"cmd": "set_eval_success", "success": False, "run_seq": 3})
    assert run.eval_result.value == 0
    assert daemon.state.eval_success is False


def test_eval_success_for_a_stale_run_seq_is_refused():
    run = _eval_run()
    daemon = _daemon(run=run)
    daemon._handle_eval_success({"cmd": "set_eval_success", "success": True, "run_seq": 2})
    assert run.eval_result.value == -1


def _dataset(tmp_path):
    ds = tmp_path / "evals" / "replug"
    initialize_dataset_metadata(ds, kind="evaluation")
    add_episode_metadata(ds, 0, {"recorded_at": "t0", "metrics": {"success": None}})
    return ds


def test_eval_success_between_episodes_relabels_the_saved_episode(tmp_path):
    ds = _dataset(tmp_path)
    saved = {"dataset_dir": str(ds), "episode_index": 0, "recorded_at": "t0", "run_seq": 3}
    daemon = _daemon(saved=saved)
    daemon._handle_eval_success({"cmd": "set_eval_success", "success": True, "run_seq": 3})
    episode = read_dataset_metadata(ds)["episodes"]["0"]
    assert episode["metrics"]["success"] is True
    assert episode["metrics"]["success_source"] == "operator"
    assert episode["recorded_at"] == "t0"
    assert daemon.state.eval_success is True
    assert "episode 0 marked success" in daemon.state.message


def test_operator_confirmation_replaces_policy_origin_even_for_same_value(tmp_path):
    ds = _dataset(tmp_path)
    set_episode_metric(ds, 0, "success", False, source="policy")
    saved = {"dataset_dir": str(ds), "episode_index": 0, "recorded_at": "t0", "run_seq": 3}
    daemon = _daemon(saved=saved)
    daemon._handle_eval_success({"cmd": "set_eval_success", "success": False, "run_seq": 3})
    episode = read_dataset_metadata(ds)["episodes"]["0"]
    assert episode["metrics"] == {"success": False, "success_source": "operator"}
    # A subsequent write with no known source must not keep the previous origin.
    assert set_episode_metric(ds, 0, "success", True)["metrics"] == {"success": True}


def test_relabel_refuses_an_episode_that_was_replaced(tmp_path):
    ds = _dataset(tmp_path)
    saved = {"dataset_dir": str(ds), "episode_index": 0, "recorded_at": "other"}
    daemon = _daemon(saved=saved)
    daemon._handle_eval_success({"cmd": "set_eval_success", "success": True})
    assert read_dataset_metadata(ds)["episodes"]["0"]["metrics"]["success"] is None
    assert "could not relabel" in daemon.state.message


def test_set_episode_metric_keeps_annotations(tmp_path):
    ds = _dataset(tmp_path)
    add_episode_metadata(ds, 1, {"recorded_at": "t1", "episode_annotations": {"a": {"x": 1}}})
    episode = set_episode_metric(ds, 1, "success", False)
    assert episode["episode_annotations"] == {"a": {"x": 1}}
    assert episode["metrics"] == {"success": False}
    with pytest.raises(KeyError):
        set_episode_metric(ds, 7, "success", True)
    assert (ds.parent / ".replug.metadata.lock").exists()
