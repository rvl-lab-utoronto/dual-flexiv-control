"""Session lifecycle controls without hardware or subprocesses."""

from types import SimpleNamespace

import pytest

from dual_flexiv_control.dashboard.session import SessionManager, SessionView


def test_explicit_stop_survives_dashboard_refresh_and_rig_change(monkeypatch):
    manager = SessionManager()
    events = []
    monkeypatch.setattr(manager, "_shutdown_locked", lambda: events.append("stop"))
    monkeypatch.setattr(manager, "_spawn_locked", lambda *args: events.append(args))
    assert manager.stop_session()
    assert not manager.ensure("right_wrist", False)
    assert not manager.ensure("bimanual", False)
    assert events == ["stop"]
    assert "Restart session" in manager.view().message


def test_explicit_restart_reloads_same_rig_after_stop(monkeypatch):
    manager = SessionManager()
    events = []
    monkeypatch.setattr(manager, "_shutdown_locked", lambda: events.append("stop"))
    monkeypatch.setattr(manager, "_spawn_locked", lambda *args: events.append(args))
    manager.stop_session()
    manager._gave_up = True
    assert manager.restart_session("right_wrist", False)
    assert events == ["stop", "stop", ("right_wrist", False)]
    assert not manager._stopped_by_user
    assert not manager._gave_up


@pytest.mark.parametrize("state,pending", [
    ("collection", None), ("saving", None), ("home_pose", None), ("zeroing_force", None),
    ("viewing", {"phase": "collection"}),
])
def test_stop_and_restart_refuse_active_or_queued_runs(monkeypatch, state, pending):
    manager = SessionManager()
    monkeypatch.setattr(manager, "view", lambda: SessionView(state=state, pending=pending))
    events = []
    monkeypatch.setattr(manager, "_shutdown_locked", lambda: events.append("stop"))
    monkeypatch.setattr(manager, "_spawn_locked", lambda *args: events.append(args))
    assert not manager.stop_session()
    assert not manager.restart_session("right_wrist", False)
    assert not events
    assert not manager._stopped_by_user


def test_failed_explicit_restart_does_not_auto_launch_on_refresh(monkeypatch):
    manager = SessionManager()
    monkeypatch.setattr(manager, "_shutdown_locked", lambda: None)

    def fail(*args):
        raise OSError("cannot start session")

    monkeypatch.setattr(manager, "_spawn_locked", fail)
    with pytest.raises(OSError):
        manager.restart_session("right_wrist", False)
    assert not manager.ensure("right_wrist", False)


def test_registry_restart_resets_outcome_counter_and_stop_clears_pedal(monkeypatch):
    from dual_flexiv_control.dashboard import runner

    monkeypatch.setattr(runner, "_log_event", lambda *args: None)
    registry = runner.RunRegistry(manager=SimpleNamespace(
        stop_session=lambda: True, restart_session=lambda *args: True,
    ))
    registry._pedal_collection = ("old", "right_wrist", None)
    registry._seen_seq = 6
    assert registry.stop_session()
    assert registry._pedal_collection is None
    assert registry.restart_session("right_wrist", False)
    assert registry._seen_seq == 0
