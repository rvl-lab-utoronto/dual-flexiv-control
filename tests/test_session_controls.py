"""Session lifecycle controls without hardware or subprocesses."""

from contextlib import nullcontext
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
    ("collection", None), ("saving", None), ("home_pose", None),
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


def test_session_restart_clears_config_caches_before_spawning(monkeypatch):
    from dual_flexiv_control.dashboard import app

    events = []
    for name in ("_arms", "_cameras", "_storage", "_skills", "_calibration"):
        monkeypatch.setattr(getattr(app, name), "reset", lambda name=name: events.append(name))
    monkeypatch.setattr(app._arms, "active_rig", lambda: "right_wrist")
    monkeypatch.setattr(app._arms, "runtime_is_sim", lambda: False)
    registry = SimpleNamespace(
        session_view=lambda: SessionView(state="viewing"),
        restart_session=lambda *args: events.append(args) or True,
    )
    assert app._restart_session_services(registry)
    assert events == ["_arms", "_cameras", "_storage", "_skills", "_calibration",
                      ("right_wrist", False)]


@pytest.mark.parametrize("state,pending,stop_disabled,restart_disabled", [
    ("viewing", None, False, False),
    ("down", None, True, False),
    ("collection", None, True, True),
    ("saving", None, True, True),
    ("viewing", {"phase": "collection"}, True, True),
])
def test_session_buttons_expose_stop_restart_and_gate_busy_runs(
    monkeypatch, state, pending, stop_disabled, restart_disabled,
):
    from dual_flexiv_control.dashboard import app

    buttons = {}

    def button(label, **kwargs):
        buttons[kwargs["key"]] = kwargs["disabled"]
        return False

    monkeypatch.setattr(app.st, "container", lambda **kwargs: nullcontext())
    monkeypatch.setattr(app.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "columns", lambda *args: [SimpleNamespace(button=button)] * 2)
    registry = SimpleNamespace(
        session_view=lambda: SessionView(state=state, pending=pending),
        stop_session=lambda: True, restart_session=lambda *args: True,
    )
    app._render_session_service_controls(registry)
    assert buttons == {"stop_session_services": stop_disabled,
                       "restart_session_services": restart_disabled}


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


def test_old_cached_registry_requests_dashboard_reload_without_touching_hardware(monkeypatch):
    from dual_flexiv_control.dashboard import app

    buttons = []
    messages = []
    monkeypatch.setattr(app.st, "container", lambda **kwargs: nullcontext())
    monkeypatch.setattr(app.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "caption", lambda *args, **kwargs: None)
    monkeypatch.setattr(app.st, "info", messages.append)
    monkeypatch.setattr(app.st, "columns", lambda *args: [SimpleNamespace(
        button=lambda label, **kwargs: buttons.append(kwargs) or False,
    )] * 2)
    app._render_session_service_controls(SimpleNamespace(
        session_view=lambda: SessionView(state="viewing"),
    ))
    assert all(button["disabled"] for button in buttons)
    assert messages == ["Restart the dashboard once to load these new session controls."]
