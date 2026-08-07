"""Run failures are surfaced in a wide, scrollable dashboard dialog."""

from __future__ import annotations

import pytest


def test_run_error_uses_large_wrapped_log_dialog(monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import runner

    assert runner._ERROR_TAIL_LINES == 200

    alert = {
        "kind": "error",
        "phase": "collection",
        "detail": "dataset schema mismatch",
        "tail": "Traceback\n" + ("a very long diagnostic line " * 20),
    }
    dialog_calls = []
    code_calls = []
    errors = []
    monkeypatch.setattr(app.st, "session_state", {"run_alert": alert})

    def dialog(title, **kwargs):
        dialog_calls.append((title, kwargs))
        return lambda fn: fn

    monkeypatch.setattr(app.st, "dialog", dialog)
    monkeypatch.setattr(app.st, "error", lambda message, **kwargs: errors.append(message))
    monkeypatch.setattr(app.st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.st,
        "code",
        lambda body, **kwargs: code_calls.append((body, kwargs)),
    )
    monkeypatch.setattr(app.st, "button", lambda *_args, **_kwargs: False)

    app._show_run_alert()

    assert dialog_calls == [
        ("Collection failed", {"width": "large", "icon": "🚨"})
    ]
    assert errors == [alert["detail"]]
    assert code_calls == [
        (
            alert["tail"],
            {"language": "text", "wrap_lines": True, "height": 520},
        )
    ]
    assert "run_alert" not in app.st.session_state


def test_collection_failure_is_not_routed_into_leader_card(monkeypatch):
    from dual_flexiv_control.dashboard import app

    alert = {
        "kind": "error",
        "phase": "collection",
        "detail": "recorder failed",
        "tail": "traceback",
    }

    class RerunRequested(Exception):
        pass

    class Registry:
        @staticmethod
        def take_alert():
            return alert

    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(
        app.st,
        "rerun",
        lambda **_kwargs: (_ for _ in ()).throw(RerunRequested()),
    )

    with pytest.raises(RerunRequested):
        app._run_status_panel.__wrapped__(Registry())

    assert app.st.session_state["run_alert"] is alert
    assert "factr_control_alert" not in app.st.session_state
