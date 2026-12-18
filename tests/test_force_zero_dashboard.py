"""Exercise the real dashboard controls in memory, with no daemon or hardware."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

nicegui = pytest.importorskip("nicegui")

from dual_flexiv_control.dashboard import arms, bus, page, runner, session, stx  # noqa: E402


@pytest.fixture
def controls(monkeypatch):
    manager = session.SessionManager.__new__(session.SessionManager)
    sent = []
    manager.send = lambda cmd: sent.append(cmd) or True
    monkeypatch.setattr(runner, "_log_event", lambda text: None)
    view = session.SessionView(state="viewing", sim=False, run_id="test")
    dashboard = page.DashboardPage(SimpleNamespace(
        registry=runner.RunRegistry(manager), snapshot=bus.Snapshot(view)
    ), None, None)
    dashboard._arms = lambda: [arms.ArmInfo("left", "L"), arms.ArmInfo("right", "R")]

    async def command(fn, **kwargs):
        return fn(**kwargs)

    dashboard.command = command
    dashboard.toast = lambda *args, **kwargs: None
    buttons = {}
    build = stx.button

    def capture(label, **kwargs):
        buttons[kwargs["key"]] = kwargs
        return build(label, **kwargs)

    monkeypatch.setattr(stx, "button", capture)
    return dashboard, buttons, sent


def test_only_explicit_confirmation_sends_a_request(controls):
    dashboard, buttons, sent = controls

    async def exercise():
        client = nicegui.Client(nicegui.ui.page("/"))

        async def click():
            with client:
                await buttons["zero_ft_sensors"]["on_click"]()

        try:
            with client:
                dashboard._build_arm_controls()
            assert not buttons["zero_ft_sensors"]["disabled"]
            for choice in ("zero_ft_cancel", "zero_ft_confirm"):
                dialog = asyncio.create_task(click())
                await asyncio.sleep(0)
                assert not sent
                buttons[choice]["on_click"]()
                await asyncio.wait_for(dialog, timeout=1)
            assert sent == [{"cmd": "zero_ft_sensors", "unloaded": True}]
        finally:
            client.delete()

    asyncio.run(exercise())


@pytest.mark.parametrize("change", [
    {"sim": True}, {"sim": None}, {"arms_down": ("flexiv:right",)},
    {"pending": {"task": "demo"}}, {"state": "eval"}, {"state": "zeroing_force"},
])
def test_force_zero_requires_idle_real_arms(controls, change):
    dashboard, _, sent = controls
    dashboard.snap = bus.Snapshot(replace(dashboard.view, **change))
    assert dashboard._zero_force_disabled()
    asyncio.run(dashboard._confirm_zero_force())
    assert not sent


@pytest.mark.parametrize("status,kind", [
    ("running", "info"), ("failed", "error"), ("done", "success"),
])
def test_pushed_force_zero_result_is_shown_at_arm_controls(controls, monkeypatch, status, kind):
    dashboard, _, _ = controls
    old = dashboard._sig_arm_controls()
    result = {"status": status, "message": "Left 0.02 N, right 0.03 N"}
    dashboard.snap = bus.Snapshot(bus.view_from_state(
        {"state": "viewing", "sim": False, "force_zero": result}, None
    ))
    assert dashboard._sig_arm_controls() != old
    alerts = []
    monkeypatch.setattr(stx, "alert", lambda *args: alerts.append(args))
    client = nicegui.Client(nicegui.ui.page("/"))
    try:
        with client:
            dashboard._build_arm_controls()
    finally:
        client.delete()
    assert alerts == [(kind, result["message"])]
