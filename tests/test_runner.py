"""Dashboard run registry: session-backed launches, outcome alerts, status mapping.

The registry is now a thin client over the session daemon (see
:mod:`dual_flexiv_control.session`); here the daemon is stood in by a scripted
:class:`FakeManager` so the launch gating, one-shot alert, status panel, and
history paths are exercised without processes. The real daemon protocol is
covered end-to-end in ``test_session.py``.
"""

from __future__ import annotations

import pytest


def _task():
    from pathlib import Path

    from dual_flexiv_control.dashboard.tasks import TaskInfo

    return TaskInfo(
        name="fake",
        language_instruction="do the thing",
        num_episodes=1,
        num_timesteps=None,
        path=Path("conf/task/fake.yaml"),
    )


class FakeManager:
    """Scripted stand-in for :class:`~dual_flexiv_control.dashboard.session.SessionManager`."""

    def __init__(self, **view_kwargs):
        from dual_flexiv_control.dashboard.session import SessionView

        self._view = SessionView(state="viewing", rig="bimanual", sim=True,
                                 run_id="abc123", **view_kwargs)
        self.commands: list = []
        self.tail = "boom traceback"

    def set_view(self, **changes):
        from dataclasses import replace

        self._view = replace(self._view, **changes)

    def view(self):
        return self._view

    def ensure(self, rig, sim):
        return False

    def start_run(
        self, phase, task, policy=None, host=None, port=None, skill=None,
        control_enabled=None, ignore_policy_gripper=False, launch=None,
    ):
        self.commands.append(
            ("start", phase, task, policy, host, port, skill, control_enabled)
        )
        return True

    def switch_run(
        self, phase, task, policy=None, host=None, port=None, skill=None,
        control_enabled=None, ignore_policy_gripper=False, launch=None,
    ):
        self.commands.append(
            ("switch", phase, task, policy, host, port, skill, control_enabled)
        )
        return True

    def stop_run(self):
        self.commands.append(("stop",))
        return True

    def restart_run(self):
        self.commands.append(("restart",))
        return True

    def send(self, cmd):
        self.commands.append(dict(cmd))
        return True

    def set_eval_success(self, success):
        self.commands.append(("set_eval_success", success))
        return True

    def reconnect_arm(self, side):
        self.commands.append(("reconnect_arm", side))
        return True

    def command_gripper(self, side, action):
        self.commands.append(("gripper", side, action))
        return True

    def respawn_camera(self, name):
        self.commands.append(("respawn_camera", name))
        return True

    def restart_factr(self):
        self.commands.append(("restart_factr",))
        return True

    def enable_leader_torque(self, side=None):
        self.commands.append(("enable_leader_torque", side))
        return True

    def disable_leader_torque(self, side=None):
        self.commands.append(("disable_leader_torque", side))
        return True

    def enable_force_feedback(self, side=None):
        self.commands.append(("enable_force_feedback", side))
        return True

    def disable_force_feedback(self, side=None):
        self.commands.append(("disable_force_feedback", side))
        return True

    def enable_leaders(self, task):
        self.commands.append(("enable_leaders", task))
        return True

    def disable_leaders(self):
        self.commands.append(("disable_leaders",))
        return True

    def log_tail(self, n=25):
        return self.tail


def _registry(**view_kwargs):
    from dual_flexiv_control.dashboard import runner

    mgr = FakeManager(**view_kwargs)
    return runner.RunRegistry(manager=mgr), mgr


def test_launch_sends_start_command_from_viewing():
    registry, mgr = _registry()
    registry.launch(_task(), "collection", rig="bimanual")
    assert mgr.commands == [
        ("start", "collection", "fake", None, None, None, None, None)
    ]


def test_pedal_starts_selected_collection_when_viewing():
    registry, mgr = _registry()
    controls = {"left": True, "right": False}
    registry.configure_pedal_collection(_task(), "bimanual", controls)

    assert registry.handle_pedal_tap() == "collection"
    assert mgr.commands == [
        ("start", "collection", "fake", None, None, None, None, controls)
    ]


@pytest.mark.parametrize("phase", ("collection", "eval", "skill", "home_pose", "moving_home"))
def test_pedal_stops_every_active_motion(phase):
    registry, mgr = _registry()
    mgr.set_view(state=phase, phase=phase)
    registry.configure_pedal_collection(_task(), "bimanual")

    assert registry.handle_pedal_tap() == "stop"
    assert mgr.commands == [("stop",)]


def test_pedal_stop_cancels_pending_followup_instead_of_starting_collection():
    registry, mgr = _registry(pending={"phase": "collection", "task": "fake"})
    registry.configure_pedal_collection(_task(), "bimanual")

    assert registry.handle_pedal_tap() == "stop"
    assert mgr.commands == [("stop",)]


@pytest.mark.parametrize("phase", ("collection", "eval", "skill", "home_pose"))
def test_pedal_double_tap_restarts_every_active_run_phase(phase):
    registry, mgr = _registry()
    mgr.set_view(state=phase, phase=phase)

    assert registry.handle_pedal_double_tap() == "restart"
    assert mgr.commands == [("restart",)]


@pytest.mark.parametrize("phase", ("collection", "skill", "home_pose"))
def test_pedal_long_press_restarts_non_eval_runs(phase):
    registry, mgr = _registry()
    mgr.set_view(state=phase, phase=phase)

    assert registry.handle_pedal_long_press() == "restart"
    assert mgr.commands == [("restart",)]


def test_pedal_long_press_while_idle_does_nothing():
    registry, mgr = _registry()
    registry.configure_pedal_collection(_task(), "bimanual")

    assert registry.handle_pedal_long_press() == "ignored"
    assert mgr.commands == []


def test_pedal_short_press_starts_and_stops_collection():
    registry, mgr = _registry()
    registry.configure_pedal_collection(_task(), "bimanual")
    assert registry.handle_pedal_short_press() == "collection"
    mgr.set_view(state="collection", phase="collection")
    assert registry.handle_pedal_short_press() == "stop"
    assert [c[0] for c in mgr.commands] == ["start", "stop"]


@pytest.mark.parametrize(
    ("press", "success"), (("handle_pedal_short_press", True), ("handle_pedal_long_press", False))
)
def test_pedal_during_eval_labels_then_starts_next_episode(press, success):
    import time as _time

    registry, mgr = _registry()
    mgr.set_view(state="eval", phase="eval", run_seq=4, run_started_ts=_time.time() - 10)

    assert getattr(registry, press)() == ("success" if success else "failure")
    assert mgr.commands == [
        {"cmd": "set_eval_success", "success": success, "run_seq": 4},
        {"cmd": "next_episode", "run_seq": 4},
    ]


def test_pedal_right_after_eval_start_is_ignored():
    import time as _time

    registry, mgr = _registry()
    mgr.set_view(state="eval", phase="eval", run_seq=4, run_started_ts=_time.time())

    assert registry.handle_pedal_short_press() == "ignored"
    assert mgr.commands == []


def test_pedal_between_eval_episodes_relabels_saved_episode_and_continues():
    registry, mgr = _registry()
    mgr.set_view(run_seq=4, eval_next=True,
                 eval_saved_episode={"episode_index": 2, "run_seq": 4})

    assert registry.handle_pedal_long_press() == "failure"
    assert mgr.commands == [
        {"cmd": "set_eval_success", "success": False, "run_seq": 4},
        {"cmd": "next_episode", "run_seq": 4},
    ]


def test_pedal_between_eval_episodes_without_saved_episode_only_continues():
    registry, mgr = _registry()
    mgr.set_view(run_seq=4, eval_next=True)

    assert registry.handle_pedal_short_press() == "next"
    assert mgr.commands == [{"cmd": "next_episode", "run_seq": 4}]


def test_pedal_ignored_while_next_eval_episode_is_queued():
    registry, mgr = _registry(pending={"phase": "eval", "task": "fake"})
    mgr.set_view(state="eval", phase="eval", run_seq=4, run_started_ts=0.0)

    assert registry.handle_pedal_short_press() == "ignored"
    assert mgr.commands == []


def test_home_pose_launch_is_a_control_only_session_phase():
    registry, mgr = _registry()
    controls = {"left": True, "right": False}

    registry.launch(_task(), "home_pose", rig="bimanual", control_enabled=controls)

    assert mgr.commands == [
        ("start", "home_pose", "fake", None, None, None, None, controls)
    ]


def test_launch_forwards_per_arm_control_selection():
    registry, mgr = _registry()
    controls = {"left": True, "right": False}
    registry.launch(
        _task(), "collection", rig="bimanual", control_enabled=controls
    )
    assert mgr.commands == [
        ("start", "collection", "fake", None, None, None, None, controls)
    ]


def test_session_manager_serializes_per_arm_control_selection():
    from dual_flexiv_control.dashboard.session import SessionManager

    sent = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda command: sent.append(command) or True

    assert manager.start_run(
        "eval", "fake", control_enabled={"left": False, "right": True}
    )
    assert sent == [{
        "cmd": "start",
        "phase": "eval",
        "task": "fake",
        "control_enabled": {"left": False, "right": True},
    }]


def test_session_manager_sends_active_run_restart():
    from dual_flexiv_control.dashboard.session import SessionManager

    sent = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda command: sent.append(command) or True

    assert manager.restart_run() is True
    assert sent == [{"cmd": "restart"}]


def test_session_manager_serializes_explicit_gripper_command():
    from dual_flexiv_control.dashboard.session import SessionManager

    sent = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda command: sent.append(command) or True

    assert manager.command_gripper("left", "home")
    assert sent == [{"cmd": "gripper", "side": "left", "action": "home"}]


def test_registry_forwards_explicit_gripper_command():
    registry, mgr = _registry()

    assert registry.command_gripper("right", "open")
    assert mgr.commands == [("gripper", "right", "open")]


def test_zeroing_is_busy_without_becoming_a_switchable_run():
    registry, mgr = _registry()
    mgr.set_view(state="zeroing_force", sim=False, eval_next=True)
    assert mgr.view().busy
    assert registry.active() is None
    assert registry.handle_pedal_short_press() == "ignored"
    with pytest.raises(RuntimeError, match="zeroing"):
        registry.launch(_task(), "collection", rig="bimanual", switch=True)
    assert not mgr.commands


def test_session_manager_serializes_per_side_leader_controls():
    from dual_flexiv_control.dashboard.session import SessionManager

    sent = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda command: sent.append(command) or True

    assert manager.enable_leader_torque("left")
    assert manager.disable_force_feedback("right")
    assert sent == [
        {"cmd": "enable_leader_torque", "side": "left"},
        {"cmd": "disable_force_feedback", "side": "right"},
    ]


def test_registry_forwards_per_side_leader_controls():
    registry, mgr = _registry()

    assert registry.enable_leader_torque("left")
    assert registry.disable_leader_torque("right")
    assert registry.enable_force_feedback("right")
    assert registry.disable_force_feedback("left")
    assert mgr.commands == [
        ("enable_leader_torque", "left"),
        ("disable_leader_torque", "right"),
        ("enable_force_feedback", "right"),
        ("disable_force_feedback", "left"),
    ]


def test_session_manager_serializes_task_aware_leader_controls():
    from dual_flexiv_control.dashboard.session import SessionManager

    sent = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda command: sent.append(command) or True

    assert manager.enable_leaders("replug")
    assert manager.disable_leaders()
    assert sent == [
        {"cmd": "enable_leaders", "task": "replug"},
        {"cmd": "disable_leaders"},
    ]


def test_registry_forwards_task_aware_leader_controls():
    registry, mgr = _registry()

    assert registry.enable_leaders("replug")
    assert registry.disable_leaders()
    assert mgr.commands == [
        ("enable_leaders", "replug"),
        ("disable_leaders",),
    ]


def test_launch_forwards_eval_policy_overrides():
    registry, mgr = _registry()
    registry.launch(_task(), "eval", rig="bimanual",
                    policy="acme", host="100.92.86.90", port=53866)
    assert mgr.commands == [
        ("start", "eval", "fake", "acme", "100.92.86.90", 53866, None, None)
    ]


def test_launch_skill_sends_start_command():
    registry, mgr = _registry()
    registry.launch_skill("pick-ep0", rig="bimanual", task="pick")
    assert mgr.commands == [
        ("start", "skill", "pick", None, None, None, "pick-ep0", None)
    ]


def test_launch_skill_can_atomically_switch_with_selected_arms():
    registry, mgr = _registry()
    mgr.set_view(state="eval", task="pick", phase="eval")
    controls = {"left": True, "right": False}

    registry.launch_skill(
        "pick-reset",
        rig="bimanual",
        task="pick",
        control_enabled=controls,
        switch=True,
    )

    assert mgr.commands == [
        ("switch", "skill", "pick", None, None, None, "pick-reset", controls)
    ]


def test_launch_skill_shares_the_launch_gates():
    registry, mgr = _registry()
    mgr.set_view(state="skill", task="pick-ep0", phase="skill")
    with pytest.raises(RuntimeError, match="still active"):
        registry.launch_skill("pick-ep0", rig="bimanual", task="pick")
    mgr.set_view(state="down")
    with pytest.raises(RuntimeError, match="not running"):
        registry.launch_skill("pick-ep0", rig="bimanual", task="pick")
    mgr.set_view(state="viewing")
    with pytest.raises(RuntimeError, match="rig"):
        registry.launch_skill("pick-ep0", rig="bench", task="pick")
    assert mgr.commands == []


def test_launch_refused_while_run_active():
    registry, mgr = _registry()
    mgr.set_view(state="collection", task="fake", phase="collection")
    with pytest.raises(RuntimeError, match="still active"):
        registry.launch(_task(), "collection")
    mgr.set_view(state="saving")  # saving counts as active too
    with pytest.raises(RuntimeError, match="still active"):
        registry.launch(_task(), "eval")
    assert mgr.commands == []


def test_switch_launch_allowed_while_run_active():
    """switch=True skips only the run-active refusal (the daemon stops the run
    itself) and sends a switch command; the other gates still apply."""
    registry, mgr = _registry()
    mgr.set_view(state="collection", task="fake", phase="collection")
    registry.launch(_task(), "eval", rig="bimanual", switch=True)
    assert mgr.commands == [
        ("switch", "eval", "fake", None, None, None, None, None)
    ]

    mgr.commands.clear()
    mgr.set_view(state="down")
    with pytest.raises(RuntimeError, match="not running"):
        registry.launch(_task(), "eval", rig="bimanual", switch=True)
    mgr.set_view(state="collection")
    with pytest.raises(RuntimeError, match="rig"):
        registry.launch(_task(), "eval", rig="bench", switch=True)
    assert mgr.commands == []


def test_recovery_command_passthroughs():
    registry, mgr = _registry()
    assert registry.reconnect_arm("left") is True
    assert registry.respawn_camera("zed:static") is True
    assert registry.restart_factr_servers() is True
    assert ("reconnect_arm", "left") in mgr.commands
    assert ("respawn_camera", "zed:static") in mgr.commands
    assert ("restart_factr",) in mgr.commands


def test_eval_outcome_passthrough_is_dfc_metadata():
    registry, mgr = _registry()
    mgr.set_view(state="eval", phase="eval", task="fake")

    assert registry.set_eval_success(True) is True
    assert registry.set_eval_success(False) is True
    assert mgr.commands == [
        ("set_eval_success", True),
        ("set_eval_success", False),
    ]


def test_launch_refused_when_session_down_or_starting():
    registry, mgr = _registry()
    mgr.set_view(state="down")
    with pytest.raises(RuntimeError, match="not running"):
        registry.launch(_task(), "collection")
    mgr.set_view(state="starting")
    with pytest.raises(RuntimeError, match="starting"):
        registry.launch(_task(), "collection")
    assert mgr.commands == []


def test_launch_refused_on_rig_mismatch():
    registry, mgr = _registry()
    with pytest.raises(RuntimeError, match="rig"):
        registry.launch(_task(), "collection", rig="bench")
    assert mgr.commands == []


def test_launch_rejects_unknown_phase():
    registry, _ = _registry()
    with pytest.raises(ValueError, match="unknown phase"):
        registry.launch(_task(), "bogus")


def test_active_and_status_follow_the_session_state():
    registry, mgr = _registry()
    assert registry.active() is None
    assert registry.collection_status() is None

    mgr.set_view(state="collection", task="fake", phase="collection",
                 run_seq=1, run_started_ts=1e9)
    active = registry.active()
    assert active is not None
    assert (active.phase, active.task, active.status) == ("collection", "fake", "running")
    cs = registry.collection_status()
    assert cs is not None and cs.state == "running"

    mgr.set_view(state="saving")
    assert registry.active().status == "stopping"
    assert registry.collection_status().state == "saving"

    mgr.set_view(state="eval", phase="eval")
    cs = registry.collection_status()
    assert cs is not None and cs.state == "running" and "rollout" in cs.detail

    mgr.set_view(state="skill", phase="skill")
    cs = registry.collection_status()
    assert cs is not None and cs.state == "running" and "skill" in cs.detail
    assert registry.active() is not None  # a skill run counts as active

    mgr.set_view(state="home_pose", phase="home_pose")
    cs = registry.collection_status()
    assert cs is not None and cs.state == "running" and "home-pose" in cs.detail
    assert registry.active() is not None


def test_stop_active_sends_stop():
    registry, mgr = _registry()
    mgr.set_view(state="collection", task="fake", phase="collection")
    assert registry.stop_active()
    assert ("stop",) in mgr.commands


def test_outcome_surfaces_one_alert_and_lands_in_history():
    registry, mgr = _registry()
    mgr.set_view(last_outcome={
        "run_seq": 1, "phase": "collection", "task": "fake",
        "outcome": "saved", "exitcode": 0,
        "detail": "collection stopped — episode saved to the dataset.",
    })
    alert = registry.take_alert()
    assert alert is not None and alert["kind"] == "info"
    assert "saved" in alert["detail"]
    assert alert["tail"] is None
    assert registry.take_alert() is None        # one-shot: taken exactly once
    (run,) = registry.history()
    assert run.status == "saved" and run.task == "fake"


def test_crash_outcome_alerts_with_log_tail():
    registry, mgr = _registry()
    mgr.set_view(last_outcome={
        "run_seq": 1, "phase": "collection", "task": "fake",
        "outcome": "crashed", "exitcode": 3,
        "detail": "run stopped on its own (exit code 3) — a source likely failed.",
    })
    alert = registry.take_alert()
    assert alert is not None and alert["kind"] == "error"
    assert alert["phase"] == "collection"
    assert alert["outcome"] == "crashed"
    assert "exit code 3" in alert["detail"]
    assert alert["tail"] == mgr.tail
    (run,) = registry.history()
    assert run.status == "crashed"


def test_failed_skill_run_alerts_as_an_error_with_its_error():
    from dual_flexiv_control.dashboard.runner import failed_run_text

    error = "ValueError: push_m 0.050 m is more than the slender fingertips can enter"
    outcome = {
        "run_seq": 1, "phase": "eval", "task": "wooden_jenga_sweep",
        "outcome": "failed", "exitcode": 0, "error": error, "skill": "wooden_jenga_sweep",
        "detail": f"skill run failed — wooden_jenga_sweep: {error}. The episode recorded "
                  "up to then was saved to the dataset.",
    }
    registry, mgr = _registry()
    mgr.set_view(last_outcome=outcome)
    alert = registry.take_alert()
    assert alert is not None and alert["kind"] == "error"  # the dialog, not a toast
    assert alert["outcome"] == "failed"
    assert alert["error"] == error and alert["skill"] == "wooden_jenga_sweep"
    assert error in alert["detail"]
    (run,) = registry.history()
    assert run.status == "failed"
    # ...and it stays in the Run area until the next run starts.
    banner = failed_run_text(outcome, run_active=False)
    assert banner.startswith("Last run (#1) failed · skill run failed") and error in banner
    assert failed_run_text(outcome, run_active=True) is None
    assert failed_run_text({**outcome, "outcome": "finished"}, run_active=False) is None
    assert failed_run_text(None, run_active=False) is None


def test_unsuccessful_skill_shows_a_persistent_warning_without_a_crash_dialog():
    from dual_flexiv_control.dashboard.runner import failed_run_text

    registry, mgr = _registry()
    outcome = dict(run_seq=1, task="jenga_reset", phase="eval", outcome="unsuccessful",
                   detail="jenga_reset did not reach its goal — short_of_blocks.")
    mgr.set_view(last_outcome=outcome)
    alert = registry.take_alert()
    assert alert["kind"] == "warning" and alert["tail"] is None
    assert "short_of_blocks" in failed_run_text(outcome, run_active=False)


def test_new_outcome_seq_raises_a_new_alert():
    registry, mgr = _registry()
    mgr.set_view(last_outcome={"run_seq": 1, "phase": "collection", "task": "fake",
                               "outcome": "saved", "exitcode": 0, "detail": "d1"})
    assert registry.take_alert() is not None
    mgr.set_view(last_outcome={"run_seq": 2, "phase": "eval", "task": "fake",
                               "outcome": "finished", "exitcode": 0, "detail": "d2"})
    alert = registry.take_alert()
    assert alert is not None and alert["detail"] == "d2"
    assert registry.take_alert() is None
    assert len(registry.history()) == 2


def test_reset_stops_run_and_clears_history():
    registry, mgr = _registry()
    mgr.set_view(last_outcome={"run_seq": 1, "phase": "collection", "task": "fake",
                               "outcome": "saved", "exitcode": 0, "detail": "d"})
    registry.take_alert()
    assert registry.history()
    mgr.set_view(state="collection", task="fake", phase="collection")
    registry.reset()
    assert ("stop",) in mgr.commands
    assert registry.history() == []


def test_log_tail_and_heartbeat_helpers(tmp_path):
    from dual_flexiv_control.dashboard.runner import _last_heartbeat
    from dual_flexiv_control.dashboard.runner import _log_tail

    p = tmp_path / "log.txt"
    p.write_text(
        "\n".join(
            [f"line {i}" for i in range(40)]
            + ["... loop: collection: NO frames recorded in the last ~2s — waiting on ['cam/x']"]
        )
    )
    tail = _log_tail(str(p), n=5)
    assert tail is not None and "line 39" in tail
    beat = _last_heartbeat(str(p))
    assert beat is not None and beat.startswith("NO frames recorded")
    assert _log_tail(str(tmp_path / "missing.txt")) is None
    assert _last_heartbeat(None) is None


def test_running_status_surfaces_collection_heartbeat(tmp_path):
    """While recording, the status panel shows the loop's own heartbeat line
    (taken from the session daemon's log, where the consumer's output lands)."""
    registry, mgr = _registry()
    log = tmp_path / "daemon.log"
    log.write_text(
        "2026-01-01 INFO collection dual_flexiv_control.collection.loop: "
        "collection: recording (42 frames this episode, 42 total)\n"
    )
    mgr.set_view(state="collection", task="fake", phase="collection",
                 log_path=str(log))
    cs = registry.collection_status()
    assert cs is not None and cs.state == "running"
    assert "42 frames" in cs.detail
