"""Drive the session daemon from the dashboard.

The dashboard owns one long-lived **session daemon** (see
:mod:`dual_flexiv_control.session`) via :class:`~.session.SessionManager`: the
daemon holds the arms + cameras for the dashboard's whole lifespan and runs the
viewing, collection, eval, skill, and home-pose modes. This module is the glue:

* :class:`RunRegistry` — the UI-facing facade: launch/stop are JSON commands to
  the daemon; run state, outcomes, and alerts come from its ``session.json``.
The viewer is the independent :mod:`dual_flexiv_control.viser` ``ProcessNode``.
It discovers and consumes the producer streams itself; this UI facade neither
reads telemetry nor owns the viewer's polling loop.

A recording run is **one episode** (collection = one teleop demo, eval = one
policy rollout); launch one mode at a time, matching the single bimanual rig. Stopping is
asynchronous: the daemon gives the recording consumer a generous save window
(``RuntimeCfg.save_grace_s``) while the UI shows *saving*.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

from .session import SessionManager
from .session import SessionView
from .tasks import TaskInfo

log = logging.getLogger(__name__)

PHASES = ("collection", "eval", "skill", "home_pose")
#: Trailing daemon-log lines surfaced in the UI when a run errors out. The
#: dashboard renders these in a tall scrollable dialog, so retain enough context
#: for multi-line tracebacks and schema diagnostics instead of only their tail.
_ERROR_TAIL_LINES = 200

#: A pedal press this soon after an eval episode started is taken as a repeat of
#: the press that started it, not as that episode's outcome.
PEDAL_EVAL_START_GRACE_S = 3.0


def _pedal_eval_context(view: SessionView) -> bool:
    """Whether a pedal press is about an eval: one running, or one just finished."""
    if view.state == "eval":
        return True
    return view.state == "viewing" and bool(getattr(view, "eval_next", False))


#: Outcomes that read as success (toast) vs failure (modal popup with a log tail).
#: A run ended by an arm leaving control is neither: the daemon names the cause
#: (``last_outcome.arm_fault``), which reads as a warning toast with no log.
_OK_OUTCOMES = frozenset({"saved", "finished", "stopped"})


def failed_run_text(outcome: dict | None, run_active: bool) -> str | None:
    """What stays on screen about the last run while it failed and nothing runs.

    The alert dialog is shown once; this keeps a failed run (e.g. a skill that
    ended with an error) visible in the Run area until the next run starts.
    """
    if run_active or not outcome or outcome.get("outcome") not in ("failed", "unsuccessful"):
        return None
    detail = str(outcome.get("detail") or outcome.get("error") or "the run failed")
    return f"Last run (#{outcome.get('run_seq') or '?'}) {outcome['outcome']} · {detail}"


@dataclass
class CollectionStatus:
    """Snapshot of the active run for the status panel."""

    state: str      # "running" | "saving"
    detail: str     # human-readable one-liner
    error_tail: str | None = None


@dataclass
class RunRecord:
    """A run, as surfaced in the dashboard's status panel + history."""

    run_id: str
    task: str
    phase: str
    rig: str
    started_wall: str
    status: str = "running"  # running | stopping | <outcome> (history)


class RunRegistry:
    """UI facade over the session daemon: launches, run state, one-shot alerts."""

    def __init__(self, manager: SessionManager | None = None) -> None:
        self._lock = threading.Lock()
        self.manager = manager or SessionManager()
        self._history: list[RunRecord] = []
        self._pedal_collection: tuple[
            TaskInfo, str, dict[str, bool] | None
        ] | None = None
        #: run_seq of the newest outcome already surfaced as an alert.
        self._seen_seq = 0

    # -- session lifecycle -------------------------------------------------------

    def ensure_session(self, rig: str | None, sim: bool) -> None:
        """Make the daemon match ``(rig, sim)``; visualization is independent."""
        self.manager.ensure(rig, sim)

    def session_view(self) -> SessionView:
        return self.manager.view()

    def stop_session(self) -> bool:
        """Stop idle hardware services until an explicit session restart."""
        if not self.manager.stop_session():
            return False
        with self._lock:
            self._pedal_collection = None
        _log_event("session services stopped")
        return True

    def restart_session(self, rig: str | None, sim: bool) -> bool:
        """Reload hardware configuration without automatically starting a run."""
        if not self.manager.restart_session(rig, sim):
            return False
        with self._lock:
            self._seen_seq = 0  # A new daemon starts its outcome counter at one.
        _log_event(f"session services restarted · rig={rig}")
        return True

    # -- run state -----------------------------------------------------------------

    def active(self) -> RunRecord | None:
        view = self.manager.view()
        if not view.run_active:
            return None
        started = (
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(view.run_started_ts))
            if view.run_started_ts
            else "—"
        )
        return RunRecord(
            run_id=f"{view.run_id or '?'}#{view.run_seq}",
            task=view.task or "?",
            phase=view.phase or "?",
            rig=view.rig or "?",
            started_wall=started,
            status="stopping" if view.state == "saving" else "running",
        )

    def history(self) -> list[RunRecord]:
        with self._lock:
            return list(self._history)

    def collection_status(self) -> CollectionStatus | None:
        """Live state of the active run, or ``None`` when idle."""
        view = self.manager.view()
        if view.state == "saving":
            if view.phase == "home_pose":
                return CollectionStatus("saving", "stopping home-pose control…")
            return CollectionStatus(
                "saving", "saving episode — finalizing the video encode (can take a while)…"
            )
        if view.state == "collection":
            beat = _last_heartbeat(view.log_path)
            return CollectionStatus(
                "running", beat or "recording — the episode saves when you press Stop."
            )
        if view.state == "eval":
            return CollectionStatus("running", "policy rollout recording in progress.")
        if view.state == "skill":
            return CollectionStatus("running", "skill replay in progress.")
        if view.state == "home_pose":
            return CollectionStatus(
                "running", "home-pose control active — position the followers, then save."
            )
        return None

    def take_alert(self) -> dict | None:
        """Return the newest not-yet-surfaced run outcome as a one-shot alert.

        Outcomes are sequenced by the daemon (``last_outcome.run_seq``); each is
        surfaced exactly once and appended to the history.
        """
        view = self.manager.view()
        outcome = view.last_outcome
        if not outcome:
            return None
        seq = int(outcome.get("run_seq") or 0)
        with self._lock:
            if seq <= self._seen_seq:
                return None
            self._seen_seq = seq
            ok = outcome.get("outcome") in _OK_OUTCOMES
            detail = str(outcome.get("detail") or outcome.get("outcome") or "run ended")
            self._history.append(
                RunRecord(
                    run_id=f"{view.run_id or '?'}#{seq}",
                    task=str(outcome.get("task") or "?"),
                    phase=str(outcome.get("phase") or "?"),
                    rig=view.rig or "?",
                    started_wall=time.strftime("%Y-%m-%d %H:%M:%S"),
                    status=str(outcome.get("outcome") or "?"),
                )
            )
            _log_event(f"run ended: {outcome.get('outcome')} · {detail}")
            fault = outcome.get("arm_fault")
            kind = (
                "warning" if outcome.get("outcome") == "unsuccessful" or (
                    isinstance(fault, dict) and fault.get("reason")
                )
                else "info" if ok
                else "error"
            )
            return {
                "kind": kind,
                "phase": outcome.get("phase"),
                "outcome": outcome.get("outcome"),
                "run_id": f"{seq}",
                "detail": detail,
                "error": outcome.get("error"),
                "skill": outcome.get("skill"),
                "tail": (
                    self.manager.log_tail(_ERROR_TAIL_LINES) if kind == "error" else None
                ),
            }

    # -- launch / stop ---------------------------------------------------------------

    def _check_launchable(self, rig: str, switching: bool = False) -> None:
        """Raise a ``RuntimeError`` describing why nothing can launch right now.

        ``switching`` skips only the run-active refusal: an atomic switch stops
        the current run itself (daemon-side), so an active run is expected.
        """
        view = self.manager.view()
        if view.run_active and not switching:
            raise RuntimeError(
                "a run is still active (recording or saving its episode) — stop it "
                "and wait for it to finish first (or switch, which does both)"
            )
        if view.state == "zeroing_force":
            raise RuntimeError("Wait for force sensor zeroing to finish before starting a run")
        if view.state == "moving_home":
            raise RuntimeError("Wait for Go home to finish or stop it before starting a run")
        if view.state == "down":
            raise RuntimeError(
                "the session daemon is not running — check the Logs tab (or Reset "
                "services) and try again"
            )
        if view.state == "starting":
            raise RuntimeError("the session is still starting (arms coming up) — try again shortly")
        if view.rig and rig and view.rig != rig:
            raise RuntimeError(
                f"the session holds rig {view.rig!r} but {rig!r} is selected — wait "
                "for the session to restart onto the new rig, then launch"
            )

    def launch(
        self, task: TaskInfo, phase: str, rig: str = "bimanual",
        policy: str | None = None, host: str | None = None, port: int | None = None,
        control_enabled: dict[str, bool] | None = None,
        switch: bool = False,
        ignore_policy_gripper: bool = False,
        launch: dict | None = None,
    ) -> None:
        """Ask the daemon to start ``phase`` for ``task``; raises on a refusal.

        The daemon composes ``task=<name>`` itself (validating it), hands the
        phase's coefficients to the arms, and spawns the real consumer — the same
        node the CLI runs. ``rig`` is the *session's* rig; a mismatch means the
        session needs a restart (surfaced, not silently absorbed). ``policy`` /
        ``host`` / ``port`` (eval only) override the ``policy`` group selection
        and ``policy.host`` / ``policy.port`` for this run; None keeps the
        task's policy config. ``control_enabled`` overrides each selected arm's
        configured control flag for this run only. ``switch`` sends an atomic
        switch instead: the daemon stops any active run (its episode saves) and
        starts this one the moment the session is idle.
        """
        if phase not in PHASES:
            raise ValueError(f"unknown phase {phase!r} (expected one of {PHASES})")
        self._check_launchable(rig, switching=switch)
        send = self.manager.switch_run if switch else self.manager.start_run
        if not send(
            phase, task.name, policy=policy, host=host, port=port,
            control_enabled=control_enabled,
            ignore_policy_gripper=bool(ignore_policy_gripper and phase == "eval"),
            launch=launch if phase == "eval" else None,
        ):
            raise RuntimeError("could not reach the session daemon — see the Logs tab")
        detail = ""
        if ignore_policy_gripper and phase == "eval":
            detail += " · policy gripper ignored"
        if policy is not None or host is not None or port is not None:
            detail = (
                f" · policy {policy or 'config-type'}"
                f" @ {host or 'config-host'}:{port or 'config-port'}"
            )
        if launch is not None and phase == "eval":
            label = "rollout profile" if launch.get("continuous") else "skill"
            detail += f" · {label} {launch['skill']}"
        if control_enabled is not None:
            controlled = [side for side, enabled in control_enabled.items() if enabled]
            detail += f" · control {', '.join(controlled) if controlled else 'none'}"
        verb = "switch to" if switch else "launch"
        _log_event(f"{verb} {phase} · task={task.name} · rig={rig}{detail}")

    def launch_skill(
        self,
        skill: str,
        rig: str,
        *,
        task: str,
        control_enabled: dict[str, bool] | None = None,
        switch: bool = False,
    ) -> None:
        """Ask the daemon to repeat a taught skill; raises on a refusal.

        ``task`` is resolved from the skill's teaching provenance by the UI. The
        daemon composes it so the replay is recorded with that task's observation
        schema and stored under that task in Storage. A task-configured reset may
        deliberately use a skill taught under a separate reset-demo task.
        ``switch`` and ``control_enabled`` make this same primitive usable from
        both eval and collection controls.
        """
        self._check_launchable(rig, switching=switch)
        send = self.manager.switch_run if switch else self.manager.start_run
        if not send(
            "skill",
            task,
            skill=skill,
            control_enabled=control_enabled,
        ):
            raise RuntimeError("could not reach the session daemon — see the Logs tab")
        controlled = ""
        if control_enabled is not None:
            sides = [side for side, enabled in control_enabled.items() if enabled]
            controlled = f" · control {', '.join(sides) if sides else 'none'}"
        verb = "switch to" if switch else "launch"
        _log_event(
            f"{verb} skill · {skill} · task={task} · rig={rig}{controlled}"
        )

    def reset_and_collect(
        self,
        task: TaskInfo,
        reset_skill: str,
        rig: str,
        *,
        control_enabled: dict[str, bool] | None = None,
    ) -> None:
        """Run ``reset_skill`` and start collection only after clean completion."""
        self._check_launchable(rig)
        if not self.manager.reset_and_collect(
            task.name,
            reset_skill,
            control_enabled=control_enabled,
        ):
            raise RuntimeError("could not reach the session daemon — see the Logs tab")
        controlled = ""
        if control_enabled is not None:
            sides = [side for side, enabled in control_enabled.items() if enabled]
            controlled = f" · control {', '.join(sides) if sides else 'none'}"
        _log_event(
            f"launch reset+collect · {reset_skill} → collection · "
            f"task={task.name} · rig={rig}{controlled}"
        )

    def stop_active(self) -> bool:
        """Ask the daemon to stop the active run or home move."""
        ok = self.manager.stop_run()
        if ok:
            _log_event("stop requested")
        return ok

    def cancel_eval(self, run_id: str, run_seq: int, launch_id: str) -> bool:
        """Stop only the displayed episode and exclude its launch from review."""
        return self.manager.send({"cmd": "cancel_eval", "run_id": run_id,
                                  "run_seq": run_seq, "launch_id": launch_id})

    def set_eval_success(self, success: bool) -> bool:
        """Label the active eval without stopping it."""
        ok = self.manager.set_eval_success(success)
        if ok:
            _log_event(f"eval marked {'success' if success else 'failure'}")
        return ok

    def configure_pedal_collection(
        self,
        task: TaskInfo | None,
        rig: str,
        control_enabled: dict[str, bool] | None = None,
    ) -> None:
        """Set the collection launch selected by the dashboard for the pedal.

        This is process-local operator intent, not daemon state.  The hardware
        listener reads it only when the session is idle; an active or queued run
        always turns the same tap into the universal daemon ``stop`` command.
        """
        target = None
        if task is not None:
            controls = (
                None
                if control_enabled is None
                else {str(side): bool(value) for side, value in control_enabled.items()}
            )
            target = (task, rig, controls)
        with self._lock:
            self._pedal_collection = target

    def handle_pedal_tap(self) -> str:
        """Toggle selected collection, with stop taking priority over start.

        Returns the chosen action for diagnostics/tests.  ``stop`` covers every
        daemon run phase (collection, eval, skill, and home pose), saving an
        in-progress recorded episode through the ordinary shutdown path.
        """
        view = self.manager.view()
        if view.run_active or view.pending is not None or view.state == "moving_home":
            self.stop_active()
            return "stop"

        with self._lock:
            target = self._pedal_collection
        if target is None or view.state != "viewing":
            return "ignored"

        task, rig, control_enabled = target
        try:
            self.launch(
                task,
                "collection",
                rig,
                control_enabled=control_enabled,
            )
        except RuntimeError as exc:
            log.warning("foot pedal collection start refused: %s", exc)
            return "ignored"
        return "collection"

    def handle_pedal_restart(self) -> str:
        """Stop/save the active run and start it again with the same settings."""
        if not self.manager.view().run_active:
            return "ignored"
        restart = getattr(self.manager, "restart_run", None)
        if restart is None or not restart():
            return "ignored"
        _log_event("pedal reset requested — run will restart after cleanup…")
        return "restart"

    # Backwards-compatible name for callers bound before short/long presses.
    handle_pedal_double_tap = handle_pedal_restart

    def handle_pedal_short_press(self) -> str:
        """Eval: Success, then the next episode. Otherwise start/stop (tap)."""
        view = self.manager.view()
        if _pedal_eval_context(view):
            return self._pedal_eval_outcome(view, success=True)
        return self.handle_pedal_tap()

    def handle_pedal_long_press(self) -> str:
        """Eval: Failure, then the next episode. Otherwise restart the active run."""
        view = self.manager.view()
        if _pedal_eval_context(view):
            return self._pedal_eval_outcome(view, success=False)
        return self.handle_pedal_restart()

    def _pedal_eval_outcome(self, view: SessionView, *, success: bool) -> str:
        """Label the eval the operator is watching, then start the next episode.

        Ported from jeju's pedal: a running rollout is labelled, stopped and
        saved, and the same eval starts again; between episodes the press
        relabels the episode the last rollout saved (if any) and starts the
        next one. Every command names the daemon's ``run_seq`` so a press can
        never act on a later episode than the one it was made for.
        """
        label = "success" if success else "failure"
        if view.pending is not None:
            _log_event("pedal ignored — the next episode is already queued")
            return "ignored"
        active = view.state == "eval"
        started = view.run_started_ts
        if active and started is not None and time.time() - started < PEDAL_EVAL_START_GRACE_S:
            _log_event("pedal ignored — this eval episode is still starting")
            return "ignored"
        commands = []
        saved = view.eval_saved_episode or {}
        if active or saved.get("run_seq") == view.run_seq:
            commands.append({
                "cmd": "set_eval_success", "success": success, "run_seq": view.run_seq,
            })
        commands.append({"cmd": "next_episode", "run_seq": view.run_seq})
        for command in commands:
            if not self.manager.send(command):
                _log_event("pedal ignored — could not reach the session daemon")
                return "ignored"
        labelled = len(commands) == 2
        _log_event(
            f"pedal {'eval marked ' + label + ', ' if labelled else ''}next episode starting"
        )
        return label if labelled else "next"

    def reconnect_arm(self, side: str) -> bool:
        """Ask the daemon to replace one arm node now (fresh RDK connection)."""
        ok = self.manager.reconnect_arm(side)
        if ok:
            _log_event(f"reconnect requested for arm {side}")
        return ok

    def command_gripper(self, side: str, action: str) -> bool:
        """Ask the daemon to close, open, or home one idle follower gripper."""
        ok = self.manager.command_gripper(side, action)
        if ok:
            _log_event(f"gripper {action} requested for arm {side}")
        return ok

    def zero_ft_sensors(self, *, unloaded: bool) -> bool:
        """Request a two-arm tare. The daemon publishes the outcome separately."""
        ok = self.manager.zero_ft_sensors(unloaded=unloaded)
        if ok:
            _log_event("force sensor zero requested for both arms")
        return ok

    def move_home(self, side: str, task: str) -> bool:
        """Ask the daemon to move one idle arm to ``task``'s home pose."""
        ok = self.manager.move_home(side, task)
        if ok:
            _log_event(f"{task} home requested for arm {side}")
        return ok

    def respawn_camera(self, name: str) -> bool:
        """Ask the daemon to replace one camera node now (skip the retry pacing)."""
        ok = self.manager.respawn_camera(name)
        if ok:
            _log_event(f"respawn requested for camera {name}")
        return ok

    def stop_factr_servers(self) -> bool:
        """Ask the daemon to stop the FACTR-Server processes (leaders de-energize)."""
        ok = self.manager.stop_factr()
        if ok:
            _log_event("FACTR server stop requested")
        return ok

    def restart_factr_servers(self) -> bool:
        """Ask the daemon to gracefully replace only the FACTR services."""
        ok = self.manager.restart_factr()
        if ok:
            _log_event("FACTR-only restart requested")
        return ok

    def enable_leader_torque(self, side: str | None = None) -> bool:
        """Ask the daemon to energize one or every FACTR leader."""
        ok = self.manager.enable_leader_torque(side)
        if ok:
            target = side or "all"
            _log_event(f"leader torque enable requested · {target}")
        return ok

    def disable_leader_torque(self, side: str | None = None) -> bool:
        """Ask the daemon to de-energize one or every FACTR leader."""
        ok = self.manager.disable_leader_torque(side)
        if ok:
            target = side or "all"
            _log_event(f"leader torque disable requested · {target}")
        return ok

    def enable_force_feedback(self, side: str | None = None) -> bool:
        """Ask the daemon to enable force feedback on one or every leader."""
        ok = self.manager.enable_force_feedback(side)
        if ok:
            target = side or "all"
            _log_event(f"force feedback enable requested · {target}")
        return ok

    def disable_force_feedback(self, side: str | None = None) -> bool:
        """Ask the daemon to disable force feedback on one or every leader."""
        ok = self.manager.disable_force_feedback(side)
        if ok:
            target = side or "all"
            _log_event(f"force feedback disable requested · {target}")
        return ok

    def enable_leaders(self, task: str) -> bool:
        """Enable all FACTR torque terms with the selected task's null space."""
        ok = self.manager.enable_leaders(task)
        if ok:
            _log_event(f"task leader enable requested · task={task}")
        return ok

    def disable_leaders(self) -> bool:
        """Ramp all FACTR leaders down and clear auxiliary torque targets."""
        ok = self.manager.disable_leaders()
        if ok:
            _log_event("task leader disable requested · all")
        return ok

    def reset(self) -> None:
        """Stop any active run and clear the history — a clean slate."""
        view = self.manager.view()
        if view.run_active:
            self.manager.stop_run()
        with self._lock:
            self._history.clear()


# ---------------------------------------------------------------------------
# Viewer events and daemon-log helpers
# ---------------------------------------------------------------------------


def reset_viewer() -> None:
    """Clear transient overlays in the independent Viser consumer."""
    from ..viser.service import service_if_started

    service = service_if_started()
    if service is not None:
        service.send({"kind": "reset"})
    _log_event("services reset — viewers returned to idle")


def _log_event(message: str) -> None:
    """Forward UI lifecycle events without making the dashboard a data emitter."""
    from ..viser.service import service_if_started

    service = service_if_started()
    if service is not None:
        service.log_event(message)


def _log_tail(path: str | None, n: int = _ERROR_TAIL_LINES) -> str | None:
    """Last ``n`` lines of a log file (for surfacing an error), or ``None``."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, errors="replace") as f:
            lines = f.readlines()
    except OSError:
        return None
    return "".join(lines[-n:]).strip() or None


def _last_heartbeat(path: str | None) -> str | None:
    """The collection loop's most recent status line (for the live status panel).

    The loop logs a beat every ~2s — "recording (N frames …)" or a loud
    "NO frames recorded …" warning naming the stuck stream. The consumer's output
    lands in the session daemon's log, so surfacing it verbatim tells the operator
    whether frames are actually flowing.
    """
    tail = _log_tail(path, n=12)
    if not tail:
        return None
    for line in reversed(tail.splitlines()):
        marker = "collection: "
        pos = line.find(marker)
        if pos != -1:
            return line[pos + len(marker):].strip() or None
    return None
