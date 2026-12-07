"""Drive the session daemon from the dashboard.

The dashboard owns one long-lived **session daemon** (see
:mod:`dual_flexiv_control.session`) via :class:`~.session.SessionManager`: the
daemon holds the arms + cameras for the dashboard's whole lifespan and runs the
viewing, collection, eval, skill, and home-pose modes. This module is the glue:

* :class:`RunRegistry` — the UI-facing facade: launch/stop are JSON commands to
  the daemon; run state, outcomes, and alerts come from its ``session.json``.
The primary viewer is now the independent :mod:`dual_flexiv_control.viser`
``ProcessNode``.  It discovers and consumes the producer streams itself at 3 Hz;
this UI facade neither reads telemetry nor owns the viewer's polling loop.  The
old :class:`SessionMirror` remains below only as a deprecated Rerun compatibility
implementation and is never constructed by :class:`RunRegistry`.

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
from importlib import import_module

import numpy as np
from .session import RUN_STATES
from .session import SessionManager
from .session import SessionView
from .tasks import TaskInfo

log = logging.getLogger(__name__)


class _LazyModule:
    """Keep deprecated Rerun code importable without loading it in the dashboard."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._module = None

    def _load(self):
        if self._module is None:
            self._module = import_module(self._name)
        return self._module

    def __getattr__(self, name):
        return getattr(self._load(), name)


rr = _LazyModule("rerun")
blueprints = _LazyModule("dual_flexiv_control.dashboard.blueprints")
robot_view = _LazyModule("dual_flexiv_control.dashboard.robot_view")

PHASES = ("collection", "eval", "skill", "home_pose")

#: Deprecated Rerun compatibility mirror rate. Primary Viser uses the same rate.
_MIRROR_HZ = 3.0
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
    return not view.run_active and bool(getattr(view, "eval_next", False))


#: Outcomes that read as success (toast) vs failure (modal popup with a log tail).
#: A run ended by an arm leaving control is neither: the daemon names the cause
#: (``last_outcome.arm_fault``), which reads as a warning toast with no log.
_OK_OUTCOMES = frozenset({"saved", "finished", "stopped"})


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

    def restart_mirror(self) -> None:
        """Deprecated compatibility alias: restart both visualization services."""
        from ..plotly_dash.service import restart_service as restart_plots
        from ..viser.service import restart_service

        restart_service()
        restart_plots()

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
                "warning" if isinstance(fault, dict) and fault.get("reason")
                else "info" if ok
                else "error"
            )
            return {
                "kind": kind,
                "phase": outcome.get("phase"),
                "outcome": outcome.get("outcome"),
                "run_id": f"{seq}",
                "detail": detail,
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
        """Ask the daemon to stop the active run (non-blocking; episode saves)."""
        ok = self.manager.stop_run()
        if ok:
            _log_event("stop requested — run winding down…")
        return ok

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
        if view.run_active or view.pending is not None:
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

    def start_factr_servers(self) -> bool:
        """Ask the daemon to launch the FACTR-Server processes (countdown first)."""
        ok = self.manager.start_factr()
        if ok:
            _log_event("FACTR delayed server launch requested")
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

    def enable_grav_comp(self, side: str | None = None) -> bool:
        """Ask the daemon to energize one or every FACTR leader."""
        ok = self.manager.enable_grav_comp(side)
        if ok:
            target = side or "all"
            _log_event(f"leader torque enable requested · {target}")
        return ok

    def disable_grav_comp(self, side: str | None = None) -> bool:
        """Ask the daemon to de-energize one or every FACTR leader."""
        ok = self.manager.disable_grav_comp(side)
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
# Rerun helpers
# ---------------------------------------------------------------------------


def log_welcome() -> None:
    """Idle README shown before the session comes up (paired with the welcome blueprint)."""
    md = (
        "# dual-flexiv experiments\n\n"
        "The session daemon is starting: arms connect read-only and stream live "
        "telemetry here (**viewing**). Pick a **rig** and a **task** on the left, "
        "then launch **Collection** (one teleop demo) or **Eval** (one policy "
        "rollout). Each launch runs a **single episode**."
    )
    rr.log(blueprints.README, rr.TextDocument(md, media_type=rr.MediaType.MARKDOWN), static=True)


def reset_viewer() -> None:
    """Clear transient overlays in the independent Viser consumer."""
    from ..viser.service import service_if_started

    service = service_if_started()
    if service is not None:
        service.send({"kind": "reset"})
    if rr._module is not None:  # explicitly launched deprecated backend
        rr.send_blueprint(blueprints.welcome_blueprint())
        log_welcome()
    _log_event("services reset — viewers returned to idle")


_MODE_READMES = {
    "viewing": (
        "_**Viewing** — arms connected read-only; live proprio, FACTR leaders, and "
        "the 3D scene stream with no control of any kind._"
    ),
    "collection": "_**Collection** — teleop demo recording; live mirror of the run._",
    "eval": (
        "_**Eval** — recorded policy rollout; purple ghost = the policy's horizon target._"
    ),
    "skill": "_**Skill** — teach-and-repeat replay; purple ghost = the skill's end pose._",
    "home_pose": "_**Home pose** — leader control is active; no episode is recording._",
    "saving": "_**Saving** — finalizing the episode's video encode…_",
}


def _log_mode_readme(state: str, task: str | None) -> None:
    title = f"# {task}" if task else "# dual-flexiv experiments"
    body = _MODE_READMES.get(state, "")
    rr.log(
        blueprints.README,
        rr.TextDocument(f"{title}\n\n{body}", media_type=rr.MediaType.MARKDOWN),
        static=True,
    )


def _log_event(message: str) -> None:
    """Forward UI lifecycle events without making the dashboard a data emitter."""
    from ..viser.service import service_if_started

    service = service_if_started()
    if service is not None:
        service.log_event(message)
    if rr._module is not None:  # explicitly launched deprecated backend
        rr.log(blueprints.EVENTS, rr.TextLog(message, level="INFO"))


def _style_eef_pos_series(sides) -> None:
    """Name + colour the TCP-position x/y/z series once (static styling).

    ``eef_pos`` logs three scalars per arm; logging a static ``SeriesLines`` with
    ``names`` makes the plot legend read x/y/z (in the classic axis colours) instead
    of anonymous indices. Static so it applies for the whole recording, set once.
    """
    for side in sides:
        rr.log(
            blueprints.proprio_path("eef_pos", side),
            rr.SeriesLines(
                names=list(blueprints.EEF_POS_COMPONENTS), colors=blueprints.EEF_POS_COLORS
            ),
            static=True,
        )


def _style_policy_comm_series() -> None:
    """Name + colour the policy-server comm series once (static styling)."""
    for series, color in zip(blueprints.POLICY_COMM_SERIES, blueprints.POLICY_COMM_COLORS):
        rr.log(
            blueprints.policy_comm_path(series),
            rr.SeriesLines(names=[series.replace("_", "-")], colors=[color]),
            static=True,
        )
    rr.log(
        blueprints.POLICY_LATENCY_PATH,
        rr.SeriesPoints(names=["round trip (ms)"], colors=[[180, 120, 240]]),
        static=True,
    )


def _log_policy_comm(state: dict, t0_ns: int, now_t: float) -> None:
    """Mirror new policy-server comm events into the metrics recording.

    Reads the eval run's ``eval/policy_comm`` stream (None outside eval runs) and
    logs each not-yet-surfaced event at its TRUE position on the viewer timeline
    (the ring's per-sample monotonic timestamps share the mirror's clock):
    cumulative sent/received/error counters, a 0/1 in-flight square wave between
    a send and its response, and a round-trip latency point per completed
    request. ``state`` persists across ticks (next ring seq to surface +
    counters); the stream disappearing (run over) resets it so the next eval
    starts its counters at zero. Restores the tick's ambient time before
    returning.
    """
    from .arms import read_live_policy_comm
    from ..policy.client import COMM_RECV
    from ..policy.client import COMM_SENT

    comm = read_live_policy_comm()
    if comm is None or comm.n == 0:
        if comm is None and state["next_seq"] > 0:
            state.update(next_seq=0, sent=0, received=0, errors=0)
        return
    # Ring restarted under us (a new run's stream): the newest seq fell BELOW the
    # last surfaced one (next_seq - 1; equal just means nothing new yet).
    if int(comm.seq[-1]) + 1 < state["next_seq"]:
        state.update(next_seq=0, sent=0, received=0, errors=0)
    fresh = comm.seq >= state["next_seq"]
    if not fresh.any():
        return
    for row, ev_t_ns in zip(comm.data[fresh], comm.t_ns[fresh]):
        kind, elapsed_s = float(row[0]), float(row[2])
        rr.set_time("elapsed", duration=max(0.0, (int(ev_t_ns) - t0_ns) / 1e9))
        if kind == COMM_SENT:
            state["sent"] += 1
            rr.log(blueprints.policy_comm_path("sent"), rr.Scalars([state["sent"]]))
            rr.log(blueprints.policy_comm_path("in_flight"), rr.Scalars([1.0]))
            continue
        ok = kind == COMM_RECV
        counter = "received" if ok else "errors"
        state[counter] += 1
        rr.log(blueprints.policy_comm_path(counter), rr.Scalars([state[counter]]))
        rr.log(blueprints.policy_comm_path("in_flight"), rr.Scalars([0.0]))
        if ok:
            rr.log(blueprints.POLICY_LATENCY_PATH, rr.Scalars([elapsed_s * 1000.0]))
    state["next_seq"] = int(comm.seq[-1]) + 1
    rr.set_time("elapsed", duration=now_t)  # back to the tick's ambient time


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


# ---------------------------------------------------------------------------
# FACTR leaders (REAL, read-only -> Rerun): live leader joint positions
# ---------------------------------------------------------------------------


def _factr_leader_sides() -> list[str]:
    """The configured leader sides, or empty if no FACTR config composes."""
    from .arms import configured_leader_sides

    try:
        return configured_leader_sides()
    except Exception as exc:  # noqa: BLE001 - no/invalid FACTR config -> skip leaders
        _log_event(f"FACTR leaders unavailable: {exc}")
        return []


def _log_factr_leaders(sides: list[str], errored: set[str]) -> dict:
    """Read each leader's ``factr/<side>`` stream; log joints (``q``) + gripper (``grip``).

    The SAME shared-memory samples the control loop converts into setpoints (one
    source of truth — the viewer can never show leader motion control isn't
    seeing). Per-side tolerant: a stale/absent stream (leader server down, or no
    running producer) is logged once and skipped, leaving its row empty; it is
    picked back up automatically once fresh samples flow again. Each sample is a
    flat ``DoF+1`` vector — arm joints then a trailing gripper scalar.

    Returns ``{side: joint_pos}`` for every fresh leader this tick, so the caller
    can reuse the samples (e.g. to render the commanded-teleop ghost).
    """
    from .arms import read_live_leader

    fetched: dict = {}
    for side in sides:
        jp = read_live_leader(side)
        if jp is None or jp.size == 0:
            if side not in errored:
                errored.add(side)
                _log_event(f"FACTR {side} leader not streaming (server down or stale)")
            continue
        if side in errored:
            errored.discard(side)
            _log_event(f"FACTR {side} leader streaming again")
        fetched[side] = jp
        arm = jp[:-1] if jp.shape[0] > 1 else jp
        rr.log(blueprints.factr_path("q", side), rr.Scalars(arm.tolist()))
        rr.log(blueprints.factr_path("grip", side), rr.Scalars([float(jp[-1])]))
    return fetched


def _ghost_configs(leader_samples: dict) -> dict:
    """Return the legacy leader ghost in canonical DFC/Rizon coordinates."""
    return {
        side: np.asarray(jp, dtype=float)[:7]
        for side, jp in leader_samples.items()
    }


def _factr_configs(leader_samples: dict) -> dict:
    """Return fresh calibrated FACTR-URDF configs for the current leader model.

    ``model_q_rad`` is the raw Dynamixel pose after the FACTR mechanism's signs,
    offsets, and wrapping have placed it in the actual URDF's joint coordinates.
    There is deliberately no DFC-coordinate fallback: without a fresh model pose,
    the native FACTR leader must disappear instead of showing a plausible but
    incorrect pose.
    """
    from ..interfaces.factr import factr_telemetry_stream_name
    from .arms import _read_live_stream_sample
    from .arms import factr_max_age_s

    configs = {}
    for side in leader_samples:
        sample = _read_live_stream_sample(
            factr_telemetry_stream_name(side, "model_q_rad"),
            None,
            max_age_s=factr_max_age_s(),
        )
        if sample is None:
            continue
        model_q = np.asarray(sample[0], dtype=float).reshape(-1)
        if model_q.size < 7 or not np.all(np.isfinite(model_q[:7])):
            continue
        configs[side] = model_q[:7]
    return configs


# ---------------------------------------------------------------------------
# The persistent session mirror (shared memory + FACTR -> Rerun; never touches robots)
# ---------------------------------------------------------------------------


#: Proprio streams the mirror follows into the metrics plots. Maps the published
#: stream suffix (``<side>/<suffix>``) to the blueprint row; ``eef`` is a 7-vector
#: pose whose position part feeds the ``eef_pos`` row.
_VIEW_STREAMS = (
    ("q", "q", None),
    ("dq", "dq", None),
    ("tau", "tau", None),
    ("tau_ext", "tau_ext", None),
    ("tau_interact", "tau_interact", None),
    ("ft_sensor_raw", "ft_sensor_raw", None),
    ("wrench", "wrench", None),
    ("eef_vel", "eef_vel", None),
    ("eef", "eef_pos", 3),  # pose [x y z qw qx qy qz] -> position row
)


def _layout_key(view: SessionView) -> tuple:
    """What determines the viewer layout: the mode family + the active task.

    A queued switch (``view.pending``) jumps straight to the TARGET phase's
    layout, so the whole transition (stopping → saving → idle gap → new run)
    flips the viewer exactly once — the session passes through ``viewing`` for
    a second or two between the runs, and keying on the raw state would flash
    the viewing layout in the middle. ``saving`` keeps its run's layout
    (``view.phase`` stays set); ``down`` and ``starting`` share the welcome
    screen.
    """
    if view.pending:
        phase = view.pending.get("phase") or "collection"
        label = (
            view.pending.get("skill") if phase == "skill" else view.pending.get("task")
        )
        return ("collection" if phase == "home_pose" else phase, label)
    if view.state in RUN_STATES:
        phase = view.phase or "collection"
        return ("collection" if phase == "home_pose" else phase, view.task)
    if view.state == "viewing":
        return ("viewing", None)
    return ("welcome", None)


def _send_layout(view: SessionView) -> None:
    kind, task = _layout_key(view)
    if kind == "welcome":
        rr.send_blueprint(blueprints.welcome_blueprint())
        log_welcome()
        return
    rr.send_blueprint(blueprints.for_phase(kind, task))
    # While a switch is pending the README follows the target layout too — the
    # transient saving/viewing states mid-switch would otherwise caption the
    # new mode's layout with the old mode's text.
    _log_mode_readme(kind if view.pending else view.state, task)


def activate_metrics_view(view: SessionView) -> None:
    """Compatibility hook; Viser follows ``session.json`` without UI authority."""
    if rr._module is not None:  # explicitly launched deprecated backend
        _send_layout(view)


class SessionMirror:
    """One background thread mirroring the live system into the metrics viewer.

    All real data, read-only, all from shared memory: arm proprio + status
    (published by the session's idle or controlling arms), FACTR leaders from
    their ``factr/<side>`` streams (the SAME samples the control loop converts
    into setpoints — the ghost always shows exactly what teleop would command),
    the 3D robot scene (solid = measured ``<side>/q``, translucent =
    commanded-teleop ghost, purple = eval prediction from
    ``eval/<side>/q_horizon`` — endpoint ghost plus full joint-path FK trace — or
    ``eval/<side>/eef_horizon`` — a predicted-EEF trace). A stream nobody publishes
    leaves its row empty and
    its arm still — the viewer never shows motion the system isn't making. It
    also switches the viewer layout + README whenever the session's mode
    changes, so VIEWING/COLLECTION/EVAL each get their blueprint without any
    per-run emitter threads.
    """

    def __init__(self, manager: SessionManager) -> None:
        self._manager = manager
        self._lock = threading.Lock()
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._run, args=(self._stop,), name="dfc-session-mirror", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            if self._stop is not None:
                self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._stop, self._thread = None, None

    def restart(self) -> None:
        """Fresh thread: re-reads the composed config (rig change) + re-caches the
        Rerun recording handles (Reset services)."""
        self.stop()
        self.start()

    def _run(self, stop: threading.Event) -> None:
        try:
            self._run_inner(stop)
        except Exception:  # noqa: BLE001 - a broken mirror must not look like a broken run
            log.exception("session mirror died (the session itself is unaffected)")
            _log_event("live view stopped unexpectedly — the session continues; see dashboard logs")

    def _run_inner(self, stop: threading.Event) -> None:
        from .arms import read_live_horizon_eef
        from .arms import read_live_horizon_q
        from .arms import read_live_horizon_q_trajectory
        from .arms import read_live_stream

        dt = 1.0 / _MIRROR_HZ
        _style_eef_pos_series(blueprints.SIDES)
        _style_policy_comm_series()
        factr_sides = _factr_leader_sides()
        factr_errored: set[str] = set()
        live_q: dict = {}      # last-known real measured q per side
        live_eef: dict = {}    # last-known measured TCP position [x y z] per side
        horizon_q: dict = {}      # eval horizon-end q target per side
        horizon_q_paths: dict = {} # full per-step joint path from the latest inference
        horizon_eef: dict = {}    # eval horizon-end TCP position (cartesian kinds)
        # Policy-server comm mirroring (eval runs only): next ring seq to surface
        # + the cumulative packet counters plotted below the robot metrics.
        comm_state = {"next_seq": 0, "sent": 0, "received": 0, "errors": 0}
        plot_every = max(1, round(_MIRROR_HZ / 5.0))   # mirror plots ~5 Hz (each read attaches shm)
        state_every = max(1, round(_MIRROR_HZ))        # poll session.json ~1 Hz
        layout_key: tuple | None = None
        step = 0
        # Anchor the viewer timeline to the wall clock (monotonic), NOT step*dt: an
        # iteration that overruns dt must show up as sparser samples at their true
        # times, never as the timeline lagging further and further behind reality.
        t0_ns = time.monotonic_ns()
        slow_warned = 0.0  # last time (s since t0) a slow-tick warning was logged
        while not stop.is_set():
            t = (time.monotonic_ns() - t0_ns) / 1e9
            rr.set_time("elapsed", duration=t)

            if step % state_every == 0:  # follow the session's mode (layout + README)
                view = self._manager.view()
                key = _layout_key(view)
                if key != layout_key:
                    layout_key = key
                    _send_layout(view)

            if step % plot_every == 0:
                for side in blueprints.SIDES:
                    for suffix, row, take in _VIEW_STREAMS:
                        v = read_live_stream(f"{side}/{suffix}")
                        if v is None:
                            if suffix == "q":
                                live_q.pop(side, None)  # producer gone → freeze this arm
                            elif suffix == "eef":
                                live_eef.pop(side, None)
                            continue
                        vec = np.asarray(v, dtype=float)
                        if take is not None:
                            vec = vec[:take]
                        if suffix == "q" and len(vec) >= 7:
                            live_q[side] = vec[:7]
                        elif suffix == "eef" and len(vec) >= 3:
                            live_eef[side] = vec[:3]  # base-frame TCP position
                        rr.log(blueprints.proprio_path(row, side), rr.Scalars(vec.tolist()))
                    path = read_live_horizon_q_trajectory(side)
                    if path is not None and path.ndim == 2 and path.shape[1] >= 7:
                        joint_path = np.asarray(path[:, :7], dtype=float)
                        horizon_q_paths[side] = joint_path
                        horizon_q[side] = joint_path[-1]
                    else:
                        horizon_q_paths.pop(side, None)
                        h = read_live_horizon_q(side)  # endpoint-only compatibility
                        if h is not None and len(h) >= 7:
                            horizon_q[side] = np.asarray(h, dtype=float)[:7]
                        else:
                            horizon_q.pop(side, None)
                    he = read_live_horizon_eef(side)
                    if he is not None and len(he) >= 3:
                        horizon_eef[side] = np.asarray(he, dtype=float)[:3]
                    else:
                        horizon_eef.pop(side, None)
                _log_policy_comm(comm_state, t0_ns, t)

            leader_samples = (
                _log_factr_leaders(factr_sides, factr_errored) if factr_sides else {}
            )
            # Resolve every tick. The mirror can start just before the viewer binds
            # its recording; caching that initial None would disable pose updates
            # for the lifetime of the thread.
            robot_rec = robot_view.robot_recording()
            if robot_rec is not None:
                real_q = dict(live_q)
                ghost_q = _ghost_configs(leader_samples)
                factr_q = _factr_configs(leader_samples)
                robot_view.update_poses(
                    robot_rec, real_q, ghost_q, t, factr_q=factr_q
                )
                if horizon_q or horizon_eef:
                    robot_view.update_horizon_targets(
                        robot_rec, horizon_q, real_q, t,
                        target_q_paths=horizon_q_paths,
                        target_eef=horizon_eef, real_eef=live_eef,
                    )
                else:
                    robot_view.clear_horizon_targets(robot_rec)
            step += 1
            # Pace to the tick boundary: sleep only the remainder of dt. When an
            # iteration overruns, surface it (throttled) — a slow mirror otherwise
            # just looks like "the viewer is slow" with nothing in the logs.
            tick_s = (time.monotonic_ns() - t0_ns) / 1e9 - t
            if tick_s > 4 * dt and t - slow_warned > 30.0:
                slow_warned = t
                log.warning(
                    "session mirror tick took %.2fs (target %.3fs) — live view is "
                    "updating slower than %.0f Hz",
                    tick_s, dt, _MIRROR_HZ,
                )
            stop.wait(max(0.0, dt - tick_s))
