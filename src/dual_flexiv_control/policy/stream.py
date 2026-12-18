"""``policy.kind=stream``: a rollout driven by an external policy program.

The other policy kinds are *asked* for actions: the eval loop builds an
observation, calls ``infer`` and executes the returned chunk. A streaming policy
inverts that. The program (see ``clients/dfc_policy_client``) runs in its own
process, reads telemetry from shared memory at whatever rate it likes, and
pushes absolute joint-position targets through the :mod:`.stream_gateway`. This
module is the rollout that follows them:

* at the command rate (``brain.rate_hz``, 200 Hz) it posts the next validated
  skill row or the latest streaming target through the usual ActionExecutor.
  It re-posts the previous command when no new target is ready.
* at the task's eval rate (15 Hz) it records one frame, whose action is the
  target in force at that instant, through the unchanged recording hooks.

Continuous skill rollouts start at the measured joint pose and have no frame
limit. The operator owns Stop and the stream watchdogs remain active throughout.
For finite runs the arm can first move to the task home, then holds while the
run waits ``ready_timeout_s`` for a program to connect. The run ends when the
horizon is reached, the operator stops it, the program says ``done``, the
program disconnects, or it goes silent for ``silence_timeout_s`` — in every case
the arm is left holding its last target and the episode recorded so far is
saved. A program that ends with an error (its ``done`` carries ``error``), and a
skill run that ends any way but the skill finishing or the operator stopping
it, is a failed rollout (:attr:`StreamPolicy.failure`): the session reports the
run as failed with that reason.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from functools import partial

import numpy as np

from ..configs import StreamPolicyCfg, is_continuous_skill
from .auto_agent import AutoAgent
from .client import PolicyError
from .client import PolicyUnavailable
from .controller_dispatch import ControllerDispatch
from .stream_gateway import END_DONE
from .stream_gateway import END_ERROR
from .stream_gateway import END_FINISHED
from .stream_gateway import END_STOPPED
from .stream_gateway import StreamGateway
from .stream_gateway import SkillGateway
from .stream_gateway import SkillRefused
from .stream_gateway import socket_path

log = logging.getLogger(__name__)

#: Status heartbeats to the program, so it can see its accepted/rejected counts.
_STATUS_PERIOD_S = 0.5
#: A setpoint posted more than this many command periods after the previous one
#: counts as a slow tick (reported with the run, so a stall is visible afterwards).
_SLOW_TICK_PERIODS = 3.0
#: How long to wait for live measured joint positions before a program may take
#: over (covers the arm controller's start-up after it is handed the robot).
_ORIGIN_TIMEOUT_S = 10.0


class _OriginRefused(PolicyUnavailable):
    """The workspace gate rejected the starting pose before a gateway was created."""


@dataclass(frozen=True)
class StreamSession:
    """What a stream policy needs to know about the run it serves."""

    runtime_dir: str
    run_id: str
    task: str = ""
    """The task's dataset repo id (what protocol v1 calls ``task``)."""
    task_name: str = ""
    """The task's config name (``task=<name>``)."""
    instruction: str = ""
    max_joint_vel: float | None = None
    """The eval phase's joint velocity cap [rad/s]; drives the jump guard."""
    workspace_file: str | None = None
    """The rig's calibration file (table and camera geometry) the
    workspace gate is built from; None when the rig configures none."""
    simulated: bool = False
    mounted_tool_sides: tuple[str, ...] = ()
    dynamic_control: bool = False


class StreamPolicy:
    """The eval loop's handle on the gateway. Never ``infer``-ed."""

    #: Tells :class:`~.loop.EvalLoop` to hand the rollout to :func:`run_stream_rollout`.
    streaming = True

    def __init__(self, cfg, layout, session: StreamSession, home_q: dict | None = None) -> None:
        self.cfg = cfg
        self.layout = layout
        self.session = session
        self.home_q = {
            side: np.asarray(q, dtype=np.float64).ravel()
            for side, q in (home_q or {}).items()
            if side in layout.sides
        }
        self.gateway: StreamGateway | None = None
        self.result: dict | None = None
        self.max_command_gap_s = 0.0
        self.slow_tick_count = 0
        #: ``(frame index, gap ms)`` for the first twelve setpoints posted notably late.
        self.slow_ticks: list = []
        #: ``policy.kind=skills``: dial the skill server instead of listening.
        self.skills = getattr(cfg, "kind", "stream") == "skills"
        #: Why the rollout failed, once it has: the error the program ended with
        #: (``done`` carried one) or, for a skill run, any ending other than the
        #: skill finishing or the operator stopping it. None otherwise.
        self.failure: str | None = None
        for side in layout.sides:
            if layout.field(side) != "q_d":
                raise ValueError(
                    f"policy.kind=stream sends absolute joint positions, but arm {side!r} "
                    f"is controlled by {layout.field(side)!r}; select a qpos controller"
                )

    def infer(self, obs: dict):  # pragma: no cover - guarded by EvalLoop.run
        raise PolicyError("a stream policy is not queried; its program pushes targets")

    @property
    def continuous(self) -> bool:
        return is_continuous_skill(self.cfg)

    def open(self, *, control_sides, gripper_sides, command_rate_hz: float,
             max_duration_s: float | None, origin: dict, before_start=None) -> StreamGateway:
        """Start listening for the program. ``origin`` is what the arm holds now."""
        cfg = self.cfg.stream
        if self.workspace_gate is not None and control_sides:
            if reason := self.workspace_gate.check({side: origin[side] for side in control_sides}):
                raise _OriginRefused(f"workspace gate refused the stream origin: {reason}")
        common = dict(
            sides=list(self.layout.sides),
            dof={side: self.layout.action_dof(side) for side in self.layout.sides},
            home=self.home_q,
            gripper_sides=gripper_sides,
            run_id=self.session.run_id,
            streams_dir=os.path.join(
                os.path.abspath(self.session.runtime_dir), self.session.run_id, "streams"
            ),
            task=self.session.task,
            task_name=self.session.task_name,
            instruction=self.session.instruction,
            policy=str(getattr(self.cfg, "name", "") or ""),
            dry_run=not control_sides,
            dynamic_control=self.session.dynamic_control,
            max_duration_s=max_duration_s,
            command_rate_hz=command_rate_hz,
            max_age_ms=cfg.max_age_ms,
            max_joint_vel=self.session.max_joint_vel if cfg.jump_guard else None,
            jump_margin=cfg.jump_margin,
            jump_window_s=cfg.jump_window_s,
            workspace_gate=self.workspace_gate,
        )
        if self.skills:
            skill = self.cfg.skill
            self.gateway = SkillGateway(
                f"ws://{self.cfg.host}:{int(self.cfg.port)}", skill=skill.name,
                arguments=dict(skill.arguments or {}), commit=skill.commit,
                connect_timeout_s=skill.connect_timeout_s, continuous=self.continuous,
                # A session started before this setting existed can still
                # spawn a fresh eval process with its older config snapshot.
                lookahead_steps=getattr(cfg, "collision_lookahead_steps",
                                        StreamPolicyCfg.collision_lookahead_steps), **common)
        else:
            self.gateway = StreamGateway(socket_path(self.session.runtime_dir), **common)
        try:
            if before_start is None:
                self.gateway.start(origin)
            else:
                self.gateway.start(origin, before_start=before_start)
        except SkillRefused as exc:
            raise PolicyUnavailable(str(exc)) from exc
        except ImportError as exc:
            raise PolicyUnavailable(
                "policy.kind=stream needs the 'websockets' and 'msgpack' packages "
                "(pip install 'dual-flexiv-control[policy]')"
            ) from exc
        return self.gateway

    def _workspace_gate(self, control_sides, joint_limits=None):
        from .workspace_gate import WorkspaceGate, WorkspaceGateError, load_scene

        cfg = self.cfg.stream
        path = self.session.workspace_file
        hardware = bool(control_sides) and not self.session.simulated
        try:
            if not cfg.workspace_gate or not path:
                if hardware:
                    raise WorkspaceGateError("hardware streaming requires an enabled workspace gate "
                                             "and a rig calibration file")
                return None
            scene = load_scene(path)
            if hardware and joint_limits is None:
                raise WorkspaceGateError("workspace gate requires the controller's joint limits")
            # Every arm of the rig is in the model: the ones this run does not
            # command are placed where they are measured (``observe``).
            gate = WorkspaceGate(control_sides or self.layout.sides, scene,
                                 clearance_m=cfg.workspace_clearance_m, joint_limits=joint_limits,
                                 fingertip_table_clearance_m=cfg.workspace_fingertip_table_clearance_m,
                                 rig_sides=list(self.layout.sides))
        except WorkspaceGateError as exc:
            if control_sides:
                raise PolicyUnavailable(f"workspace gate unavailable: {exc}") from exc
            log.warning("stream rollout (dry run): no workspace gate: %s", exc)
            return None
        log.info("stream rollout: workspace gate from %s sha256=%s: %s",
                 path, gate.scene_sha256, gate.coverage)
        return gate

    @property
    def skill_name(self) -> str | None:
        """The single skill requested for a finite launch, if any."""
        if not self.skills or self.continuous:
            return None
        return str(getattr(getattr(self.cfg, "skill", None), "name", "") or "") or None

    @property
    def reported_success(self) -> bool | None:
        """The outcome the program reported with ``done``, if it reported one."""
        gateway = self.gateway
        done = gateway.done if gateway is not None else None
        return None if done is None else done.get("success")

    @property
    def server_metadata(self) -> dict:
        """Recorded with the episode (``policy.server`` in its metadata)."""
        gateway = self.gateway
        if gateway is None:
            return {}
        done = gateway.done or {}
        skill = {}
        if isinstance(gateway, SkillGateway):
            accepted = gateway.accepted_run or {}
            library = (gateway.server_metadata or {}).get("library") or {}
            skill = {"skill": {
                "server": gateway.uri, "name": self.skill_name,
                **{k: accepted[k] for k in ("launch_id", "library_sha", "parameters_sha256",
                                              "agent_mode", "profile", "worker_image") if k in accepted},
                "commit": accepted.get("commit") or library.get("commit"),
                "dirty": library.get("dirty"), "source_sha": accepted.get("source_sha"),
                "arguments": accepted.get("arguments"), "results": gateway.progress,
            }}
        return {
            **skill,
            "stream": {
                "program": gateway.client_name,
                "program_entry": gateway.client_program,
                "accepted_targets": gateway.accepted,
                "rejected_targets": gateway.rejected,
                "late_targets": gateway.late,
                "max_late_ms": round(gateway.max_late_ms, 1),
                "last_reject": gateway.last_reject,
                "reported_success": done.get("success"),
                "note": done.get("note") or None,
                "error": done.get("error"),
                "max_age_ms": gateway.max_age_ms,
                "jump_guard_max_joint_vel": gateway.max_joint_vel,
                "workspace_gate": gateway.workspace_gate is not None,
                "workspace_gate_blocked": gateway.blocked,
                "workspace_calibration_sha256": (
                    gateway.workspace_gate.scene_sha256 if gateway.workspace_gate else None),
                "workspace_coverage": gateway.workspace_gate.coverage if gateway.workspace_gate else {},
                "max_command_gap_ms": round(self.max_command_gap_s * 1e3, 2),
                "slow_command_ticks": self.slow_tick_count,
                **({"lookahead": gateway.lookahead.stats()}
                   if isinstance(gateway, SkillGateway) and gateway.lookahead else {}),
            }
        }

    def close(self) -> None:
        if self.gateway is not None:
            self.gateway.close()
        gate = getattr(self, "workspace_gate", None)
        if gate is not None:
            gate.close()
            self.workspace_gate = None


def build_stream_policy(cfg, layout, *, session: StreamSession | None,
                        home_q: dict | None = None) -> StreamPolicy:
    if session is None:
        raise ValueError("policy.kind=stream needs the run's session context")
    return StreamPolicy(cfg, layout, session, home_q)


def _origin(loop, stop_event) -> tuple[np.ndarray, dict] | None:
    """The action row (and per-side q) the arm is holding as the program takes over.

    After a home move that is the commanded home; otherwise the measured joint
    positions. None only if a stop arrived before a live joint sample did.

    A controlled arm must be publishing *live* positions before this returns:
    the program reads them the moment it connects, and right after a run takes
    control the arm's controller is still starting and the newest reading is
    from before the handover.
    """
    from .loop import joint_sample_is_live  # noqa: PLC0415 - loop imports this module lazily

    layout = loop.layout
    row = np.zeros(layout.dim, dtype=np.float64)
    origin: dict = {}
    deadline = time.monotonic() + _ORIGIN_TIMEOUT_S
    for side in layout.sides:
        dof = layout.action_dof(side)
        q = None if loop.policy.continuous else loop.initial_q.get(side)
        controlled = side in loop.control_arms
        while q is None or controlled:
            samples = loop.brain.latest(f"{side}/q")
            if (
                samples.n and np.all(np.isfinite(samples.newest[:dof]))
                and (joint_sample_is_live(samples) or not controlled)
            ):
                if q is None or (controlled and not loop.policy.session.simulated):
                    q = np.asarray(samples.newest, dtype=np.float64)
                break
            if stop_event.is_set():
                return None
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"no live joint positions on {side}/q within {_ORIGIN_TIMEOUT_S:.0f}s; "
                    "cannot hand the arm to a streaming policy"
                )
            time.sleep(0.01)
        origin[side] = np.asarray(q, dtype=np.float64).ravel()[:dof].copy()
        row[layout.primary_slice(side)] = origin[side]
    return row, origin


def _measured_q(loop, side: str, *, max_age_s=None):
    """``side``'s newest live joint positions, or None (the gate then refuses)."""
    from .loop import MAX_JOINT_SAMPLE_AGE_S, joint_sample_is_live

    samples = loop.brain.latest(f"{side}/q")
    if not joint_sample_is_live(samples, MAX_JOINT_SAMPLE_AGE_S if max_age_s is None else max_age_s):
        return None
    q = np.asarray(samples.newest, dtype=np.float64).ravel()[:loop.layout.action_dof(side)]
    return q if len(q) == loop.layout.action_dof(side) and np.all(np.isfinite(q)) else None


def _home_move_is_clear(loop, stop_event) -> bool:
    """Check the move from where each arm is now to the task home.

    The arm controller opens a run with its own joint-space move (MoveJ) from
    the measured pose to the first setpoint it is sent, which is the task home.
    No program sends that move, so it is put to the gate here, before the home
    is posted. Raises when the gate refuses it; False if a stop arrived first.
    """
    from .loop import joint_sample_is_live  # noqa: PLC0415 - loop imports this module lazily

    deadline = time.monotonic() + loop.initial_pose_timeout_s
    start: dict = {}
    for side, home in loop.initial_q.items():
        while True:
            samples = loop.brain.latest(f"{side}/q")
            if joint_sample_is_live(samples) and np.all(np.isfinite(samples.newest[:home.size])):
                break
            if stop_event.is_set():
                return False
            if time.monotonic() > deadline:
                raise PolicyUnavailable(
                    f"no live joint positions on {side}/q within "
                    f"{loop.initial_pose_timeout_s:.0f}s; the move to the task home cannot be checked"
                )
            time.sleep(0.01)
        start[side] = np.asarray(samples.newest, dtype=np.float64).ravel()[:home.size].copy()
    if reason := loop.policy.workspace_gate.check(loop.initial_q, start):
        raise PolicyUnavailable(
            f"workspace gate refused the move from where the arm is to the task home: {reason}. "
            "Move the arm clear by hand, then start the run again"
        )
    return True


def _prime_controllers(loop, stop_event, row, origin, period):
    """Post only the measured pose until both native controllers are streaming.

    The first setpoint makes the Python arm node release its RDK connection.
    Its final IDLE samples, and even the native controller's MoveJ samples,
    cannot establish that the arm is ready to follow policy targets.
    """
    from ..interfaces.flexiv.source import _rdk_mode_code
    from ..session import follower_control_blocker

    modes = {side: _rdk_mode_code(arm.control.mode) for side, arm in loop.control_arms.items()}
    gate = loop.policy.workspace_gate
    # The network handshake can take longer than a telemetry freshness window.
    # Freeze the pose again after ACCEPT and validate the exact row sent.
    held = _origin(loop, stop_event)
    if held is None or stop_event.is_set():
        return False
    fresh_row, current = held
    row[:] = fresh_row
    origin.update(current)
    targets = {s: origin[s] for s in modes}
    if reason := gate.check(targets):
        raise PolicyUnavailable(f"workspace gate refused the initial hold: {reason}")

    started = time.monotonic_ns()
    deadline = time.monotonic() + _ORIGIN_TIMEOUT_S
    waiting = set(modes)
    first = True
    while not stop_event.is_set():
        if not loop._eef_within_bounds():
            raise PolicyUnavailable(loop.stop_reason)
        if reason := gate.source_error():
            raise PolicyUnavailable(f"workspace gate: {reason}")
        if time.monotonic() >= deadline:
            raise PolicyUnavailable("controller handover timed out waiting for live joint control on "
                                    + ", ".join(sorted(waiting)))
        if stop_event.is_set():
            return False
        if first:
            loop.action_executor.step(row)
            first = False
        else:
            loop.action_executor.repost()

        waiting = set(modes)
        measured = {}
        for side, mode in modes.items():
            status = loop.brain.latest(f"{side}/status")
            if not status.n or status.newest_t_ns <= started:
                continue
            flags = status.newest
            if len(flags) != 5 or not np.isfinite(flags).all():
                raise PolicyUnavailable(f"invalid {side} controller status during handover")
            if blocker := follower_control_blocker(flags):
                raise PolicyUnavailable(f"{side} controller handover: {blocker}")
            # The native controller publishes status every 100 ticks. Check
            # q independently on every tick, including the earlier-ready arm.
            if (flags[2] != 1 or flags[3] != 1 or flags[4] != mode or mode == 0
                    or time.monotonic_ns() - status.newest_t_ns > 1_000_000_000):
                continue
            sample = loop.brain.latest(f"{side}/q")
            if not sample.n or sample.newest_t_ns < status.newest_t_ns:
                continue
            if not 0 <= time.monotonic_ns() - sample.newest_t_ns < 200_000_000:
                continue
            q = np.asarray(sample.newest, dtype=np.float64)
            if (q.shape != targets[side].shape or not np.isfinite(q).all()
                    or np.max(np.abs(q - targets[side])) > loop.initial_pose_tolerance):
                raise PolicyUnavailable(f"{side} controller did not acquire the measured hold")
            measured[side] = q
            waiting.remove(side)
        if not waiting:
            if reason := gate.check(targets, measured):
                raise PolicyUnavailable(f"workspace gate refused controller handover: {reason}")
            log.info("stream rollout: controllers ready on %s after %.3fs, releasing START",
                     list(modes), (time.monotonic_ns() - started) / 1e9)
            return not stop_event.is_set()
        stop_event.wait(period)
    return False


def run_stream_rollout(loop, stop_event) -> None:
    """Drive ``loop`` (an :class:`~.loop.EvalLoop`) from its stream policy's program."""
    policy: StreamPolicy = loop.policy
    continuous = policy.continuous
    cfg = policy.cfg.stream
    layout = loop.layout
    executor = loop.action_executor
    command_period = 1.0 / loop.command_frequency_hz
    source_period = 1.0 / loop.frequency_hz

    joint_limits = None
    if loop.control_arms and not policy.session.simulated:
        from ..interfaces.flexiv import joint_limits_stream_name

        joint_limits = {}
        for side in loop.control_arms:
            sample = loop.brain.latest(joint_limits_stream_name(side))
            if not sample.n:
                raise PolicyUnavailable(f"workspace gate has no controller joint limits for {side}")
            joint_limits[side] = sample.newest

    policy.workspace_gate = policy._workspace_gate(list(loop.control_arms), joint_limits)
    if policy.workspace_gate is not None:
        policy.workspace_gate.observe = lambda side: _measured_q(loop, side)
    if not continuous and loop.initial_q and policy.workspace_gate is not None:
        if reason := policy.workspace_gate.check(loop.initial_q):
            raise PolicyUnavailable(f"workspace gate refused the task home: {reason}")
        if not policy.session.simulated and not _home_move_is_clear(loop, stop_event):
            return
    if not continuous and not loop._move_to_initial_pose(stop_event):
        return
    held = _origin(loop, stop_event)
    if held is None or stop_event.is_set():
        return
    row, origin = held

    # The gripper is left exactly as it is until the program commands it: an
    # omitted gripper must never open a hand that is holding something.
    gripper_allowed = set(executor.gripper_sides)
    executor.gripper_sides = set()
    commanded_grippers: set = set()
    before_start = None
    if continuous and loop.control_arms and not policy.session.simulated:
        before_start = partial(_prime_controllers, loop, stop_event, row, origin, command_period)

    try:
        gateway = policy.open(
            control_sides=list(loop.control_arms),
            gripper_sides=gripper_allowed,
            command_rate_hz=loop.command_frequency_hz,
            max_duration_s=None if continuous else loop.num_timesteps * source_period,
            origin=origin,
            before_start=before_start,
        )
    except _OriginRefused as exc:
        # EvalNode releases control and reports policy.failure to the dashboard on clean exit.
        policy.failure = str(exc)
        log.error("stream rollout failed: %s", policy.failure)
        return
    end = (END_ERROR, "the eval run failed")
    window = gateway.lookahead if continuous else None
    agent = None
    controllers = None
    try:
        if stop_event.is_set():
            end = (END_STOPPED, "the run was stopped during the handshake")
            return
        executor.step(row)  # hold the validated origin while we wait
        log.info(
            "stream rollout: waiting up to %.0fs for a policy program on %s "
            "(arm(s) %s hold meanwhile)",
            cfg.ready_timeout_s, gateway.path, list(loop.control_arms) or "none — dry run",
        )
        deadline = time.monotonic() + cfg.ready_timeout_s
        while not gateway.wait_connected(command_period):
            if stop_event.is_set():
                end = (END_STOPPED, "the run was stopped before a policy program connected")
                return
            if time.monotonic() > deadline:
                raise PolicyUnavailable(
                    f"no policy program connected within {cfg.ready_timeout_s:.0f}s. "
                    "Start one first (it waits for the run), e.g. "
                    f"python hold_home.py {policy.session.runtime_dir}"
                )
            executor.repost()

        # The closed-gripper lock runs from the moment the program takes over,
        # not from however long the run waited for it.
        executor.restart_gripper_lock()
        if continuous and loop.control_arms:
            agent = AutoAgent.start(policy, gateway, stop_event)
        log.info(
            "stream rollout: %r commands %s (%s) at %.1f Hz; targets "
            "followed at %.0f Hz (max age %.0f ms, jump guard %s)",
            gateway.client_name, list(layout.sides),
            "continuous" if continuous else f"up to {loop.num_timesteps} frames", loop.frequency_hz,
            loop.command_frequency_hz, gateway.max_age_ms,
            f"{gateway.max_joint_vel:g} rad/s x {gateway.jump_margin:g}"
            if gateway.max_joint_vel else "off",
        )
        last_seq = -1
        last_posted = origin.copy()
        controllers = ControllerDispatch(
            loop.brain, layout, gateway, lambda side: _measured_q(loop, side, max_age_s=0.2),
            (policy.session.max_joint_vel or 1.0) * command_period,
        )
        last_post = time.perf_counter()
        next_command = last_post + command_period
        next_source = last_post + source_period
        next_status = last_post + _STATUS_PERIOD_S
        end = (END_FINISHED, "the run reached its time limit")
        while continuous or loop.timesteps_done < loop.num_timesteps:
            if stop_event.is_set():
                end = (END_STOPPED, "the run was stopped")
                break
            if not loop._eef_within_bounds():
                end = (END_STOPPED, str(loop.stop_reason))
                break
            if gateway.done is not None:
                error = gateway.done.get("error")
                if continuous and not error:
                    error = "skill server ended a continuous rollout unexpectedly"
                if error:
                    loop.stop_reason = f"policy_error: {error}"
                    policy.failure = str(error)
                else:
                    loop.stop_reason = "policy_done: the policy program finished the episode"
                end = (END_DONE, "")
                break
            if gateway.blocked is not None:
                # The arm holds the last target that was clear; nothing later is followed.
                loop.stop_reason = f"workspace_gate: {gateway.blocked}"
                end = (END_STOPPED, loop.stop_reason)
                break
            if gateway.lost is not None:
                loop.stop_reason = f"policy_disconnected: {gateway.lost}"
                end = (END_STOPPED, loop.stop_reason)
                break
            silence = gateway.silence_s()
            if cfg.silence_timeout_s > 0 and silence is not None and silence > cfg.silence_timeout_s:
                why = f" (last rejection: {gateway.last_reject})" if gateway.last_reject else ""
                if gateway.late:
                    why += f" ({gateway.late} target(s) arrived late)"
                loop.stop_reason = (
                    f"policy_silent: no valid target for {silence:.1f}s from "
                    f"{gateway.client_name!r}{why}"
                )
                end = (END_STOPPED, loop.stop_reason)
                break

            if gateway.workspace_gate is not None:
                if reason := gateway.workspace_gate.source_error():
                    loop.stop_reason = f"workspace_gate: {reason}"
                    end = (END_STOPPED, loop.stop_reason)
                    break
            if window is not None and not policy.session.simulated:
                # A preview can outlive the sample checked by the sender.
                stale = [s for s in loop.control_arms if _measured_q(loop, s, max_age_s=0.2) is None]
                if stale:
                    loop.stop_reason = f"stale joint telemetry during ordered motion: {stale}"
                    break
            epoch = window.order[0] if window is not None else None
            target = gateway.for_dispatch(last_seq, last_posted)
            if window is not None and epoch != window.order[0]:
                controllers.cancel_wrenches()
            if target is not None:
                last_seq = target.seq
                for side, q in target.q.items():
                    row[layout.primary_slice(side)] = q
                for side, value in target.gripper.items():
                    row[layout.gripper_index(side)] = value
                    commanded_grippers.add(side)
                for side, force in target.gripper_force.items():
                    if force is None:  # back to the configured force
                        executor.gripper_forces.pop(side, None)
                    else:
                        executor.gripper_forces[side] = force
                executor.gripper_sides = gripper_allowed & commanded_grippers
            dynamic = bool(controllers.arms or (target and target.controllers))
            effective = controllers.prepare(row, target) if dynamic else row
            if target is not None or dynamic:
                _, commands = executor.step(effective, post=False)
                if commands.keys() != loop.control_arms.keys():
                    loop.stop_reason = "could not pack a complete stream command"
                    break
                if stop_event.is_set() or gateway.lost or gateway.blocked or gateway.done is not None:
                    continue
                executor.repost()
                if dynamic:
                    controllers.publish()
                    if controllers.status_changed:
                        next_status = 0
                if target is not None and window is not None:
                    window.posted(target)
                if target is not None:
                    last_posted.update(target.q)
            else:
                executor.repost()
            now = time.perf_counter()
            gap = now - last_post
            policy.max_command_gap_s = max(policy.max_command_gap_s, gap)
            if gap > _SLOW_TICK_PERIODS * command_period:
                policy.slow_tick_count += 1
                if len(policy.slow_ticks) < 12:
                    policy.slow_ticks.append((loop.timesteps_done, round(gap * 1e3, 1)))
            last_post = now

            if now >= next_source or (dynamic and not loop.timesteps_done):
                _record_frame(loop, effective, gateway.accepted)
                next_source = min(now, next_source) + source_period
                now = time.perf_counter()
                if next_source < now:  # recording overran: do not burst to catch up
                    next_source = now + source_period
            if now >= next_status:
                if window is None:
                    gateway.send_status()
                else:
                    window.send_status()
                next_status = now + _STATUS_PERIOD_S

            next_command += command_period
            now = time.perf_counter()
            if next_command < now:  # fell behind: skip missed ticks, never burst
                next_command = now
            else:
                time.sleep(next_command - now)
        if continuous and (policy.failure or loop.stop_reason):
            # The server treats END_STOPPED as a clean operator stop. A failed
            # workspace check or stream watchdog must reach its report as a fault.
            policy.failure = policy.failure or loop.stop_reason
            end = (END_ERROR, loop.stop_reason or policy.failure)
        elif policy.skills and policy.failure is None and gateway.done is None \
                and not stop_event.is_set():
            # The skill server ends every skill it runs with ``done``; any other
            # ending (other than the operator's stop) cut the skill short.
            policy.failure = loop.stop_reason or (
                "the skill did not finish within the run's time limit "
                f"({loop.num_timesteps * source_period:.0f} s)"
            )
        if loop.stop_reason:
            log.warning("stream rollout ended early: %s", loop.stop_reason)
        if policy.failure:
            log.error("stream rollout failed: %s", policy.failure)
    except BaseException as exc:
        end = (END_ERROR, f"{type(exc).__name__}: {exc}")
        if controllers is not None and controllers.arms:
            policy.failure = end[1]
        raise
    finally:
        if controllers is not None and controllers.arms:
            # Do not wait for a socket flush or agent shutdown with a live
            # force target. The outer teardown also posts an idempotent STOP.
            loop.brain.stop_arms()
        gateway.send_status()
        gateway.end(*end)
        # Stop listening at once (not at node teardown, seconds of video saving
        # later): a program reconnecting for the next run must not find this one.
        gateway.close()
        if agent is not None:
            agent.close()
        loop.inferences = gateway.accepted
        log.info(
            "stream rollout finished: %d/%s frames, %d target(s) accepted, %d rejected, "
            "%d late; longest gap between posted setpoints %.1f ms, %d slow tick(s)%s",
            loop.timesteps_done, "continuous" if continuous else loop.num_timesteps,
            gateway.accepted, gateway.rejected, gateway.late,
            policy.max_command_gap_s * 1e3, policy.slow_tick_count,
            f" (frame, ms): {policy.slow_ticks}" if policy.slow_ticks else "",
        )


def _record_frame(loop, row: np.ndarray, accepted: int) -> None:
    """One policy-rate frame: the target in force now, with a synchronized observation."""
    snapshot = loop._observation_snapshot()
    observation = loop.observer.build(snapshot)
    if observation is None:
        loop._holds += 1
        if loop._holds % max(1, int(loop.frequency_hz)) == 1:
            log.warning(
                "recording observation incomplete; frame skipped (missing: %s)",
                loop.observer.missing(snapshot),
            )
        return
    loop._holds = 0
    loop._raw_prediction = row.copy()
    # post=False: the command tick above already posted this exact target.
    loop._execute_source_action(row, snapshot, observation, row, accepted, 0, post=False)
    loop._announce_raw_prediction(row[None, :])
    loop._announce_horizon(row[None, :], snapshot)
    loop.timesteps_done += 1
