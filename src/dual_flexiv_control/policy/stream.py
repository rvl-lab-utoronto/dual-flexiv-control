"""``policy.kind=stream``: a rollout driven by an external policy program.

The other policy kinds are *asked* for actions: the eval loop builds an
observation, calls ``infer`` and executes the returned chunk. A streaming policy
inverts that. The program (see ``clients/dfc_policy_client``) runs in its own
process, reads telemetry from shared memory at whatever rate it likes, and
pushes absolute joint-position targets through the :mod:`.stream_gateway`. This
module is the rollout that follows them:

* at the command rate (``brain.rate_hz``, 200 Hz) it posts the newest accepted
  target through the same :class:`~dual_flexiv_control.action_execution.ActionExecutor`
  every other policy uses, or re-posts the previous one when nothing new came;
* at the task's eval rate (15 Hz) it records one frame, whose action is the
  target in force at that instant, through the unchanged recording hooks.

Lifecycle: the arm first moves to the task home as usual, then holds while the
run waits ``ready_timeout_s`` for a program to connect. The run ends when the
horizon is reached, the operator stops it, the program says ``done``, the
program disconnects, or it goes silent for ``silence_timeout_s`` — in every case
the arm is left holding its last target and the episode recorded so far is
saved.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import numpy as np

from .client import PolicyError
from .client import PolicyUnavailable
from .stream_gateway import END_DONE
from .stream_gateway import END_ERROR
from .stream_gateway import END_FINISHED
from .stream_gateway import END_STOPPED
from .stream_gateway import StreamGateway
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


@dataclass(frozen=True)
class StreamSession:
    """What a stream policy needs to know about the run it serves."""

    runtime_dir: str
    run_id: str
    task: str = ""
    instruction: str = ""
    max_joint_vel: float | None = None
    """The eval phase's joint velocity cap [rad/s]; drives the jump guard."""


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
        #: ``(frame index, gap ms)`` for each setpoint posted notably late.
        self.slow_ticks: list = []
        for side in layout.sides:
            if layout.field(side) != "q_d":
                raise ValueError(
                    f"policy.kind=stream sends absolute joint positions, but arm {side!r} "
                    f"is controlled by {layout.field(side)!r}; select a qpos controller"
                )

    def infer(self, obs: dict):  # pragma: no cover - guarded by EvalLoop.run
        raise PolicyError("a stream policy is not queried; its program pushes targets")

    def open(self, *, control_sides, gripper_sides, command_rate_hz: float,
             max_duration_s: float | None, origin: dict) -> StreamGateway:
        """Start listening for the program. ``origin`` is what the arm holds now."""
        cfg = self.cfg.stream
        self.gateway = StreamGateway(
            socket_path(self.session.runtime_dir),
            sides=list(self.layout.sides),
            dof={side: self.layout.action_dof(side) for side in self.layout.sides},
            home=self.home_q,
            gripper_sides=gripper_sides,
            run_id=self.session.run_id,
            streams_dir=os.path.join(
                os.path.abspath(self.session.runtime_dir), self.session.run_id, "streams"
            ),
            task=self.session.task,
            instruction=self.session.instruction,
            dry_run=not control_sides,
            max_duration_s=max_duration_s,
            command_rate_hz=command_rate_hz,
            max_age_ms=cfg.max_age_ms,
            max_joint_vel=self.session.max_joint_vel if cfg.jump_guard else None,
            jump_margin=cfg.jump_margin,
            jump_window_s=cfg.jump_window_s,
        )
        try:
            self.gateway.start(origin)
        except ImportError as exc:
            raise PolicyUnavailable(
                "policy.kind=stream needs the 'websockets' and 'msgpack' packages "
                "(pip install 'dual-flexiv-control[policy]')"
            ) from exc
        return self.gateway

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
        return {
            "stream": {
                "program": gateway.client_name,
                "accepted_targets": gateway.accepted,
                "rejected_targets": gateway.rejected,
                "late_targets": gateway.late,
                "max_late_ms": round(gateway.max_late_ms, 1),
                "last_reject": gateway.last_reject,
                "reported_success": done.get("success"),
                "note": done.get("note") or None,
                "max_age_ms": gateway.max_age_ms,
                "jump_guard_max_joint_vel": gateway.max_joint_vel,
                "max_command_gap_ms": round(self.max_command_gap_s * 1e3, 2),
                "slow_command_ticks": len(self.slow_ticks),
            }
        }

    def close(self) -> None:
        if self.gateway is not None:
            self.gateway.close()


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
        q = loop.initial_q.get(side)
        controlled = side in loop.control_arms
        while q is None or controlled:
            samples = loop.brain.latest(f"{side}/q")
            if (
                samples.n and np.all(np.isfinite(samples.newest[:dof]))
                and (joint_sample_is_live(samples) or not controlled)
            ):
                if q is None:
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


def run_stream_rollout(loop, stop_event) -> None:
    """Drive ``loop`` (an :class:`~.loop.EvalLoop`) from its stream policy's program."""
    policy: StreamPolicy = loop.policy
    cfg = policy.cfg.stream
    layout = loop.layout
    executor = loop.action_executor
    command_period = 1.0 / loop.command_frequency_hz
    source_period = 1.0 / loop.frequency_hz

    held = _origin(loop, stop_event)
    if held is None:
        return
    row, origin = held

    # The gripper is left exactly as it is until the program commands it: an
    # omitted gripper must never open a hand that is holding something.
    gripper_allowed = set(executor.gripper_sides)
    executor.gripper_sides = set()
    commanded_grippers: set = set()
    executor.step(row)  # hold the origin while we wait

    gateway = policy.open(
        control_sides=list(loop.control_arms),
        gripper_sides=gripper_allowed,
        command_rate_hz=loop.command_frequency_hz,
        max_duration_s=loop.num_timesteps * source_period,
        origin=origin,
    )
    end = (END_ERROR, "the eval run failed")
    try:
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
        log.info(
            "stream rollout: %r commands %s for up to %d frames at %.1f Hz; targets "
            "followed at %.0f Hz (max age %.0f ms, jump guard %s)",
            gateway.client_name, list(layout.sides), loop.num_timesteps, loop.frequency_hz,
            loop.command_frequency_hz, gateway.max_age_ms,
            f"{gateway.max_joint_vel:g} rad/s x {gateway.jump_margin:g}"
            if gateway.max_joint_vel else "off",
        )
        last_seq = -1
        last_post = time.perf_counter()
        next_command = last_post + command_period
        next_source = last_post + source_period
        next_status = last_post + _STATUS_PERIOD_S
        end = (END_FINISHED, "the run reached its time limit")
        while loop.timesteps_done < loop.num_timesteps:
            if stop_event.is_set():
                end = (END_STOPPED, "the run was stopped")
                break
            if not loop._eef_within_bounds():
                end = (END_STOPPED, str(loop.stop_reason))
                break
            if gateway.done is not None:
                loop.stop_reason = "policy_done: the policy program finished the episode"
                end = (END_DONE, "")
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

            target = gateway.newest()
            if target is not None and target.seq != last_seq:
                last_seq = target.seq
                for side, q in target.q.items():
                    row[layout.primary_slice(side)] = q
                for side, value in target.gripper.items():
                    row[layout.gripper_index(side)] = value
                    commanded_grippers.add(side)
                executor.gripper_sides = gripper_allowed & commanded_grippers
                executor.step(row)
            else:
                executor.repost()
            now = time.perf_counter()
            gap = now - last_post
            policy.max_command_gap_s = max(policy.max_command_gap_s, gap)
            if gap > _SLOW_TICK_PERIODS * command_period:
                policy.slow_ticks.append((loop.timesteps_done, round(gap * 1e3, 1)))
            last_post = now

            if now >= next_source:
                _record_frame(loop, row, gateway.accepted)
                next_source += source_period
                now = time.perf_counter()
                if next_source < now:  # recording overran: do not burst to catch up
                    next_source = now + source_period
            if now >= next_status:
                gateway.send_status()
                next_status = now + _STATUS_PERIOD_S

            next_command += command_period
            now = time.perf_counter()
            if next_command < now:  # fell behind: skip missed ticks, never burst
                next_command = now
            else:
                time.sleep(next_command - now)
        if loop.stop_reason:
            log.warning("stream rollout ended early: %s", loop.stop_reason)
    except BaseException as exc:
        end = (END_ERROR, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        gateway.send_status()
        gateway.end(*end)
        # Stop listening at once (not at node teardown, seconds of video saving
        # later): a program reconnecting for the next run must not find this one.
        gateway.close()
        loop.inferences = gateway.accepted
        log.info(
            "stream rollout finished: %d/%d frames, %d target(s) accepted, %d rejected, "
            "%d late; longest gap between posted setpoints %.1f ms, %d slow tick(s)%s",
            loop.timesteps_done, loop.num_timesteps, gateway.accepted, gateway.rejected,
            gateway.late, policy.max_command_gap_s * 1e3, len(policy.slow_ticks),
            f" (frame, ms): {policy.slow_ticks[:12]}" if policy.slow_ticks else "",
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
