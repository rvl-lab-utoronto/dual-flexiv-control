"""Drive each stream arm through its own acknowledged controller transitions."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from ..control.dynamic import APPLIED_DIM, FORCE, encode_request
from .client import PolicyUnavailable


@dataclass
class _Arm:
    profile: dict
    request: np.ndarray
    changed_ns: int
    confirmed_ns: int = 0
    feedback_ns: int = 0
    wrench_until_ns: int = 0
    returning: bool = False
    bridge: np.ndarray | None = None

    def matches(self, ack):
        if ack[1] != self.request[1]:
            return False
        if ack[1]:
            # Wrench is streamed within the revision. The anchor is measured.
            return np.array_equal(ack[2:22], self.request[2:22])
        # Joint K is resolved by the arm against its own startup gains.
        damping = self.request[9:16]
        return (np.all(ack[2:9] > 0) and not ack[16:].any()
                and (not damping.any() or np.array_equal(ack[9:16], damping)))


class ControllerDispatch:
    """The motion loop never waits synchronously for a blocking mode switch.

    A changed profile starts unloaded. Only the matching applied revision
    unlocks a fresh force command. In particular a repeated hold from the
    control loop cannot renew the actual program's force command deadline.
    """

    def __init__(self, brain, layout, gateway, measured, joint_step):
        self.brain = brain
        self.layout = layout
        self.gateway = gateway
        self.measured = measured
        self.joint_step = joint_step
        self.arms: dict[str, _Arm] = {}
        self._checked_q = None
        self.status_changed = False

    def _feedback(self, side, state, now):
        samples = self.brain.applied_controller(side)
        if samples.n:
            ack = samples.newest
            if (ack.shape != (APPLIED_DIM,) or not np.isfinite(ack).all() or ack[0] < 1
                    or ack[0] not in (state.request[0] - 1, state.request[0])
                    or (state.feedback_ns and ack[0] != state.request[0])):
                raise PolicyUnavailable(f"{side}: invalid controller feedback")
            if ack[0] == state.request[0]:
                if (samples.newest_t_ns < max(state.changed_ns, state.feedback_ns)
                        or not state.matches(ack)):
                    raise PolicyUnavailable(f"{side}: unexpected applied controller settings")
                if not state.feedback_ns:
                    state.confirmed_ns = samples.newest_t_ns
                    self.gateway.controllers = {**self.gateway.controllers, side: state.profile}
                    self.status_changed = True
                state.feedback_ns = samples.newest_t_ns
        if state.feedback_ns:
            if now - state.feedback_ns > 200_000_000:
                raise PolicyUnavailable(f"{side}: stale controller feedback")
        elif now - state.changed_ns > 3_000_000_000:
            raise PolicyUnavailable(f"{side}: controller change timed out")

    def cancel_wrenches(self):
        """Withdraw active effort immediately when queued motion is invalidated."""
        for state in self.arms.values():
            state.wrench_until_ns = 0

    def prepare(self, row, target):
        now = time.monotonic_ns()
        self.status_changed = False
        for side, state in self.arms.items():
            self._feedback(side, state, now)
            if target is not None and side in target.q and side not in target.controllers:
                state.wrench_until_ns = 0
        if target is not None:
            for side, requested in target.controllers.items():
                profile = {k: v for k, v in requested.items() if k != "wrench"}
                state = self.arms.get(side)
                if state is None or profile != state.profile:
                    if state is not None and not state.feedback_ns:
                        raise PolicyUnavailable(f"{side}: controller changed before acknowledgement")
                    revision = int(state.request[0]) + 1 if state else 1
                    returning = bool(state and profile["mode"] != FORCE
                                     and (state.profile["mode"] == FORCE or state.returning))
                    bridge = state.bridge if state and profile["mode"] != FORCE else None
                    encoded = encode_request(revision, requested)
                    encoded[22:] = 0
                    self.arms[side] = _Arm(profile, encoded, now, returning=returning, bridge=bridge)
                elif (state.confirmed_ns and target.t_ns >= state.confirmed_ns
                      and profile["mode"] == FORCE):
                    state.request[22:] = requested["wrench"]
                    state.wrench_until_ns = target.t_ns + int(min(self.gateway.max_age_ms, 100) * 1e6)

        effective = row.copy()
        check = False
        for side, state in self.arms.items():
            if now >= state.wrench_until_ns:
                state.request[22:] = 0
            if state.profile["mode"] == FORCE or state.returning:
                # The q companion during contact is only a joint-space hold.
                # Check actual measured positions, including the other arm's
                # proposed motion. Never resume an old target in one jump.
                q = self.measured(side)
                if q is None:
                    raise PolicyUnavailable(f"{side}: missing recent joint state during force control")
                sl = self.layout.primary_slice(side)
                if state.returning and state.feedback_ns:
                    state.returning = False
                    state.bridge = q.copy()
                effective[sl] = q
                check = True
            if state.bridge is not None:
                sl = self.layout.primary_slice(side)
                delta = row[sl] - state.bridge
                state.bridge += np.clip(delta, -self.joint_step, self.joint_step)
                effective[sl] = state.bridge
                if np.max(np.abs(delta)) <= self.joint_step:
                    state.bridge = None
                check = True
        if (check or self._checked_q is not None) and self.gateway.workspace_gate is not None:
            positions = {side: effective[self.layout.primary_slice(side)]
                         for side in self.layout.sides}
            reason = self.gateway._check_workspace(positions, self._checked_q)
            if reason:
                raise PolicyUnavailable(reason)
            self._checked_q = positions if check else None
        return effective

    def publish(self):
        # Publish *after* the matching q mailbox so a joint re-entry always
        # has a recent, checked measured hold available.
        for side, state in self.arms.items():
            if time.monotonic_ns() >= state.wrench_until_ns:
                state.request[22:] = 0
            self.brain.request_controller(side, state.request)
