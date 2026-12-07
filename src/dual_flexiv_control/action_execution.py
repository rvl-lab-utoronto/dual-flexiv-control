"""Shared canonical-action execution for policy eval and skill repeat.

Both sources produce the same DFC action vector: one primary controller field
plus a gripper scalar per arm.  :class:`ActionExecutor` is the single downstream
path from that vector to the arm mailboxes. It owns q-space interpolation,
explicit gripper processing, controller packing, held fields, and dispatch.
Skill replay preserves recorded gripper values; binary policies can opt into
thresholding through the same executor.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from .control import action_hold_fields
from .control import pack_action

log = logging.getLogger(__name__)

# Proprio signal supplying each absolute, non-primary control field.
_HOLD_SIGNAL = {"pose_d": "eef", "q_d": "q"}


def hold_stream_names(side: str, ctrl_cfg) -> list[str]:
    """Proprio streams needed to hold absolute non-primary controller fields."""
    return [f"{side}/{_HOLD_SIGNAL[field]}" for field in action_hold_fields(ctrl_cfg)]


def interpolate_qpos_action(
    start,
    end,
    alpha: float,
    layout,
    control_arms: dict,
) -> np.ndarray:
    """Sample the straight joint-space segment between two source actions.

    Only controlled ``qpos`` primary fields are interpolated. Grippers and any
    non-joint fields are zero-order-held from ``start`` until the endpoint. This
    keeps the helper safe for mixed/dry-run layouts while making the live joint
    behavior shared by eval and skill replay.
    """
    a = float(alpha)
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"interpolation alpha must be within [0, 1], got {a}")
    first = np.asarray(start, dtype=np.float64)
    last = np.asarray(end, dtype=np.float64)
    expected = (layout.dim,)
    if first.shape != expected or last.shape != expected:
        raise ValueError(
            f"interpolation endpoints must both have shape {expected}; "
            f"got {first.shape} and {last.shape}"
        )
    if a >= 1.0:
        return last.copy()
    out = first.copy()
    for side, arm in control_arms.items():
        if arm.control.kind != "qpos":
            continue
        primary = layout.primary_slice(side)
        out[primary] = (1.0 - a) * first[primary] + a * last[primary]
    return out


class ActionExecutor:
    """Resolve, pack, and dispatch canonical DFC actions through one path.

    Continuous joint interpolation happens before :meth:`step`, using
    :func:`interpolate_qpos_action`. Grippers are deliberately not interpolated:
    a ``None`` threshold preserves source values. With a numeric threshold,
    values strictly above it close, while the boundary and everything below it
    open.
    """

    def __init__(
        self,
        brain,
        layout,
        control_arms: dict,
        *,
        gripper_closed_threshold: float | None = 0.65,
        gripper_sides=None,
        gripper_closed_lock_steps: int = 0,
        gripper_closed_lock_s: float = 0.0,
        clock=time.monotonic,
    ) -> None:
        self.brain = brain
        #: The first ``gripper_closed_lock_steps`` steps execute a closed gripper
        #: whatever the action says (for policies that start holding an object).
        self.gripper_closed_lock_steps = max(0, int(gripper_closed_lock_steps))
        #: The same lock measured in wall-clock seconds from the first step (or
        #: from :meth:`restart_gripper_lock`). Rollouts use this one: how often
        #: ``step`` runs depends on the loop (once per policy step when direct,
        #: at the command rate when interpolating), so a step count cannot stand
        #: for a duration.
        self.gripper_closed_lock_s = max(0.0, float(gripper_closed_lock_s))
        self._clock = clock
        self._lock_started: float | None = None
        self._steps = 0
        self.layout = layout
        self.control_arms = dict(control_arms)
        self._delta_qpos_sides = {
            side
            for side, arm in self.control_arms.items()
            if arm.control.kind == "delta_qpos"
        }
        self.gripper_closed_threshold = (
            None if gripper_closed_threshold is None else float(gripper_closed_threshold)
        )
        if self.gripper_closed_threshold is not None and not 0.0 <= self.gripper_closed_threshold <= 1.0:
            raise ValueError(
                "gripper_closed_threshold must be within [0, 1], got "
                f"{self.gripper_closed_threshold}"
            )
        self.gripper_sides = set(
            self.control_arms if gripper_sides is None else gripper_sides
        )
        unknown = self.gripper_sides.difference(self.control_arms)
        if unknown:
            raise ValueError(
                f"gripper side(s) {sorted(unknown)} are not controlled; "
                f"controlled sides: {sorted(self.control_arms)}"
            )

        self._hold = {
            side: action_hold_fields(arm.control)
            for side, arm in self.control_arms.items()
        }
        self._held: dict[str, dict[str, np.ndarray]] = {}
        # Delta qpos is accumulated once per policy step. The baseline is refreshed
        # from measured q whenever a new policy chunk arrives, preventing open-loop
        # wind-up across replans.
        self._delta_qpos_targets: dict[str, np.ndarray] = {}
        self._warned_sides: set[str] = set()
        self._last_commands: dict[str, np.ndarray] = {}
        self._last_grippers: dict[str, float] = {}

    def capture_holds(self, snapshot: dict) -> None:
        """Latch measured values required by control kinds such as force."""
        for side, fields in self._hold.items():
            for field in fields:
                samples = snapshot.get(f"{side}/{_HOLD_SIGNAL[field]}")
                newest = samples.newest if samples is not None else None
                if newest is not None:
                    measured = np.asarray(newest, dtype=np.float64).copy()
                    self._held.setdefault(side, {})[field] = measured
                    if side in self._delta_qpos_sides and field == "q_d":
                        self._delta_qpos_targets[side] = measured.copy()

    def step(
        self, action, *, post: bool = True
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Resolve one canonical action timestep and optionally post it.

        Returns the source action with the selected gripper processing and packed
        per-arm setpoints. For ``delta_qpos``, the returned primary field remains
        a per-step delta while the physical controller receives accumulated q_d.
        """
        current = np.asarray(action, dtype=np.float64)
        if current.shape != (self.layout.dim,):
            raise ValueError(
                f"action has shape {current.shape}; expected ({self.layout.dim},)"
            )
        delta_qpos_ready: set[str] = set()
        for side in self._delta_qpos_sides:
            baseline = self._delta_qpos_targets.get(side)
            if baseline is None:
                # No fabricated origin: without measured q there is no meaningful
                # delta accumulation. Packing below will hold this side.
                continue
            primary = self.layout.primary_slice(side)
            integrated = baseline + current[primary]
            self._delta_qpos_targets[side] = integrated
            delta_qpos_ready.add(side)

        executed = current.copy()
        if self.gripper_closed_threshold is not None:
            for side in self.layout.sides:
                index = self.layout.gripper_index(side)
                executed[index] = float(
                    executed[index] > self.gripper_closed_threshold
                )
        if self._gripper_locked():
            for side in self.layout.sides:
                executed[self.layout.gripper_index(side)] = 1.0
        self._steps += 1

        targets = self.layout.split(executed)
        commands: dict[str, np.ndarray] = {}
        grippers: dict[str, float] = {}
        for side, arm in self.control_arms.items():
            ctrl = arm.control
            primary = targets[side][self.layout.field(side)]
            held = self._held.get(side)
            if ctrl.kind == "delta_qpos":
                if side not in delta_qpos_ready:
                    if side not in self._warned_sides:
                        self._warned_sides.add(side)
                        log.warning(
                            "[%s] cannot accumulate delta_qpos without measured q; holding",
                            side,
                        )
                    continue
                q_slice = self.layout.primary_slice(side)
                q_d = self._delta_qpos_targets[side].copy()
                # Preserve delta semantics in recorded canonical actions while the
                # physical controller receives the shared qpos-style command:
                # absolute q_d with zero velocity feedforward.
                primary = np.zeros_like(current[q_slice])
                held = dict(held or {}, q_d=q_d)
            try:
                setpoint = pack_action(ctrl, primary, held)
            except ValueError as exc:
                if side not in self._warned_sides:
                    self._warned_sides.add(side)
                    log.warning(
                        "[%s] cannot build %s setpoint (%s); holding",
                        side,
                        ctrl.kind,
                        exc,
                    )
                continue
            commands[side] = setpoint.copy()
            if side in self.gripper_sides:
                grippers[side] = float(targets[side]["gripper"])

        self._last_commands = {side: value.copy() for side, value in commands.items()}
        self._last_grippers = dict(grippers)
        if post:
            self.repost()
        return executed.copy(), {side: value.copy() for side, value in commands.items()}

    def restart_gripper_lock(self) -> None:
        """Start the timed closed-gripper lock from now (and the step count from zero)."""
        self._lock_started = self._clock()
        self._steps = 0

    def _gripper_locked(self) -> bool:
        if self._steps < self.gripper_closed_lock_steps:
            return True
        if self.gripper_closed_lock_s <= 0.0:
            return False
        if self._lock_started is None:
            self._lock_started = self._clock()
        return self._clock() - self._lock_started < self.gripper_closed_lock_s

    def repost(self) -> None:
        """Re-post the last processed target without changing it."""
        for side, setpoint in self._last_commands.items():
            self.brain.command(side, setpoint)
            if side in self._last_grippers:
                self.brain.command_gripper(side, self._last_grippers[side])
