"""Shared canonical-action execution for policy eval and skill repeat.

Both sources produce the same DFC action vector: one primary controller field
plus a gripper scalar per arm.  :class:`ActionExecutor` is the single downstream
path from that vector to the arm mailboxes.  It owns the rollout-scoped EMA,
repeat-ground-truth gripper binarization, controller packing, held fields, and
dispatch.  Keeping those operations here prevents eval and repeat from silently
developing different robot behavior again.
"""

from __future__ import annotations

import logging

import numpy as np

from .control import action_hold_fields
from .control import pack_action

log = logging.getLogger(__name__)

# Proprio signal supplying each absolute, non-primary control field.
_HOLD_SIGNAL = {"pose_d": "eef", "q_d": "q"}


def hold_stream_names(side: str, ctrl_cfg) -> list[str]:
    """Proprio streams needed to hold absolute non-primary controller fields."""
    return [f"{side}/{_HOLD_SIGNAL[field]}" for field in action_hold_fields(ctrl_cfg)]


class ActionExecutor:
    """Filter, pack, and dispatch canonical DFC actions through one control path.

    The EMA state stores the continuous action.  Grippers are binarized only
    after filtering, matching repeat's ground-truth semantics: values strictly
    above ``gripper_closed_threshold`` close, while the boundary and everything
    below it open.
    """

    def __init__(
        self,
        brain,
        layout,
        control_arms: dict,
        *,
        action_ema_beta: float = 0.97,
        gripper_closed_threshold: float = 0.65,
        gripper_sides=None,
    ) -> None:
        self.brain = brain
        self.layout = layout
        self.control_arms = dict(control_arms)
        self.action_ema_beta = float(action_ema_beta)
        if not 0.0 <= self.action_ema_beta < 1.0:
            raise ValueError(
                "action_ema_beta must satisfy 0 <= beta < 1, got "
                f"{self.action_ema_beta}"
            )
        self.gripper_closed_threshold = float(gripper_closed_threshold)
        if not 0.0 <= self.gripper_closed_threshold <= 1.0:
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

        self._smoothed_action: np.ndarray | None = None
        self._hold = {
            side: action_hold_fields(arm.control)
            for side, arm in self.control_arms.items()
        }
        self._held: dict[str, dict[str, np.ndarray]] = {}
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
                    self._held.setdefault(side, {})[field] = np.asarray(
                        newest, dtype=np.float64
                    )

    def step(
        self, action, *, post: bool = True
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Advance one canonical action timestep and optionally post it.

        ``post=False`` still advances EMA state.  Repeat uses this when wall-clock
        scheduling skips recorded indices, ensuring its filtered target is based
        on every ground-truth frame rather than only the frames the host happened
        to wake up for.

        Returns the canonical action actually applied (EMA plus binary grippers)
        and the packed per-arm controller setpoints.
        """
        current = np.asarray(action, dtype=np.float64)
        if current.shape != (self.layout.dim,):
            raise ValueError(
                f"action has shape {current.shape}; expected ({self.layout.dim},)"
            )
        if self._smoothed_action is None:
            smoothed = current.copy()
        else:
            smoothed = (
                self.action_ema_beta * self._smoothed_action
                + (1.0 - self.action_ema_beta) * current
            )
        # Keep the continuous EMA state. Feeding binary output back into the EMA
        # would change repeat's established threshold timing.
        self._smoothed_action = smoothed

        executed = smoothed.copy()
        for side in self.layout.sides:
            index = self.layout.gripper_index(side)
            executed[index] = float(
                executed[index] > self.gripper_closed_threshold
            )

        targets = self.layout.split(executed)
        commands: dict[str, np.ndarray] = {}
        grippers: dict[str, float] = {}
        for side, arm in self.control_arms.items():
            ctrl = arm.control
            primary = targets[side][self.layout.field(side)]
            try:
                setpoint = pack_action(ctrl, primary, self._held.get(side))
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

    def repost(self) -> None:
        """Re-post the last processed target without advancing the EMA."""
        for side, setpoint in self._last_commands.items():
            self.brain.command(side, setpoint)
            if side in self._last_grippers:
                self.brain.command_gripper(side, self._last_grippers[side])
