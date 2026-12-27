"""How the rig's arms and jaws follow what they are sent, between a command and the simulated motors.

Fitted to 21 recorded rollouts (100 Hz, 2026-12-26), half of them kept out of the fit:

* An arm's motion generator runs all seven joints on one shared speed profile towards the newest
  target, within an acceleration of 2.1 rad/s^2 (the preset skills run under tells it 2.0, and
  1.5 rad/s at most). With it the joints are 4.4 mrad off the recorded ones while moving, against 28
  with the simulated motors alone, whose own lag (kv / kp, 75 ms) is part of the fit. The best plain
  lag, .21 s, leaves 10.
* A jaw does nothing for a third of a second, then runs at an even speed (615 openings and closings;
  the recorded width itself is only renewed every .15 s). Its force builds as its goal runs on past
  what stopped it.
"""

from __future__ import annotations

import numpy as np

ARM_ACC = 2.13                  # rad/s^2, the joint with the furthest to go
ARM_SPEED = 1.5                 # rad/s, likewise
JAW_WAIT_S = .33
JAW_SPEED = .17                 # m/s, the gap between the pads


class Drive:
    """What the motors of ``count`` tables are told, a control period at a time.

    Arms are ``(count, arms, 7)`` joint targets, jaws ``(count, jaws)`` gaps in metres. An
    ``arm_acc`` of 0 sends an arm at once, a ``jaw_speed`` of 0 a jaw.
    """

    def __init__(self, arms, gaps, dt: float, *, arm_acc: float = ARM_ACC, jaw_wait: float = JAW_WAIT_S,
                 jaw_speed: float = JAW_SPEED) -> None:
        self.arms = np.array(arms, dtype=float)     # what the motors hold now
        self._speed = np.zeros_like(self.arms)
        self.gaps = np.array(gaps, dtype=float)
        self._sent = self.gaps.copy()               # what each jaw was last sent
        self._going = self.gaps.copy()              # where it is running to
        self._waiting = [[[] for _ in range(self.gaps.shape[1])] for _ in range(self.gaps.shape[0])]
        self._now = np.zeros(len(self.gaps), dtype=np.int64)
        self._dt, self._acc = float(dt), float(arm_acc)
        self._wait = round(jaw_wait / dt) if jaw_speed > 0 else 0
        self._stride = jaw_speed * dt if jaw_speed > 0 else np.inf

    def step(self, arms, gaps, tables=None) -> None:
        """One control period towards ``arms`` and ``gaps``, for every table or only ``tables``."""
        arms, gaps = np.asarray(arms, dtype=float), np.asarray(gaps, dtype=float)
        for table in range(len(self.gaps)) if tables is None else tables:
            self._run(table, arms[table])
            for jaw in range(self.gaps.shape[1]):
                waiting = self._waiting[table][jaw]
                if gaps[table, jaw] != self._sent[table, jaw]:
                    self._sent[table, jaw] = gaps[table, jaw]
                    waiting.append((self._now[table] + self._wait, gaps[table, jaw]))
                while waiting and waiting[0][0] <= self._now[table]:
                    self._going[table, jaw] = waiting.pop(0)[1]
            self.gaps[table] += np.clip(self._going[table] - self.gaps[table], -self._stride, self._stride)
            self._now[table] += 1

    def _run(self, table: int, targets) -> None:
        """One table's arms, one control period along their speed profiles."""
        if self._acc <= 0:
            self.arms[table] = targets
            return
        dt, at, speed = self._dt, self.arms[table], self._speed[table]
        to_go = targets - at
        furthest = np.abs(to_go).max(axis=1, keepdims=True)
        # The fastest it can go and still stop on the target, slowing by acc * dt a period.
        slowing = self._acc * dt
        fastest = np.minimum(np.minimum(slowing * (np.sqrt(.25 + 2 * furthest / (slowing * dt)) - .5), ARM_SPEED), furthest / dt)
        wanted = to_go / np.maximum(furthest, 1e-9) * fastest
        change = wanted - speed
        speed += change * np.minimum(1., self._acc * dt / np.maximum(np.abs(change).max(axis=1, keepdims=True), 1e-12))
        at += speed * dt
