"""Bound the lead of a continuous skill over the control service's posted commands."""

from __future__ import annotations

import copy
import threading
import time
from collections import deque


class CommandWindow:
    """One motion producer and one idle sender share the same ordered stream.

    The service acknowledges dispatch cumulatively. A send alone never changes
    the command used to seed a replacement skill. Pending entries are consecutive
    tickets after `_posted`, with None representing a repeat of the held command.
    """

    def __init__(self, episode, held, stopped, report):
        self._episode = episode
        self._held = held
        self._stopped = stopped
        self._report = report
        self._capacity = episode.info["lookahead_steps"]
        if type(self._capacity) is not int or self._capacity < 1:
            raise ValueError("lookahead_steps must be a positive integer")
        self._lock = threading.Lock()
        self._pending: deque[dict | None] = deque()
        self._epoch = self._posted = 0
        self._workspace_rejections = 0
        self._interruption = None
        self._waiting_for_credit = False

    def _active(self):
        return self._episode.active and not self._stopped()

    def _poll(self, *, final=False):
        """Commit posted rows before discarding a refused or expired suffix."""
        status = self._episode.status
        epoch, posted = status.get("order", (0, 0))
        if type(epoch) is not int or type(posted) is not int or min(epoch, posted) < 0:
            raise RuntimeError("invalid command acknowledgement")
        if epoch < self._epoch or (epoch == self._epoch and posted < self._posted):
            return status  # An older periodic status can race a dispatch acknowledgement.
        # Read counters and order from the same immutable status. A newer
        # acknowledgement may arrive while the sender is applying this one.
        rejected = status.get("rejected", self._episode.rejected)
        refusals = status.get("workspace_rejections", 0)
        if not final and rejected != refusals:
            raise RuntimeError(f"the service rejected a target: {status.get('last_reject')}")
        if (type(refusals) is not int or not 0 <= refusals - self._workspace_rejections <= epoch - self._epoch
                or refusals > self._workspace_rejections and not status.get("last_reject")):
            raise RuntimeError("invalid workspace rejection acknowledgement")
        if not self._posted <= posted <= self._posted + len(self._pending):
            raise RuntimeError("command acknowledgement outside the send window")
        while self._posted < posted:
            command = self._pending.popleft()
            self._posted += 1
            if command is not None:
                if command.get("controllers"):
                    from dual_flexiv_control.policy.code import resting_controllers

                    # Only generated rows can renew a nonzero wrench. Handoffs,
                    # generator errors and idle refreshes inherit a zero target.
                    command["controllers"] = resting_controllers(command["controllers"])
                self._held.update(command)
                self._report["rows"] += 1
        if epoch != self._epoch:
            # The idle sender may see this first. Deliver the refusal to the
            # generator exactly once, even across subsequent heartbeat expiry.
            motion = any(entry is not None for entry in self._pending)
            if refusals > self._workspace_rejections:
                if not motion and not final:
                    raise RuntimeError(f"workspace gate refused the idle hold: {status['last_reject']}")
                self._workspace_rejections = refusals
                self._interruption = f"Workspace gate rejected a target. {status['last_reject']}."
            elif motion:
                self._interruption = "A queued target expired before dispatch."
            self._pending.clear()
            self._epoch = epoch
        return status

    def _check_telemetry(self):
        for side in self._held["q"]:
            self._episode.q(side, max_age_s=0.2)

    def _send(self, command):
        ticket = self._posted + len(self._pending) + 1
        target = self._held if command is None else command
        if self._active() and self._episode.command(**target, order=(self._epoch, ticket)):
            self._pending.append(command)

    def idle(self):
        """Poll without waiting. Repeat only an already posted command on an empty stream."""
        with self._lock:
            if self._active():
                self._poll()
                self._check_telemetry()
                if not self._pending:
                    # For a one-slot preview the dispatch acknowledgement can
                    # race the producer. Give it one tick to use the new slot.
                    # Never send an active wrench as a heartbeat.
                    if self._waiting_for_credit and self._held.get("controllers") and not self._interruption:
                        self._waiting_for_credit = False
                        return
                    self._send(None)

    def _wait(self, *, drain=False, command=None, deadline=None):
        while self._active():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("controller transition timed out waiting for ordered dispatch")
            with self._lock:
                self._waiting_for_credit = False
                status = self._poll()
                if not self._active():
                    return
                if self._interruption:
                    from dual_flexiv_control.policy.code import SkillError

                    detail, self._interruption = self._interruption, None
                    raise SkillError(
                        f"{detail} The skill was stopped and "
                        "its remaining targets were discarded. Holding the last posted joints, "
                        "grip and grip force. Arm wrenches are cleared. Inspect current measurements before continuing."
                    )
                if drain:
                    if not any(entry is not None for entry in self._pending):
                        return
                elif len(self._pending) < self._capacity:
                    if command is not None:
                        self._check_telemetry()
                        self._send(command)
                    return
                self._waiting_for_credit = not drain
            # Wake on new status, but also notice operator Stop between messages.
            self._episode.wait_status(status, 0.01)

    def wait_for_room(self):
        """Wait before sampling live feedback and asking the generator for a new row."""
        self._wait()

    def submit(self, command, *, deadline=None):
        """Send one immutable snapshot when there is room, without retrying old commands."""
        self._wait(command=copy.deepcopy(command), deadline=deadline)

    def drain(self, *, deadline=None):
        """Wait for all motion through this skill boundary, ignoring idle repeats."""
        self._wait(drain=True, deadline=deadline)

    def finish(self):
        """Account for the final status preceding END without issuing more motion."""
        with self._lock:
            self._poll(final=True)
            self._pending.clear()
