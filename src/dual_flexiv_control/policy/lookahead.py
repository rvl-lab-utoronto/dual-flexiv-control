"""Ordered motion validation for continuous skills commanding the entire rig.

The socket reader appends to a bounded window. Only the checker touches the
collision model. The command loop can consume only the checked prefix and
acknowledges each row *after* posting it. All three threads share short queue
operations, never collision queries or socket writes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .stream_gateway import SkillGateway, StreamTarget

log = logging.getLogger(__name__)


class TargetWindow:
    def __init__(self, gateway: SkillGateway, origin: dict, rate_hz: float, capacity: int):
        self.gateway = gateway
        self.capacity = capacity
        self.period_ns = round(1e9 / rate_hz)
        self._tick_ns = round(1e9 / gateway.command_rate_hz)
        self._due_ns = 0
        self._previous = origin
        self._rows: deque[StreamTarget] = deque()
        self._ready = 0
        self._changed = threading.Condition()
        self._closed = False
        # Immutable status snapshot. Tickets start at one. On expiry the peer
        # must discard the entire unposted suffix, including messages in transit.
        self.order = (0, 0)
        self._notify = threading.Event()
        self._checker = threading.Thread(target=self._validate, name="dfc-collision", daemon=True)
        self._writer = threading.Thread(target=self._acknowledge, name="dfc-posted", daemon=True)
        self._peak_ready = 0
        self._max_check_ms = 0.0
        self._discarded = 0
        self._refusal = None
        self.workspace_rejections = 0

    def start(self):
        self._checker.start()
        self._writer.start()

    def stats(self):
        return {"capacity": self.capacity, "period_ms": self.period_ns / 1e6,
                "peak_ready": self._peak_ready, "max_check_ms": round(self._max_check_ms, 3),
                "expired_windows": self.order[0] - self.workspace_rejections,
                "workspace_rejections": self.workspace_rejections, "discarded": self._discarded}

    def _inactive(self):
        g = self.gateway
        return (self._closed or g._ended or g.blocked is not None
                or g.lost is not None or g.done is not None)

    def append(self, epoch: int, target: StreamTarget) -> str | None:
        with self._changed:
            current, posted = self.order
            if self._inactive() or epoch < current:
                return None
            if epoch != current or target.seq != posted + len(self._rows):
                return "out-of-order skill target"
            if len(self._rows) >= self.capacity:
                return "skill exceeded the negotiated motion window"
            if target.q.keys() != self._previous.keys():
                return "ordered skill target must specify every arm"
            previous = self._rows[-1].q if self._rows else self._previous
            # Previews can arrive together. Never allow more than one skill
            # period of motion between neighbours, even after a long hold.
            if reason := self.gateway._jump(target.q, previous, self.period_ns / 1e9):
                return reason
            self._rows.append(target)
            self._changed.notify()
        return None

    def _validate(self):
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._inactive() or self._ready < len(self._rows))
                    if self._inactive():
                        return
                    epoch = self.order[0]
                    target = self._rows[self._ready]
                    if self.gateway._clock() - target.t_ns > self.gateway.max_age_ms * 1e6:
                        # Let the command loop expire the head. A stale row
                        # behind a fresh prefix must never skip that prefix.
                        self._changed.wait_for(lambda old=epoch: self._inactive() or old != self.order[0])
                        continue
                    previous = self._rows[self._ready - 1].q if self._ready else self._previous
                start = time.perf_counter_ns()
                reason = self.gateway._check_workspace(target.q, previous, preview=True)
                self._max_check_ms = max(self._max_check_ms, (time.perf_counter_ns() - start) / 1e6)
                if reason and self.gateway.blocked:
                    self.gateway._reject(reason)
                    return
                with self._changed:
                    if self._inactive():
                        return
                    # Dispatch can pop earlier rows, or expire the entire
                    # window, while this segment is being checked.
                    if epoch != self.order[0]:
                        continue
                    if reason:
                        # The command loop may already be posting a checked row.
                        # Only that loop can discard the unposted suffix safely.
                        self._refusal = reason
                        self._changed.wait_for(lambda: self._inactive() or self.order[0] != epoch)
                        continue
                    self._ready += 1
                    self._peak_ready = max(self._peak_ready, self._ready)
        except Exception as exc:
            self.gateway.blocked = f"collision validation worker failed: {exc}"
            log.exception("collision validation worker failed")

    def next_target(self, last_seq: int) -> StreamTarget | None:
        """Single command-loop consumer. Never wait for a result or skip a row."""
        with self._changed:
            if self._inactive() or not self._rows:
                return None
            target = self._rows[0]
            if self._refusal or self.gateway._drop_if_late(
                    target.t_ns, "queue head", target.received_ns, queued=len(self._rows), checked=self._ready,
                    max_check_ms=round(self._max_check_ms, 1), tick_ms=self._tick_ns / 1e6,
                    overdue_ms=round((self.gateway._clock() - self._due_ns) / 1e6, 1) if self._due_ns else None):
                self._discarded += len(self._rows)
                self._rows.clear()
                self._ready = 0
                # Publish one coherent status. No socket writes on the command loop.
                with self.gateway._lock:
                    if self._refusal:
                        self.gateway.rejected += 1
                        self.gateway.last_reject = self._refusal
                        self.workspace_rejections += 1
                        self._refusal = None
                    self.order = (self.order[0] + 1, self.order[1])
                self._changed.notify_all()
                self._notify.set()
                return None
            now = self.gateway._clock()
            if not self._ready or now < self._due_ns:
                return None
            if target.seq != last_seq + 1:
                self.gateway.blocked = "ordered dispatch lost its validated predecessor"
                return None
            # Stay on the skill clock through ordinary tick jitter. After an
            # overrun restart the cadence, never burst through queued commands.
            self._due_ns = max(self._due_ns, now - self._tick_ns // 2) + self.period_ns
            return target

    def posted(self, target: StreamTarget):
        with self._changed:
            if not self._ready or self._rows[0] is not target:
                raise RuntimeError("posted command differs from the checked queue head")
            self._rows.popleft()
            self._ready -= 1
            self._previous = target.q
            self.gateway.accepted += 1
            self.gateway.last_accept_ns = self.gateway._clock()
            self.order = (self.order[0], target.seq + 1)
            self._notify.set()

    def send_status(self):
        self._notify.set()

    def _acknowledge(self):
        while True:
            self._notify.wait()
            self._notify.clear()
            if self._closed:
                return
            self.gateway.send_status()

    def close(self):
        with self._changed:
            self._closed = True
            self._rows.clear()
            self._ready = 0
            self._changed.notify_all()
        self._notify.set()
        for thread in (self._writer, self._checker):
            if thread.ident is not None:
                thread.join(timeout=2.0)
