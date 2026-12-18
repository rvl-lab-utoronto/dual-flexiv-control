"""One operator-requested tare, coordinated across the two existing arm processes."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from multiprocessing import Pipe
from multiprocessing.connection import Connection

log = logging.getLogger(__name__)

SIDES = ("left", "right")
# Do not let an old request fire after a queued home move or a reconnect.
_PICKUP_S = 1.0
# Includes up to 30 s for servo enable, stationary sampling and the RDK primitive.
_TIMEOUT_S = 50.0


@dataclass(frozen=True)
class ZeroFTCommand:
    """The arm's half of a private, single-use channel back to the daemon."""

    channel: Connection
    issued: float

    def run(self, source, tool_name, stop_event, telemetry) -> None:
        def stopped():
            return stop_event.is_set() or time.monotonic() >= self.issued + _TIMEOUT_S

        def abort():
            telemetry(time.monotonic_ns())
            # The only incoming message outside ready() is a cancellation (or EOF).
            return stopped() or self.channel.poll()

        def ready():
            self.channel.send("ready")
            while not self.channel.poll(0.005):
                if stopped():
                    raise RuntimeError("Stopped while waiting for the other arm")
                telemetry(time.monotonic_ns())
            if self.channel.recv() != "zero" or stopped():
                raise RuntimeError("Cancelled before zeroing")

        with self.channel:
            try:
                if time.monotonic() - self.issued > _PICKUP_S or stopped() or self.channel.poll():
                    raise RuntimeError("Request expired or cancelled before pickup")
                result = source.zero_ft_sensor(tool_name, abort=abort, ready=ready)
            except Exception as exc:  # Keep idle telemetry alive after a refused or failed tare.
                log.exception("Force zero failed")
                result = str(exc) or type(exc).__name__
            try:
                self.channel.send(result)
            except OSError:
                log.warning("Session closed before the force zero result could be delivered")


class ForceZero:
    """Nonblocking supervisor. Release the two workers only after both are ready."""

    def __init__(self, queues):
        self.issued = time.monotonic()
        self.waiting: dict[str, Connection] = {}
        self.ready: set[str] = set()
        self.results: dict[str, str] = {}
        self.cancelled = False
        self.released = False
        self.failed = False
        try:
            for side in SIDES:
                parent, worker = Pipe()
                self.waiting[side] = parent
                # Queue's feeder thread transfers the worker endpoint asynchronously.
                queues[side].put(ZeroFTCommand(worker, self.issued))
        except Exception:
            self.close()
            raise

    def close(self):
        for channel in self.waiting.values():
            channel.close()

    def cancel(self):
        if not self.cancelled:
            self.cancelled = True
            for channel in self.waiting.values():
                try:
                    channel.send("cancel")
                except OSError:
                    pass  # poll() will collect the failure or the final result.

    def _finish(self, side, result):
        self.waiting.pop(side).close()
        if isinstance(result, str):
            self.failed = True
            self.results[side] = result
            if not self.released:
                self.cancel()
        else:
            before, after = result
            self.results[side] = f"{before:.3f} → {after:.3f} N"
            if after > 0.5:
                self.results[side] += " (high residual)"
                self.failed = True

    def poll(self) -> dict | None:
        """Return the operator outcome once all arms have stopped or timed out."""
        expired = time.monotonic() >= self.issued + _TIMEOUT_S
        for side, channel in list(self.waiting.items()):
            try:
                if channel.poll():
                    reply = channel.recv()
                    if reply == "ready":
                        self.ready.add(side)
                    else:
                        self._finish(side, reply)
                elif expired:
                    self._finish(side, "Timed out, result unknown")
            except (OSError, EOFError):
                self._finish(side, "Lost connection to arm")
        if not (self.released or self.cancelled or expired) and len(self.ready) == len(SIDES):
            self.released = True
            for side, channel in list(self.waiting.items()):
                try:
                    channel.send("zero")
                except OSError:
                    self._finish(side, "Lost connection to arm")
                    self.cancel()
                    break
        if self.waiting:
            return None
        return {
            "status": "failed" if self.failed else "done",
            "message": " · ".join(f"{side.title()} {self.results[side]}" for side in SIDES),
        }
