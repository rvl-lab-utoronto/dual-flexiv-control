"""The control-service end of the streaming-policy protocol.

A *streaming policy* is a program the operator runs as its own process on the
rig machine (see ``clients/dfc_policy_client``). It reads telemetry straight
from shared memory and sends absolute joint-position targets here; this gateway
is the only door those targets come through.

The gateway is a WebSocket server on a 0600 UNIX socket whose path is derived
from the runtime dir, so program and service find each other with no
configuration. It exists only while an eval run with ``policy.kind=stream`` is
live, admits one commanding program, and validates every target before the
rollout (:mod:`.stream`) is allowed to see it:

* well-formed: known arm, right length, finite, gripper within ``[0, 1]``;
* fresh: sent no more than ``max_age_ms`` ago on the shared monotonic clock;
* reachable: no further from the previous accepted target than the arm's
  velocity cap covers in the time since (the *jump guard*).

A target that fails is never actuated. Two counters keep the causes apart:
``rejected`` for targets that were wrong (malformed, a jump), and ``late`` for
valid targets that were simply too old by the time they were looked at — which
is as likely to be this process stalling as the program. Both are reported to
the program.

The wire format is specified, and versioned, in the client package's
``protocol.py``; this module is the service's independent implementation of it
(the service never imports the client). ``tests/test_stream_policy.py`` pins the
two together.
"""

from __future__ import annotations

import hashlib
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 1

HELLO = "hello"
STATUS = "status"
END = "end"
TARGET = "target"
DONE = "done"

END_FINISHED = "finished"
END_STOPPED = "stopped"
END_DONE = "done"
END_BUSY = "busy"
END_PROTOCOL = "protocol"
END_ERROR = "error"

MAX_MESSAGE_BYTES = 1 << 16

#: How long a new connection may take to send its hello.
_HELLO_TIMEOUT_S = 5.0
#: Rejections are reported at most this often (a broken program rejects at 200 Hz).
_REJECT_STATUS_PERIOD_S = 0.1
#: A target stamped this far ahead of our clock was not stamped on this machine.
_FUTURE_TOLERANCE_MS = 5.0


def socket_path(runtime_dir: str | os.PathLike) -> str:
    """The streaming-policy socket for the session owning ``runtime_dir``.

    Must stay identical to ``dfc_policy_client.protocol.socket_path``: both ends
    derive the path independently. Kept out of the runtime dir because
    ``sun_path`` is limited to ~107 bytes.
    """
    absolute = os.path.abspath(os.path.expanduser(str(runtime_dir)))
    digest = hashlib.sha1(absolute.encode()).hexdigest()[:16]
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base or not os.path.isdir(base):
        base = os.path.join("/tmp", f"dfc-{os.getuid()}")
    return os.path.join(base, f"dfc-policy-{digest}.sock")


@dataclass(frozen=True)
class StreamTarget:
    """One accepted target: what the program asked for, already validated."""

    seq: int
    """Position in the sequence of accepted targets (0-based, gap-free)."""

    q: dict
    """``{side: (dof,) float64}`` absolute joint positions [rad]."""

    gripper: dict
    """``{side: float}`` in ``[0, 1]``; only the sides the program named."""

    t_ns: int
    """The program's send time (CLOCK_MONOTONIC ns)."""

    received_ns: int
    """When the gateway accepted it (CLOCK_MONOTONIC ns)."""


class StreamGateway:
    """Admit one policy program and hand its validated targets to the rollout."""

    def __init__(
        self,
        path: str,
        *,
        sides: list,
        dof: dict,
        home: dict | None = None,
        gripper_sides=(),
        run_id: str = "",
        streams_dir: str = "",
        task: str = "",
        instruction: str = "",
        dry_run: bool = False,
        max_duration_s: float | None = None,
        command_rate_hz: float = 200.0,
        max_age_ms: float = 50.0,
        max_joint_vel: float | None = None,
        jump_margin: float = 1.5,
        jump_window_s: float = 0.2,
        clock=time.monotonic_ns,
    ) -> None:
        if not sides:
            raise ValueError("a stream gateway needs at least one arm to command")
        self.path = str(path)
        self.sides = [str(s) for s in sides]
        self.dof = {side: int(dof[side]) for side in self.sides}
        self.gripper_sides = {str(s) for s in gripper_sides} & set(self.sides)
        self.command_rate_hz = float(command_rate_hz)
        self.max_age_ms = float(max_age_ms)
        #: None/0 disables the jump guard (the arm's own velocity cap remains).
        self.max_joint_vel = float(max_joint_vel) if max_joint_vel else None
        self.jump_margin = float(jump_margin)
        self.jump_window_s = float(jump_window_s)
        if self.command_rate_hz <= 0 or self.max_age_ms <= 0:
            raise ValueError("command_rate_hz and max_age_ms must be positive")
        if self.jump_margin < 1.0 or self.jump_window_s <= 0:
            raise ValueError("jump_margin must be >= 1 and jump_window_s positive")
        self._clock = clock
        home = home or {}
        self._hello = {
            "type": HELLO,
            "protocol": PROTOCOL_VERSION,
            "run_id": str(run_id),
            "streams_dir": str(streams_dir),
            "task": str(task),
            "instruction": str(instruction),
            "dry_run": bool(dry_run),
            "max_duration_s": None if max_duration_s is None else float(max_duration_s),
            "sides": list(self.sides),
            "arms": {
                side: {
                    "dof": self.dof[side],
                    "home": (
                        None if home.get(side) is None
                        else [float(x) for x in np.asarray(home[side]).ravel()[: self.dof[side]]]
                    ),
                    "gripper": side in self.gripper_sides,
                }
                for side in self.sides
            },
            "limits": {
                "command_rate_hz": self.command_rate_hz,
                "max_age_ms": self.max_age_ms,
                "max_joint_vel": self.max_joint_vel,
            },
        }

        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._server = None
        self._thread: threading.Thread | None = None
        self._client = None
        self._claimed = False       # a program has been admitted (at most one per run)
        self._ended = False         # end() was called: nobody else gets in
        self._connected = threading.Event()
        self._lost: str | None = None
        self._done: dict | None = None
        self._newest: StreamTarget | None = None
        self._reference: dict = {}  # side -> (q, accepted_ns)
        self._last_reject_status_ns = 0
        self.client_name: str | None = None
        self.connected_ns: int | None = None
        self.last_accept_ns: int | None = None
        self.accepted = 0
        self.rejected = 0
        self.late = 0
        self.max_late_ms = 0.0
        self.last_reject: str | None = None

    # -- lifecycle ----------------------------------------------------------------

    def start(self, origin: dict) -> None:
        """Begin listening. ``origin`` is ``{side: q}`` the arm is holding now:
        the reference the first target's jump is measured from."""
        from websockets.sync.server import unix_serve  # noqa: PLC0415 - optional dependency

        now = self._clock()
        with self._lock:
            self._reference = {
                side: (np.asarray(origin[side], dtype=np.float64).ravel()[: self.dof[side]].copy(), now)
                for side in self.sides
            }
        os.makedirs(os.path.dirname(self.path), mode=0o700, exist_ok=True)
        try:
            os.unlink(self.path)  # a previous run that was killed left its socket behind
        except FileNotFoundError:
            pass
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.bind(self.path)
            os.chmod(self.path, 0o600)  # this user only: it is a door to the arm
            sock.listen(4)
        except Exception:
            sock.close()
            raise
        self._server = unix_serve(
            self._handle, sock=sock, compression=None, max_size=MAX_MESSAGE_BYTES
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="dfc-stream-gateway", daemon=True
        )
        self._thread.start()
        log.info("stream gateway listening at %s for arm(s) %s", self.path, self.sides)

    def end(self, reason: str, detail: str = "") -> None:
        """Tell the program the run is over and stop admitting anyone."""
        with self._lock:
            if self._ended:
                return
            self._ended = True
            client = self._client
        if client is not None:
            self._send(client, {"type": END, "reason": str(reason), "detail": str(detail)})
            try:
                client.close()
            except Exception:  # noqa: BLE001 - the peer may already be gone
                pass

    def close(self) -> None:
        """Stop listening and remove the socket. Idempotent."""
        self.end(END_STOPPED)
        server, self._server = self._server, None
        if server is not None:
            try:
                server.shutdown()
            except Exception:  # noqa: BLE001 - teardown must not raise
                log.exception("error shutting the stream gateway down")
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass

    # -- what the rollout reads ------------------------------------------------------

    @property
    def connected(self) -> bool:
        """True while the admitted program is connected."""
        with self._lock:
            return self._client is not None

    def wait_connected(self, timeout_s: float) -> bool:
        return self._connected.wait(timeout_s)

    @property
    def lost(self) -> str | None:
        """Why the admitted program went away, once it has (else None)."""
        return self._lost

    @property
    def done(self) -> dict | None:
        """The program's ``done`` message (``success``, ``note``), once sent."""
        return self._done

    def newest(self) -> StreamTarget | None:
        """The newest accepted target, or None before the first one."""
        return self._newest

    def silence_s(self) -> float | None:
        """Seconds since the last accepted target (or since the program connected)."""
        since = self.last_accept_ns if self.last_accept_ns is not None else self.connected_ns
        return None if since is None else (self._clock() - since) / 1e9

    def send_status(self) -> None:
        """Push the accepted/rejected counters to the program (a heartbeat)."""
        with self._lock:
            client = self._client
            message = self._status_locked()
        if client is not None:
            self._send(client, message)

    # -- connection handling ---------------------------------------------------------

    def _status_locked(self) -> dict:
        return {
            "type": STATUS, "t_ns": int(self._clock()), "accepted": self.accepted,
            "rejected": self.rejected, "late": self.late, "last_reject": self.last_reject,
        }

    def _send(self, ws, message: dict) -> None:
        import msgpack  # noqa: PLC0415 - optional dependency

        try:
            with self._send_lock:
                ws.send(msgpack.packb(message, use_bin_type=True))
        except Exception:  # noqa: BLE001 - a vanished peer is handled by its reader
            pass

    @staticmethod
    def _decode(frame) -> dict | None:
        import msgpack  # noqa: PLC0415

        if isinstance(frame, str):
            return None
        try:
            message = msgpack.unpackb(frame, raw=False, strict_map_key=False)
        except Exception:  # noqa: BLE001 - msgpack raises several unrelated types
            return None
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            return None
        return message

    def _handle(self, ws) -> None:
        from websockets.exceptions import ConnectionClosed  # noqa: PLC0415

        try:
            first = self._decode(ws.recv(timeout=_HELLO_TIMEOUT_S))
        except (ConnectionClosed, TimeoutError, OSError):
            return
        if first is None or first.get("type") != HELLO:
            self._send(ws, {"type": END, "reason": END_PROTOCOL,
                            "detail": "the first message must be a hello"})
            return
        if first.get("protocol") != PROTOCOL_VERSION:
            self._send(ws, {
                "type": END, "reason": END_PROTOCOL,
                "detail": (f"the control service speaks streaming-policy protocol "
                           f"{PROTOCOL_VERSION}, the program speaks {first.get('protocol')!r}"),
            })
            return
        name = str(first.get("name") or "unnamed")
        with self._lock:
            admitted = not (self._claimed or self._ended)
            if admitted:
                self._claimed = True
                self._client = ws
                self.client_name = name
                self.connected_ns = self._clock()
                # The arm has been holding the origin since start(); measure the
                # first target's jump from now, not from when we began listening.
                self._reference = {
                    side: (q, self.connected_ns) for side, (q, _ns) in self._reference.items()
                }
        if not admitted:
            self._send(ws, {"type": END, "reason": END_BUSY,
                            "detail": "this run already has a policy program"})
            return
        log.info("policy program %r (pid %s) connected", name, first.get("pid"))
        self._send(ws, self._hello)
        self._connected.set()
        reason = "the policy program disconnected"
        try:
            for frame in ws:
                message = self._decode(frame)
                if message is None:
                    self._reject("undecodable message")
                elif message["type"] == TARGET:
                    self._on_target(message)
                elif message["type"] == DONE:
                    success = message.get("success")
                    self._done = {
                        "success": success if isinstance(success, bool) else None,
                        "note": str(message.get("note") or ""),
                    }
                    reason = "the policy program finished"
                # anything else: ignored, so a newer client can add message types
        except ConnectionClosed:
            pass
        except Exception:  # noqa: BLE001 - never let a bad frame kill the reader silently
            log.exception("stream gateway reader failed")
            reason = "the stream gateway failed reading from the policy program"
        finally:
            with self._lock:
                self._client = None
                if not self._ended:
                    self._lost = reason
            log.info("policy program %r is gone: %s", name, reason)

    # -- target validation -------------------------------------------------------------

    def _reject(self, reason: str) -> None:
        with self._lock:
            self.rejected += 1
            self.last_reject = reason
            now = self._clock()
            report = now - self._last_reject_status_ns >= _REJECT_STATUS_PERIOD_S * 1e9
            if report:
                self._last_reject_status_ns = now
            client = self._client
            message = self._status_locked()
            first = self.rejected == 1
        if first or report:
            log.warning("rejected a policy target (%d so far): %s", message["rejected"], reason)
        if report and client is not None:
            self._send(client, message)

    def _on_target(self, message: dict) -> None:
        now = int(self._clock())
        parsed = self._parse(message, now)
        if isinstance(parsed, str):
            self._reject(parsed)
            return
        q, gripper, t_ns = parsed
        age_ms = (now - t_ns) / 1e6
        if age_ms > self.max_age_ms:
            # Valid but too old to act on. Not the program's error to fix (it may
            # be this process that stalled), so it is counted apart from rejections.
            with self._lock:
                self.late += 1
                self.max_late_ms = max(self.max_late_ms, age_ms)
                first = self.late == 1
            if first:
                log.info(
                    "dropped a policy target that arrived %.0f ms after it was sent "
                    "(limit %.0f ms); further late targets are only counted",
                    age_ms, self.max_age_ms,
                )
            return
        with self._lock:
            if self._ended:
                return  # the run is over: a late target is neither followed nor counted
            reason = self._jump_locked(q, now)
            if reason is None:
                for side, target in q.items():
                    self._reference[side] = (target, now)
                self._newest = StreamTarget(
                    seq=self.accepted, q=q, gripper=gripper, t_ns=t_ns, received_ns=now
                )
                self.accepted += 1
                self.last_accept_ns = now
        if reason is not None:
            self._reject(reason)

    def _parse(self, message: dict, now: int):
        """``(q, gripper, t_ns)`` for a well-formed target; else why it is rejected."""
        t_ns = message.get("t_ns")
        if isinstance(t_ns, bool) or not isinstance(t_ns, int):
            return "target has no integer t_ns timestamp"
        age_ms = (now - t_ns) / 1e6
        if age_ms < -_FUTURE_TOLERANCE_MS:
            return (f"timestamp is {-age_ms:.0f} ms in the future — t_ns must be this "
                    "machine's CLOCK_MONOTONIC")
        raw_q = message.get("q")
        if not isinstance(raw_q, dict) or not raw_q:
            return "target names no arm"
        q: dict = {}
        for side, values in raw_q.items():
            if side not in self.dof:
                return f"arm {side!r} is not commanded by this run (arms: {self.sides})"
            try:
                target = np.asarray(values, dtype=np.float64)
            except (TypeError, ValueError):
                return f"{side}: joint target is not a list of numbers"
            if target.shape != (self.dof[side],):
                return f"{side}: joint target has shape {target.shape}, expected ({self.dof[side]},)"
            if not np.all(np.isfinite(target)):
                return f"{side}: joint target is not finite"
            q[side] = target
        gripper: dict = {}
        raw_gripper = message.get("gripper")
        if raw_gripper is not None:
            if not isinstance(raw_gripper, dict):
                return "gripper must map arm -> value"
            for side, value in raw_gripper.items():
                if side not in self.gripper_sides:
                    return f"arm {side!r} has no gripper this run can command"
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return f"{side}: gripper target is not a number"
                value = float(value)
                if not 0.0 <= value <= 1.0:  # also false for NaN
                    return f"{side}: gripper target {value} is outside [0, 1]"
                gripper[side] = value
        return q, gripper, t_ns

    def allowed_jump(self, dt_s: float) -> float | None:
        """Largest per-joint step [rad] accepted ``dt_s`` after the previous target."""
        if self.max_joint_vel is None:
            return None
        dt = min(max(dt_s, 1.0 / self.command_rate_hz), self.jump_window_s)
        return self.max_joint_vel * self.jump_margin * dt

    def _jump_locked(self, q: dict, now: int) -> str | None:
        if self.max_joint_vel is None:
            return None
        for side, target in q.items():
            previous, since_ns = self._reference[side]
            dt_s = (now - since_ns) / 1e9
            allowed = self.allowed_jump(dt_s)
            step = np.abs(target - previous)
            joint = int(np.argmax(step))
            if float(step[joint]) > allowed:
                return (
                    f"{side}: joint {joint} jumps {float(step[joint]):.3f} rad from the "
                    f"previous target; at most {allowed:.3f} rad is accepted "
                    f"{dt_s * 1e3:.0f} ms after it (velocity cap {self.max_joint_vel:g} rad/s)"
                )
        return None
