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

* well-formed: known arm, right length, finite, gripper within ``[0, 1]``,
  grip force cap positive and finite (the arm clamps it to the gripper's range);
* fresh: sent no more than ``max_age_ms`` ago on the shared monotonic clock;
* reachable: no further from the previous accepted target than the arm's
  velocity cap covers in the time since (the *jump guard*);
* clear: it does not put the arm, its gripper or wrist camera into itself, the
  other arm, the mount or the table (the *workspace gate*,
  :mod:`.workspace_gate`). Ordered continuous skills can discard a refused
  preview and restart from the last posted command. Other streams stop
  because the sender cannot establish which target was posted.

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
import json
import logging
import math
import os
import socket
import threading
import time
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from ..configs import StreamPolicyCfg
from ..control.dynamic import validate_profile
from .lookahead import TargetWindow
from .workspace_gate import TargetRefusal

log = logging.getLogger(__name__)

#: How many late targets are described in full; the rest are only counted.
_LATE_EVENTS = 8

PROTOCOL_VERSION = 1

HELLO = "hello"
STATUS = "status"
END = "end"
TARGET = "target"
DONE = "done"
PROGRESS = "progress"

#: The skill server's protocol (``policy.kind=skills``), see :class:`SkillGateway`.
SKILL_BACKEND = "dfc-skill-server"
SKILL_PROTOCOL_VERSION = 1
START = "start"
ACCEPT = "accept"
REFUSED = "refused"

END_FINISHED = "finished"
END_STOPPED = "stopped"
END_DONE = "done"
END_BUSY = "busy"
END_PROTOCOL = "protocol"
END_ERROR = "error"

MAX_MESSAGE_BYTES = 1 << 16

#: How long a new connection may take to send its hello.
_HELLO_TIMEOUT_S = 5.0
#: How long a skill server may take to accept a run hello (it composes the rig).
_SKILL_ACCEPT_TIMEOUT_S = 30.0
#: The largest results report kept with the episode, encoded as JSON.
_PROGRESS_LIMIT = 512 * 1024
#: The longest program error kept from a ``done`` message.
_ERROR_LIMIT = 4000
#: Rejections are reported at most this often (a broken program rejects at 200 Hz).
_REJECT_STATUS_PERIOD_S = 0.1
#: A target stamped this far ahead of our clock was not stamped on this machine.
_FUTURE_TOLERANCE_MS = 5.0


def _plain_program(value, limit: int = 8192) -> dict | None:
    """A client's ``program`` description, reduced to small plain JSON values.

    It is only a label for the recording: anything that is not a dict of
    JSON-serialisable values under ``limit`` bytes is dropped rather than refused.
    """
    if not isinstance(value, dict):
        return None
    try:
        text = json.dumps(value)
    except (TypeError, ValueError):
        return None
    return json.loads(text) if len(text) <= limit else None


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
    """One parsed row. Only validated targets may leave the gateway for dispatch."""

    seq: int
    """Position in the sequence of accepted targets (0-based, gap-free)."""

    q: dict
    """``{side: (dof,) float64}`` absolute joint positions [rad]."""

    gripper: dict
    """``{side: float}`` in ``[0, 1]``; only the sides the program named."""

    t_ns: int
    """The program's send time (CLOCK_MONOTONIC ns)."""

    received_ns: int
    """When the gateway received it (CLOCK_MONOTONIC ns)."""

    gripper_force: dict = field(default_factory=dict)
    """``{side: N or None}`` grip force cap from this target on (None: back to the
    arm's configured force); only the sides the program named."""

    controllers: dict = field(default_factory=dict)
    """Complete per-side controller profiles accompanying this target."""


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
        task_name: str = "",
        instruction: str = "",
        policy: str = "",
        dry_run: bool = False,
        dynamic_control: bool = False,
        max_duration_s: float | None = None,
        command_rate_hz: float = 200.0,
        max_age_ms: float = StreamPolicyCfg.max_age_ms,
        max_joint_vel: float | None = None,
        jump_margin: float = StreamPolicyCfg.jump_margin,
        jump_window_s: float = StreamPolicyCfg.jump_window_s,
        workspace_gate=None,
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
        #: ``check({side: q}, previous) -> reason | None``; None: no workspace gate.
        self.workspace_gate = workspace_gate
        #: Why the workspace gate blocked the stream; set once, never cleared.
        self.blocked: str | None = None
        home = home or {}
        self._hello = {
            "type": HELLO,
            "protocol": PROTOCOL_VERSION,
            "run_id": str(run_id),
            "streams_dir": str(streams_dir),
            "task": str(task),
            "task_name": str(task_name),
            "instruction": str(instruction),
            "policy": str(policy),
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
                "workspace_gate": workspace_gate is not None,
            },
        }

        self._lock = threading.Lock()
        self.controllers: dict[str, dict] = {}
        if dynamic_control and not dry_run:
            self._hello["dynamic_control"] = 1
        self._send_lock = threading.Lock()
        self._workspace_lock = threading.Lock()
        self._server = None
        self._thread: threading.Thread | None = None
        self._client = None
        self._claimed = False       # a program has been admitted (at most one per run)
        self._ended = False         # end() was called: nobody else gets in
        self._connected = threading.Event()
        self._lost: str | None = None
        self._done: dict | None = None
        self._newest: StreamTarget | None = None
        self._expired_seq = -1
        self._reference: dict = {}  # side -> (q, accepted_ns)
        self._last_reject_status_ns = 0
        self.client_name: str | None = None
        #: What the program says it runs (its hello's optional ``program``): kept
        #: only as plain JSON values, recorded with the episode.
        self.client_program: dict | None = None
        #: The program's newest ``progress``/``done`` results (plain JSON), if any.
        self.progress: dict | None = None
        self.connected_ns: int | None = None
        self.last_accept_ns: int | None = None
        self.accepted = 0
        self.rejected = 0
        self.late = 0
        self.max_late_ms = 0.0
        #: The first late targets, each with where it was caught and how its age divides
        #: between the way here and the wait in this process. Sent in every status.
        self.late_events: list[dict] = []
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
        """The program's ``done`` message (``success``, ``note``), once sent.

        It also has ``error`` when the program said it failed.
        """
        return self._done

    def newest(self) -> StreamTarget | None:
        """The newest accepted target, or None before the first one."""
        return self._newest

    def for_dispatch(self, last_seq: int, last_posted: dict) -> StreamTarget | None:
        """Validate any shortcut created by taking the latest accepted command."""
        target = self.newest()
        if target is None or target.seq in (last_seq, self._expired_seq) or self.blocked:
            return None
        if self.workspace_gate is not None and target.seq != last_seq + 1:
            reason = self._check_workspace(target.q, last_posted)
            if reason:
                self._reject(reason)
                return None
        if self._drop_if_late(target.t_ns, "dispatch", target.received_ns):
            self._expired_seq = target.seq
            return None
        return target if not self.blocked else None

    def _check_workspace(self, q, previous, *, preview=False):
        with self._workspace_lock:
            if self.blocked:
                return self.blocked
            try:
                reason = self.workspace_gate.check(q, previous)
            except Exception as exc:
                reason = f"workspace check failed: {exc}"
            if preview and isinstance(reason, TargetRefusal):
                # Only ordered proposals can be rolled back. A failed check of the
                # actual pose (e.g. during force control) must still stop the run.
                return str(reason)
            if reason:
                with self._lock:
                    self.blocked = str(reason)
                log.error("workspace gate blocked the policy stream: %s", reason)
            return reason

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
            **({"controllers": self.controllers} if self.controllers else {}),
            "type": STATUS, "t_ns": int(self._clock()), "accepted": self.accepted,
            "rejected": self.rejected, "late": self.late, "last_reject": self.last_reject,
            # How old the oldest dropped target was: 51 ms is jitter, half a second a stall.
            "max_late_ms": round(self.max_late_ms, 1),
            **({"late_events": list(self.late_events)} if self.late_events else {}),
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
                self.client_program = _plain_program(first.get("program"))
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
        self._read(ws, name)

    def _read(self, ws, name: str) -> None:
        """Follow the admitted program's messages until it goes away."""
        from websockets.exceptions import ConnectionClosed  # noqa: PLC0415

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
                    done = {
                        "success": success if isinstance(success, bool) else None,
                        "note": str(message.get("note") or ""),
                    }
                    error = message.get("error")
                    if error:
                        # The program failed: the run is reported as failed, never
                        # as a success whatever ``success`` says.
                        done["error"] = str(error)[:_ERROR_LIMIT]
                        done["success"] = False
                    self._done = done
                    if message.get("results") is not None:
                        self.progress = _plain_program(message.get("results"), _PROGRESS_LIMIT)
                    reason = "the policy program finished"
                elif message["type"] == PROGRESS:
                    # What the program reports it has found so far: kept for the record.
                    self.progress = _plain_program(message.get("results"), _PROGRESS_LIMIT)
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

    def _drop_if_late(self, t_ns, where="arrival", received_ns=None, **detail):
        now = self._clock()
        age_ms = (now - t_ns) / 1e6
        if age_ms > self.max_age_ms:
            # Valid but too old to act on. Not the program's error to fix (it may
            # be this process that stalled), so it is counted apart from rejections.
            event = {"where": where, "age_ms": round(age_ms, 1), "limit_ms": self.max_age_ms, "t_ns": int(t_ns)}
            if received_ns is not None:
                # The way here (sender, socket, this process reading it) against the wait in here.
                event["transit_ms"] = round((received_ns - t_ns) / 1e6, 1)
                event["waited_ms"] = round((now - received_ns) / 1e6, 1)
            try:
                event["load_1m"] = round(os.getloadavg()[0], 2)
            except OSError:
                pass
            event.update(detail)
            with self._lock:
                self.late += 1
                self.max_late_ms = max(self.max_late_ms, age_ms)
                kept = len(self.late_events) < _LATE_EVENTS
                if kept:
                    self.late_events.append(event)
            if kept:
                log.warning("dropped a late policy target: %s%s", event,
                            "" if len(self.late_events) < _LATE_EVENTS else "; further late targets are only counted")
            return True
        return False

    def _on_target(self, message: dict) -> None:
        now = int(self._clock())
        parsed = self._parse(message, now)
        if isinstance(parsed, str):
            self._reject(parsed)
            return
        q, gripper, gripper_force, t_ns, controllers = parsed
        if self._drop_if_late(t_ns, "arrival", now):
            return
        with self._lock:
            if self._ended:
                return  # the run is over: a late target is neither followed nor counted
            reason = self.blocked or self._jump_locked(q, now)
            previous = {side: self._reference[side][0] for side in q}
        if reason is None and self.workspace_gate is not None:
            reason = self._check_workspace(q, previous)
            if reason is None and self._drop_if_late(t_ns, "after the workspace check", now):
                return
        with self._lock:
            if self._ended:
                return
            reason = reason or self.blocked
            if reason is None:
                for side, target in q.items():
                    self._reference[side] = (target, now)
                self._newest = StreamTarget(
                    seq=self.accepted, q=q, gripper=gripper, t_ns=t_ns, received_ns=now,
                    gripper_force=gripper_force,
                    controllers=controllers,
                )
                self.accepted += 1
                self.last_accept_ns = now
        if reason is not None:
            self._reject(reason)

    def _parse(self, message: dict, now: int):
        """Return a validated target tuple or the reason it was rejected."""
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
        gripper_force: dict = {}
        raw_force = message.get("gripper_force")
        if raw_force is not None:
            if not isinstance(raw_force, dict):
                return "gripper_force must map arm -> newtons"
            for side, value in raw_force.items():
                if side not in self.gripper_sides:
                    return f"arm {side!r} has no gripper this run can command"
                if value is None:  # back to the arm's configured force
                    gripper_force[side] = None
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    return f"{side}: gripper_force is not a number"
                value = float(value)
                if not 0.0 < value < math.inf:  # also false for NaN
                    return f"{side}: gripper_force {value} N must be positive and finite"
                gripper_force[side] = value
        controllers = {}
        if "controllers" in message:
            profiles = message["controllers"]
            if not self._hello.get("dynamic_control"):
                return "this run does not support dynamic arm control"
            if not isinstance(profiles, dict) or not profiles or not profiles.keys() <= q.keys():
                return "controllers must name arms with a matching joint target"
            for side, profile in profiles.items():
                try:
                    controllers[side] = validate_profile(profile)
                except (TypeError, ValueError, OverflowError) as exc:
                    return f"{side}: invalid controller: {exc}"
        return q, gripper, gripper_force, t_ns, controllers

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
            if reason := self._jump({side: target}, {side: previous}, (now - since_ns) / 1e9):
                return reason
        return None

    def _jump(self, q, previous, dt_s):
        allowed = self.allowed_jump(dt_s)
        if allowed is None:
            return None
        for side, target in q.items():
            step = np.abs(target - previous[side])
            joint = int(np.argmax(step))
            if float(step[joint]) > allowed:
                return (
                    f"{side}: joint {joint} jumps {float(step[joint]):.3f} rad from the "
                    f"previous target; at most {allowed:.3f} rad is accepted "
                    f"{dt_s * 1e3:.0f} ms after it (velocity cap {self.max_joint_vel:g} rad/s)"
                )
        return None


class SkillRefused(RuntimeError):
    """The skill server is unreachable, is not a skill server, or refused the run."""


class SkillGateway(StreamGateway):
    """The same gate, dialling out to a skill server instead of listening.

    ``policy.kind=skills``: the control service connects to the skill server at
    ``host:port`` like any policy server and reads its metadata frame. It sends
    the stream hello plus the skill, its arguments and the library commit, and
    waits for ``accept``. It then sends ``start`` with the pose the arm holds.
    Continuous full-rig skills can negotiate ordered lookahead. Other clients
    continue to push the latest target as a streaming program does.
    """

    def __init__(self, uri: str, *, skill: str, arguments: dict | None = None,
                 commit: str = "", connect_timeout_s: float = 5.0,
                 continuous: bool = False,
                 lookahead_steps: int = StreamPolicyCfg.collision_lookahead_steps, **kwargs) -> None:
        super().__init__(uri, **kwargs)
        self.uri = str(uri)
        self.skill = str(skill)
        self.arguments = dict(arguments or {})
        self.commit = str(commit or "")
        self.continuous = continuous
        self.lookahead: TargetWindow | None = None
        self._lookahead_steps = lookahead_steps
        self.connect_timeout_s = float(connect_timeout_s)
        #: The server's metadata frame, once connected.
        self.server_metadata: dict = {}
        #: The server's ``accept``: skill, commit, source hash, arguments, needs.
        self.accepted_run: dict | None = None

    def _on_target(self, message: dict) -> None:
        if self.lookahead is None:
            return super()._on_target(message)
        now = self._clock()
        parsed = self._parse(message, now)
        order = message.get("order")
        if isinstance(parsed, str):
            reason = parsed
        elif (not isinstance(order, (tuple, list)) or len(order) != 2
              or any(type(x) is not int for x in order) or order[0] < 0 or order[1] < 1):
            reason = "invalid skill target order"
        else:
            q, gripper, force, stamp, controllers = parsed
            target = StreamTarget(order[1] - 1, q, gripper, stamp, now, force, controllers)
            reason = self.lookahead.append(order[0], target)
        if reason:
            # Continuing past a missing predecessor would create an unchecked shortcut.
            self.blocked = self.blocked or reason
            self._reject(reason)

    def for_dispatch(self, last_seq: int, last_posted: dict) -> StreamTarget | None:
        if self.lookahead is None:
            return super().for_dispatch(last_seq, last_posted)
        return self.lookahead.next_target(last_seq)

    def _status_locked(self):
        status = super()._status_locked()
        if self.lookahead is not None:
            status["order"] = self.lookahead.order
            status["workspace_rejections"] = self.lookahead.workspace_rejections
        return status

    def start(self, origin: dict, *, before_start=None) -> None:
        """Connect, have the run accepted, and hand the server the arm.

        A hardware rollout can establish its measured hold after ACCEPT,
        before START enables the skill server's sender and freshness checks.
        Returning False from before_start means the operator stopped the run.

        Raises :class:`SkillRefused` with the server's reason when it is not
        reachable or refuses; nothing has been sent to the arm by then.
        """
        import msgpack  # noqa: PLC0415 - optional dependency
        from websockets.exceptions import WebSocketException  # noqa: PLC0415
        from websockets.sync.client import connect  # noqa: PLC0415

        if not self.skill:
            raise SkillRefused("no skill was chosen for this run (policy.skill.name is empty)")
        timeout = self.connect_timeout_s
        try:
            ws = connect(self.uri, compression=None, max_size=MAX_MESSAGE_BYTES * 16,
                         open_timeout=timeout)
        except (OSError, TimeoutError, WebSocketException) as exc:
            raise SkillRefused(f"the skill server at {self.uri} is not reachable: {exc}") from exc
        try:
            try:
                metadata = msgpack.unpackb(ws.recv(timeout=timeout), raw=False,
                                           strict_map_key=False)
            except Exception as exc:  # noqa: BLE001 - one reason for the operator
                raise SkillRefused(f"{self.uri} sent no metadata frame: {exc}") from exc
            if not isinstance(metadata, dict) or metadata.get("serving_backend") != SKILL_BACKEND:
                raise SkillRefused(f"{self.uri} is not a skill server "
                                   f"(it says it is {metadata.get('serving_backend')!r})"
                                   if isinstance(metadata, dict) else
                                   f"{self.uri} is not a skill server")
            if metadata.get("protocol") != SKILL_PROTOCOL_VERSION:
                raise SkillRefused(f"the skill server speaks protocol {metadata.get('protocol')!r}, "
                                   f"this control service {SKILL_PROTOCOL_VERSION}")
            self.server_metadata = metadata
            profile = ({"agent_mode": "continuous", "profile": self.skill}
                       if self.continuous else {})
            gate = self.workspace_gate
            if (self.continuous and gate is not None
                    and set(getattr(gate, "sides", ())) == set(self.sides)
                    and set(getattr(gate, "rig_sides", ())) == set(self.sides)):
                profile["ordered_targets"] = True
            self._send(ws, {**self._hello, "protocol": SKILL_PROTOCOL_VERSION,
                            "skill": self.skill, "arguments": self.arguments,
                            "commit": self.commit, **profile})
            try:
                # The server reads the rig config and parameters before answering.
                reply = self._decode(ws.recv(timeout=max(timeout, _SKILL_ACCEPT_TIMEOUT_S)))
            except Exception as exc:  # noqa: BLE001
                raise SkillRefused(f"the skill server did not answer the run hello: {exc}") from exc
            if reply is None or reply.get("type") == REFUSED:
                why = (reply or {}).get("reason") or "no reason given"
                raise SkillRefused(f"the skill server refused {self.skill}: {why}")
            if reply.get("type") != ACCEPT:
                raise SkillRefused(f"the skill server answered {reply.get('type')!r} to the hello")
            # The service may have restarted on the same port since preflight.
            # Refuse a changed contract before sending START or posting a target.
            if (reply.get("agent_mode") == "continuous") != self.continuous:
                raise SkillRefused("the skill server changed continuous rollout mode since check")
            if self.continuous and (
                reply.get("profile") != self.skill or reply.get("skill") != self.skill
                or (self.commit and reply.get("commit") != self.commit)
            ):
                raise SkillRefused("the skill server changed the checked profile or library commit")
            if profile.get("ordered_targets") and "ordered_rate_hz" in reply:
                rate = reply["ordered_rate_hz"]
                if type(rate) not in (float, int) or not 0 < rate <= self.command_rate_hz:
                    raise SkillRefused("skill server offered an invalid ordered target rate")
                # Leave room for validation, the control tick and socket jitter.
                capacity = min(self._lookahead_steps, max(1, int(self.max_age_ms * rate / 1000) - 2))
                self.lookahead = TargetWindow(self, origin, rate, capacity)
            if before_start is not None and not before_start():
                ws.close()
                return
        except BaseException:
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
            raise
        self.accepted_run = _plain_program(reply, limit=65536) or {}
        if self.continuous and not self.accepted_run:
            # A large catalogue or summary must not erase the recording's
            # identity. Keep the small join keys even when details are omitted.
            keys = ("launch_id", "profile", "agent_mode", "commit", "library_sha",
                    "parameters_sha256", "source_sha", "worker_image")
            self.accepted_run = _plain_program({k: reply[k] for k in keys if k in reply}) or {}
        now = self._clock()
        with self._lock:
            self._reference = {
                side: (np.asarray(origin[side], dtype=np.float64).ravel()[: self.dof[side]].copy(), now)
                for side in self.sides
            }
            self._claimed = True
            self._client = ws
            self.client_name = f"skill server: {self.skill}"
            self.client_program = {
                key: self.accepted_run.get(key)
                for key in ("skill", "commit", "dirty", "source_sha", "arguments")
            }
            if self.continuous:
                self.client_program.update(skill=None, profile=self.skill,
                                           launch_id=self.accepted_run.get("launch_id"))
            self.connected_ns = now
        timing = {}
        if self.lookahead is not None:
            self.lookahead.start()
            timing["lookahead_steps"] = self.lookahead.capacity
            log.info("ordered collision lookahead: %d outstanding at %.1f Hz",
                     self.lookahead.capacity, rate)
        self._send(ws, {"type": START, "t_ns": int(now), **timing,
                        "origin": {side: [float(x) for x in q]
                                   for side, (q, _ns) in self._reference.items()}})
        self._connected.set()
        self._thread = threading.Thread(target=self._read, args=(ws, self.client_name),
                                        name="dfc-skill-gateway", daemon=True)
        self._thread.start()
        log.info("skill server %s accepted %s at %s", self.uri, self.skill,
                 self.accepted_run.get("commit"))

    def close(self) -> None:
        """End the run on the server and stop reading. Idempotent."""
        self.end(END_STOPPED)
        if self.lookahead is not None:
            self.lookahead.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
