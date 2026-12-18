"""Connect a policy program to a running eval and command the arm.

A policy program is an ordinary process you start yourself. It waits for the
control service to begin an eval run with the ``stream`` policy, then drives
that run's arm(s) until the run ends::

    from dfc_policy_client import PolicyClient

    client = PolicyClient("~/dual-flexiv-control/runtime", name="hold_home")
    for episode in client.episodes():          # blocks until a run starts
        rate = episode.rate()                  # the service's command rate
        while episode.active:
            episode.command(q={side: episode.home(side) for side in episode.sides})
            rate.sleep()

Reading is direct (shared memory, see :mod:`.streams`); only targets go over the
socket. Nothing here can move the arm except :meth:`Episode.command`, and every
target is still validated by the control service and guarded by the arm.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.exceptions import WebSocketException
from websockets.sync.client import unix_connect

from . import protocol
from .ring import SHM_DIR
from .ring import Samples
from .streams import Streams

log = logging.getLogger("dfc_policy_client")

#: How long the service may take to answer our hello.
_HELLO_TIMEOUT_S = 5.0


class StaleDataError(RuntimeError):
    """A stream's newest sample is too old to act on (its producer stalled or died)."""


class Rate:
    """Sleep to a fixed rate without accumulating drift.

    Paces against absolute deadlines; a tick that overruns by more than one
    period resets the schedule instead of bursting to catch up.
    """

    def __init__(self, hz: float) -> None:
        if not hz > 0:
            raise ValueError(f"rate must be positive, got {hz}")
        self.period_s = 1.0 / float(hz)
        self._next = time.monotonic() + self.period_s

    def sleep(self) -> None:
        now = time.monotonic()
        remaining = self._next - now
        if remaining > 0:
            time.sleep(remaining)
            self._next += self.period_s
        elif -remaining > self.period_s:
            self._next = now + self.period_s  # fell behind: restart the schedule
        else:
            self._next += self.period_s


class Episode:
    """One eval run this program is commanding. Created by :class:`PolicyClient`."""

    def __init__(self, ws, hello: dict, *, shm_dir: str = SHM_DIR) -> None:
        self._ws = ws
        self.info = hello
        """The service's raw hello (see :mod:`.protocol`)."""
        self.sides: list[str] = [str(s) for s in hello["sides"]]
        """The arms this program commands."""
        self.task: str = str(hello.get("task") or "")
        #: The task's config name (``task=<name>``); empty from an older service.
        self.task_name: str = str(hello.get("task_name") or "")
        self.instruction: str = str(hello.get("instruction") or "")
        self.dry_run: bool = bool(hello.get("dry_run", False))
        """True when targets are validated and recorded but never actuated."""
        limits = hello["limits"]
        self.command_rate_hz: float = float(limits["command_rate_hz"])
        self.max_age_ms: float = float(limits["max_age_ms"])
        self.max_joint_vel = limits.get("max_joint_vel")
        self.max_duration_s = hello.get("max_duration_s")
        self.streams = Streams(hello["streams_dir"], shm_dir=shm_dir)
        """Direct read access to every live stream."""
        self._arms: dict = hello["arms"]
        self._lock = threading.Condition()
        self._ended = threading.Event()
        self.end_reason: str | None = None
        self.end_detail: str = ""
        self.status: dict = {"accepted": 0, "rejected": 0, "late": 0, "last_reject": None}
        """The service's newest status (accepted/rejected target counts)."""
        self._thread = threading.Thread(
            target=self._receive, name="dfc-policy-episode", daemon=True
        )
        self._thread.start()

    # -- state ------------------------------------------------------------------

    @property
    def active(self) -> bool:
        """True while the run is live and this program may command it."""
        return not self._ended.is_set()

    @property
    def rejected(self) -> int:
        """How many of this program's targets the service has refused."""
        return int(self.status.get("rejected") or 0)

    @property
    def late(self) -> int:
        """How many valid targets arrived too old to act on (and were dropped)."""
        return int(self.status.get("late") or 0)

    def dof(self, side: str) -> int:
        return int(self._arm(side)["dof"])

    def has_gripper(self, side: str) -> bool:
        return bool(self._arm(side).get("gripper", False))

    def home(self, side: str) -> np.ndarray:
        """The task's home joint configuration for ``side`` [rad]."""
        home = self._arm(side).get("home")
        if home is None:
            raise KeyError(f"the task defines no home pose for arm {side!r}")
        return np.asarray(home, dtype=np.float64)

    def rate(self, hz: float | None = None) -> Rate:
        """A pacer at ``hz`` (default: the rate the service consumes targets at)."""
        return Rate(self.command_rate_hz if hz is None else hz)

    def wait(self, timeout_s: float | None = None) -> bool:
        """Block until the run ends; True if it did within ``timeout_s``."""
        return self._ended.wait(timeout_s)

    def wait_status(self, previous: dict, timeout_s: float) -> None:
        """Wait for a new status snapshot or the end of the episode."""
        with self._lock:
            self._lock.wait_for(lambda: self.status is not previous or not self.active, timeout_s)

    # -- reading ------------------------------------------------------------------

    def q(self, side: str, max_age_s: float | None = 0.5) -> np.ndarray:
        """The arm's newest measured joint positions [rad].

        Raises :class:`StaleDataError` if the newest sample is older than
        ``max_age_s`` (None disables the check) — acting on a frozen reading is
        worse than stopping.
        """
        return self._fresh(f"{side}/q", max_age_s)

    def wait_q(self, side: str, timeout_s: float = 5.0, max_age_s: float = 0.2) -> np.ndarray:
        """Wait for a fresh joint reading and return it; use this for the first one.

        Telemetry can pause for a moment as a run begins (the arm's controller
        is handed the robot). Raises :class:`StaleDataError` if no reading newer
        than ``max_age_s`` arrives within ``timeout_s`` or the run ends first.
        """
        deadline = time.monotonic() + float(timeout_s)
        while True:
            try:
                return self.q(side, max_age_s=max_age_s)
            except StaleDataError:
                if not self.active or time.monotonic() >= deadline:
                    raise
            time.sleep(0.005)

    def latest(self, name: str) -> Samples:
        """The newest sample of any stream (``.n`` is 0 before the first one)."""
        return self.streams.latest(name)

    def last(self, name: str, k: int) -> Samples:
        """Up to the newest ``k`` samples of any stream, oldest -> newest."""
        return self.streams.last(name, k)

    def image(self, name: str, max_age_s: float | None = None) -> np.ndarray | None:
        """The newest frame of a camera stream such as ``cam/static/left``."""
        return self.streams.image(name, max_age_s=max_age_s)

    def _fresh(self, name: str, max_age_s: float | None) -> np.ndarray:
        samples = self.streams.latest(name)
        if not samples.n:
            raise StaleDataError(f"stream {name!r} has produced no sample yet")
        age = samples.age_s()
        if max_age_s is not None and age > max_age_s:
            raise StaleDataError(
                f"stream {name!r}: newest sample is {age:.2f}s old (limit {max_age_s}s)"
            )
        return samples.newest

    # -- commanding -----------------------------------------------------------------

    def command(self, q: dict, gripper: dict | None = None,
                gripper_force: dict | None = None, *, order: tuple[int, int] | None = None,
                controllers: dict | None = None) -> bool:
        """Send one absolute joint target per arm; False once the run has ended.

        ``q`` maps side -> joint positions [rad]; arms left out hold their last
        target. ``gripper`` optionally maps side -> 0 (open) .. 1 (closed).
        ``gripper_force`` optionally maps side -> grip force cap [N] (or None
        for the arm's configured force); it holds until changed.
        ``controllers`` maps commanded sides to complete profiles when the
        service advertises ``dynamic_control=1``. Repeat a zero-wrench profile
        until ``status["controllers"]`` confirms its normalized settings, then
        send fresh wrench targets. See :mod:`.protocol`.
        Raises :class:`ValueError` for a target this program could never have
        meant (unknown arm, wrong length, NaN) — those are bugs, not run events.
        """
        if not q:
            raise ValueError("command needs a joint target for at least one arm")
        message: dict = {"type": protocol.TARGET, "q": {}}
        if controllers:
            if self.info.get("dynamic_control") != 1:
                raise ValueError("this run does not support dynamic arm control")
            if not isinstance(controllers, dict) or not controllers.keys() <= q.keys():
                raise ValueError("controller profiles require matching arm targets")
            message["controllers"] = controllers
        if order is not None:
            if not self.info.get("lookahead_steps"):
                raise ValueError("ordered targets require a negotiated skill window")
            message["order"] = order
        for side, target in q.items():
            dof = self.dof(side)
            arr = np.asarray(target, dtype=np.float64).ravel()
            if arr.shape != (dof,):
                raise ValueError(
                    f"target for arm {side!r} has {arr.size} values, expected {dof}"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"target for arm {side!r} is not finite: {arr}")
            message["q"][str(side)] = arr.tolist()
        if gripper:
            message["gripper"] = {}
            for side, value in gripper.items():
                if not self.has_gripper(side):
                    raise ValueError(f"arm {side!r} has no gripper to command")
                value = float(value)
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"gripper target for {side!r} must be in [0, 1], got {value}")
                message["gripper"][str(side)] = value
        if gripper_force:
            message["gripper_force"] = {}
            for side, value in gripper_force.items():
                if not self.has_gripper(side):
                    raise ValueError(f"arm {side!r} has no gripper to command")
                if value is not None:
                    value = float(value)
                    if not 0.0 < value < float("inf"):
                        raise ValueError(f"gripper_force for {side!r} must be a positive "
                                         f"number of newtons, got {value}")
                message["gripper_force"][str(side)] = value
        message["t_ns"] = time.monotonic_ns()
        return self._send(message)

    def done(self, success: bool | None = None, note: str = "", timeout_s: float = 10.0,
             *, error: str | None = None, agent_exit: bool = False) -> str | None:
        """Tell the service this episode is finished; returns the end reason.

        The service ends the run and saves the recording. ``success`` (optional)
        is recorded as the episode's outcome. ``error`` says the program failed
        (it raised, or refused to go on): the service then reports the run as
        failed with that reason, not as a normal finish.
        """
        message = {
            "type": protocol.DONE,
            "success": None if success is None else bool(success),
            "note": str(note),
        }
        if agent_exit:
            if self.info.get("agent_exit") is not True or success is not None or error:
                raise ValueError("agent exit requires controller support and no verdict or error")
            message["agent_exit"] = True
        if error:
            message["error"] = str(error)
        self._send(message)
        self._ended.wait(timeout_s)
        return self.end_reason

    # -- lifecycle ----------------------------------------------------------------

    def close(self) -> None:
        """Disconnect. If the run is still live this ends it (the episode is saved)."""
        self._finish(protocol.END_DISCONNECTED, "closed by the program")
        try:
            self._ws.close()
        except Exception:  # noqa: BLE001 - already closed / broken pipe
            pass
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)
        self.streams.close()

    def __enter__(self) -> "Episode":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- internals ----------------------------------------------------------------

    def _arm(self, side: str) -> dict:
        if side not in self.sides:
            raise ValueError(
                f"this program does not command arm {side!r} (it commands {self.sides})"
            )
        return self._arms[side]

    def _send(self, message: dict) -> bool:
        if self._ended.is_set():
            return False
        try:
            self._ws.send(protocol.encode(message))
            return True
        except (ConnectionClosed, OSError):
            self._finish(protocol.END_DISCONNECTED, "connection to the control service lost")
            return False

    def _finish(self, reason: str, detail: str) -> None:
        with self._lock:
            if self._ended.is_set():
                return
            self.end_reason, self.end_detail = reason, detail
            self._ended.set()
            self._lock.notify_all()
        log.info("episode ended: %s%s", reason, f" ({detail})" if detail else "")

    def _receive(self) -> None:
        while True:
            try:
                frame = self._ws.recv()
            except (ConnectionClosed, OSError):
                self._finish(protocol.END_DISCONNECTED, "connection to the control service lost")
                return
            try:
                message = protocol.decode(frame)
            except protocol.ProtocolError as exc:
                log.warning("ignoring a malformed message from the control service: %s", exc)
                continue
            kind = message["type"]
            if kind == protocol.STATUS:
                previous = self.rejected
                with self._lock:
                    self.status = message
                    self._lock.notify_all()
                if self.rejected > previous:
                    log.warning(
                        "control service rejected a target: %s (%d rejected so far)",
                        message.get("last_reject"), self.rejected,
                    )
            elif kind == protocol.END:
                self._finish(str(message.get("reason") or protocol.END_ERROR),
                             str(message.get("detail") or ""))
                return


class PolicyClient:
    """Waits for eval runs and hands each one to the program as an :class:`Episode`."""

    def __init__(
        self,
        runtime_dir: str | os.PathLike | None = None,
        *,
        socket: str | None = None,
        name: str | None = None,
        program: dict | None = None,
        retry_s: float = 0.5,
        shm_dir: str = SHM_DIR,
    ) -> None:
        """``runtime_dir`` is the control service's runtime directory (default:
        ``$DFC_RUNTIME_DIR`` or ``./runtime``); ``socket`` overrides the socket
        path derived from it. ``name`` identifies this program in the service's
        logs and recordings. ``program`` (optional, plain JSON values) says what
        this program runs, e.g. ``{"entry": ..., "source_sha": ..., "arguments": ...}``;
        the service records it with the episode."""
        if runtime_dir is None:
            runtime_dir = os.environ.get("DFC_RUNTIME_DIR", "runtime")
        self.runtime_dir = os.path.abspath(os.path.expanduser(str(runtime_dir)))
        self.socket = socket or protocol.socket_path(self.runtime_dir)
        self.name = name or os.path.basename(sys.argv[0] or "") or "policy"
        self.program = dict(program) if program else None
        self.retry_s = float(retry_s)
        self._shm_dir = shm_dir

    def streams(self) -> Streams:
        """Read access to the running session's streams, with or without a run."""
        return Streams.open(self.runtime_dir, shm_dir=self._shm_dir)

    def episodes(self, timeout_s: float | None = None):
        """Yield one :class:`Episode` per eval run, forever.

        Blocks between runs. With ``timeout_s``, stops iterating once no run has
        started for that long. Each episode is closed when the loop body moves
        on, so leaving the body early ends that run.
        """
        while True:
            episode = self.wait_for_episode(timeout_s)
            if episode is None:
                return
            try:
                yield episode
            finally:
                episode.close()

    def wait_for_episode(self, timeout_s: float | None = None) -> Episode | None:
        """Block until an eval run accepts this program; None on timeout.

        Raises :class:`~.protocol.ProtocolError` if the control service speaks an
        incompatible protocol version (retrying cannot fix that).
        """
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        announced = False
        while True:
            episode = self._try_connect()
            if episode is not None:
                log.info(
                    "commanding %s for task %r%s", ", ".join(episode.sides), episode.task,
                    " (dry run)" if episode.dry_run else "",
                )
                return episode
            if not announced:
                log.info("waiting for an eval run with the stream policy (%s)", self.socket)
                announced = True
            if deadline is not None and time.monotonic() >= deadline:
                return None
            time.sleep(self.retry_s)

    def _try_connect(self) -> Episode | None:
        try:
            ws = self._open()
        except (OSError, WebSocketException, TimeoutError, EOFError):
            # No run is listening right now. That includes a gateway caught in the
            # middle of shutting down (the previous run just ended), which accepts
            # the connection and drops it before the handshake completes.
            return None
        try:
            ws.send(protocol.encode({
                "type": protocol.HELLO, "protocol": protocol.PROTOCOL_VERSION,
                "name": self.name, "pid": os.getpid(),
                **({"program": self.program} if self.program else {}),
            }))
            message = protocol.decode(ws.recv(timeout=_HELLO_TIMEOUT_S))
            if message["type"] == protocol.END:
                reason = message.get("reason")
                if reason == protocol.END_PROTOCOL:
                    raise protocol.ProtocolError(
                        str(message.get("detail") or "the control service refused this client")
                    )
                log.debug("control service declined: %s", reason)
                ws.close()
                return None  # e.g. busy: another program is commanding this run
            hello = protocol.check_server_hello(message)
        except protocol.ProtocolError:
            ws.close()
            raise
        except (WebSocketException, TimeoutError, OSError, EOFError):
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
            return None
        return Episode(ws, hello, shm_dir=self._shm_dir)

    def _open(self):
        kwargs = dict(
            open_timeout=2.0,
            compression=None,  # tiny local messages: compression only adds latency
            max_size=protocol.MAX_MESSAGE_BYTES,
        )
        try:
            opened = unix_connect(self.socket, "ws://localhost/policy", proxy=None, **kwargs)
        except TypeError:  # websockets < 15 has no ``proxy`` argument
            opened = unix_connect(self.socket, "ws://localhost/policy", **kwargs)
        # Entering is how websockets >= 17 wants a connection taken; on older
        # versions it returns the connection itself. Episode.close() closes it.
        return opened.__enter__()
