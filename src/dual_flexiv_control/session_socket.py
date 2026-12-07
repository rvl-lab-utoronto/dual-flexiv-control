r"""The session daemon's local control socket: acknowledged commands + pushed state.

A second, richer transport beside the daemon's stdin JSON lines (see
:mod:`dual_flexiv_control.session`). It exists so the daemon no longer has to be
a child of one UI process: any number of local clients — the dashboard, a second
frontend, ``dfc-sessionctl`` — can attach to the same daemon, and a UI restart
does not have to tear the rig session down.

**Transport**: a ``SOCK_STREAM`` UNIX socket (mode 0600) at
:func:`socket_path`, newline-delimited JSON both ways.

Client → daemon, one JSON object per line:

* any daemon command (``{"cmd": "start", …}``, ``{"cmd": "stop"}``, …) exactly
  as on stdin. Add ``"id": <any JSON scalar>`` to get a reply.
* ``{"cmd": "hello", "owner": true|false, "subscribe": true|false}`` — declare
  this connection. An **owner** holds a lease on the session (below); a
  **subscriber** receives every state change.
* ``{"cmd": "ping"}`` — renews an owner's lease (any line does).

Daemon → client:

* ``{"reply": <id>, "cmd": <kind>, "message": <str|null>, "state": {…}}`` — sent
  once the command has been handled. ``message`` is the operator feedback *this*
  command produced (e.g. why a start was refused), ``null`` if it produced none;
  ``state`` is the full session state right after it.
* ``{"state": {…}}`` — pushed to subscribers whenever the daemon publishes state
  (every change, plus the ~1 Hz heartbeat). Same dict as ``session.json``.

**Owner lease** (only enforced by a daemon started with ``--detached``): the
stdin transport guarantees a dead dashboard can never leave robots held, because
EOF shuts the daemon down. A detached daemon replaces that with a lease: an
owner connection must send a line at least every ``lease_timeout_s``. A process
that dies drops its connection; one that hangs stops pinging — either way its
lease lapses, and once no owner holds a valid lease the daemon reacts (see
``SessionDaemon._tend_owner_lease``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import selectors
import socket
import threading
import time
from collections.abc import Callable

log = logging.getLogger(__name__)

#: An owner whose newest line is older than this no longer holds the session.
DEFAULT_LEASE_TIMEOUT_S = 10.0
#: A client that cannot take a message within this long is dropped.
_SEND_TIMEOUT_S = 0.5
_MAX_LINE_BYTES = 1 << 20


def socket_path(runtime_dir: str | os.PathLike[str]) -> str:
    """The control socket address for the session owning ``runtime_dir``.

    Deliberately NOT inside the runtime dir: ``sun_path`` is capped at ~107
    bytes and runtime dirs can be arbitrarily deep. The name is a digest of the
    absolute runtime dir, so daemon and clients derive the same short path.
    """
    digest = hashlib.sha1(os.path.abspath(str(runtime_dir)).encode()).hexdigest()[:16]
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base or not os.path.isdir(base):
        base = os.path.join("/tmp", f"dfc-{os.getuid()}")
        os.makedirs(base, mode=0o700, exist_ok=True)
    return os.path.join(base, f"dfc-session-{digest}.sock")


def _encode(obj: dict) -> bytes:
    return (json.dumps(obj, separators=(",", ":")) + "\n").encode()


# ---------------------------------------------------------------------------
# Daemon side
# ---------------------------------------------------------------------------


class Connection:
    """One attached client (daemon side)."""

    def __init__(self, sock: socket.socket, ident: int) -> None:
        self.sock = sock
        self.ident = ident
        self.owner = False
        self.subscribed = False
        self.last_seen = time.monotonic()
        self.closed = False
        self._buffer = b""
        self._send_lock = threading.Lock()

    def send(self, obj: dict) -> bool:
        """Best-effort send; a dead or stuck client is closed, never waited on."""
        if self.closed:
            return False
        try:
            with self._send_lock:
                self.sock.sendall(_encode(obj))
            return True
        except (OSError, ValueError):
            self.close()
            return False

    def close(self) -> None:
        self.closed = True
        try:
            self.sock.close()
        except OSError:
            pass


class ControlSocket:
    """Accepts local clients and hands their commands to the daemon loop.

    ``on_command(cmd, conn, request_id)`` is called on the server thread for
    every daemon command (never for ``hello``/``ping``, which are handled here);
    it must only enqueue. The daemon answers with :meth:`reply` from its own
    loop and pushes state with :meth:`publish`.
    """

    def __init__(
        self,
        path: str,
        on_command: Callable[[dict, Connection, object], None],
        lease_timeout_s: float = DEFAULT_LEASE_TIMEOUT_S,
    ) -> None:
        self.path = path
        self.lease_timeout_s = float(lease_timeout_s)
        self._on_command = on_command
        self._lock = threading.Lock()
        self._conns: dict[int, Connection] = {}
        self._ids = itertools.count(1)
        self._listener: socket.socket | None = None
        self._selector: selectors.BaseSelector | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_state: dict | None = None

    # -- lifecycle -------------------------------------------------------------

    def start(self) -> None:
        if os.path.exists(self.path):
            # One session per runtime dir is enforced before we get here (see
            # session.main), so a leftover socket file is a dead daemon's.
            os.unlink(self.path)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old_umask = os.umask(0o177)  # 0600: same-user clients only
        try:
            listener.bind(self.path)
        finally:
            os.umask(old_umask)
        listener.listen(8)
        listener.setblocking(False)
        self._listener = listener
        self._selector = selectors.DefaultSelector()
        self._selector.register(listener, selectors.EVENT_READ, None)
        self._thread = threading.Thread(
            target=self._serve, name="dfc-session-socket", daemon=True
        )
        self._thread.start()
        log.info("control socket listening at %s", self.path)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
        for conn in conns:
            conn.close()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        if self._selector is not None:
            self._selector.close()
        try:
            os.unlink(self.path)
        except OSError:
            pass

    # -- daemon-loop API ---------------------------------------------------------

    def reply(self, conn: Connection, request_id: object, payload: dict) -> None:
        conn.send({"reply": request_id, **payload})

    def publish(self, state: dict) -> None:
        """Push one state snapshot to every subscriber."""
        with self._lock:
            self._last_state = state
            subscribers = [c for c in self._conns.values() if c.subscribed]
        message = {"state": state}
        for conn in subscribers:
            conn.send(message)

    def owner_count(self) -> int:
        """Connections currently holding a valid owner lease."""
        horizon = time.monotonic() - self.lease_timeout_s
        with self._lock:
            return sum(
                1 for c in self._conns.values()
                if c.owner and not c.closed and c.last_seen >= horizon
            )

    # -- server thread -----------------------------------------------------------

    def _serve(self) -> None:
        assert self._selector is not None and self._listener is not None
        while not self._stop.is_set():
            try:
                events = self._selector.select(timeout=0.2)
            except OSError:
                return
            for key, _mask in events:
                if key.data is None:
                    self._accept()
                else:
                    self._read(key.data)
            self._forget_closed()

    def _accept(self) -> None:
        try:
            sock, _addr = self._listener.accept()
        except OSError:
            return
        sock.settimeout(_SEND_TIMEOUT_S)
        conn = Connection(sock, next(self._ids))
        with self._lock:
            self._conns[conn.ident] = conn
        self._selector.register(sock, selectors.EVENT_READ, conn)

    def _read(self, conn: Connection) -> None:
        try:
            chunk = conn.sock.recv(65536)
        except (BlockingIOError, InterruptedError, TimeoutError):
            return
        except OSError:
            chunk = b""
        if not chunk:
            self._drop(conn)
            return
        conn.last_seen = time.monotonic()
        conn._buffer += chunk
        if len(conn._buffer) > _MAX_LINE_BYTES:
            log.warning("control socket client %d sent an oversized line; dropping", conn.ident)
            self._drop(conn)
            return
        *lines, conn._buffer = conn._buffer.split(b"\n")
        for raw in lines:
            self._dispatch(conn, raw)

    def _dispatch(self, conn: Connection, raw: bytes) -> None:
        if not raw.strip():
            return
        try:
            cmd = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            cmd = None
        if not isinstance(cmd, dict) or not isinstance(cmd.get("cmd"), str):
            log.warning("control socket: ignoring malformed line from client %d", conn.ident)
            return
        request_id = cmd.pop("id", None)
        kind = cmd["cmd"]
        if kind == "hello":
            conn.owner = bool(cmd.get("owner", False))
            conn.subscribed = bool(cmd.get("subscribe", False))
            with self._lock:
                state = self._last_state
            if request_id is not None:
                conn.send({"reply": request_id, "cmd": kind, "message": None, "state": state})
            elif conn.subscribed and state is not None:
                conn.send({"state": state})
            return
        if kind == "ping":
            if request_id is not None:
                conn.send({"reply": request_id, "cmd": kind, "message": None})
            return
        self._on_command(cmd, conn, request_id)

    def _drop(self, conn: Connection) -> None:
        try:
            self._selector.unregister(conn.sock)
        except (KeyError, ValueError, OSError):
            pass
        conn.close()
        with self._lock:
            self._conns.pop(conn.ident, None)

    def _forget_closed(self) -> None:
        with self._lock:
            dead = [c for c in self._conns.values() if c.closed]
        for conn in dead:  # closed by a failed send on the daemon thread
            self._drop(conn)


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------


class SessionClient:
    """A local client of the session daemon's control socket. Thread-safe.

    ``owner=True`` takes a lease on the session and keeps it renewed from a
    background thread; ``subscribe=True`` keeps :attr:`state` current from the
    daemon's pushes (and calls ``on_state`` for each one, on the reader thread).
    """

    def __init__(
        self,
        runtime_dir: str | os.PathLike[str],
        *,
        owner: bool = False,
        subscribe: bool = True,
        on_state: Callable[[dict], None] | None = None,
        ping_period_s: float = 2.0,
    ) -> None:
        self.path = socket_path(runtime_dir)
        self.owner = owner
        self.subscribe = subscribe
        self._on_state = on_state
        self._ping_period_s = float(ping_period_s)
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._ids = itertools.count(1)
        self._waiting: dict[int, tuple[threading.Event, list]] = {}
        self._state: dict | None = None
        self._state_event = threading.Event()
        self._closed = threading.Event()

    # -- connection --------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._sock is not None and not self._closed.is_set()

    @property
    def state(self) -> dict | None:
        """The newest state the daemon pushed or replied with, or None."""
        return self._state

    def connect(self, timeout_s: float = 2.0) -> bool:
        """Attach to the daemon; False if no daemon is listening."""
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        try:
            sock.connect(self.path)
        except OSError:
            sock.close()
            return False
        sock.settimeout(None)
        self._sock = sock
        self._closed.clear()
        threading.Thread(target=self._read_loop, name="dfc-session-client", daemon=True).start()
        try:
            self.request(
                {"cmd": "hello", "owner": self.owner, "subscribe": self.subscribe},
                timeout_s=timeout_s,
            )
        except (TimeoutError, ConnectionError):
            self.close()
            return False
        if self.owner:
            threading.Thread(
                target=self._ping_loop, name="dfc-session-lease", daemon=True
            ).start()
        return True

    def close(self) -> None:
        self._closed.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        with self._lock:
            waiting, self._waiting = self._waiting, {}
        for event, _slot in waiting.values():
            event.set()  # wake requesters; an empty slot reads as a lost connection

    # -- commands ----------------------------------------------------------------

    def send(self, cmd: dict) -> bool:
        """Fire-and-forget; False if the daemon is not reachable."""
        sock = self._sock
        if sock is None or self._closed.is_set():
            return False
        try:
            with self._send_lock:
                sock.sendall(_encode(cmd))
            return True
        except OSError:
            self.close()
            return False

    def request(self, cmd: dict, timeout_s: float = 10.0) -> dict:
        """Send ``cmd`` and wait for the daemon's reply to it.

        Raises :class:`ConnectionError` if the daemon is unreachable or the
        connection drops first, :class:`TimeoutError` if no reply arrives in
        time (the daemon may still handle the command — e.g. it is busy).
        """
        request_id = next(self._ids)
        event: threading.Event = threading.Event()
        slot: list = []
        with self._lock:
            self._waiting[request_id] = (event, slot)
        try:
            if not self.send({**cmd, "id": request_id}):
                raise ConnectionError("session daemon is not reachable")
            if not event.wait(timeout_s):
                raise TimeoutError(f"no reply to {cmd.get('cmd')!r} within {timeout_s:g}s")
            if not slot:
                raise ConnectionError("connection to the session daemon was lost")
            return slot[0]
        finally:
            with self._lock:
                self._waiting.pop(request_id, None)

    def wait_state(self, predicate: Callable[[dict], bool], timeout_s: float) -> dict:
        """Block until a pushed state satisfies ``predicate``; return that state."""
        deadline = time.monotonic() + timeout_s
        while True:
            self._state_event.clear()
            state = self._state
            if state is not None and predicate(state):
                return state
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._closed.is_set():
                raise TimeoutError(f"state condition not met (last: {state!r})")
            self._state_event.wait(min(remaining, 0.5))

    # -- threads -----------------------------------------------------------------

    def _read_loop(self) -> None:
        sock = self._sock
        buffer = b""
        while sock is not None and not self._closed.is_set():
            try:
                chunk = sock.recv(65536)
            except OSError:
                chunk = b""
            if not chunk:
                break
            buffer += chunk
            *lines, buffer = buffer.split(b"\n")
            for raw in lines:
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(msg, dict):
                    self._handle(msg)
        if not self._closed.is_set():
            self.close()

    def _handle(self, msg: dict) -> None:
        state = msg.get("state")
        if isinstance(state, dict):
            self._state = state
            self._state_event.set()
            if self._on_state is not None and "reply" not in msg:
                try:
                    self._on_state(state)
                except Exception:  # noqa: BLE001 - a UI callback must not kill the reader
                    log.exception("session state callback failed")
        if "reply" in msg:
            with self._lock:
                waiter = self._waiting.get(msg["reply"])
            if waiter is not None:
                waiter[1].append(msg)
                waiter[0].set()

    def _ping_loop(self) -> None:
        while not self._closed.wait(self._ping_period_s):
            if not self.send({"cmd": "ping"}):
                return


# ---------------------------------------------------------------------------
# dfc-sessionctl
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """``dfc-sessionctl [--runtime-dir DIR] state|watch|<cmd> [key=value …]``.

    ``state`` prints the current session state, ``watch`` streams every change,
    anything else is sent as a daemon command (values parsed as JSON when they
    are valid JSON, e.g. ``dfc-sessionctl start phase=collection task=default``)
    and its reply printed. Attaches as a non-owner: it never holds the session.
    """
    import argparse

    parser = argparse.ArgumentParser(prog="dfc-sessionctl", description=main.__doc__)
    parser.add_argument(
        "--runtime-dir", default=os.environ.get("DFC_RUNTIME_DIR", "runtime")
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("command")
    parser.add_argument("fields", nargs="*", metavar="key=value")
    args = parser.parse_args(argv)

    def _show(obj: dict) -> None:
        print(json.dumps(obj, indent=2, sort_keys=True), flush=True)

    watching = args.command == "watch"
    client = SessionClient(
        args.runtime_dir, subscribe=True, on_state=_show if watching else None
    )
    if not client.connect():
        print(f"no session daemon listening at {client.path}", flush=True)
        return 1
    try:
        if args.command == "state":
            _show(client.state or {})
            return 0
        if watching:
            if client.state is not None:
                _show(client.state)
            while client.connected:
                time.sleep(0.2)
            return 0
        cmd: dict = {"cmd": args.command}
        for item in args.fields:
            key, sep, value = item.partition("=")
            if not sep:
                parser.error(f"expected key=value, got {item!r}")
            try:
                cmd[key] = json.loads(value)
            except json.JSONDecodeError:
                cmd[key] = value
        try:
            _show(client.request(cmd, timeout_s=args.timeout))
        except (TimeoutError, ConnectionError) as exc:
            print(str(exc), flush=True)
            return 1
        return 0
    except KeyboardInterrupt:
        return 130
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
