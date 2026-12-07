"""Server-side state for the NiceGUI dashboard: one daemon link, many browsers.

Streamlit re-ran the whole page on a timer and re-read ``session.json`` each
time. Here the session daemon *pushes*: a subscribe-only
:class:`~dual_flexiv_control.session_socket.SessionClient` receives every state
the daemon publishes, and each one is fanned out to the connected browser
pages as a :class:`Snapshot`. Nothing in the browser polls for session state.

Commands go the other way as acknowledged requests: :class:`AckSessionManager`
routes every ``send`` through ``request`` so the caller gets the daemon's reply
to *that* command (its message, and the state right after it) and can show the
outcome of a click at once instead of waiting for the next publish.

The hardware health rows (arm mode / E-stop, camera streams, leader servers)
are not session state — they are read from the shared-memory streams — so the
bus samples them when a state arrives, at most once a second, and ships them in
the same snapshot.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import os
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from dual_flexiv_control.dashboard import arms as _arms
from dual_flexiv_control.dashboard import cameras as _cameras
from dual_flexiv_control.dashboard import cluster as _cluster
from dual_flexiv_control.dashboard import runner as _runner
from dual_flexiv_control.dashboard import training_hosts as _training_hosts
from dual_flexiv_control.dashboard.session import SessionManager
from dual_flexiv_control.dashboard.session import SessionView
from dual_flexiv_control.dashboard.session import _runtime_dir
from dual_flexiv_control.session_socket import SessionClient

log = logging.getLogger(__name__)

#: How long a click waits for the daemon's acknowledgement.
ACK_TIMEOUT_S = 15.0
#: Stream-derived health is resampled at most this often.
HEALTH_PERIOD_S = 1.0
#: With no daemon connection the bus falls back to the manager's own view.
IDLE_PERIOD_S = 1.0
#: Respawn watchdog cadence (``SessionManager.ensure`` paces its own backoff).
ENSURE_PERIOD_S = 2.0
#: ``ssh -O check`` cadence for the training-host bar (same as Streamlit's 5 s).
CLUSTER_PERIOD_S = 5.0

_VIEW_FIELDS = {f.name for f in dataclasses.fields(SessionView)}


def view_from_state(raw: dict, log_path: str | None) -> SessionView:
    """A :class:`SessionView` from one state dict pushed by the daemon."""
    values: dict[str, Any] = {k: raw[k] for k in _VIEW_FIELDS if k in raw}
    values["state"] = str(raw.get("state"))
    values["run_seq"] = int(raw.get("run_seq") or 0)
    values["cameras_down"] = tuple(raw.get("cameras_down") or ())
    values["arms_down"] = tuple(raw.get("arms_down") or ())
    if "eval_next" in _VIEW_FIELDS:
        values["eval_next"] = bool(raw.get("eval_next"))
    values["log_path"] = log_path
    return SessionView(**values)


class AckSessionManager(SessionManager):
    """A session manager whose commands are acknowledged by the daemon.

    In detached mode every command is a ``request``; the reply is kept per
    thread so the code that issued it (running in a worker thread) can read the
    daemon's own answer with :meth:`take_reply`. Without a control socket (the
    stdin transport) it degrades to the plain fire-and-forget ``send``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._replies = threading.local()

    def send(self, cmd: dict) -> bool:
        self._replies.last = None
        if not getattr(self, "_detached", False):
            return super().send(cmd)
        reply = self.request(cmd, timeout_s=ACK_TIMEOUT_S)
        self._replies.last = reply
        return reply is not None

    def take_reply(self) -> dict | None:
        reply = getattr(self._replies, "last", None)
        self._replies.last = None
        return reply


@dataclass(frozen=True)
class LeaderHealth:
    side: str
    status: Any          # arms.LeaderStatus
    poll: dict
    torque: dict | None  # arms.read_leader_grav_comp_status


@dataclass(frozen=True)
class Health:
    """Hardware status read from the live streams (not from the daemon)."""

    arms: tuple = ()
    arm_error: str | None = None
    cameras: tuple = ()
    camera_error: str | None = None
    leaders: tuple[LeaderHealth, ...] = ()
    leader_error: str | None = None


@dataclass(frozen=True)
class ClusterInfo:
    host_key: str
    username: str
    ssh_host: str
    state: str
    connected: bool


@dataclass(frozen=True)
class Snapshot:
    """Everything a page renders from, published as one immutable value."""

    view: SessionView
    active: Any = None          # runner.RunRecord | None
    collection: Any = None      # runner.CollectionStatus | None
    history: tuple = ()
    health: Health = field(default_factory=Health)
    cluster: ClusterInfo | None = None
    seq: int = 0
    pushed: bool = False        # True when the view came from a daemon push


class SessionBus:
    """Owns the run registry and turns daemon pushes into page snapshots."""

    def __init__(self, rig: str | None, sim: bool) -> None:
        self.rig = rig
        self.sim = sim
        self.manager = AckSessionManager()
        self.registry = _runner.RunRegistry(self.manager)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._listeners: set = set()
        self._alert_listeners: set = set()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._undelivered: list[dict] = []
        self._stop = threading.Event()
        self._pushed: dict | None = None
        self._subscriber: SessionClient | None = None
        self._health = Health()
        self._health_at = 0.0
        self._ensure_at = 0.0
        self._cluster: ClusterInfo | None = None
        self._cluster_managers: dict[tuple[str, str], _cluster.ClusterSocketManager] = {}
        self.cluster_host = os.environ.get("DFC_TRAIN_HOST", "killarney")
        self.cluster_user: str | None = None
        self._seq = 0
        self.snapshot = Snapshot(view=SessionView(state="starting"))
        self.ensure_error: str | None = None
        self._threads: list[threading.Thread] = []

    # -- lifecycle ---------------------------------------------------------------

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        for target, name in ((self._run, "dfc-ng-bus"), (self._run_cluster, "dfc-ng-cluster")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        subscriber, self._subscriber = self._subscriber, None
        if subscriber is not None:
            subscriber.close()

    # -- subscriptions (called on the event loop) ----------------------------------

    def subscribe(self, on_snapshot, on_alert) -> None:
        self._listeners.add(on_snapshot)
        self._alert_listeners.add(on_alert)

    def unsubscribe(self, on_snapshot, on_alert) -> None:
        self._listeners.discard(on_snapshot)
        self._alert_listeners.discard(on_alert)

    def refresh(self) -> None:
        """Ask for a fresh snapshot now (e.g. right after a command)."""
        self._health_at = 0.0
        self._wake.set()

    # -- daemon link ---------------------------------------------------------------

    def _on_state(self, state: dict) -> None:
        self._pushed = state
        self._wake.set()

    def _subscribed(self) -> bool:
        subscriber = self._subscriber
        if subscriber is not None and subscriber.connected:
            return True
        if subscriber is not None:
            subscriber.close()
        self._subscriber = None
        self._pushed = None
        client = SessionClient(
            _runtime_dir(), owner=False, subscribe=True, on_state=self._on_state
        )
        if not client.connect(timeout_s=0.5):
            return False
        self._subscriber = client
        self._pushed = client.state
        return True

    def _ensure(self) -> None:
        """Spawn or adopt the daemon; the manager paces respawns itself."""
        try:
            self.manager.ensure(self.rig, self.sim)
            self.ensure_error = None
        except Exception as exc:  # noqa: BLE001 - a broken conf must stay visible
            self.ensure_error = f"Session daemon failed to start: {exc}"
            log.exception("session daemon failed to start")

    def _read_health(self) -> Health:
        arms: tuple = ()
        arm_error = camera_error = leader_error = None
        cameras: tuple = ()
        leaders: list[LeaderHealth] = []
        try:
            arms = tuple(_arms.read_arm_status(arm) for arm in _arms.discover_arms())
        except Exception as exc:  # noqa: BLE001 - broken rig conf -> visible note
            arm_error = f"Arm config failed to compose: {exc}"
        try:
            cameras = tuple(_cameras.read_camera_statuses())
        except Exception as exc:  # noqa: BLE001
            camera_error = f"Camera config failed to compose: {exc}"
        try:
            sides = _arms.configured_leader_sides()
            if sides:
                _arms.discover_conventions()
            for side in sides:
                leaders.append(
                    LeaderHealth(
                        side,
                        _arms.read_leader_status(side),
                        dict(_arms.convention_poll_status(side) or {}),
                        _arms.read_leader_grav_comp_status(side),
                    )
                )
        except Exception as exc:  # noqa: BLE001
            leader_error = f"Leader config failed to compose: {exc}"
        return Health(arms, arm_error, cameras, camera_error, tuple(leaders), leader_error)

    def _run(self) -> None:
        self._ensure()
        while not self._stop.is_set():
            self._wake.wait(IDLE_PERIOD_S)
            self._wake.clear()
            if self._stop.is_set():
                return
            try:
                self._tick()
            except Exception:  # noqa: BLE001 - the bus must survive a bad tick
                log.exception("dashboard state tick failed")
                time.sleep(0.5)

    def _tick(self) -> None:
        now = time.monotonic()
        if now - self._ensure_at >= ENSURE_PERIOD_S:
            self._ensure_at = now
            self._ensure()
        # The manager's view holds the owner lease and knows down/starting.
        manager_view = self.manager.view()
        pushed = self._pushed if self._subscribed() else None
        if pushed is not None and manager_view.state not in ("down",):
            view = view_from_state(pushed, manager_view.log_path)
        else:
            view = manager_view
            pushed = None
        if now - self._health_at >= HEALTH_PERIOD_S:
            self._health_at = now
            self._health = self._read_health()
        # A finished run is surfaced once; hold it until a page is there to see it.
        alert = self.registry.take_alert() if self._alert_listeners else None
        self._seq += 1
        snapshot = Snapshot(
            view=view,
            active=self.registry.active() if view.run_active else None,
            collection=self.registry.collection_status() if view.run_active else None,
            history=tuple(self.registry.history()),
            health=self._health,
            cluster=self._cluster,
            seq=self._seq,
            pushed=pushed is not None,
        )
        self.snapshot = snapshot
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._deliver, snapshot, alert)

    def _deliver(self, snapshot: Snapshot, alert: dict | None) -> None:
        for listener in list(self._listeners):
            try:
                listener(snapshot)
            except Exception:  # noqa: BLE001 - one page must not starve the rest
                log.exception("dashboard page update failed")
        if alert is not None:
            self._undelivered.append(alert)
        if self._undelivered and self._alert_listeners:
            # Held until here if the last page left between the take and now.
            alerts, self._undelivered = self._undelivered, []
            for pending in alerts:
                for listener in list(self._alert_listeners):
                    try:
                        listener(pending)
                    except Exception:  # noqa: BLE001
                        log.exception("dashboard alert delivery failed")

    # -- training-host bar -----------------------------------------------------------

    def cluster_hosts(self):
        return _training_hosts.configured_training_hosts()

    def active_cluster_host(self):
        hosts = self.cluster_hosts()
        by_key = {host.key: host for host in hosts}
        host = by_key.get(self.cluster_host, hosts[0])
        self.cluster_host = host.key
        return host

    def active_cluster_user(self) -> str:
        users = self.active_cluster_host().users
        if self.cluster_user not in users:
            self.cluster_user = users[0]
        return _cluster.validate_cluster_username(self.cluster_user)

    def cluster_manager(self) -> _cluster.ClusterSocketManager:
        host = self.active_cluster_host()
        user = self.active_cluster_user()
        with self._lock:
            manager = self._cluster_managers.get((host.key, user))
            if manager is None:
                if host.key == "killarney":
                    manager = _cluster.ClusterSocketManager(user=user, host=host.ssh_host)
                else:
                    manager = _cluster.ClusterSocketManager(
                        user=user, host=host.ssh_host, socket_scope=host.key
                    )
                self._cluster_managers[(host.key, user)] = manager
            return manager

    def read_cluster(self) -> ClusterInfo:
        host = self.active_cluster_host()
        user = self.active_cluster_user()
        manager = self.cluster_manager()
        try:
            status = manager.status()
            state, connected = str(status.state), bool(status.connected)
        except Exception:  # noqa: BLE001 - ssh missing etc. reads as an error dot
            log.exception("training-host status check failed")
            state, connected = "error", False
        info = ClusterInfo(host.key, user, str(manager.host), state, connected)
        self._cluster = info
        return info

    def _run_cluster(self) -> None:
        while not self._stop.is_set():
            before = self._cluster
            self.read_cluster()
            if self._cluster != before:
                self._wake.set()
            self._stop.wait(CLUSTER_PERIOD_S)
