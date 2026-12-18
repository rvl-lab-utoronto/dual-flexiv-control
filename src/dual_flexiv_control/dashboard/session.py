"""Own the session daemon (``dfc-session``) for the dashboard's lifespan.

The dashboard never touches robots or spawns per-run systems anymore: one
long-lived daemon holds the rig (see :mod:`dual_flexiv_control.session`) and this
manager is its client — spawn it with the selected rig/sim, restart it when they
change, send JSON-line commands down its stdin, and read its atomically-written
``session.json`` for state. The daemon treats stdin EOF as shutdown, so a dead
dashboard can never orphan a process holding robot connections.

**Detached mode** (opt-in: ``DFC_SESSION_DETACHED=1``): the daemon is spawned
with ``--detached`` and reached over its control socket
(:mod:`dual_flexiv_control.session_socket`) instead of stdin. It then outlives
this process: a restarted dashboard *adopts* the running daemon rather than
spawning a second one, and exiting leaves it up. The dead-dashboard guarantee
is kept by the socket's owner lease — when no dashboard holds the session the
daemon stops any run and de-energizes the leaders on its own.

A detached daemon is started inside its own **systemd scope** when the user's
systemd manager is reachable (``DFC_SESSION_SCOPE=0`` opts out). Without that it
would live in the cgroup of whatever unit launched the dashboard, and stopping
or restarting that unit (``KillMode=control-group``) would kill the daemon and
every arm and camera process with it — exactly what detaching is meant to avoid.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass

from dual_flexiv_control.session import read_state
from dual_flexiv_control.session_socket import SessionClient

log = logging.getLogger(__name__)

#: A heartbeat older than this means the daemon is wedged (or the file is stale).
_HEARTBEAT_STALE_S = 6.0
#: How long a graceful shutdown may take with no run active (hardware teardown).
_SHUTDOWN_GRACE_S = 15.0
#: Respawn pacing after the daemon dies on its own: never sooner than this…
_RESPAWN_BACKOFF_S = 10.0
#: …and a death this soon after spawn counts as an "early death" (a boot crash,
#: e.g. a camera that cannot open) rather than a mid-life failure.
_EARLY_DEATH_S = 30.0
#: Consecutive early deaths before ensure() STOPS auto-respawning (each attempt
#: briefly seizes cameras/arms, so a crash loop is actively harmful). A rig/sim
#: change or *Reset services* re-arms it.
_MAX_EARLY_DEATHS = 3

#: Session states a run occupies (launches are refused while in one).
RUN_STATES = ("collection", "eval", "skill", "home_pose", "saving")


@dataclass(frozen=True)
class SessionView:
    """One snapshot of the daemon, as the UI consumes it.

    ``state`` extends the daemon's own states with two client-side ones:
    ``down`` (no live daemon) and ``starting`` (spawned, hardware still coming up
    — no fresh ``session.json`` yet).
    """

    state: str                    # down | starting | viewing | zeroing_force | moving_home | a RUN_STATES entry
    rig: str | None = None
    sim: bool | None = None
    run_id: str | None = None
    task: str | None = None
    phase: str | None = None
    run_seq: int = 0
    run_started_ts: float | None = None
    eval_success: bool | None = None
    #: The episode the last finished eval saved, while its outcome can still be set.
    eval_saved_episode: dict | None = None
    #: The last finished run was an eval that ``next_episode`` can start again.
    eval_next: bool = False
    message: str | None = None
    last_outcome: dict | None = None
    #: Camera nodes the daemon reports down/booting (omitted from new recordings).
    cameras_down: tuple = ()
    #: Arm nodes the daemon reports down (auto-respawned to IDLE telemetry;
    #: runs needing them are refused until they are back).
    arms_down: tuple = ()
    #: A queued switch/start waiting for the session to go idle
    #: (``{phase, task, skill}``), or None.
    pending: dict | None = None
    #: Daemon-managed FACTR-Server processes: the supervisor's status dict
    #: (state / units / down), or None when the daemon does
    #: not manage them (factr.launch disabled, sim, or no daemon state yet).
    factr_servers: dict | None = None
    log_path: str | None = None
    #: Progress or last result of the operator's two-arm force sensor zero.
    force_zero: dict | None = None

    @property
    def run_active(self) -> bool:
        return self.state in RUN_STATES

    @property
    def busy(self) -> bool:
        """Service changes must wait for runs, queued starts and manual arm operations."""
        return self.run_active or self.pending is not None or self.state in ("zeroing_force", "moving_home")


def _runtime_dir() -> str:
    """The runtime dir the daemon writes ``session.json`` under (shared cwd)."""
    rd = os.environ.get("DFC_RUNTIME_DIR", "runtime")
    return rd if os.path.isabs(rd) else os.path.join(os.getcwd(), rd)


def _new_session_log_path() -> str:
    """A persistent, dashboard-discoverable log file for one daemon lifetime.

    Lives under the outputs root (where CLI runs land) instead of a ``/tmp``
    tempfile, so :func:`~.logs.discover_logs` lists it in the Logs tab even after
    the daemon is gone — a ``/tmp`` file is only reachable while it is the
    *current* daemon (via :func:`~.logs.live_daemon_log`), so every respawn used
    to strand the previous log. One dir per spawn; ``mkdtemp`` keeps the name
    unique when two daemons spawn in the same second.
    """
    from dual_flexiv_control.dashboard import logs as _logs

    root = _logs.outputs_root()
    root.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = tempfile.mkdtemp(prefix=f"session_{ts}_", dir=str(root))
    return os.path.join(run_dir, "session.log")


def detached_enabled() -> bool:
    """Whether the dashboard runs its daemon detached (see the module doc)."""
    return os.environ.get("DFC_SESSION_DETACHED", "").strip().lower() in ("1", "true", "yes", "on")


def _systemd_run() -> str | None:
    return shutil.which("systemd-run")


@functools.lru_cache(maxsize=1)
def _scope_available() -> bool:
    """Whether this process can create transient systemd user scopes.

    Probed once by actually creating one (it needs the user's systemd manager
    and its bus, which a bare ssh command or a container may lack).
    """
    exe = _systemd_run()
    if exe is None:
        return False
    try:
        probe = subprocess.run(
            [exe, "--user", "--scope", "--quiet", "--collect", "--", "true"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=5.0,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0


def scope_enabled() -> bool:
    """Whether a detached daemon gets its own systemd scope (default: if possible)."""
    if os.environ.get("DFC_SESSION_SCOPE", "").strip().lower() in ("0", "false", "no", "off"):
        return False
    return _scope_available()


def _scope_cmd(cmd: list[str], runtime_dir: str) -> list[str]:
    """Wrap ``cmd`` so it runs in a fresh systemd user scope.

    ``systemd-run --scope`` moves itself into the new scope and then *execs* the
    command, so the process we spawn is the daemon itself: same pid, same
    environment, working directory and stdout as a plain spawn. Only its cgroup
    differs — it is no longer part of the dashboard's unit.
    """
    digest = hashlib.sha1(os.path.abspath(runtime_dir).encode()).hexdigest()[:8]
    unit = f"dfc-session-{digest}-{int(time.time())}-{os.getpid()}"
    return [
        _systemd_run() or "systemd-run", "--user", "--scope", "--quiet", "--collect",
        f"--unit={unit}",
        f"--description=dual-flexiv-control session daemon ({runtime_dir})",
        "--", *cmd,
    ]


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


def _daemon_cmd(rig: str | None, sim: bool, detached: bool = False) -> list[str]:
    exe = shutil.which("dfc-session")
    if exe:
        cmd = [exe]
    else:  # not on PATH (e.g. odd launch) -> run the module with the same interpreter
        import sys

        cmd = [sys.executable, "-m", "dual_flexiv_control.session"]
    if detached:
        cmd.append("--detached")
    if rig:
        cmd.append(f"rig={rig}")
    # Launch-time overrides (DFC_DASHBOARD_OVERRIDES) reach the daemon too, so it
    # and the dashboard's own composes agree; the explicit sim flag wins.
    from dual_flexiv_control.dashboard.arms import extra_overrides

    cmd.extend(o for o in extra_overrides() if not o.startswith("runtime.sim="))
    cmd.append(f"runtime.sim={'true' if sim else 'false'}")
    return cmd


class SessionManager:
    """Spawn/restart/talk to the one session daemon. Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._log_path: str | None = None
        self._rig: str | None = None
        self._sim: bool | None = None
        self._spawned_at: float = 0.0
        #: Crash-loop bookkeeping (a dead daemon must not be respawned hot: every
        #: boot attempt briefly seizes the cameras/arms).
        self._early_deaths = 0
        self._last_exit_code: int | None = None
        self._gave_up = False
        self._stopped_by_user = False
        #: Detached mode only: our owner connection to the daemon's control
        #: socket, and the pid of a daemon we adopted rather than spawned.
        self._detached = detached_enabled()
        self._client: SessionClient | None = None
        self._client_lock = threading.Lock()
        self._adopted_pid: int | None = None
        atexit.register(self._atexit)

    # -- daemon identity (ours by spawn, or adopted) --------------------------------

    def _daemon_pid(self) -> int | None:
        if self._proc is not None:
            return self._proc.pid
        return getattr(self, "_adopted_pid", None)

    def _alive_locked(self) -> bool:
        if self._proc is not None:
            return self._proc.poll() is None
        return _pid_alive(getattr(self, "_adopted_pid", None))

    def _connected_client(self) -> SessionClient | None:
        """Our owner connection, (re)established on demand; None if unreachable.

        Cheap when the daemon is not listening yet (connect fails at once), so
        it is safe on the UI's polling paths.
        """
        if not getattr(self, "_detached", False):
            return None
        with self._client_lock:  # UI threads poll concurrently: one connection only
            client = self._client
            if client is not None and client.connected:
                return client
            if client is not None:
                client.close()
            client = SessionClient(_runtime_dir(), owner=True, subscribe=True)
            if not client.connect(timeout_s=1.0):
                self._client = None
                return None
            self._client = client
            return client

    def _try_adopt_locked(self) -> bool:
        """Take over a detached daemon that is already running for our runtime dir.

        This is what makes a dashboard restart harmless: the previous
        dashboard's daemon is still holding the rig, so we attach to it instead
        of spawning a second one (which the daemon would refuse anyway).
        """
        raw = read_state(_runtime_dir())
        if not raw or not raw.get("detached") or not _pid_alive(raw.get("pid")):
            return False
        self._adopted_pid = int(raw["pid"])
        if self._connected_client() is None:
            self._adopted_pid = None
            return False
        self._rig = None if raw.get("rig") in (None, "default") else raw.get("rig")
        self._sim = bool(raw.get("sim"))
        self._spawned_at = time.monotonic()
        try:  # the daemon's stdout is its log file; recover the path for the Logs tab
            self._log_path = os.readlink(f"/proc/{self._adopted_pid}/fd/1")
        except OSError:
            self._log_path = None
        log.info("adopted running session daemon pid %d (rig=%s sim=%s)",
                 self._adopted_pid, self._rig, self._sim)
        return True

    # -- lifecycle -------------------------------------------------------------

    def ensure(self, rig: str | None, sim: bool) -> bool:
        """Make the daemon run with (rig, sim); restart it if they changed.

        Returns True when a (re)spawn happened — the caller then refreshes anything
        that caches rig-derived config (e.g. the metrics mirror's FACTR client).
        A change is refused while the session is busy so a restart cannot
        interrupt a run or a manual arm operation.

        A daemon that died on its own is respawned with **backoff**, and after
        ``_MAX_EARLY_DEATHS`` consecutive boot crashes (e.g. a camera the rig
        expects that cannot open) ensure() stops retrying — the failure is
        surfaced via :meth:`view` and a rig/sim change or *Reset services*
        (:meth:`shutdown`) re-arms it. Without this, every call from the page would
        hot-loop spawn→crash→spawn against the hardware.
        """
        with self._lock:
            if getattr(self, "_stopped_by_user", False):
                return False
            alive = self._alive_locked()
            if not alive and getattr(self, "_detached", False) and self._proc is None:
                alive = self._try_adopt_locked()
            if alive and (rig, sim) == (self._rig, self._sim):
                return False
            if alive:
                if self.view().busy:
                    log.warning(
                        "refusing session restart to rig=%s sim=%s: session busy", rig, sim
                    )
                    return False
                self._shutdown_locked()
                self._rearm_locked()  # deliberate change: retry freely on the new target
            else:
                self._harvest_exit_locked()
                if (rig, sim) != (self._rig, self._sim):
                    self._rearm_locked()  # new target: previous crashes don't count
                elif self._gave_up:
                    return False
                elif time.monotonic() - self._spawned_at < _RESPAWN_BACKOFF_S:
                    return False  # too soon after the last attempt; try again later
            self._spawn_locked(rig, sim)
            return True

    def _harvest_exit_locked(self) -> None:
        """Record how a self-died daemon ended; count boot crashes toward give-up."""
        proc = self._proc
        if proc is None:
            if getattr(self, "_adopted_pid", None) is not None:
                self._adopted_pid = None  # adopted daemon gone; exit code unknowable
                self._last_exit_code = None
            return
        self._proc = None
        self._last_exit_code = proc.poll()
        uptime = time.monotonic() - self._spawned_at
        if uptime < _EARLY_DEATH_S:
            self._early_deaths += 1
        else:
            self._early_deaths = 1  # a fresh failure streak, not a boot loop yet
        if self._early_deaths >= _MAX_EARLY_DEATHS:
            self._gave_up = True
            log.error(
                "session daemon died %d times within %.0fs of spawning (last exit "
                "code %s); giving up on auto-respawn — see %s",
                self._early_deaths, _EARLY_DEATH_S, self._last_exit_code, self._log_path,
            )

    def _rearm_locked(self) -> None:
        self._early_deaths = 0
        self._last_exit_code = None
        self._gave_up = False

    def _spawn_locked(self, rig: str | None, sim: bool) -> None:
        detached = getattr(self, "_detached", False)
        cmd = _daemon_cmd(rig, sim, detached=True) if detached else _daemon_cmd(rig, sim)
        if detached and scope_enabled():
            # Its own cgroup: restarting the dashboard's unit must not kill it.
            cmd = _scope_cmd(cmd, _runtime_dir())
        self._adopted_pid = None
        self._log_path = _new_session_log_path()
        logf = open(self._log_path, "w")
        log.info("spawning session daemon: %s (log %s)", " ".join(cmd), self._log_path)
        try:
            # start_new_session: the daemon must survive the dashboard's own signal
            # handling; its lifetime is governed by our stdin pipe (EOF = shutdown)
            # — or, detached, by the control socket's owner lease.
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL if detached else subprocess.PIPE,
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                text=True,
            )
        finally:
            logf.close()  # Popen inherited its own fd
        self._rig, self._sim = rig, sim
        self._spawned_at = time.monotonic()

    def _shutdown_detached_locked(self, grace_s: float) -> None:
        """Stop a detached daemon (spawned or adopted): ask over the socket,
        then SIGTERM (the daemon treats it as shutdown), then SIGKILL."""
        proc, pid = self._proc, self._daemon_pid()
        self._proc, self._adopted_pid = None, None
        client, self._client = self._client, None

        def gone() -> bool:
            return proc.poll() is not None if proc is not None else not _pid_alive(pid)

        def wait_gone(timeout_s: float) -> bool:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if gone():
                    return True
                time.sleep(0.05)
            return gone()

        try:
            if pid is None or gone():
                return
            if client is not None and client.connected:
                client.send({"cmd": "shutdown"})
                if wait_gone(grace_s):
                    return
                log.warning("session daemon did not exit in %.0fs; terminating", grace_s)
            for sig, wait_s in ((signal.SIGTERM, grace_s if client is None else 5.0),
                                (signal.SIGKILL, 2.0)):
                try:
                    os.kill(pid, sig)
                except OSError:
                    return
                if wait_gone(wait_s):
                    return
                log.error("session daemon ignored signal %s", sig)
        finally:
            if client is not None:
                client.close()

    def _shutdown_locked(self, grace_s: float = _SHUTDOWN_GRACE_S) -> None:
        if getattr(self, "_detached", False):
            self._shutdown_detached_locked(grace_s)
            return
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        if proc.poll() is not None:
            return
        try:  # closing stdin == EOF == shutdown; belt-and-braces with the command
            proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            log.warning("session daemon did not exit in %.0fs; terminating", grace_s)
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            log.error("session daemon unresponsive; killing")
            proc.kill()

    def shutdown(self) -> None:
        """Stop the daemon (graceful; used by Reset services and atexit).

        Clears crash-loop backoff. An explicit user stop remains in effect until
        ``restart_session`` is called.
        """
        with self._lock:
            self._shutdown_locked()
            self._rearm_locked()

    def stop_session(self) -> bool:
        """Gracefully stop an idle session and inhibit automatic respawning."""
        with self._lock:
            view = self.view()
            if view.busy:
                return False
            self._stopped_by_user = True
            self._shutdown_locked()
            self._rearm_locked()
            return True

    def restart_session(self, rig: str | None, sim: bool) -> bool:
        """Explicitly reload an idle session, preserving the selected rig."""
        with self._lock:
            view = self.view()
            if view.busy:
                return False
            # Leave auto-start inhibited if shutdown or spawning fails.
            self._stopped_by_user = True
            self._shutdown_locked()
            self._rearm_locked()
            self._spawn_locked(rig, sim)
            self._stopped_by_user = False
            return True

    def _atexit(self) -> None:
        try:
            if getattr(self, "_detached", False):
                # Leave the daemon holding the rig: the next dashboard adopts it.
                # Dropping our owner connection hands safety to the daemon's
                # lease rule (run stopped, leaders de-energized).
                if self._client is not None:
                    self._client.close()
                return
            self.shutdown()
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass

    # -- commands ----------------------------------------------------------------

    def send(self, cmd: dict) -> bool:
        """Write one JSON command line to the daemon; False if it is not reachable."""
        with self._lock:
            if getattr(self, "_detached", False):
                client = self._connected_client() if self._alive_locked() else None
                return client is not None and client.send(cmd)
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return False
            try:
                proc.stdin.write(json.dumps(cmd) + "\n")
                proc.stdin.flush()
                return True
            except (OSError, ValueError):
                log.exception("session daemon stdin write failed")
                return False

    def request(self, cmd: dict, timeout_s: float = 10.0) -> dict | None:
        """Send ``cmd`` and return the daemon's reply, or None if there is none.

        Detached mode only (the stdin transport has no replies — None, and the
        command is NOT sent; use :meth:`send`). The reply carries ``message``
        (the feedback this command produced, e.g. why a start was refused) and
        ``state`` (the session state right after it), so a caller can show the
        result of a click without waiting for the next poll.
        """
        with self._lock:
            client = self._connected_client() if self._alive_locked() else None
        if client is None:
            return None
        try:
            return client.request(cmd, timeout_s=timeout_s)
        except (TimeoutError, ConnectionError):
            log.warning("no reply from the session daemon to %r", cmd.get("cmd"))
            return None

    def start_run(
        self, phase: str, task: str, policy: str | None = None,
        host: str | None = None, port: int | None = None,
        skill: str | None = None,
        control_enabled: dict[str, bool] | None = None,
        ignore_policy_gripper: bool = False,
        launch: dict | None = None,
    ) -> bool:
        return self._send_run_cmd(
            "start", phase, task, policy, host, port, skill, control_enabled,
            ignore_policy_gripper, launch,
        )

    def switch_run(
        self, phase: str, task: str, policy: str | None = None,
        host: str | None = None, port: int | None = None,
        skill: str | None = None,
        control_enabled: dict[str, bool] | None = None,
        ignore_policy_gripper: bool = False,
        launch: dict | None = None,
    ) -> bool:
        """Atomic mode switch: the daemon stops any active run (episode saves),
        then starts this one the moment the session is idle — no polling."""
        return self._send_run_cmd(
            "switch", phase, task, policy, host, port, skill, control_enabled,
            ignore_policy_gripper, launch,
        )

    def reset_and_collect(
        self,
        task: str,
        reset_skill: str,
        control_enabled: dict[str, bool] | None = None,
    ) -> bool:
        """Run a task reset skill, then collect only if reset finishes cleanly."""
        controls = None
        if control_enabled is not None:
            controls = {
                str(side): bool(enabled)
                for side, enabled in control_enabled.items()
            }
        collection = {"cmd": "start", "phase": "collection", "task": task}
        reset = {
            "cmd": "start",
            "phase": "skill",
            "task": task,
            "skill": reset_skill,
            "on_success": collection,
        }
        if controls is not None:
            reset["control_enabled"] = controls
            collection["control_enabled"] = controls
        return self.send(reset)

    def _send_run_cmd(
        self, kind: str, phase: str, task: str, policy: str | None,
        host: str | None, port: int | None, skill: str | None,
        control_enabled: dict[str, bool] | None,
        ignore_policy_gripper: bool = False,
        launch: dict | None = None,
    ) -> bool:
        cmd = {"cmd": kind, "phase": phase, "task": task}
        if launch is not None and phase == "eval":
            # Preserve the profile requirement through both Run and Switch.
            cmd["launch"] = {"skill": str(launch["skill"]),
                             "arguments": dict(launch.get("arguments") or {})}
            if launch.get("continuous"):
                cmd["launch"]["continuous"] = True
        if ignore_policy_gripper and phase == "eval":
            cmd["ignore_policy_gripper"] = True
        if policy is not None:
            cmd["policy"] = policy
        if host is not None:
            cmd["host"] = host
        if port is not None:
            cmd["port"] = port
        if skill is not None:
            cmd["skill"] = skill
        if control_enabled is not None:
            cmd["control_enabled"] = {
                str(side): bool(enabled)
                for side, enabled in control_enabled.items()
            }
        return self.send(cmd)

    def stop_run(self) -> bool:
        return self.send({"cmd": "stop"})

    def restart_run(self) -> bool:
        """Stop/save and relaunch the daemon's exact active run command."""
        return self.send({"cmd": "restart"})

    def set_eval_success(self, success: bool) -> bool:
        """Label the active eval in DFC's own episode metadata."""
        return self.send({"cmd": "set_eval_success", "success": bool(success)})

    def reconnect_arm(self, side: str) -> bool:
        """Replace one arm node now (fresh RDK connection, back to IDLE)."""
        return self.send({"cmd": "reconnect_arm", "side": side})

    def command_gripper(self, side: str, action: str) -> bool:
        """Request an explicit close/open/home action on one idle arm's gripper."""
        if not isinstance(action, str) or action not in {"close", "open", "home"}:
            raise ValueError(f"unknown gripper action {action!r}")
        return self.send({"cmd": "gripper", "side": side, "action": action})

    def zero_ft_sensors(self, *, unloaded: bool) -> bool:
        """Request zeroing only after the operator confirms both arms are unloaded."""
        if unloaded is not True:
            raise ValueError("Confirm both arms are unloaded before zeroing")
        return self.send({"cmd": "zero_ft_sensors", "unloaded": unloaded})

    def move_home(self, side: str, task: str) -> bool:
        """Request one idle arm to move to ``task``'s home pose."""
        return self.send({"cmd": "move_home", "side": side, "task": task})

    def respawn_camera(self, name: str) -> bool:
        """Replace one camera node now (skips the watchdog's respawn pacing)."""
        return self.send({"cmd": "respawn_camera", "name": name})

    def stop_factr(self) -> bool:
        """Stop the FACTR-Server processes (SIGINT — the leaders de-energize)."""
        return self.send({"cmd": "stop_factr"})

    def restart_factr(self) -> bool:
        """Gracefully replace only the FACTR-Server processes."""
        return self.send({"cmd": "restart_factr"})

    def enable_leader_torque(self, side: str | None = None) -> bool:
        """Energize one leader, or every leader when ``side`` is omitted."""
        return self._send_factr_control("enable_leader_torque", side)

    def disable_leader_torque(self, side: str | None = None) -> bool:
        """De-energize one leader, or every leader when ``side`` is omitted."""
        return self._send_factr_control("disable_leader_torque", side)

    def enable_force_feedback(self, side: str | None = None) -> bool:
        """Enable follower-force feedback for one or every FACTR leader."""
        return self._send_factr_control("enable_force_feedback", side)

    def disable_force_feedback(self, side: str | None = None) -> bool:
        """Disable follower-force feedback for one or every FACTR leader."""
        return self._send_factr_control("disable_force_feedback", side)

    def enable_leaders(self, task: str) -> bool:
        """Enable every leader, including task-specific null-space torque."""
        if not isinstance(task, str) or not task:
            raise ValueError("a task name is required to enable leaders")
        return self.send({"cmd": "enable_leaders", "task": task})

    def disable_leaders(self) -> bool:
        """Ramp all leaders down and clear feedback/null-space activation."""
        return self.send({"cmd": "disable_leaders"})

    def _send_factr_control(self, command: str, side: str | None) -> bool:
        payload = {"cmd": command}
        if side is not None:
            payload["side"] = side
        return self.send(payload)

    # -- state -------------------------------------------------------------------

    def view(self) -> SessionView:
        """Parse ``session.json`` into a :class:`SessionView` (never raises)."""
        alive = self._alive_locked()
        if alive and getattr(self, "_detached", False):
            self._connected_client()  # hold the owner lease as soon as it is up
        raw = read_state(_runtime_dir())
        if raw is not None and alive and raw.get("pid") == self._daemon_pid():
            fresh = time.time() - float(raw.get("heartbeat_ts") or 0) < _HEARTBEAT_STALE_S
            return SessionView(
                state=str(raw.get("state")) if fresh else "starting",
                rig=raw.get("rig"),
                sim=raw.get("sim"),
                run_id=raw.get("run_id"),
                task=raw.get("task"),
                phase=raw.get("phase"),
                run_seq=int(raw.get("run_seq") or 0),
                run_started_ts=raw.get("run_started_ts"),
                eval_success=raw.get("eval_success"),
                eval_saved_episode=raw.get("eval_saved_episode"),
                eval_next=bool(raw.get("eval_next")),
                message=raw.get("message"),
                last_outcome=raw.get("last_outcome"),
                force_zero=raw.get("force_zero"),
                cameras_down=tuple(raw.get("cameras_down") or ()),
                arms_down=tuple(raw.get("arms_down") or ()),
                pending=raw.get("pending"),
                factr_servers=raw.get("factr_servers"),
                log_path=self._log_path,
            )
        if alive:
            # Spawned but no (matching, fresh) state file yet: hardware coming up.
            return SessionView(state="starting", rig=self._rig, sim=self._sim,
                               log_path=self._log_path)
        # Down: say why (and whether we are still retrying) so the UI can show it.
        message = None
        if getattr(self, "_stopped_by_user", False):
            message = "Session stopped. Use Restart session to reconnect and reload configuration."
        elif self._gave_up:
            message = (
                f"session daemon crashed {self._early_deaths}× in a row on startup "
                f"(last exit code {self._last_exit_code}) — auto-restart paused. "
                "Likely a hardware node the rig expects (e.g. a camera) failing to "
                "open; see the log below, then fix the cause or pick a rig matching "
                "the connected hardware, and press Reset services."
            )
        elif self._last_exit_code is not None:
            message = (
                f"session daemon exited (code {self._last_exit_code}); "
                "retrying shortly…"
            )
        return SessionView(state="down", message=message, log_path=self._log_path)

    def log_tail(self, n: int = 25) -> str | None:
        """Last ``n`` daemon log lines (hardware + consumer output), or None."""
        path = self._log_path
        if not path or not os.path.isfile(path):
            return None
        try:
            with open(path, errors="replace") as f:
                lines = f.readlines()
        except OSError:
            return None
        return "".join(lines[-n:]).strip() or None
