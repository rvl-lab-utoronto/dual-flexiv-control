"""The session daemon's control socket: acknowledged commands, pushed state, and
the owner lease that lets a ``--detached`` daemon outlive its UI safely.

Fast units cover the transport and the lease rule in isolation; the slow
end-to-end test spawns the REAL daemon detached (all sim) and checks that a UI
vanishing mid-run stops and saves the run while the hardware session survives.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from dual_flexiv_control import session as sess
from dual_flexiv_control.session_socket import ControlSocket
from dual_flexiv_control.session_socket import SessionClient
from dual_flexiv_control.session_socket import socket_path


def _wait(predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


@pytest.fixture
def served(tmp_path):
    """A ControlSocket whose commands are answered by a stand-in 'daemon loop'."""
    received: list = []
    holder: dict = {}

    def on_command(cmd, conn, request_id):
        received.append(cmd)
        if request_id is not None:
            holder["sock"].reply(conn, request_id, {
                "cmd": cmd["cmd"], "message": f"did {cmd['cmd']}", "state": {"state": "viewing"},
            })

    sock = ControlSocket(socket_path(tmp_path), on_command, lease_timeout_s=0.4)
    holder["sock"] = sock
    sock.start()
    try:
        yield SimpleNamespace(sock=sock, received=received, runtime_dir=tmp_path)
    finally:
        sock.close()


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def test_socket_path_is_short_and_stable_for_deep_runtime_dirs(tmp_path):
    deep = tmp_path / ("x" * 60) / ("y" * 60) / "runtime"
    path = socket_path(deep)
    assert path == socket_path(str(deep))
    assert path != socket_path(tmp_path)
    assert len(path.encode()) < 100  # sun_path is capped at ~107 bytes


def test_socket_is_private_to_the_user(served):
    assert os.stat(served.sock.path).st_mode & 0o777 == 0o600


def test_request_gets_its_own_correlated_reply(served):
    client = SessionClient(served.runtime_dir)
    assert client.connect()
    try:
        results: dict = {}

        def ask(name: str) -> None:
            results[name] = client.request({"cmd": name, "task": "t"})

        threads = [threading.Thread(target=ask, args=(n,)) for n in ("stop", "restart", "gripper")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5.0)
        assert {n: r["message"] for n, r in results.items()} == {
            "stop": "did stop", "restart": "did restart", "gripper": "did gripper",
        }
        # The transport's own ``id`` never reaches the daemon's handlers (run
        # commands are stored and replayed verbatim).
        assert all("id" not in cmd for cmd in served.received)
        assert client.state == {"state": "viewing"}
    finally:
        client.close()


def test_fire_and_forget_commands_are_delivered_without_a_reply(served):
    client = SessionClient(served.runtime_dir)
    assert client.connect()
    try:
        assert client.send({"cmd": "stop"})
        assert _wait(lambda: {"cmd": "stop"} in served.received)
    finally:
        client.close()


def test_malformed_lines_are_ignored_and_the_connection_survives(served):
    client = SessionClient(served.runtime_dir)
    assert client.connect()
    try:
        client._sock.sendall(b"not json\n[1,2]\n{\"no\":\"cmd\"}\n")
        assert client.request({"cmd": "stop"})["message"] == "did stop"
        assert served.received == [{"cmd": "stop"}]
    finally:
        client.close()


def test_state_is_pushed_to_subscribers_only(served):
    seen: list = []
    watcher = SessionClient(served.runtime_dir, subscribe=True, on_state=seen.append)
    quiet = SessionClient(served.runtime_dir, subscribe=False)
    assert watcher.connect() and quiet.connect()
    try:
        served.sock.publish({"state": "collection", "run_seq": 1})
        assert watcher.wait_state(lambda s: s.get("state") == "collection", 5.0)["run_seq"] == 1
        assert seen == [{"state": "collection", "run_seq": 1}]
        assert quiet.state is None
        # A late subscriber is told the current state on hello.
        late = SessionClient(served.runtime_dir, subscribe=True)
        assert late.connect()
        try:
            assert late.state == {"state": "collection", "run_seq": 1}
        finally:
            late.close()
    finally:
        watcher.close()
        quiet.close()


def test_connect_reports_no_daemon(tmp_path):
    assert SessionClient(tmp_path).connect(timeout_s=0.5) is False


def test_request_fails_fast_when_the_daemon_goes_away(tmp_path):
    sock = ControlSocket(socket_path(tmp_path), lambda *_: None)  # never replies
    sock.start()
    client = SessionClient(tmp_path)
    assert client.connect()
    errors: list = []

    def ask() -> None:
        try:
            client.request({"cmd": "stop"}, timeout_s=10.0)
        except ConnectionError as exc:
            errors.append(exc)

    thread = threading.Thread(target=ask)
    thread.start()
    time.sleep(0.2)
    sock.close()
    thread.join(5.0)
    assert not thread.is_alive() and len(errors) == 1
    assert not client.connected


# ---------------------------------------------------------------------------
# Owner lease
# ---------------------------------------------------------------------------


def test_only_owners_hold_the_lease_and_disconnect_releases_it(served):
    viewer = SessionClient(served.runtime_dir, owner=False)
    assert viewer.connect()
    assert served.sock.owner_count() == 0
    owner = SessionClient(served.runtime_dir, owner=True, ping_period_s=0.1)
    assert owner.connect()
    try:
        assert served.sock.owner_count() == 1
        time.sleep(0.8)  # two lease timeouts: the pings keep it alive
        assert served.sock.owner_count() == 1
        owner.close()
        assert _wait(lambda: served.sock.owner_count() == 0)
    finally:
        owner.close()
        viewer.close()


def test_a_hung_owner_loses_the_lease_while_still_connected(served):
    # Never pings: stands in for a UI process that is alive but frozen.
    owner = SessionClient(served.runtime_dir, owner=True, ping_period_s=3600.0)
    assert owner.connect()
    try:
        assert served.sock.owner_count() == 1
        assert _wait(lambda: served.sock.owner_count() == 0, timeout_s=3.0)
        assert owner.connected
        owner.send({"cmd": "ping"})  # it wakes up: the lease is restored
        assert _wait(lambda: served.sock.owner_count() == 1)
    finally:
        owner.close()


# ---------------------------------------------------------------------------
# The daemon's use of it (in-process, nothing spawned)
# ---------------------------------------------------------------------------


def _compose_config(tmp_path):
    from hydra import compose
    from hydra import initialize_config_module
    from omegaconf import OmegaConf

    from dual_flexiv_control.configs import register_configs

    register_configs()
    overrides = ["rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={tmp_path}/runtime"]
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    config = OmegaConf.to_object(cfg)
    config.runtime.runtime_dir = str(tmp_path / "runtime")
    return config, overrides


class _FakeSocket:
    def __init__(self) -> None:
        self.owners = 0
        self.replies: list = []

    def owner_count(self) -> int:
        return self.owners

    def reply(self, conn, request_id, payload) -> None:
        self.replies.append((conn, request_id, payload))

    def publish(self, state) -> None:
        pass


def test_split_daemon_args_separates_flags_from_hydra_overrides():
    options, overrides = sess.split_daemon_args(
        ["--detached", "rig=bimanual", "--on-orphan=shutdown", "--orphan-grace-s=3",
         "--lease-timeout-s=4", "runtime.sim=true"]
    )
    assert options == {
        "detached": True, "on_orphan": "shutdown", "orphan_grace_s": 3.0,
        "lease_timeout_s": 4.0,
    }
    assert overrides == ["rig=bimanual", "runtime.sim=true"]
    assert sess.split_daemon_args(["rig=bimanual"]) == ({}, ["rig=bimanual"])
    # A typo in a safety option must never be silently ignored.
    for bad in ("--detatched", "--on-orphan=explode", "--orphan-grace-s=soon", "--detached=1"):
        with pytest.raises(SystemExit):
            sess.split_daemon_args([bad])


def test_reply_carries_only_the_message_its_own_command_produced(tmp_path):
    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    daemon.socket = _FakeSocket()
    daemon.state.message = "stale feedback from an earlier command"
    conn = object()

    # ``stop`` with nothing running produces feedback; set_eval_success outside
    # an eval produces its own; a stdin command (bare dict) gets no reply at all.
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "stop"}, conn, 7))
    daemon.cmd_q.put({"cmd": "stop"})
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "bogus"}, conn, 8))
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "stop"}, conn, None))  # no id -> no reply
    assert daemon._drain_commands() is True

    assert [(c, i) for c, i, _ in daemon.socket.replies] == [(conn, 7), (conn, 8)]
    first, second = (payload for _, _, payload in daemon.socket.replies)
    assert first["cmd"] == "stop" and first["message"] == "no active run to stop"
    assert first["state"]["state"] == sess.VIEWING
    assert second["message"] == "unknown command 'bogus'"


def test_reply_message_is_null_when_the_command_said_nothing(tmp_path, monkeypatch):
    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    daemon.socket = _FakeSocket()
    daemon.state.message = "stale feedback from an earlier command"
    monkeypatch.setattr(daemon, "_handle_restart", lambda: None)
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "restart"}, object(), 1))
    daemon._drain_commands()
    (_, _, payload), = daemon.socket.replies
    assert payload["message"] is None
    assert payload["state"]["message"] == "stale feedback from an earlier command"


def test_shutdown_is_acknowledged_before_the_daemon_exits(tmp_path):
    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides)
    daemon.socket = _FakeSocket()
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "shutdown"}, object(), 3))
    daemon.cmd_q.put(sess._SocketCommand({"cmd": "stop"}, object(), 4))  # never reached
    daemon._drain_commands()
    assert daemon._fatal == "shutdown"
    assert [i for _, i, _ in daemon.socket.replies] == [3]


def _orphan_daemon(tmp_path, monkeypatch, **kwargs):
    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(
        config, overrides, detached=True, orphan_grace_s=0.2, **kwargs
    )
    daemon.socket = _FakeSocket()
    calls: list = []
    monkeypatch.setattr(daemon, "_handle_stop", lambda: calls.append("stop"))
    monkeypatch.setattr(
        daemon, "_handle_leaders", lambda enable, task=None: calls.append(("leaders", enable))
    )
    return daemon, calls


def test_orphan_rule_waits_for_a_first_owner_and_a_grace_period(tmp_path, monkeypatch):
    daemon, calls = _orphan_daemon(tmp_path, monkeypatch)
    daemon.run = SimpleNamespace(phase="collection")

    # Nobody has ever owned the session: nothing to protect yet.
    for _ in range(3):
        daemon._tend_owner_lease()
        time.sleep(0.15)
    assert calls == []

    daemon.socket.owners = 1
    daemon._tend_owner_lease()
    daemon.socket.owners = 0
    daemon._tend_owner_lease()  # starts the grace clock
    assert calls == []
    # The UI comes back inside the grace period (a restart): the run is untouched.
    daemon.socket.owners = 1
    daemon._tend_owner_lease()
    daemon.socket.owners = 0
    daemon._tend_owner_lease()
    time.sleep(0.1)
    daemon._tend_owner_lease()
    assert calls == []


def test_orphaned_run_is_stopped_then_leaders_released_once_it_is_down(tmp_path, monkeypatch):
    daemon, calls = _orphan_daemon(tmp_path, monkeypatch)
    daemon.run = SimpleNamespace(phase="collection")
    daemon.socket.owners = 1
    daemon._tend_owner_lease()
    daemon.socket.owners = 0
    daemon._tend_owner_lease()
    time.sleep(0.25)

    assert daemon._tend_owner_lease() is True
    assert calls == ["stop"]  # the leaders stay energized while teleop winds down
    assert "disconnected" in daemon.state.message
    daemon._tend_owner_lease()
    assert calls == ["stop"]  # reacts once, not every tick

    daemon.run = None  # the consumer has exited (episode saved)
    assert daemon._tend_owner_lease() is True
    assert calls == ["stop", ("leaders", False)]
    daemon._tend_owner_lease()
    assert calls == ["stop", ("leaders", False)]
    assert daemon._fatal is None  # the hardware session itself stays up

    # A new owner re-arms the rule for the next disconnect.
    daemon.socket.owners = 1
    daemon._tend_owner_lease()
    daemon.socket.owners = 0
    daemon._tend_owner_lease()
    time.sleep(0.25)
    daemon._tend_owner_lease()  # idle session: nothing to stop…
    daemon._tend_owner_lease()  # …but the leaders are released again
    assert calls == ["stop", ("leaders", False), ("leaders", False)]


def test_orphan_shutdown_policy_matches_stdin_eof(tmp_path, monkeypatch):
    daemon, calls = _orphan_daemon(tmp_path, monkeypatch, on_orphan=sess.ORPHAN_SHUTDOWN)
    daemon.socket.owners = 1
    daemon._tend_owner_lease()
    daemon.socket.owners = 0
    daemon._tend_owner_lease()
    time.sleep(0.25)
    daemon._tend_owner_lease()
    daemon._drain_commands()
    assert daemon._fatal == "shutdown" and calls == []


def test_attached_daemon_never_applies_the_orphan_rule(tmp_path, monkeypatch):
    config, overrides = _compose_config(tmp_path)
    daemon = sess.SessionDaemon(config, overrides, orphan_grace_s=0.0)  # not detached
    daemon.socket = _FakeSocket()
    monkeypatch.setattr(daemon, "_handle_stop", lambda: pytest.fail("must not stop"))
    daemon.run = SimpleNamespace(phase="collection")
    daemon._had_owner = True
    for _ in range(3):
        assert daemon._tend_owner_lease() is False


def test_daemon_rejects_an_unknown_orphan_policy(tmp_path):
    config, overrides = _compose_config(tmp_path)
    with pytest.raises(ValueError):
        sess.SessionDaemon(config, overrides, on_orphan="carry_on")


# ---------------------------------------------------------------------------
# End-to-end (sim): a detached daemon outlives its UI, safely
# ---------------------------------------------------------------------------


def _spawn_detached(tmp_path, *flags):
    runtime_dir = tmp_path / "runtime"
    overrides = [
        "rig=bimanual",
        "runtime.sim=true",
        f"runtime.runtime_dir={runtime_dir}",
        f"recording.root={tmp_path / 'datasets'}",
        f"skill.root={tmp_path / 'skills'}",
        "runtime.save_grace_s=60",
        "arms.left.control_enabled=true",
        "arms.left.rate_hz=200", "arms.right.rate_hz=200",
        "arms.left.control_attach_timeout_s=5", "arms.right.control_attach_timeout_s=5",
        "cameras.wrist_left.width=64", "cameras.wrist_left.height=48",
        "cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
        "cameras.static.width=64", "cameras.static.height=48",
    ]
    log_path = tmp_path / "daemon.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            [sys.executable, "-m", "dual_flexiv_control.session", "--detached", *flags, *overrides],
            stdin=subprocess.DEVNULL,  # EOF at once: a detached daemon must not care
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
    return proc, runtime_dir, log_path


def _attach(runtime_dir, proc, log_path, timeout_s: float = 60.0, **kwargs) -> SessionClient:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        assert proc.poll() is None, f"daemon died:\n{open(log_path).read()[-3000:]}"
        client = SessionClient(runtime_dir, **kwargs)
        if client.connect():
            return client
        time.sleep(0.2)
    raise AssertionError(f"daemon never served its socket:\n{open(log_path).read()[-3000:]}")


@pytest.mark.slow
def test_detached_daemon_survives_ui_loss_and_stops_the_orphaned_run(tmp_path):
    proc, runtime_dir, log_path = _spawn_detached(
        tmp_path, "--orphan-grace-s=1", "--lease-timeout-s=2"
    )
    owner = viewer = None
    try:
        owner = _attach(runtime_dir, proc, log_path, owner=True, ping_period_s=0.3)
        viewer = _attach(runtime_dir, proc, log_path, owner=False)
        state = viewer.wait_state(lambda s: s.get("state") == "viewing", 60.0)
        assert state["detached"] is True and state["pid"] == proc.pid

        # A refused start answers immediately, with the reason, to its sender.
        reply = owner.request({"cmd": "start", "phase": "collection", "task": "no_such_task"})
        assert reply["message"] and reply["state"]["state"] == "viewing"

        # An accepted start: the reply already shows the run.
        deadline = time.monotonic() + 60.0
        while True:  # the arms/cameras may still be coming up
            reply = owner.request(
                {"cmd": "start", "phase": "collection", "task": "default"}, timeout_s=30.0
            )
            if reply["state"]["state"] == "collection":
                break
            assert time.monotonic() < deadline, reply
            time.sleep(1.0)
        run_seq = reply["state"]["run_seq"]
        # The other attached client sees it too, pushed rather than polled.
        viewer.wait_state(lambda s: s.get("state") == "collection", 10.0)
        time.sleep(2.0)  # record a little

        # The owning UI dies mid-run.
        owner.close()
        owner = None
        ended = viewer.wait_state(
            lambda s: s.get("state") == "viewing"
            and (s.get("last_outcome") or {}).get("run_seq") == run_seq,
            90.0,
        )
        assert ended["last_outcome"]["outcome"] == "saved", ended["last_outcome"]
        assert proc.poll() is None, "the hardware session must survive its UI"
        assert not (sess.read_state(runtime_dir) or {}).get("arms_down")

        # A new UI attaches to the same daemon and takes over.
        owner = _attach(runtime_dir, proc, log_path, owner=True, ping_period_s=0.3)
        assert owner.state["run_id"] == state["run_id"]
        assert owner.request({"cmd": "stop"})["message"] == "no active run to stop"

        assert owner.request({"cmd": "shutdown"})["cmd"] == "shutdown"
        assert proc.wait(timeout=60.0) == 0
        assert not os.path.exists(socket_path(runtime_dir))
    finally:
        for client in (owner, viewer):
            if client is not None:
                client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------------------------------------------------------------------------
# The dashboard's SessionManager in detached mode
# ---------------------------------------------------------------------------


def test_manager_stays_on_stdin_unless_detached_is_opted_into(monkeypatch):
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard import session as dsession

    monkeypatch.delenv("DFC_SESSION_DETACHED", raising=False)
    assert dsession.detached_enabled() is False
    assert dsession.SessionManager()._detached is False
    assert "--detached" not in dsession._daemon_cmd("bimanual", True)
    assert dsession.SessionManager().request({"cmd": "stop"}) is None  # no replies on stdin
    monkeypatch.setenv("DFC_SESSION_DETACHED", "1")
    assert dsession.SessionManager()._detached is True
    cmd = dsession._daemon_cmd("bimanual", True, detached=True)
    assert cmd.index("--detached") < cmd.index("rig=bimanual")


@pytest.mark.slow
def test_restarted_dashboard_adopts_the_running_detached_daemon(tmp_path, monkeypatch):
    """A dashboard restart must not tear the rig session down: the old manager
    exits leaving the daemon up, the new one adopts it (same pid, same run id)
    instead of spawning a second, and can still shut it down."""
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard.session import SessionManager

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DFC_SESSION_DETACHED", "1")
    first = SessionManager()
    second = None
    pid = None
    try:
        assert first.ensure("bimanual", sim=True) is True
        assert _wait(lambda: first.view().state == "viewing", 60.0), first.log_tail()
        pid = first._proc.pid
        run_id = first.view().run_id
        assert first.ensure("bimanual", sim=True) is False  # already matching

        # Commands are acknowledged with their own feedback.
        reply = first.request({"cmd": "stop"})
        assert reply["message"] == "no active run to stop"
        assert first.send({"cmd": "stop"}) is True

        # -- the dashboard process "exits" -------------------------------------
        first._atexit()
        threading.Thread(target=first._proc.wait, daemon=True).start()  # reap, as init would
        time.sleep(1.0)
        assert first._proc.poll() is None, "a detached daemon must outlive its dashboard"

        # -- a fresh dashboard starts ------------------------------------------
        second = SessionManager()
        assert second.view().state == "down"            # not attached yet
        assert second.ensure("bimanual", sim=True) is False  # adopted, not respawned
        assert second._adopted_pid == pid and second._proc is None
        view = second.view()
        assert view.state == "viewing" and view.run_id == run_id
        assert view.log_path and os.path.samefile(view.log_path, first._log_path)
        assert second.request({"cmd": "stop"})["message"] == "no active run to stop"

        second.shutdown()
        assert _wait(lambda: first._proc.poll() is not None, 30.0)
        assert first._proc.returncode == 0
        assert second.view().state == "down"
        assert sess.read_state(tmp_path / "runtime") is None, "session.json must be swept"
    finally:
        for manager in (second, first):
            if manager is not None and manager._client is not None:
                manager._client.close()
        if pid is not None and first._proc.poll() is None:
            first._proc.terminate()
            first._proc.wait(timeout=30.0)


# ---------------------------------------------------------------------------
# A detached daemon in its own systemd scope
# ---------------------------------------------------------------------------


def _cgroup(pid: int) -> str:
    with open(f"/proc/{pid}/cgroup") as f:
        return f.read().strip().rsplit(":", 1)[-1]


def test_scope_command_wraps_the_daemon_without_changing_it(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard import session as dsession

    monkeypatch.setattr(dsession, "_systemd_run", lambda: "/usr/bin/systemd-run")
    daemon = ["dfc-session", "--detached", "rig=bimanual", "runtime.sim=true"]
    cmd = dsession._scope_cmd(daemon, str(tmp_path / "runtime"))
    split = cmd.index("--")
    assert cmd[:3] == ["/usr/bin/systemd-run", "--user", "--scope"]
    assert cmd[split + 1:] == daemon  # the daemon's own argv is untouched
    unit = next(arg for arg in cmd[:split] if arg.startswith("--unit="))
    assert unit.startswith("--unit=dfc-session-") and str(os.getpid()) in unit
    # Same runtime dir -> same digest; another runtime dir -> another unit family.
    def digest(argv) -> str:
        name = next(arg for arg in argv if arg.startswith("--unit="))
        return name.removeprefix("--unit=dfc-session-").split("-")[0]

    assert len(digest(cmd)) == 8
    assert digest(cmd) == digest(dsession._scope_cmd(daemon, str(tmp_path / "runtime")))
    assert digest(cmd) != digest(dsession._scope_cmd(daemon, str(tmp_path / "elsewhere")))


def test_scope_is_skipped_when_disabled_or_unavailable(monkeypatch):
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard import session as dsession

    monkeypatch.setattr(dsession, "_scope_available", lambda: True)
    monkeypatch.delenv("DFC_SESSION_SCOPE", raising=False)
    assert dsession.scope_enabled() is True
    monkeypatch.setenv("DFC_SESSION_SCOPE", "0")
    assert dsession.scope_enabled() is False
    monkeypatch.delenv("DFC_SESSION_SCOPE")
    monkeypatch.setattr(dsession, "_scope_available", lambda: False)
    assert dsession.scope_enabled() is False  # e.g. no user systemd manager

    monkeypatch.undo()
    monkeypatch.setattr(dsession, "_systemd_run", lambda: None)
    dsession._scope_available.cache_clear()
    try:
        assert dsession._scope_available() is False  # systemd-run not installed
    finally:
        dsession._scope_available.cache_clear()


_STAND_IN_DASHBOARD = r"""
import sys, time
from dual_flexiv_control.dashboard.session import SessionManager

manager = SessionManager()
manager.ensure("bimanual", True)
deadline = time.monotonic() + 90.0
while manager.view().state != "viewing" and time.monotonic() < deadline:
    time.sleep(0.2)
print("STATE", manager.view().state, "PID", manager._proc.pid, flush=True)
time.sleep(3600)
"""


@pytest.mark.slow
def test_stopping_the_dashboards_unit_leaves_the_scoped_daemon_running(tmp_path, monkeypatch):
    """The real failure this guards against: the dashboard runs as a systemd unit
    with KillMode=control-group, so stopping it kills everything in its cgroup.
    A scoped daemon is not in that cgroup, survives, and is adopted by the next
    dashboard."""
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard import session as dsession

    if not dsession._scope_available():
        pytest.skip("no systemd user manager to create scopes with")
    src = os.path.dirname(os.path.dirname(os.path.abspath(sess.__file__)))
    script = tmp_path / "stand_in_dashboard.py"
    script.write_text(_STAND_IN_DASHBOARD)
    out = tmp_path / "dashboard.out"
    unit = f"dfc-test-dashboard-{os.getpid()}-{int(time.time())}"
    env = {"PYTHONPATH": src, "DFC_SESSION_DETACHED": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "PATH": os.environ.get("PATH", "")}
    launch = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}",
              "--property=KillMode=control-group", f"--working-directory={tmp_path}",
              f"--property=StandardOutput=append:{out}", f"--property=StandardError=append:{out}"]
    for key, value in env.items():
        launch.append(f"--setenv={key}={value}")
    subprocess.run([*launch, "--", sys.executable, str(script)], check=True, timeout=30)
    runtime_dir = tmp_path / "runtime"
    pid = None
    adopter = None
    try:
        assert _wait(lambda: out.exists() and "STATE" in out.read_text(), 120.0), (
            out.read_text() if out.exists() else "no output")
        assert "STATE viewing" in out.read_text(), out.read_text()
        state = sess.read_state(runtime_dir)
        pid = int(state["pid"])
        assert f"PID {pid}" in out.read_text()  # systemd-run exec'd: the pid we spawned IS the daemon
        dashboard_cgroup = subprocess.run(
            ["systemctl", "--user", "show", "-p", "ControlGroup", "--value", unit],
            capture_output=True, text=True, timeout=10).stdout.strip()
        daemon_cgroup = _cgroup(pid)
        assert dashboard_cgroup.endswith(f"{unit}.service")
        assert daemon_cgroup.endswith(".scope") and "dfc-session-" in daemon_cgroup
        assert not daemon_cgroup.startswith(dashboard_cgroup), (daemon_cgroup, dashboard_cgroup)

        # Stop the dashboard's unit the way a restart does.
        subprocess.run(["systemctl", "--user", "stop", unit], check=True, timeout=120)
        time.sleep(2.0)
        assert dsession._pid_alive(pid), "the daemon must survive its dashboard's unit"
        survived = sess.read_state(runtime_dir)
        assert survived["pid"] == pid and survived["run_id"] == state["run_id"]
        assert time.time() - survived["heartbeat_ts"] < 5.0  # and it is still ticking

        # The next dashboard adopts it and can stop it.
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DFC_SESSION_DETACHED", "1")
        adopter = dsession.SessionManager()
        assert adopter.ensure("bimanual", sim=True) is False
        assert adopter._adopted_pid == pid
        assert _wait(lambda: adopter.view().state == "viewing", 30.0)
        adopter.shutdown()
        assert _wait(lambda: not dsession._pid_alive(pid), 60.0)
    finally:
        subprocess.run(["systemctl", "--user", "stop", unit], timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if adopter is not None and adopter._client is not None:
            adopter._client.close()
        if pid is not None and dsession._pid_alive(pid):
            os.kill(pid, 15)
            _wait(lambda: not dsession._pid_alive(pid), 60.0)


# ---------------------------------------------------------------------------
# End-to-end (sim): an unresponsive policy server does not freeze the daemon
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_daemon_stays_responsive_while_an_eval_start_waits_on_a_dead_policy_server(tmp_path):
    """The policy server accepts the TCP connection and never speaks. The start
    is answered at once, the daemon keeps serving other commands in a tick or
    two, and the eventual failure arrives as pushed state."""
    import socket

    blackhole = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blackhole.bind(("127.0.0.1", 0))
    blackhole.listen(8)  # connections complete in the kernel; nobody ever replies
    port = blackhole.getsockname()[1]
    proc, runtime_dir, log_path = _spawn_detached(tmp_path, "--on-orphan=shutdown")
    owner = None
    try:
        owner = _attach(runtime_dir, proc, log_path, owner=True, ping_period_s=0.5)
        assert owner.wait_state(lambda s: s.get("state") == "viewing", 60.0)
        start = {"cmd": "start", "phase": "eval", "task": "default", "policy": "openpi",
                 "host": "127.0.0.1", "port": port}
        deadline = time.monotonic() + 90.0
        while True:  # arms/cameras may still be starting
            t0 = time.monotonic()
            reply = owner.request(start, timeout_s=30.0)
            took = time.monotonic() - t0
            if "checking the policy server" in (reply["message"] or ""):
                break
            assert time.monotonic() < deadline, reply
            time.sleep(1.0)
        assert took < 1.5, f"the start reply waited {took:.1f}s on the policy server"
        assert reply["message"] == f"checking the policy server at 127.0.0.1:{port}…"
        assert reply["state"]["state"] == "viewing"
        assert reply["state"]["pending"]["phase"] == "eval"

        # While the handshake hangs, the loop answers other commands promptly.
        slowest = 0.0
        beats = set()
        for _ in range(10):
            t0 = time.monotonic()
            other = owner.request({"cmd": "definitely-not-a-command"}, timeout_s=5.0)
            slowest = max(slowest, time.monotonic() - t0)
            beats.add(other["state"]["heartbeat_ts"])
            if not other["state"].get("pending"):
                break
            time.sleep(0.2)
        assert slowest < 0.5, f"a command took {slowest:.2f}s while the probe was in flight"
        assert len(beats) > 1, "the heartbeat stopped while the probe was in flight"

        failed = owner.wait_state(
            lambda s: (s.get("message") or "").startswith("start failed"), 30.0)
        assert failed is not None, open(log_path).read()[-3000:]
        assert failed["state"] == "viewing" and not failed.get("pending")
        assert proc.poll() is None
    finally:
        blackhole.close()
        if owner is not None:
            try:
                owner.request({"cmd": "shutdown"}, timeout_s=10.0)
            except Exception:  # noqa: BLE001 - fall through to terminate
                pass
            owner.close()
        try:
            proc.wait(timeout=60.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=30.0)
