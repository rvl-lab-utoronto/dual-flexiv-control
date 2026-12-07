"""Persistent cluster SSH control-socket management."""

from __future__ import annotations

import subprocess

from dual_flexiv_control.dashboard.cluster import configured_cluster_usernames
from dual_flexiv_control.dashboard.cluster import ClusterSocketManager


def _manager(tmp_path) -> ClusterSocketManager:
    return ClusterSocketManager(
        host="cluster.example",
        user="jross02",
        socket_path=tmp_path / "ssh" / "cluster.sock",
        ssh_executable="/usr/bin/ssh",
        terminal_executable="/usr/bin/gnome-terminal",
        identity_file=tmp_path / "id_cluster",
    )


def test_dashboard_accounts_and_default_sockets_are_scoped_per_user(monkeypatch):
    monkeypatch.delenv("DFC_CLUSTER_USER", raising=False)
    monkeypatch.delenv("DFC_CLUSTER_USERS", raising=False)
    monkeypatch.delenv("DFC_CLUSTER_SOCKET", raising=False)

    assert configured_cluster_usernames() == ("jross02", "kutyash", "qtcc")
    james = ClusterSocketManager(host="cluster.example", user="jross02")
    kutyash = ClusterSocketManager(host="cluster.example", user="kutyash")
    qtcc = ClusterSocketManager(host="cluster.example", user="qtcc")

    assert james.target == "jross02@cluster.example"
    assert kutyash.target == "kutyash@cluster.example"
    assert qtcc.target == "qtcc@cluster.example"
    assert james.socket_path.name == "cluster-jross02.sock"
    assert kutyash.socket_path.name == "cluster-kutyash.sock"
    assert qtcc.socket_path.name == "cluster-qtcc.sock"
    assert james.socket_path != kutyash.socket_path
    assert qtcc.socket_path not in {james.socket_path, kutyash.socket_path}


def test_environment_socket_override_is_scoped_per_user(tmp_path, monkeypatch):
    monkeypatch.setenv("DFC_CLUSTER_SOCKET", str(tmp_path / "cluster.sock"))

    james = ClusterSocketManager(host="cluster.example", user="jross02")
    kutyash = ClusterSocketManager(host="cluster.example", user="kutyash")

    assert james.socket_path == tmp_path / "cluster-jross02.sock"
    assert kutyash.socket_path == tmp_path / "cluster-kutyash.sock"


def test_training_hosts_with_same_user_get_distinct_control_sockets(monkeypatch):
    monkeypatch.delenv("DFC_CLUSTER_SOCKET", raising=False)

    killarney = ClusterSocketManager(host="killarney.example", user="robot")
    borabora = ClusterSocketManager(
        host="borabora",
        user="robot",
        socket_scope="borabora",
    )

    assert killarney.socket_path.name == "cluster-robot.sock"
    assert borabora.socket_path.name == "cluster-borabora-robot.sock"
    assert killarney.socket_path != borabora.socket_path


def test_workstation_default_identity_is_not_reused_for_other_users(monkeypatch):
    monkeypatch.delenv("DFC_CLUSTER_IDENTITY", raising=False)
    monkeypatch.delenv("DFC_CLUSTER_IDENTITY_KUTYASH", raising=False)

    manager = ClusterSocketManager(host="cluster.example", user="kutyash")

    assert manager.identity_file is None
    script = manager._interactive_master_script()
    assert script.count(manager.ssh_executable) == 1
    assert "IdentitiesOnly=yes" not in script
    assert "Retrying with interactive authentication" not in script
    assert "Press Enter to close this window" in script
    subprocess.run(["/bin/bash", "-n", "-c", script], check=True)


def test_configured_identity_fallback_script_has_valid_shell_syntax(tmp_path):
    script = _manager(tmp_path)._interactive_master_script()

    assert "Retrying with interactive authentication" in script
    subprocess.run(["/bin/bash", "-n", "-c", script], check=True)


def test_missing_socket_is_disconnected(tmp_path):
    manager = _manager(tmp_path)

    status = manager.status()

    assert status.state == "disconnected"
    assert status.target == "jross02@cluster.example"
    assert status.connected is False


def test_connected_socket_reports_master_pid(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    manager.socket_path.parent.mkdir()
    manager.socket_path.touch()
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="",
            stderr="Master running (pid=4242)\n",
        )

    monkeypatch.setattr(subprocess, "run", run)

    status = manager.status()

    assert status.connected is True
    assert status.master_pid == 4242
    assert commands == [
        [
            "/usr/bin/ssh",
            "-S",
            str(manager.socket_path),
            "-O",
            "check",
            manager.target,
        ]
    ]


def test_connect_opens_interactive_terminal_and_enters_connecting_state(
    tmp_path,
    monkeypatch,
):
    manager = _manager(tmp_path)
    launches = []

    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda command, **kwargs: launches.append((command, kwargs)) or object(),
    )

    result = manager.connect()
    status = manager.status()

    assert result.ok is True
    assert status.state == "connecting"
    command, kwargs = launches[0]
    assert command[:3] == [
        "/usr/bin/gnome-terminal",
        "--title=DFC Cluster Login · jross02@cluster.example",
        "--",
    ]
    assert command[3:5] == ["/bin/bash", "-c"]
    script = command[5]
    assert script.count("/usr/bin/ssh") == 2
    assert "-M" in script
    assert "ControlPersist=yes" in script
    assert str(tmp_path / "id_cluster") in script
    assert script.count("IdentitiesOnly=yes") == 1
    assert "Retrying with interactive authentication" in script
    assert "Press Enter to close this window" in script
    assert script.count(manager.target) == 2
    assert kwargs["start_new_session"] is True
    assert "env" in kwargs
    assert manager.socket_path.parent.stat().st_mode & 0o777 == 0o700


def test_disconnect_exits_master_and_removes_socket(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    manager.socket_path.parent.mkdir()
    manager.socket_path.touch()
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="Exit request sent.\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)

    result = manager.disconnect()

    assert result.ok is True
    assert commands[0][-3:] == ["-O", "exit", manager.target]
    assert not manager.socket_path.exists()


def test_remote_command_reuses_authenticated_socket(tmp_path, monkeypatch):
    manager = _manager(tmp_path)
    manager.socket_path.parent.mkdir()
    manager.socket_path.touch()
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        if "-O" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="",
                stderr="Master running (pid=99)\n",
            )
        return subprocess.CompletedProcess(command, 0, stdout="job-123\n", stderr="")

    monkeypatch.setattr(subprocess, "run", run)

    result = manager.run(["sbatch", "train.sh"], timeout=10)

    assert result.stdout == "job-123\n"
    assert commands[1] == [
        "/usr/bin/ssh",
        "-S",
        str(manager.socket_path),
        "-o",
        "ControlMaster=auto",
        "-o",
        "BatchMode=yes",
        manager.target,
        "--",
        "sbatch",
        "train.sh",
    ]


def test_login_command_preserves_argv_and_remote_working_directory(
    tmp_path, monkeypatch
):
    manager = _manager(tmp_path)
    calls = []
    monkeypatch.setattr(
        manager,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs))
        or subprocess.CompletedProcess(command, 0, stdout="5044000\n", stderr=""),
    )

    result = manager.run_login(
        ["sbatch", "--parsable", "job with spaces.sh"],
        cwd="/scratch/jross02/dfc jobs/run-1",
        timeout=15,
    )

    assert result.stdout == "5044000\n"
    command, kwargs = calls[0]
    assert command[:2] == ["bash", "-lc"]
    assert command[2].startswith("'")
    assert "cd -- '" in command[2]
    assert "exec sbatch --parsable '" in command[2]
    assert kwargs == {"timeout": 15, "check": False}
