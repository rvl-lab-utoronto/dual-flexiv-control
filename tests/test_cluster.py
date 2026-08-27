"""Persistent cluster SSH control-socket management."""

from __future__ import annotations

import subprocess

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
    assert command[:4] == [
        "/usr/bin/gnome-terminal",
        "--title=DFC Cluster Login",
        "--",
        "/usr/bin/ssh",
    ]
    assert "-M" in command
    assert "ControlPersist=yes" in command
    assert command[command.index("-i") + 1] == str(tmp_path / "id_cluster")
    assert "IdentitiesOnly=yes" in command
    assert command[-1] == manager.target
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
