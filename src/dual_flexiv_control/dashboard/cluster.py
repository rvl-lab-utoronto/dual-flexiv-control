"""Persistent SSH control socket for DFC cluster integrations.

The cluster requires interactive authentication, including 2FA.  A dashboard
button therefore opens one local terminal for the login ceremony; successful
authentication backgrounds an OpenSSH ``ControlMaster`` that owns a Unix socket.
Dashboard reruns and future cluster commands reuse that socket without prompting
again.  No passwords, tokens, or SSH private keys pass through Streamlit.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


DEFAULT_CLUSTER_HOST = "killarney.alliancecan.ca"
DEFAULT_CLUSTER_USER = "jross02"
DEFAULT_CONTROL_PERSIST = "yes"
DEFAULT_AUTH_TIMEOUT_S = 180.0


@dataclass(frozen=True)
class ClusterStatus:
    """One immutable connectivity snapshot for the dashboard status bar."""

    state: str
    target: str
    socket_path: str
    detail: str
    checked_at: dt.datetime
    master_pid: int | None = None

    @property
    def connected(self) -> bool:
        return self.state == "connected"


@dataclass(frozen=True)
class ClusterAction:
    """Result of asking the manager to connect or disconnect."""

    ok: bool
    message: str


class ClusterSocketManager:
    """Own the lifecycle contract for one OpenSSH multiplexing socket."""

    def __init__(
        self,
        *,
        host: str | None = None,
        user: str | None = None,
        socket_path: str | Path | None = None,
        control_persist: str = DEFAULT_CONTROL_PERSIST,
        auth_timeout_s: float = DEFAULT_AUTH_TIMEOUT_S,
        ssh_executable: str | None = None,
        terminal_executable: str | None = None,
        identity_file: str | Path | None = None,
    ) -> None:
        self.host = host or os.environ.get("DFC_CLUSTER_HOST", DEFAULT_CLUSTER_HOST)
        self.user = user or os.environ.get("DFC_CLUSTER_USER", DEFAULT_CLUSTER_USER)
        self.target = f"{self.user}@{self.host}"
        default_socket = (
            Path.home()
            / ".cache"
            / "dual-flexiv-control"
            / "ssh"
            / "cluster.sock"
        )
        self.socket_path = Path(
            socket_path or os.environ.get("DFC_CLUSTER_SOCKET", str(default_socket))
        ).expanduser()
        self.control_persist = str(control_persist)
        self.auth_timeout_s = float(auth_timeout_s)
        self.ssh_executable = ssh_executable or shutil.which("ssh") or "ssh"
        self.terminal_executable = terminal_executable
        configured_identity = identity_file or os.environ.get("DFC_CLUSTER_IDENTITY")
        workstation_identity = Path.home() / ".ssh" / "id_ed25519_claude"
        if configured_identity:
            self.identity_file: Path | None = Path(configured_identity).expanduser()
        elif workstation_identity.is_file():
            self.identity_file = workstation_identity
        else:
            self.identity_file = None
        self._connect_launched_at: float | None = None
        self._lock = threading.RLock()

    def status(self) -> ClusterStatus:
        """Probe the local control master without opening a new SSH connection."""
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> ClusterStatus:
        now = dt.datetime.now(dt.timezone.utc)
        if not self.socket_path.exists():
            if (
                self._connect_launched_at is not None
                and time.monotonic() - self._connect_launched_at < self.auth_timeout_s
            ):
                return ClusterStatus(
                    state="connecting",
                    target=self.target,
                    socket_path=str(self.socket_path),
                    detail="Waiting for SSH authentication and 2FA in the login window.",
                    checked_at=now,
                )
            self._connect_launched_at = None
            return ClusterStatus(
                state="disconnected",
                target=self.target,
                socket_path=str(self.socket_path),
                detail="No authenticated SSH control socket.",
                checked_at=now,
            )

        try:
            result = subprocess.run(
                self._control_command("check"),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return ClusterStatus(
                state="error",
                target=self.target,
                socket_path=str(self.socket_path),
                detail=f"Could not inspect the SSH control socket: {exc}",
                checked_at=now,
            )

        output = " ".join(
            part.strip() for part in (result.stdout, result.stderr) if part.strip()
        )
        if result.returncode == 0:
            self._connect_launched_at = None
            match = re.search(r"pid=(\d+)", output)
            pid = int(match.group(1)) if match else None
            return ClusterStatus(
                state="connected",
                target=self.target,
                socket_path=str(self.socket_path),
                detail=output or "SSH control master is running.",
                checked_at=now,
                master_pid=pid,
            )
        return ClusterStatus(
            state="error",
            target=self.target,
            socket_path=str(self.socket_path),
            detail=output or "The SSH control socket is stale.",
            checked_at=now,
        )

    def connect(self) -> ClusterAction:
        """Open an interactive terminal that establishes the control master."""
        with self._lock:
            current = self._status_unlocked()
            if current.connected:
                return ClusterAction(
                    True,
                    f"Cluster is already connected (PID {current.master_pid}).",
                )
            if current.state == "connecting":
                return ClusterAction(True, "Cluster authentication is already in progress.")

            self._prepare_socket_dir()
            if self.socket_path.exists():
                self.socket_path.unlink()
            terminal = self._terminal()
            command = [
                terminal,
                "--title=DFC Cluster Login",
                "--",
                *self._master_command(),
            ]
            try:
                subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=self._terminal_environment(),
                    start_new_session=True,
                )
            except OSError as exc:
                self._connect_launched_at = None
                return ClusterAction(False, f"Could not open the cluster login window: {exc}")
            self._connect_launched_at = time.monotonic()
            return ClusterAction(
                True,
                "Cluster login opened; complete the SSH prompts and approve 2FA.",
            )

    def disconnect(self) -> ClusterAction:
        """Ask the control master to exit, then remove only its stale socket."""
        with self._lock:
            self._connect_launched_at = None
            if not self.socket_path.exists():
                return ClusterAction(True, "Cluster is already disconnected.")
            try:
                result = subprocess.run(
                    self._control_command("exit"),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return ClusterAction(False, f"Could not stop the SSH control master: {exc}")
            if result.returncode != 0:
                detail = (result.stderr or result.stdout).strip()
                return ClusterAction(False, detail or "SSH control master did not exit.")
            if self.socket_path.exists():
                self.socket_path.unlink()
            return ClusterAction(True, "Cluster SSH connection closed.")

    def run(
        self,
        remote_command: Sequence[str],
        *,
        timeout: float | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Run one argv-safe remote command through the authenticated socket."""
        with self._lock:
            status = self._status_unlocked()
            if not status.connected:
                raise RuntimeError(f"cluster is not connected: {status.detail}")
            command = [
                self.ssh_executable,
                "-S",
                str(self.socket_path),
                "-o",
                "ControlMaster=auto",
                "-o",
                "BatchMode=yes",
                self.target,
                "--",
                *[str(value) for value in remote_command],
            ]
        return subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def run_login(
        self,
        remote_command: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Run argv through the remote login environment with quoting intact.

        Alliance's Slurm commands are added by login-shell modules. OpenSSH
        transmits remote commands as a shell string rather than a real argv, so
        quote the requested argv once here instead of making callers assemble
        fragile shell snippets.
        """
        if not remote_command:
            raise ValueError("a remote command is required")
        command = f"exec {shlex.join(str(value) for value in remote_command)}"
        if cwd is not None:
            if not str(cwd).startswith("/"):
                raise ValueError("remote working directory must be absolute")
            command = f"cd -- {shlex.quote(str(cwd))} && {command}"
        return self.run(
            ["bash", "-lc", shlex.quote(command)],
            timeout=timeout,
            check=check,
        )

    def _prepare_socket_dir(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.socket_path.parent.chmod(0o700)

    def _terminal(self) -> str:
        terminal = self.terminal_executable or shutil.which("gnome-terminal")
        if not terminal:
            raise RuntimeError(
                "gnome-terminal is required for interactive cluster authentication"
            )
        return terminal

    @staticmethod
    def _terminal_environment() -> dict[str, str]:
        """Preserve the desktop session, with a safe local-display fallback."""
        env = os.environ.copy()
        if "DISPLAY" not in env and Path("/tmp/.X11-unix/X1").exists():
            env["DISPLAY"] = ":1"
            authority = Path("/run/user") / str(os.getuid()) / "gdm" / "Xauthority"
            if authority.exists():
                env["XAUTHORITY"] = str(authority)
        return env

    def _control_command(self, operation: str) -> list[str]:
        return [
            self.ssh_executable,
            "-S",
            str(self.socket_path),
            "-O",
            operation,
            self.target,
        ]

    def _master_command(self) -> list[str]:
        command = [
            self.ssh_executable,
            "-M",
            "-S",
            str(self.socket_path),
            "-o",
            "ControlMaster=yes",
            "-o",
            f"ControlPersist={self.control_persist}",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "ConnectTimeout=15",
            "-o",
            "ExitOnForwardFailure=yes",
        ]
        if self.identity_file is not None:
            command.extend(
                [
                    "-i",
                    str(self.identity_file),
                    "-o",
                    "IdentitiesOnly=yes",
                ]
            )
        command.extend(["-fN", self.target])
        return command
