"""Persistent SSH control socket for DFC remote-host integrations.

The cluster requires interactive authentication, including 2FA.  A dashboard
button therefore opens one local terminal for the login ceremony; successful
authentication backgrounds an OpenSSH ``ControlMaster`` that owns a Unix socket.
The dashboard and future cluster commands reuse that socket without prompting
again.  No passwords, tokens, or SSH private keys pass through the dashboard.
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
DEFAULT_CLUSTER_USERS = (DEFAULT_CLUSTER_USER, "kutyash", "qtcc")
DEFAULT_CONTROL_PERSIST = "yes"
DEFAULT_AUTH_TIMEOUT_S = 180.0
_CLUSTER_USER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def validate_cluster_username(value: str) -> str:
    """Return one username safe for SSH targets and per-user socket names."""
    username = str(value).strip()
    if not _CLUSTER_USER_RE.fullmatch(username):
        raise ValueError(f"invalid cluster username: {value!r}")
    return username


def configured_cluster_usernames() -> tuple[str, ...]:
    """Cluster accounts offered by the dashboard, active/default account first."""
    configured = os.environ.get("DFC_CLUSTER_USER", DEFAULT_CLUSTER_USER)
    extras = re.split(r"[,\s]+", os.environ.get("DFC_CLUSTER_USERS", "").strip())
    result = []
    for candidate in (configured, *DEFAULT_CLUSTER_USERS, *extras):
        if not candidate:
            continue
        username = validate_cluster_username(candidate)
        if username not in result:
            result.append(username)
    return tuple(result)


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
        socket_scope: str | None = None,
    ) -> None:
        self.host = host or os.environ.get("DFC_CLUSTER_HOST", DEFAULT_CLUSTER_HOST)
        selected_user = (
            user
            if user is not None
            else os.environ.get("DFC_CLUSTER_USER", DEFAULT_CLUSTER_USER)
        )
        self.user = validate_cluster_username(selected_user)
        self.target = f"{self.user}@{self.host}"
        scope = str(socket_scope or "").strip()
        if scope and not _CLUSTER_USER_RE.fullmatch(scope):
            raise ValueError(f"invalid SSH socket scope: {socket_scope!r}")
        socket_stem = (
            f"cluster-{scope}-{self.user}" if scope else f"cluster-{self.user}"
        )
        default_socket = (
            Path.home()
            / ".cache"
            / "dual-flexiv-control"
            / "ssh"
            / f"{socket_stem}.sock"
        )
        environment_socket = os.environ.get("DFC_CLUSTER_SOCKET")
        configured_socket = socket_path or environment_socket or default_socket
        configured_socket = str(configured_socket)
        if "{user}" in configured_socket:
            configured_socket = configured_socket.replace("{user}", self.user)
        elif socket_path is None and environment_socket:
            # Preserve an environment-selected directory/stem while making the
            # resulting control socket account-specific. Explicit constructor
            # paths remain exact for callers that manage scoping themselves.
            base = Path(configured_socket)
            scoped_user = f"{scope}-{self.user}" if scope else self.user
            configured_socket = str(
                base.with_name(f"{base.stem}-{scoped_user}{base.suffix}")
            )
        self.socket_path = Path(configured_socket).expanduser()
        self.control_persist = str(control_persist)
        self.auth_timeout_s = float(auth_timeout_s)
        self.ssh_executable = ssh_executable or shutil.which("ssh") or "ssh"
        self.terminal_executable = terminal_executable
        per_user_identity_name = (
            "DFC_CLUSTER_IDENTITY_"
            + re.sub(r"[^A-Za-z0-9]", "_", self.user).upper()
        )
        scope_identity = ""
        if scope:
            environment_scope = re.sub(r"[^A-Za-z0-9]", "_", scope).upper()
            environment_user = re.sub(r"[^A-Za-z0-9]", "_", self.user).upper()
            scope_identity = (
                os.environ.get(
                    f"DFC_TRAIN_IDENTITY_{environment_scope}_{environment_user}"
                )
                or os.environ.get(f"DFC_TRAIN_IDENTITY_{environment_scope}")
                or os.environ.get("DFC_TRAIN_IDENTITY")
                or ""
            )
        configured_identity = identity_file or scope_identity
        if not configured_identity and not scope:
            configured_identity = (
                os.environ.get(per_user_identity_name)
                or os.environ.get("DFC_CLUSTER_IDENTITY")
            )
        workstation_identity = Path.home() / ".ssh" / "id_ed25519_claude"
        if configured_identity:
            self.identity_file: Path | None = Path(configured_identity).expanduser()
        elif self.user == DEFAULT_CLUSTER_USER and workstation_identity.is_file():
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
                f"--title=DFC Cluster Login · {self.target}",
                "--",
                "/bin/bash",
                "-c",
                self._interactive_master_script(),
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

    def _master_command(self, *, use_identity: bool = True) -> list[str]:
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
        if use_identity and self.identity_file is not None:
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

    def _interactive_master_script(self) -> str:
        """Authenticate with a key fallback while preserving failures onscreen."""
        lines = [
            shlex.join(self._master_command()),
            "status=$?",
        ]
        if self.identity_file is not None:
            lines.extend([
                'if [ "$status" -eq 255 ]; then',
                "  printf '\\nThe configured SSH identity was not accepted. "
                "Retrying with interactive authentication...\\n\\n'",
                f"  {shlex.join(self._master_command(use_identity=False))}",
                "  status=$?",
                "fi",
            ])
        lines.extend([
            'if [ "$status" -ne 0 ]; then',
            "  printf '\\nSSH authentication did not complete. "
            "The error above has been kept visible.\\n'",
            "  read -r -p 'Press Enter to close this window...' _",
            "fi",
            'exit "$status"',
        ])
        return "\n".join(lines)
