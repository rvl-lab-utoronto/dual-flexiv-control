"""Training-host profiles shared by the dashboard and remote job backend.

The profile is the boundary between DFC's host-independent training contract
(immutable input snapshot, durable status, mirrored log, pullable artifacts)
and the host's execution mechanism.  Killarney implements that contract with
Slurm and Apptainer; workstation-class GPU hosts implement it with the small
``training_host_agent.py`` runner staged alongside each job.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dual_flexiv_control.dashboard import cluster


_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
EXECUTORS = ("slurm", "direct")


@dataclass(frozen=True)
class TrainingHostProfile:
    """Everything DFC needs to stage and execute a job on one SSH host."""

    key: str
    label: str
    ssh_host: str
    users: tuple[str, ...]
    executor: str
    remote_root: str
    gpu_types: tuple[str, ...]
    gpu_labels: tuple[tuple[str, str], ...]
    default_gpu_type: str
    walltimes: tuple[str, ...]
    walltime_labels: tuple[tuple[str, str], ...]
    default_walltime: str
    openpi_root: str = ""
    python_executable: str = ""
    agent_python: str = "/usr/bin/python3"
    slurm_account: str = ""
    openpi_sif: str = ""

    def __post_init__(self) -> None:
        if not _KEY_RE.fullmatch(self.key):
            raise ValueError(f"invalid training host key: {self.key!r}")
        if self.executor not in EXECUTORS:
            raise ValueError(
                f"unknown executor {self.executor!r}; choose one of: "
                f"{', '.join(EXECUTORS)}"
            )
        if not self.users:
            raise ValueError(f"training host {self.key!r} has no SSH users")
        for user in self.users:
            cluster.validate_cluster_username(user)
        if not self.remote_root.startswith("/"):
            raise ValueError(
                f"training host {self.key!r} remote_root must be absolute"
            )
        if not self.gpu_types or self.default_gpu_type not in self.gpu_types:
            raise ValueError(f"training host {self.key!r} has no valid default GPU")
        if not self.walltimes or self.default_walltime not in self.walltimes:
            raise ValueError(
                f"training host {self.key!r} has no valid default walltime"
            )
        if self.executor == "direct" and (
            not self.openpi_root.startswith("/")
            or not self.python_executable.startswith("/")
            or not self.agent_python.startswith("/")
        ):
            raise ValueError(
                f"direct training host {self.key!r} needs absolute OpenPI paths"
            )
        if self.executor == "slurm" and (
            not self.slurm_account or not self.openpi_sif.startswith("/")
        ):
            raise ValueError(
                f"Slurm training host {self.key!r} needs an account and absolute SIF"
            )

    @property
    def gpu_label_map(self) -> dict[str, str]:
        return dict(self.gpu_labels)

    @property
    def walltime_label_map(self) -> dict[str, str]:
        return dict(self.walltime_labels)

    def root_for(self, user: str) -> str:
        """Resolve this account's safe job root without shell expansion."""
        username = cluster.validate_cluster_username(user)
        root = self.remote_root.format(user=username).rstrip("/")
        parts = root.split("/")[1:]
        if not root.startswith("/") or not parts or any(
            part in {"", ".", ".."} for part in parts
        ):
            raise ValueError(
                f"training host {self.key!r} produced an unsafe root: {root!r}"
            )
        return root


def _split_users(value: str, fallback: tuple[str, ...]) -> tuple[str, ...]:
    candidates = re.split(r"[,\s]+", value.strip()) if value.strip() else fallback
    users: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        user = cluster.validate_cluster_username(candidate)
        if user not in users:
            users.append(user)
    return tuple(users)


def _builtin_hosts() -> tuple[TrainingHostProfile, ...]:
    killarney_users = cluster.configured_cluster_usernames()
    borabora_users = _split_users(
        os.environ.get("DFC_BORABORA_USERS", ""),
        (os.environ.get("DFC_BORABORA_USER", "james"),),
    )
    borabora_openpi = os.environ.get(
        "DFC_BORABORA_OPENPI_ROOT", "/home/james/openpi-src"
    ).rstrip("/")
    return (
        TrainingHostProfile(
            key="killarney",
            label="Killarney",
            ssh_host=os.environ.get(
                "DFC_CLUSTER_HOST", cluster.DEFAULT_CLUSTER_HOST
            ),
            users=killarney_users,
            executor="slurm",
            remote_root=os.environ.get(
                "DFC_CLUSTER_TRAIN_ROOT",
                "/scratch/{user}/dfc-policy-learning/jobs",
            ),
            gpu_types=("l40s", "h100"),
            gpu_labels=(("l40s", "L40S"), ("h100", "H100")),
            default_gpu_type=os.environ.get("DFC_CLUSTER_GPU_TYPE", "l40s"),
            walltimes=(
                "03:00:00",
                "12:00:00",
                "1-00:00:00",
                "3-00:00:00",
                "7-00:00:00",
            ),
            walltime_labels=(
                ("03:00:00", "3 hours"),
                ("12:00:00", "12 hours"),
                ("1-00:00:00", "1 day"),
                ("3-00:00:00", "3 days"),
                ("7-00:00:00", "7 days"),
            ),
            default_walltime=os.environ.get(
                "DFC_CLUSTER_WALLTIME", "1-00:00:00"
            ),
            slurm_account=os.environ.get(
                "DFC_CLUSTER_SLURM_ACCOUNT", "aip-florian7"
            ),
            openpi_sif=os.environ.get(
                "DFC_CLUSTER_OPENPI_SIF",
                "/project/6101811/jross02/ACME/containers/sif/"
                "jamesrosstwo_openpi_acme-devel.sif",
            ),
        ),
        TrainingHostProfile(
            key="borabora",
            label="Borabora",
            ssh_host=os.environ.get("DFC_BORABORA_HOST", "borabora"),
            users=borabora_users,
            executor="direct",
            remote_root=os.environ.get(
                "DFC_BORABORA_TRAIN_ROOT",
                "/home/{user}/dfc-policy-learning/jobs",
            ),
            gpu_types=("rtx_pro_6000_blackwell",),
            gpu_labels=(("rtx_pro_6000_blackwell", "RTX PRO 6000 Blackwell"),),
            default_gpu_type="rtx_pro_6000_blackwell",
            walltimes=("unlimited",),
            walltime_labels=(("unlimited", "Until complete"),),
            default_walltime="unlimited",
            openpi_root=borabora_openpi,
            python_executable=os.environ.get(
                "DFC_BORABORA_PYTHON",
                f"{borabora_openpi}/.venv/bin/python",
            ),
            agent_python=os.environ.get(
                "DFC_BORABORA_AGENT_PYTHON", "/usr/bin/python3"
            ),
        ),
    )


def _profile_from_mapping(value: object) -> TrainingHostProfile:
    if not isinstance(value, dict):
        raise ValueError("each custom training host must be a JSON object")
    gpu_types = tuple(str(item) for item in value.get("gpu_types", ()))
    walltimes = tuple(str(item) for item in value.get("walltimes", ("unlimited",)))
    gpu_labels_value = value.get("gpu_labels") or {}
    walltime_labels_value = value.get("walltime_labels") or {}
    return TrainingHostProfile(
        key=str(value["key"]),
        label=str(value.get("label") or value["key"]),
        ssh_host=str(value["ssh_host"]),
        users=tuple(str(item) for item in value.get("users", ())),
        executor=str(value["executor"]),
        remote_root=str(value["remote_root"]),
        gpu_types=gpu_types,
        gpu_labels=tuple(
            (key, str(dict(gpu_labels_value).get(key) or key))
            for key in gpu_types
        ),
        default_gpu_type=str(value.get("default_gpu_type") or gpu_types[0]),
        walltimes=walltimes,
        walltime_labels=tuple(
            (key, str(dict(walltime_labels_value).get(key) or key))
            for key in walltimes
        ),
        default_walltime=str(value.get("default_walltime") or walltimes[0]),
        openpi_root=str(value.get("openpi_root") or ""),
        python_executable=str(value.get("python_executable") or ""),
        agent_python=str(value.get("agent_python") or "/usr/bin/python3"),
        slurm_account=str(value.get("slurm_account") or ""),
        openpi_sif=str(value.get("openpi_sif") or ""),
    )


def configured_training_hosts() -> tuple[TrainingHostProfile, ...]:
    """Return built-ins plus optional profiles from ``DFC_TRAIN_HOSTS_FILE``.

    The JSON file is intentionally data-only.  New SSH/Slurm or direct GPU
    machines can therefore be added without introducing executable dashboard
    configuration or another host-specific branch.
    """
    hosts = list(_builtin_hosts())
    path_value = os.environ.get("DFC_TRAIN_HOSTS_FILE", "").strip()
    if path_value:
        payload = json.loads(Path(path_value).expanduser().read_text(encoding="utf-8"))
        values = payload.get("hosts") if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            raise ValueError("DFC_TRAIN_HOSTS_FILE must contain a host list")
        for value in values:
            profile = _profile_from_mapping(value)
            hosts = [host for host in hosts if host.key != profile.key]
            hosts.append(profile)
    return tuple(hosts)


def training_host(key: str | None = None) -> TrainingHostProfile:
    selected = str(
        key or os.environ.get("DFC_TRAIN_HOST", "killarney")
    ).strip().lower()
    for host in configured_training_hosts():
        if host.key == selected:
            return host
    choices = ", ".join(host.key for host in configured_training_hosts())
    raise ValueError(f"unknown training host {selected!r}; choose one of: {choices}")
