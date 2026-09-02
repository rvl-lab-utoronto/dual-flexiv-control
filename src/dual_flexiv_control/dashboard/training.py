"""Configure, launch, and track dataset-scoped OpenPI learning jobs."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
import datetime as dt
from functools import lru_cache
import hashlib
import json
import os
import re
import signal
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

from dual_flexiv_control.dashboard import cluster as _cluster
from dual_flexiv_control.policy_artifact import PolicyArtifactFile
from dual_flexiv_control.policy_artifact import PolicyArtifactMetadata
from dual_flexiv_control.policy_artifact import PolicyArtifactSource
from dual_flexiv_control.policy_artifact import PolicyDatasetSpec
from dual_flexiv_control.policy_artifact import PolicyInputSpec
from dual_flexiv_control.policy_artifact import PolicyModelSpec
from dual_flexiv_control.policy_artifact import POLICY_OUTPUT_SPACES
from dual_flexiv_control.policy_artifact import canonical_dfc_policy_contract
from dual_flexiv_control.policy_artifact import policy_output_space


POLICY_TYPE = "pi05"
POLICY_LABEL = "π0.5/OpenPI"
DEFAULT_BASE_POLICY = "pi05_base"
DEFAULT_OUTPUT_SPACE = "qpos"
DEFAULT_FINETUNE_MODE = "lora"
DEFAULT_WANDB_ENABLED = True
FINETUNE_MODE_LABELS = {
    "lora": "LoRA",
    "full": "Full Rank",
}
OUTPUT_SPACE_LABELS = {
    key: spec.label for key, spec in POLICY_OUTPUT_SPACES.items()
}
TRAINING_CAMERAS = ("static_left", "wrist_left", "wrist_right")
DEFAULT_MASKED_CAMERAS: tuple[str, ...] = ()
PROPRIO_ARMS = ("left", "right")
DEFAULT_MASKED_PROPRIO: tuple[str, ...] = ()
POLICY_SERVER_READY_TIMEOUT_S = 180.0
_REPO_ROOT = Path(__file__).resolve().parents[3]
_TRAIN_SCRIPT = _REPO_ROOT / "deploy" / "openpi_dfc" / "train_dfc_policy.py"
_JOB_RUNNER = Path(__file__).with_name("training_runner.py")
_LOCK = threading.Lock()
_ACTIVE_STATES = {"queued", "running"}
DEFAULT_TRAIN_BACKEND = "cluster"
DEFAULT_CLUSTER_ACCOUNT = "aip-florian7"
DEFAULT_CLUSTER_GPU_TYPE = "l40s"
CLUSTER_GPU_TYPES = ("l40s", "h100")
DEFAULT_CLUSTER_WALLTIME = "1-00:00:00"
CLUSTER_WALLTIME_LABELS = {
    "03:00:00": "3 hours",
    "12:00:00": "12 hours",
    "1-00:00:00": "1 day",
    "3-00:00:00": "3 days",
    "7-00:00:00": "7 days",
}
CLUSTER_WALLTIMES = tuple(CLUSTER_WALLTIME_LABELS)
_SLURM_WALLTIME_RE = re.compile(
    r"(?:[0-9]+-)?[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]"
)
DEFAULT_CLUSTER_OPENPI_SIF = (
    "/project/6101811/jross02/ACME/containers/sif/"
    "jamesrosstwo_openpi_acme-devel.sif"
)
_WANDB_LOG_SCAN_BYTES = 256 * 1024
_WANDB_RUN_URL = re.compile(
    rb"https://wandb\.ai/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/runs/[A-Za-z0-9_-]+"
)
_PROGRESS_LOG_SCAN_BYTES = 512 * 1024
_OPENPI_PROGRESS = re.compile(
    rb"Progress on:\s*"
    rb"(?P<current>-|[0-9]+(?:\.[0-9]+)?)(?P<current_unit>[kKmMgG]?)"
    rb"(?:it)?/"
    rb"(?P<total>[0-9]+(?:\.[0-9]+)?)(?P<total_unit>[kKmMgG]?)"
    rb"(?:it)?"
)
_OPENPI_CHECKPOINT_STEP = re.compile(rb"Saving checkpoint at step\s+([0-9]+)")
_OPENPI_REMAINING = re.compile(
    rb"\bremaining:(?P<remaining>\?|[0-9]+(?::[0-9]{2}){1,2})"
)
_RSYNC_PROGRESS = re.compile(
    rb"(?P<bytes>[0-9][0-9,]*)\s+(?P<percent>[0-9]{1,3})%\s+"
    rb"(?P<rate>\S+)\s+(?P<elapsed>[0-9]+:[0-9]{2}:[0-9]{2})"
)


@dataclass(frozen=True)
class BasePolicy:
    """One model/checkpoint preset supported by the DFC OpenPI adapter."""

    key: str
    label: str
    model_type: str
    checkpoint: str


BASE_POLICIES = (
    BasePolicy(
        key="pi05_base",
        label="OpenPI π0.5 Base",
        model_type="pi05",
        checkpoint="gs://openpi-assets/checkpoints/pi05_base",
    ),
    BasePolicy(
        key="pi0_base",
        label="OpenPI π0 Base",
        model_type="pi0",
        checkpoint="gs://openpi-assets/checkpoints/pi0_base",
    ),
)


@dataclass(frozen=True)
class PolicyTrainingConfig:
    """User-selectable settings for one policy-learning job."""

    base_policy: str = DEFAULT_BASE_POLICY
    output_space: str = DEFAULT_OUTPUT_SPACE
    base_checkpoint: str = ""
    num_train_steps: int = 20_000
    batch_size: int = 8
    finetune_mode: str = DEFAULT_FINETUNE_MODE
    gpu_devices: int = 1
    gpu_type: str = DEFAULT_CLUSTER_GPU_TYPE
    walltime: str = DEFAULT_CLUSTER_WALLTIME
    masked_cameras: tuple[str, ...] = DEFAULT_MASKED_CAMERAS
    masked_proprio: tuple[str, ...] = DEFAULT_MASKED_PROPRIO
    freeze_paligemma_backbone: bool = False
    job_name: str = ""
    wandb_enabled: bool = DEFAULT_WANDB_ENABLED


@dataclass(frozen=True)
class PolicyTrainingJob:
    """Persistent, UI-safe snapshot of one policy-training process."""

    job_id: str
    repo_id: str
    policy_type: str
    policy_label: str
    pid: int
    output_dir: str
    log_path: str
    command: tuple[str, ...]
    config: PolicyTrainingConfig
    returncode: int | None
    state: str
    started_at: str
    finished_at: str | None = None
    record_path: str = ""
    detail: str = ""
    backend: str = "local"
    cluster_target: str = ""
    cluster_job_id: str = ""
    remote_output_dir: str = ""
    remote_log_path: str = ""
    log_synced_at: str = ""
    dataset_num_episodes: int = 0
    dataset_duration_s: float = 0.0

    @property
    def running(self) -> bool:
        return self.state in _ACTIVE_STATES


@dataclass(frozen=True)
class TrainingProgress:
    """Latest step observed in an OpenPI training log."""

    current_step: int
    total_steps: int
    approximate: bool = False
    remaining_seconds: int | None = None


@dataclass(frozen=True)
class ArtifactTransferProgress:
    """One overall rsync progress update for a cluster artifact pull."""

    transferred_bytes: int
    fraction: float
    rate: str
    elapsed: str


@dataclass(frozen=True)
class PulledPolicy:
    """Persistent locally available checkpoint, independent of job history."""

    policy_id: str
    source_job_id: str
    repo_id: str
    policy_type: str
    policy_label: str
    checkpoint: str
    norm_stats: str
    config: PolicyTrainingConfig
    pulled_at: str
    source_backend: str = "local"
    record_path: str = ""
    metadata: PolicyArtifactMetadata | None = None


@dataclass
class _TrackedJob:
    job: PolicyTrainingJob
    process: subprocess.Popen


# Local jobs are keyed by their unique run id so multiple runs may train from
# the same source dataset concurrently.
_JOBS: dict[str, _TrackedJob] = {}


@dataclass(frozen=True)
class LocalPolicyServer:
    """UI-safe snapshot of one locally running trained-policy server."""

    job_id: str
    pid: int
    port: int
    checkpoint: str
    norm_stats: str
    log_path: str
    started_at: str
    returncode: int | None = None

    @property
    def running(self) -> bool:
        return self.returncode is None


@dataclass
class _TrackedServer:
    server: LocalPolicyServer
    process: subprocess.Popen | _RecoveredServerProcess


class _RecoveredServerProcess:
    """Minimal Popen-compatible handle for a verified detached server PID."""

    def __init__(self, server: LocalPolicyServer) -> None:
        self.pid = server.pid
        self._server = server
        self._sent_signal: int | None = None

    def poll(self) -> int | None:
        if _server_process_matches(self._server):
            return None
        return -self._sent_signal if self._sent_signal is not None else -1

    def terminate(self) -> None:
        if not _server_process_matches(self._server):
            return
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        self._sent_signal = signal.SIGTERM

    def kill(self) -> None:
        if not _server_process_matches(self._server):
            return
        try:
            os.kill(self.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        self._sent_signal = signal.SIGKILL

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            returncode = self.poll()
            if returncode is not None:
                return returncode
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(
                    str(self._server.pid), timeout
                )
            time.sleep(0.05)


@lru_cache(maxsize=512)
def _wandb_run_url_from_log(
    log_path: str, size: int, mtime_ns: int
) -> str:
    """Extract an exact W&B run URL from the stable edges of one log file."""
    del mtime_ns  # Included in the cache key so growing/updated logs are rescanned.
    path = Path(log_path)
    try:
        with path.open("rb") as handle:
            chunks = [handle.read(_WANDB_LOG_SCAN_BYTES)]
            if size > _WANDB_LOG_SCAN_BYTES:
                handle.seek(max(_WANDB_LOG_SCAN_BYTES, size - _WANDB_LOG_SCAN_BYTES))
                chunks.append(handle.read(_WANDB_LOG_SCAN_BYTES))
    except OSError:
        return ""
    match = _WANDB_RUN_URL.search(b"\n".join(chunks))
    return match.group(0).decode("ascii") if match is not None else ""


def wandb_run_url(job: PolicyTrainingJob) -> str:
    """Return this job's logged W&B run URL, or ``""`` when unavailable.

    W&B emits the authoritative entity/project/run URL into the training log.
    Reading the head and tail covers both its startup and completion messages
    without loading a large active log on every five-second dashboard refresh.
    """
    if not job.config.wandb_enabled or not job.log_path:
        return ""
    try:
        stat = Path(job.log_path).stat()
    except OSError:
        return ""
    return _wandb_run_url_from_log(job.log_path, stat.st_size, stat.st_mtime_ns)


def _scaled_progress_value(value: bytes, unit: bytes) -> int:
    if value == b"-":
        return 0
    multiplier = {
        b"": 1,
        b"k": 1_000,
        b"m": 1_000_000,
        b"g": 1_000_000_000,
    }[unit.lower()]
    return round(float(value) * multiplier)


def _progress_remaining_seconds(line: bytes) -> int | None:
    match = _OPENPI_REMAINING.search(line)
    if match is None or match.group("remaining") == b"?":
        return None
    parts = [int(part) for part in match.group("remaining").split(b":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


@lru_cache(maxsize=512)
def _training_progress_from_log(
    log_path: str, size: int, mtime_ns: int
) -> tuple[int, int, bool, int | None] | None:
    """Read the newest OpenPI step from a bounded tail of one log file."""
    del mtime_ns  # Invalidate the cache whenever an in-place log sync changes.
    try:
        with Path(log_path).open("rb") as handle:
            handle.seek(max(0, size - _PROGRESS_LOG_SCAN_BYTES))
            tail = handle.read(_PROGRESS_LOG_SCAN_BYTES)
    except OSError:
        return None

    matches = list(_OPENPI_PROGRESS.finditer(tail))
    if matches:
        match = matches[-1]
        current_unit = match.group("current_unit")
        line_end = tail.find(b"\n", match.end())
        line = tail[match.start() : line_end if line_end >= 0 else len(tail)]
        return (
            _scaled_progress_value(match.group("current"), current_unit),
            _scaled_progress_value(
                match.group("total"), match.group("total_unit")
            ),
            bool(current_unit),
            _progress_remaining_seconds(line),
        )

    checkpoints = list(_OPENPI_CHECKPOINT_STEP.finditer(tail))
    if checkpoints:
        return int(checkpoints[-1].group(1)), 0, False, None
    return None


def training_progress(job: PolicyTrainingJob) -> TrainingProgress | None:
    """Return the newest locally mirrored step for a policy-learning job."""
    configured_total = max(1, int(job.config.num_train_steps))
    if job.state == "succeeded" and job.returncode in (None, 0):
        return TrainingProgress(configured_total, configured_total)
    try:
        stat = Path(job.log_path).stat()
    except OSError:
        return None
    parsed = _training_progress_from_log(
        job.log_path, stat.st_size, stat.st_mtime_ns
    )
    if parsed is None:
        return None
    current_step, logged_total, approximate, remaining_seconds = parsed
    total_steps = logged_total or configured_total
    total_steps = max(total_steps, current_step, 1)
    return TrainingProgress(
        current_step=min(max(current_step, 0), total_steps),
        total_steps=total_steps,
        approximate=approximate,
        remaining_seconds=remaining_seconds,
    )


_SERVER_LOCK = threading.Lock()
_SERVERS: dict[str, _TrackedServer] = {}


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _output_root() -> Path:
    return Path(
        os.environ.get("DFC_TRAIN_OUTPUT_ROOT", str(_REPO_ROOT / "outputs" / "train"))
    ).expanduser()


def _history_root(base: Path | None = None) -> Path:
    root = (base or _output_root()) / "history"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _policies_root(base: Path | None = None) -> Path:
    root = (base or _output_root()) / "policies"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _record_path(log_path: Path, job_id: str) -> Path:
    return _history_root(log_path.parent) / f"{job_id}.json"


def _policy_record_path(policy_id: str) -> Path:
    return _policies_root() / f"{_safe_name(policy_id)}.json"


def _policy_servers_root(base: Path | None = None) -> Path:
    root = _policies_root(base) / "servers"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _server_record_path(policy_id: str) -> Path:
    return _policy_servers_root() / f"{_safe_name(policy_id)}.json"


def _config_from_mapping(value: object) -> PolicyTrainingConfig:
    payload = dict(value) if isinstance(value, dict) else {}
    payload = {
        key: item
        for key, item in payload.items()
        if key in PolicyTrainingConfig.__dataclass_fields__
    }
    payload["masked_cameras"] = tuple(payload.get("masked_cameras") or ())
    payload["masked_proprio"] = tuple(payload.get("masked_proprio") or ())
    return PolicyTrainingConfig(**payload)


def _sha256(path: Path) -> str:
    try:
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest()
    except OSError:
        return ""


def _normalization_metadata(path: Path | None) -> tuple[Path | None, dict]:
    if path is None or not path.name:
        return None, {}
    metadata_path = path.with_suffix(".metadata.json")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return None, {}
    return (metadata_path, payload) if isinstance(payload, dict) else (None, {})


def _policy_inputs(config: PolicyTrainingConfig) -> PolicyInputSpec:
    enabled = tuple(
        camera for camera in TRAINING_CAMERAS
        if camera not in config.masked_cameras
    )
    camera_sources = {
        "base_0_rgb": "static_left",
        "left_wrist_0_rgb": "wrist_left",
        "right_wrist_0_rgb": "wrist_right",
    }
    return PolicyInputSpec(
        camera_keys=enabled,
        masked_cameras=tuple(config.masked_cameras),
        masked_proprio=tuple(config.masked_proprio),
        camera_mapping={
            slot: (
                f"observation.images.{camera}"
                if camera in enabled else None
            )
            for slot, camera in camera_sources.items()
        },
    )


def _policy_artifact_metadata(
    *,
    artifact_id: str,
    source_job_id: str,
    source_backend: str,
    repo_id: str,
    policy_type: str,
    policy_label: str,
    config: PolicyTrainingConfig,
    registered_at: str,
    checkpoint: str = "",
    norm_stats: str = "",
    dataset_num_episodes: int = 0,
    dataset_duration_s: float = 0.0,
    previous: PolicyArtifactMetadata | None = None,
) -> PolicyArtifactMetadata:
    norm_path = Path(norm_stats).expanduser() if norm_stats else None
    norm_metadata_path, norm_metadata = _normalization_metadata(norm_path)
    action_horizon = int(
        norm_metadata.get("action_horizon")
        or (
            previous.policy_contract.action_horizon
            if previous is not None else 50
        )
    )
    try:
        default_checkpoint = base_policy(config.base_policy).checkpoint
    except ValueError:
        default_checkpoint = ""
    checkpoint_path = Path(checkpoint).expanduser() if checkpoint else None
    checkpoint_step = (
        int(checkpoint_path.name)
        if checkpoint_path is not None and checkpoint_path.name.isdigit()
        else None
    )
    old_dataset = previous.dataset if previous is not None else None
    fingerprint = str(norm_metadata.get("parquet_sha256") or "")
    training_config = asdict(config)
    training_config["masked_cameras"] = list(config.masked_cameras)
    training_config["masked_proprio"] = list(config.masked_proprio)
    return PolicyArtifactMetadata(
        artifact_id=artifact_id,
        artifact_state="available" if checkpoint and norm_stats else "planned",
        registered_at=registered_at,
        source=PolicyArtifactSource(
            job_id=source_job_id,
            backend=source_backend,
        ),
        model=PolicyModelSpec(
            family="openpi",
            model_type=policy_type,
            label=policy_label,
            base_policy=config.base_policy,
            base_checkpoint=config.base_checkpoint or default_checkpoint,
            finetune_mode=config.finetune_mode,
            freeze_paligemma_backbone=config.freeze_paligemma_backbone,
        ),
        dataset=PolicyDatasetSpec(
            repo_id=repo_id,
            fingerprint=fingerprint or (old_dataset.fingerprint if old_dataset else ""),
            num_episodes=(
                int(dataset_num_episodes)
                or int(norm_metadata.get("episodes") or 0)
                or (old_dataset.num_episodes if old_dataset else 0)
            ),
            num_frames=(
                int(norm_metadata.get("frames") or 0)
                or (old_dataset.num_frames if old_dataset else 0)
            ),
            duration_s=(
                float(dataset_duration_s)
                or (old_dataset.duration_s if old_dataset else 0.0)
            ),
        ),
        inputs=_policy_inputs(config),
        policy_contract=canonical_dfc_policy_contract(
            output_space=config.output_space,
            action_horizon=action_horizon
        ),
        checkpoint=PolicyArtifactFile(
            path=str(checkpoint_path) if checkpoint_path is not None else "",
            format="orbax",
            step=checkpoint_step,
        ),
        normalization=PolicyArtifactFile(
            path=str(norm_path) if norm_path is not None else "",
            format="openpi_norm_stats",
            metadata_path=(
                str(norm_metadata_path) if norm_metadata_path is not None else ""
            ),
            sha256=_sha256(norm_path) if norm_path is not None else "",
        ),
        training_config=training_config,
    )


def _metadata_for_policy(policy: PulledPolicy) -> PolicyArtifactMetadata:
    return _policy_artifact_metadata(
        artifact_id=policy.policy_id,
        source_job_id=policy.source_job_id,
        source_backend=policy.source_backend,
        repo_id=policy.repo_id,
        policy_type=policy.policy_type,
        policy_label=policy.policy_label,
        config=policy.config,
        registered_at=policy.pulled_at,
        checkpoint=policy.checkpoint,
        norm_stats=policy.norm_stats,
        previous=policy.metadata,
    )


def _job_payload(job: PolicyTrainingJob) -> dict[str, object]:
    payload = asdict(job)
    payload["command"] = list(job.command)
    payload["config"] = asdict(job.config)
    payload["policy_artifact"] = _policy_artifact_metadata(
        artifact_id=job.job_id,
        source_job_id=job.job_id,
        source_backend=job.backend,
        repo_id=job.repo_id,
        policy_type=job.policy_type,
        policy_label=job.policy_label,
        config=job.config,
        registered_at=job.started_at,
        dataset_num_episodes=job.dataset_num_episodes,
        dataset_duration_s=job.dataset_duration_s,
    ).to_dict()
    payload["version"] = 5
    return payload


def _write_job(job: PolicyTrainingJob) -> None:
    path = Path(job.record_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(_job_payload(job), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_policy(policy: PulledPolicy) -> None:
    path = Path(policy.record_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    metadata = _metadata_for_policy(policy)
    payload = {
        "version": 2,
        "artifact": metadata.to_dict(),
        # Read-only compatibility projections for pre-v2 consumers. The
        # canonical values live in ``artifact`` and these are regenerated on
        # every atomic write, so they cannot drift independently.
        "checkpoint": metadata.checkpoint.path,
        "norm_stats": metadata.normalization.path,
    }
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_server(server: LocalPolicyServer) -> None:
    path = _server_record_path(server.job_id)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    payload = asdict(server)
    payload["version"] = 1
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_server(policy_id: str) -> LocalPolicyServer | None:
    path = _server_record_path(policy_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        server = LocalPolicyServer(
            job_id=str(payload["job_id"]),
            pid=int(payload["pid"]),
            port=int(payload["port"]),
            checkpoint=str(payload["checkpoint"]),
            norm_stats=str(payload["norm_stats"]),
            log_path=str(payload["log_path"]),
            started_at=str(payload["started_at"]),
            returncode=(
                None
                if payload.get("returncode") is None
                else int(payload["returncode"])
            ),
        )
    except (KeyError, OSError, TypeError, ValueError):
        return None
    return server if server.job_id == policy_id else None


def _policy_from_payload(payload: dict[str, object], path: Path) -> PulledPolicy:
    artifact_payload = payload.get("artifact")
    if artifact_payload is not None:
        metadata = PolicyArtifactMetadata.from_dict(artifact_payload)
        config = _config_from_mapping(metadata.training_config)
        return PulledPolicy(
            policy_id=metadata.artifact_id or path.stem,
            source_job_id=metadata.source.job_id or metadata.artifact_id,
            repo_id=metadata.dataset.repo_id,
            policy_type=metadata.model.model_type or POLICY_TYPE,
            policy_label=metadata.model.label or POLICY_LABEL,
            checkpoint=metadata.checkpoint.path,
            norm_stats=metadata.normalization.path,
            config=config,
            pulled_at=metadata.registered_at,
            source_backend=metadata.source.backend,
            record_path=str(path),
            metadata=metadata,
        )

    config = _config_from_mapping(payload.get("config"))
    policy_id = str(payload.get("policy_id") or path.stem)
    policy = PulledPolicy(
        policy_id=policy_id,
        source_job_id=str(payload.get("source_job_id") or policy_id),
        repo_id=str(payload.get("repo_id") or "unknown"),
        policy_type=str(payload.get("policy_type") or POLICY_TYPE),
        policy_label=str(payload.get("policy_label") or POLICY_LABEL),
        checkpoint=str(payload.get("checkpoint") or ""),
        norm_stats=str(payload.get("norm_stats") or ""),
        config=config,
        pulled_at=str(payload.get("pulled_at") or ""),
        source_backend=str(payload.get("source_backend") or "local"),
        record_path=str(path),
    )
    return replace(policy, metadata=_metadata_for_policy(policy))


def _job_from_payload(payload: dict[str, object], path: Path) -> PolicyTrainingJob:
    artifact_payload = payload.get("policy_artifact")
    artifact = (
        PolicyArtifactMetadata.from_dict(artifact_payload)
        if artifact_payload is not None else None
    )
    config = _config_from_mapping(
        artifact.training_config if artifact is not None else payload.get("config")
    )
    return PolicyTrainingJob(
        job_id=str(payload.get("job_id") or path.stem),
        repo_id=(
            artifact.dataset.repo_id
            if artifact is not None else str(payload.get("repo_id") or "unknown")
        ),
        policy_type=(
            artifact.model.model_type
            if artifact is not None else str(payload.get("policy_type") or POLICY_TYPE)
        ),
        policy_label=(
            artifact.model.label
            if artifact is not None else str(payload.get("policy_label") or POLICY_LABEL)
        ),
        pid=int(payload.get("pid") or 0),
        output_dir=str(payload.get("output_dir") or ""),
        log_path=str(payload.get("log_path") or ""),
        command=tuple(str(item) for item in (payload.get("command") or ())),
        config=config,
        returncode=(
            None if payload.get("returncode") is None
            else int(payload["returncode"])
        ),
        state=str(payload.get("state") or "interrupted"),
        started_at=str(payload.get("started_at") or ""),
        finished_at=(
            str(payload["finished_at"]) if payload.get("finished_at") else None
        ),
        record_path=str(path),
        detail=str(payload.get("detail") or ""),
        backend=str(payload.get("backend") or "local"),
        cluster_target=str(payload.get("cluster_target") or ""),
        cluster_job_id=str(payload.get("cluster_job_id") or ""),
        remote_output_dir=str(payload.get("remote_output_dir") or ""),
        remote_log_path=str(payload.get("remote_log_path") or ""),
        log_synced_at=str(payload.get("log_synced_at") or ""),
        dataset_num_episodes=int(payload.get("dataset_num_episodes") or 0),
        dataset_duration_s=float(payload.get("dataset_duration_s") or 0),
    )


def _dataset_snapshot(dataset) -> tuple[int, float]:
    """Return episode count and duration using already-loaded dataset metadata."""
    try:
        num_episodes = max(0, int(getattr(dataset, "num_episodes", 0) or 0))
    except (TypeError, ValueError):
        num_episodes = 0
    try:
        num_frames = max(0, int(getattr(dataset, "num_frames", 0) or 0))
        fps = float(getattr(dataset, "fps", 0) or 0)
    except (TypeError, ValueError):
        num_frames = 0
        fps = 0
    duration_s = num_frames / fps if fps > 0 else 0.0
    return num_episodes, duration_s


def _recover_dataset_snapshot(job: PolicyTrainingJob) -> PolicyTrainingJob:
    """Backfill old job records from their small launch/dataset metadata files."""
    if job.dataset_num_episodes > 0 or not job.output_dir:
        return job
    manifest_path = Path(job.output_dir) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return job
    if not isinstance(manifest, dict):
        return job

    try:
        num_episodes = max(0, int(manifest.get("dataset_num_episodes") or 0))
        duration_s = max(0.0, float(manifest.get("dataset_duration_s") or 0))
    except (TypeError, ValueError):
        num_episodes = 0
        duration_s = 0.0
    if num_episodes <= 0:
        dataset_value = str(manifest.get("local_dataset") or "")
        if not dataset_value:
            return job
        dataset_path = Path(dataset_value)
        try:
            info = json.loads(
                (dataset_path / "meta" / "info.json").read_text(encoding="utf-8")
            )
            num_episodes = max(0, int(info.get("total_episodes") or 0))
            num_frames = max(0, int(info.get("total_frames") or 0))
            fps = float(info.get("fps") or 0)
            duration_s = num_frames / fps if fps > 0 else 0.0
        except (OSError, TypeError, ValueError):
            return job
    return replace(
        job,
        dataset_num_episodes=num_episodes,
        dataset_duration_s=duration_s,
    )


def _recover_cluster_job_from_manifest(job: PolicyTrainingJob) -> PolicyTrainingJob:
    """Restore cluster fields omitted by a lossy legacy-log reconstruction.

    Cluster launches retain a sibling ``manifest.json`` and ``cluster_job.sh``
    even when the canonical history record is absent. The mirrored Slurm log
    also identifies the submitted job. Combine those durable artifacts instead
    of relabeling a cluster job as a local interrupted process.
    """
    if job.backend == "cluster" or not job.output_dir:
        return job
    manifest_path = Path(job.output_dir) / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return job
    if not isinstance(manifest, dict):
        return job
    if str(manifest.get("job_id") or "") != job.job_id:
        return job
    cluster_target = str(manifest.get("cluster_target") or "")
    remote_root = str(manifest.get("remote_job_root") or "").rstrip("/")
    if "@" not in cluster_target or not remote_root.startswith("/"):
        return job

    artifact_payload = manifest.get("policy_artifact")
    try:
        artifact = (
            PolicyArtifactMetadata.from_dict(artifact_payload)
            if artifact_payload is not None else None
        )
    except (TypeError, ValueError):
        artifact = None
    config_payload = dict(
        artifact.training_config
        if artifact is not None else (manifest.get("config") or {})
    )
    script_path = Path(job.output_dir) / "cluster_job.sh"
    try:
        script = script_path.read_text(encoding="utf-8")
    except OSError:
        script = ""
    gpu_match = re.search(
        r"^#SBATCH --gres=gpu:([^:\s]+):(\d+)\s*$", script, re.M
    )
    if gpu_match is not None:
        config_payload["gpu_type"] = gpu_match.group(1)
        config_payload["gpu_devices"] = int(gpu_match.group(2))
    walltime_match = re.search(r"^#SBATCH --time=(\S+)\s*$", script, re.M)
    if walltime_match is not None:
        config_payload["walltime"] = walltime_match.group(1)
    try:
        config = _config_from_mapping(config_payload)
    except (TypeError, ValueError):
        return job

    try:
        with Path(job.log_path).open("rb") as log_file:
            log_head = log_file.read(256 * 1024).decode(errors="replace")
    except OSError:
        log_head = ""
    slurm_match = re.search(
        r"(?:DFC policy-learning job|Submitted to Slurm as job)\s+(\d+)",
        log_head,
    )
    cluster_job_id = slurm_match.group(1) if slurm_match is not None else ""
    command = tuple(str(item) for item in (manifest.get("command") or ()))
    return replace(
        job,
        repo_id=(
            artifact.dataset.repo_id
            if artifact is not None else str(manifest.get("dataset") or job.repo_id)
        ),
        command=command,
        config=config,
        state="unknown" if cluster_job_id else job.state,
        detail=(
            f"Recovered cluster job {cluster_job_id}; its Slurm status has not "
            "been verified."
            if cluster_job_id
            else "Recovered queued cluster job from its launch manifest."
        ),
        backend="cluster",
        cluster_target=cluster_target,
        cluster_job_id=cluster_job_id,
        remote_output_dir=f"{remote_root}/output",
        remote_log_path=f"{remote_root}/train.log",
        log_synced_at="",
    )


def _normalize_unverified_recovered_cluster_job(
    job: PolicyTrainingJob,
) -> PolicyTrainingJob:
    """Do not present artifact-only recovery as proof that a job is active."""
    if not (
        job.backend == "cluster"
        and job.cluster_job_id
        and job.state in {*_ACTIVE_STATES, "interrupted"}
        and job.detail.startswith("Recovered cluster job ")
    ):
        return job
    return replace(
        job,
        state="unknown",
        returncode=None,
        detail=(
            f"Recovered cluster job {job.cluster_job_id}; its Slurm status has not "
            "been verified."
        ),
    )


def _cluster_status_is_unverified(job: PolicyTrainingJob) -> bool:
    return bool(
        job.backend == "cluster"
        and job.cluster_job_id
        and job.state == "unknown"
        and job.returncode is None
        and job.detail.startswith("Recovered cluster job ")
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-") or "dataset"


def job_name_suffix(value: object) -> str:
    """Return the filesystem-safe experiment suffix, or empty for no name."""
    name = str(value).strip()
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-")


def base_policy(key: str) -> BasePolicy:
    """Resolve one public base-policy key or raise a UI-friendly error."""
    for policy in BASE_POLICIES:
        if policy.key == key:
            return policy
    choices = ", ".join(policy.key for policy in BASE_POLICIES)
    raise ValueError(f"unknown base policy {key!r}; choose one of: {choices}")


def _positive_env_int(name: str, fallback: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return fallback
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _normalize_gpu_type(value: object) -> str:
    gpu_type = str(value).strip().lower()
    if gpu_type not in CLUSTER_GPU_TYPES:
        choices = ", ".join(CLUSTER_GPU_TYPES)
        raise ValueError(
            f"unknown GPU partition {value!r}; choose one of: {choices}"
        )
    return gpu_type


def normalize_walltime(value: object) -> str:
    """Return one supported Killarney GPU-partition walltime ceiling."""
    walltime = str(value).strip()
    if walltime == "24:00:00":
        walltime = "1-00:00:00"
    if walltime not in CLUSTER_WALLTIMES:
        choices = ", ".join(CLUSTER_WALLTIMES)
        raise ValueError(f"walltime must be one of: {choices}")
    return walltime


def default_config(base_policy_key: str = DEFAULT_BASE_POLICY) -> PolicyTrainingConfig:
    """Dashboard defaults, retaining the existing environment overrides."""
    policy = base_policy(base_policy_key)
    checkpoint = policy.checkpoint
    if policy.key == DEFAULT_BASE_POLICY:
        checkpoint = os.environ.get("DFC_OPENPI_BASE_CHECKPOINT", checkpoint)
    return PolicyTrainingConfig(
        base_policy=policy.key,
        output_space=os.environ.get(
            "DFC_OPENPI_OUTPUT_SPACE", DEFAULT_OUTPUT_SPACE
        ),
        base_checkpoint=checkpoint,
        num_train_steps=_positive_env_int("DFC_OPENPI_TRAIN_STEPS", 20_000),
        batch_size=_positive_env_int("DFC_OPENPI_BATCH_SIZE", 8),
        finetune_mode=os.environ.get(
            "DFC_OPENPI_FINETUNE_MODE", DEFAULT_FINETUNE_MODE
        ),
        gpu_devices=_positive_env_int("DFC_OPENPI_GPU_DEVICES", 1),
        gpu_type=_normalize_gpu_type(
            os.environ.get("DFC_CLUSTER_GPU_TYPE", DEFAULT_CLUSTER_GPU_TYPE)
        ),
        walltime=normalize_walltime(
            os.environ.get("DFC_CLUSTER_WALLTIME", DEFAULT_CLUSTER_WALLTIME)
        ),
    )


def _validated_config(config: PolicyTrainingConfig) -> tuple[PolicyTrainingConfig, BasePolicy]:
    policy = base_policy(config.base_policy)
    output_space = policy_output_space(config.output_space).key
    try:
        num_train_steps = int(config.num_train_steps)
        batch_size = int(config.batch_size)
        gpu_devices = int(config.gpu_devices)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "training steps, batch size, and GPU request must be integers"
        ) from exc
    if num_train_steps < 1:
        raise ValueError("training steps must be positive")
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    if gpu_devices < 1:
        raise ValueError("GPU request must be positive")
    if batch_size % gpu_devices:
        raise ValueError("batch size must be divisible by the GPU request")
    gpu_type = _normalize_gpu_type(config.gpu_type)
    walltime = normalize_walltime(config.walltime)
    finetune_mode = str(config.finetune_mode).strip().lower()
    if finetune_mode not in FINETUNE_MODE_LABELS:
        choices = ", ".join(FINETUNE_MODE_LABELS)
        raise ValueError(
            f"unknown fine-tuning mode {config.finetune_mode!r}; choose one of: {choices}"
        )
    requested_masks = {str(camera).strip() for camera in config.masked_cameras}
    invalid_masks = sorted(requested_masks - set(TRAINING_CAMERAS))
    if invalid_masks:
        raise ValueError(f"unknown training camera mask(s): {', '.join(invalid_masks)}")
    masked_cameras = tuple(
        camera for camera in TRAINING_CAMERAS if camera in requested_masks
    )
    requested_proprio_masks = {
        str(arm).strip() for arm in config.masked_proprio
    }
    invalid_proprio_masks = sorted(
        requested_proprio_masks - set(PROPRIO_ARMS)
    )
    if invalid_proprio_masks:
        raise ValueError(
            "unknown proprioception mask(s): "
            f"{', '.join(invalid_proprio_masks)}"
        )
    masked_proprio = tuple(
        arm for arm in PROPRIO_ARMS if arm in requested_proprio_masks
    )
    if len(masked_cameras) == len(TRAINING_CAMERAS):
        raise ValueError("at least one training camera must remain unmasked")
    job_name = job_name_suffix(config.job_name)
    if not job_name:
        raise ValueError("job name is required")
    checkpoint = str(config.base_checkpoint).strip() or policy.checkpoint
    return (
        replace(
            config,
            base_checkpoint=checkpoint,
            output_space=output_space,
            num_train_steps=num_train_steps,
            batch_size=batch_size,
            finetune_mode=finetune_mode,
            gpu_devices=gpu_devices,
            gpu_type=gpu_type,
            walltime=walltime,
            masked_cameras=masked_cameras,
            masked_proprio=masked_proprio,
            job_name=job_name,
        ),
        policy,
    )


def _job_paths(
    repo_id: str,
    policy: BasePolicy,
    job_name: str,
    finetune_mode: str = DEFAULT_FINETUNE_MODE,
) -> tuple[Path, Path]:
    root = _output_root()
    root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    stem = (
        f"{stamp}_{_safe_name(repo_id)}_{policy.model_type}_openpi_"
        f"{_safe_name(finetune_mode)}"
    )
    suffix = job_name_suffix(job_name)
    if not suffix:
        raise ValueError("job name is required")
    stem += f"_{suffix}"
    return root / stem, root / f"{stem}.log"


def _openpi_root() -> Path:
    return Path(os.environ.get("DFC_OPENPI_ROOT", "/home/flexiv/openpi")).expanduser()


def _dataset_home(dataset_root: Path, repo_id: str) -> Path:
    parts = tuple(part for part in repo_id.split("/") if part)
    if not parts:
        raise ValueError("dataset repo id cannot be empty")
    home = dataset_root
    for _part in parts:
        home = home.parent
    if home.joinpath(*parts).resolve() != dataset_root:
        raise ValueError(
            f"dataset path {dataset_root} does not end with repo id {repo_id!r}"
        )
    return home


def _validate_dataset(
    dataset_root: Path,
    repo_id: str,
    output_space: str = DEFAULT_OUTPUT_SPACE,
) -> None:
    """Fail before detaching when a dataset cannot satisfy the DFC policy contract."""
    info_path = dataset_root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"dataset {repo_id!r} has unreadable metadata: {exc}") from exc

    features = info.get("features") or {}
    output = policy_output_space(output_space)
    contract = canonical_dfc_policy_contract(output_space=output.key)
    expected = {
        "observation.state": list(contract.state.shape),
        "action": list(contract.action.shape),
    }
    for key, shape in expected.items():
        actual = (features.get(key) or {}).get("shape")
        if actual != shape:
            raise ValueError(
                f"dataset {repo_id!r} has {key} shape {actual}; expected {shape}"
            )
    action_names = tuple((features.get("action") or {}).get("names") or ())
    if action_names and action_names != output.action_names:
        raise ValueError(
            f"dataset {repo_id!r} action names do not match the selected "
            f"{output.label} output space"
        )
    camera = features.get("observation.images.static_left") or {}
    if camera.get("dtype") not in {"image", "video"}:
        raise ValueError(
            f"dataset {repo_id!r} has no observation.images.static_left camera"
        )


def _process_matches(job: PolicyTrainingJob) -> bool:
    """Whether ``job.pid`` still belongs to its persistent runner process."""
    if job.pid < 1:
        return False
    try:
        command = Path(f"/proc/{job.pid}/cmdline").read_bytes()
    except OSError:
        return False
    return (
        str(_JOB_RUNNER).encode() in command
        and str(job.record_path).encode() in command
    )


def _refresh_tracked(tracked: _TrackedJob) -> PolicyTrainingJob:
    returncode = tracked.process.poll()
    if returncode is None:
        return tracked.job
    state = "succeeded" if returncode == 0 else "failed"
    if (
        tracked.job.returncode != returncode
        or tracked.job.state != state
        or tracked.job.finished_at is None
    ):
        tracked.job = replace(
            tracked.job,
            returncode=returncode,
            state=state,
            finished_at=tracked.job.finished_at or _now(),
        )
        _write_job(tracked.job)
    return tracked.job


def _rsync_from_cluster(
    manager: _cluster.ClusterSocketManager,
    source: str,
    destination: Path,
    *,
    timeout_s: float = 30,
    progress: Callable[[ArtifactTransferProgress], None] | None = None,
    exclude: tuple[str, ...] = (),
) -> None:
    """Mirror one absolute cluster file through the authenticated SSH socket."""
    normalized_source = source.rstrip("/")
    remote_parts = normalized_source.split("/")[1:]
    if not source.startswith("/") or not remote_parts or any(
        not re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in remote_parts
    ):
        raise ValueError(f"cluster source must be an absolute safe path: {source!r}")
    local_root = _output_root().resolve()
    destination = destination.expanduser().resolve()
    if not destination.is_relative_to(local_root):
        raise ValueError(
            f"cluster sync destination must be under {local_root}: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    transport = shlex.join(
        [
            manager.ssh_executable,
            "-S",
            str(manager.socket_path),
            "-o",
            "ControlMaster=auto",
            "-o",
            "BatchMode=yes",
        ]
    )
    command = [
        "rsync",
        "-a",
        "--partial",
    ]
    if progress is not None:
        command.extend(["--info=progress2", "--outbuf=L"])
    command.extend(f"--exclude={pattern}" for pattern in exclude)
    command.extend(
        [
            "-e",
            transport,
            f"{manager.target}:{source}",
            str(destination),
        ]
    )
    if progress is not None:
        _run_rsync_with_progress(command, timeout_s=timeout_s, progress=progress)
        return
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown rsync error"
        raise RuntimeError(f"cluster artifact sync failed: {detail}")


def _rsync_progress_from_line(line: bytes) -> ArtifactTransferProgress | None:
    match = _RSYNC_PROGRESS.search(line)
    if match is None:
        return None
    transferred_bytes = int(match.group("bytes").replace(b",", b""))
    percent = min(100, max(0, int(match.group("percent"))))
    return ArtifactTransferProgress(
        transferred_bytes=transferred_bytes,
        fraction=percent / 100,
        rate=match.group("rate").decode(errors="replace"),
        elapsed=match.group("elapsed").decode("ascii"),
    )


def _run_rsync_with_progress(
    command: list[str],
    *,
    timeout_s: float,
    progress: Callable[[ArtifactTransferProgress], None],
) -> None:
    """Run rsync and stream its carriage-return-delimited overall progress."""
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if process.stdout is None:
        process.kill()
        raise RuntimeError("cluster artifact sync could not capture rsync output")

    timed_out = threading.Event()

    def terminate_on_timeout() -> None:
        if process.poll() is None:
            timed_out.set()
            process.kill()

    timer = threading.Timer(timeout_s, terminate_on_timeout)
    timer.daemon = True
    timer.start()
    buffer = b""
    output_tail = b""
    try:
        while True:
            chunk = os.read(process.stdout.fileno(), 64 * 1024)
            if not chunk:
                break
            output_tail = (output_tail + chunk)[-256 * 1024 :]
            parts = re.split(rb"[\r\n]", buffer + chunk)
            buffer = parts.pop()
            for line in parts:
                update = _rsync_progress_from_line(line)
                if update is not None:
                    progress(update)
        if buffer:
            update = _rsync_progress_from_line(buffer)
            if update is not None:
                progress(update)
        returncode = process.wait()
    except BaseException:
        if process.poll() is None:
            process.kill()
        process.wait()
        raise
    finally:
        timer.cancel()
        process.stdout.close()

    if timed_out.is_set():
        raise subprocess.TimeoutExpired(command, timeout_s, output=output_tail)
    if returncode:
        detail = output_tail.decode(errors="replace").strip() or "unknown rsync error"
        raise RuntimeError(f"cluster artifact sync failed: {detail}")


def _server_artifact_root(job: PolicyTrainingJob) -> Path:
    root = Path(job.output_dir).expanduser().resolve()
    return root / "cluster_output" if job.backend == "cluster" else root


def _checkpoint_is_complete(checkpoint: Path) -> bool:
    """Whether ``checkpoint`` is a committed, restorable Orbax checkpoint."""
    params = checkpoint / "params"
    return bool(
        checkpoint.is_dir()
        and checkpoint.name.isdigit()
        and (checkpoint / "_CHECKPOINT_METADATA").is_file()
        and (params / "_METADATA").is_file()
        and (params / "manifest.ocdbt").is_file()
    )


def _checkpoint_server_artifacts(
    checkpoint: Path,
    *,
    root: Path,
) -> tuple[Path, Path] | None:
    """Resolve one committed checkpoint and its normalization stats."""
    if not _checkpoint_is_complete(checkpoint):
        return None
    # Modern OpenPI snapshots copy the matching assets into each committed
    # checkpoint. Prefer that exact pair. The root-wide fallback supports older
    # local runs whose immutable norm stats live beside ``checkpoints/``.
    stats = list(checkpoint.rglob("norm_stats.json"))
    if not stats:
        stats = list((root / "assets").rglob("norm_stats.json"))
    if not stats:
        return None
    norm_stats = max(stats, key=lambda path: path.stat().st_mtime_ns)
    return checkpoint, norm_stats


def _find_server_artifacts(
    root: Path,
    *,
    checkpoint_step: int | None = None,
) -> tuple[Path, Path] | None:
    """Find the requested or newest OpenPI serving checkpoint and its stats."""
    checkpoints = {
        params.parent
        for params in root.rglob("params")
        if _checkpoint_is_complete(params.parent)
    } if root.is_dir() else set()
    if checkpoint_step is not None:
        checkpoints = {
            checkpoint
            for checkpoint in checkpoints
            if checkpoint.name == str(checkpoint_step)
        }
    if not checkpoints:
        return None

    def checkpoint_order(path: Path) -> tuple[int, int]:
        step = int(path.name) if path.name.isdigit() else -1
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            modified = 0
        return step, modified

    return _checkpoint_server_artifacts(
        max(checkpoints, key=checkpoint_order),
        root=root,
    )


@dataclass(frozen=True)
class _RemoteCheckpoint:
    step: int
    path: str
    relative_path: str


def _latest_remote_checkpoint(
    manager: _cluster.ClusterSocketManager,
    remote_output_dir: str,
) -> _RemoteCheckpoint:
    """Find the newest committed remote checkpoint without mirroring the job."""
    remote_root = remote_output_dir.rstrip("/")
    remote_parts = remote_root.split("/")[1:]
    if not remote_root.startswith("/") or not remote_parts or any(
        not re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in remote_parts
    ):
        raise ValueError(
            f"cluster output must be an absolute safe path: {remote_output_dir!r}"
        )
    result = manager.run_login(
        [
            "find",
            f"{remote_root}/checkpoints",
            "-type",
            "f",
            "-name",
            "_CHECKPOINT_METADATA",
            "-print",
        ],
        timeout=60,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            "could not list remote checkpoints"
            + (f": {detail}" if detail else "")
        )

    prefix = remote_root + "/"
    candidates: list[_RemoteCheckpoint] = []
    for raw_path in result.stdout.splitlines():
        metadata_path = raw_path.strip()
        if not metadata_path.endswith("/_CHECKPOINT_METADATA"):
            continue
        checkpoint_path = metadata_path.removesuffix("/_CHECKPOINT_METADATA")
        if not checkpoint_path.startswith(prefix):
            continue
        relative_path = checkpoint_path.removeprefix(prefix)
        parts = relative_path.split("/")
        if not parts or any(
            not re.fullmatch(r"[A-Za-z0-9._-]+", part) for part in parts
        ):
            continue
        if not parts[-1].isdigit():
            # Orbax writes temporary checkpoints under non-numeric directory
            # names and atomically promotes them only after commit.
            continue
        candidates.append(
            _RemoteCheckpoint(
                step=int(parts[-1]),
                path=checkpoint_path,
                relative_path=relative_path,
            )
        )
    if not candidates:
        raise FileNotFoundError(
            f"no committed checkpoint was found under {remote_root!r}"
        )

    return max(candidates, key=lambda checkpoint: (checkpoint.step, checkpoint.path))


def _sync_cluster_artifacts(
    job: PolicyTrainingJob,
    destination: Path,
    *,
    progress: Callable[[ArtifactTransferProgress], None] | None = None,
) -> Path:
    """Download one committed serving checkpoint, never the full training tree."""
    if not job.remote_output_dir:
        raise RuntimeError("training job has no remote output directory")
    target_user, separator, target_host = job.cluster_target.rpartition("@")
    manager = (
        _cluster.ClusterSocketManager(user=target_user, host=target_host)
        if separator and target_user and target_host
        else _cluster.ClusterSocketManager()
    )
    status = manager.status()
    if not status.connected:
        raise RuntimeError(
            "training cluster is not connected; reconnect before syncing the "
            f"checkpoint ({status.detail})"
        )
    remote_checkpoint = _latest_remote_checkpoint(
        manager,
        job.remote_output_dir,
    )
    checkpoint = destination.joinpath(*remote_checkpoint.relative_path.split("/"))
    source = remote_checkpoint.path + "/"
    if progress is None:
        _rsync_from_cluster(
            manager,
            source,
            checkpoint,
            timeout_s=1800,
            exclude=("/train_state/",),
        )
    else:
        _rsync_from_cluster(
            manager,
            source,
            checkpoint,
            timeout_s=1800,
            progress=progress,
            exclude=("/train_state/",),
        )
    if not _checkpoint_is_complete(checkpoint):
        raise RuntimeError(
            f"downloaded checkpoint {remote_checkpoint.step} is incomplete"
        )

    # Pre-snapshot OpenPI runs kept normalization stats only at output/assets.
    # Copy that small tree only when the selected checkpoint does not contain
    # its own immutable assets.
    if not list(checkpoint.rglob("norm_stats.json")):
        remote_assets = job.remote_output_dir.rstrip("/") + "/assets"
        assets_status = manager.run_login(
            ["test", "-d", remote_assets],
            timeout=30,
        )
        if assets_status.returncode == 0:
            _rsync_from_cluster(
                manager,
                remote_assets + "/",
                destination / "assets",
                timeout_s=300,
            )
    return checkpoint


def policy_server_artifacts(
    job: PolicyTrainingJob,
    *,
    sync_cluster: bool = False,
    force_cluster_sync: bool = False,
    checkpoint_step: int | None = None,
    progress: Callable[[ArtifactTransferProgress], None] | None = None,
) -> tuple[Path, Path] | None:
    """Resolve local serving artifacts, optionally pulling one remote checkpoint."""
    root = _server_artifact_root(job)
    found = _find_server_artifacts(root, checkpoint_step=checkpoint_step)
    should_sync = (
        job.backend == "cluster"
        and sync_cluster
        and (found is None or force_cluster_sync)
    )
    if not should_sync:
        return found
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = _sync_cluster_artifacts(job, root, progress=progress)
    return _checkpoint_server_artifacts(checkpoint, root=root)


def pull_policy(
    job: PolicyTrainingJob,
    *,
    checkpoint_step: int | None = None,
    progress: Callable[[ArtifactTransferProgress], None] | None = None,
) -> PulledPolicy:
    """Make the newest finalized checkpoint locally available and register it."""
    artifacts = policy_server_artifacts(
        job,
        sync_cluster=True,
        # Pull is an explicit request for the newest remote checkpoint. A
        # previous partial/stale mirror must not suppress the rsync merely
        # because an older complete checkpoint is already available locally.
        force_cluster_sync=job.backend == "cluster",
        checkpoint_step=checkpoint_step,
        progress=progress,
    )
    if artifacts is None:
        raise FileNotFoundError(
            f"no checkpoint and normalization stats were found for job {job.job_id!r}"
        )
    checkpoint, norm_stats = artifacts
    policy = PulledPolicy(
        policy_id=job.job_id,
        source_job_id=job.job_id,
        repo_id=job.repo_id,
        policy_type=job.policy_type,
        policy_label=job.policy_label,
        checkpoint=str(checkpoint.resolve()),
        norm_stats=str(norm_stats.resolve()),
        config=job.config,
        pulled_at=_now(),
        source_backend=job.backend,
        record_path=str(_policy_record_path(job.job_id)),
    )
    policy = replace(
        policy,
        metadata=_policy_artifact_metadata(
            artifact_id=policy.policy_id,
            source_job_id=policy.source_job_id,
            source_backend=policy.source_backend,
            repo_id=policy.repo_id,
            policy_type=policy.policy_type,
            policy_label=policy.policy_label,
            config=policy.config,
            registered_at=policy.pulled_at,
            checkpoint=policy.checkpoint,
            norm_stats=policy.norm_stats,
            dataset_num_episodes=job.dataset_num_episodes,
            dataset_duration_s=job.dataset_duration_s,
        ),
    )
    _write_policy(policy)
    return policy


def pulled_policy_available(policy: PulledPolicy) -> bool:
    """Whether both artifacts referenced by a pulled-policy manifest still exist."""
    checkpoint = Path(policy.checkpoint).expanduser()
    return _checkpoint_is_complete(checkpoint) and Path(policy.norm_stats).is_file()


def _repair_pulled_policy(policy: PulledPolicy) -> PulledPolicy:
    """Point a stale cluster policy record at its newest complete local mirror."""
    if pulled_policy_available(policy) or policy.source_backend != "cluster":
        return policy
    try:
        artifact_root = _downloaded_policy_artifact_root(policy)
    except ValueError:
        return policy
    artifacts = _find_server_artifacts(artifact_root)
    if artifacts is None:
        return policy
    checkpoint, norm_stats = artifacts
    repaired = replace(
        policy,
        checkpoint=str(checkpoint.resolve()),
        norm_stats=str(norm_stats.resolve()),
    )
    repaired = replace(repaired, metadata=_metadata_for_policy(repaired))
    _write_policy(repaired)
    return repaired


def pulled_policies() -> list[PulledPolicy]:
    """Load the persistent local policy shelf, newest pull first."""
    policies = []
    for path in _policies_root().glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                continue
            policy = _repair_pulled_policy(_policy_from_payload(payload, path))
            if "artifact" not in payload:
                _write_policy(policy)
            policies.append(policy)
        except (OSError, TypeError, ValueError):
            continue
    policies.sort(key=lambda policy: policy.pulled_at, reverse=True)
    return policies


def _downloaded_policy_artifact_root(policy: PulledPolicy) -> Path | None:
    """Return the exact disposable cluster mirror backing ``policy``."""
    if policy.source_backend != "cluster":
        return None
    output_root = _output_root().resolve()
    checkpoint = Path(policy.checkpoint).expanduser().resolve()
    norm_stats = Path(policy.norm_stats).expanduser().resolve()
    artifact_root = next(
        (parent for parent in checkpoint.parents if parent.name == "cluster_output"),
        None,
    )
    if (
        artifact_root is None
        or artifact_root.parent.parent != output_root
        or not norm_stats.is_relative_to(artifact_root)
    ):
        raise ValueError(
            "refusing to delete policy artifacts outside a job's cluster_output "
            "directory"
        )
    return artifact_root


def delete_pulled_policy(policy: PulledPolicy) -> None:
    """Remove one policy shelf entry and its disposable downloaded artifacts.

    Cluster pulls are local mirrors, so their complete ``cluster_output`` tree
    is removed. Local-training policies reference their source job directly;
    those training artifacts remain intact and only the shelf record is removed.
    """
    from dual_flexiv_control.dashboard import policy_pulls

    server = local_policy_server_status(policy.policy_id)
    if server is not None and server.running:
        raise RuntimeError("stop the local policy server before deleting this policy")
    pull_status = policy_pulls.status(policy.source_job_id)
    if pull_status is not None and pull_status.running:
        raise RuntimeError("wait for the checkpoint pull to finish before deleting")

    policies_root = _policies_root().resolve()
    record_path = Path(policy.record_path).expanduser().resolve()
    expected_record = _policy_record_path(policy.policy_id).resolve()
    if record_path != expected_record or record_path.parent != policies_root:
        raise ValueError("refusing to delete a policy record outside the policy shelf")
    artifact_root = _downloaded_policy_artifact_root(policy)

    if artifact_root is not None and artifact_root.exists():
        shutil.rmtree(artifact_root)
    record_path.unlink(missing_ok=True)
    safe_id = _safe_name(policy.policy_id)
    for log_path in policies_root.glob(f"{safe_id}.server-*.log"):
        if log_path.is_file():
            log_path.unlink()
    _server_record_path(policy.policy_id).unlink(missing_ok=True)
    with _SERVER_LOCK:
        _SERVERS.pop(policy.policy_id, None)


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _policy_server_healthcheck(port: int) -> bool:
    """Return whether the local OpenPI HTTP health endpoint is accepting traffic."""
    request = (
        b"GET /healthz HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Connection: close\r\n\r\n"
    )
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.25) as probe:
            probe.sendall(request)
            status = probe.recv(128).split(b"\r\n", 1)[0]
    except OSError:
        return False
    return status.startswith((b"HTTP/1.1 200", b"HTTP/1.0 200"))


def _wait_for_policy_server_ready(
    process: subprocess.Popen,
    port: int,
    timeout_s: float = POLICY_SERVER_READY_TIMEOUT_S,
) -> None:
    """Wait until startup, model warm-up, and the health endpoint are complete."""
    deadline = time.monotonic() + timeout_s
    while True:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"local policy server exited with code {returncode} before becoming ready"
            )
        if _policy_server_healthcheck(port):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"local policy server did not become ready within {timeout_s:.0f}s"
            )
        time.sleep(0.25)


def _read_process_command(pid: int) -> tuple[str, ...]:
    try:
        raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError):
        return ()
    return tuple(
        os.fsdecode(part) for part in raw.split(b"\0") if part
    )


def _iter_process_commands() -> Iterator[tuple[int, tuple[str, ...]]]:
    try:
        entries = tuple(Path("/proc").iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        command = _read_process_command(pid)
        if command:
            yield pid, command


def _command_option(command: tuple[str, ...], option: str) -> str | None:
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return None


def _server_command_matches(
    server: LocalPolicyServer, command: tuple[str, ...]
) -> bool:
    script = str(_REPO_ROOT / "deploy" / "openpi_dfc" / "serve_dfc_policy.py")
    checkpoint = _command_option(command, "--checkpoint")
    norm_stats = _command_option(command, "--norm-stats")
    port = _command_option(command, "--port")
    try:
        command_port = int(port) if port is not None else None
    except ValueError:
        return False
    return bool(
        script in command
        and checkpoint == server.checkpoint
        and norm_stats == server.norm_stats
        and command_port == server.port
    )


def _server_process_matches(server: LocalPolicyServer) -> bool:
    """Verify that a PID still owns this exact policy-server command."""
    if server.pid < 1:
        return False
    return _server_command_matches(server, _read_process_command(server.pid))


def _discover_policy_server(policy_id: str) -> LocalPolicyServer | None:
    """Recover an unrecorded pre-upgrade server by its exact policy arguments."""
    policy_path = _policy_record_path(policy_id)
    try:
        payload = json.loads(policy_path.read_text(encoding="utf-8"))
        policy = _policy_from_payload(payload, policy_path)
    except (OSError, TypeError, ValueError):
        return None
    checkpoint = str(Path(policy.checkpoint).expanduser().resolve())
    norm_stats = str(Path(policy.norm_stats).expanduser().resolve())
    for pid, command in _iter_process_commands():
        port_value = _command_option(command, "--port")
        try:
            port = int(port_value) if port_value is not None else 0
        except ValueError:
            continue
        server = LocalPolicyServer(
            job_id=policy_id,
            pid=pid,
            port=port,
            checkpoint=checkpoint,
            norm_stats=norm_stats,
            log_path=str(
                _policies_root()
                / f"{_safe_name(policy_id)}.server-{port}.log"
            ),
            started_at=_now(),
        )
        if _server_command_matches(server, command):
            return server
    return None


def _recover_server_unlocked(policy_id: str) -> _TrackedServer | None:
    tracked = _SERVERS.get(policy_id)
    if tracked is not None:
        return tracked
    server = _read_server(policy_id)
    if server is None or server.returncode is not None:
        discovered = _discover_policy_server(policy_id)
        if discovered is not None:
            server = discovered
            _write_server(server)
    if server is None:
        return None
    process = _RecoveredServerProcess(server)
    returncode = process.poll() if server.returncode is None else server.returncode
    if returncode is not None and server.returncode is None:
        server = replace(server, returncode=returncode)
        _write_server(server)
    tracked = _TrackedServer(server=server, process=process)
    _SERVERS[policy_id] = tracked
    return tracked


def _recover_recorded_servers_unlocked() -> None:
    for path in _policy_servers_root().glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            policy_id = str(payload["job_id"])
        except (KeyError, OSError, TypeError, ValueError):
            continue
        _recover_server_unlocked(policy_id)


def local_policy_server_status(policy_id: str) -> LocalPolicyServer | None:
    """Return verified state, recovering detached servers after UI reloads."""
    with _SERVER_LOCK:
        tracked = _recover_server_unlocked(policy_id)
        if tracked is None:
            return None
        returncode = tracked.process.poll()
        if returncode is not None and tracked.server.returncode is None:
            tracked.server = replace(tracked.server, returncode=returncode)
            _write_server(tracked.server)
        return tracked.server


def _launch_policy_server(
    policy: PulledPolicy, *, port: int, log_path: Path
) -> LocalPolicyServer:
    """Launch one already-local policy through the shared OpenPI server path."""
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError("local policy server port must be between 1 and 65535")
    if not pulled_policy_available(policy):
        raise FileNotFoundError(
            f"pulled policy {policy.policy_id!r} no longer has its checkpoint "
            "and normalization stats"
        )
    checkpoint = Path(policy.checkpoint).expanduser().resolve()
    norm_stats = Path(policy.norm_stats).expanduser().resolve()
    openpi_root = _openpi_root().resolve(strict=True)
    python = openpi_root / ".venv" / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"OpenPI Python environment not found: {python}")
    script = _REPO_ROOT / "deploy" / "openpi_dfc" / "serve_dfc_policy.py"
    if not script.is_file():
        raise RuntimeError(f"DFC policy server entry point not found: {script}")

    with _SERVER_LOCK:
        _recover_recorded_servers_unlocked()
        existing = _recover_server_unlocked(policy.policy_id)
        if existing is not None and existing.process.poll() is None:
            raise RuntimeError(
                f"a local server for this policy is already running on port "
                f"{existing.server.port}"
            )
        for tracked in _SERVERS.values():
            if tracked.process.poll() is None and tracked.server.port == port:
                raise RuntimeError(f"local policy server port {port} is already in use")
        if not _port_available(port):
            raise RuntimeError(f"local port {port} is already in use")

        enabled_cameras = tuple(
            camera
            for camera in TRAINING_CAMERAS
            if camera not in policy.config.masked_cameras
        )
        command = (
            str(python),
            str(script),
            "--checkpoint",
            str(checkpoint),
            "--norm-stats",
            str(norm_stats),
            "--model-type",
            policy.policy_type,
            "--output-space",
            policy.config.output_space,
            "--finetune-mode",
            policy.config.finetune_mode,
            "--camera-keys",
            ",".join(enabled_cameras),
            "--masked-proprio",
            ",".join(policy.config.masked_proprio),
        )
        if policy.record_path and Path(policy.record_path).is_file():
            command += ("--artifact-metadata", str(Path(policy.record_path).resolve()))
        command += ("--port", str(port))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        python_paths = [
            str(_REPO_ROOT / "deploy" / "openpi_dfc"),
            str(_REPO_ROOT / "src"),
            str(openpi_root),
        ]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        with log_path.open("ab", buffering=0) as log_stream:
            process = subprocess.Popen(
                command,
                cwd=str(openpi_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        server = LocalPolicyServer(
            job_id=policy.policy_id,
            pid=process.pid,
            port=port,
            checkpoint=str(checkpoint),
            norm_stats=str(norm_stats),
            log_path=str(log_path),
            started_at=_now(),
        )
        try:
            _write_server(server)
        except Exception:
            process.terminate()
            process.wait(timeout=5)
            raise
        _SERVERS[policy.policy_id] = _TrackedServer(
            server=server, process=process
        )
        try:
            _wait_for_policy_server_ready(process, port)
        except Exception as exc:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            tracked = _SERVERS[policy.policy_id]
            tracked.server = replace(
                tracked.server, returncode=process.poll()
            )
            _write_server(tracked.server)
            raise RuntimeError(f"{exc}; see server log {log_path}") from exc
        return server


def launch_pulled_policy_server(
    policy: PulledPolicy, *, port: int = 8000
) -> LocalPolicyServer:
    """Serve a checkpoint selected from the persistent Policies shelf."""
    log_path = _policies_root() / (
        f"{_safe_name(policy.policy_id)}.server-{int(port)}.log"
    )
    return _launch_policy_server(policy, port=port, log_path=log_path)


def launch_local_policy_server(
    job: PolicyTrainingJob, *, port: int = 8000
) -> LocalPolicyServer:
    """Compatibility wrapper for callers that still hold a completed job."""
    if job.state != "succeeded" or job.returncode not in (None, 0):
        raise ValueError("only a successfully completed training job can be served")
    artifacts = policy_server_artifacts(job, sync_cluster=True)
    if artifacts is None:
        raise FileNotFoundError(
            f"no checkpoint and normalization stats were found for job {job.job_id!r}"
        )
    checkpoint, norm_stats = artifacts
    policy = PulledPolicy(
        policy_id=job.job_id,
        source_job_id=job.job_id,
        repo_id=job.repo_id,
        policy_type=job.policy_type,
        policy_label=job.policy_label,
        checkpoint=str(checkpoint),
        norm_stats=str(norm_stats),
        config=job.config,
        pulled_at="",
        source_backend=job.backend,
    )
    log_path = Path(job.output_dir) / f"local-policy-server-{int(port)}.log"
    return _launch_policy_server(policy, port=port, log_path=log_path)


def stop_local_policy_server(policy_id: str) -> bool:
    """Stop the locally hosted checkpoint associated with ``policy_id``."""
    with _SERVER_LOCK:
        tracked = _recover_server_unlocked(policy_id)
        if tracked is None or tracked.process.poll() is not None:
            return False
        tracked.process.terminate()
        try:
            returncode = tracked.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tracked.process.kill()
            returncode = tracked.process.wait(timeout=5)
        tracked.server = replace(tracked.server, returncode=returncode)
        _write_server(tracked.server)
        return True


def _sync_cluster_log(
    job: PolicyTrainingJob,
    manager: _cluster.ClusterSocketManager,
) -> PolicyTrainingJob:
    """Keep the remote Slurm log as a real local job-history artifact."""
    if not job.remote_log_path or not job.log_path:
        return job
    try:
        _rsync_from_cluster(manager, job.remote_log_path, Path(job.log_path))
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        # Queued jobs may not have created their Slurm log yet, and an existing
        # local copy remains useful while the cluster is temporarily offline.
        return job
    return replace(job, log_synced_at=_now())


def _refresh_cluster_job(job: PolicyTrainingJob) -> PolicyTrainingJob:
    """Refresh Slurm state and mirror its log without invalidating it offline."""
    if not job.cluster_job_id:
        return job
    status_is_unverified = _cluster_status_is_unverified(job)
    # A successfully mirrored terminal log is immutable. Running logs remain
    # incremental and are refreshed each time policy history is open.
    if (
        not job.running
        and not status_is_unverified
        and job.log_synced_at
        and Path(job.log_path).is_file()
    ):
        return job
    target_user, separator, target_host = job.cluster_target.rpartition("@")
    manager = (
        _cluster.ClusterSocketManager(user=target_user, host=target_host)
        if separator and target_user and target_host
        else _cluster.ClusterSocketManager()
    )
    try:
        if not manager.status().connected:
            return job
        result = None
        if job.running or status_is_unverified:
            result = manager.run_login(
                [
                    "sacct",
                    "-X",
                    "-n",
                    "-P",
                    "-j",
                    job.cluster_job_id,
                    "--format=JobIDRaw,State,ExitCode",
                ],
                timeout=10,
            )
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return job

    refreshed = job
    if result is not None and not result.returncode:
        fields = next(
            (
                line.split("|")
                for line in result.stdout.splitlines()
                if line.split("|", 1)[0] == job.cluster_job_id
            ),
            None,
        )
        if fields is not None and len(fields) >= 3:
            slurm_state = fields[1].strip().upper().split(maxsplit=1)[0].rstrip("+")
            state = {
                "PENDING": "queued",
                "CONFIGURING": "queued",
                "RUNNING": "running",
                "COMPLETING": "running",
                "COMPLETED": "succeeded",
                "BOOT_FAIL": "failed",
                "CANCELLED": "failed",
                "DEADLINE": "failed",
                "FAILED": "failed",
                "NODE_FAIL": "failed",
                "OUT_OF_MEMORY": "failed",
                "PREEMPTED": "failed",
                "REVOKED": "failed",
                "TIMEOUT": "failed",
            }.get(slurm_state)
            if state is not None:
                terminal = state in {"succeeded", "failed"}
                try:
                    returncode = int(fields[2].split(":", 1)[0]) if terminal else None
                except ValueError:
                    returncode = 0 if state == "succeeded" else 1
                refreshed = replace(
                    job,
                    state=state,
                    returncode=returncode,
                    finished_at=(job.finished_at or _now()) if terminal else None,
                    detail=(
                        f"Slurm job {job.cluster_job_id} is {slurm_state.lower()} on "
                        f"{job.cluster_target}."
                    ),
                )
    refreshed = _sync_cluster_log(refreshed, manager)
    if refreshed != job:
        _write_job(refreshed)
    return refreshed


def _record_jobs() -> dict[str, PolicyTrainingJob]:
    jobs: dict[str, PolicyTrainingJob] = {}
    for path in _history_root().glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            loaded_job = _job_from_payload(payload, path)
        except Exception:  # noqa: BLE001 - one bad record must not hide history
            continue
        job = _normalize_unverified_recovered_cluster_job(loaded_job)
        recovered = _recover_cluster_job_from_manifest(job)
        recovered = _recover_dataset_snapshot(recovered)
        if recovered != loaded_job or "policy_artifact" not in payload:
            _write_job(recovered)
            job = recovered
        jobs[job.job_id] = job
    return jobs


def _legacy_repo_id(output_dir: Path) -> str:
    try:
        metadata_path = next(output_dir.rglob("norm_stats.metadata.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        dataset = Path(str(metadata.get("dataset") or ""))
        index = dataset.parts.index("datasets")
        repo_id = "/".join(dataset.parts[index + 1 :])
        if repo_id:
            return repo_id
    except (OSError, StopIteration, ValueError, TypeError):
        pass
    return "unknown"


def _legacy_started_at(stem: str, log_path: Path) -> str:
    try:
        parsed = dt.datetime.strptime(stem[:26], "%Y-%m-%d_%H-%M-%S-%f")
        return parsed.astimezone().isoformat(timespec="seconds")
    except ValueError:
        return dt.datetime.fromtimestamp(
            log_path.stat().st_mtime, tz=dt.datetime.now().astimezone().tzinfo
        ).isoformat(timespec="seconds")


def _import_legacy_jobs(jobs: dict[str, PolicyTrainingJob]) -> None:
    """Make pre-registry training logs visible as durable history records."""
    for log_path in _output_root().glob("*.log"):
        job_id = log_path.stem
        if job_id in jobs:
            continue
        output_dir = log_path.with_suffix("")
        repo_id = _legacy_repo_id(output_dir)
        policy_type = "pi0" if "_pi0_openpi_" in job_id else "pi05"
        policy_key = "pi0_base" if policy_type == "pi0" else "pi05_base"
        policy = base_policy(policy_key)
        finetune_mode = "full" if "_openpi_full" in job_id else "lora"
        try:
            tail = log_path.read_bytes()[-131_072:].decode(errors="replace")
        except OSError:
            tail = ""
        failed = "Traceback (most recent call last)" in tail
        finished_at = dt.datetime.fromtimestamp(
            log_path.stat().st_mtime, tz=dt.datetime.now().astimezone().tzinfo
        ).isoformat(timespec="seconds")
        record_path = _record_path(log_path, job_id)
        job = PolicyTrainingJob(
            job_id=job_id,
            repo_id=repo_id,
            policy_type=policy.model_type,
            policy_label=policy.label,
            pid=0,
            output_dir=str(output_dir),
            log_path=str(log_path),
            command=(),
            config=replace(
                default_config(policy.key), finetune_mode=finetune_mode
            ),
            returncode=1 if failed else None,
            state="failed" if failed else "interrupted",
            started_at=_legacy_started_at(job_id, log_path),
            finished_at=finished_at,
            record_path=str(record_path),
            detail="Imported from a training log created before persistent history.",
        )
        _write_job(job)
        jobs[job.job_id] = job


def _history_unlocked(
    *,
    refresh_cluster: bool = True,
    sync_terminal_logs: bool = True,
) -> list[PolicyTrainingJob]:
    jobs = _record_jobs()
    _import_legacy_jobs(jobs)
    tracked_ids: set[str] = set()
    for tracked in _JOBS.values():
        job = _refresh_tracked(tracked)
        jobs[job.job_id] = job
        tracked_ids.add(job.job_id)
    for job_id, job in tuple(jobs.items()):
        if job.backend == "cluster":
            if refresh_cluster and (job.running or sync_terminal_logs):
                jobs[job_id] = _refresh_cluster_job(job)
            continue
        if job_id in tracked_ids or not job.running or _process_matches(job):
            continue
        job = replace(
            job,
            state="interrupted",
            finished_at=job.finished_at or _now(),
            detail=job.detail or "The persistent runner is no longer active.",
        )
        _write_job(job)
        jobs[job_id] = job
    return sorted(jobs.values(), key=lambda job: job.started_at, reverse=True)


def history(*, refresh_cluster: bool = True) -> list[PolicyTrainingJob]:
    """Return all known jobs, optionally refreshing their remote Slurm state.

    ``refresh_cluster=False`` is a local-only snapshot suitable for rendering a
    stable dashboard immediately. A small polling fragment can refresh the
    remote records separately without blanking the complete job-history UI
    while SSH and log mirroring are in progress.
    """
    with _LOCK:
        return _history_unlocked(refresh_cluster=refresh_cluster)


def status(repo_id: str) -> PolicyTrainingJob | None:
    """Return the newest persisted training job for ``repo_id``."""
    return statuses((repo_id,)).get(repo_id)


def statuses(repo_ids) -> dict[str, PolicyTrainingJob]:
    """Return each requested dataset's newest job from one history refresh."""
    wanted = {str(repo_id) for repo_id in repo_ids}
    latest = {}
    for job in history():
        if job.repo_id in wanted and job.repo_id not in latest:
            latest[job.repo_id] = job
    return latest


def _cluster_value(name: str, fallback: str) -> str:
    value = str(os.environ.get(name, fallback)).strip()
    if not value:
        raise ValueError(f"{name} cannot be empty")
    return value


def _safe_remote_value(label: str, value: str, pattern: str) -> str:
    if not re.fullmatch(pattern, value):
        raise ValueError(f"unsafe {label}: {value!r}")
    return value


def _cluster_root(manager: _cluster.ClusterSocketManager) -> str:
    fallback = f"/scratch/{manager.user}/dfc-policy-learning/jobs"
    root = _cluster_value("DFC_CLUSTER_TRAIN_ROOT", fallback).rstrip("/")
    if not root.startswith("/") or any(part in {"", ".", ".."} for part in root.split("/")[1:]):
        raise ValueError(f"DFC_CLUSTER_TRAIN_ROOT must be an absolute safe path: {root!r}")
    return root


def _rsync_to_cluster(
    manager: _cluster.ClusterSocketManager,
    sources: list[str],
    destination: str,
    *,
    cwd: Path | None = None,
    relative: bool = False,
) -> None:
    transport = shlex.join(
        [
            manager.ssh_executable,
            "-S",
            str(manager.socket_path),
            "-o",
            "ControlMaster=auto",
            "-o",
            "BatchMode=yes",
        ]
    )
    command = [
        "rsync",
        "-a",
        "--partial",
        "--exclude",
        "__pycache__",
        "--exclude",
        "*.pyc",
    ]
    if relative:
        command.append("--relative")
    command.extend(["-e", transport, *sources, f"{manager.target}:{destination}"])
    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd is not None else None,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown rsync error"
        raise RuntimeError(f"cluster staging failed: {detail}")


def _cluster_train_command(
    *,
    repo_id: str,
    policy: BasePolicy,
    config: PolicyTrainingConfig,
) -> tuple[str, ...]:
    dataset_path = f"/workspace/dfc_job/datasets/{repo_id}"
    command = (
        "/workspace/openpi/.venv/bin/python",
        "/workspace/dfc_job/repo/deploy/openpi_dfc/train_dfc_policy.py",
        "--dataset-repo-id",
        repo_id,
        "--dataset-root",
        dataset_path,
        "--dataset-home",
        "/workspace/dfc_job/datasets",
        "--output-dir",
        "/workspace/dfc_job/output",
        "--model-type",
        policy.model_type,
        "--output-space",
        config.output_space,
        "--base-checkpoint",
        config.base_checkpoint,
        "--num-train-steps",
        str(config.num_train_steps),
        "--batch-size",
        str(config.batch_size),
        "--finetune-mode",
        config.finetune_mode,
        "--gpu-devices",
        str(config.gpu_devices),
        "--masked-cameras",
        ",".join(config.masked_cameras),
        "--masked-proprio",
        ",".join(config.masked_proprio),
        (
            "--freeze-paligemma-backbone"
            if config.freeze_paligemma_backbone
            else "--no-freeze-paligemma-backbone"
        ),
    )
    return command + (
        ("--wandb",) if config.wandb_enabled else ("--no-wandb",)
    )


def _cluster_slurm_script(
    *,
    job_id: str,
    remote_root: str,
    remote_log: str,
    command: tuple[str, ...],
    config: PolicyTrainingConfig,
) -> str:
    account = _safe_remote_value(
        "Slurm account",
        _cluster_value("DFC_CLUSTER_SLURM_ACCOUNT", DEFAULT_CLUSTER_ACCOUNT),
        r"[A-Za-z0-9_.-]+",
    )
    gpu_type = _safe_remote_value(
        "GPU type",
        config.gpu_type,
        r"[A-Za-z0-9_.-]+",
    )
    walltime = _safe_remote_value(
        "Slurm walltime",
        config.walltime,
        _SLURM_WALLTIME_RE.pattern,
    )
    sif = _cluster_value("DFC_CLUSTER_OPENPI_SIF", DEFAULT_CLUSTER_OPENPI_SIF)
    job_name = _safe_name(f"dfc-{job_id}")[:96]
    train = shlex.join(command)
    return f"""#!/bin/bash -l
#SBATCH --job-name={job_name}
#SBATCH --account={account}
#SBATCH --time={walltime}
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:{gpu_type}:{config.gpu_devices}
#SBATCH --output={remote_log}
#SBATCH --error={remote_log}
#SBATCH --open-mode=append

set -euo pipefail
module purge
module load StdEnv/2023
module load shared
module load cuda12.8/toolkit/12.8.1
module load apptainer

job_root={shlex.quote(remote_root)}
openpi_sif={shlex.quote(sif)}
export APPTAINER_BIND="${{APPTAINER_BIND:+${{APPTAINER_BIND}},}}/cvmfs"

echo "DFC policy-learning job ${{SLURM_JOB_ID}} on ${{SLURMD_NODENAME}}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
apptainer exec --nv \\
    --bind "${{job_root}}:/workspace/dfc_job" \\
    --pwd /workspace/openpi \\
    --env PYTHONPATH=/workspace/dfc_job/repo/src:/workspace/openpi \\
    --env HF_LEROBOT_HOME=/workspace/dfc_job/datasets \\
    --env XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \\
    "${{openpi_sif}}" \\
    {train}
"""


def _launch_cluster(
    ds,
    config: PolicyTrainingConfig | None = None,
    *,
    cluster_user: str | None = None,
) -> PolicyTrainingJob:
    """Stage one immutable dataset/code snapshot and submit it through Slurm."""
    config, policy = _validated_config(config or default_config())
    if int(ds.num_episodes) <= 0:
        raise ValueError(f"dataset {ds.repo_id!r} has no committed episodes")
    dataset_root = Path(ds.path).expanduser().resolve(strict=True)
    repo_parts = tuple(part for part in str(ds.repo_id).split("/") if part)
    if not repo_parts or any(
        part in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9._-]+", part)
        for part in repo_parts
    ):
        raise ValueError(f"dataset repo id is not safe for cluster staging: {ds.repo_id!r}")
    if "observation.images.static_left" not in tuple(ds.video_keys):
        raise ValueError(
            f"dataset {ds.repo_id!r} has no observation.images.static_left video"
        )
    available_cameras = {
        key.removeprefix("observation.images.") for key in tuple(ds.video_keys)
    }
    enabled_cameras = set(TRAINING_CAMERAS) - set(config.masked_cameras)
    missing_cameras = sorted(enabled_cameras - available_cameras)
    if missing_cameras:
        raise ValueError(
            f"dataset {ds.repo_id!r} has no enabled training camera(s): "
            f"{', '.join(missing_cameras)}"
        )
    _validate_dataset(dataset_root, ds.repo_id, config.output_space)
    manager = (
        _cluster.ClusterSocketManager(user=cluster_user)
        if cluster_user is not None
        else _cluster.ClusterSocketManager()
    )
    cluster_status = manager.status()
    if not cluster_status.connected:
        raise RuntimeError(
            "training cluster is not connected; use the Cluster Connect control "
            f"first ({cluster_status.detail})"
        )
    if not _TRAIN_SCRIPT.is_file():
        raise RuntimeError(f"OpenPI DFC training script not found: {_TRAIN_SCRIPT}")

    with _LOCK:
        dataset_num_episodes, dataset_duration_s = _dataset_snapshot(ds)
        output_dir, log_path = _job_paths(
            ds.repo_id,
            policy,
            config.job_name,
            config.finetune_mode,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        job_id = output_dir.name
        started_at = _now()
        remote_root = f"{_cluster_root(manager)}/{job_id}"
        remote_output = f"{remote_root}/output"
        remote_log = f"{remote_root}/train.log"
        command = _cluster_train_command(
            repo_id=ds.repo_id,
            policy=policy,
            config=config,
        )
        script_path = output_dir / "cluster_job.sh"
        script_path.write_text(
            _cluster_slurm_script(
                job_id=job_id,
                remote_root=remote_root,
                remote_log=remote_log,
                command=command,
                config=config,
            ),
            encoding="utf-8",
        )
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "version": 3,
                    "job_id": job_id,
                    "dataset": ds.repo_id,
                    "local_dataset": str(dataset_root),
                    "dataset_num_episodes": dataset_num_episodes,
                    "dataset_duration_s": dataset_duration_s,
                    "cluster_target": manager.target,
                    "remote_job_root": remote_root,
                    "config": asdict(config),
                    "command": list(command),
                    "policy_artifact": _policy_artifact_metadata(
                        artifact_id=job_id,
                        source_job_id=job_id,
                        source_backend="cluster",
                        repo_id=ds.repo_id,
                        policy_type=policy.model_type,
                        policy_label=policy.label,
                        config=config,
                        registered_at=started_at,
                        dataset_num_episodes=dataset_num_episodes,
                        dataset_duration_s=dataset_duration_s,
                    ).to_dict(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        log_path.write_text("Staging dataset and training adapter to cluster...\n")
        record_path = _record_path(log_path, job_id)
        queued = PolicyTrainingJob(
            job_id=job_id,
            repo_id=ds.repo_id,
            policy_type=policy.model_type,
            policy_label=policy.label,
            pid=0,
            output_dir=str(output_dir),
            log_path=str(log_path),
            command=command,
            config=config,
            returncode=None,
            state="queued",
            started_at=started_at,
            record_path=str(record_path),
            detail="Staging dataset and code to the training cluster.",
            backend="cluster",
            cluster_target=manager.target,
            remote_output_dir=remote_output,
            remote_log_path=remote_log,
            dataset_num_episodes=dataset_num_episodes,
            dataset_duration_s=dataset_duration_s,
        )
        _write_job(queued)

        try:
            mkdir = manager.run_login(
                [
                    "mkdir",
                    "-p",
                    f"{remote_root}/repo/deploy/openpi_dfc",
                    f"{remote_root}/repo/src/dual_flexiv_control",
                    f"{remote_root}/datasets/{'/'.join(repo_parts)}",
                    remote_output,
                ],
                timeout=30,
            )
            if mkdir.returncode:
                raise RuntimeError(mkdir.stderr.strip() or "remote mkdir failed")
            _rsync_to_cluster(
                manager,
                [
                    "./deploy/openpi_dfc/",
                    "./src/dual_flexiv_control/",
                ],
                f"{remote_root}/repo/",
                cwd=_REPO_ROOT,
                relative=True,
            )
            _rsync_to_cluster(
                manager,
                [f"{dataset_root}{os.sep}"],
                f"{remote_root}/datasets/{'/'.join(repo_parts)}/",
            )
            _rsync_to_cluster(
                manager,
                [str(script_path), str(manifest_path)],
                f"{remote_root}/",
            )
            submission = manager.run_login(
                ["sbatch", "--parsable", "cluster_job.sh"],
                cwd=remote_root,
                timeout=30,
            )
            if submission.returncode:
                raise RuntimeError(
                    submission.stderr.strip()
                    or submission.stdout.strip()
                    or "sbatch failed"
                )
            cluster_job_id = submission.stdout.strip().split(";", 1)[0]
            if not re.fullmatch(r"[0-9]+", cluster_job_id):
                raise RuntimeError(f"unexpected sbatch response: {submission.stdout!r}")
        except Exception as exc:
            failed = replace(
                queued,
                state="failed",
                returncode=1,
                finished_at=_now(),
                detail=f"Cluster submission failed: {exc}",
            )
            _write_job(failed)
            log_path.write_text(f"{failed.detail}\n", encoding="utf-8")
            raise

        submitted = replace(
            queued,
            cluster_job_id=cluster_job_id,
            detail=f"Submitted to Slurm as job {cluster_job_id} on {manager.target}.",
        )
        _write_job(submitted)
        log_path.write_text(
            f"{submitted.detail}\nRemote log: {remote_log}\n",
            encoding="utf-8",
        )
        return submitted


def _launch_local(
    ds,
    config: PolicyTrainingConfig | None = None,
) -> PolicyTrainingJob:
    """Start a configured policy-learning job in the OpenPI checkout."""
    config, policy = _validated_config(config or default_config())
    if int(ds.num_episodes) <= 0:
        raise ValueError(f"dataset {ds.repo_id!r} has no committed episodes")
    dataset_root = Path(ds.path).expanduser().resolve(strict=True)
    if "observation.images.static_left" not in tuple(ds.video_keys):
        raise ValueError(
            f"dataset {ds.repo_id!r} has no observation.images.static_left video"
        )
    available_cameras = {
        key.removeprefix("observation.images.") for key in tuple(ds.video_keys)
    }
    enabled_cameras = set(TRAINING_CAMERAS) - set(config.masked_cameras)
    missing_cameras = sorted(enabled_cameras - available_cameras)
    if missing_cameras:
        raise ValueError(
            f"dataset {ds.repo_id!r} has no enabled training camera(s): "
            f"{', '.join(missing_cameras)}"
        )
    _validate_dataset(dataset_root, ds.repo_id, config.output_space)
    dataset_home = _dataset_home(dataset_root, ds.repo_id)
    openpi_root = _openpi_root().resolve(strict=True)
    openpi_python = openpi_root / ".venv" / "bin" / "python"
    if not openpi_python.is_file():
        raise RuntimeError(f"OpenPI Python environment not found: {openpi_python}")
    if not _TRAIN_SCRIPT.is_file():
        raise RuntimeError(f"OpenPI DFC training script not found: {_TRAIN_SCRIPT}")
    if not _JOB_RUNNER.is_file():
        raise RuntimeError(f"policy-training job runner not found: {_JOB_RUNNER}")

    with _LOCK:
        dataset_num_episodes, dataset_duration_s = _dataset_snapshot(ds)
        output_dir, log_path = _job_paths(
            ds.repo_id,
            policy,
            config.job_name,
            config.finetune_mode,
        )
        command = (
            str(openpi_python),
            str(_TRAIN_SCRIPT),
            "--dataset-repo-id",
            ds.repo_id,
            "--dataset-root",
            str(dataset_root),
            "--dataset-home",
            str(dataset_home),
            "--output-dir",
            str(output_dir),
            "--model-type",
            policy.model_type,
            "--output-space",
            config.output_space,
            "--base-checkpoint",
            config.base_checkpoint,
            "--num-train-steps",
            str(config.num_train_steps),
            "--batch-size",
            str(config.batch_size),
            "--finetune-mode",
            config.finetune_mode,
            "--gpu-devices",
            str(config.gpu_devices),
            "--masked-cameras",
            ",".join(config.masked_cameras),
            "--masked-proprio",
            ",".join(config.masked_proprio),
            (
                "--freeze-paligemma-backbone"
                if config.freeze_paligemma_backbone
                else "--no-freeze-paligemma-backbone"
            ),
        )
        command += (
            ("--wandb",) if config.wandb_enabled else ("--no-wandb",)
        )
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            devices = [device.strip() for device in visible.split(",") if device.strip()]
            if visible.strip() == "-1" or len(devices) < config.gpu_devices:
                raise ValueError(
                    f"GPU request is {config.gpu_devices}, but CUDA_VISIBLE_DEVICES "
                    f"contains only "
                    f"{0 if visible.strip() == '-1' else len(devices)} device(s)"
                )
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices[: config.gpu_devices])
        else:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(
                str(index) for index in range(config.gpu_devices)
            )
        python_paths = [str(_REPO_ROOT / "src"), str(openpi_root)]
        if env.get("PYTHONPATH"):
            python_paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        log_path.touch()
        job_id = output_dir.name
        record_path = _record_path(log_path, job_id)
        queued_job = PolicyTrainingJob(
            job_id=job_id,
            repo_id=ds.repo_id,
            policy_type=policy.model_type,
            policy_label=policy.label,
            pid=0,
            output_dir=str(output_dir),
            log_path=str(log_path),
            command=command,
            config=config,
            returncode=None,
            state="queued",
            started_at=_now(),
            record_path=str(record_path),
            dataset_num_episodes=dataset_num_episodes,
            dataset_duration_s=dataset_duration_s,
        )
        _write_job(queued_job)
        runner_command = (
            sys.executable,
            str(_JOB_RUNNER),
            "--record-path",
            str(record_path),
            "--log-path",
            str(log_path),
            "--working-directory",
            str(openpi_root),
            "--",
            *command,
        )
        try:
            process = subprocess.Popen(
                runner_command,
                cwd=str(openpi_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except Exception as exc:
            failed_job = replace(
                queued_job,
                state="failed",
                returncode=1,
                finished_at=_now(),
                detail=f"Could not start persistent runner: {exc}",
            )
            _write_job(failed_job)
            raise
        job = replace(
            queued_job,
            pid=process.pid,
            state="running",
        )
        _JOBS[job.job_id] = _TrackedJob(job=job, process=process)
        return job


def launch(
    ds,
    config: PolicyTrainingConfig | None = None,
    *,
    cluster_user: str | None = None,
) -> PolicyTrainingJob:
    """Launch using the configured backend; cluster submission is the default."""
    backend = os.environ.get("DFC_TRAIN_BACKEND", DEFAULT_TRAIN_BACKEND).strip().lower()
    if backend == "cluster":
        return _launch_cluster(ds, config, cluster_user=cluster_user)
    if backend == "local":
        return _launch_local(ds, config)
    raise ValueError(
        f"unknown DFC_TRAIN_BACKEND {backend!r}; choose 'cluster' or 'local'"
    )
