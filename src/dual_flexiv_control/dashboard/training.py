"""Configure, launch, and track dataset-scoped OpenPI learning jobs."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import threading
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

from dual_flexiv_control.dashboard import cluster as _cluster


POLICY_TYPE = "pi05"
POLICY_LABEL = "π0.5/OpenPI"
DEFAULT_BASE_POLICY = "pi05_base"
DEFAULT_FINETUNE_MODE = "lora"
DEFAULT_WANDB_ENABLED = True
FINETUNE_MODE_LABELS = {
    "lora": "LoRA (low-memory)",
    "full": "Full fine-tuning",
}
TRAINING_CAMERAS = ("static_left", "wrist_left", "wrist_right")
DEFAULT_MASKED_CAMERAS = ("wrist_left", "wrist_right")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_TRAIN_SCRIPT = _REPO_ROOT / "deploy" / "openpi_dfc" / "train_dfc_policy.py"
_JOB_RUNNER = Path(__file__).with_name("training_runner.py")
_LOCK = threading.Lock()
_ACTIVE_STATES = {"queued", "running"}
DEFAULT_TRAIN_BACKEND = "cluster"
DEFAULT_CLUSTER_ACCOUNT = "aip-florian7"
DEFAULT_CLUSTER_GPU_TYPE = "l40s"
DEFAULT_CLUSTER_WALLTIME = "24:00:00"
DEFAULT_CLUSTER_OPENPI_SIF = (
    "/project/6101811/jross02/ACME/containers/sif/"
    "jamesrosstwo_openpi_acme-devel.sif"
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
    base_checkpoint: str = ""
    num_train_steps: int = 20_000
    batch_size: int = 8
    finetune_mode: str = DEFAULT_FINETUNE_MODE
    gpu_devices: int = 1
    masked_cameras: tuple[str, ...] = DEFAULT_MASKED_CAMERAS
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

    @property
    def running(self) -> bool:
        return self.state in _ACTIVE_STATES


@dataclass
class _TrackedJob:
    job: PolicyTrainingJob
    process: subprocess.Popen


_JOBS: dict[str, _TrackedJob] = {}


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


def _record_path(log_path: Path, job_id: str) -> Path:
    return _history_root(log_path.parent) / f"{job_id}.json"


def _job_payload(job: PolicyTrainingJob) -> dict[str, object]:
    payload = asdict(job)
    payload["command"] = list(job.command)
    payload["config"] = asdict(job.config)
    payload["version"] = 1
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


def _job_from_payload(payload: dict[str, object], path: Path) -> PolicyTrainingJob:
    config_payload = dict(payload.get("config") or {})
    config_payload["masked_cameras"] = tuple(
        config_payload.get("masked_cameras") or ()
    )
    return PolicyTrainingJob(
        job_id=str(payload.get("job_id") or path.stem),
        repo_id=str(payload.get("repo_id") or "unknown"),
        policy_type=str(payload.get("policy_type") or POLICY_TYPE),
        policy_label=str(payload.get("policy_label") or POLICY_LABEL),
        pid=int(payload.get("pid") or 0),
        output_dir=str(payload.get("output_dir") or ""),
        log_path=str(payload.get("log_path") or ""),
        command=tuple(str(item) for item in (payload.get("command") or ())),
        config=PolicyTrainingConfig(**config_payload),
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
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-") or "dataset"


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


def default_config(base_policy_key: str = DEFAULT_BASE_POLICY) -> PolicyTrainingConfig:
    """Dashboard defaults, retaining the existing environment overrides."""
    policy = base_policy(base_policy_key)
    checkpoint = policy.checkpoint
    if policy.key == DEFAULT_BASE_POLICY:
        checkpoint = os.environ.get("DFC_OPENPI_BASE_CHECKPOINT", checkpoint)
    return PolicyTrainingConfig(
        base_policy=policy.key,
        base_checkpoint=checkpoint,
        num_train_steps=_positive_env_int("DFC_OPENPI_TRAIN_STEPS", 20_000),
        batch_size=_positive_env_int("DFC_OPENPI_BATCH_SIZE", 8),
        finetune_mode=os.environ.get(
            "DFC_OPENPI_FINETUNE_MODE", DEFAULT_FINETUNE_MODE
        ),
        gpu_devices=_positive_env_int("DFC_OPENPI_GPU_DEVICES", 1),
    )


def _validated_config(config: PolicyTrainingConfig) -> tuple[PolicyTrainingConfig, BasePolicy]:
    policy = base_policy(config.base_policy)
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
    if len(masked_cameras) == len(TRAINING_CAMERAS):
        raise ValueError("at least one training camera must remain unmasked")
    checkpoint = str(config.base_checkpoint).strip() or policy.checkpoint
    return (
        replace(
            config,
            base_checkpoint=checkpoint,
            num_train_steps=num_train_steps,
            batch_size=batch_size,
            finetune_mode=finetune_mode,
            gpu_devices=gpu_devices,
            masked_cameras=masked_cameras,
            job_name=str(config.job_name).strip(),
        ),
        policy,
    )


def _job_paths(
    repo_id: str,
    policy: BasePolicy,
    job_name: str = "",
    finetune_mode: str = DEFAULT_FINETUNE_MODE,
) -> tuple[Path, Path]:
    root = _output_root()
    root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    stem = (
        f"{stamp}_{_safe_name(repo_id)}_{policy.model_type}_openpi_"
        f"{_safe_name(finetune_mode)}"
    )
    if job_name:
        stem += f"_{_safe_name(job_name)}"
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


def _validate_dataset(dataset_root: Path, repo_id: str) -> None:
    """Fail before detaching when a dataset cannot satisfy the DFC policy contract."""
    info_path = dataset_root / "meta" / "info.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"dataset {repo_id!r} has unreadable metadata: {exc}") from exc

    features = info.get("features") or {}
    expected = {"observation.state": [14], "action": [16]}
    for key, shape in expected.items():
        actual = (features.get(key) or {}).get("shape")
        if actual != shape:
            raise ValueError(
                f"dataset {repo_id!r} has {key} shape {actual}; expected {shape}"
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


def _refresh_cluster_job(job: PolicyTrainingJob) -> PolicyTrainingJob:
    """Refresh a submitted job from Slurm without invalidating it offline."""
    if not job.cluster_job_id:
        return job
    manager = _cluster.ClusterSocketManager()
    try:
        if not manager.status().connected:
            return job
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
    if result.returncode:
        return job

    fields = next(
        (
            line.split("|")
            for line in result.stdout.splitlines()
            if line.split("|", 1)[0] == job.cluster_job_id
        ),
        None,
    )
    if fields is None or len(fields) < 3:
        return job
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
    if state is None:
        return job
    terminal = state in {"succeeded", "failed"}
    try:
        returncode = int(fields[2].split(":", 1)[0]) if terminal else None
    except ValueError:
        returncode = 0 if state == "succeeded" else 1
    if state == job.state and returncode == job.returncode:
        return job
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
    _write_job(refreshed)
    return refreshed


def _record_jobs() -> dict[str, PolicyTrainingJob]:
    jobs: dict[str, PolicyTrainingJob] = {}
    for path in _history_root().glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            job = _job_from_payload(payload, path)
        except Exception:  # noqa: BLE001 - one bad record must not hide history
            continue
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


def _history_unlocked() -> list[PolicyTrainingJob]:
    jobs = _record_jobs()
    _import_legacy_jobs(jobs)
    tracked_ids: set[str] = set()
    for tracked in _JOBS.values():
        job = _refresh_tracked(tracked)
        jobs[job.job_id] = job
        tracked_ids.add(job.job_id)
    for job_id, job in tuple(jobs.items()):
        if job.backend == "cluster":
            if job.running:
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


def history() -> list[PolicyTrainingJob]:
    """All known jobs, newest first, including records from prior dashboards."""
    with _LOCK:
        return _history_unlocked()


def status(repo_id: str) -> PolicyTrainingJob | None:
    """Return the newest persisted training job for ``repo_id``."""
    return next((job for job in history() if job.repo_id == repo_id), None)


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
        _cluster_value("DFC_CLUSTER_GPU_TYPE", DEFAULT_CLUSTER_GPU_TYPE),
        r"[A-Za-z0-9_.-]+",
    )
    walltime = _safe_remote_value(
        "Slurm walltime",
        _cluster_value("DFC_CLUSTER_WALLTIME", DEFAULT_CLUSTER_WALLTIME),
        r"(?:[0-9]+-)?[0-9]{1,2}:[0-5][0-9]:[0-5][0-9]",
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
    _validate_dataset(dataset_root, ds.repo_id)
    manager = _cluster.ClusterSocketManager()
    cluster_status = manager.status()
    if not cluster_status.connected:
        raise RuntimeError(
            "training cluster is not connected; use the Cluster Connect control "
            f"first ({cluster_status.detail})"
        )
    if not _TRAIN_SCRIPT.is_file():
        raise RuntimeError(f"OpenPI DFC training script not found: {_TRAIN_SCRIPT}")

    with _LOCK:
        active = next(
            (
                job
                for job in _history_unlocked()
                if job.repo_id == ds.repo_id and job.running
            ),
            None,
        )
        if active is not None:
            identity = active.cluster_job_id or str(active.pid)
            raise RuntimeError(
                f"policy training is already running for {ds.repo_id!r} "
                f"(job {identity})"
            )

        output_dir, log_path = _job_paths(
            ds.repo_id,
            policy,
            config.job_name,
            config.finetune_mode,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        job_id = output_dir.name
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
                    "version": 1,
                    "job_id": job_id,
                    "dataset": ds.repo_id,
                    "local_dataset": str(dataset_root),
                    "cluster_target": manager.target,
                    "remote_job_root": remote_root,
                    "config": asdict(config),
                    "command": list(command),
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
            started_at=_now(),
            record_path=str(record_path),
            detail="Staging dataset and code to the training cluster.",
            backend="cluster",
            cluster_target=manager.target,
            remote_output_dir=remote_output,
            remote_log_path=remote_log,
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
    _validate_dataset(dataset_root, ds.repo_id)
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
        current = _JOBS.get(ds.repo_id)
        if current is not None and current.process.poll() is None:
            raise RuntimeError(
                f"policy training is already running for {ds.repo_id!r} "
                f"(PID {current.job.pid})"
            )
        persisted = next(
            (
                job
                for job in _history_unlocked()
                if job.repo_id == ds.repo_id and job.running
            ),
            None,
        )
        if persisted is not None:
            raise RuntimeError(
                f"policy training is already running for {ds.repo_id!r} "
                f"(PID {persisted.pid})"
            )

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
        _JOBS[ds.repo_id] = _TrackedJob(job=job, process=process)
        return job


def launch(ds, config: PolicyTrainingConfig | None = None) -> PolicyTrainingJob:
    """Launch using the configured backend; cluster submission is the default."""
    backend = os.environ.get("DFC_TRAIN_BACKEND", DEFAULT_TRAIN_BACKEND).strip().lower()
    if backend == "cluster":
        return _launch_cluster(ds, config)
    if backend == "local":
        return _launch_local(ds, config)
    raise ValueError(
        f"unknown DFC_TRAIN_BACKEND {backend!r}; choose 'cluster' or 'local'"
    )
