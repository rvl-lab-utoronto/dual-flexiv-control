"""Policy-training launch, persistence, and dashboard integration tests."""

from __future__ import annotations

import contextlib
from dataclasses import replace
import itertools
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


def _make_complete_checkpoint(path: Path) -> Path:
    params = path / "params"
    params.mkdir(parents=True)
    (path / "_CHECKPOINT_METADATA").write_text("{}")
    (params / "_METADATA").write_text("{}")
    (params / "manifest.ocdbt").write_text("manifest")
    return path


def _make_complete_cosmos_checkpoint(path: Path) -> Path:
    model = path / "model"
    model.mkdir(parents=True)
    (model / ".metadata").write_text("metadata")
    (model / "__0_0.distcp").write_bytes(b"model")
    (path / "config.yaml").write_text("model: {}\n")
    return path


def test_pulled_policy_uses_newest_checkpoint_and_matching_job_config(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output = tmp_path / "outputs" / "trained"
    old_checkpoint = output / "checkpoints" / "config" / "run" / "100"
    checkpoint = output / "checkpoints" / "config" / "run" / "200"
    _make_complete_checkpoint(old_checkpoint)
    _make_complete_checkpoint(checkpoint)
    norm_stats = output / "assets" / "config" / "dual_flexiv" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    openpi_root = tmp_path / "openpi"
    python = openpi_root / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    calls = []

    class Process:
        pid = 4321
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout):
            assert timeout == 5
            return self.returncode

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    job = training.PolicyTrainingJob(
        job_id="trained",
        repo_id="dfc/current",
        policy_type="pi0",
        policy_label="OpenPI π0 Base",
        pid=0,
        output_dir=str(output),
        log_path=str(output.with_suffix(".log")),
        command=(),
        config=training.PolicyTrainingConfig(
            finetune_mode="full",
            masked_cameras=("wrist_right",),
            masked_proprio=("left",),
        ),
        returncode=0,
        state="succeeded",
        started_at="2026-08-31T12:00:00-04:00",
    )
    training._SERVERS.clear()
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
    monkeypatch.setattr(training, "_port_available", lambda _port: True)
    readiness_checks = []
    monkeypatch.setattr(
        training,
        "_wait_for_policy_server_ready",
        lambda process, port: readiness_checks.append((process.pid, port)),
    )
    monkeypatch.setattr(training.subprocess, "Popen", popen)

    try:
        policy = training.pull_policy(job)
        server = training.launch_pulled_policy_server(
            policy, port=8123, server_type="openpi_rtc"
        )
        assert training._server_record_path(policy.policy_id).is_file()
        assert training.local_policy_server_status(policy.policy_id) == server
        assert training.stop_local_policy_server(policy.policy_id) is True
    finally:
        training._SERVERS.clear()

    assert training.pulled_policies() == [policy]
    assert Path(policy.record_path).parent == tmp_path / "outputs" / "policies"
    assert policy.source_job_id == job.job_id
    assert server.checkpoint == str(checkpoint)
    assert server.norm_stats == str(norm_stats)
    assert server.port == 8123
    assert server.server_type == "openpi_rtc"
    assert readiness_checks == [(4321, 8123)]
    command, kwargs = calls[0]
    assert command[command.index("--checkpoint") + 1] == str(checkpoint)
    assert command[command.index("--norm-stats") + 1] == str(norm_stats)
    assert command[command.index("--model-type") + 1] == "pi0"
    assert command[command.index("--output-space") + 1] == "qpos"
    assert command[command.index("--finetune-mode") + 1] == "full"
    assert command[command.index("--camera-keys") + 1] == "static_left,wrist_left"
    assert command[command.index("--masked-proprio") + 1] == "left"
    assert command[command.index("--port") + 1] == "8123"
    assert "--rtc" in command
    assert command[command.index("--rtc-execution-horizon") + 1] == "10"
    assert command[command.index("--rtc-max-guidance-weight") + 1] == "10.0"
    assert command[command.index("--rtc-prefix-attention-schedule") + 1] == "exp"
    assert kwargs["cwd"] == str(openpi_root)
    assert kwargs["start_new_session"] is True


def test_policy_server_is_recovered_after_in_memory_registry_is_lost(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    checkpoint = output_root / "checkpoint" / "1000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = output_root / "assets" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    policy = training.PulledPolicy(
        policy_id="persistent-policy",
        source_job_id="training-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(checkpoint.resolve()),
        norm_stats=str(norm_stats.resolve()),
        config=training.PolicyTrainingConfig(),
        pulled_at="2026-09-01T01:00:00-04:00",
        record_path=str(output_root / "policies" / "persistent-policy.json"),
    )
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    training._write_policy(policy)
    pid = 2600147
    command = (
        "/home/flexiv/openpi/.venv/bin/python",
        str(
            training._REPO_ROOT
            / "deploy"
            / "openpi_dfc"
            / "serve_dfc_policy.py"
        ),
        "--checkpoint",
        policy.checkpoint,
        "--norm-stats",
        policy.norm_stats,
        "--model-type",
        "pi05",
        "--finetune-mode",
        "lora",
        "--port",
        "8000",
    )
    monkeypatch.setattr(
        training, "_iter_process_commands", lambda: iter(((pid, command),))
    )
    monkeypatch.setattr(
        training,
        "_read_process_command",
        lambda candidate: command if candidate == pid else (),
    )
    training._SERVERS.clear()

    try:
        recovered = training.local_policy_server_status(policy.policy_id)
        assert recovered is not None
        assert recovered.running is True
        assert recovered.pid == pid
        assert recovered.port == 8000
        assert training._server_record_path(policy.policy_id).is_file()

        # A second registry loss recovers from the durable record without a scan.
        training._SERVERS.clear()
        monkeypatch.setattr(
            training, "_iter_process_commands", lambda: iter(())
        )
        assert training.local_policy_server_status(policy.policy_id) == recovered

        openpi_root = tmp_path / "openpi"
        python = openpi_root / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.touch()
        monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
        with pytest.raises(RuntimeError, match="already running on port 8000"):
            training.launch_pulled_policy_server(policy, port=8000)
    finally:
        training._SERVERS.clear()


def test_pull_policy_accepts_checkpoint_from_running_local_job(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output = tmp_path / "outputs" / "active"
    checkpoint = output / "checkpoints" / "config" / "run" / "14000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = output / "assets" / "config" / "dual_flexiv" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    job = training.PolicyTrainingJob(
        job_id="active",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=123,
        output_dir=str(output),
        log_path=str(output.with_suffix(".log")),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="running",
        started_at="2026-08-31T18:47:22-04:00",
    )
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "outputs"))

    policy = training.pull_policy(job)

    assert policy.checkpoint == str(checkpoint)
    assert policy.source_job_id == "active"
    assert training.pulled_policy_available(policy) is True


def test_delete_cluster_policy_removes_shelf_record_and_downloaded_mirror(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    job_root = output_root / "cluster-job"
    artifact_root = job_root / "cluster_output"
    checkpoint = artifact_root / "checkpoints" / "config" / "run" / "1000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = artifact_root / "assets" / "config" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    source_marker = job_root / "manifest.json"
    source_marker.write_text("{}")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    record_path = output_root / "policies" / "cluster-job.json"
    policy = training.PulledPolicy(
        policy_id="cluster-job",
        source_job_id="cluster-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(checkpoint),
        norm_stats=str(norm_stats),
        config=training.PolicyTrainingConfig(),
        pulled_at="2026-09-01T01:00:00-04:00",
        source_backend="cluster",
        record_path=str(record_path),
    )
    training._write_policy(policy)
    server_log = output_root / "policies" / "cluster-job.server-8000.log"
    server_log.write_text("stopped")

    training.delete_pulled_policy(policy)

    assert not artifact_root.exists()
    assert not record_path.exists()
    assert not server_log.exists()
    assert source_marker.is_file()
    assert training.pulled_policies() == []


def test_delete_local_policy_preserves_source_training_artifacts(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    checkpoint = output_root / "local-job" / "checkpoints" / "1000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = output_root / "local-job" / "assets" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    record_path = output_root / "policies" / "local-job.json"
    policy = training.PulledPolicy(
        policy_id="local-job",
        source_job_id="local-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(checkpoint),
        norm_stats=str(norm_stats),
        config=training.PolicyTrainingConfig(),
        pulled_at="2026-09-01T01:00:00-04:00",
        source_backend="local",
        record_path=str(record_path),
    )
    training._write_policy(policy)

    training.delete_pulled_policy(policy)

    assert not record_path.exists()
    assert (checkpoint / "params").is_dir()
    assert norm_stats.is_file()


def test_delete_cluster_policy_can_reclaim_mirror_in_background(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    artifact_root = output_root / "cluster-job" / "cluster_output"
    checkpoint = artifact_root / "checkpoints" / "config" / "run" / "1000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = artifact_root / "assets" / "config" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    record_path = output_root / "policies" / "cluster-job.json"
    policy = training.PulledPolicy(
        policy_id="cluster-job",
        source_job_id="cluster-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(checkpoint),
        norm_stats=str(norm_stats),
        config=training.PolicyTrainingConfig(),
        pulled_at="2026-09-01T01:00:00-04:00",
        source_backend="cluster",
        record_path=str(record_path),
    )
    training._write_policy(policy)
    deletion_started = threading.Event()
    allow_deletion = threading.Event()
    deleted_paths = []

    def slow_rmtree(path):
        deleted_paths.append(Path(path))
        deletion_started.set()
        assert allow_deletion.wait(timeout=5)

    monkeypatch.setattr(training.shutil, "rmtree", slow_rmtree)
    training.delete_pulled_policy(policy, background_artifacts=True)

    assert deletion_started.wait(timeout=5)
    assert not artifact_root.exists()
    assert not record_path.exists()
    assert len(deleted_paths) == 1
    assert deleted_paths[0].parent == artifact_root.parent
    assert deleted_paths[0].name.startswith(training._POLICY_DELETION_PREFIX)
    allow_deletion.set()
    for thread in tuple(training._POLICY_DELETION_THREADS.values()):
        thread.join(timeout=5)


def test_delete_policy_rejects_active_server_and_unsafe_artifact_root(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    outside = tmp_path / "outside" / "cluster_output"
    checkpoint = outside / "checkpoints" / "1000"
    _make_complete_checkpoint(checkpoint)
    norm_stats = outside / "assets" / "norm_stats.json"
    norm_stats.parent.mkdir(parents=True)
    norm_stats.write_text("{}")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    policy = training.PulledPolicy(
        policy_id="unsafe",
        source_job_id="unsafe",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(checkpoint),
        norm_stats=str(norm_stats),
        config=training.PolicyTrainingConfig(),
        pulled_at="2026-09-01T01:00:00-04:00",
        source_backend="cluster",
        record_path=str(output_root / "policies" / "unsafe.json"),
    )
    training._write_policy(policy)
    monkeypatch.setattr(
        training,
        "local_policy_server_status",
        lambda _policy_id: SimpleNamespace(running=True),
    )
    with pytest.raises(RuntimeError, match="stop the local policy server"):
        training.delete_pulled_policy(policy)

    monkeypatch.setattr(
        training,
        "local_policy_server_status",
        lambda _policy_id: None,
    )
    with pytest.raises(ValueError, match="outside a job's cluster_output"):
        training.delete_pulled_policy(policy)
    assert (checkpoint / "params").is_dir()
    assert Path(policy.record_path).is_file()


def test_policy_shelf_repairs_partial_checkpoint_to_newest_complete_snapshot(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    artifact_root = output_root / "cluster-job" / "cluster_output"
    complete = _make_complete_checkpoint(
        artifact_root / "checkpoints" / "config" / "run" / "20000"
    )
    complete_stats = complete / "assets" / "dual_flexiv" / "norm_stats.json"
    complete_stats.parent.mkdir(parents=True)
    complete_stats.write_text("{}")
    partial = artifact_root / "checkpoints" / "config" / "run" / "29999"
    (partial / "params").mkdir(parents=True)
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    record_path = output_root / "policies" / "cluster-job.json"
    policy = training.PulledPolicy(
        policy_id="cluster-job",
        source_job_id="cluster-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        checkpoint=str(partial),
        norm_stats=str(complete_stats),
        config=training.PolicyTrainingConfig(num_train_steps=30_000),
        pulled_at="2026-09-01T01:00:00-04:00",
        source_backend="cluster",
        record_path=str(record_path),
    )
    training._write_policy(policy)

    repaired = training.pulled_policies()[0]

    assert training.pulled_policy_available(policy) is False
    assert training.pulled_policy_available(repaired) is True
    assert repaired.checkpoint == str(complete.resolve())
    assert repaired.norm_stats == str(complete_stats.resolve())
    persisted = json.loads(record_path.read_text())
    assert persisted["checkpoint"] == str(complete.resolve())
    assert persisted["norm_stats"] == str(complete_stats.resolve())


def test_launch_trains_on_selected_local_dataset(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_BACKEND", "local")

    dataset_home = tmp_path / "datasets"
    dataset_root = dataset_home / "dfc" / "current"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        """{
            "features": {
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [16]},
                "observation.images.static_left": {
                    "dtype": "video", "shape": [480, 640, 3]
                }
            }
        }"""
    )
    openpi_root = tmp_path / "openpi"
    openpi_python = openpi_root / ".venv" / "bin" / "python"
    openpi_python.parent.mkdir(parents=True)
    openpi_python.touch()
    output_dir = tmp_path / "outputs" / "run"
    log_path = tmp_path / "outputs" / "run.log"
    second_output_dir = tmp_path / "outputs" / "run-two"
    second_log_path = tmp_path / "outputs" / "run-two.log"
    log_path.parent.mkdir()
    calls = []

    class Process:
        def __init__(self, pid):
            self.pid = pid

        def poll(self):
            return None

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process(4320 + len(calls))

    training._JOBS.clear()
    job_paths = iter(
        ((output_dir, log_path), (second_output_dir, second_log_path))
    )
    monkeypatch.setattr(training, "_job_paths", lambda *_args: next(job_paths))
    monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
    monkeypatch.setattr(training.subprocess, "Popen", popen)
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path=str(dataset_root),
        num_episodes=4,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        ),
    )

    try:
        job = training.launch(ds, training.PolicyTrainingConfig(job_name="first"))
        second_job = training.launch(
            ds, training.PolicyTrainingConfig(job_name="second")
        )
        tracked_job_ids = set(training._JOBS)
    finally:
        training._JOBS.clear()

    assert job.pid == 4321
    assert second_job.pid == 4322
    assert tracked_job_ids == {job.job_id, second_job.job_id}
    assert len(calls) == 2
    assert job.policy_type == "pi05"
    assert job.output_dir == str(output_dir)
    runner_command, kwargs = calls[0]
    command = job.command
    assert runner_command[:2] == (
        training.sys.executable,
        str(training._JOB_RUNNER),
    )
    assert tuple(runner_command[runner_command.index("--") + 1 :]) == command
    assert command[:2] == (str(openpi_python), str(training._TRAIN_SCRIPT))
    assert command[command.index("--dataset-repo-id") + 1] == ds.repo_id
    assert command[command.index("--dataset-root") + 1] == str(dataset_root)
    assert command[command.index("--dataset-home") + 1] == str(dataset_home)
    assert command[command.index("--output-dir") + 1] == str(output_dir)
    assert command[command.index("--model-type") + 1] == "pi05"
    assert command[command.index("--base-checkpoint") + 1].endswith("pi05_base")
    assert command[command.index("--finetune-mode") + 1] == "lora"
    assert command[command.index("--gpu-devices") + 1] == "1"
    assert command[command.index("--masked-cameras") + 1] == ""
    assert command[command.index("--masked-proprio") + 1] == ""
    assert "--no-freeze-paligemma-backbone" in command
    assert command[-1] == "--wandb"
    assert kwargs["cwd"] == str(openpi_root)
    assert str(training._REPO_ROOT / "src") in kwargs["env"]["PYTHONPATH"]
    assert str(openpi_root) in kwargs["env"]["PYTHONPATH"]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert kwargs["start_new_session"] is True
    assert log_path.is_file()


def test_launch_honors_selected_base_policy_and_job_options(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_BACKEND", "local")

    dataset_home = tmp_path / "datasets"
    dataset_root = dataset_home / "dfc" / "current"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        """{
            "features": {
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [16]},
                "observation.images.static_left": {
                    "dtype": "video", "shape": [480, 640, 3]
                }
            }
        }"""
    )
    openpi_root = tmp_path / "openpi"
    openpi_python = openpi_root / ".venv" / "bin" / "python"
    openpi_python.parent.mkdir(parents=True)
    openpi_python.touch()
    output_dir = tmp_path / "outputs" / "run"
    log_path = tmp_path / "outputs" / "run.log"
    log_path.parent.mkdir()
    calls = []

    class Process:
        pid = 5432

        def poll(self):
            return None

    monkeypatch.setattr(
        training,
        "_job_paths",
        lambda *_args: (output_dir, log_path),
    )
    monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
    monkeypatch.setattr(
        training.subprocess,
        "Popen",
        lambda command, **kwargs: calls.append((command, kwargs)) or Process(),
    )
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path=str(dataset_root),
        num_episodes=4,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
        ),
    )
    config = training.PolicyTrainingConfig(
        base_policy="pi0_base",
        output_space="end_effector",
        base_checkpoint="/models/pi0_custom",
        num_train_steps=12_345,
        batch_size=4,
        finetune_mode="full",
        gpu_devices=2,
        masked_cameras=("wrist_right",),
        masked_proprio=("left",),
        freeze_paligemma_backbone=True,
        job_name="cube run",
        wandb_enabled=True,
    )

    training._JOBS.clear()
    try:
        job = training.launch(ds, config)
    finally:
        training._JOBS.clear()

    runner_command, kwargs = calls[0]
    command = job.command
    assert tuple(runner_command[runner_command.index("--") + 1 :]) == command
    assert job.policy_type == "pi0"
    assert job.policy_label == "OpenPI π0 Base"
    assert job.config.job_name == "cube-run"
    assert job.config == replace(config, job_name="cube-run")
    assert command[command.index("--model-type") + 1] == "pi0"
    assert command[command.index("--output-space") + 1] == "end_effector"
    assert command[command.index("--base-checkpoint") + 1] == "/models/pi0_custom"
    assert command[command.index("--num-train-steps") + 1] == "12345"
    assert command[command.index("--batch-size") + 1] == "4"
    assert command[command.index("--finetune-mode") + 1] == "full"
    assert command[command.index("--gpu-devices") + 1] == "2"
    assert command[command.index("--masked-cameras") + 1] == "wrist_right"
    assert command[command.index("--masked-proprio") + 1] == "left"
    assert "--freeze-paligemma-backbone" in command
    assert command[-1] == "--wandb"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_resume_local_job_reuses_output_and_adds_resume_flag(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    output_dir = tmp_path / "outputs" / "local-run"
    output_dir.mkdir(parents=True)
    log_path = output_dir.with_suffix(".log")
    log_path.write_text("Saving checkpoint at step 1000\n")
    record_path = tmp_path / "outputs" / "history" / "local-run.json"
    openpi_root = tmp_path / "openpi"
    openpi_root.mkdir()
    calls = []

    class Process:
        pid = 6543

        @staticmethod
        def poll():
            return None

    monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
    monkeypatch.setattr(
        training.subprocess,
        "Popen",
        lambda command, **kwargs: calls.append((command, kwargs)) or Process(),
    )
    job = training.PolicyTrainingJob(
        job_id="local-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=111,
        output_dir=str(output_dir),
        log_path=str(log_path),
        command=("openpi-python", "train_dfc_policy.py", "--wandb"),
        config=training.PolicyTrainingConfig(gpu_devices=1),
        returncode=1,
        state="failed",
        started_at="2026-09-01T12:00:00-04:00",
        finished_at="2026-09-01T13:00:00-04:00",
        record_path=str(record_path),
    )

    training._JOBS.clear()
    try:
        resumed = training.resume(job)
        tracked = training._JOBS[job.job_id]
    finally:
        training._JOBS.clear()

    assert resumed.state == "running"
    assert resumed.pid == 6543
    assert resumed.finished_at is None
    assert resumed.command[-1] == "--resume"
    assert resumed.command.count("--resume") == 1
    assert tracked.job == resumed
    runner_command, kwargs = calls[0]
    assert tuple(runner_command[runner_command.index("--") + 1 :]) == (
        "openpi-python",
        "train_dfc_policy.py",
        "--wandb",
        "--resume",
    )
    assert kwargs["cwd"] == str(openpi_root)
    persisted = json.loads(record_path.read_text())
    assert persisted["state"] == "queued"
    assert persisted["finished_at"] is None
    assert persisted["command"][-1] == "--resume"


def test_resume_remote_job_resubmits_same_checkpoint_tree(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    output_dir = tmp_path / "outputs" / "cluster-run"
    output_dir.mkdir(parents=True)
    log_path = output_dir.with_suffix(".log")
    log_path.write_text("Saving checkpoint at step 14000\n")
    record_path = tmp_path / "outputs" / "history" / "cluster-run.json"
    remote_root = "/scratch/jross02/dfc-policy-learning/jobs/cluster-run"
    (output_dir / "manifest.json").write_text(
        json.dumps({"job_id": "cluster-run", "remote_job_id": "5000"})
    )
    remote_calls = []
    transfers = []

    class Manager:
        target = "jross02@killarney.alliancecan.ca"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            remote_calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        training, "_host_manager", lambda *_args, **_kwargs: Manager()
    )
    monkeypatch.setattr(
        training,
        "_rsync_to_cluster",
        lambda manager, sources, destination, **kwargs: transfers.append(
            (sources, destination, kwargs)
        ),
    )
    monkeypatch.setattr(
        training, "_submit_slurm_job", lambda *_args, **_kwargs: "5001"
    )
    job = training.PolicyTrainingJob(
        job_id="cluster-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output_dir),
        log_path=str(log_path),
        command=(
            "/workspace/openpi/.venv/bin/python",
            "/workspace/dfc_job/repo/deploy/openpi_dfc/train_dfc_policy.py",
            "--output-dir",
            "/workspace/dfc_job/output",
            "--wandb",
        ),
        config=training.PolicyTrainingConfig(
            base_checkpoint="gs://openpi-assets/checkpoints/pi05_base",
            job_name="replug",
        ),
        returncode=1,
        state="failed",
        started_at="2026-09-01T12:00:00-04:00",
        finished_at="2026-09-02T12:00:00-04:00",
        record_path=str(record_path),
        backend="cluster",
        training_host="killarney",
        host_executor="slurm",
        cluster_target=Manager.target,
        cluster_job_id="5000",
        remote_output_dir=f"{remote_root}/output",
        remote_log_path=f"{remote_root}/train.log",
        log_synced_at="2026-09-02T12:01:00-04:00",
    )

    resumed = training.resume(job)

    assert resumed.state == "queued"
    assert resumed.returncode is None
    assert resumed.finished_at is None
    assert resumed.cluster_job_id == "5001"
    assert resumed.command[-1] == "--resume"
    assert resumed.remote_output_dir == f"{remote_root}/output"
    assert resumed.log_synced_at == ""
    assert remote_calls == [
        (
            ["mkdir", "-p", f"{remote_root}/repo/deploy/openpi_dfc"],
            {"timeout": 30},
        )
    ]
    assert len(transfers) == 2
    script = (output_dir / "cluster_job.sh").read_text()
    assert "--output-dir /workspace/dfc_job/output" in script
    assert "--resume" in script
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["remote_job_id"] == "5001"
    assert manifest["command"][-1] == "--resume"
    persisted = json.loads(record_path.read_text())
    assert persisted["state"] == "queued"
    assert persisted["cluster_job_id"] == "5001"


def test_resume_rejects_active_and_completed_jobs():
    from dual_flexiv_control.dashboard import training

    base = training.PolicyTrainingJob(
        job_id="run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=1,
        output_dir="/tmp/run",
        log_path="/tmp/run.log",
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="running",
        started_at="2026-09-01T12:00:00-04:00",
    )

    with pytest.raises(ValueError, match="active"):
        training.resume(base)
    with pytest.raises(ValueError, match="completed"):
        training.resume(replace(base, state="succeeded", returncode=0))


def test_cluster_launch_stages_concurrent_jobs_from_same_dataset(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    dataset_root = tmp_path / "datasets" / "dfc" / "current"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        """{
            "features": {
                "observation.state": {"dtype": "float32", "shape": [14]},
                "action": {"dtype": "float32", "shape": [16]},
                "observation.images.static_left": {
                    "dtype": "video", "shape": [480, 640, 3]
                }
            }
        }"""
    )
    output_dir = tmp_path / "outputs" / "cluster-run"
    log_path = tmp_path / "outputs" / "cluster-run.log"
    second_output_dir = tmp_path / "outputs" / "cluster-run-two"
    second_log_path = tmp_path / "outputs" / "cluster-run-two.log"
    remote_calls = []
    transfers = []
    selected_users = []

    class Manager:
        def __init__(self, *, user=None, host=None):
            self.user = user or "jross02"
            self.target = f"{self.user}@{host or 'cluster.example'}"
            selected_users.append(self.user)

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            remote_calls.append((command, kwargs))
            submission_count = sum(
                call[0][0] == "sbatch" for call in remote_calls
            )
            stdout = (
                f"{5044998 + submission_count}\n"
                if command[0] == "sbatch"
                else ""
            )
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setenv("DFC_TRAIN_BACKEND", "cluster")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    job_paths = iter(
        ((output_dir, log_path), (second_output_dir, second_log_path))
    )
    monkeypatch.setattr(training, "_job_paths", lambda *_args: next(job_paths))
    monkeypatch.setattr(
        training,
        "_rsync_to_cluster",
        lambda manager, sources, destination, **kwargs: transfers.append(
            (sources, destination, kwargs)
        ),
    )
    training._JOBS.clear()
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path=str(dataset_root),
        num_episodes=4,
        num_frames=18_000,
        fps=10,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        ),
    )

    job = training.launch(
        ds,
        training.PolicyTrainingConfig(num_train_steps=10, job_name="first"),
        cluster_user="kutyash",
    )
    second_job = training.launch(
        ds,
        training.PolicyTrainingConfig(
            num_train_steps=20,
            gpu_type="h100",
            walltime="3-00:00:00",
            job_name="second",
        ),
        cluster_user="kutyash",
    )

    assert job.backend == "cluster"
    assert job.cluster_target == "kutyash@cluster.example"
    assert selected_users == ["kutyash", "kutyash"]
    assert job.state == "queued"
    assert job.cluster_job_id == "5044999"
    assert second_job.cluster_job_id == "5045000"
    assert job.remote_output_dir.endswith("/cluster-run/output")
    assert second_job.remote_output_dir.endswith("/cluster-run-two/output")
    assert job.dataset_num_episodes == 4
    assert job.dataset_duration_s == 1800
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["dataset_num_episodes"] == 4
    assert manifest["dataset_duration_s"] == 1800
    assert len(transfers) == 6
    assert remote_calls[-1] == (
        ["sbatch", "--parsable", "cluster_job.sh"],
        {
            "cwd": second_job.remote_output_dir.removesuffix("/output"),
            "timeout": 30,
        },
    )
    script = (output_dir / "cluster_job.sh").read_text()
    assert "#SBATCH --time=1-00:00:00" in script
    assert "#SBATCH --gres=gpu:l40s:1" in script
    assert "--num-train-steps 10" in script
    assert "--wandb" in script
    second_script = (second_output_dir / "cluster_job.sh").read_text()
    assert "#SBATCH --time=3-00:00:00" in second_script
    assert "#SBATCH --gres=gpu:h100:1" in second_script
    assert "--num-train-steps 20" in second_script


def test_policy_training_wandb_default_and_explicit_opt_out():
    from dual_flexiv_control.dashboard import training

    policy = training.base_policy(training.DEFAULT_BASE_POLICY)

    default_command = training._cluster_train_command(
        repo_id="dfc/current",
        policy=policy,
        config=training.default_config(),
    )
    disabled_command = training._cluster_train_command(
        repo_id="dfc/current",
        policy=policy,
        config=training.PolicyTrainingConfig(
            base_checkpoint=policy.checkpoint,
            wandb_enabled=False,
        ),
    )

    assert training.PolicyTrainingConfig().wandb_enabled is True
    assert training.PolicyTrainingConfig().freeze_paligemma_backbone is False
    assert "--no-freeze-paligemma-backbone" in default_command
    assert default_command[-1] == "--wandb"
    assert disabled_command[-1] == "--no-wandb"


def test_policy_training_force_conditioning_is_preserved_in_command():
    from dual_flexiv_control.dashboard import training

    policy = training.base_policy(training.DEFAULT_BASE_POLICY)
    checkpoint = "/models/force_vae.pt"
    command = training._cluster_train_command(
        repo_id="dfc/current",
        policy=policy,
        config=training.PolicyTrainingConfig(
            base_checkpoint=policy.checkpoint,
            force_conditioning="raw_adaln",
            force_vae_checkpoint=checkpoint,
        ),
    )

    assert command[command.index("--force-conditioning") + 1] == "raw_adaln"
    assert command[command.index("--force-vae-checkpoint") + 1] == checkpoint
    assert command[-1] == "--wandb"


def test_cluster_history_refreshes_from_slurm(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    record_path = tmp_path / "history" / "cluster-run.json"
    job = training.PolicyTrainingJob(
        job_id="cluster-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "cluster-run"),
        log_path=str(tmp_path / "cluster-run.log"),
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="queued",
        started_at="2026-08-27T01:00:00-04:00",
        record_path=str(record_path),
        backend="cluster",
        cluster_target="jross02@cluster.example",
        cluster_job_id="5044000",
    )
    training._write_job(job)
    selected_targets = []

    class Manager:
        def __init__(self, *, user=None, host=None):
            selected_targets.append((user, host))

        @staticmethod
        def status():
            return SimpleNamespace(connected=True)

        @staticmethod
        def run_login(command, **_kwargs):
            assert command[command.index("-j") + 1] == "5044000"
            return SimpleNamespace(
                returncode=0,
                stdout="5044000|RUNNING|0:0\n",
                stderr="",
            )

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    training._JOBS.clear()

    refreshed = training.history()[0]

    assert refreshed.state == "running"
    assert refreshed.returncode is None
    assert selected_targets == [("jross02", "cluster.example")]
    assert json.loads(record_path.read_text())["state"] == "running"


def test_cluster_history_verifies_unknown_recovered_job(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    record_path = tmp_path / "history" / "recovered.json"
    job = training.PolicyTrainingJob(
        job_id="recovered",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "recovered"),
        log_path=str(tmp_path / "recovered.log"),
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="unknown",
        started_at="2026-08-27T01:00:00-04:00",
        record_path=str(record_path),
        detail=(
            "Recovered cluster job 5044000; its Slurm status has not been "
            "verified."
        ),
        backend="cluster",
        cluster_target="jross02@cluster.example",
        cluster_job_id="5044000",
    )
    training._write_job(job)

    class Manager:
        def __init__(self, *, user=None, host=None):
            assert (user, host) == ("jross02", "cluster.example")

        @staticmethod
        def status():
            return SimpleNamespace(connected=True)

        @staticmethod
        def run_login(command, **_kwargs):
            assert command[command.index("-j") + 1] == "5044000"
            return SimpleNamespace(
                returncode=0,
                stdout="5044000|COMPLETED|0:0\n",
                stderr="",
            )

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    training._JOBS.clear()

    refreshed = training.history()[0]

    assert refreshed.state == "succeeded"
    assert refreshed.returncode == 0
    assert "is completed" in refreshed.detail
    assert json.loads(record_path.read_text())["state"] == "succeeded"


def test_cluster_history_mirrors_terminal_run_log_once(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "cluster-run.log"
    log_path.write_text("Submitted to Slurm.\n")
    record_path = tmp_path / "history" / "cluster-run.json"
    remote_log = "/scratch/jross02/dfc-policy-learning/jobs/cluster-run/train.log"
    job = training.PolicyTrainingJob(
        job_id="cluster-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "cluster-run"),
        log_path=str(log_path),
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(),
        returncode=1,
        state="failed",
        started_at="2026-08-27T01:00:00-04:00",
        finished_at="2026-08-27T02:00:00-04:00",
        record_path=str(record_path),
        backend="cluster",
        cluster_target="jross02@cluster.example",
        cluster_job_id="5044000",
        remote_log_path=remote_log,
    )
    training._write_job(job)
    transfers = []
    selected_targets = []

    class Manager:
        def __init__(self, *, user=None, host=None):
            selected_targets.append((user, host))

        @staticmethod
        def status():
            return SimpleNamespace(connected=True)

    def mirror(_manager, source, destination):
        transfers.append((source, destination))
        destination.write_text("actual Slurm output\ntraining failed\n")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)
    training._JOBS.clear()

    first = training.history()[0]
    second = training.history()[0]

    assert transfers == [(remote_log, log_path)]
    assert selected_targets == [("jross02", "cluster.example")]
    assert log_path.read_text() == "actual Slurm output\ntraining failed\n"
    assert first.log_synced_at
    assert second.log_synced_at == first.log_synced_at
    assert json.loads(record_path.read_text())["log_synced_at"] == first.log_synced_at


def test_history_local_snapshot_skips_cluster_io(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    record_path = tmp_path / "history" / "cluster-run.json"
    job = training.PolicyTrainingJob(
        job_id="cluster-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "cluster-run"),
        log_path=str(tmp_path / "cluster-run.log"),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="running",
        started_at="2026-08-31T01:00:00-04:00",
        record_path=str(record_path),
        backend="cluster",
        cluster_target="jross02@cluster.example",
        cluster_job_id="5044000",
    )
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    training._write_job(job)
    monkeypatch.setattr(
        training._cluster,
        "ClusterSocketManager",
        lambda **_kwargs: pytest.fail("local snapshot attempted cluster I/O"),
    )

    assert training.history(refresh_cluster=False) == [job]


def test_cluster_log_mirror_rejects_unsafe_remote_and_local_paths(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    manager = SimpleNamespace()

    with pytest.raises(ValueError, match="absolute safe path"):
        training._rsync_from_cluster(
            manager,
            "/scratch/job/train.log;touch-pwned",
            output_root / "run.log",
        )
    with pytest.raises(ValueError, match="must be under"):
        training._rsync_from_cluster(
            manager,
            "/scratch/job/train.log",
            tmp_path / "outside.log",
        )


def test_pull_cluster_policy_syncs_with_progress_then_persists_on_policy_shelf(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    output_dir = output_root / "cluster-job"
    job = training.PolicyTrainingJob(
        job_id="cluster-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output_dir),
        log_path=str(output_root / "cluster-job.log"),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=0,
        state="succeeded",
        started_at="2026-08-31T00:00:00-04:00",
        backend="cluster",
        cluster_target="jross02@cluster.example",
        remote_output_dir="/scratch/jross02/jobs/cluster-job/output",
    )
    old_checkpoint = _make_complete_checkpoint(
        output_dir
        / "cluster_output"
        / "checkpoints"
        / "config"
        / "run"
        / "100"
    )
    old_stats = old_checkpoint / "assets" / "dual_flexiv" / "norm_stats.json"
    old_stats.parent.mkdir(parents=True)
    old_stats.write_text("{}")
    transfers = []
    progress_updates = []

    class Manager:
        def __init__(self, *, user=None, host=None):
            assert (user, host) == ("jross02", "cluster.example")

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, *, timeout):
            assert command == [
                "find",
                "/scratch/jross02/jobs/cluster-job/output/checkpoints",
                "-type",
                "f",
                "-name",
                "_CHECKPOINT_METADATA",
                "-print",
            ]
            assert timeout == 60
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "/scratch/jross02/jobs/cluster-job/output/checkpoints/"
                    "config/run/400/_CHECKPOINT_METADATA\n"
                    "/scratch/jross02/jobs/cluster-job/output/checkpoints/"
                    "config/run/900/_CHECKPOINT_METADATA\n"
                    "/scratch/jross02/jobs/cluster-job/output/checkpoints/"
                    "config/run/900.orbax-checkpoint-tmp/"
                    "_CHECKPOINT_METADATA\n"
                ),
                stderr="",
            )

    def mirror(
        _manager,
        source,
        destination,
        *,
        timeout_s,
        progress=None,
        exclude=(),
    ):
        transfers.append((source, destination, timeout_s, exclude))
        if progress is not None:
            progress(
                training.ArtifactTransferProgress(
                    transferred_bytes=512,
                    fraction=0.5,
                    rate="2.00MB/s",
                    elapsed="0:00:01",
                )
            )
        _make_complete_checkpoint(destination)
        stats = destination / "assets" / "dual_flexiv" / "norm_stats.json"
        stats.parent.mkdir(parents=True)
        stats.write_text("{}")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)

    policy = training.pull_policy(job, progress=progress_updates.append)

    assert transfers == [
        (
            "/scratch/jross02/jobs/cluster-job/output/checkpoints/config/run/900/",
            output_dir / "cluster_output" / "checkpoints" / "config" / "run" / "900",
            1800,
            ("/train_state/",),
        )
    ]
    assert policy.checkpoint.endswith("/cluster_output/checkpoints/config/run/900")
    assert policy.source_backend == "cluster"
    assert training.pulled_policies() == [policy]
    assert progress_updates == [
        training.ArtifactTransferProgress(512, 0.5, "2.00MB/s", "0:00:01")
    ]


def test_pull_force_conditioned_policy_localizes_remote_vae_dependency(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    output_dir = output_root / "force-job"
    remote_checkpoint = (
        "/data/james/jobs/force-job/output/checkpoints/config/run/20000"
    )
    remote_force_vae = "/data/james/jobs/force-vae/output/force_vae.pt"
    packaged_remote_force_vae = (
        "/data/james/jobs/force-job/output/assets/force_vae.pt"
    )
    job = training.PolicyTrainingJob(
        job_id="force-job",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output_dir),
        log_path=str(output_root / "force-job.log"),
        command=(),
        config=training.PolicyTrainingConfig(
            force_conditioning="raw_adaln",
            force_vae_checkpoint=remote_force_vae,
        ),
        returncode=0,
        state="succeeded",
        started_at="2026-09-03T12:00:00-04:00",
        backend="remote",
        training_host="borabora",
        cluster_target="james@borabora",
        remote_output_dir="/data/james/jobs/force-job/output",
    )
    transfers = []

    class Manager:
        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, *, timeout):
            if command[0] == "find":
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"{remote_checkpoint}/_CHECKPOINT_METADATA\n",
                    stderr="",
                )
            assert command == ["test", "-f", packaged_remote_force_vae]
            assert timeout == 30
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    def mirror(
        _manager,
        source,
        destination,
        *,
        timeout_s,
        progress=None,
        exclude=(),
    ):
        transfers.append((source, destination, timeout_s, exclude))
        if source.endswith("/"):
            _make_complete_checkpoint(destination)
            stats = destination / "assets" / "dual_flexiv" / "norm_stats.json"
            stats.parent.mkdir(parents=True)
            stats.write_text("{}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"force vae")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    monkeypatch.setattr(
        training, "_host_manager", lambda *_args, **_kwargs: Manager()
    )
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)

    policy = training.pull_policy(job)

    local_force_vae = (
        output_dir
        / "cluster_output"
        / "checkpoints"
        / "config"
        / "run"
        / "20000"
        / "assets"
        / "dual_flexiv"
        / "force_vae.pt"
    )
    assert transfers[-1] == (
        packaged_remote_force_vae,
        local_force_vae,
        600,
        (),
    )
    assert policy.config.force_vae_checkpoint == str(local_force_vae.resolve())
    assert training.pulled_policy_available(policy) is True
    assert training.pulled_policies()[0].config.force_vae_checkpoint == str(
        local_force_vae.resolve()
    )


def test_pull_cosmos_policy_copies_only_model_and_run_config(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    output_dir = output_root / "cosmos-job"
    remote_root = "/data/james/cosmos/output"
    remote_checkpoint = f"{remote_root}/checkpoints/iter_000050000"
    transfers = []
    progress_updates = []

    job = training.PolicyTrainingJob(
        job_id="cosmos-job",
        repo_id="dfc/replug",
        policy_type="cosmos",
        policy_label="Cosmos Policy/Predict2",
        pid=0,
        output_dir=str(output_dir),
        log_path=str(output_root / "cosmos-job.log"),
        command=(),
        config=training.PolicyTrainingConfig(
            job_name="cosmos-policy-replug",
            finetune_mode="full",
        ),
        returncode=0,
        state="succeeded",
        started_at="2026-09-03T18:28:01-04:00",
        backend="remote",
        training_host="borabora",
        cluster_target="james@borabora",
        remote_output_dir=remote_root,
        model_family="cosmos",
    )

    class Manager:
        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, *, timeout):
            assert command == [
                "find",
                f"{remote_root}/checkpoints",
                "-type",
                "f",
                "-path",
                "*/iter_*/model/.metadata",
                "-print",
            ]
            assert timeout == 60
            return SimpleNamespace(
                returncode=0,
                stdout=f"{remote_checkpoint}/model/.metadata\n",
                stderr="",
            )

    def mirror(
        _manager,
        source,
        destination,
        *,
        timeout_s,
        progress=None,
        exclude=(),
    ):
        transfers.append((source, destination, timeout_s, exclude))
        if source.endswith("/model/"):
            _make_complete_cosmos_checkpoint(destination.parent)
            if progress is not None:
                update = training.ArtifactTransferProgress(
                    1024, 0.5, "10.00MB/s", "0:00:01"
                )
                progress(update)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("model: {}\n")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    monkeypatch.setattr(training, "_host_manager", lambda *_a, **_kw: Manager())
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)

    policy = training.pull_policy(
        job,
        checkpoint_step=50_000,
        progress=progress_updates.append,
    )

    checkpoint = (
        output_dir / "cluster_output" / "checkpoints" / "iter_000050000"
    )
    assert transfers == [
        (
            f"{remote_checkpoint}/model/",
            checkpoint / "model",
            1800,
            (),
        ),
        (f"{remote_root}/config.yaml", checkpoint / "config.yaml", 60, ()),
    ]
    assert not (checkpoint / "optim").exists()
    assert policy.checkpoint == str(checkpoint.resolve())
    assert policy.norm_stats == ""
    assert policy.metadata is not None
    assert policy.metadata.model.family == "cosmos"
    assert policy.metadata.checkpoint.format == "torch_distributed_checkpoint"
    assert policy.metadata.checkpoint.step == 50_000
    assert policy.metadata.normalization.format == "cosmos_native"
    assert training.pulled_policy_available(policy)
    assert training.pulled_policies() == [policy]
    assert progress_updates == [
        training.ArtifactTransferProgress(1024, 0.5, "10.00MB/s", "0:00:01")
    ]
    with pytest.raises(RuntimeError, match="Cosmos /act server"):
        training.launch_pulled_policy_server(policy)

    training.delete_pulled_policy(policy)
    assert not (output_dir / "cluster_output").exists()
    assert training.pulled_policies() == []


def test_pull_cluster_policy_reports_checkpoint_rotated_during_transfer(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    job = training.PolicyTrainingJob(
        job_id="rotated-checkpoint",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output_root / "rotated-checkpoint"),
        log_path=str(output_root / "rotated-checkpoint.log"),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="running",
        started_at="2026-09-02T19:00:00-04:00",
        backend="cluster",
        cluster_target="jross02@cluster.example",
        remote_output_dir="/scratch/jross02/jobs/rotated-checkpoint/output",
    )
    checkpoint_path = (
        "/scratch/jross02/jobs/rotated-checkpoint/output/checkpoints/"
        "config/run/2000"
    )

    class Manager:
        ssh_executable = "ssh"
        socket_path = tmp_path / "cluster.sock"
        target = "jross02@cluster.example"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, *, timeout):
            if command[0] == "find":
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"{checkpoint_path}/_CHECKPOINT_METADATA\n",
                    stderr="",
                )
            assert command == [
                "test",
                "-f",
                f"{checkpoint_path}/_CHECKPOINT_METADATA",
            ]
            assert timeout == 15
            return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    monkeypatch.setattr(training, "_host_manager", lambda *_args, **_kwargs: Manager())
    monkeypatch.setattr(
        training,
        "_rsync_from_cluster",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("cluster artifact sync failed: 0 0% 0.00kB/s 0:00:00")
        ),
    )

    with pytest.raises(
        RuntimeError,
        match=r"checkpoint 2000 was deleted by checkpoint rotation.*retry",
    ):
        training.pull_policy(job)


def test_pull_cluster_policy_preserves_rsync_error_when_checkpoint_still_exists(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    output_root = tmp_path / "outputs"
    job = training.PolicyTrainingJob(
        job_id="transfer-failure",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output_root / "transfer-failure"),
        log_path=str(output_root / "transfer-failure.log"),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=0,
        state="succeeded",
        started_at="2026-09-02T19:00:00-04:00",
        backend="cluster",
        cluster_target="jross02@cluster.example",
        remote_output_dir="/scratch/jross02/jobs/transfer-failure/output",
    )
    checkpoint_path = (
        "/scratch/jross02/jobs/transfer-failure/output/checkpoints/config/run/5000"
    )

    class Manager:
        ssh_executable = "ssh"
        socket_path = tmp_path / "cluster.sock"
        target = "jross02@cluster.example"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, *, timeout):
            if command[0] == "find":
                return SimpleNamespace(
                    returncode=0,
                    stdout=f"{checkpoint_path}/_CHECKPOINT_METADATA\n",
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(output_root))
    monkeypatch.setattr(training, "_host_manager", lambda *_args, **_kwargs: Manager())
    monkeypatch.setattr(
        training,
        "_rsync_from_cluster",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("cluster artifact sync failed: connection reset")
        ),
    )

    with pytest.raises(RuntimeError, match="connection reset"):
        training.pull_policy(job)


def test_rsync_progress_parser_reads_overall_transfer_line():
    from dual_flexiv_control.dashboard import training

    update = training._rsync_progress_from_line(
        b"  1,572,864  37%   12.50MB/s    0:00:04 (xfr#3, to-chk=8/12)"
    )

    assert update == training.ArtifactTransferProgress(
        transferred_bytes=1_572_864,
        fraction=0.37,
        rate="12.50MB/s",
        elapsed="0:00:04",
    )


def test_policy_job_history_renders_log_and_outer_wandb_action(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "run.log"
    log_text = (
        "step 1\n"
        "wandb: View run at https://wandb.ai/dfc/openpi/runs/abc123\n"
        "step 2\n"
    )
    log_path.write_text(log_text)
    calls = []
    monkeypatch.setattr(
        app.st,
        "download_button",
        lambda label, **kwargs: calls.append(("download", label, kwargs)),
    )
    monkeypatch.setattr(
        app.st,
        "caption",
        lambda message: calls.append(("caption", message)),
    )
    monkeypatch.setattr(
        app.st,
        "link_button",
        lambda label, url, **kwargs: calls.append(
            ("link", label, url, kwargs)
        ),
    )
    monkeypatch.setattr(
        app.st,
        "code",
        lambda body, **kwargs: calls.append(("code", body, kwargs)),
    )
    job = training.PolicyTrainingJob(
        job_id="run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "run"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=0,
        state="succeeded",
        started_at="2026-08-27T01:00:00-04:00",
        record_path=str(tmp_path / "history" / "run.json"),
    )

    app._render_policy_job_log(job)
    app._render_policy_job_wandb_link(job)

    download = calls[0]
    assert download[0:2] == ("download", "Download run log")
    assert download[2]["data"]() == log_text.encode()
    assert download[2]["file_name"] == "run.log"
    assert calls[-1][0:3] == (
        "link",
        "Open in W&B",
        "https://wandb.ai/dfc/openpi/runs/abc123",
    )
    assert calls[-1][3]["disabled"] is False
    assert [call[0] for call in calls[:-1]] == ["download", "caption", "code"]
    code = calls[-2]
    assert code[0:2] == ("code", log_text)
    assert code[2]["language"] == "text"
    assert code[2]["height"] <= app.POLICY_JOB_LOG_MAX_HEIGHT_PX


def test_exited_policy_server_renders_and_downloads_its_log(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import app

    log_path = tmp_path / "policy.server-8000.log"
    log_text = "Loading checkpoint\nTraceback: failed to start server\n"
    log_path.write_text(log_text)
    calls = []
    monkeypatch.setattr(
        app.st,
        "download_button",
        lambda label, **kwargs: calls.append(("download", label, kwargs)),
    )
    monkeypatch.setattr(
        app.st,
        "caption",
        lambda message: calls.append(("caption", message)),
    )
    monkeypatch.setattr(
        app.st,
        "code",
        lambda body, **kwargs: calls.append(("code", body, kwargs)),
    )
    server = SimpleNamespace(job_id="policy", log_path=str(log_path))

    app._render_policy_server_log(server)

    download = calls[0]
    assert download[0:2] == ("download", "Download server log")
    assert download[2]["data"]() == log_text.encode()
    assert download[2]["file_name"] == log_path.name
    assert calls[1][0] == "caption"
    assert calls[1][1].startswith("Server log preview · ")
    code = calls[-1]
    assert code[0:2] == ("code", log_text)
    assert code[2]["language"] == "text"
    assert code[2]["height"] <= app.POLICY_JOB_LOG_MAX_HEIGHT_PX


def test_wandb_run_url_is_gated_by_job_config(tmp_path):
    from dataclasses import replace

    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "wandb.log"
    log_path.write_text(
        "wandb: View run at https://wandb.ai/dfc/openpi/runs/run-42\n"
    )
    job = training.PolicyTrainingJob(
        job_id="wandb",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(wandb_enabled=True),
        returncode=0,
        state="succeeded",
        started_at="2026-08-31T00:00:00-04:00",
    )

    assert training.wandb_run_url(job) == (
        "https://wandb.ai/dfc/openpi/runs/run-42"
    )
    assert training.wandb_run_url(
        replace(
            job,
            config=replace(job.config, wandb_enabled=False),
        )
    ) == ""


def test_training_progress_uses_latest_openpi_log_entry(tmp_path):
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "train.log"
    log_path.write_text(
        "Progress on: 999it/20.0kit rate:1.2s/it\n"
        "Saving checkpoint at step 13000\n"
        "Progress on: 13.6kit/20.0kit rate:1.2s/it "
        "remaining:1:23:45\n"
    )
    job = training.PolicyTrainingJob(
        job_id="progress",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(num_train_steps=20_000),
        returncode=None,
        state="running",
        started_at="2026-08-31T00:00:00-04:00",
    )

    assert training.training_progress(job) == training.TrainingProgress(
        current_step=13_600,
        total_steps=20_000,
        approximate=True,
        remaining_seconds=5_025,
        steps_per_second=1 / 1.2,
    )


def test_training_progress_handles_startup_checkpoint_and_success(tmp_path):
    from dataclasses import replace

    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "train.log"
    log_path.write_text("Progress on: -/20000 rate:- remaining:?\n")
    job = training.PolicyTrainingJob(
        job_id="progress",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(num_train_steps=20_000),
        returncode=None,
        state="running",
        started_at="2026-08-31T00:00:00-04:00",
    )

    assert training.training_progress(job) == training.TrainingProgress(0, 20_000)
    log_path.write_text("Saving checkpoint at step 14000\n")
    assert training.training_progress(job) == training.TrainingProgress(
        14_000, 20_000
    )
    assert training.training_progress(
        replace(job, state="succeeded", returncode=0)
    ) == training.TrainingProgress(20_000, 20_000)


def test_cosmos_training_progress_reads_iteration_rate_and_loss(tmp_path):
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "cosmos.log"
    log_path.write_text(
        "[09-03 03:03:56|INFO|iter_speed.py] 18127 : iter_speed "
        "3.17 seconds per iteration | Loss: 0.0831\n"
        "[09-03 03:04:00|INFO|iter_speed.py] 18128 : iter_speed "
        "3.14 seconds per iteration | Loss: 0.1699\n"
    )
    job = training.PolicyTrainingJob(
        job_id="cosmos",
        repo_id="dfc/replug",
        policy_type="cosmos",
        policy_label="Cosmos Policy/Predict2",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(num_train_steps=50_000),
        returncode=None,
        state="running",
        started_at="2026-09-02T13:53:40-04:00",
        model_family="cosmos",
    )

    progress = training.training_progress(job)

    assert progress is not None
    assert progress.current_step == 18_128
    assert progress.total_steps == 50_000
    assert progress.steps_per_second == pytest.approx(1 / 3.14)
    assert progress.remaining_seconds == round((50_000 - 18_128) * 3.14)
    assert progress.loss == pytest.approx(0.1699)


def test_cosmos_training_progress_uses_newer_resume_checkpoint(tmp_path):
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "cosmos-resume.log"
    log_path.write_text(
        "[09-03 03:04:00|INFO|iter_speed.py] 18128 : iter_speed "
        "3.14 seconds per iteration | Loss: 0.1699\n"
        "[09-03 18:30:04|CRITICAL|dcp.py] Resuming ckpt "
        "/data/output/checkpoints/iter_000015000 with keys: ['model']\n"
    )
    job = training.PolicyTrainingJob(
        job_id="cosmos",
        repo_id="dfc/replug",
        policy_type="cosmos",
        policy_label="Cosmos Policy/Predict2",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log_path),
        command=(),
        config=training.PolicyTrainingConfig(num_train_steps=50_000),
        returncode=None,
        state="running",
        started_at="2026-09-02T13:53:40-04:00",
        model_family="cosmos",
    )

    assert training.training_progress(job) == training.TrainingProgress(
        15_000, 50_000
    )

    with log_path.open("a") as log:
        log.write(
            "[09-03 18:32:18|INFO|iter_speed.py] Iteration 15002: "
            "Hit counter: 2/5 | Loss: 0.1509 | Time: 15.08s\n"
        )
    assert training.training_progress(job) == training.TrainingProgress(
        15_002, 50_000, loss=pytest.approx(0.1509)
    )


def test_register_remote_service_job_mirrors_and_polls_systemd(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    calls = []

    class Manager:
        target = "james@borabora"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    "ActiveState=failed\nSubState=failed\nResult=exit-code\n"
                    "ExecMainStatus=1\n"
                ),
                stderr="",
            )

    def mirror(_manager, source, destination):
        assert source == "/data/cosmos/train.log"
        destination.write_text(
            "Saved checkpoint to /data/cosmos/checkpoints/iter_000015000\n"
            "[09-03 03:04:00|INFO|iter_speed.py] 18128 : iter_speed "
            "3.14 seconds per iteration | Loss: 0.1699\n"
        )

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(training, "_host_manager", lambda *_a, **_kw: Manager())
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)

    job = training.register_remote_service_job(
        repo_id="dfc/replug",
        job_name="cosmos-policy-replug",
        policy_type="cosmos",
        policy_label="Cosmos Policy/Predict2",
        model_family="cosmos",
        output_space="qpos",
        num_train_steps=50_000,
        training_host="borabora",
        cluster_user="james",
        remote_service="cosmos-policy-replug.service",
        remote_output_dir="/data/cosmos/output",
        remote_log_path="/data/cosmos/train.log",
        dataset_num_episodes=70,
        dataset_duration_s=1299.0,
    )

    assert job.state == "failed"
    assert job.returncode == 1
    assert job.model_family == "cosmos"
    assert job.remote_service == "cosmos-policy-replug.service"
    assert job.cluster_target == "james@borabora"
    assert Path(job.log_path).is_file()
    assert training.training_progress(job).current_step == 18_128
    payload = json.loads(Path(job.record_path).read_text())
    assert payload["policy_artifact"]["model"]["family"] == "cosmos"
    assert calls[0][0][:4] == [
        "systemctl",
        "--user",
        "show",
        "cosmos-policy-replug.service",
    ]


def test_resume_remote_service_uses_registered_unit(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    record = tmp_path / "history" / "cosmos.json"
    log = tmp_path / "cosmos.log"
    log.write_text("Saved checkpoint to /checkpoints/iter_000015000\n")
    calls = []

    class Manager:
        target = "james@borabora"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(training, "_host_manager", lambda *_a, **_kw: Manager())
    job = training.PolicyTrainingJob(
        job_id="cosmos",
        repo_id="dfc/replug",
        policy_type="cosmos",
        policy_label="Cosmos Policy/Predict2",
        pid=0,
        output_dir=str(tmp_path / "output"),
        log_path=str(log),
        command=(
            "systemctl",
            "--user",
            "start",
            "cosmos-policy-replug.service",
        ),
        config=training.PolicyTrainingConfig(num_train_steps=50_000),
        returncode=1,
        state="failed",
        started_at="2026-09-02T13:53:40-04:00",
        finished_at="2026-09-03T03:05:25-04:00",
        record_path=str(record),
        backend="remote",
        training_host="borabora",
        cluster_target="james@borabora",
        cluster_job_id="cosmos-policy-replug.service",
        remote_output_dir="/data/cosmos/output",
        remote_log_path="/data/cosmos/train.log",
        model_family="cosmos",
        remote_service="cosmos-policy-replug.service",
    )

    resumed = training.resume(job)

    assert resumed.state == "queued"
    assert resumed.returncode is None
    assert resumed.finished_at is None
    assert calls == [
        (
            [
                "systemctl",
                "--user",
                "reset-failed",
                "cosmos-policy-replug.service",
            ],
            {"timeout": 10},
        ),
        (
            [
                "systemctl",
                "--user",
                "start",
                "cosmos-policy-replug.service",
            ],
            {"timeout": 30},
        ),
    ]
    assert json.loads(record.read_text())["state"] == "queued"


def test_policy_job_progress_renders_step_and_eta(monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    calls = []
    job = SimpleNamespace(
        log_path="/tmp/policy-progress.log",
        state="running",
        running=True,
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.setattr(
        training,
        "training_progress",
        lambda _job: training.TrainingProgress(
            13_600,
            20_000,
            True,
            remaining_seconds=3_600,
            steps_per_second=0.8,
        ),
    )
    monkeypatch.setattr(
        app,
        "_policy_eta_text",
        lambda _job, _progress: "ETA Sep 1, 01:30 EDT",
    )
    monkeypatch.setattr(
        app,
        "_policy_checkpoint_steps",
        lambda _job: (5_000, 10_000, 13_000),
    )
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )

    app._render_policy_job_progress(job)

    assert len(calls) == 1
    body, kwargs = calls[0]
    assert "Step ≈13,600 / 20,000" in body
    assert "ETA Sep 1, 01:30 EDT" in body
    assert "height:0.8rem" in body
    assert "width:68.000%;height:100%" in body
    assert "left:25.000%;" in body
    assert "background:#22c55e" in body
    assert "background:linear-gradient(90deg,#2563eb,#3b82f6)" in body
    assert 'title="Checkpoint 10,000"' in body
    assert ">13k</span>" in body
    assert kwargs == {"unsafe_allow_html": True}


def test_finished_policy_job_progress_bar_is_green(monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    calls = []
    job = SimpleNamespace(
        log_path="/tmp/completed-policy-progress.log",
        state="succeeded",
        running=False,
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.setattr(
        training,
        "training_progress",
        lambda _job: training.TrainingProgress(20_000, 20_000),
    )
    monkeypatch.setattr(app, "_policy_checkpoint_steps", lambda _job: (20_000,))
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )

    app._render_policy_job_progress(job)

    assert "background:linear-gradient(90deg,#16a34a,#22c55e)" in calls[0][0]


def test_active_checkpoint_download_fills_gold_toward_target_step(monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import policy_pulls
    from dual_flexiv_control.dashboard import training

    calls = []
    job = SimpleNamespace(
        job_id="active-download",
        log_path="/tmp/active-download.log",
        state="running",
        running=True,
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.setattr(
        training,
        "training_progress",
        lambda _job: training.TrainingProgress(14_000, 20_000),
    )
    monkeypatch.setattr(
        app, "_policy_checkpoint_steps", lambda _job: (5_000, 10_000)
    )
    monkeypatch.setattr(
        app._policy_pulls,
        "status",
        lambda _job_id: policy_pulls.PolicyPullStatus(
            job_id="active-download",
            state="running",
            started_at="2026-09-01T12:00:00-04:00",
            transferred_bytes=1_572_864,
            fraction=0.5,
            rate="12.50MB/s",
            elapsed="0:00:04",
        ),
    )
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )

    app._render_policy_job_progress(job)

    body = calls[0][0]
    assert "Downloading checkpoint 10,000 · 50%" in body
    assert "1.5 MB · 12.50MB/s · 0:00:04 elapsed" in body
    # The transfer is half complete and targets the halfway checkpoint, so the
    # gold overlay covers one quarter of the complete training scale.
    assert 'class="dfc-policy-download-fill"' in body
    assert "width:25.000%;height:100%" in body
    assert "background:linear-gradient(90deg,#ca8a04,#facc15)" in body
    assert 'title="Checkpoint 10,000">' in body


def test_downloaded_intermediate_checkpoint_is_partial_gold_with_gold_marker(
    monkeypatch,
):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    calls = []
    job = SimpleNamespace(
        job_id="downloaded-intermediate",
        log_path="/tmp/downloaded-intermediate.log",
        state="running",
        running=True,
        started_at="2026-08-31T18:30:00-04:00",
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.setattr(
        training,
        "training_progress",
        lambda _job: training.TrainingProgress(
            14_000,
            20_000,
            remaining_seconds=3_600,
            steps_per_second=0.75,
        ),
    )
    monkeypatch.setattr(
        app, "_policy_checkpoint_steps", lambda _job: (5_000, 10_000, 14_000)
    )
    monkeypatch.setattr(app._policy_pulls, "status", lambda _job_id: None)
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )

    app._render_policy_job_progress(
        job,
        downloaded_policy=True,
        downloaded_checkpoint_step=10_000,
    )

    body = calls[0][0]
    assert "Step 14,000 / 20,000" in body
    assert "gradient steps/s" in body
    assert "Policy available locally" not in body
    assert "width:50.000%;height:100%" in body
    assert "background:#facc15" in body
    assert 'title="Checkpoint 10,000 · downloaded">' in body
    assert 'title="Checkpoint 14,000">' in body


def test_downloaded_final_policy_has_full_gold_bar(monkeypatch):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    calls = []
    job = SimpleNamespace(
        job_id="downloaded-final",
        log_path="/tmp/downloaded-final.log",
        state="succeeded",
        running=False,
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.setattr(
        training,
        "training_progress",
        lambda _job: training.TrainingProgress(20_000, 20_000),
    )
    monkeypatch.setattr(app, "_policy_checkpoint_steps", lambda _job: (20_000,))
    monkeypatch.setattr(app._policy_pulls, "status", lambda _job_id: None)
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **kwargs: calls.append((body, kwargs)),
    )

    app._render_policy_job_progress(
        job,
        downloaded_policy=True,
        downloaded_checkpoint_step=20_000,
    )

    body = calls[0][0]
    assert "width:100.000%;height:100%" in body
    assert "background:linear-gradient(90deg,#ca8a04,#facc15)" in body
    assert "background:#facc15" in body


def test_policy_checkpoint_markers_only_include_retained_steps(tmp_path):
    from dual_flexiv_control.dashboard import app

    log_path = tmp_path / "train.log"
    log_path.write_text(
        "Saving checkpoint at step 1000\n"
        "Saving checkpoint at step 2000\n"
        "Deleting Checkpoint[step=1000 | time=x]: old\n"
        "Deleted step 1000.\n"
        "Saving checkpoint at step 5000\n"
        "Saving checkpoint at step 6000\n"
        "Deleting Checkpoint[step=2000 | time=x]: old\n"
        "Deleting Checkpoint[step=6000 | time=x]: old\n"
        "Saving checkpoint at step 10000\n"
    )
    job = SimpleNamespace(log_path=str(log_path))

    assert app._policy_checkpoint_steps(job) == (5_000, 10_000)


def test_active_checkpoint_pull_recovers_stale_cluster_record(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    job_id = "active-cluster-job"
    output = tmp_path / job_id
    output.mkdir()
    remote_root = f"/scratch/jross02/dfc-policy-learning/jobs/{job_id}"
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "dataset": "dfc/replug",
                "cluster_target": "jross02@killarney.alliancecan.ca",
                "remote_job_root": remote_root,
            }
        )
    )
    job = training.PolicyTrainingJob(
        job_id=job_id,
        repo_id="unknown",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(output),
        log_path=str(output.with_suffix(".log")),
        command=(),
        config=training.PolicyTrainingConfig(),
        returncode=None,
        state="interrupted",
        started_at="2026-08-31T18:47:22-04:00",
    )
    pulled = []
    sentinel = object()
    monkeypatch.setattr(app, "_policy_checkpoint_steps", lambda _job: (14_000,))

    def pull_policy(recovered, *, checkpoint_step=None):
        pulled.append((recovered, checkpoint_step))
        return sentinel

    monkeypatch.setattr(
        training,
        "pull_policy",
        pull_policy,
    )

    result = app._pull_policy_checkpoint(job)

    assert result is sentinel
    recovered, checkpoint_step = pulled[0]
    assert recovered.backend == "cluster"
    assert recovered.cluster_target == "jross02@killarney.alliancecan.ca"
    assert recovered.remote_output_dir == f"{remote_root}/output"
    assert recovered.state == "succeeded"
    assert checkpoint_step == 14_000


def test_policy_job_eta_uses_lifetime_average_gradient_step_rate():
    import datetime as dt

    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    timezone = dt.timezone(dt.timedelta(hours=-4), "EDT")
    now = dt.datetime(2026, 8, 31, 23, 30, tzinfo=timezone)
    job = SimpleNamespace(
        state="running",
        running=True,
        started_at="2026-08-31T18:30:00-04:00",
    )
    progress = training.TrainingProgress(
        14_400,
        20_000,
        True,
        # The latest OpenPI estimate is deliberately very different. The UI
        # should derive both values from 14,400 steps over five elapsed hours.
        remaining_seconds=60,
        steps_per_second=99,
    )

    assert app._policy_eta_text(job, progress, now=now) == (
        "ETA Sep 1, 01:26 EDT · 0.8 gradient steps/s"
    )


def test_policy_job_state_shows_interrupted_as_unknown():
    from dual_flexiv_control.dashboard import app

    assert app._policy_job_state(SimpleNamespace(state="interrupted")) == (
        "⚪ unknown"
    )


def test_policy_job_eta_accepts_fresh_log_when_registry_is_stale(tmp_path):
    import datetime as dt

    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "train.log"
    log_path.write_text(
        "Progress on: 14.4kit/20.0kit rate:1.2s/it remaining:1:47:28\n"
    )
    job = SimpleNamespace(
        state="interrupted",
        running=False,
        log_path=str(log_path),
        started_at="2026-08-31T18:33:00-04:00",
    )
    progress = training.TrainingProgress(
        14_400, 20_000, True, remaining_seconds=6_448
    )
    timezone = dt.timezone(dt.timedelta(hours=-4), "EDT")
    now = dt.datetime(2026, 8, 31, 23, 33, tzinfo=timezone)

    assert app._policy_job_progress_is_live(job, progress) is True
    assert app._policy_eta_text(job, progress, now=now) == (
        "ETA Sep 1, 01:29 EDT · 0.8 gradient steps/s"
    )


def test_policy_job_progress_supports_live_pre_upgrade_module(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / "train.log"
    log_path.write_text(
        "Progress on: 14.1kit/20.0kit rate:1.2s/it remaining:1:02:03\n"
    )
    job = SimpleNamespace(
        log_path=str(log_path),
        state="running",
        returncode=None,
        config=SimpleNamespace(num_train_steps=20_000),
    )
    monkeypatch.delattr(training, "training_progress")

    progress = app._policy_training_progress(job)

    assert progress.current_step == 14_100
    assert progress.total_steps == 20_000
    assert progress.approximate is True
    assert progress.remaining_seconds == 3_723
    assert progress.steps_per_second == pytest.approx(1 / 1.2)


def test_policy_job_summary_uses_mode_demos_and_dataset_hours():
    from dataclasses import replace

    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.dashboard import training

    job = training.PolicyTrainingJob(
        job_id="summary",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir="",
        log_path="",
        command=(),
        config=training.PolicyTrainingConfig(finetune_mode="full"),
        returncode=None,
        state="running",
        started_at="2026-08-31T01:00:00-04:00",
        dataset_num_episodes=18,
        dataset_duration_s=5_400,
    )

    assert app._policy_job_dataset_summary(job) == "Full Rank · 18 demos · 1.50 h"
    assert app._policy_job_dataset_summary(
        replace(job, config=training.PolicyTrainingConfig(), dataset_duration_s=1_800)
    ) == "LoRA · 18 demos · 30.0 min"
    assert app._policy_job_dataset_summary(
        replace(
            job,
            config=training.PolicyTrainingConfig(
                freeze_paligemma_backbone=True
            ),
        )
    ) == "LoRA · PaliGemma frozen · 18 demos · 1.50 h"
    assert app._policy_job_dataset_summary(
        replace(
            job,
            config=training.PolicyTrainingConfig(
                finetune_mode="full",
                force_conditioning="vae_adaln",
                force_vae_checkpoint="/models/force_vae.pt",
            ),
        )
    ) == "Full Rank · Force VAE → adaLN · 18 demos · 1.50 h"


def test_training_config_rejects_invalid_mode_gpu_and_camera_masks():
    from dual_flexiv_control.dashboard import training

    with pytest.raises(ValueError, match="unknown fine-tuning mode"):
        training._validated_config(
            training.PolicyTrainingConfig(finetune_mode="adapter")
        )
    with pytest.raises(ValueError, match="unknown force conditioning mode"):
        training._validated_config(
            training.PolicyTrainingConfig(
                force_conditioning="memory", job_name="force"
            )
        )
    with pytest.raises(ValueError, match="Force-VAE checkpoint is required"):
        training._validated_config(
            training.PolicyTrainingConfig(
                force_conditioning="raw_adaln", job_name="force"
            )
        )
    with pytest.raises(ValueError, match="only supported by π0.5"):
        training._validated_config(
            training.PolicyTrainingConfig(
                base_policy="pi0_base",
                force_conditioning="vae_adaln",
                force_vae_checkpoint="/models/force_vae.pt",
                job_name="force",
            )
        )
    with pytest.raises(ValueError, match="select a force conditioning mode"):
        training._validated_config(
            training.PolicyTrainingConfig(
                force_vae_checkpoint="/models/force_vae.pt", job_name="force"
            )
        )
    with pytest.raises(ValueError, match="unknown policy output space"):
        training._validated_config(
            training.PolicyTrainingConfig(output_space="cartesian")
        )
    with pytest.raises(ValueError, match="divisible by the GPU request"):
        training._validated_config(
            training.PolicyTrainingConfig(batch_size=7, gpu_devices=2)
        )
    with pytest.raises(ValueError, match="unknown GPU partition"):
        training._validated_config(
            training.PolicyTrainingConfig(gpu_type="a100")
        )
    with pytest.raises(ValueError, match="walltime must be one of"):
        training._validated_config(
            training.PolicyTrainingConfig(walltime="02:00:00")
        )
    assert training.normalize_walltime("24:00:00") == "1-00:00:00"
    with pytest.raises(ValueError, match="at least one training camera"):
        training._validated_config(
            training.PolicyTrainingConfig(masked_cameras=training.TRAINING_CAMERAS)
        )
    with pytest.raises(ValueError, match="unknown proprioception mask"):
        training._validated_config(
            training.PolicyTrainingConfig(masked_proprio=("torso",))
        )
    with pytest.raises(ValueError, match="job name is required"):
        training._validated_config(training.PolicyTrainingConfig())
    with pytest.raises(ValueError, match="job name is required"):
        training._validated_config(training.PolicyTrainingConfig(job_name="..."))
    normalized, _policy = training._validated_config(
        training.PolicyTrainingConfig(job_name="  cube run  ")
    )
    assert normalized.job_name == "cube-run"


def test_training_delta_qpos_uses_commanded_qpos_dataset_actions(tmp_path):
    from dual_flexiv_control.dashboard import training

    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    qpos = training.policy_output_space("qpos")
    (dataset / "meta" / "info.json").write_text(
        json.dumps(
            {
                "features": {
                    "observation.state": {"shape": [14]},
                    "action": {
                        "shape": [qpos.action_dim],
                        "names": list(qpos.action_names),
                    },
                    "observation.images.static_left": {"dtype": "video"},
                }
            }
        ),
        encoding="utf-8",
    )

    training._validate_dataset(dataset, "dfc/commanded_q", "qpos")
    training._validate_dataset(dataset, "dfc/commanded_q", "delta_qpos")


def test_training_job_name_is_the_final_timestamped_id_suffix(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    output_dir, log_path = training._job_paths(
        "dfc/replug",
        training.base_policy("pi05_base"),
        "cube run",
        "lora",
    )

    assert output_dir.name.endswith("_cube-run")
    assert log_path.name == f"{output_dir.name}.log"
    with pytest.raises(ValueError, match="job name is required"):
        training._job_paths(
            "dfc/replug",
            training.base_policy("pi05_base"),
            "  ",
            "lora",
        )


def test_launch_rejects_empty_dataset(tmp_path):
    from dual_flexiv_control.dashboard import training

    ds = SimpleNamespace(repo_id="dfc/empty", path=str(tmp_path), num_episodes=0)
    with pytest.raises(ValueError, match="no committed episodes"):
        training.launch(ds, training.PolicyTrainingConfig(job_name="empty"))


def test_launch_rejects_non_bimanual_dataset(tmp_path):
    from dual_flexiv_control.dashboard import training

    dataset_root = tmp_path / "datasets" / "dfc" / "single_arm"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        """{
            "features": {
                "observation.state": {"dtype": "float32", "shape": [7]},
                "action": {"dtype": "float32", "shape": [8]},
                "observation.images.static_left": {
                    "dtype": "video", "shape": [480, 640, 3]
                }
            }
        }"""
    )
    ds = SimpleNamespace(
        repo_id="dfc/single_arm",
        path=str(dataset_root),
        num_episodes=1,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        ),
    )

    with pytest.raises(ValueError, match=r"observation\.state shape \[7\]"):
        training.launch(ds, training.PolicyTrainingConfig(job_name="single-arm"))


def test_storage_task_selector_has_tabs_and_no_training_shortcut(monkeypatch):
    from dual_flexiv_control.dashboard import app

    selectbox_calls = []
    markdown_calls = []
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path="/data/current",
        num_episodes=3,
        kind="collection",
        video_keys=("observation.images.static_left",),
    )
    group = app._StorageTaskGroup(
        key="task:current",
        label="current",
        demonstrations=(ds,),
    )

    class FakeLabelColumn:
        def markdown(self, value, **kwargs):
            markdown_calls.append((value, kwargs))

    class FakeSelectorColumn:
        def selectbox(self, label, options, **kwargs):
            selectbox_calls.append((label, options, kwargs))
            return "task:current"

    class FakeRefreshColumn:
        def button(self, *_args, **_kwargs):
            return False

    monkeypatch.setattr(app.st, "columns", lambda *args, **kwargs: [
        FakeLabelColumn(), FakeSelectorColumn(), FakeRefreshColumn()
    ])
    segmented_calls = []
    monkeypatch.setattr(
        app.st,
        "segmented_control",
        lambda label, options, **kwargs: (
            segmented_calls.append((label, options, kwargs)) or "Demo"
        ),
    )

    selected, kind = app._render_storage_task_selector([group])

    assert selected is group
    assert kind == "Demo"
    assert markdown_calls == [(
        '<div class="dfc-storage-task-label">Task</div>',
        {"unsafe_allow_html": True},
    )]
    assert len(selectbox_calls) == 1
    label, options, kwargs = selectbox_calls[0]
    assert label == "Task"
    assert options == ["task:current"]
    assert kwargs["key"] == "storage_task"
    assert kwargs["label_visibility"] == "collapsed"
    assert kwargs["disabled"] is False
    assert kwargs["format_func"]("task:current") == "current"
    assert segmented_calls[0][0:2] == ("Asset type", ("Demo", "Skill", "Eval"))
    assert segmented_calls[0][2]["key"] == "storage_kind"
    assert segmented_calls[0][2]["default"] is None
    assert segmented_calls[0][2]["required"] is False


def test_storage_groups_demo_and_eval_under_one_task():
    from dual_flexiv_control.dashboard import app

    task = SimpleNamespace(
        name="pick",
        language_instruction="pick the object",
        collection_repo_id="dfc/pick",
        eval_repo_id="dfc/pick_eval",
    )
    demo = SimpleNamespace(
        repo_id="dfc/pick",
        kind="collection",
        metadata=None,
    )
    legacy_demo = SimpleNamespace(
        repo_id="legacy/pick",
        kind="collection",
        metadata=None,
    )
    evaluation = SimpleNamespace(
        repo_id="dfc/pick_eval",
        kind="eval",
        metadata={
            "dataset": {
                "task": {
                    "collection_repo_id": "dfc/pick",
                    "instruction": "pick the object",
                }
            }
        },
    )
    groups = app._storage_task_groups([task], [demo, legacy_demo, evaluation])

    assert len(groups) == 1
    assert groups[0].label == "pick"
    assert groups[0].demonstrations == (demo, legacy_demo)
    assert groups[0].evaluations == (evaluation,)


def test_policy_learning_workspace_selects_dataset_above_history(monkeypatch):
    from dual_flexiv_control.dashboard import app

    ds = SimpleNamespace(
        repo_id="dfc/current",
        path="/data/current",
        num_episodes=3,
        num_frames=300,
        size_bytes=1024,
        kind="collection",
    )
    calls = []
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app._storage, "collection_root", lambda: "/data")
    monkeypatch.setattr(app._storage, "discover_datasets", lambda _root: [ds])
    monkeypatch.setattr(app._storage, "human_size", lambda _size: "1 KiB")
    monkeypatch.setattr(app.st, "caption", lambda message: calls.append(("caption", message)))
    monkeypatch.setattr(
        app.st,
        "selectbox",
        lambda label, options, **kwargs: (
            calls.append(("selectbox", label, options, kwargs))
            or "killarney"
        ),
    )
    monkeypatch.setattr(
        app.st,
        "multiselect",
        lambda label, options, **kwargs: (
            calls.append(("multiselect", label, options, kwargs))
            or ["dfc/current"]
        ),
    )
    monkeypatch.setattr(app.st, "divider", lambda: calls.append(("divider",)))
    monkeypatch.setattr(
        app,
        "_render_policy_learning_panel",
        lambda selected, registry: calls.append(("panel", selected, registry)),
    )
    monkeypatch.setattr(
        app,
        "_render_remote_policy_registration",
        lambda selected, host: calls.append(("register", selected, host.key)),
    )
    monkeypatch.setattr(
        app,
        "_render_policy_learning_history",
        lambda received_registry, summaries, revision: calls.append(
            ("history", received_registry, summaries, revision)
        ),
    )
    monkeypatch.setattr(app, "_policy_eval_metadata_revision", lambda _root: ())
    registry = object()

    app._render_policy_learning_workspace(registry)

    host_selector = next(call for call in calls if call[0] == "selectbox")
    assert host_selector[1:3] == (
        "Training host",
        ("killarney", "borabora"),
    )
    selector = next(call for call in calls if call[0] == "multiselect")
    assert selector == (
        "multiselect",
        "Training datasets",
        ["dfc/current"],
        {
            "key": "learning_datasets",
            "placeholder": "Select one or more demonstration datasets…",
        },
    )
    assert calls.index(host_selector) < calls.index(selector)
    assert ("register", (ds,), "killarney") in calls
    assert calls.index(("panel", (ds,), registry)) < calls.index(("divider",))
    history_call = next(call for call in calls if call[0] == "history")
    assert history_call[1:] == (registry, {}, ())
    assert calls.index(("divider",)) < calls.index(history_call)


def test_policy_learning_host_selector_syncs_connection_and_user(monkeypatch):
    from dual_flexiv_control.dashboard import app

    state = {
        app._TRAINING_HOST_STATE_KEY: "killarney",
        app._LEARNING_HOST_STATE_KEY: "borabora",
        app._CLUSTER_USER_STATE_KEY: "kutyash",
    }
    monkeypatch.setattr(app.st, "session_state", state)

    app._select_learning_training_host()

    assert state[app._TRAINING_HOST_STATE_KEY] == "borabora"
    assert state[app._CLUSTER_USER_STATE_KEY] == "james"


def test_policy_learning_history_offers_local_server_controls():
    import inspect

    from dual_flexiv_control.dashboard import app

    controls = inspect.getsource(app._render_pulled_policy_server_controls)
    policies = inspect.getsource(app._render_policies_section)
    history = inspect.getsource(app._render_policy_learning_history)
    pull_control = inspect.getsource(app._render_policy_pull_control)
    resume_control = inspect.getsource(app._render_policy_resume_control)
    poller = inspect.getsource(app._poll_policy_learning_history)

    assert '"▶ Launch local server"' in controls
    assert "launch_pulled_policy_server" in controls
    assert '"Server version"' in controls
    assert "POLICY_SERVER_TYPES" in controls
    assert "server_type=server_type" in controls
    assert 'f"`ws://localhost:{server.port}`"' in controls
    assert '"■ Stop local server"' in controls
    assert "_render_policy_server_log(server)" in controls
    assert controls.count('st.expander("Server log", expanded=False)') == 2
    openpi_return = controls.index("return", controls.index("if running:"))
    assert controls.index('st.expander("Server log", expanded=False)') < openpi_return
    assert 'if model_family == "cosmos":' in controls
    assert "Cosmos model bundle stored locally" in controls
    assert '@st.fragment(run_every="2s")' in controls
    assert '.st-key-learning_launch button:not(:disabled)' in app._PAGE_CSS
    assert '[class*="st-key-policy_server_launch"] button:not(:disabled)' in (
        app._PAGE_CSS
    )
    assert "background-color: #2563eb !important" in app._PAGE_CSS
    assert "background-color: #7c3aed !important" in app._PAGE_CSS
    assert "background-color: #6d28d9 !important" in app._PAGE_CSS
    assert "_render_pulled_policy_server_controls(policy)" in policies
    assert '"Delete"' in policies
    assert '[class*="st-key-policy_delete"] button p' in app._PAGE_CSS
    assert '"✓ Confirm delete"' in policies
    assert '"policy_delete_pending"' in policies
    assert "_training.delete_pulled_policy(" in policies
    assert "background_artifacts=True" in policies
    assert 'with heading[1].popover(' in policies
    assert 'key=f"policy_config::{policy.policy_id}"' in policies
    assert "policy.pulled_at" not in policies
    assert "st.json(asdict(policy.config), expanded=True)" in policies
    assert 'policy.policy_label.removeprefix("OpenPI ").removesuffix(' in policies
    assert "_pulled_policy_checkpoint_step(policy)" in policies
    assert 'f"{checkpoint_step:,} grad steps"' in policies
    assert 'f"**{model_label}: {mode}** · {checkpoint_step_label}' in policies
    assert "_training.job_name_suffix(policy.config.job_name)" in policies
    assert 'job_name_label = job_name or "Unnamed job"' in policies
    assert 'f"**`{job_name_label}`**"' in policies
    assert "card = st.columns((1, 1)" in policies
    assert "with card[0]:" in policies
    assert "with card[1]:" in policies
    assert policies.index("_render_pulled_policy_server_controls(policy)") < (
        policies.index("with card[1]:")
    )
    assert "if summaries:" in policies
    assert "_render_policy_eval_chart(policy.policy_id, summaries, registry)" in policies
    assert policies.index("with heading[1].popover(") < policies.index(
        "checkpoint_name = Path(policy.checkpoint).name"
    )
    assert policies.index("with heading[1].popover(") < policies.index(
        'st.caption(f"`{policy.checkpoint}`")'
    )
    assert '"Select training log"' not in policies
    assert '"policy_selected_job_log"' not in policies
    assert 'st.subheader("Policies")' in policies
    assert "_render_policies_section(policies, registry, eval_summaries)" in history
    assert 'st.subheader("Job history")' in history
    assert "_training.job_name_suffix(job.config.job_name)" in history
    assert 'job_name_label = job_name or "Unnamed job"' in history
    assert 'class="dfc-policy-job-name"' in history
    assert 'class="dfc-policy-job-dataset"' in history
    assert "color: #22c55e" in app._PAGE_CSS
    assert "color: #75aeea" in app._PAGE_CSS
    assert history.index(
        "_render_policies_section(policies, registry, eval_summaries)"
    ) < history.index(
        'st.subheader("Job history")'
    )
    assert 'st.expander("Artifacts and logs")' in history
    assert '"policy_selected_job_log"' not in history
    assert "artifact_row = st.columns(" in history
    assert "with artifact_row[0]:" in history
    assert "with artifact_row[1]:" in history
    assert "_render_live_policy_job_wandb_link(job)" in history
    assert "_render_policy_job_wandb_link(job)" in history
    assert '"Pull checkpoint"' in pull_control
    assert "_render_policy_pull_control(" in history
    assert '"▶ Resume"' in resume_control
    assert 'getattr(_training, "resume", None)' in resume_control
    assert "_render_policy_resume_control(" in history
    assert "checkpoint_steps=checkpoint_steps" in history
    assert '@st.fragment(run_every="1s")' in pull_control
    assert "_policy_pulls.start(" in pull_control
    assert "_pull_policy_checkpoint(" in pull_control
    assert "st.progress(" not in pull_control
    assert "Other checkpoint pulls can run at the same time" in pull_control
    assert "Pulling checkpoint and normalization stats" not in history
    assert "progress_row = st.columns(" in history
    assert "with progress_row[0]:" in history
    assert "with progress_row[1]:" in history
    assert history.index("_render_policy_job_progress(") < history.index(
        "_render_policy_pull_control("
    )
    assert "_render_pulled_policy_server_controls(job)" not in history
    assert "_training.history(refresh_cluster=False)" in history
    assert '@st.fragment(run_every="30s")' in poller
    annotation_guard = poller.index(
        "st.session_state.get(_OOPSIE_ANNOTATOR_SERVICE_KEY)"
    )
    assert annotation_guard < poller.index("_training.history()")
    assert "return" in poller[annotation_guard:poller.index("_training.history()")]
    assert "_training.history()" in poller
    assert "st.rerun()" in poller


def test_pulled_policy_checkpoint_step_prefers_artifact_metadata():
    from dual_flexiv_control.dashboard import app

    policy = SimpleNamespace(
        checkpoint="/tmp/checkpoints/7000",
        metadata=SimpleNamespace(checkpoint=SimpleNamespace(step=6000)),
    )

    assert app._pulled_policy_checkpoint_step(policy) == 6000
    assert app._pulled_policy_checkpoint_step(
        SimpleNamespace(checkpoint="/tmp/checkpoints/7000", metadata=None)
    ) == 7000


def test_policy_eval_summaries_group_exact_artifact_by_dataset(monkeypatch):
    from dual_flexiv_control.dashboard import app

    def episode(policy_id=None, success="missing"):
        metadata = {"metrics": {}}
        if policy_id is not None:
            metadata["policy"] = {
                "server": {"policy_artifact": {"artifact_id": policy_id}}
            }
        if success != "missing":
            metadata["metrics"]["success"] = success
        return SimpleNamespace(metadata=metadata)

    first = SimpleNamespace(
        kind="eval",
        repo_id="dfc/replug_eval_a",
        num_episodes=5,
        metadata={"dataset": {"task": {"name": "replug"}}},
    )
    second = SimpleNamespace(
        kind="eval",
        repo_id="dfc/replug_eval_b",
        num_episodes=2,
        metadata={
            "dataset": {
                "task": {"collection_repo_id": "dfc/replug-variant"}
            }
        },
    )
    ignored_collection = SimpleNamespace(
        kind="collection",
        repo_id="dfc/replug",
        num_episodes=99,
        metadata={},
    )
    episodes = {
        first.repo_id: [
            episode("policy-a", True),
            episode("policy-a", False),
            episode("policy-a"),
            episode("policy-b", True),
            episode(None, True),
        ],
        second.repo_id: [episode("policy-a", True), episode("policy-a")],
    }
    monkeypatch.setattr(
        app._storage,
        "list_episodes",
        lambda dataset: episodes[dataset.repo_id],
    )

    index = app._policy_eval_summary_index(
        [first, second, ignored_collection]
    )

    assert set(index) == {"policy-a", "policy-b"}
    assert [summary.dataset_repo_id for summary in index["policy-a"]] == [
        "dfc/replug_eval_a",
        "dfc/replug_eval_b",
    ]
    first_summary, second_summary = index["policy-a"]
    assert (
        first_summary.task_label,
        first_summary.success,
        first_summary.failure,
        first_summary.unannotated,
        first_summary.success_rate,
    ) == ("replug", 1, 1, 1, 0.5)
    assert (
        second_summary.task_label,
        second_summary.success,
        second_summary.failure,
        second_summary.unannotated,
        second_summary.success_rate,
    ) == ("replug-variant", 1, 0, 1, 1.0)
    assert index["policy-b"][0].total == 1


def test_policy_eval_summaries_prefer_human_oopsie_outcome(monkeypatch):
    """Any annotator's label outranks the quick metric, whoever is viewing."""
    from dual_flexiv_control.dashboard import app
    from dual_flexiv_control.datasets import oopsie_annotation_attrs

    dataset = SimpleNamespace(
        kind="eval",
        repo_id="dfc/replug_eval",
        num_episodes=1,
        metadata={"dataset": {"task": {"name": "replug"}}},
    )
    episode = SimpleNamespace(
        metadata={
            "policy": {
                "server": {"policy_artifact": {"artifact_id": "policy-a"}}
            },
            "metrics": {"success": False},
            "episode_annotations": {
                "kutyash": oopsie_annotation_attrs({"outcome": "success_suboptimal"}),
            },
        }
    )
    unlabelled = SimpleNamespace(metadata={
        **episode.metadata, "episode_annotations": {},
    })
    monkeypatch.setattr(app._storage, "list_episodes", lambda _dataset: [episode])
    for viewer in ("kutyash", ""):
        [summary] = app._policy_eval_summary_index([dataset], annotator=viewer)["policy-a"]
        assert (summary.success, summary.failure) == (1, 0)

    monkeypatch.setattr(app._storage, "list_episodes", lambda _dataset: [unlabelled])
    [summary] = app._policy_eval_summary_index([dataset])["policy-a"]
    assert (summary.success, summary.failure) == (0, 1)


def test_policy_eval_annotation_sources_include_only_exact_policy(monkeypatch):
    from dual_flexiv_control.dashboard import app

    first = SimpleNamespace(kind="eval", repo_id="dfc/eval_a", num_episodes=2)
    second = SimpleNamespace(kind="eval", repo_id="dfc/eval_b", num_episodes=1)
    collection = SimpleNamespace(
        kind="collection", repo_id="dfc/demo", num_episodes=1
    )

    def episode(policy_id):
        return SimpleNamespace(
            metadata={
                "policy": {
                    "server": {
                        "policy_artifact": {"artifact_id": policy_id}
                    }
                }
            }
        )

    first_a = episode("policy-a")
    first_b = episode("policy-b")
    second_a = episode("policy-a")
    by_repo = {
        first.repo_id: [first_a, first_b],
        second.repo_id: [second_a],
    }
    monkeypatch.setattr(app._storage, "collection_root", lambda: "/datasets")
    monkeypatch.setattr(
        app._storage,
        "discover_datasets",
        lambda root: [first, second, collection] if root == "/datasets" else [],
    )
    monkeypatch.setattr(
        app._storage,
        "list_episodes",
        lambda dataset: by_repo[dataset.repo_id],
    )

    sources = app._policy_eval_annotation_sources("policy-a")

    assert sources == ((first, (first_a,)), (second, (second_a,)))


def test_policy_eval_chart_has_policy_wide_oopsiedata_action():
    import inspect

    from dual_flexiv_control.dashboard import app

    source = inspect.getsource(app._render_policy_eval_chart)

    assert 'heading[0].markdown("**Evaluation outcomes**")' in source
    assert "heading[1].button(" in source
    assert 'f"📝 Annotate ({rollout_count})"' in source
    assert "_refresh_oopsie_conversion_runtime()" in source
    assert "_policy_eval_annotation_sources(policy_id)" in source
    assert "_oopsie_annotator.start_task_service(" in source
    assert "_render_oopsie_annotation_dialog(" in source


def test_policy_eval_figure_stacks_all_three_outcomes_per_dataset():
    from dual_flexiv_control.dashboard import app

    summaries = (
        app._PolicyEvalDatasetSummary(
            policy_id="policy-a",
            dataset_repo_id="dfc/eval_a",
            task_label="task a",
            success=3,
            failure=1,
            unannotated=2,
        ),
        app._PolicyEvalDatasetSummary(
            policy_id="policy-a",
            dataset_repo_id="dfc/eval_b",
            task_label="task b",
            success=0,
            failure=0,
            unannotated=4,
        ),
    )

    figure = app._policy_eval_figure(summaries)

    assert figure.layout.barmode == "stack"
    assert [trace.name for trace in figure.data] == [
        "Success",
        "Failure",
        "Unannotated",
    ]
    assert [tuple(trace.y) for trace in figure.data] == [
        (3, 0),
        (1, 0),
        (2, 4),
    ]
    assert [annotation.text for annotation in figure.layout.annotations] == [
        "SR 75%",
        "SR —",
    ]


def test_policy_eval_metadata_revision_tracks_saved_annotations(tmp_path):
    from dual_flexiv_control.dashboard import app

    metadata = tmp_path / "dfc" / "eval" / "meta" / "dfc.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}")
    before = app._policy_eval_metadata_revision(str(tmp_path))

    metadata.write_text('{"episodes":{"0":{"metrics":{"success":true}}}}')
    after = app._policy_eval_metadata_revision(str(tmp_path))

    assert before != after
    assert after[0][0] == "dfc/eval/meta/dfc.json"


def test_policy_learning_form_has_arm_proprio_masks_without_camera_flavor_text():
    import inspect

    from dual_flexiv_control.dashboard import app

    panel = inspect.getsource(app._render_policy_learning_panel)

    assert 'mask_columns[0].markdown("**Camera masking**")' in panel
    assert 'mask_columns[4].markdown("**Proprio masking**")' in panel
    assert 'f"Mask {arm} arm"' in panel
    assert "masked_proprio=masked_proprio" in panel
    assert '"Freeze PaliGemma backbone"' in panel
    assert "freeze_paligemma_backbone=freeze_paligemma_backbone" in panel
    assert '"Job name"' in panel
    assert "normalized_job_name_prefix = _training.job_name_suffix" in panel
    assert "or job_name_missing" in panel
    assert '"Job name (optional)"' not in panel
    assert '"Base checkpoint"' not in panel
    assert '"Base model"' in panel
    assert '"Output space"' in panel
    assert "output_spaces=selected_output_spaces" in panel
    assert "training_shape = st.columns(3)" in panel
    assert "resources = st.columns(3)" in panel
    assert "Checked cameras are omitted before video decode" not in panel


def test_policy_learning_sweep_parsers_dedupe_and_validate():
    from dual_flexiv_control.dashboard import app

    assert app._comma_sweep_tokens("alpha, beta, alpha", "Job name") == (
        ("alpha", "beta"),
        "",
    )
    assert app._positive_int_sweep("8, 16, 8", "Batch size") == (
        (8, 16),
        "",
    )
    assert app._positive_int_sweep("8, nope", "Batch size") == (
        (),
        "Batch size values must be whole numbers; got 'nope'.",
    )
    assert app._comma_sweep_tokens("alpha,", "Job name")[0] == ()


def test_policy_learning_sweep_builds_cartesian_configs():
    from dual_flexiv_control.dashboard import app

    configs = app._training_sweep_configs(
        base_policies=("pi05_base", "pi0_base"),
        output_spaces=("qpos", "delta_qpos"),
        finetune_modes=("lora", "full"),
        train_steps=(10_000, 20_000),
        batch_sizes=(8,),
        gpu_types=("h100",),
        gpu_devices=(1,),
        walltimes=("1-00:00:00",),
        job_name_prefix="replug",
        training_host="killarney",
        masked_cameras=("wrist_left",),
        masked_proprio=("left",),
        freeze_paligemma_backbone=False,
        wandb_enabled=True,
    )

    assert len(configs) == 16
    assert {
        (
            config.base_policy,
            config.output_space,
            config.finetune_mode,
            config.num_train_steps,
        )
        for config in configs
    } == set(
        itertools.product(
            ("pi05_base", "pi0_base"),
            ("qpos", "delta_qpos"),
            ("lora", "full"),
            (10_000, 20_000),
        )
    )
    assert all(config.base_checkpoint for config in configs)
    assert len({config.job_name for config in configs}) == 16
    assert all(config.job_name.startswith("replug__") for config in configs)
    assert all("__model-" in config.job_name for config in configs)
    assert all("__output-" in config.job_name for config in configs)
    assert all("__ft-" in config.job_name for config in configs)
    assert all("__steps-" in config.job_name for config in configs)


def test_policy_learning_sweep_active_field_css_is_blue():
    from dual_flexiv_control.dashboard import app

    assert "st-key-learning_sweep_field_" in app._PAGE_CSS
    assert '[class*="_active"] label' in app._PAGE_CSS
    assert "border-color: #3b82f6" in app._PAGE_CSS
    assert '[data-baseweb="tag"]' in app._PAGE_CSS
    assert "background: #17345f" in app._PAGE_CSS


def test_policy_learning_training_dataset_tags_are_blue():
    from dual_flexiv_control.dashboard import app

    assert '.st-key-learning_datasets [data-baseweb="tag"]' in app._PAGE_CSS
    assert "border: 1px solid #315b91" in app._PAGE_CSS
    assert "background: #17345f" in app._PAGE_CSS
    assert "color: #e6f0ff" in app._PAGE_CSS


def test_policy_learning_sweep_label_shows_active_multiplier(monkeypatch):
    from dual_flexiv_control.dashboard import app

    class Target:
        keys = []

        def container(self, **_kwargs):
            self.keys.append(_kwargs["key"])
            return self

    monkeypatch.setattr(
        app.st,
        "session_state",
        {"learning_test_sweep": ["lora", "full"]},
    )

    _field, display_label = app._sweep_field_container(
        Target(),
        field_key="test",
        widget_key="learning_test_sweep",
        label="Fine-tuning method",
        default=("lora",),
    )

    assert display_label == "Fine-tuning method `×2`"
    assert Target.keys == ["learning_sweep_field_test_active"]


def test_policy_learning_panel_launches_selected_job_config(monkeypatch):
    from dual_flexiv_control.dashboard import app

    ds = SimpleNamespace(
        repo_id="dfc/current",
        path="/data/dfc/current",
        num_episodes=3,
        num_frames=300,
        size_bytes=1024,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        ),
    )
    second = SimpleNamespace(
        repo_id="dfc/second",
        path="/data/dfc/second",
        num_episodes=2,
        num_frames=200,
        size_bytes=512,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
            "observation.images.wrist_right",
        ),
    )
    launched = []
    compilations = []
    toasts = []
    reruns = []
    wandb_widgets = []
    training_option_widgets = []
    mask_widgets = []
    mask_headers = []

    class Column:
        def container(self, **_kwargs):
            return self

        def multiselect(self, label, _options, **_kwargs):
            return {
                "Base model": ["OpenPI π0 Base"],
                "Output space": ["Joint position"],
                "Fine-tuning method": ["Full Rank"],
                "GPU partition": ["h100"],
                "Walltime": ["3-00:00:00"],
            }[label]

        def text_input(self, label, **_kwargs):
            return {
                "Training steps": "12000",
                "Batch size": "4",
                "GPU request": "2",
                "Job name": "cube run",
            }[label]

        def checkbox(self, label, **_kwargs):
            target = (
                mask_widgets
                if label.startswith("Mask ")
                else training_option_widgets
            )
            target.append((label, _kwargs))
            return {
                "Mask static left": False,
                "Mask left wrist": False,
                "Mask right wrist": True,
                "Mask left arm": True,
                "Mask right arm": True,
                "Freeze PaliGemma backbone": True,
                "Log this run to Weights & Biases": True,
            }[label]

        def markdown(self, value, **_kwargs):
            if value.startswith("**"):
                mask_headers.append((value, _kwargs))

    monkeypatch.setattr(
        app._training,
        "statuses",
        lambda _repo_ids: pytest.fail(
            "the launch form must not synchronously refresh training status"
        ),
    )
    compiled = SimpleNamespace(
        repo_id="dfc/combined-test",
        path="/outputs/train/compiled/dfc/combined-test",
        num_episodes=5,
        num_frames=500,
        size_bytes=1536,
        video_keys=ds.video_keys,
    )
    monkeypatch.setattr(
        app._training_dataset,
        "compile_training_datasets",
        lambda selected: compilations.append(tuple(selected)) or compiled,
    )
    monkeypatch.setattr(
        app._training,
        "launch",
        lambda selected, config, *, cluster_user: launched.append(
            (selected, config, cluster_user)
        )
        or SimpleNamespace(
            policy_label="OpenPI π0 Base",
            pid=77,
            backend="local",
            cluster_job_id="",
        ),
    )
    monkeypatch.setattr(app, "_active_cluster_username", lambda: "kutyash")
    monkeypatch.setattr(
        app.st,
        "columns",
        lambda spec: tuple(
            Column() for _ in range(spec if isinstance(spec, int) else len(spec))
        ),
    )
    monkeypatch.setattr(
        app.st,
        "container",
        lambda **_kwargs: Column(),
    )
    monkeypatch.setattr(
        app.st,
        "text_input",
        lambda label, **_kwargs: {"Job name": "cube run"}[label],
    )
    monkeypatch.setattr(app.st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.st,
        "checkbox",
        lambda label, **kwargs: (
            wandb_widgets.append((label, kwargs)) or kwargs["value"]
        ),
    )
    launch_buttons = []
    monkeypatch.setattr(
        app.st,
        "button",
        lambda label, **kwargs: (
            launch_buttons.append((label, kwargs)) or True
        ),
    )
    monkeypatch.setattr(
        app.st,
        "spinner",
        lambda *_args, **_kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        app.st,
        "toast",
        lambda message, **kwargs: toasts.append((message, kwargs)),
    )
    monkeypatch.setattr(app.st, "rerun", lambda: reruns.append(True))
    registry = SimpleNamespace(active=lambda: SimpleNamespace(phase="collection"))

    app._render_policy_learning_panel((ds, second), registry)

    assert compilations == [(ds, second)]
    assert launch_buttons[0][0] == "Launch 1 policy learning job"
    assert launch_buttons[0][1]["key"] == "learning_launch"
    assert launch_buttons[0][1]["disabled"] is False
    assert [selected for selected, _config, _user in launched] == [compiled]
    assert {cluster_user for _selected, _config, cluster_user in launched} == {
        "kutyash"
    }
    config = launched[0][1]
    assert config == app._training.PolicyTrainingConfig(
        base_policy="pi0_base",
        base_checkpoint="gs://openpi-assets/checkpoints/pi0_base",
        num_train_steps=12_000,
        batch_size=4,
        finetune_mode="full",
        gpu_devices=2,
        gpu_type="h100",
        walltime="3-00:00:00",
        masked_cameras=("wrist_right",),
        masked_proprio=("left", "right"),
        freeze_paligemma_backbone=True,
        job_name="cube-run",
        wandb_enabled=True,
    )
    assert "Launched 1 policy learning job" in toasts[0][0]
    assert "5-episode dataset" in toasts[0][0]
    assert reruns == [True]
    assert mask_headers == [
        ("**Camera masking**", {}),
        ("**Proprio masking**", {}),
    ]
    assert all(
        kwargs["value"] is False
        for label, kwargs in mask_widgets
        if label.startswith("Mask ")
    )
    assert training_option_widgets == [
        (
            "Freeze PaliGemma backbone",
            {
                "value": False,
                "key": "learning_freeze_paligemma_backbone",
                "help": (
                    "Freeze PaliGemma's vision and language backbone. The "
                    "action expert and policy heads remain trainable."
                ),
            },
        ),
        (
            "Log this run to Weights & Biases",
            {"value": True, "key": "learning_wandb_default_on"},
        ),
    ]
    assert wandb_widgets == []


def test_training_history_survives_in_memory_registry_reset(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    record_path = tmp_path / "history" / "completed.json"
    job = training.PolicyTrainingJob(
        job_id="completed",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=1234,
        output_dir=str(tmp_path / "completed"),
        log_path=str(tmp_path / "completed.log"),
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(
            finetune_mode="full",
            gpu_devices=2,
            masked_cameras=("wrist_right",),
        ),
        returncode=0,
        state="succeeded",
        started_at="2026-08-27T01:00:00-04:00",
        finished_at="2026-08-27T02:00:00-04:00",
        record_path=str(record_path),
    )
    training._write_job(job)
    training._JOBS.clear()

    loaded = training.history()

    assert loaded == [job]
    assert json.loads(record_path.read_text())["state"] == "succeeded"


def test_training_runner_persists_terminal_failure(tmp_path):
    from dual_flexiv_control.dashboard import training
    from dual_flexiv_control.dashboard import training_runner

    record_path = tmp_path / "history" / "runner.json"
    log_path = tmp_path / "runner.log"
    training._write_job(
        training.PolicyTrainingJob(
            job_id="runner",
            repo_id="dfc/replug",
            policy_type="pi05",
            policy_label="OpenPI π0.5 Base",
            pid=0,
            output_dir=str(tmp_path / "runner"),
            log_path=str(log_path),
            command=(sys.executable, "-c", "raise SystemExit(3)"),
            config=training.PolicyTrainingConfig(),
            returncode=None,
            state="queued",
            started_at="2026-08-27T01:00:00-04:00",
            record_path=str(record_path),
        )
    )

    returncode = training_runner.main(
        [
            "--record-path",
            str(record_path),
            "--log-path",
            str(log_path),
            "--working-directory",
            str(tmp_path),
            "--",
            sys.executable,
            "-c",
            "raise SystemExit(3)",
        ]
    )

    payload = json.loads(record_path.read_text())
    assert returncode == 3
    assert payload["state"] == "failed"
    assert payload["returncode"] == 3
    assert payload["pid"] > 0
    assert payload["finished_at"]


def test_history_imports_pre_registry_training_log(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    job_id = "2026-08-27_01-52-44-702174_dfc-replug_pi05_openpi_lora"
    log_path = tmp_path / f"{job_id}.log"
    log_path.write_text("Traceback (most recent call last):\nKeyError: chunk_index\n")
    metadata_path = (
        tmp_path
        / job_id
        / "assets"
        / "pi05_dfc_lora_finetune"
        / "dual_flexiv"
        / "norm_stats.metadata.json"
    )
    metadata_path.parent.mkdir(parents=True)
    metadata_path.write_text(
        json.dumps({"dataset": str(tmp_path / "datasets" / "dfc" / "replug")})
    )
    training._JOBS.clear()

    jobs = training.history()

    assert len(jobs) == 1
    assert jobs[0].repo_id == "dfc/replug"
    assert jobs[0].state == "failed"
    assert jobs[0].returncode == 1
    assert Path(jobs[0].record_path).is_file()


def test_history_recovers_cluster_metadata_from_launch_artifacts(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    job_id = "2026-08-31_18-47-22-386647_dfc-replug_pi05_openpi_lora"
    output_dir = tmp_path / job_id
    output_dir.mkdir()
    dataset_root = tmp_path / "datasets" / "dfc" / "replug"
    (dataset_root / "meta").mkdir(parents=True)
    (dataset_root / "meta" / "info.json").write_text(
        json.dumps(
            {"total_episodes": 24, "total_frames": 54_000, "fps": 15}
        )
    )
    log_path = tmp_path / f"{job_id}.log"
    log_path.write_text("DFC policy-learning job 5144869 on kn129\n")
    remote_root = f"/scratch/jross02/dfc-policy-learning/jobs/{job_id}"
    command = ["python", "train.py", "--masked-cameras", "wrist_left"]
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "dataset": "dfc/replug",
                "local_dataset": str(dataset_root),
                "cluster_target": "jross02@killarney.alliancecan.ca",
                "remote_job_root": remote_root,
                "command": command,
                "config": {
                    "base_policy": "pi05_base",
                    "base_checkpoint": "gs://openpi-assets/checkpoints/pi05_base",
                    "num_train_steps": 20_000,
                    "batch_size": 8,
                    "finetune_mode": "lora",
                    "gpu_devices": 1,
                    "masked_cameras": ["wrist_left"],
                    "masked_proprio": ["right"],
                    "job_name": "",
                    "wandb_enabled": True,
                },
            }
        )
    )
    (output_dir / "cluster_job.sh").write_text(
        "#SBATCH --time=24:00:00\n#SBATCH --gres=gpu:l40s:1\n"
    )
    record_path = tmp_path / "history" / f"{job_id}.json"
    training._write_job(
        training.PolicyTrainingJob(
            job_id=job_id,
            repo_id="unknown",
            policy_type="pi05",
            policy_label="OpenPI π0.5 Base",
            pid=0,
            output_dir=str(output_dir),
            log_path=str(log_path),
            command=(),
            config=training.PolicyTrainingConfig(),
            returncode=None,
            state="interrupted",
            started_at="2026-08-31T18:47:22-04:00",
            finished_at="2026-08-31T22:49:07-04:00",
            record_path=str(record_path),
            detail="Imported from a training log created before persistent history.",
        )
    )

    recovered = training._record_jobs()[job_id]

    assert recovered.backend == "cluster"
    assert recovered.state == "unknown"
    assert recovered.cluster_job_id == "5144869"
    assert recovered.cluster_target == "jross02@killarney.alliancecan.ca"
    assert recovered.repo_id == "dfc/replug"
    assert recovered.command == tuple(command)
    assert recovered.config.masked_cameras == ("wrist_left",)
    assert recovered.config.masked_proprio == ("right",)
    assert recovered.config.gpu_type == "l40s"
    assert recovered.config.walltime == "24:00:00"
    assert recovered.remote_output_dir == f"{remote_root}/output"
    assert recovered.remote_log_path == f"{remote_root}/train.log"
    assert recovered.dataset_num_episodes == 24
    assert recovered.dataset_duration_s == 3600
    persisted = json.loads(record_path.read_text())
    assert persisted["backend"] == "cluster"
    assert persisted["state"] == "unknown"
    assert persisted["cluster_job_id"] == "5144869"
    assert persisted["dataset_num_episodes"] == 24
    assert persisted["dataset_duration_s"] == 3600


def test_history_downgrades_unverified_recovered_cluster_job(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    record_path = tmp_path / "history" / "recovered.json"
    training._write_job(
        training.PolicyTrainingJob(
            job_id="recovered",
            repo_id="dfc/replug",
            policy_type="pi05",
            policy_label="OpenPI π0.5 Base",
            pid=0,
            output_dir="",
            log_path="",
            command=(),
            config=training.PolicyTrainingConfig(),
            returncode=None,
            state="running",
            started_at="2026-08-31T18:47:22-04:00",
            record_path=str(record_path),
            detail="Recovered cluster job 5144869 from its launch artifacts.",
            backend="cluster",
            cluster_target="jross02@cluster.example",
            cluster_job_id="5144869",
        )
    )

    recovered = training.history(refresh_cluster=False)[0]

    assert recovered.state == "unknown"
    assert "not been verified" in recovered.detail
    assert json.loads(record_path.read_text())["state"] == "unknown"
