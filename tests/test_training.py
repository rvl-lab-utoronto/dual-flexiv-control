"""Policy-training launch, persistence, and dashboard integration tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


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
    log_path.parent.mkdir()
    calls = []

    class Process:
        pid = 4321

        def poll(self):
            return None

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return Process()

    training._JOBS.clear()
    monkeypatch.setattr(training, "_job_paths", lambda *_args: (output_dir, log_path))
    monkeypatch.setattr(training, "_openpi_root", lambda: openpi_root)
    monkeypatch.setattr(training.subprocess, "Popen", popen)
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path=str(dataset_root),
        num_episodes=4,
        video_keys=(
            "observation.images.static_left",
            "observation.images.wrist_left",
        ),
    )

    try:
        job = training.launch(ds)
        with pytest.raises(RuntimeError, match="already running"):
            training.launch(ds)
    finally:
        training._JOBS.clear()

    assert job.pid == 4321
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
    assert command[command.index("--masked-cameras") + 1] == "wrist_left,wrist_right"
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
        base_checkpoint="/models/pi0_custom",
        num_train_steps=12_345,
        batch_size=4,
        finetune_mode="full",
        gpu_devices=2,
        masked_cameras=("wrist_right",),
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
    assert job.config == config
    assert command[command.index("--model-type") + 1] == "pi0"
    assert command[command.index("--base-checkpoint") + 1] == "/models/pi0_custom"
    assert command[command.index("--num-train-steps") + 1] == "12345"
    assert command[command.index("--batch-size") + 1] == "4"
    assert command[command.index("--finetune-mode") + 1] == "full"
    assert command[command.index("--gpu-devices") + 1] == "2"
    assert command[command.index("--masked-cameras") + 1] == "wrist_right"
    assert command[-1] == "--wandb"
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_cluster_launch_stages_dataset_and_submits_l40s_job(tmp_path, monkeypatch):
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
    remote_calls = []
    transfers = []

    class Manager:
        user = "jross02"
        target = "jross02@cluster.example"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            remote_calls.append((command, kwargs))
            stdout = "5044999\n" if command[0] == "sbatch" else ""
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setenv("DFC_TRAIN_BACKEND", "cluster")
    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    monkeypatch.setattr(
        training,
        "_job_paths",
        lambda *_args: (output_dir, log_path),
    )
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
        video_keys=("observation.images.static_left",),
    )

    job = training.launch(ds, training.PolicyTrainingConfig(num_train_steps=10))

    assert job.backend == "cluster"
    assert job.state == "queued"
    assert job.cluster_job_id == "5044999"
    assert job.remote_output_dir.endswith("/cluster-run/output")
    assert len(transfers) == 3
    assert remote_calls[-1] == (
        ["sbatch", "--parsable", "cluster_job.sh"],
        {"cwd": job.remote_output_dir.removesuffix("/output"), "timeout": 30},
    )
    script = (output_dir / "cluster_job.sh").read_text()
    assert "#SBATCH --gres=gpu:l40s:1" in script
    assert "--num-train-steps 10" in script
    assert "--wandb" in script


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
    assert default_command[-1] == "--wandb"
    assert disabled_command[-1] == "--no-wandb"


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

    class Manager:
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
    assert json.loads(record_path.read_text())["state"] == "running"


def test_training_config_rejects_invalid_mode_gpu_and_camera_masks():
    from dual_flexiv_control.dashboard import training

    with pytest.raises(ValueError, match="unknown fine-tuning mode"):
        training._validated_config(
            training.PolicyTrainingConfig(finetune_mode="adapter")
        )
    with pytest.raises(ValueError, match="divisible by the GPU request"):
        training._validated_config(
            training.PolicyTrainingConfig(batch_size=7, gpu_devices=2)
        )
    with pytest.raises(ValueError, match="at least one training camera"):
        training._validated_config(
            training.PolicyTrainingConfig(masked_cameras=training.TRAINING_CAMERAS)
        )


def test_launch_rejects_empty_dataset(tmp_path):
    from dual_flexiv_control.dashboard import training

    ds = SimpleNamespace(repo_id="dfc/empty", path=str(tmp_path), num_episodes=0)
    with pytest.raises(ValueError, match="no committed episodes"):
        training.launch(ds)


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
        video_keys=("observation.images.static_left",),
    )

    with pytest.raises(ValueError, match=r"observation\.state shape \[7\]"):
        training.launch(ds)


def test_storage_dataset_selector_has_no_training_shortcut(monkeypatch):
    from dual_flexiv_control.dashboard import app

    calls = []
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path="/data/current",
        num_episodes=3,
        video_keys=("observation.images.static_left",),
    )
    monkeypatch.setattr(
        app.st,
        "selectbox",
        lambda label, options, **kwargs: (
            calls.append((label, options, kwargs)) or "dfc/current"
        ),
    )

    selected = app._render_storage_dataset_selector([ds])

    assert selected is ds
    assert calls == [("Dataset", ["dfc/current"], {"key": "storage_ds"})]


def test_policy_learning_workspace_selects_dataset_above_history(monkeypatch):
    from dual_flexiv_control.dashboard import app

    ds = SimpleNamespace(
        repo_id="dfc/current",
        path="/data/current",
        num_episodes=3,
        num_frames=300,
        size_bytes=1024,
    )
    calls = []
    monkeypatch.setattr(app._storage, "collection_root", lambda: "/data")
    monkeypatch.setattr(app._storage, "discover_datasets", lambda _root: [ds])
    monkeypatch.setattr(app._storage, "human_size", lambda _size: "1 KiB")
    monkeypatch.setattr(app.st, "caption", lambda message: calls.append(("caption", message)))
    monkeypatch.setattr(
        app.st,
        "selectbox",
        lambda label, options, **kwargs: (
            calls.append(("selectbox", label, options, kwargs)) or "dfc/current"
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
        "_render_policy_learning_history",
        lambda: calls.append(("history",)),
    )
    registry = object()

    app._render_policy_learning_workspace(registry)

    selector = next(call for call in calls if call[0] == "selectbox")
    assert selector == (
        "selectbox",
        "Training dataset",
        ["dfc/current"],
        {"key": "learning_dataset"},
    )
    assert calls.index(("panel", ds, registry)) < calls.index(("divider",))
    assert calls.index(("divider",)) < calls.index(("history",))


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
    launched = []
    toasts = []
    reruns = []
    wandb_widgets = []

    class Column:
        def selectbox(self, label, _options, **_kwargs):
            assert label == "Fine-tuning method"
            return "Full fine-tuning"

        def number_input(self, label, **_kwargs):
            return {
                "Training steps": 12_000,
                "Batch size": 4,
                "GPU request": 2,
            }[label]

        def checkbox(self, label, **_kwargs):
            return {
                "Mask static left": False,
                "Mask left wrist": False,
                "Mask right wrist": True,
            }[label]

    monkeypatch.setattr(app._training, "status", lambda _repo_id: None)
    monkeypatch.setattr(
        app._training,
        "launch",
        lambda selected, config: launched.append((selected, config))
        or SimpleNamespace(
            policy_label="OpenPI π0 Base",
            pid=77,
            backend="local",
            cluster_job_id="",
        ),
    )
    monkeypatch.setattr(
        app.st,
        "columns",
        lambda spec: tuple(
            Column() for _ in range(spec if isinstance(spec, int) else len(spec))
        ),
    )
    monkeypatch.setattr(
        app.st,
        "selectbox",
        lambda *_args, **_kwargs: "OpenPI π0 Base",
    )
    monkeypatch.setattr(app.st, "caption", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        app.st,
        "text_input",
        lambda label, **_kwargs: (
            "/models/pi0_custom" if label == "Base checkpoint" else "cube run"
        ),
    )
    monkeypatch.setattr(
        app.st,
        "checkbox",
        lambda label, **kwargs: (
            wandb_widgets.append((label, kwargs)) or kwargs["value"]
        ),
    )
    monkeypatch.setattr(app.st, "button", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        app.st,
        "toast",
        lambda message, **kwargs: toasts.append((message, kwargs)),
    )
    monkeypatch.setattr(app.st, "rerun", lambda: reruns.append(True))
    registry = SimpleNamespace(active=lambda: None)

    app._render_policy_learning_panel(ds, registry)

    selected, config = launched[0]
    assert selected is ds
    assert config == app._training.PolicyTrainingConfig(
        base_policy="pi0_base",
        base_checkpoint="/models/pi0_custom",
        num_train_steps=12_000,
        batch_size=4,
        finetune_mode="full",
        gpu_devices=2,
        masked_cameras=("wrist_right",),
        job_name="cube run",
        wandb_enabled=True,
    )
    assert "OpenPI π0 Base" in toasts[0][0]
    assert reruns == [True]
    assert wandb_widgets == [
        (
            "Log this run to Weights & Biases",
            {"value": True, "key": "learning_wandb_default_on"},
        )
    ]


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
