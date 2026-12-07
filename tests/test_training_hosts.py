"""Host profiles and the scheduler-free remote training runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time


def test_builtin_hosts_expose_slurm_and_borabora_direct(monkeypatch):
    from dual_flexiv_control.dashboard import training_hosts

    monkeypatch.delenv("DFC_TRAIN_HOSTS_FILE", raising=False)
    hosts = {host.key: host for host in training_hosts.configured_training_hosts()}

    assert hosts["killarney"].executor == "slurm"
    assert hosts["killarney"].root_for("kutyash").startswith("/scratch/kutyash/")
    assert hosts["borabora"].executor == "direct"
    assert hosts["borabora"].users == ("james",)
    assert hosts["borabora"].gpu_types == ("rtx_pro_6000_blackwell",)
    assert hosts["borabora"].root_for("james").startswith("/home/james/")


def test_custom_profile_file_can_add_a_direct_training_host(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import training_hosts

    path = tmp_path / "hosts.json"
    path.write_text(
        json.dumps(
            {
                "hosts": [
                    {
                        "key": "lab-gpu",
                        "label": "Lab GPU",
                        "ssh_host": "lab-gpu",
                        "users": ["robot"],
                        "executor": "direct",
                        "remote_root": "/srv/dfc/{user}/jobs",
                        "gpu_types": ["rtx_pro_6000_blackwell"],
                        "gpu_labels": {
                            "rtx_pro_6000_blackwell": "RTX PRO 6000 Blackwell"
                        },
                        "openpi_root": "/srv/openpi",
                        "python_executable": "/srv/openpi/.venv/bin/python",
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("DFC_TRAIN_HOSTS_FILE", str(path))

    host = training_hosts.training_host("lab-gpu")

    assert host.label == "Lab GPU"
    assert host.root_for("robot") == "/srv/dfc/robot/jobs"


def test_borabora_launch_uses_direct_agent_contract(tmp_path, monkeypatch):
    from types import SimpleNamespace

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
    output_dir = tmp_path / "outputs" / "direct-run"
    log_path = tmp_path / "outputs" / "direct-run.log"
    remote_calls = []
    transfers = []

    class Manager:
        def __init__(self, *, user=None, host=None, socket_scope=None):
            assert socket_scope == "borabora"
            self.user = user or "james"
            self.host = host or "borabora"
            self.target = f"{self.user}@{self.host}"

        @staticmethod
        def status():
            return SimpleNamespace(connected=True, detail="connected")

        @staticmethod
        def run_login(command, **kwargs):
            remote_calls.append((command, kwargs))
            stdout = json.dumps({"job_id": "8123", "pid": 8123})
            if "training_host_agent.py" not in " ".join(command):
                stdout = ""
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    monkeypatch.setattr(training, "_job_paths", lambda *_args: (output_dir, log_path))
    monkeypatch.setattr(
        training,
        "_rsync_to_cluster",
        lambda manager, sources, destination, **kwargs: transfers.append(
            (sources, destination, kwargs)
        ),
    )
    ds = SimpleNamespace(
        repo_id="dfc/current",
        path=str(dataset_root),
        num_episodes=4,
        num_frames=400,
        fps=10,
        video_keys=("observation.images.static_left",),
    )
    config = training.PolicyTrainingConfig(
        gpu_type="rtx_pro_6000_blackwell",
        walltime="unlimited",
        masked_cameras=("wrist_left", "wrist_right"),
        job_name="blackwell",
    )

    job = training.launch(
        ds,
        config,
        cluster_user="james",
        training_host="borabora",
    )

    assert job.backend == "remote"
    assert job.training_host == "borabora"
    assert job.host_executor == "direct"
    assert job.cluster_target == "james@borabora"
    assert job.cluster_job_id == "8123"
    assert job.config.walltime == "unlimited"
    assert job.command[0] == "/home/james/openpi-src/.venv/bin/python"
    submission = remote_calls[-1][0]
    assert "submit" in submission
    assert "--gpu-count" in submission
    assert "CUDA_VISIBLE_DEVICES" not in " ".join(submission)
    assert len(transfers) == 3
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert manifest["training_host"] == "borabora"
    assert manifest["host_executor"] == "direct"
    assert manifest["remote_job_id"] == "8123"


def test_direct_agent_detaches_and_persists_terminal_status(tmp_path):
    agent = (
        Path(__file__).resolve().parents[1]
        / "deploy"
        / "openpi_dfc"
        / "training_host_agent.py"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    nvidia_smi = bin_dir / "nvidia-smi"
    nvidia_smi.write_text(
        """#!/bin/sh
case "$*" in
  *--query-gpu=index,uuid*) printf '0, GPU-test-0\\n' ;;
  *--query-compute-apps=gpu_uuid*) exit 0 ;;
  *) exit 1 ;;
esac
"""
    )
    nvidia_smi.chmod(0o755)
    state = tmp_path / "state.json"
    log = tmp_path / "train.log"
    output = tmp_path / "result.txt"
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    result = subprocess.run(
        [
            sys.executable,
            str(agent),
            "submit",
            "--state-path",
            str(state),
            "--log-path",
            str(log),
            "--working-directory",
            str(tmp_path),
            "--lock-root",
            str(tmp_path / "locks"),
            "--gpu-count",
            "1",
            "--env",
            "TEST_VALUE=ready",
            "--",
            sys.executable,
            "-c",
            (
                "import os, pathlib; "
                f"pathlib.Path({str(output)!r}).write_text("
                "os.environ['TEST_VALUE'] + ':' + os.environ['CUDA_VISIBLE_DEVICES'])"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["pid"] > 0

    deadline = time.monotonic() + 5
    payload = {}
    while time.monotonic() < deadline:
        status = subprocess.run(
            [
                sys.executable,
                str(agent),
                "status",
                "--state-path",
                str(state),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(status.stdout)
        if payload.get("state") in {"succeeded", "failed"}:
            break
        time.sleep(0.05)

    assert payload["state"] == "succeeded"
    assert payload["returncode"] == 0
    assert output.read_text() == "ready:0"


def test_borabora_status_uses_agent_and_mirrors_log(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import training

    record = tmp_path / "history" / "direct-run.json"
    log = tmp_path / "direct-run.log"
    job = training.PolicyTrainingJob(
        job_id="direct-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir=str(tmp_path / "direct-run"),
        log_path=str(log),
        command=("python", "train.py"),
        config=training.PolicyTrainingConfig(
            gpu_type="rtx_pro_6000_blackwell",
            walltime="unlimited",
        ),
        returncode=None,
        state="running",
        started_at="2026-09-01T10:00:00-04:00",
        record_path=str(record),
        backend="remote",
        training_host="borabora",
        host_executor="direct",
        cluster_target="rvl_root@borabora",
        cluster_job_id="8123",
        remote_output_dir=(
            "/home/rvl_root/dfc-policy-learning/jobs/direct-run/output"
        ),
        remote_log_path=(
            "/home/rvl_root/dfc-policy-learning/jobs/direct-run/train.log"
        ),
    )
    calls = []

    class Manager:
        def __init__(self, **kwargs):
            calls.append(("connect", kwargs))

        @staticmethod
        def status():
            return SimpleNamespace(connected=True)

        @staticmethod
        def run_login(command, **kwargs):
            calls.append(("status", command, kwargs))
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps(
                    {
                        "state": "succeeded",
                        "returncode": 0,
                        "finished_at": "2026-09-01T11:00:00-04:00",
                        "detail": "Training process exited with status 0.",
                    }
                ),
                stderr="",
            )

    def mirror(_manager, source, destination):
        calls.append(("mirror", source, destination))
        destination.write_text("Progress on: 20k/20kit\n")

    monkeypatch.setenv("DFC_TRAIN_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.setattr(training._cluster, "ClusterSocketManager", Manager)
    monkeypatch.setattr(training, "_rsync_from_cluster", mirror)
    training._write_job(job)

    refreshed = training.history()[0]

    assert refreshed.state == "succeeded"
    assert refreshed.returncode == 0
    assert refreshed.log_synced_at
    status_command = next(call[1] for call in calls if call[0] == "status")
    assert "training_host_agent.py" in " ".join(status_command)
    assert any(call[0] == "mirror" for call in calls)


def test_job_retains_polling_contract_if_custom_profile_is_removed(monkeypatch):
    from dual_flexiv_control.dashboard import training

    monkeypatch.setattr(
        training._training_hosts,
        "training_host",
        lambda _key: (_ for _ in ()).throw(ValueError("profile removed")),
    )
    job = training.PolicyTrainingJob(
        job_id="remote-run",
        repo_id="dfc/replug",
        policy_type="pi05",
        policy_label="OpenPI π0.5 Base",
        pid=0,
        output_dir="/tmp/remote-run",
        log_path="/tmp/remote-run.log",
        command=(),
        config=training.PolicyTrainingConfig(
            gpu_type="custom-gpu", walltime="unlimited"
        ),
        returncode=None,
        state="running",
        started_at="2026-09-01T10:00:00-04:00",
        backend="remote",
        training_host="retired-host",
        host_executor="direct",
        host_agent_python="/opt/dfc/python3",
        cluster_target="robot@retired.example",
        remote_output_dir="/srv/dfc/jobs/remote-run/output",
    )

    recovered = training.job_training_host(job)

    assert recovered.key == "retired-host"
    assert recovered.ssh_host == "retired.example"
    assert recovered.agent_python == "/opt/dfc/python3"
    assert recovered.executor == "direct"
