"""Synthetic policy-learning records for the Policy Learning comparison.

    python docs/nicegui-parity/policy_fixture.py /tmp/dfc-train-fixture

Writes four job records (succeeded, failed, imported without a log, and one
whose fresh log makes its progress bar live) and two pulled policies (one
complete, one with missing files) under the given directory. Start both
dashboards with ``DFC_TRAIN_OUTPUT_ROOT`` set to it; nothing here touches a
real training output root. The "live" job stays live only while its log is
younger than 90 s: ``touch <dir>/fx-live/train.log`` during a measurement.
"""
import datetime as dt
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
os.environ["DFC_TRAIN_OUTPUT_ROOT"] = str(root)
from dual_flexiv_control.dashboard import training as t

def log_text(current, total, remaining, checkpoints, wandb=True):
    lines = ["INFO launching OpenPI training"]
    if wandb:
        lines.append("wandb: View run at https://wandb.ai/sim-team/dfc-sim/runs/abc123xy")
    for step in checkpoints:
        lines.append(f"INFO Saving checkpoint at step {step}")
    lines.append(
        f"Progress on: {current}it/{total}it rate:2.1it/s remaining:{remaining} elapsed:1:02:03"
    )
    return "\n".join(lines) + "\n"

def job(job_id, state, rc, started, *, name, log=None, command=("python", "scripts/train.py", "dfc_sim", "--exp-name", "fixture"),
        detail="", wandb=True, steps=20000, mode="lora"):
    out = root / job_id
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    if log is not None:
        log_path.write_text(log)
    config = t.PolicyTrainingConfig(num_train_steps=steps, job_name=name, wandb_enabled=wandb, finetune_mode=mode)
    record = t.PolicyTrainingJob(
        job_id=job_id, repo_id="dfc/charger_alignment", policy_type=t.POLICY_TYPE,
        policy_label=t.POLICY_LABEL, pid=0, output_dir=str(out / "output"), log_path=str(log_path),
        command=tuple(command), config=config, returncode=rc, state=state, started_at=started,
        finished_at=started, record_path=str(t._history_root() / f"{job_id}.json"), detail=detail,
        dataset_num_episodes=42, dataset_duration_s=1830.0,
    )
    t._write_job(record)
    return record

done = job("fx-succeeded", "succeeded", 0, "2026-12-05T09:12:00-05:00", name="replug-lora",
           log=log_text("20.0k", "20.0k", "0:00", (5000, 10000, 15000, 19999)))
job("fx-failed", "failed", 1, "2026-12-06T14:40:00-05:00", name="replug-full",
    log=log_text("7.50k", "20.0k", "1:49:39", (5000,)), detail="Training exited with code 1.", mode="full")
job("fx-interrupted", "interrupted", None, "2026-12-04T08:00:00-05:00", name="replug-imported",
    command=(), wandb=False, detail="The persistent runner is no longer active.")
job("fx-live", "interrupted", None, "2026-12-07T23:30:00-05:00", name="replug-live",
    log=log_text("3.20k", "20.0k", "2:13:20", (2000,)), detail="The persistent runner is no longer active.")

def policy(policy_id, source, complete):
    ckpt = root / source / "output" / "19999"
    stats = root / source / "output" / "norm_stats.json"
    if complete:
        (ckpt / "params").mkdir(parents=True, exist_ok=True)
        (ckpt / "_CHECKPOINT_METADATA").write_text("{}")
        (ckpt / "params" / "_METADATA").write_text("{}")
        (ckpt / "params" / "manifest.ocdbt").write_text("x")
        stats.write_text("{}")
    record = t.PulledPolicy(
        policy_id=policy_id, source_job_id=source, repo_id="dfc/charger_alignment",
        policy_type=t.POLICY_TYPE, policy_label=t.POLICY_LABEL, checkpoint=str(ckpt),
        norm_stats=str(stats), config=done.config, pulled_at=dt.datetime.now().astimezone().isoformat(timespec="seconds") if complete else "2026-12-01T00:00:00-05:00",
        record_path=str(t._policy_record_path(policy_id)),
    )
    t._write_policy(record)

policy("fx-succeeded", "fx-succeeded", True)
policy("fx-missing", "fx-gone", False)
for p in t.pulled_policies():
    print(p.policy_id, t.pulled_policy_available(p), p.checkpoint)
for j in t.history(refresh_cluster=False):
    print(j.job_id, j.state, t.training_progress(j), t.wandb_run_url(j))
