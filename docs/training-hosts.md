# DFC training-host contract

Policy Learning treats remote compute as a host-independent contract. A host
profile selects the SSH endpoint, accounts, GPU choices, storage root, runtime,
and one of two executors:

- `slurm`: stage a job and submit an immutable Slurm script. Killarney uses this.
- `direct`: stage the same job and invoke `training_host_agent.py`. Borabora uses
  this for its RTX PRO 6000 Blackwell GPUs.

A third adoption path covers an already-installed learner whose command and
environment are owned by a systemd user service on a `direct` host. **Register
remote policy training** records that service alongside a local dataset,
mirrors its existing log, polls systemd, and makes the normal **Resume** button
start the same unit. It does not accept arbitrary shell commands or rewrite the
remote unit.

The host can be selected directly at the top of the **Policy Learning** tab.
That selector and the always-visible **User** connection card stay synchronized.

Both executors provide the same DFC behavior:

1. Validate and snapshot the selected LeRobot dataset locally.
2. Create a unique job root containing the dataset, DFC OpenPI adapter, command,
   policy metadata, and manifest.
3. Run independently of the dashboard and preserve queued/running/terminal state.
4. Append one remote training log.
5. Mirror that log locally so OpenPI step, ETA, checkpoint, and W&B parsing stay
   host-independent.
6. Keep checkpoints remote until the operator explicitly pulls one with rsync.

## Remote polling inventory

The dashboard performs only the following remote reads:

| Interval/action | Remote work |
| --- | --- |
| Every 5 seconds | Check the selected host's local OpenSSH control socket. This does not contact the host. |
| Every 30 seconds while Policy Learning is visible | Query `sacct` on a Slurm host, read `host_state.json` through the direct-host agent, or inspect a registered systemd user service; then rsync the job log. |
| Once after a terminal transition | Mirror the final log; a successfully mirrored terminal log is not polled again. |
| Explicit **Pull checkpoint** | Rsync the remote output tree with progress reporting and a 30-minute timeout. |

The one- and two-second progress, log, W&B, server, and download fragments read
local files/state only. They do not add remote polling.

## Direct-host agent

`deploy/openpi_dfc/training_host_agent.py` uses only the Python standard library.
DFC stages it with every job, so no daemon, root install, open port, or service
account is required. It:

- detaches the training process from SSH/dashboard lifetime;
- atomically records durable state and return code;
- discovers GPUs with `nvidia-smi`;
- waits for GPUs that have no existing compute processes;
- holds advisory per-GPU file locks so DFC jobs do not collide;
- sets `CUDA_VISIBLE_DEVICES` and starts OpenPI from the configured checkout.

The compute-process check protects jobs already running when a DFC job is
submitted. The locks coordinate DFC jobs. Software launched outside DFC after a
GPU is allocated does not participate in those locks, so a scheduler remains
the stronger option on a heavily shared machine.

## Built-in hosts

Killarney retains all existing environment overrides and users. Borabora is
available in the top **User** card's **Training host** selector with these defaults:

```text
SSH alias:       borabora
SSH user:        james
Job root:        /home/james/dfc-policy-learning/jobs
OpenPI checkout: /home/james/openpi-src
Python:          /home/james/openpi-src/.venv/bin/python
Agent Python:    /usr/bin/python3
GPU:             RTX PRO 6000 Blackwell
Executor:        direct
```

Override them before launching the dashboard with:

```bash
export DFC_BORABORA_HOST=borabora
export DFC_BORABORA_USER=james
export DFC_BORABORA_TRAIN_ROOT=/home/james/dfc-policy-learning/jobs
export DFC_BORABORA_OPENPI_ROOT=/home/james/openpi-src
export DFC_BORABORA_PYTHON=/home/james/openpi-src/.venv/bin/python
export DFC_BORABORA_AGENT_PYTHON=/usr/bin/python3
```

SSH identities can be scoped without reusing a Killarney key:
`DFC_TRAIN_IDENTITY_BORABORA_JAMES`, then
`DFC_TRAIN_IDENTITY_BORABORA`, then `DFC_TRAIN_IDENTITY` are checked in that
order. Normal SSH config/agent authentication is used when none is set.

## Adding another host

Set `DFC_TRAIN_HOSTS_FILE` to a JSON file. Profiles with a new key are appended;
a profile using a built-in key replaces that built-in.

```json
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
      "agent_python": "/usr/bin/python3"
    }
  ]
}
```

The SSH host can be an alias from `~/.ssh/config`. Each host/account pair gets a
separate OpenSSH control socket, so changing hosts cannot accidentally reuse an
authenticated session for another endpoint.
