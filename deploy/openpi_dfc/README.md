# π0.5 base for Dual Flexiv

This overlay serves the public `pi05_base` weights with the canonical DFC state/action layout:

- state: 14 joints (`left q[7], right q[7]`);
- action: 16 values (`left q[7], grip, right q[7], grip`);
- joint actions are normalized as deltas from the current joint state;
- gripper actions stay absolute;
- `static_left` fills π0.5's base-camera slot;
- both wrist-camera slots are black and masked.

The global DFC vector contract is separate from the OpenPI-side model
transforms. Policy-endpoint projections (for example stock ALOHA's 14-D vector)
live in the robot client's human-readable `conf/policy/*.yaml`; this overlay
only adapts an already canonical DFC request to OpenPI's internal model slots.

It intentionally does not use `serve_policy.py --env ALOHA`. That shortcut
selects π0.5 base parameters but applies ALOHA's 6-DoF-per-arm joint/gripper
adapter and expects top/wrist camera keys.

The checked-in normalization stats are generated from
`datasets/dfc/handover_bimanual_v2`, the current 14-state/16-action dataset with
0–1 grippers:

```bash
python deploy/openpi_dfc/compute_norm_stats.py \
  --dataset datasets/dfc/handover_bimanual_v2 \
  --output deploy/openpi_dfc/norm_stats.json
```

Run the overlay from an OpenPI checkout/container:

```bash
uv run deploy/openpi_dfc/serve_dfc_policy.py \
  --checkpoint gs://openpi-assets/checkpoints/pi05_base \
  --norm-stats deploy/openpi_dfc/norm_stats.json \
  --port 8000
```

### Test-time RTC

The same checkpoint can be served with inference-time Real-Time Chunking. This
keeps the previous chunk executing while the next chunk is sampled and guides
the flow sampler toward the still-committed prefix:

```bash
uv run deploy/openpi_dfc/serve_dfc_policy.py \
  --checkpoint /path/to/checkpoint \
  --norm-stats /path/to/norm_stats.json \
  --output-space qpos \
  --rtc \
  --port 8000
```

In the dashboard's Policies shelf, choose **OpenPI RTC** from **Server
version** before launching the local server. In Eval, choose the matching
`openpi_rtc` policy type. The client verifies the server's RTC protocol and
sampler settings before motion, so selecting `openpi_rtc` against a standard
OpenPI endpoint fails closed.

This path currently supports JAX π0/π0.5 checkpoints with absolute-qpos DFC
actions. It uses test-time Jacobian guidance only; the checkpoint does not need
RTC-specific training. The default execution horizon, guidance cap, and prefix
taper are `10`, `10.0`, and `exp`, respectively.

The base weights are not fine-tuned on DFC demonstrations. Keep follower
control inhibited and validate the returned trajectories as a dry run before
considering an explicitly fine-tuned checkpoint.

## Fine-tuning

The dashboard has a dedicated **Policy Learning** workspace with its own complete
dataset selector. It lets the operator choose an OpenPI π0 or π0.5 base plus
per-job options before launching. Jobs validate the canonical 14-state /
16-action DFC layout, compute dataset-specific relative-action normalization
stats, and run detached with logs, assets, and checkpoints under
`outputs/train/`. The history below the launch form is persisted as JSON under
`outputs/train/history/`, so running and completed jobs remain visible across
dashboard restarts. Existing pre-registry training logs are imported into that
history on discovery.

The detailed panel selects either low-memory **LoRA** (the default) or
full-parameter fine-tuning. Killarney offers **L40S** and **H100** Slurm jobs;
Borabora offers direct jobs on its **RTX PRO 6000 Blackwell** GPUs. The GPU count
is exposed to OpenPI's FSDP mesh on either executor. The panel also controls
camera masking. `static_left`
maps to OpenPI's base slot; the optional left/right wrist videos map to the two
wrist slots. Checked or unavailable cameras are removed before decode, and
`static_right` remains outside the three-slot OpenPI input contract. At least one
available model camera must remain unmasked, and batch size must be divisible by
the GPU request.
The dashboard defaults can be overridden with `DFC_OPENPI_FINETUNE_MODE`,
`DFC_OPENPI_GPU_DEVICES`, and `DFC_CLUSTER_GPU_TYPE`; the existing checkpoint,
step, and batch environment overrides continue to apply. Cluster walltime is a
per-job choice among the Killarney queue ceilings: 3 hours, 12 hours, 1 day,
3 days, or 7 days. It defaults to 1 day, or to `DFC_CLUSTER_WALLTIME` when that
variable is set to one of those ceilings before the dashboard starts.
Borabora jobs run until completion and are supervised by the dependency-free
staged `training_host_agent.py`; see `docs/training-hosts.md` for paths,
overrides, custom host profiles, and polling behavior.
Weights & Biases logging is enabled by default for both dashboard and direct
launches. Uncheck it in Policy Learning or pass `--no-wandb` to opt out.

The same entry point can be run directly from the OpenPI checkout:

```bash
python /path/to/dual-flexiv-control/deploy/openpi_dfc/train_dfc_policy.py \
  --dataset-repo-id dfc/moose_pick_place \
  --dataset-root /path/to/dual-flexiv-control/datasets/dfc/moose_pick_place \
  --dataset-home /path/to/dual-flexiv-control/datasets \
  --output-dir /path/to/dual-flexiv-control/outputs/train/moose-pi05 \
  --model-type pi05 \
  --finetune-mode lora \
  --gpu-devices 1 \
  --masked-cameras wrist_left,wrist_right \
  --masked-proprio right
```

`--masked-proprio` accepts `left`, `right`, both as a comma-separated value,
or an empty value. Selected normalized seven-joint blocks are zeroed before the
model while action deltas and served absolute joint targets retain the real
state offsets.

The entry point includes a compatibility adapter for the DFC LeRobot v3
layout because this OpenPI checkout pins an older LeRobot reader.

## Force adaLN conditioning

Pass the published fixed-window VAE when training a π0.5 policy:

```bash
python /path/to/dual-flexiv-control/deploy/openpi_dfc/train_dfc_policy.py \
  ... \
  --model-type pi05 \
  --force-conditioning vae_adaln \
  --force-vae-checkpoint /data/james/dfc-policy-learning/jobs/2026-09-02_17-29-03_force-vae-fixed-1s/output/force_vae.pt
```

The checkpoint consumes 15 samples at 15 Hz from the six-axis
`viz.right.wrench` feature (and `viz_meta.right.wrench.valid`), not the
seven-axis joint-torque streams. Its frozen posterior mean has shape `[8, 96]`.
The frozen VAE's `[8, 96]` posterior mean is flattened and projected directly
into the action expert's adaptive RMSNorm conditioning. It is not appended to
the transformer sequence and there is no force-memory attention path. The new
projection is zero-initialized and trains with the policy; the VAE remains
frozen on CPU. Training keeps a run-owned copy and packages it into each
committed checkpoint at `assets/dual_flexiv/force_vae.pt`, so pulled policies
do not depend on another training run's filesystem.

Use `--force-conditioning raw_adaln` for the matched raw-feature ablation. It
applies the same EMA and q01/q99 scaling from the VAE checkpoint, then sends the
normalized `[15, 6]` wrench history directly to the adaLN projection without
running the VAE. Omit both force flags for the matched baseline.

Serve the resulting checkpoint with its packaged VAE, and select
`policy=openpi_force_adaln` on the robot so the 200 Hz wrist-wrench ring is
resampled into the matching one-second history:

```bash
python /path/to/dual-flexiv-control/deploy/openpi_dfc/serve_dfc_policy.py \
  --checkpoint /path/to/force-conditioned/checkpoint \
  --norm-stats /path/to/norm_stats.json \
  --model-type pi05 \
  --force-conditioning vae_adaln \
  --force-vae-checkpoint /path/to/force-conditioned/checkpoint/assets/dual_flexiv/force_vae.pt
```
