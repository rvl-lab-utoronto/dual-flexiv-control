# Jeju Push T with an articulated Panda

This opt-in camera uses the frozen `1fcac7ed9149d815` simulator and the per-clip replicate plan. It writes to `outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815/mesh/`. The original policy rankings still use their original cameras.

## Reproduce the four-condition check

Run from the project root. The prepared assets are in `mesh/assets/`. To rebuild them locally, run `outputs/real2sim/pusht-venv/bin/python scripts/build_pusht3d.py`. The builder needs the synchronized training observations, the frozen training-frame caches, the December training clips 61–80 in `outputs/real2sim/pusht-work/perclip/extra/static/`, and the PyBullet Panda package in the project virtual environment. Supply `--panda` to change the `franka_panda` directory. The OBJ meshes and their material atlas come from that package.

```bash
policy_python="$HOME/lerobot-rtc/.venv/bin/python"
sim_python=outputs/real2sim/pusht-venv/bin/python
"$policy_python" scripts/eval_pusht3d.py --run smoke09 --checkpoint 09_progress_high --seed 14488 --position 03
"$sim_python" scripts/render_pusht3d.py --run smoke09 --native
"$policy_python" scripts/render_pusht3d.py --run smoke09
"$sim_python" scripts/render_pusht3d.py
```

Use a fresh run name when changing assets, camera code or the set of positions. Omit `--position` to evaluate all 20 resets. The evaluation accepts the internal condition keys `nominal`, `easy`, `medium`, `hard` for Nominal, Easy, Hard and Extra hard, respectively. The policy and wrist color network require CUDA.

The export commands use the existing camera cache for the checkpoint, seed and start. To prepare another cache for another position or checkpoint, use `scripts/render_pusht_replicates.py` with the original replicates folder and `--checkpoint`, `--position`, `--seed` and `--out`. Pass that output directory to `scripts/render_pusht3d.py --cache`.

## Score the matched 13-policy panel

The single-seed comparison uses the same 20 positions in each condition on both renderers. The frozen plan assigns 14 checkpoints to 13 methods because RoboEngine switches checkpoints between camera views. Each method contributes 80 trials per renderer. The four example trajectories in `smoke09` are separate from this comparison.

```bash
set -e
policy_python="$HOME/lerobot-rtc/.venv/bin/python"
sim_python=outputs/real2sim/pusht-venv/bin/python
base=outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815
plan="$base/candidates/perclip-20261212/replicates/plan.json"
"$sim_python" -c 'import json,sys
for job in json.load(open(sys.argv[1]))["jobs"]:
    print(job["checkpoint"])' "$plan" |
while read -r checkpoint
do
    "$policy_python" scripts/eval_pusht3d.py --run iou09 --seed 14488 --checkpoint "$checkpoint"
done
"$sim_python" scripts/score_pusht3d.py --run iou09 --seed 14488
```

The scorer checks each saved trajectory against the frozen reset, computes IoU from T poses and EEF Y from joint positions, and verifies first-success timing. Results go to `mesh/iou09/`. The `matched/` subdirectory holds the previous renderer's results on the same seed. `comparison.csv` gives 3D minus previous values with the four conditions weighted equally in the pooled rows.

- **IoU AUC** is the average over trials of the highest IoU reached while the EEF is on the left. It equals the area under the success-rate curve over thresholds 0 to 1. The 0.44 readout is an alternative threshold. The calibrated success rule stays at 0.59.
- **Early ROC AUC** uses peak IoU in the first 10 seconds to predict later simulated success at 0.59 with a left return. A policy needs both successes and failures for this metric to be defined.
- Successful trials stop on their first qualifying frame. The observed curve above 0.59 is a lower bound. `auc_to_stop` measures area from 0 to 0.59 and has a maximum of 0.59.

## What the policy sees

- The external camera renders all seven joints from the current simulated joint vector. A depth buffer resolves occlusion between the links, hand, tool and T. The table projection stays fixed while the vertical projection is fitted to training-image edges. The dynamic scene is aligned to the painted goal in each background.
- During asset preparation the builder projects the mesh into training frames, discards occluded and silhouette-edge samples, then blends the per-vertex median with the mesh material. Unseen surfaces retain the material under estimated lighting. The tool and wrist-camera housing use approximate geometry. The flexible cable is omitted.
- The T cap uses a rectified training photograph. Its walls use measured lit and shaded colors. Each condition has a fixed photographic background, with three synchronized lighting phases for Extra hard. The backgrounds include stationary clutter and filled regions behind the robot. They do not provide parallax or movable props.
- The wrist retains its calibrated tabletop projection, photographed hand mask, one-tick delay and color correction. It also uses the new cap texture. The policy gets both views at 224 × 126 before network letterboxing.
- Scoring still uses simultaneous IoU ≥ 0.59 and robot-base EEF Y ≥ 0.17 m at any tick.

## Interpreting the exports

`mesh/renders/matched.mp4` renders identical saved motions with both cameras. `matched.json` reports the 95th percentile of the mean absolute change between consecutive external-camera RGB frames on the 0–255 scale, before encoding. The 210-tick windows are selected around the original peak overlap. This measures visual continuity and is sensitive to background and lighting changes.

`mesh/renders/smoke09/native.mp4` shows the first 30 simulated seconds of new closed-loop runs at 2× speed before blur and resize. The four individual videos show the complete 15 Hz trajectories, including frames between policy requests. `comparison-4x.mp4` combines them. A single reset per condition checks the integration. Estimating real-world correlation requires a separate held-out policy evaluation.
