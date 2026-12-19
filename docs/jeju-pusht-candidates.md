# Evaluating new Push T checkpoints

The [candidate runner](../scripts/eval_pusht_candidates.py) runs an offline
Jeju policy in closed loop without requiring an existing hardware evaluation.
It uses the [frozen scoring method](jeju-pusht-ranking.md#frozen-scoring-method),
the calibrated scene for each condition, the same training reset bank and
the same 1,500-tick controller schedule distribution as the existing policies.

## December 12 results

**Curriculum 01** (Tamia 929557, difficulty target 1.65) led the forecasts on
both seeds. Its equal-weight forecast of 57.64% was 7.23 percentage points
above **Ours** (50.42%). In 5,000 paired simulation resamples, Curriculum 01
ranked first in 83.06%. The middle 95% of its forecast differences from Ours
ranged from +0.03 to +12.86 points. This does not measure transfer error or
adjust for selection among nine candidates.

**Curriculum 09** (Fir 9365864, learning progress) led strict success at
50/160. Curriculum 01 scored 47/160 and Ours scored 32/160. Stopping each
rollout at its first exit from the observed training workspace changed
those counts to 50, 46 and 30. The two leaders stayed the same. Ours has
45/80 reported hardware successes. No hardware result is available for the
new candidates.

| Plot Designer condition | Forecast vs hardware Pearson r | Mean absolute error |
|---|---:|---:|
| Nominal | 0.947 | 10.4 pp |
| Easy | 0.831 | 22.4 pp |
| Hard | 0.554 | 21.6 pp |
| Extra hard | Undefined | 8.0 pp |

Each row compares the same four reported methods. The large errors on
Easy and Hard limit confidence in the estimated gain on hardware.

## Inputs

Use a converted LeRobot 0.6.2 π0.5 checkpoint with the Jeju high-right and
wrist image contract, 16-step velocity predictions at 15 Hz, and the original
eight-dimensional state and action statistics. A candidate JSON file has
the following format.

```json
{
  "name": "candidate_one",
  "checkpoint": "/absolute/path/to/converted_directory",
  "normalization": "/absolute/path/to/norm_stats.json"
}
```

The converted directory contains `model.safetensors` and
`paligemma_tokenizer.model`. Each panel records hashes of the weights,
tokenizer and normalization along with any additional JSON fields. A change
requires a fresh run name. All four deployments use the same task instruction.
The runner checks both training panel fingerprints, including the controller,
renderer, camera assets, wrist calibration and success rule, before rollout.

## Reported Push T methods

The comparison follows the Push T panel of Plot Designer's
`mug_ours_auxq2_levels_short` in the paper's `mug_baselines_comparison.pdf`.
The four visible methods with measurements after the requested exclusion
appear below in figure order. Each count is out of 20. **Curriculum** names
the prospective sweep and has no reported Push T measurements.

| Method | Nominal | Easy | Hard | Extra hard | Hardware mean |
|---|---:|---:|---:|---:|---:|
| π₀.₅ | 18 | 3 | 2 | 0 | 28.75% |
| RoboEngine | 15 | 3 | 1 | 0 | 23.75% |
| RoViAug | 16 | 7 | 0 | 0 | 28.75% |
| Ours | 20 | 16 | 9 | 0 | 56.25% |

The [report mapping](../scripts/pusht_reported.py) stores the hashes of
the comparison and view specifications, the hardware counts and the exact
simulated checkpoint in each cell. The hardware columns reproduce the figure.
Some exported evaluation records have missing labels. In particular, the
figure places π₀.₅'s two successes under Hard. The earlier Jeju series calls
that checkered-table setup `hard`. The exported labels alone cannot verify
every cell. Missing labels are never converted to failures.

| Method | Nominal and Easy | Hard and Extra hard |
|---|---|---|
| π₀.₅ | `cba3186e4ef876d2` | `cba3186e4ef876d2` |
| RoboEngine | `7fe273b13dfdb278` | `20c34ad1869db824` |
| RoViAug | `653033ed174b6cba` | `653033ed174b6cba` |
| Ours | `bf713330bb932ee9` | `bf713330bb932ee9` |

RoboEngine changed checkpoints with the camera change. Its mean describes
the method as deployed across the four conditions. The two harder Jeju runs
used the 30k checkpoint, while the first two used the 20k checkpoint.
The simulator holds the budget fixed at 1,500 ticks. Some earlier π₀.₅
hardware trials had longer budgets. Correlations across four published
methods are descriptive. The frozen fit has already seen some of the
checkpoints and the Extra hard hardware rates are all zero.

## Matching Extra hard

In the December figure the dashboard keys `nominal`, `easy`, `medium`
and `hard` map to Nominal, Easy, Hard and Extra hard. November's `hard`
camera bank used a checkered cloth. The [December runner](../scripts/eval_pusht_december.py)
keeps the original resets, arm posture, timing and dynamics, while replacing
both camera views for Extra hard. The scorer and ranker stay frozen.

- The [static builder](../scripts/build_pusht_december_scene.py) uses all 20
  December 1 recordings from **Ours**, a training checkpoint. It registers
  the pusher from measured joints, reconstructs the board for each lighting
  setting and keeps 1,768 references indexed by tip location. Median tip
  reprojection error on 683 fitted observations is 2.36 pixels at 448 × 252.
- The [wrist builder](../scripts/build_pusht_december_wrist.py) recovers the
  repeating floral pattern, goal and return mark from three paired clips.
  Both views follow a common cycle of blue, cyan and red light, approximately
  47 ticks per phase. The starting phase is shared by position and seed.
- These are approximations. Foreground masks can clip the arm or retain
  fragments. The synthetic lighting and shadows differ from the camera
  exposures. The new condition has no independent calibration of its forecast.
  Treat a high estimate on Extra hard with particular caution.

## Commands

Run from the DFC checkout. Inputs for the scene builders are under
`outputs/real2sim/pusht-work/perclip/extra`. They mirror the Jeju data
and video subdirectories for the recorded **Ours** deployment. Episodes
60–79 map to files 061–080. Include all 20 static videos and joint records
and wrist files 061, 065 and 071. Both builders use CPU and ffmpeg.

```bash
gpu=$HOME/lerobot-rtc/.venv/bin/python
py=outputs/real2sim/pusht-venv/bin/python
base=outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815
sweep=outputs/real2sim/pusht-work/perclip

# Build once, in a new workspace with the training snapshot available.
"$py" scripts/build_pusht_december_scene.py
"$py" scripts/build_pusht_december_wrist.py

# Reuse the original train and holdout panels in the first three views.
# Reference JSON files use the full checkpoint ID as their name.
"$gpu" scripts/eval_pusht_december.py --also-hard \
  --candidates "$sweep/refs/cba3.json" "$sweep/refs/20c3.json"
"$gpu" scripts/eval_pusht_december.py \
  --candidates "$sweep/refs/6530.json" "$sweep/refs/bf71.json"
```

For a new candidate, use a distinct run name and a JSON file as shown above.
The two seed records must identify the same model and metadata. The first
command evaluates the three unchanged conditions, the second computes their
features, and the last runs both seeds in the December scene.

```bash
candidate="$sweep/01_diff_target_e165.json"
for seed in 571 9901
do
  "$gpu" scripts/eval_pusht_candidates.py --candidates "$candidate" \
    --run example-01 --seed "$seed" --conditions nominal easy medium
done
"$py" scripts/eval_pusht_candidates.py --candidates "$candidate" \
  --run example-01 --score --conditions nominal easy medium
"$gpu" scripts/eval_pusht_december.py --candidates "$candidate"
```

Add `--prepare-only` to the GPU commands to pin the configuration without
starting rollouts. A resumed run reuses its trajectories. The initial sweep
also ran the original fourth scene. With `--designer`, the summarizer
validates those older records and replaces the fourth result with the
December run for every policy. Missing December data stops the report.

```bash
report="$base/candidates/perclip-20261212"
"$py" scripts/summarize_pusht_candidates.py --designer --output "$report" \
  --runs perclip-01 perclip-02 perclip-03 perclip-06 perclip-07 \
    perclip-08 perclip-09 perclip-10 perclip-11
"$py" scripts/plot_pusht_candidates.py "$report/summary.json"
"$py" scripts/audit_pusht_candidates.py "$report/summary.json"
```

`comparison.csv` and `comparison.png` compare the highest mean forecast to the four reported
methods. `agreement.png` plots the 16 published hardware rates against their forecasts, colored by difficulty. `ranking.png` shows all new variants against **Ours**. Use
`summary.csv` for the individual seeds and pooled results. The `level` and
`method` columns use figure labels. The `condition` and `policy` fields are
lookup keys. `summary.json` additionally records the provenance of each cell
and correlations against the reported rates. The workspace audit recomputes
the scores up to the first exit from the range of training tip coordinates.


The [comparison](../scripts/summarize_pusht_candidates.py) independently
recomputes features for all candidate traces and rejects missing files,
reused weight digests, mismatched seed banks and stale scores. The pooled
rows in `summary.csv` combine both seeds. Each policy has 40 rollouts per
condition. The two seeds reuse the same 20 starting positions.

- **Strict SR** counts any frame with IoU ≥ 0.59 and EEF Y ≥ +0.17 m
  simultaneously. It retains the full placement and left-return requirement.
- **Predicted SR** applies the previously frozen calibration to the mean
  running maximum IoU. It rewards early, accurate alignment. A policy that
  stays near the goal and never returns can still get a high estimate.
- The **mean** gives each condition one quarter of the weight. This is an
  assumed deployment mix. Consult the individual columns when one condition
  matters more. Only a few of the harder hardware
  groups were available during calibration.
- **Win support** resamples seeds and positions in 5,000 paired draws with a
  fixed calibration. It splits first-place ties equally. The report also
  separates strict wins over **Ours** from ties. The interval for the
  difference from **Ours** uses the same draws for both policies. These
  intervals quantify sensitivity to simulation sampling only.

## Per-clip curriculum sweep

The December 12 evaluation uses the 30,000-step Push T sweep from the
ACME curriculum project. The final Orbax step is 29,999. The original
Tamia jobs were copied to Fir. Inputs came from the final checkpoint's
`params` tree and `assets/acme/norm_stats.json`, avoiding the incomplete
package for run 1 and the missing-statistics warning in the packaged models.
The serving converter is the same OpenPI-to-LeRobot converter used for
**Ours**. All normalization hashes match **Ours**. The candidate descriptions
include the recipe, training job ID, source directory and weight hashes.

| Run | Metric and sampling | Job | Evaluation GPU |
|---|---|---|---|
| 01 | Difficulty, target ε = 1.65 | Tamia 929557 | Borabora |
| 02 | ‖ω‖, low to high | Tamia 929281 | Local |
| 03 | Difficulty, low to high | Tamia 929515 | Local |
| 04 | ‖ω‖, high to low | Tamia 938497 | Pending |
| 05 | Difficulty, high to low | Tamia 938498 | Pending |
| 06 | Difficulty, favor hard edits | Fir 9365768 | Borabora |
| 07 | ‖ω‖, favor large changes | Fir 9365802 | Local |
| 08 | Auxiliary view error, low to high | Fir 9365820 | Borabora |
| 09 | Learning progress, favor fast improvement | Fir 9365864 | Local |
| 10 | Difficulty, favor easy edits | Fir 9366043 | Borabora |
| 11 | ‖ω‖, favor small changes | Fir 9366093 | Local |

The local RTX 5090 and Borabora RTX PRO 6000 use the same frozen simulator
and converted model format. Both seeds of a policy run on one GPU. GPU
kernels can introduce numerical differences between machines. Each complete
candidate output and its trajectories are stored in the local
`closed_loop/1fcac7ed9149d815/candidates` directory. Descriptors for
remote runs retain their original remote paths for provenance. To rerun
locally use the matching local JSON and a new run name.
