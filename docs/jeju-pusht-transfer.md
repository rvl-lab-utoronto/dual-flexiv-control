# Push T verification by policy family, December 17

## Finding

Contact refitting did little for policy ranking. The largest mismatch occurs after placement. A separate empirical estimate of the return phase helps rank the four previously reported methods on Easy. It still underestimates Ours there by 32 percentage points. Curriculum 01 is a candidate for verification. Its advantage over 03 and 09 is within simulation sampling uncertainty.

## What was measured

Each Pearson correlation uses four pairs of rates, one per reported method, against Plot Designer's 20-trial hardware results. The methods are π₀.₅, RoboEngine, RoViAug and Ours. The [original comparison](jeju-pusht-candidates.md) documents checkpoint changes and the November and December camera naming difference. The data used here are retrospective. Prior work used some of these methods to develop the simulator, the return rule, controller, visual assets and resets. Family exclusions apply to the new fits. They cannot make the original rollouts blind. No Curriculum trial enters a fit.

The primary renderer has five matched seeds and 20 positions per condition. The 3D renderer has one matched seed. All new scores reuse archived policy motions, with the original early stop. No new neural policy inference was run. Return tests always use IoU ≥ 0.59 together with EEF Y ≥ 0.17 m at the same frame. Expected return AUC is the mean predicted best IoU while on the left, integrating the survival curve over thresholds 0 to 1 on these stopped trajectories.

| Condition | Original raw AUC r | Return AUC r | Estimated SR r | Estimated SR MAE | All four excluded SR r | 3D estimated SR r |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | .997 | .994 | .989 | 21.6 pp | .970 | .939 |
| Easy | −.142 | .829 | .840 | 13.4 pp | .697 | .758 |
| Hard | .830 | .883 | .903 | 10.9 pp | .861 | .497 |
| Extra hard | — | — | — | 1.0 pp | — | — |

Each family estimate excludes all related training examples across conditions. The common model excluding all four families at once uses just 29 continuations from Uniform. Extra hard has zero observed hardware successes for every method, so there is no variance for Pearson r. A correlation on four methods is very sensitive to a single method. For instance, the estimated SR on Hard orders the three baselines incorrectly despite the high coefficient driven by Ours. The single-seed 3D comparison gives a much weaker result there.

| Method | Nominal estimate / real | Easy estimate / real | Hard estimate / real | Extra hard estimate / real |
|---|---:|---:|---:|---:|
| π₀.₅ | 66.7 / 90 | 17.2 / 15 | 17.2 / 10 | 0 / 0 |
| RoboEngine | 49.0 / 75 | 33.2 / 15 | 16.0 / 5 | 0 / 0 |
| RoViAug | 57.9 / 80 | 36.1 / 35 | 23.6 / 0 | 1.5 / 0 |
| Ours | 85.1 / 100 | 47.8 / 80 | 43.2 / 45 | 2.4 / 0 |

## What changed

Of 247 additional November and December labeled attempts outside complete sets, 235 have local exports in snapshot ac725a9a5eaed568 and are separate from the original 320. GR00T and Curriculum are excluded. Partial sets supply motion examples only. They never enter reported hardware denominators. The family mapping groups both RoboEngine deployments together, both RoViAug deployments together, the per-demo and New122 variants under Ours, and base π₀.₅ variants together. Uniform and Cosmos have separate identities. Curriculum includes all nine candidates.

1. An experimental refit used additional camera and arm paths to fit registration, tip radius, friction, limit surface radius and pressure offset. Each fold excluded the evaluated family. On 11,639 two-second camera windows using matched measured tip paths and the original evaluation registration, mean surface displacement error increased from 6.60 to 6.71 mm. On overlapping two-second branches reanchored to saved simulated states, Easy raw AUC r moved from −.142 to −.143. The short branches cannot measure changed visual feedback or full motion drift. The original dynamics remain in use. The experimental regression adding raw return AUC to the progress model also performed poorly on Easy. These diagnostics are in correlations.csv and dynamics.csv.
2. For the selected return estimator, the checkerboard camera calibration, sparse T tracker and red target outline gave usable tracks for 201 extra attempts. Of these, 125 reached placement and 120 supplied post-placement continuations. The remaining five had already passed or lacked a suffix. The return bank contains 45 baseline π₀.₅, 46 Ours and 29 Uniform trajectories. No RoboEngine or RoViAug continuation qualified. The number available is 75 when excluding π₀.₅, 74 when excluding Ours and 120 for each of the other two. Hardware camera scoring agreed with 179/201 human labels. This coverage can be selective.
3. The estimator keeps each rollout up to two seconds after first placement. It retains earlier simultaneous hits and scores no placement as zero strict success. Otherwise it estimates the remaining best return IoU distribution from real continuations, weighted by placement time, peak and mean IoU, peak EEF Y and withdrawal distance during those two seconds. It uses the remaining time budget and stops real continuations at their first simultaneous hit. Missing camera observations cannot register a success. No future simulated actions after the cutoff enter this estimate. This assumes that policies with similar prefixes have comparable return behavior. A policy-specific failure to withdraw later can be missed. Raw simulator SR and raw AUC remain separate.
4. The new model was evaluated after observing the original discrepancies. The old progress-only hardware predictor refitted under equivalent family exclusions had SR r of .842, .801 and .292 on Nominal, Easy and Hard. The empirical estimator has higher r on those groups, though Nominal absolute error increased from 12.8 to 21.6 points. All four reported families held out together gives another check against method-specific calibration. Neither comparison establishes performance on an unseen curriculum family.

## Curriculum ranking

The prospective estimator uses all 120 available continuations. The four conditions have equal weight. Each row uses 400 simulated trials, with starts shared across policies and repeated across five seeds. Hardware SR is estimated. The AUC column uses the same empirical continuation model.

| SR rank | Curriculum | Estimated SR | Expected return AUC | Easy SR |
|---:|---:|---:|---:|---:|
| 1 | 01 | 41.89% | .39056 | 49.22% |
| 2 | 03 | 40.48% | .37837 | 39.70% |
| 3 | 06 | 38.89% | .37108 | 40.33% |
| 4 | 09 | 38.87% | .37095 | 43.84% |
| 5 | 11 | 38.79% | .36645 | 38.77% |
| 6 | 10 | 38.46% | .36685 | 37.94% |
| 7 | 07 | 38.18% | .36642 | 44.03% |
| 8 | 02 | 36.09% | .34464 | 28.75% |
| 9 | 08 | 35.85% | .34388 | 44.79% |

The shared 29-continuation model also ranks 01 and 03 first and second. Among 5,000 paired bootstrap draws of starts and seeds with the transfer fit fixed, 01 led estimated SR in 58.0%. Its SR advantage over 03 ranged from −4.8 to +7.3 points in the middle 95% of draws. This excludes hardware and model uncertainty. At seed 14488 the original renderer favors 03 by estimated SR and the 3D renderer favors 11. On the four distinct labeled Easy starts from the new Curriculum 09 session, the estimated rate is still 32.2% against zero saved successes. The small subset cannot validate the ranking.

## Reproduction

From the control checkout, with the archived snapshots and five-seed and 3D rollouts present, run the following. The first three Python commands reproduce the contact experiment. They are optional for the return estimator.

```bash
export PYTHONPATH=src:scripts OPENBLAS_NUM_THREADS=1
py=outputs/real2sim/pusht-venv/bin/python
$py scripts/pusht_family_fit.py
$py scripts/pusht_family_replay.py
$py scripts/score_pusht_families.py
$py scripts/pusht_return_transfer.py
$py scripts/score_pusht_transfer.py
$py scripts/bootstrap_pusht_transfer.py
```

Outputs are under `outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815/family-20261217`. The files transfer_correlations.csv, transfer_cells.csv, transfer_trials.csv and curriculum.csv contain the estimates and ranks. The files donors.csv and training.csv document which examples and policy families entered each fit. Use `transfer-Curriculum.npz` for unseen curriculum candidates. For an existing reported family, use its excluded model. No labels or camera recordings are needed to score a new saved rollout.

```python
from pathlib import Path
import numpy as np
from dual_flexiv_control.real2sim.pusht.transfer import Transfer

out = Path("outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815/family-20261217")
model = Transfer.load(out / "transfer-Curriculum.npz")
with np.load(rollout_path) as z:
    expected_return_iou, estimated_sr = model.estimate(z["ious"], z["eef"], int(z["budget"]))
```
