# Ranking Jeju Push T policies

This experiment asks whether the simulator can select the checkpoint with the
highest **operator-labeled success rate** on hardware. Compare candidates
within an evaluation condition. A pooled correlation can be high just because
the nominal runs are easier.

To evaluate new checkpoints, see [the prospective evaluation instructions](jeju-pusht-candidates.md).

## Results on the two frozen seeds

**BGRoom won on hardware and ranked first on both simulation seeds** in
nominal, easy and medium when all measured candidates were included.
BGRoom was in the tuning set. Strict simulation alone selected NoAux on
nominal and ViAugFT on easy, which would have cost 15 and 45 percentage
points of observed hardware success respectively. The complete comparison
has 16 groups, each with 20 human trials and 40 simulated runs. Across these
groups strict simulation counted 152/640 successes versus 166/320 human
successes. The 80 additional camera-shift runs have no corresponding
hardware labels and are excluded from these totals.

| Condition | Policies | Strict SR Pearson r | Estimated SR Pearson r | Correct estimated orderings | BGRoom hardware SR | BGRoom first in resamples |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 7 | 0.388 | 0.843 | 17/18 | 100% | 79.6% |
| Easy | 6 | 0.306 | 0.736 | 13/14 | 80% | 42.8% |
| Medium | 2 | 1.000 | 1.000 | 1/1 | 45% | 58.5% |
| Hard | 1 | Undefined | Undefined | None | Unmeasured | Unmeasured |

The two-policy medium coefficient describes one ordering. Hard has only
All327. After centering within each condition, correlation with the human
rates rose from 0.294 for strict simulation to 0.666 for the predictor.
Restricting nominal and easy to matching camera, budget and control settings
leaves 12/12 and 5/6 correct orderings, respectively. On the five policies
with both nominal and easy trials, the equal-weight estimate ranked all
nine unequal pairs correctly. BGRoom scored 36/40 on hardware and was first
in 79.2% of paired simulation resamples.

### What the holdout establishes

The model ranked **18/19** unequal pairs involving a reserved checkpoint
correctly on each seed and on their mean. Strict completion ranked 16/19
correctly on the mean. Of the 19 comparisons, 17 compare a reserved policy
with a tuning policy. These comparisons reuse policies and starts and are
statistically dependent. All 13 observed gaps of at least two successes
were ordered correctly. This breakdown is descriptive.

For **the two reserved checkpoints alone**, the model got one of two direct
comparisons right. Relit beat ViAugFT 17 to 16 on nominal, while ViAugFT
beat Relit 7 to 6 on easy. The estimate favored Relit both times. Strict
simulation got both orders right. Both policies won 23/40 on hardware
across nominal and easy. The data cannot establish a unique winner between
them across those two conditions.

| Reserved policy | Condition | Human successes | Strict sim SR | Predicted hardware SR |
|---|---|---:|---:|---:|
| Relit | Nominal | 17/20 | 40.0% | 80.8% |
| ViAugFT | Nominal | 16/20 | 27.5% | 70.9% |
| Relit | Easy | 6/20 | 5.0% | 56.4% |
| ViAugFT | Easy | 7/20 | 22.5% | 52.3% |
| ViAugFT | Medium | 0/20 | 2.5% | 41.5% |

The five reserved forecasts were saved before comparison and matched the
validation report. Mean absolute error was 19.7 percentage points, down
from 27.5 for strict simulation. ViAugFT medium was the largest miss. The
data support shortlisting across the full 20-position protocol. Close choices,
different start distributions and absolute success-rate forecasts remain
uncertain. The frozen model has not been adjusted using these results.

The report and plot are in the snapshot's `ranking` directory as
`validation.json` and `validation.ranking.png`. The SHA-256 of
`forecasts.json` is
`ebdebc67e0dc437722877304b86295b995a531d81e9ce679885512859fc36b50`.

## What counts

- A strict simulated success requires T IoU of at least **0.59** and robot-base
  EEF Y of at least **+0.17 m** on the same frame, at any point by the deadline.
  A placement without a left return scores zero. The scorer checks the start,
  budget and stop time and recalculates IoU and EEF Y from poses and joints.
- The **estimated hardware rate** is a separate prediction from simulated
  trajectories. Its target is the fraction of the 20 human labels marked
  successful. The fit uses neither policy identifiers nor test outcomes as
  input features. Its values are unsuitable for labeling individual episodes.
- Two hardware evaluations with real SR 17/20 are tied. All order checks
  exclude hardware ties, retain simulated ties separately and report the cost
  in real SR of picking the lower-performing policy. For tied top estimates
  the cost averages over the tied candidates.
- The additional balanced comparison gives nominal and easy equal weight.
  Only policies with all 20 hardware trials in **both** conditions enter it.
  No result is filled in for a missing policy and condition.

## Cohort and design

Use [the Jeju hardware snapshot and partition](real2sim-pusht.md#policy-holdout-for-continued-tuning).
The original 320 complete November and December trials are split by checkpoint.
Six policies contribute 220 tuning trials. Relit and ViAugFT contribute 100
reserved trials. Earlier work had already reported aggregate rates for those
checkpoints, so this tests generalization from this tuning pass.

[The panel runner](../scripts/eval_pusht_panel.py) builds one bank of 20
training-derived starts per condition. The same poses, posture, camera slot,
1,500-tick horizon, sampled request timing and position-specific noise are used
for every candidate in that condition and seed. The selector favors measured
poses near the other resets in translation and angle. The selected scenes
still depend on the training donors. Two seeds vary the policy noise and
the shared schedule. They do not produce 40 independent hardware labels.

This standardizes the task for candidate selection. Some recorded runs had
other camera slots, earlier controller settings or different time limits.
The report includes a separate comparison restricted to complete groups with
the same camera slot, control regime and deadline. For example, DROID 222
used the earlier easy setup and All327 included longer nominal and easy runs.

[Calibration](../src/dual_flexiv_control/real2sim/pusht/ranking.py) fits a
regularized binomial regression to group means, with 20 labels per group
regardless of the number of simulation seeds. Nonnegative coefficients favor
policies that perform better in simulation. A slope prior with standard
deviation two limits the influence of any one feature. The intercept is free.

The training diagnostics compare strict success, placement alone and models
using additional signals. Leftward gain measures the furthest increase in Y
between the first aligned frame and later aligned frames, capped at one T
width. Early placement measures the fraction of the horizon remaining at first
alignment. The precision model uses strict completion, the fraction reaching
IoU 0.80, and mean running maximum IoU over the horizon. On an early success,
the running maximum keeps its last value. The robustness model additionally
uses precision under the easy camera and lighting shift when predicting
nominal. The auxiliary simulations for NoAux and New122 are never treated as
real evaluations. The 0.80 diagnostic does not change the 0.59 success rule.

For each comparison during development, refit the rate model without **either**
policy in any condition, then compare both predictions from this same fit.
Pair regret is the mean human SR gap lost on these decisions, splitting
prediction ties equally. Separately leave one policy out at a time to estimate
absolute SR error. These diagnostics reuse the training simulator and helped
choose the model. Only the reserved policies test the frozen choice.

## Replication

Start in the DFC checkout after preparing the camera assets, wrist calibration
and controller fit in the [simulator instructions](real2sim-pusht.md). These
commands use only local files. The runner reuses complete trajectories when
its saved configuration matches.

```bash
py=outputs/real2sim/pusht-venv/bin/python
gpu=$HOME/lerobot-rtc/.venv/bin/python
out=outputs/real2sim/pusht/closed_loop/1fcac7ed9149d815/ranking
train=(bf71/nominal bf71/easy bf71/medium 8277/nominal 8277/easy
       bbe7/nominal bbe7/easy cba3/nominal cba3/easy cba3/hard
       7fe2/nominal 7fe2/easy ae1d/easy)
for seed in 571 9901
do
  "$gpu" scripts/eval_pusht_panel.py --run "train-$seed" --seed "$seed" --select "${train[@]}"
done
```

The model file records the simulator fingerprint, training features, training
checks, coefficients and scoring code hashes. Saving a different fit to the
same frozen path fails. Scoring also rejects changed resets, repeated seeds
and checkpoint overlap. Store each new experiment under a different name.

The selection stability measure uses 5,000 draws of complete seeds and
position indices, paired across candidates. Each draw votes for the top policy
with fractional votes for ties. A separate hardware bootstrap resamples the 20
positions together across the human groups. Neither procedure captures error
from unmodeled physics, new scenes or a new hardware campaign. With only two
seeds, inspect their individual picks as well as the resampling summary.

## Frozen scoring method

The initial minimum-regret comparison picked placement frequency. With only
20 starts its lead was one simulated trial across 40 draws in both nominal and
easy. Both nominal seeds tied for the lead. That predictor chose the hardware
winner in 56% of bootstrap draws in each condition. To incorporate stability
before examining reserved results, the final comparison minimizes the mean
pair regret **across the resampled panels**. Each pair uses a rate fit that
excludes both of its checkpoints. In this comparison the mean hardware
loss was 7.03 percentage points for strict completion, 2.78 for placement
frequency and 1.41 for the selected signal.

The selected model is called `area`. At every tick it records the best T IoU
seen so far. It averages those values over the full horizon, the 20 positions
and both seeds. An early success retains its peak through the deadline.
This rewards early, accurate alignment. With that mean denoted by A, the
estimated human success rate is sigmoid(8.507315 A − 3.568573). The fit used
all 220 training labels after the comparisons. The output file contains the
unrounded parameters.

**Limitation.** The selected predictor has no explicit return feature. It can
overrate a policy that aligns the T quickly and never moves away. Its use is
limited to ranking similar policies under this protocol. Always inspect the
strict completion rate alongside it. The model with the lowest absolute error
on omitted policies was the precision variant at 9.9 percentage points. The
ranking model's corresponding error was 14.5 points. Its training rank
comparisons are exploratory because they affected feature and model selection.

The frozen file for this run has SHA-256
`52dfcaf6fd031fe377bf723fb4fcb190376d7dd2cbc0a59e3d5f672ce692aaa6`.
All forecasts use seeds 571 and 9901 in that order. The second training run
resumed during BGRoom medium after two of its 20 trajectories finished, so
the remaining 18 ran together in a smaller batch. The first reserved run
also resumed on Relit nominal with 19 starts pending. Both runs preserved
completed files, per-position seeds and settings. Batch size can affect
floating-point results on a rerun.

```bash
"$py" scripts/rank_pusht_panel.py --fit stable --runs train-571 train-9901 \
    --frozen "$out/stable.json"

reserved=(6a67/nominal 6a67/easy 6530/nominal 6530/easy 6530/medium)
for seed in 571 9901
do
  "$gpu" scripts/eval_pusht_panel.py --partition holdout --run "frozen-$seed" \
      --seed "$seed" --select "${reserved[@]}"
done

# Rank simulated candidates before joining any reserved hardware outcomes.
"$py" scripts/rank_pusht_panel.py --runs frozen-571 frozen-9901 \
    --frozen "$out/stable.json" --predict "$out/forecasts.json" --select "${reserved[@]}"

# Open reserved labels once the simulator, scoring rule and model are fixed.
"$py" scripts/rank_pusht_panel.py --runs frozen-571 frozen-9901 \
    --frozen "$out/stable.json" --validate "$out/validation.json"
"$py" scripts/plot_pusht_ranking.py "$out/validation.json"
```

For another comparison on the same snapshot, pass the desired checkpoint
prefixes and conditions to the panel runner and to `--predict`. Use a new
forecast path and keep the same trial bank, settings and two seeds. A
hardware group for that exact condition is unnecessary for prediction.
For example, use `--runs train-571 train-9901 --select 8277/easy bbe7/easy`
to compare the two auxiliary simulated groups. These forecasts receive no
weight in the hardware agreement statistics.

The primary validation checks which policy wins under nominal and easy,
separately for the two reserved checkpoints and for the full candidate
pool. Check the two seeds individually and report all unequal pairs
involving a reserved checkpoint. Also compare medium against its one
existing baseline. Hard has no second policy. Compare recommendations
against the observed human rates without reselecting a model on this test.
