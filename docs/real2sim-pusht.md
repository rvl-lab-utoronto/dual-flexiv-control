# Jeju Push T real-to-sim

See the [policy ranking experiment](jeju-pusht-ranking.md), [tracked wrist scores](#tracked-wrist-results-for-snapshot-1fcac7ed9149d815) and [paper review](jeju-policy-evaluation.md).

The [Push T package](../src/dual_flexiv_control/real2sim/pusht) supports two offline experiments.
**Replay** predicts the T from the commands an existing policy actually sent. **Evaluate** runs
a new policy in closed loop, using the previous simulated state on each call.
Use short replays for checking contact dynamics and matched visual trials for investigating
sensitivity to lighting, clutter and view. Long open-loop replays accumulate substantial drift.
The example policies are small integration checks. Their scores do not establish how the
original Jeju policies would rank on hardware.

## Policy holdout for continued tuning

The current tuning pass uses the original 320-trial Jeju snapshot. It reserves both
policies previously tagged validation or test. Their earlier aggregate scores
were visible during prior work. This is a holdout from the current tuning pass,
with no claim of a historically blind evaluation. No additional checkpoints
enter this split.

| Partition | Policies | Nominal | Easy | Medium | Hard | Total |
|---|---|---:|---:|---:|---:|---:|
| Tune | DROID 222, All327, New122, NoAux, BGRoom, RoboEngine | 100 | 80 | 20 | 20 | 220 |
| Hold out | Relit, ViAugFT | 40 | 40 | 20 | 0 | 100 |

Every policy stays on one side across all conditions. Both reserved policies have
nominal and easy trials. Only ViAugFT has medium trials. The hard trials cannot
validate a ranking. For this snapshot, `policy_split.csv` in the closed-loop
output directory lists individual episode IDs without outcomes.

The [partition helper](../src/dual_flexiv_control/real2sim/pusht/closed_loop/partition.py)
checks the configured membership, duplicate episodes and all 20 positions.
The older generic benchmark compared nominal and fitted contact parameters on
Relit. The tuning runner uses the training-only estimate directly and checks
that it matches the model used to resolve initial overlap. It drops the old
validation metrics before simulation.

Run the following from the checkout to reproduce the training diagnostics.

```bash
py=outputs/real2sim/pusht-venv/bin/python
policy_py=$HOME/lerobot-rtc/.venv/bin/python
$py scripts/fit_pusht_control.py
$policy_py scripts/probe_pusht_return.py --min-iou 0.80 --limit 150 --next-tick
$policy_py scripts/eval_pusht_closed_loop.py --run timing-train --partition train --control sampled --track-wrist --wrist color
$py scripts/score_pusht_closed_loop.py --run timing-train --plot
```

Closed-loop runs default to `--partition train`. Scoring follows the saved
partition. Use `--partition holdout` in a separate run only after freezing the
settings. The explicit `--partition all` option reproduces the full historical
cohort. For side-by-side comparison on identical training-derived resets,
`scripts/eval_pusht_panel.py` uses one representative recorded reset per
position and condition, the same 1,500-step budget, and a shared timing trace.
The panel has no access to hardware success in its reset selection.

The control fit uses five folds grouped by start position within training.
On the later setup, predicting the next observed joints from the command
history reduced RMSE from 8.17 to 5.14 mrad. The earlier setup improved from
7.95 to 4.54 mrad. With `--control sampled`, the runner samples the first and
subsequent request intervals separately and preserves the committed prefix
from the last request. The first velocity chunk on the later setup integrates
from the configured start while the policy observes the measured joints.

The short return probe restarts at the first eligible request with IoU at
least 0.80 before return. It reconstructs previously issued commands and the
prior chunk, with approximated gripper values where the log rounded them.
The same-frame 0.59 and +0.17 m rule stays fixed. In 85 eligible training
episodes the camera showed 50 hits within ten seconds, with three recordings
ending early. Both the original and next-tick response produced 22 hits
when retaining the prior chunk. This compares the servo change in isolation.
These branches are excluded from full-rollout success rates.

## Run the eight Jeju checkpoints in closed loop

Use [eval_pusht_closed_loop.py](../scripts/eval_pusht_closed_loop.py) for the converted
Jeju pi0.5 policies. It runs offline on the local CUDA device. It never opens a robot
connection. [score_pusht_closed_loop.py](../scripts/score_pusht_closed_loop.py) compares
the resulting trajectories with **human hardware labels**. The generic policy examples
below use a simpler, single external camera.

Run from the DFC checkout. This host has the benchmark dependencies in the Push T
environment and the deployment-compatible LeRobot 0.6.2 build in `~/lerobot-rtc`.
The runner uses the latter interpreter and appends the former's Python 3.12 packages
for the simulator. The GPU environment needs local converted weights, the matching
PaliGemma tokenizer and normalization statistics for each checkpoint. Locations come
from Jeju's `meta/dfc.json`. When the recorded server ran remotely, another local
entry with the same conversion ID supplies the files.

```bash
py=outputs/real2sim/pusht-venv/bin/python
sim=dual_flexiv_control.real2sim.pusht
policy_py=$HOME/lerobot-rtc/.venv/bin/python

# Once per snapshot, after the hardware update and calibration videos are in place.
$py -m $sim.closed_loop.calibrate
$py scripts/check_pusht_closed_loop.py --fit

# Resumes finished trials when the configuration and source hashes match.
$policy_py scripts/eval_pusht_closed_loop.py --run raw-reproduction
$py scripts/score_pusht_closed_loop.py --run raw-reproduction --plot

# A single 20-trial cell. Prefix bf71 identifies BGRoom.
$policy_py scripts/eval_pusht_closed_loop.py --run example --select bf71/nominal
$py scripts/score_pusht_closed_loop.py --run example --partial
```

Each run lives under `outputs/real2sim/pusht/closed_loop/<revision>/<run>`. A report
requires all matched trials in the selected partition. With `--partial` the scorer includes only
complete groups with positions 0 through 19. `--limit` shortens the configured
horizon and `--positions` restricts starts for smoke tests. Use a new run name for
a changed seed, horizon, model or renderer. Default noise is seeded by start position
to compare policies at matching starts. One rollout per reset measures a single draw.

### Observations, commands and scoring

- The simulator initializes from the measured joints and estimated T and goal poses
  at reset. The policy gets two rendered RGB images, the recorded task instruction,
  simulated joint positions and the task's zero gripper observation. The runner
  integrates only predictions made from these observations. Hardware actions,
  future T poses, labels and operator stop times are excluded from feedback.
- The rendering assets use 204 training videos on this host. Episode metadata maps
  episode numbers to video files even when the dataset has been reindexed. The
  external view uses a spatial index of arm and room images. The projected recorded
  T is masked and replaced from the same scene's table before inserting the simulated
  T. The wrist view uses a moving projection, the visible tool, cloth, red outline and
  return marker. Appearance and arm occlusion are approximate. Lighting can change
  between samples. A rare view can show an arm that does not meet the tool exactly.
- The calibration command needs the training videos under
  `datasets/jeju_pusht/camera/<dataset>/videos/observation.images.{static_left,wrist_left}`
  and FFmpeg with AV1 decoding. It uses the available training subset. The checker
  landmarks determine the nominal view. The optional check refits the other T planes
  from silhouette contrast and writes `camera_fit.json`. The wrist ground plane uses
  the 75 mm periodic brightness pattern in each direction of the cloth. The fitted
  constants are in [camera.py](../src/dual_flexiv_control/real2sim/pusht/closed_loop/camera.py).
- The 15 Hz controller integrates whole 16-step velocity predictions from the
  commanded pose when the request started. It preserves the committed tail of the
  previous chunk until handover. The model conditions on the previous normalized
  prefix. The simulator uses the most common request stride and handover from the
  training logs. Real latency varies. The Nov 13 setup used 11 and 4 ticks, Nov 19
  nominal used 12 and 4, and the other setups use 12 and 3.
- The controller locks height and rotation and applies the later Jeju tool pivot
  and nullspace posture regulation. A condition's configured initial posture
  overrides the usual posture reference. `control_audit.json` checks one-step
  command reconstruction on a subsample within training chunks. This check uses
  recorded actions separately from the closed-loop evaluation.
- Rollouts stop at the first simultaneous placement and left return, or the
  configured hardware budget of 1,300, 1,500 or 3,000 ticks. Each trajectory stores
  measured-model joint positions, tip, T pose, goal, EEF Y and IoU. Scoring recomputes
  both traces independently and checks the reset and stopping time. There is no
  model of an operator intervening or of contact with the table edge or distractors.

| Hardware condition | Policy view | Other changes |
|---|---|---|
| Nominal | High right | Standard start |
| Easy | Augmented right, or augmented left on Nov 13 | Recorded start, relighting and different background |
| Medium | Augmented left | Alternate arm posture, clutter, cloth and lighting |
| Hard | Augmented left | Alternate arm posture and its own scene samples |

### Calibrate and audit the wrist view

The [paper review](jeju-policy-evaluation.md) explains the per-condition metrics,
camera intervention and deliberately mismatched frames. Run the following after
building the camera assets. Use a fresh run name after changing the calibration.

```bash
$py scripts/fit_pusht_wrist.py --prepare
$policy_py scripts/fit_pusht_wrist.py --fit
$policy_py scripts/fit_pusht_wrist.py --fit-motion 350 --check-motion
```

The [calibration script](../scripts/fit_pusht_wrist.py) pairs the rendered wrist
with the real wrist at the same observed T and tool poses. It reads training
recordings only. The color correction uses 2,346 frames from 33 recordings.
It is a small convolutional network that can change a pixel by at most 25%
of channel range. A frozen All327 vision encoder measures patch cosine distance.
The loss also penalizes pixel discrepancy and the size of the correction. The
best epoch is selected using 806 frames in 11 other training recordings.

The optional motion correction uses two backward differences of the tool
position at 15 Hz. A second convolutional network can change color by up to
another 10% of channel range. To learn which small changes affect perception,
the calibration compares the first denoising prediction of frozen BGRoom
on real and rendered wrist views at the same state and noise. Faster motions
receive more sampling weight. No hardware action, outcome or future frame is a
training target. Since one training checkpoint supplies this signal, examine
transfer to the other policies before interpreting a gain.

`--check-motion` compares the two corrections with the raw render, the real
wrist and a half-recording shift on the 11 check recordings. It samples up
to 16 frames on each side of the IoU threshold per recording. The external
view is synthetic and held fixed. A single request starts at the measured
joints with no previous action prefix. The diagnostic integrates the first
11 or 12 predicted joint velocities with the same projection as evaluation and
measures the XY endpoint distance from the real-wrist prediction. The primary
JSON files under `closed_loop/<revision>/wrist/` are `fit.json`, `motion.json`
and `actions.json`. The last includes the frames and individual errors.

A full run accepts `--wrist raw`, `--wrist color` or `--wrist motion`. The
default is the original renderer. Calibrated runs archive the weights and
hash them in `run.json`. During a rollout the calibration only sees the
current synthetic wrist and, in motion mode, recent simulated velocities.
The frozen policy does all placement and return movement.

`--audit-lag` tests zero, one or two ticks of lag with fixed or moving
camera axes. For each of the 2,346 fitting frames it excludes the T and
gripper, then measures the phase of the cloth's 75 mm brightness cycle
along both table axes. It removes the mean phase per recording to account
for cloth placement. See `wrist/lag.json`. The standard deviation fell from
7.95 and 6.44 mm with the fixed projection at zero lag to 4.04 and 3.01 mm
with a one-tick lag and tracked wrist. This estimates an effective delay
from images. Exposure timestamps were unavailable for this fit.

With `--track-wrist`, the wrist projection uses the simulated orientation
and height one tick earlier. The T and tip in that image are also one tick
earlier. At reset it uses the initial state. Joint readings, the external
image, contacts and scoring remain on the current tick. The paired image
diagnostic uses the detected T from the captured frame and adjusts the
tool pose to that frame's estimated time.

| Wrist input | Endpoint error, 280 states | Error after placement, 93 states | Mean motion toward left after placement |
|---|---:|---:|---:|
| Recorded wrist, reference | 0 mm | 0 mm | +18.7 mm |
| Recorded wrist shifted by half the recording | 59.4 mm | 70.5 mm | +0.3 mm |
| Original render | 28.2 mm | 42.7 mm | −7.3 mm |
| Color only | 25.0 mm | 36.4 mm | −4.9 mm |
| Color and learned motion residual | 25.1 mm | 37.0 mm | −4.4 mm |
| Tracked projection, one tick late | 24.0 mm | 33.9 mm | −1.7 mm |
| Tracked projection and color | 21.0 mm | 30.4 mm | +0.3 mm |

The post-placement subset uses frames with IoU ≥ 0.59 and EEF Y below
+0.17 m. Each row uses the same states. The diagnostic is sensitive to
the wrist feed, but even the lowest-error variant underestimates leftward
motion. The color-only pilot (`jeju-v3`) completed the three BGRoom
conditions at 11/60 compared with 12/60 originally and 45/60 on hardware.
The full run uses the tracked projection plus color, without the learned
motion residual.

```bash
$py scripts/fit_pusht_wrist.py --audit-lag
$policy_py scripts/eval_pusht_closed_loop.py --run tracked-reproduction --partition all --track-wrist --wrist color
$py scripts/score_pusht_closed_loop.py --run tracked-reproduction --plot
```

### Reading the report

`trials.csv` records the human and simulated outcomes, placement-only evidence and
first simultaneous hit. `evaluations.csv` gives rates by policy and condition.
`policies.csv` pools each policy over the conditions available for it. `summary.json`
reports Pearson r, mean maximum rank violation (MMRV), absolute error and bias.
The matched drops from nominal use only policies with both conditions. The condition-centered correlation
subtracts each condition's mean in each domain before correlating residuals.
It measures within-condition ranking after removing differences in average difficulty.
The single hard evaluation cannot define a correlation. Two medium evaluations can
only yield +1 or −1 when both rates vary. The five validation and test cells cover
two policies, Relit and ViAugFT. The other 11 cells were available during fitting.
Use `scatter.png` to inspect the rates and the diagonal of exact agreement.

### Tracked wrist results for snapshot `1fcac7ed9149d815`

Run `jeju-v4` evaluated the same 320 starts, seed 42, unchanged checkpoints and
recorded budgets as `jeju-v2`. All 16 policy and condition pairs have 20 trials
completed in November or December. A simulated hit requires IoU ≥ 0.59 and
EEF Y ≥ +0.17 m at the **same** tick at any point. Human labels are the hardware
reference for success rates.

| Condition | Policies | Human successes | Sim successes | Original r | Tracked r | Tracked MMRV |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 7 | 120/140 | 61/140 | 0.451 | 0.544 | 0.093 |
| Easy | 6 | 35/120 | 5/120 | 0.789 | 0.333 | 0.358 |
| Medium | 2 | 9/40 | 4/40 | 1.000 | 1.000 | 0.000 |
| Hard | 1 | 2/20 | 0/20 | Undefined | Undefined | Undefined |

Simulation scored 70/320 (21.9%), up from 64/320 (20.0%), against 166/320
(51.9%) human successes. Mean absolute error across the 16 rates fell from
32.5 to 30.6 percentage points. Their Pearson r rose from 0.701 to 0.756.
Pooling each policy over its own available conditions gave r = 0.750, down
from 0.760. The centered correlation changed from 0.246 to 0.259. Rank
violation worsened on nominal and easy, from 0.079 and 0.175 respectively.
Easy still has a large miss on BGRoom (1/20 simulated versus 16/20 on hardware).
Relit and ViAugFT, excluded from fitting, scored 17/100 together, up from
12/100, against 46/100 on hardware. Their five-cell correlation fell from
0.867 to 0.734. This remains a poor proxy for ranking policies within a condition.

`position_sensitivity` resamples the same 20 start indices with replacement
across all cells, 5,000 times. The middle 95% of centered correlations spanned
−0.047 to 0.481. Easy had 50 undefined correlations due to constant rates,
down from 561 in the original run. This measures sensitivity to start selection
with the checkpoints and noise seed fixed.

`placement_diagnostic` compares the fraction of trials ever meeting the IoU
threshold with the corresponding fraction on camera. Across 16 pairs, this
correlation rose from 0.666 to 0.903. After removing condition averages it
rose from 0.245 to 0.787. These are separate from the success-rate correlations.
Of the 109 human successes missed by simulation, 31 never reached placement and
78 reached it without a qualifying return. Of **all** 189 simulated placements,
87 never returned after placement and 32 returned without simultaneous alignment.
On the 157 starts where both domains saw placement, the fixed rule passed 134
times on camera and 64 times in simulation. See `stages.png` and `scatter.png`.
A useful follow-up is to start matched short rollouts immediately after placement,
retaining recent command history, and separately measure return initiation and
loss of alignment. Keep any such diagnostic separate from scored full rollouts.

### Original closed-loop results for snapshot `1fcac7ed9149d815`

Run `jeju-v2` used seed 42 and the recorded budgets. All 320 matched starts
were evaluated using eight local checkpoints. The simulator succeeded on 64
starts (20.0%). The human labels record 166 successes (51.9%). Across 16
evaluations the mean absolute difference was 32.5 percentage points.
Pearson r was 0.701 across the 16 evaluations and 0.760 across eight pooled
policies. Removing each difficulty's mean reduced r to 0.246. The pooled
rates depend on which conditions each policy ran. These results give weak
evidence for ranking policies under the same conditions.

| Condition | Evaluations | Human SR | Sim SR | Pearson r |
|---|---:|---:|---:|---:|
| Nominal | 7 | 85.7% | 40.7% | 0.451 |
| Easy | 6 | 29.2% | 1.7% | 0.789 |
| Medium | 2 | 22.5% | 12.5% | 1.000 |
| Hard | 1 | 10.0% | 0.0% | Undefined |

Easy has just two simulated successes in 120 starts. Relit and ViAugFT
together scored 12/100 against 46/100 human successes. The largest single
error was BGRoom easy at 1/20 against 16/20. Of 115 human successes missed
in simulation, 54 never reached the simulated placement threshold and 61
reached it without a simultaneous return. There were 13 simulated successes
on trials labeled as hardware failures.

The `fixed_rule_trace_diagnostics` field applies the same thresholds (0.59 IoU
and +0.17 m) to both saved trajectories. The camera showed a qualifying placement
in 207 starts and a simultaneous hit in 163 of those. Simulation reached 161
placements and 64 simultaneous hits. Of the remaining 97 simulated placements,
75 had no subsequent return and 22 returned without qualifying overlap.
The camera counts use one frozen threshold pair, so they can differ from
the separate leave-one-policy-out detector audit. Human labels remain the
reference for all reported success-rate correlations.

For 19 starts, the camera could not resolve the initial T pose and the reset
used the training median for that position. Even counting all 19 as successes
would put simulation at 25.3%. Nine simulated trajectories crossed into negative
robot-base X, outside the observed tabletop region. All nine failed. The planar
model continues through such excursions until the configured timeout.

## Run a generic policy

From the DFC checkout on the collection host, use the isolated environment and fitted snapshot
already in `outputs/real2sim`. The following commands use the two factories in
[examples/pusht_feedback.py](../examples/pusht_feedback.py).

```bash
py=outputs/real2sim/pusht-venv/bin/python
sim=dual_flexiv_control.real2sim.pusht

# The 60 held-out resets, with each episode's original condition and lighting estimates.
$py -m $sim evaluate examples.pusht_feedback:make_rgb_policy --rgb --steps 120

# Same 20 held-out resets under each appearance. Only the rendered observation changes.
$py -m $sim evaluate examples.pusht_feedback:make_rgb_policy --rgb --steps 120 \
  --dataset pusht_bw_eval_pusht-highright-wrist-all327-viaugft-1to1-from-droid-bs32-fr-20k \
  --conditions default \
  --variants default easy medium hard novel_view distractor black_curtains \
             background_replacement relighting novel_view+relighting

# State feedback for two starting positions across all recorded conditions.
$py -m $sim evaluate examples.pusht_feedback:make_policy --split all --positions 16 17
```

`--conditions` filters recorded trials. `--variants` repeats the selected trials under each
specified appearance, sampling color statistics deterministically from the training set. The
paired trials suppress hardware success labels because the appearance has changed.
`--split` defaults to `test`. Use `val` for development. `all` includes training episodes.
The CLI prints a report path under `policies/<revision>/`. Each trial has a corresponding
`trial_00000.npy` in report order with columns x, y, yaw, tip x and tip y from reset onward.

### Plug in another policy

Supply an importable, trusted local `module:factory`. The evaluator calls the zero-argument
factory once per trial. Its result is a function taking a dictionary and returning a single
action, or `None` to stop. State, caches and RNG seeds belong in the factory. Return the next
action of a chunk on each call. Observations are copied and include `frame`, `dt` in seconds,
and `tip` in the calibrated table plane. State mode provides `pose` and `goal` as x, y and yaw
in metres and radians. With `--rgb`, the policy gets a 360 × 640 × 3 RGB uint8 frame instead
of those two poses. Neither mode exposes recorded future actions, outcomes or condition names.

| Action mode | Return value | Robot response |
|---|---|---|
| `tip` (default) | Two planar velocities in m/s, norm at most 1 | Direct motion at 15 Hz |
| `qpos` | Seven Panda joint targets in radians | Fitted servo and forward kinematics |
| `qvel` | Seven desired joint velocities in rad/s | Integrate into the last target, then use the same servo |

Both joint modes include measured-model joint state `q` in the observation. Joint policies
should stay on the pushing plane. The simulator projects the tool into XY and assumes it
remains at contact height. It does not model lifting, obstacles as physical contacts, joint
limits, controller stops, wrist imagery, inference latency or controller-specific velocity
scaling. For the hardware replay the input is the exported `q_cmd`, whose first seven columns
already contain the logged targets. The raw `action` convention varies across policies.

### Success rule

A trial ends when the policy stops or it exhausts its step budget (300 by default).
Success requires **T IoU and measured end effector Y to meet both cutoffs on the
same frame at least once**. Positive Y points left in the robot base frame. The
first qualifying frame counts even if the arm or T subsequently moves. The main
fit in `1fcac7ed9149d815` uses IoU ≥ 0.59 and Y ≥ +0.17 m. Cross-validation
re-estimates the cutoffs without the policy being evaluated.
The export has human labels and no exact numeric boundary or target pose. Both cutoffs
are empirical. Override them with `--iou-threshold` and `--min-eef-y-m`. The earlier
`--threshold` option accepts target coverage and converts it to IoU. Neither placement
option changes the return requirement.

The target and the T have the same area. With fractional target coverage c, intersection
over union is c / (2 − c). Joint control and command replay use forward kinematics of
the simulated arm at the EEF origin. Tip control holds tool orientation fixed and
transforms planar displacement back into the robot frame. The hardware check uses the
logged EEF origin. The calibrated pusher tip and the camera's image axes are different
from the EEF origin and axis used in scoring.

Policy reports retain final IoU and coverage as diagnostics. Each trial also records
the first passing frame, the number of passing frames and the best IoU observed while
the arm was left. Placement and return rates describe each condition independently.
Reports include both thresholds, success
by condition and position, the number of resets already passing and the rate after
excluding them. Hardware rates refer to the originally recorded policy. They are useful
for comparison only when running that policy on matching trials.

## Human versus automatic scoring on the same physical trials

Run `outputs/real2sim/pusht-venv/bin/python scripts/score_pusht_hardware.py`
after `update`. The [hardware audit](../scripts/score_pusht_hardware.py) compares
each policy's estimated success rate with human labels on its actual Jeju trials.
The arm and T must meet their cutoffs in the same observed frame. Each trial
contributes at most one success. The rule for a held-out policy is fitted using
all other policies, excluding every condition of that policy. Target registration
uses reset images without labels. These are retrospective checks on a dataset used
to diagnose tracking errors. They do not measure generalization to new recordings.

The report in `replays/1fcac7ed9149d815/hardware_scoring/any_frame/` contains
per-trial, per-policy and per-evaluation CSVs. Each evaluation covers 20 trials.
Its JSON report gives trial-level counts and Pearson correlations of success rates.
The adjacent `frames/` directory stores synchronized IoU, measured EEF Y, the camera
frame index and a flag for each use of the sparse mask fallback.

| Condition | Policies | Human successes | Detected successes | Pearson r |
|---|---:|---:|---:|---:|
| Nominal | 7 | 120/140 | 119/140 | 0.928 |
| Easy | 6 | 35/120 | 32/120 | 0.943 |
| Medium | 2 | 9/40 | 10/40 | 1.000 |
| Hard | 1 | 2/20 | 1/20 | Undefined |

Across 16 evaluations, Pearson r is 0.984 and mean absolute error is 3.75 percentage
points. Pooling each policy's available conditions gives r = 0.991 across eight
policies. The condition mix varies by policy. Two nonconstant pairs always yield a
correlation of +1 or −1. One pair cannot estimate a correlation.

The detector agreed on 308/320 trials, with 158 true positives, 150 true negatives,
eight false negatives and four false positives. No trial was unresolved. A trial
with no observed success is unresolved if every frame across the EEF boundary lacks a
valid T pose. Confirmed rates count unresolved trials as zero. Paired rates omit them
from both sides. Missing camera samples can still hide a success.

The earlier any-frame revision `2fa505eb694090ba` detected 127 successes (r = 0.782).
Applying its per-fold cutoffs unchanged to the new camera tracks and goals detects
164 (r = 0.979). Refitting detects 162. The new IoU cutoffs range from 0.49 to 0.59
and the EEF thresholds from +17 to +18 cm. Relit BGRoom nominal went from
10/20 to 18/20 with the old rule and 20/20 with the refitted rule. Its held-out
thresholds are 0.49 and +18 cm. On easy, four human successes met the IoU cutoff
but did not reach +18 cm simultaneously. This is the largest gap at 12/20 versus 16/20.

## Which Jeju evaluations are included?

[Dataset selection](../src/dual_flexiv_control/real2sim/pusht/dataset.py) groups the full
Jeju sidecar by dataset and condition before checking local availability. An empty
condition means nominal (stored as `default` internally). Each group must have **exactly 20 nonmissing metric_success
labels, one for each position from 0 to 19**, and every labeled export must be present.
An unlabeled retry is ignored. Additional labeled trials or duplicate positions disqualify
a group. The All327 from Droid easy and hard groups and RoboEngine nominal each had
one extra unlabeled entry in the sidecar. Completion is the latest labeled trial's `at` timestamp in November or December
2026, irrespective of the checkpoint date in the dataset name.

Of 684 local exports, 320 qualify. Three further 20-label groups lack local trajectories
(GR00T nominal and easy, and the relit background-room model on hard). The table gives
hardware successes out of 20 for each retained evaluation. Dashes indicate excluded or
unavailable groups. See `evaluations.csv` in each audit for exact IDs and dates.

| Dataset shorthand | Split | Nominal | Easy | Medium | Hard |
|---|---|---:|---:|---:|---:|
| pi05 qvel full 20k | Train | — | 0 | — | — |
| All327 from Droid 20k | Train | 18 | 3 | — | 2 |
| New122 avail1125 auxq2 | Train | 17 | — | — | — |
| Perdemo noaux propdrop05 | Train | 17 | — | — | — |
| Perdemo relit auxq2 | Validation | 17 | 6 | — | — |
| Perdemo relit bgroom auxq2bg propdrop05 | Train | 20 | 16 | 9 | — |
| RoboEngine 1to1 from Droid 20k | Train | 15 | 3 | — | — |
| ViaugFT 1to1 from Droid 20k | Test | 16 | 7 | 0 | — |

The 329,314 frames cover 140 nominal, 120 easy, 40 medium and 20 hard trials. The
renderer samples table colors from the first frame. Medium adds props and hard adds
a patterned surface and more clutter. The paired sweep can also synthesize `novel_view`
(30° rotation), `black_curtains`, `distractor`, `background_replacement`, `relighting`
and `novel_view+relighting` from training palettes. Those six variants have no matching
hardware groups in this subset. A state policy sees no change from purely visual variants.

Of 320 starting poses, 239 come from camera tracking, 62 from an image template and 19
from a training position median. Two starts required clearance adjustment. The manifest
records the source of each estimate. Occlusions, setup frames and inconsistent position
IDs can bias the resets. Only camera labels are used to measure short replay errors.

## Reproduce the fit

The [configuration](../src/dual_flexiv_control/conf/real2sim_pusht.yaml) fixes the dataset
cohort, split, 15 Hz rate, camera anchors, calibration periods and forecast horizon.
For a new environment, run the first two lines once. This leaves the recorder environment
untouched.

```bash
export UV_PROJECT_ENVIRONMENT=outputs/real2sim/pusht-venv
uv sync --locked --extra real2sim --extra dev
py=outputs/real2sim/pusht-venv/bin/python
sim=dual_flexiv_control.real2sim.pusht
export OPENBLAS_NUM_THREADS=1
$py -m $sim update --datasets datasets/jeju_pusht --jobs 8
$py scripts/score_pusht_hardware.py --plot

# Optional comparison on the same trials if the earlier report is available
$py scripts/score_pusht_hardware.py --plot \
  --baseline outputs/real2sim/pusht/replays/2fa505eb694090ba/hardware_scoring/any_frame/trials.csv

# Optional dynamics diagnostics and command replays
$py -m $sim replay --split val
$py -m $sim test
$py scripts/plot_pusht_real2sim.py
$py scripts/score_pusht_real2sim.py --plot
$py -m $sim replay --split train
$py scripts/score_pusht_real2sim.py --split all --detections datasets/jeju_pusht/detections --plot
$py scripts/score_pusht_real2sim.py --split all --cross-validate
$py -m pytest -q tests/test_real2sim_pusht.py tests/test_real2sim.py
```

The fit reads `jeju_outcomes.json` and `ex/<dataset>/epNNNN.npz`. With
`track_recordings: true`, install FFmpeg with AV1 and H.264 support. The local mirror
at `datasets/jeju_pusht/camera/<dataset>/` contains the corresponding Jeju `meta/`
index, `data/` Parquet logs and high-right recordings. Keep the original relative
paths. For the nominal view this is the static video referenced by the episode index.
For augmented views use the high-right MP4 and manifest in `live_visualization/`.
The `meta.list`, `verify.list` and `views.list` files in the local mirror enumerate
these files. The first pass decodes the MP4s and subsequent runs check their hashes.
Setting `track_recordings: false` permits a separate run on sparse exports alone.
All fitting and evaluation run offline. Optionally pass `--detections` to the [success audit](../scripts/score_pusht_real2sim.py)
to compare numeric T tracks saved earlier. It estimates a mapping from training frame pairs
and uses the additional detector only for a supplementary camera check. Omitting these
tracks gives the same primary metrics. For a new recording, match the numeric export format
and configure the cohort, calibration and split before fitting.

1. **Register the table.** Fit a pinhole camera to 27 checkerboard intersections from
   the first frame of All327 from Droid training episode 0. The grid pitch (37.5 mm)
   and origin in the config are estimates from the target outline and table. Median
   anchor reprojection error is 1.75 pixels at 1280 × 720. Model the T as seven
   uniform 50 mm squares. Its centroid is the pose origin and +x runs from the crossbar
   down the stem. Project the sampled mask through the top plane and use local area
   weights, a third-moment heading estimate and silhouette refinement. Overlap and
   purity must both reach 0.72. The [video tracker](../src/dual_flexiv_control/real2sim/pusht/camera.py)
   compares color with nearby white squares and filters by texture, size and connected
   shape. It found 237,342 reliable frames and synchronized exported masks supplied
   6,062 more, giving 243,404 poses over 329,314 robot ticks. Every EEF row matches the
   Jeju record. Static MP4s use the recorded frame index. Live MP4s use the nearest
   exposure within half a sample period, with repeated timestamps used at most once.
   For 16 reindexed live recordings the internal counters differ by one from the folder
   number. We check the entire tick timestamp vector against the robot log in every
   live trial. No missing pose is interpolated.
2. **Identify tracking.** Fit 18 target increments per joint to measured joint error on
   training episodes. Use Panda forward kinematics and a 250 mm extension along the measured
   end-effector axis. Use moving training contacts to estimate small planar registration
   corrections and camera time offsets by rig period and recording source. Time alignment
   interpolates prescribed paths offline. The closed-loop interface uses only past commands.
3. **Identify contact.** Compare a frictionless nominal model and a quasistatic model with
   an ellipsoidal limit surface. Both integrate circular-tip contact against the two boxes
   with at most 1 mm travel per substep. The fitted parameters minimize clipped RMS displacement
   of points on the T after two seconds. Three deterministic Powell searches use a fixed
   2,000-window subset of the 7,751 training windows. Validation selects by mean endpoint
   surface error. There is no force prediction or per-condition friction fit.
4. **Score.** Choose possible pushes using the initial pose, measured tip path and label
   availability at both ends. Require at least 25 mm tip span and approach within 155 mm
   of the initial centroid. Starts are at least 15 samples apart, so windows can overlap.
   Each 30-step forecast gets one initial T pose. The independent long replay gets just
   one initialization for the whole episode. Its endpoint metric requires labels within two
   seconds of both ends. Measured pusher and commanded-arm forecasts are reported separately.
5. **Fit success.** The [target estimator](../src/dual_flexiv_control/real2sim/pusht/target.py)
   registers the red outline on the table plane at height zero. The object top uses the
   32 mm plane. Pool five consecutive reset images per policy and condition so the
   object can occlude some of the outline and the tablecloth can move between batches.
   No outcomes or actions enter the fit. For each candidate Y cutoff, take
   the maximum T IoU over reliable frames meeting the Y cutoff. Maximize trial-level
   balanced accuracy jointly over IoU (0.01–1.00 in steps of 0.01) and EEF Y (+1 to
   +40 cm in 1 cm steps) on 220 training trials. Ties
   favor higher IoU, then higher Y. Validation checks the fixed thresholds. The
   historical 90% coverage reference and the fitted placement-only rule are diagnostics.

The default output root is `outputs/real2sim/pusht`. Specify `--output PATH` before the
subcommand for a separate experiment. `current.json` points to a fingerprinted snapshot.
Its manifest contains per-episode hashes, splits, resets and model parameters. The shared
`observations/` directory caches pose labels and arm data. The `replays/<revision>/<split>/`
report maps episodes to NPZ files containing labels, validity, arm and tool predictions,
window indices and endpoints, and the uninterrupted pose sequence. Re-running an unchanged
update reuses the snapshot. Run `test` only once the validation choice is frozen.

## Archived endpoint-only results

The results below describe the earlier endpoint rule. See the hardware audit above
for the current frame-by-frame scoring method.

Revision `d5cc29b3f81bee25` uses 220 training, 40 validation and 60 test trials. The
fit selected a 12.01 mm effective tip radius, 0.283 friction coefficient, 85.84 mm
limit-surface radius and −8.28 mm pressure-center offset. These parameters absorb
errors in tracking and geometry and are specific to this setup.

| Metric | Validation | Test |
|---|---:|---:|
| Usable two-second windows | 1,002 | 1,375 |
| Servo joint RMSE | 0.00541 rad | 0.00512 rad |
| Joint RMSE using targets directly | 0.04517 rad | 0.03699 rad |
| Surface error with measured tip, nominal | 8.27 mm | 6.88 mm |
| Surface error with measured tip, fitted | 7.34 mm | 5.50 mm |
| Position error from joint commands | 6.14 mm | 5.03 mm |
| Yaw error from joint commands | 2.70° | 1.62° |
| Position error holding the T still | 21.85 mm | 17.04 mm |
| Long replay endpoint position error | 147.1 mm (35) | 158.8 mm (44) |
| Camera-based classifications correct | 24/28 | 37/37 |
| Hardware successes | 23/40 | 23/60 |
| Command replay successes | 2/40 | 6/60 |

Of 60 test trials, 54 contributed short forecasts. Default, easy and medium contributed
703, 536 and 136 windows with 4.32, 5.25 and 7.87 mm mean position error. Hard has no
test trials. Long command replays drifted by 44.17° on average. Full-trial success
replays use the policy reset at frame zero, with no corrections from subsequent T
observations. The short-window benchmark and the long endpoint error above use
camera-based initialization.

### Success rates

The test dataset is ViaugFT only. Command replay scored 2/20 on default, 4/20 on easy
and 0/20 on medium. Hardware recorded 16/20, 7/20 and 0/20. Pearson r = 0.436 and
Spearman ρ = 0.500 compare just these three conditions. The separate camera check
includes 22 successes and 15 failures. The optional second detector added two test
endpoints and agreed within 1.37 mm median T surface displacement on 28 shared endpoints.
None of the 320 initial states already passed both thresholds.

The RGB example saw mean final coverage of 37.3% in default, 37.1% in easy, 31.9%
in medium and 26.8% in hard in the 20-start paired sweep. It succeeded on none of the
200 trials. No trained Jeju policy was run in closed loop.

### Comparing datasets under the same conditions

The separate `--cross-validate` audit holds out all conditions of one dataset at a
time. All eight folds share the fixed, unlabeled checkerboard calibration. Each fold
refits the servo, camera registration, contact parameters, position priors, goals and
success rule using the other seven datasets. A missing registration period merges into
the preceding one, or the next one for a missing first period. The folds use the fitted
contact model directly. Seven fits selected 0.53 IoU and one selected 0.59. All eight
selected +0.09 m for EEF Y. This audit leaves the policy evaluation snapshot unchanged.

| Comparison of success rates | Groups | Pearson r | Spearman ρ |
|---|---:|---:|---:|
| Dataset and condition, 20 trials each | 16 | 0.684 | 0.818 |
| Dataset, pooled across its available conditions | 8 | 0.795 | 0.916 |
| Default only | 7 | 0.594 | 0.453 |
| Easy only | 6 | 0.565 | 0.893 |

On the 194 usable final camera frames, the out-of-fold rules matched 166 labels.
All 28 errors were missed successes, including 15 from the relit background-room
dataset. The goal estimate depends on which days have training examples. The
37/37 camera result on ViaugFT alone overstates performance across datasets.

Across the 320 out-of-fold predictions, command replay scored 33 successes (10.3%)
and hardware recorded 166 (51.9%). The pooled dataset comparison mixes different sets
of conditions. There are only two medium evaluations and one hard evaluation. These
data support comparisons of recorded command replays. A policy ranking in closed loop
would require running those same policies on simulated observations.

The files under `replays/d5cc29b3f81bee25/cross_validation/` include `evaluations.csv`
for dataset and condition rates, `pairs.csv` for individual predictions and
`report.json` for per-fold parameters and correlations. In these files every row is
a held-out prediction. The main split assignments appear in
`success_all_with_tracks/evaluations.csv`.
