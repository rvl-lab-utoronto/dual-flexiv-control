# Jeju Push T real-to-sim

The [Push T package](../src/dual_flexiv_control/real2sim/pusht) supports two offline experiments.
**Replay** predicts the T from the commands an existing policy actually sent. **Evaluate** runs
a new policy in closed loop, using the previous simulated state on each call.
Use short replays for checking contact dynamics and matched visual trials for investigating
sensitivity to lighting, clutter and view. Long open-loop replays accumulate substantial drift.
The example policies are small integration checks. Their scores do not establish how the
original Jeju policies would rank on hardware.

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
