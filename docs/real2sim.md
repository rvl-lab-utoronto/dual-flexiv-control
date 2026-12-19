# Jenga real-to-sim

See [simulation projects](simulation-projects.md) for editable simulators, saved layouts and two-way coding jobs.

## Agent tool

The `jenga_reset` and `wooden_jenga_handoff` profiles expose `simulate` during a
[design-capable decision](agentic-policies.md#persistent-opus-sessions). The
tool follows the [Push T](real2sim-pusht.md) reset and feedback pattern.
Each trial starts from a fresh sensor snapshot. It runs in an isolated
container with no controller or live sensor connection. The host continues
its usual hold while the decision stays open. The trial never saves code,
issues motion, counts as a check or changes the execution queue.

```python
# From a decision client with a current offer
scene = offer.tool("simulate")
blocks = scene["simulation"]["initial"]   # numbered in the returned image
# Correct or extend the list as needed, then compare two drafts on the same geometry.
trial = offer.tool("simulate", source=draft, blocks=blocks)
other = offer.tool("simulate", source=variant, blocks=blocks)
# Or try a prefix of a single offered skill at the profile command rate.
prefix = offer.tool("simulate", choice=skill_name, rows=300)
```

* **Registration.** Review the numbered boxes on the static left image.
  Automatic detection fits visible light wood top faces to the calibrated
  tabletop and checks matched stereo depth when available. It assumes loose
  blocks lying flat. Clutter, stacks, shadows, held objects and partial views
  can cause omissions or incorrect fits. IDs are local to one registration.
  An empty detection stops a requested motion trial. Use `blocks=[]` for an
  intentionally empty scene.
* **Coordinates.** Each supplied pose is `[u, v, center_height, yaw]` in metres
  and radians. A full pose can instead use `[u, v, center_height, qw, qx, qy, qz]` with a unit quaternion. The origin is the center of the table's **top**, the axes
  follow `parameters["table"]["pose"]`, and yaw follows the long edge from
  +u toward +v. A flat block on the table has center height 0.015 m. Supplying
  `blocks` replaces the entire list. Include supports for elevated blocks.
  For an existing grasp, supply the held block as well. At initialization,
  bilateral pad compression up to 5 mm can widen the modeled gap to fit the
  block. The result reports this in `initial_gap_adjustment_mm`. Larger
  interpenetrations produce a registration error.
* **Feedback.** The generator sees measured initial joints, width and the
  separately held command. Joints and right jaw width evolve with each row.
  Wrist wrench, joint torques and grip force are simulated from the first sample.
  The left gripper stays closed. Camera and depth inputs stay frozen and
  perception services are unavailable. `source("simulate")` links to the
  contact model, arm dynamics and detector in the image.
* **Interpretation.** A trial stops at return, handoff, error or the requested
  prefix (default 10,000 rows). `ok` describes the trial, not task success.
  Compare `initial`, `final`, `peak_lift_mm`, `peak_shift_mm`, `final_tilt_deg`
  and pad contacts by index. `pinched_at_end` means both right pads touched
  the block at the last simulated step. There is no extra settling time. Add
  a hold in the draft to see if a block falls. Use short trials and register
  again after real motion.

The [model](../src/dual_flexiv_control/real2sim/manipulation.py) integrates
free blocks and the two GN01 pad pairs at up to 2.5 ms per step. It uses the
recorded tower fit's median friction and 120 g blocks. Contact with the table
and pads uses separate friction estimates. The pads follow calibrated FK,
with force-limited right finger slides. Objects are never attached to a hand.
Hand geometry, force response, slipping, grasping and releases are approximate.
The model omits collisions with arm links, cameras and unmodeled objects.
The live workspace gate remains independent.

Run `.venv/bin/python scripts/fit_jenga_tracking.py` with the local datasets to
reproduce the joint lag fit. Right-arm reset episodes 12–31 supplied seven
time constants. On episode 32, RMS error over 5,181 recorded samples was
0.00096 rad versus 0.00495 rad for commanded positions. This measures sampled
tracking at 15 Hz. The simulator integrates the same time constants at the
skill rate and uses the right-arm fit for both arms. The left arm and
contact dynamics have no equivalent validation.

### Force and torque feedback

A skill uses the [shared read-only API](agentic-policies.md). For example,
this draft records the load at the end of a short simulated hold.

```python
def run(robot):
    yield from robot.hold(0.1)
    side = "right"
    robot.results["wrist"] = robot.wrench(side).tolist()
    robot.results["grip_N"] = robot.grip_force(side)
    robot.results["external_Nm"] = robot.sensors.value(f"{side}/tau_ext").tolist()
    robot.results["gravity_Nm"] = robot.model.gravity(side).tolist()
```

The [simulator](../src/dual_flexiv_control/real2sim/dynamics.py) sends only
numerical model requests through the existing host connection. Each arm
starts with a prediction for the simulated state. Inspect
`trial["simulation"]["dynamics"][side]` to see the selected `backend`,
the source of the world and tool transforms, and any `fallback_reason`.

* `flexiv_studio` is preferred for the calibrated Jenga rig. It uses
  [Elements Studio](#elements-studio) with separate GN01 models and gravity
  vectors for the two arms. The replay keeps the rig's tracked poses.
* If Studio is unavailable at startup, `flexiv_rdk` uses the arm owner's
  [Flexiv RDK model](https://github.com/flexivrobotics/flexiv_rdk/blob/v1.8/include/flexiv/rdk/model.hpp).
  When link transforms are available, the simulator resolves the world and
  tool frames once at launch. An interruption of dynamics calculations
  during the rollout ends the trial.
* `rizon_urdf` uses the [local Pinocchio model](../src/dual_flexiv_control/real2sim/urdf_dynamics.py)
  if the initial RDK evaluation is unavailable. It includes the Rizon link
  inertias and a rigid GN01 payload. This fallback is specific to simulation.

The first successful model stays fixed per arm for both the skill's
`robot.model` calls and inverse dynamics. A subsequent outage ends the trial.
Omitting joint inputs uses the current simulated joint positions and velocities.
Direct Python replays with no live provider try Studio and then the URDF.
An explicitly injected `model_query` overrides that search unless a separate
`studio_query` is also supplied.

The default rig geometry accounts for the opposite 45° base tilts and
the level controller world axes. The GN01 tool profiles for 062837 and
062841 use the December 12, 2026 stored mass and center of mass. Their
RDK TCP is 150 mm from the flange. The calibrated grasp point is 190 mm
from the flange, so shifting a force between those points changes its moment.

| Reading | Simulated quantity |
| --- | --- |
| `robot.wrench(side)`, `wrench_world` | Environment on the hand at the RDK TCP, in controller world axes. Forces in N followed by moments in Nm. |
| `wrench_tcp`, `wrench` | Same load in tool axes. The `wrench` alias follows the rig's local/world setting. |
| `ft_sensor_raw` | Load at the flange in flange axes, including the gripper's weight and inertial reaction. |
| `robot.grip_force(side)`, `gripper` | Common opposing load on the two pads in N. A single pad can push with zero squeeze. The vector is width, force, moving. |
| `tau_ext`, `tau_interact` | Seven joint loads in Nm. Studio uses the tool Jacobian transpose times the world-frame wrench at the TCP. The other providers use the Jacobian and load at the flange. Only the pads interact. |
| `tau`, `tau_dot` | Required torque `M @ ddq + c + g - tau_ext` and its per-second change. Initial acceleration and torque derivative are zero. |

Use `robot.sensors.last("right/tau", 50)` for history. Up to 4,096 aligned
samples per arm signal are retained at the policy rate, including the initial
sample. The simulated clock also drives sample ages. Other signals include
`q`, `dq`, `flange_pose`, `eef` and `eef_vel`. Measured arm histories are
excluded. Frozen camera frames retain their original capture times.

The arm still follows the fitted joint trajectory. Inverse dynamics estimates
the torque required to follow it under load. Contact changes the next command
only if the skill responds to feedback. Contact forces are averaged across
MuJoCo substeps. The prescribed hand motion can exaggerate impact peaks.
The model omits sensor offsets, temperature drift, drive friction and controller
filtering. Accordingly `wrench_world_raw` and `wrench_tcp_raw` equal their
filtered counterparts. Temperature and desired motor torque are unavailable.
For either arm in Jenga rollouts, `robot.wrench_tcp_j7(side)` and
`robot.sensors.value(f"{side}/wrench_tcp_j7")` return that arm's ideal simulated
local TCP wrench. The [hardware drift estimate](agentic-policies.md#wrist-temperature-correction)
does not use any live measurements in simulation. The hardware-only
`<side>/j7_drift` and `<side>/j7_load` streams are absent in simulation.
Requesting `require_quiet=True` raises because the physical monitor is absent.

To compare static flange loads against the saved calibration poses, run

```sh
.venv/bin/python scripts/check_sim_wrist.py calibration_runs/payload-*-2026121[12]T*-both
```

Across the four runs (13 poses each), the RMS force-vector error was
1.99–5.77 N before subtracting each run's fitted sensor offset and
0.31–0.60 N afterward. The corresponding corrected moment error was
0.012–0.028 Nm. These are static consistency checks using calibration data,
including the records used to fit the payload. They do not validate impact
forces or real-world contact thresholds.

### Elements Studio

With the arms powered off, the [launcher](../scripts/studio_model.sh) creates a
disposable simulated Rizon 4s using Elements Studio 3.10.3 and RDK 1.8.
It isolates the display, processes, network and mounts, then checks the SIM
identity, RDK Professional license and idle state. The service temporarily
loads the two GN01 profiles on the virtual controller, retains one SDK model
per arm and restores the virtual flange. It accepts only numerical requests
over a private, same-user Unix socket. The policy worker receives no SDK
object, endpoint or method to change the controller.

Start the installed user service when needed. Allow roughly 35–60 seconds
for the virtual controller to come up. The service uses about one CPU core
while Studio runs. Stop it with `systemctl --user stop dfc-studio-model.service`
after trials have finished. It is independent of the physical control stack.

```sh
systemctl --user start dfc-studio-model.service
# Once ready, list model links and query an explicit pose.
.venv/bin/python -m dual_flexiv_control.real2sim.studio right
.venv/bin/python -m dual_flexiv_control.real2sim.studio right --q 0 0 0 1.57 0 0 0 --fields g M
```

In host Python, use the same read-only API without a launch or telemetry.

```python
from dual_flexiv_control.real2sim.studio import studio_model

model = studio_model()
q = [0., 0., 0., 1.57, 0., 0., 0.]
predicted = model.evaluate("right", q=q, fields=("g", "M", "J"))
```

In a policy use `robot.model.studio.evaluate("right", q=q)`. Both paths
support `g`, `c`, `M`, `C`, `J`, `dJ` and link names. The installed Python RDK
cannot convert the SDK's `T` return type, so an explicit transform request
raises an error. Studio supplies nominal Rizon 4s dynamics with the saved
payloads. MuJoCo still supplies contacts and the fitted tracker supplies
motion. The block-only probe experiments below do not calculate joint loads.

For a new installation use the [user unit](../deploy/dfc-studio-model.service)
or run `scripts/studio_model.sh` in the foreground. The launcher expects the
3.10.3 Linux installation in `~/FlexivElementsStudio` (`DFC_STUDIO_HOME`),
user namespaces, FUSE, gocryptfs, iproute2, Xvfb, xdpyinfo, xauth, mcookie
and xdotool. It searches the system path and the unpacked package tree
`~/.local/share/dfc/studio-tools` (`DFC_STUDIO_TOOLS`). The default socket
is `~/.cache/dfc/studio/model.sock`. To override it, set `DFC_STUDIO_SOCKET`
to the same absolute path in the service and host client, inside a
directory accessible only to its owner. Rebuild the policy Docker image
when updating the worker. Test the complete path with `DFC_TEST_STUDIO=1`
and `DFC_TEST_WORKER_IMAGE=dfc-policy:agent` on the skill server test suite.

## Recorded probe experiments

For [agent-driven system identification](sysid.md), run `scripts/dfc sysid` on a
frozen snapshot. It can fit parameters locally or compare Codex and Fable on
new contact equations, MuJoCo material properties or [direct simulator
source edits](sysid.md#let-codex-and-fable-edit-simulator-source). The optional Opus
handoff passes a diagnostic focus to both agents after a rollout. Live
`sysid code`, `sysid compare` and `sysid claude` commands use provider accounts.

Use the local replay pipeline below to investigate a recorded push, try a different command trajectory,
or test a better contact model. It reads committed DFC rollouts and the rig calibration.
It has no hardware connection, makes no model API calls, and leaves DFC sessions,
calibrations, policy code and datasets unchanged.

DFC uses [AutoSim](https://github.com/SakanaAI/AutoSim) for its program search over
recorded trajectories. These episodes already supply commanded motion, force feedback
and some scene geometry. That makes it possible to score proposed contact laws
directly against DFC sensor readings. MuJoCo then provides a separate check on whether
the physical scene reproduces the observed block displacement.

## Run on the collection host

From the DFC checkout, run the first command after a new rollout is committed. The other
commands replay the validation sweeps, evaluate a frozen choice on test, and draw the test
diagnostics.

```bash
.venv/bin/python -m dual_flexiv_control.real2sim update
.venv/bin/python -m dual_flexiv_control.real2sim replay --jobs 2
.venv/bin/python -m dual_flexiv_control.real2sim test --jobs 3
.venv/bin/python scripts/plot_real2sim.py
```

Use `replay --split train` to inspect the training episodes. Physics runs on CPU and saves
every frame. Run `test` only after choosing the model on validation. A new installation
also provides `dfc-real2sim` as the command name.

For a side-by-side recording of a replay, choose the probe name from the manifest.
The following example uses handoff 27 in the original test set. Run it after `test`.
Rendering requires EGL, FFmpeg with libx264 and drawtext, and the DejaVu Sans font.

```bash
.venv/bin/python scripts/render_real2sim.py --probe probe_010
```

The video is saved as `comparison.mp4` next to that probe's trajectory. It aligns
the static left video to the simulated poses by episode frame. The header shows the
final wrist-camera reading and simulated protrusion when a matching measurement
exists. The orange block marks that measurement's target. The simulated camera
rotates toward the exit face to show the final push.

For a fresh checkout use a separate environment with the `real2sim` extra. The recorder's
environment can remain as it is. Install [SakanaAI AutoSim](https://github.com/SakanaAI/AutoSim)
at the revision used here. These setup commands are only needed once.

```bash
export UV_PROJECT_ENVIRONMENT=.venv-real2sim
uv sync --locked --extra real2sim --extra dev
git clone https://github.com/SakanaAI/AutoSim.git outputs/real2sim/upstream/AutoSim
git -C outputs/real2sim/upstream/AutoSim checkout --detach 9768e5f9ea6cf35c747b14e3e0a916a09da0c7ba
.venv-real2sim/bin/dfc-real2sim update
.venv-real2sim/bin/python -m pytest -q tests/test_real2sim.py
```

The defaults are `--datasets datasets/dfc`, `--calibration runtime/calibrations/static_stereo.json`,
`--engine outputs/real2sim/upstream/AutoSim` and `--output outputs/real2sim/jenga`.
Use the same output root for each command. The plot script accepts `--output` too.
The [configuration](../src/dual_flexiv_control/conf/real2sim_jenga.yaml) fixes the held-out
DFC run IDs and nominal geometry for this rig. For a different corpus pass `--config` with
quoted session IDs. Keep whole sessions together. Use a new output root if redefining the task.

## What was measured here

On December 11, 2026 the local datasets contained 82,620 frames in 58 episodes. Failures,
interruptions and negative rewards remain useful if they include valid motion. The empty
`jenga_stack_eval_jenga_stack` dataset contributed no episodes.

| Recorded task | Episodes | Moving episodes | Contact windows |
|---|---:|---:|---:|
| Jenga reset | 12 | 10 | 0 |
| Jenga stack, stream | 3 | 3 | 0 |
| Wooden Jenga | 3 | 3 | 0 |
| Right-side wooden | 3 | 2 | 0 |
| Wooden sweep | 5 | 4 | 9 |
| Wooden handoff | 32 | 25 | 82 |

The test set contains **one DFC session** with three handoff sweeps (27–29) and one
reset episode. Validation has two sessions with contacts and two additional sessions
with arm motion. All results below describe conditional replay of recorded commands.
A withdrawal can reflect a force-triggered decision made by the real policy. This
benchmark cannot establish how a new policy will behave in closed loop.

| Metric | Validation | Test | Test comparison |
|---|---:|---:|---:|
| Arm joint RMSE | 0.00263 rad | 0.00335 rad | 0.01542 rad using commanded joints directly |
| Axial load MAE | 0.140 N | 0.235 N | 0.722 N repeating the last observation |
| Peak load MAE | 0.294 N | 0.549 N | 0.337 N repeating the last observation |
| Far-face protrusion MAE | 0.97 mm (2) | 3.46 mm (3) | Camera measurements after the push |

As a physics baseline, replaying validation with the same trained median friction
(0.1017) on every block gave 1.25 mm mean error. The fitted slot values improved
handoff 24 from 2.41 to 0.52 mm and worsened handoff 25 from 0.09 to 1.41 mm.
Both labels refer to the same layer and slot. To reproduce the baseline, pass only
`config`, `layers` and `manifest["model"]["friction"]` to `scene.build_xml` and
reuse the validation probes with `scene.replay` and `validation.protrusion_mm`.

Peak prediction **regressed** on the test session. The simulated block stuck out 5.65 mm
too far in handoff 27 and 4.55 mm too far in 28. Handoff 29 came within 0.18 mm.
The sample is small and the camera is itself an estimate. Do not infer force thresholds,
grasp feasibility, tower stability or success rates from these numbers.

## How the pipeline works

1. **Ingest.** Read DFC's `meta/dfc.json` through its metadata API. Resolve each
   `EpisodeRef` with LeRobot's episode index, including shared Parquet files. Match the
   named DFC q and q_d columns on each arm. Require non-dry-run qpos, nominal 15 Hz,
   commanded frames, valid samples and sensor age under 50 ms. Split at gaps and
   discard segments under 16 frames or 0.01 rad commanded span. A metadata mismatch
   stops the update before publishing. Re-run after the recorder finishes its commit.
2. **Identify arm tracking.** Fit five past target increments to measured joint error
   by least squares per joint, pooled across arms. The first five frames warm up each
   segment. The 37 train, six validation and four test episodes yield 71,909, 29,812
   and 18,902 scored arm frames respectively. This estimates sampled action tracking,
   including timing lag. It is not an estimate of motor torques.
3. **Register probes.** Use DFC Rizon forward kinematics, mount frames, the calibrated TCP,
   and each skill's tower center and top-touch correction. Identify visits to even end-on
   layers by the commanded tip path. The first rise of at least 0.22 N in baseline-subtracted
   negative local TCP z starts the forecast. This assumes the DFC arm's local wrench setting.
   Weak touches, stale samples and incomplete windows can be missed. No video inference is
   required. The script reuses perception saved by the skill. The rig's current TCP is
   assumed applicable to historical episodes, and its calibration hash is recorded.
4. **Fit force response.** The [AutoSim application](../src/dual_flexiv_control/real2sim/autosim)
   supplies four force samples ending at touch, layers above the target, slot, and the
   commanded tip travel in mm relative to touch. Predict the next 16 samples (1.07 s).
   AutoSim's Python evaluator runs each program separately, supplies targets only to
   `fit(train)`, and checks the rollout shape and finiteness. The three programs
   implement persistence, a spring with a Coulomb limit, and a fitted loading and
   unloading response. DFC computes MAE, RMSE and peak error on raw predictions before
   the upstream divergence clamp. The last model won on the 10 validation windows
   after fitting 64 training windows. There were 17 test windows.
5. **Replay the tower.** MuJoCo integrates 21 independent free blocks in the seven-layer
   scenes at 2.5 ms. The first contact anchors the tower frame. Interpolate the fitted
   arm's tip path in recorded time with closed horizontal fingers. Right-side probing is
   reflected into the same approach coordinates. No subsequent force or camera resets
   move the blocks. Wood friction is estimated separately from training loads, assuming
   120 g per block and equal vertical load sharing. Slot-specific coefficients absorb
   binding, surface variation and geometry error. Stopped pushes give lower bounds.
   Mass and friction are not separately identified. The physical model assumes a full
   tower and a 0.3 mm side seam. The load predictor is a separate observation model,
   not the MuJoCo contact force.
6. **Validate.** Compare the final target end relative to the neighboring layers against
   the first measured wrist overhang, only when the slot agrees. Exclude unmeasured
   estimates and mismatches. Only eight of the 15 replays have a usable camera label.
   The simulation covers probing and pushing. Taking, gripping, carrying, placing,
   reset object dynamics, camera synthesis and the full bimanual policy remain outside
   the validated model.

## Agent workflow after each rollout

`update` is a one-shot command for a coding agent or post-commit job. There is no
background watcher. New session IDs enter training by default. Retries of a reserved
session stay in that partition. The pipeline fingerprints source episodes, calibration,
rig, code and config. It reuses identical revisions and experiment results.

For a genuinely new training probe, `incoming` replays the previous program fitted
only on the old train split, before evaluating the new contact fit. On a replayed
update with sweep episode 4 withheld and then restored, the old model saw 57 training
windows and scored seven new windows at 0.121 N MAE. The refit saw 64. This checks the
update protocol on historical data. Revisions to old episodes do not qualify as new
evidence. A rollout without registered contacts may still improve arm tracking.

1. Read `current.json` under the output root. Inspect `changed`, `incoming`, and
   `winner.worst`. Look up each frame in the original DFC episode. The manifest under
   `snapshots/<revision>/` records every inclusion, exclusion, split and contact frame.
   `probes.npz` carries force and conditioning arrays in manifest event order.
2. Copy [the compliant candidate](../src/dual_flexiv_control/real2sim/candidates/compliant.py)
   to a new Python file. Implement `rollout(data, scalars, dt, n_steps)` returning
   `[n_steps, 1]`. Optional functions are `fit(train)` and `parameters()`. Use only
   the available force prefix and travel up to each prediction step. Keep scoring and
   data selection fixed. The evaluator exposes the complete prescribed motion, so
   review custom programs for causality. Do not tune against the test session.
3. Run a challenge with an explanation of the proposed change.

```bash
.venv/bin/python -m dual_flexiv_control.real2sim update \
  --program path/to/candidate.py --note "Estimate unloading delay from training probes"
```

A candidate can replace the validation winner only if MAE falls and neither RMSE nor
peak MAE rises. DFC archives source, parent, note, predictions, parameters, scores and
AutoSim diagnostics under `experiments/<id>/`. The test report and figure are in the
test candidate's directory. Inspect `replays/<revision>/<split>.json` for camera error
and `replays/<revision>/probe_*/trajectory.npz` for every simulated block pose.
A force win does not certify a physics change. For physics experiments change a copy
of the YAML or scene code and use a separate output directory to compare validation
replays on the same episodes.

**Use reviewed local candidate code only.** AutoSim uses its weaker Python audit hook when
bubblewrap cannot isolate a child, as on this host. Candidate programs are executable
Python. The output tree, archived incumbents and evaluator checkout must also be trusted.

The DFC command uses the pinned [AutoSim](https://github.com/SakanaAI/AutoSim/tree/9768e5f9ea6cf35c747b14e3e0a916a09da0c7ba)
evaluator and dataset registry. The coding agent proposes programs and DFC keeps the
revision history. To use the full upstream search CLI in a separately configured
environment, set `DFC_JENGA_SNAPSHOT` to the absolute snapshot directory and pass
`--app src/dual_flexiv_control/real2sim/autosim --datasets jenga_probe`. Use a new
AutoSim knowledge base for each changed dataset. No hosted search or external data
transfer is part of the DFC command. See [Programmatic Discovery of Physical Dynamics](https://arxiv.org/abs/2612.11280)
for the program search method.

## Try a different command sequence

Run from the checkout with the DFC Python environment. The example uses the first
validation sweep. A probe stores the pre-touch history, selected arm's seven q_d
commands and registered tip path, plus a standalone MuJoCo XML per tower height.

```python
import json
from pathlib import Path
import numpy as np
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.real2sim.scene import replay_actions

root = Path("outputs/real2sim/jenga")
revision = json.loads((root / "current.json").read_text())["revision"]
snapshot = root / "snapshots" / revision
manifest = json.loads((snapshot / "manifest.json").read_text())
name = next(p["name"] for p in manifest["probes"] if p["split"] == "val")
layout = DFCStateActionLayout.bimanual_qpos()
with np.load(snapshot / f"{name}.npz") as probe:
    actions = np.zeros((len(probe["times"]), layout.action_dim))
    actions[:, layout.primary_slice(str(probe["poker"]))] = probe["commands"]
poses = replay_actions(snapshot, name, actions)
```

Change the probing arm targets after the initial contact and rerun. The interface
consumes that arm's seven q_d fields. It holds the probe closed and parks the other
arm. It returns `[frame, block, 7]` with xyz in metres and wxyz quaternions, ordered
from the bottom layer upwards and slots −1, 0, +1. The x axis points into the tower.
