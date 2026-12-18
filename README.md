# dual-flexiv-control

See [Agent-assisted policy development](docs/agentic-policies.md) for the isolated Docker worker, episode inspection, offline comparisons and optional agent sessions.
See [Harbor exports and the Stirrup baseline](docs/harbor.md) for automatic local launch exports, the portable Jenga decision task, launch scores and ATIF traces.

Control, visualization, data collection, and online policy evaluation for the RVL **bimanual Flexiv**. Four
kinds of component, decoupled by zero-copy shared-memory data streams so each runs in its
own process at its own rate:

1. **The brain** (`brain/`) — the main processing pipeline. Subscribes to data
   streams, observes them, and pulls the last `k` elements of any signal.
2. **The Flexiv interface** (`interfaces/flexiv/`) — wraps **real `flexivrdk`**
   (RDK 1.8), one process per arm. Read-only by default (proprio streams only);
   with `arm.control_enabled=true` it consumes the brain's control channel. Real
   `qpos` sessions hand robot ownership to a small C++ sidecar which preserves
   the selected RT-position or NRT-joint-impedance mode; the Python process
   retains ownership of the telemetry shared-memory segments across that handoff.
4. **The control channel** (`control/`) — a **second IPC category**, brain→arm
   (the inverse of the telemetry streams). The brain posts targets to a latest-wins
   **setpoint** mailbox and discrete events to a reliable **command** queue; the arm
   consumes them. Reuses the same shared-memory ring under `<run>/control/`.
3. **The ZED camera interface** (`interfaces/zed/`) — wraps the **ZED SDK
   (`pyzed`)**, one process per camera, publishing image frames as streams: two
   **ZED X Nano** wrist cameras (one per arm) and one static external **ZED 2**
   stereo camera.
4. **The FACTR interface** (`interfaces/factr/`) — consumes each leader's WebSocket and
   publishes its raw Dynamixel reading, converted DFC/Rizon pose, and explicit
   per-field live telemetry streams. The
   socket is duplex: `FactrClient.send_force_feedback` pushes follower external
   joint torques back up it (joint-space `force_feedback` frames) for the leader's
   force-feedback term. At that boundary, RDK's environment-on-follower `tau_ext`
   is negated into FACTR's follower-on-environment convention; FACTR's original
   feedback equation negates it again, preserving the reflected torque direction.

[Jenga real-to-sim](docs/real2sim.md) fits arm tracking and contact response from recorded
DFC rollouts, scores candidate simulators with AutoSim, and replays pushes into a free
MuJoCo tower. The workflow runs offline with `python -m dual_flexiv_control.real2sim update`.

## Architecture

```
 FlexivInterface(LEFT/RIGHT)  process ─┐  shared-memory ring buffers  ┌─ BrainNode  process
 ZedInterface(wrist_l/wrist_r/static)  ─┤      (one per signal)        └─  reads last k
 FactrInterface(leader WebSockets)      ─┘
```

* **Streams** are single-producer / multi-consumer ring buffers in POSIX shared
  memory (`/dev/shm`). One producer (the owning interface) appends; any number of
  consumers attach by name and read the newest `k` samples — no copies, no IPC
  round-trips. Coordination is a lock-free **seqlock** (a published global write
  count + per-slot sequence stamps); readers re-validate each slot so a buffer
  that laps a slow reader degrades to "freshest valid suffix", never corruption.
* **One stream per signal, per arm.** Each arm publishes `q`, `dq`, `tau`,
  `tau_ext`, `tau_interact`, `wrench`, `eef`, `eef_vel` as separate streams named
  `left/…` and `right/…`.
* **One stream per camera view.** Each ZED camera publishes one stream per
  *view* — `left`/`right` RGB (`uint8`, `H×W×3`) and optional `depth` (`float32`,
  `H×W`, metres) — named `cam/<camera>/<view>` (e.g. `cam/wrist_left/left`,
  `cam/static/left`, `cam/static/right`). A frame is stored **flattened** to a
  fixed-dimension `(H*W*C,)` vector (the ring carries fixed-dimension vectors);
  consumers reshape it back with `cameras.reshape_frame`. The image dtypes
  (`uint8`/`uint16`) are the only addition to the otherwise float-only ring.
* **Multiprocess, spawned (never forked).** flexivrdk runs live threads/services;
  forking would corrupt them, so every node is a fresh interpreter that opens its
  own connection. Discovery is a directory of tiny JSON manifests per run.

### Proprio → Flexiv RDK 1.8 mapping

| Stream            | dim | RDK 1.8 `RobotStates` field            |
|-------------------|-----|----------------------------------------|
| `<side>/robot_timestamp` | 2 | `timestamp` (`seconds`, `nanoseconds`) |
| `<side>/q`        | 7   | `q` (link-side joint positions)        |
| `<side>/theta`    | 7   | `theta` (motor-side joint positions)   |
| `<side>/dq`       | 7   | `dq` (link-side joint velocities)      |
| `<side>/dtheta`   | 7   | `dtheta` (motor-side joint velocities) |
| `<side>/tau`      | 7   | `tau` (measured joint torques)         |
| `<side>/tau_des`  | 7   | `tau_des` (desired joint torques)      |
| `<side>/tau_dot`  | 7   | `tau_dot` (measured torque derivative) |
| `<side>/tau_ext`  | 7   | `tau_ext` (estimated external joint torques) |
| `<side>/tau_interact` | 7 | `tau_interact` (interaction joint torques) |
| `<side>/temperature` | 7 | `temperature` (measured joint temperatures) |
| `<side>/ft_sensor_raw` | 6 | `ft_sensor_raw` (raw flange force/torque) |
| `<side>/wrench`   | 6   | `ext_wrench_in_tcp` (TCP frame) — or `ext_wrench_in_world` (world) via `--wrench-frame` |
| `<side>/wrench_tcp` / `wrench_world` | 6 | Both filtered external wrench frames |
| `<side>/wrench_tcp_raw` / `wrench_world_raw` | 6 | Both unfiltered external wrench frames |
| `<side>/eef`      | 7   | `tcp_pose` `[x,y,z,qw,qx,qy,qz]`       |
| `<side>/eef_vel`  | 6   | `tcp_vel` `[v(3), ω(3)]`               |
| `<side>/flange_pose` | 7 | `flange_pose` `[x,y,z,qw,qx,qy,qz]`    |

### Cameras → ZED SDK mapping

One `ZedInterface` process per camera; `dim` is **derived** from the configured
resolution (`width*height*channels`), never hand-set. The default rig:

| Camera        | Model      | Streams (views)                  | view → ZED source            | dtype / shape         |
|---------------|------------|----------------------------------|------------------------------|-----------------------|
| `wrist_left`  | ZED X Nano | `cam/wrist_left/left`            | `VIEW.LEFT` (RGB)            | `uint8` `(H,W,3)`     |
| `wrist_right` | ZED X Nano | `cam/wrist_right/left`           | `VIEW.LEFT` (RGB)            | `uint8` `(H,W,3)`     |
| `static`      | ZED 2      | `cam/static/left`, `…/right`     | `VIEW.LEFT` / `VIEW.RIGHT`   | `uint8` `(H,W,3)`     |
| *(optional)*  | —          | `cam/<cam>/depth`               | `MEASURE.DEPTH` (metres)     | `float32` `(H,W)`     |

Add `right`/`depth` to any camera's `views` to publish more (depth also needs a
`depth_mode`). The **ZED SDK 4.x / `pyzed`** is required only for real cameras
(installed separately via Stereolabs' `get_python_api.py`, not from PyPI — hence
not a project dependency); with `runtime.sim=true` a `FakeZedSource` synthesises
animated frames so the whole pipeline runs hardware-free, exactly like the Flexiv
sim source.

## Environment

Python is pinned to **3.12** (newest CPython with a published `flexivrdk`
manylinux x86_64 wheel and the most mature ecosystem). A dedicated conda env:

```bash
conda env create -f environment.yml          # creates env "dual-flexiv-control"
conda activate dual-flexiv-control
pip install -e ".[dev]"                       # editable install + pytest
native/flexiv_rt_controller/build.sh          # build the RDK 1.8 joint-control sidecar
```

The native build links against the installed `flexivrdk==1.8.0` extension. It needs the
matching public headers; the build fetches the exact v1.8 commit, or uses an
existing checkout supplied through `FLEXIV_RDK_SOURCE_DIR=/path/to/flexiv_rdk`.
Set `DFC_FLEXIV_RT_CONTROLLER=/path/to/dfc-flexiv-rt-controller` only when the
binary is installed somewhere other than `PATH` or the default `build/` tree.

## Configuration (Hydra)

Configuration is composed by [Hydra](https://hydra.cc) from
[`conf/`](src/dual_flexiv_control/conf) and validated against the structured schema
in [configs.py](src/dual_flexiv_control/configs.py). Three orthogonal axes select a
run — **rig** (what hardware exists), **task** (what is demonstrated/evaluated),
and **phase** (`runtime.phase=collection|eval`):

```
conf/
  config.yaml              # tiny: composes the groups below (rig=bimanual, task=default, …)
  rig/                     # WHAT HARDWARE EXISTS (select with `rig=<name>`):
    bimanual.yaml          #   both arms + 3 cameras + both FACTR leaders (default)
    left_only.yaml         #   left arm + static ZED + left leader
    right_only.yaml        #   right arm + static camera + right leader
    bench.yaml             #   dummy left arm + the one real ZED (bring-up/testing)
  task/                    # WHAT IS DEMONSTRATED (select with `task=<name>`):
    default.yaml  handover.yaml    # instruction + dataset (repo_id) + phase counts
  recording/default.yaml   # dataset-export machinery (root, encoders, writer threads)
  runtime/default.yaml     # sim, runtime_dir, duration_s, phase, save_grace_s
  brain/default.yaml       # rate, attach timeout, subscriptions
  factr/                   # FACTR server sets selected by the rig: bimanual / left / right
  arm/                     # arm templates: flexiv (real), flexiv_dummy (fabricated)
  camera/                  # camera templates: zedx_wrist, zed2_static
  control/                 # control-type library (command schemas, SDK-aligned):
    qpos.yaml  delta_qpos.yaml  end_effector.yaml  eef_vel.yaml  force.yaml
```

A **rig** file carries the hardware composition — which `arm@arms.<side>` /
`camera@cameras.<name>` / `factr` entries exist, their serials and display names —
via Hydra's [experiment pattern](https://hydra.cc/docs/patterns/configuring_experiments/)
(`# @package _global_` + absolute package-directed defaults). Bring-up on a bench
with no robots is one override away:

```bash
dual-flexiv-control rig=bench runtime.phase=collection   # dummy arm + real ZED,
                                                         # records to datasets/bench/
dual-flexiv-control rig=right_only runtime.phase=collection  # right follower + right leader only
```

Each live arm's `tool_name` identifies an existing Flexiv Elements tool profile
(payload and TCP), independently of `gripper.name` (the device identifier). At
control-session startup DFC enters IDLE, verifies the profile exists, switches
only when it is not already active, and confirms/logs the active parameters.
Failure aborts control startup instead of moving with an unknown payload model;
an empty `tool_name` deliberately leaves the Elements-selected tool unchanged.

On a real bimanual rig, **Run → Zero both force sensors** tares both wrists
in place. Confirm only when the arms are still, the grippers are empty and
the tools are clear of contact. Stay clear while the servos enable. Both
arms must report ready with their configured tools before DFC requests
`ZeroFTSensor`. The dashboard shows each arm's rest force before and after
zeroing in newtons and flags residuals over 0.5 N for review. Check both
readings if one arm fails after the other has already zeroed. This action
leaves tool profiles and gripper positions unchanged. It never runs on startup.

Cameras compose just like arms: `camera@cameras.<name>: <template>` places a
template at `cameras.<name>`, with per-camera `serial`/`placement` set in the rig
file. Override resolution/fps/views from the CLI, e.g.
`cameras.static.resolution=HD1080 cameras.static.width=1920 cameras.static.height=1080`
or `'+cameras.static.views=[left,right,depth]' cameras.static.depth_mode=NEURAL`.
Camera streams are produced unconditionally but are **not** in the brain's default
subscription (proprio only); subscribe to them explicitly, e.g.
`'brain.subscribe=[left/q, cam/static/left]'`.

A policy can ask for extra streams that run only while that policy does, such as
stereo-model depth for a camera (`policy.streams`); see
[docs/policy-streams.md](docs/policy-streams.md).

Each **task** carries the `language_instruction` and `state_signals` shared by
both phases, its demonstration dataset (`collection.repo_id` — required, so tasks
never silently share one), plus the counts unique to each phase —
`collection.num_episodes` (demos to teleoperate) and `eval.num_timesteps` (rollout
horizon). Evals are recorded to `eval.repo_id`, or to
`<collection.repo_id>_eval` when it is omitted. Add a task by copying
`task/default.yaml`; select it with `task=<name>`
and tune fields inline, e.g. `task=handover task.eval.num_timesteps=800`.
Collection, eval, and skill replay all use one shared episode recorder. Every
recorded frame snapshots the latest state of every configured stream used by the
live 3D scene or plots. Numeric fields live under `viz.*`, with a paired
`viz_meta.*.valid` bit and native monotonic timestamp. This includes follower
proprioception, measured gripper state, converted/raw leader state, all FACTR
telemetry, and whichever phase-owned target/prediction streams exist. RGB
streams alias the existing `observation.images.*` features instead of being
encoded twice. Full-resolution depth is rounded from float32 metres to uint16
millimetres (zero marks an invalid pixel) and encoded as lossless FFV1/Matroska
under `live_visualization/episode-*`; validity and native timestamps remain in
the episode manifest. The complete stream-to-storage mapping
lives in `meta/dfc.json` under `dataset.live_visualization`; small mode adapters
add collection, policy-eval, or skill-specific fields and episode provenance.

Demonstrations and policy evaluations also save native-rate telemetry in
`full_rate_proprio/episode_XXXXXX/samples.parquet`. Each configured arm
contributes its state streams, including robot timestamps, joint temperatures
(seven values in °C on Flexiv), joint positions, velocities and torques, raw
flange force/torque, TCP pose and velocity, and raw and filtered wrenches.
These temperatures describe the joints. The wrist force/torque sensor has no
separate temperature field in this recording. The recorder includes measured
gripper state and raw and converted FACTR commands when configured, the posted
`cmd/<side>/{setpoint,gripper}` inputs, and the effective `command/<side>/q_d`
when published by a joint controller.

Each sample keeps its monotonic timestamp and producer sequence index. The
adjacent `manifest.json` lists component names, units, shapes, dtypes, rates,
sample counts and detected drops. Arm state defaults to 200 Hz. Camera, state
and action rows in LeRobot keep the configured collection or evaluation rate
(default 15 Hz). When resuming older datasets, check each episode's
`full_rate_proprio` entry in `meta/dfc.json` for availability. Earlier episodes
are unchanged.

For replay, read `episodes["<index>"]` in `meta/dfc.json`. New demonstrations,
evaluations and taught-skill replays include two additional fields.

* `control.coeffs` holds the phase's configured coefficients. Each driven arm
  in `control.arms` includes the controller configuration, rate, tool, wrench
  frame and gripper settings. `control.factr_leaders` includes configured leader
  gains and calibration when present. These settings describe the run at startup.
* `repositories` records full Git commit IDs and dirty flags for the DFC
  checkout, the locally launched FACTR server, and the skill library when its
  server reports a revision. LeRobot and Flexiv RDK include installed versions
  and Git IDs when available. Local checkouts are sampled once per recording run.
  A dirty flag indicates that the commit alone cannot reproduce local edits.
  Missing revision data is null. Add other local checkouts by name under
  `recording.repository_paths`, for example `{policy: ~/my-policy}`.

Use `control.arms.right.applied` (or `left`) for the values sent to the RDK.
Joint impedance reports contain the robot's nominal stiffness `K_q_nom`,
resolved stiffness `K_q` (Nm/rad), damping ratios `Z_q`, and velocity and
acceleration limits (rad/s and rad/s²). Cartesian reports include impedance,
motion limits and any configured contact or force settings used by that mode.
The controller reports once at setup, with a host monotonic `timestamp_ns`.
Multiple demonstrations in that control session share the report.
Simulation and missing hardware reports leave `applied` null. Dry runs have no
driven arms. Rebuild the native controller with
`native/flexiv_rt_controller/build.sh` when deploying this change.

For an [agent that switches controllers](docs/agentic-policies.md#per-arm-control),
the startup report stays fixed. `control.events` lists each requested and applied
mode, gain or axis change by arm, revision, monotonic time and stream sequence
index. Joint stiffness requests are multipliers of startup gains. Applied
stiffness is in Nm/rad on hardware and relative to startup in simulation.
`control.force_limits` records the effective limits. The applied Cartesian
event includes the entry TCP pose in xyz, wxyz order.

For replay, use `cmd/{side}/controller` and `cmd/{side}/controller_applied` in
`full_rate_proprio/episode_XXXXXX/samples.parquet`. These include every posted
and acknowledged wrench target, including changes within one revision. Use
the adjacent manifest for column order and units. Applied means the arm
controller sent the command successfully. Compare with measured wrench
telemetry for the contact response. Camera-aligned action rows retain the
joint and gripper layout and cannot reconstruct those forces alone.

Each shipped task also declares `collection.start_qpos` as raw per-side follower
joint positions in radians. At every episode boundary collection holds the
followers at that pose, shows it as a purple ghost in the 3D viewer, and waits for
RDK FK of the calibrated `factr/<side>` follower command to match the recorded
`collection.start_eef_pose` before enabling teleoperation or recording. The FK
result is published on the existing `eval/<side>/eef_horizon` viewer stream and
checked with `start_position_tolerance_m` and `start_rotation_tolerance_rad`; no
URDF FK, measured-follower gate, or joint-space guard is used. The native arm
publishes this pose only after its direct MoveJ to home completes. Leader control
then blends smoothly from home to the live command over
`collection.start_control_ramp_s` (2 s by default), avoiding a target step.
In the dashboard, select a task and click **Record home pose** to start a
control-only leader session. Position the selected followers, then click **Save
home pose**; their measured raw qpos and simultaneous RDK TCP pose are written
atomically to that task's YAML and control stops. This capture does not open a
recorder or create an episode.

**Go home** (`move_home`) moves one idle arm to the selected task's exact
`collection.start_qpos`. It uses `RobotPlanning.joint_path` with the rig's
workspace calibration and fresh positions for every configured arm. The other
arm must stay still. The planner checks the swept motion against the rig meshes
and table, and can use OMPL to detour. Objects being manipulated are outside
this scene. The arm follows the TOPP-RA samples in joint impedance mode.
Press **Stop home move** or Space to cancel.

Go Home uses the shared joint planner and its timed trajectory checks.
The planner leaves 2° inside the tighter of the controller
and URDF soft limits. A joint already in that margin may move back inwards.
Home uses absolute joint angles, so a planned move may exceed 180° on a joint.
Each individual command must still reach its planned angle without wrapping or clipping.
The smallest singular value of the flange Jacobian (metres and radians) must
be at least 0.02 at the endpoints, at samples spaced at most 0.01 rad per joint
along each edge, and at each commanded row. A missing calibration, an invalid
endpoint or a failed search stops the request without a direct MoveJ fallback.

Before a controlled eval, DFC sends each follower to the task's recorded
`collection.start_qpos` through the normal q-position control channel and waits
for every arm to converge before the first policy inference. This reuses the
arm's guarded MoveJ bootstrap and is enabled by `task.eval.move_to_home=true`;
the tolerance, timeout, and settle window are configured under
`task.eval.home_*`.

Each stream's schema (`dim`, `dtype`, `capacity`, `rate_hz`) lives under its path,
e.g. `arms.left.streams.tau` → stream `left/tau`. The **control configs** lay out
each control kind's command schema; `streamed` lists which fields the brain posts
per tick (the rest are static limits from the coeffs). The brain posts latest-wins
setpoints over IPC at its own rate. Real hardware joint control uses the native
sidecar; simulation and `arm.rt_streaming=false` use the equivalent Python path:

| Controller | RDK mode | send fn | streamed (per-tick) |
|---|---|---|---|
| `qpos` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` (overdamped default) |
| `qpos_impedance` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` |
| `qpos_overdamped` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` (overdamped) |
| `delta_qpos` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` (policy loop accumulates Δq into `q_d`) |
| `end_effector` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `pose_d`, `twist_d` |
| `eef_vel` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `twist_d` (arm integrates `pose_d`) |
| `force` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `wrench_d`, `pose_d` |

Each policy imports its command/controller semantics under `policy.control`, and
each arm in the selected rig uses that controller for the run. Tasks contain the
instruction, observation schema, dataset identity, and phase counts only. Every
joint command reaches one absolute joint-impedance execution path. ``qpos`` and
``qpos_overdamped`` share the overdamped default; ``qpos_impedance`` retains the
stiffer nominal-gain preset.

**Joint-command shaping.** Collection obtains real commanded follower targets at
200 Hz but stores policy targets at 15 Hz. Eval and skill replay reconstruct the
intermediate command trajectory with timestamp-based linear interpolation in
joint space; there is no action EMA. The default live command cadence is 200 Hz.
All three phases take that cadence from the shared `brain.rate_hz` setting.

| Path | Joint-target shaping | Live follower command | Recorded semantics |
|---|---|---|---|
| Collection teleop | Calibrated FACTR joints are blended only during the one-time start ramp, then sent directly. | Nearest-branch- and limit-resolved absolute `q_d` + zero `dq_d`, normally refreshed at 200 Hz | Latest effective follower `q_d` + continuous gripper, normally sampled at 15 Hz |
| Collection/eval home bootstrap | The fixed start target is repeatedly posted or executed by guarded MoveJ. | Absolute `q_d`; no policy command is active yet | Not recorded during the pre-episode gate |
| Eval `qpos` | Linear interpolation between adjacent policy `q_d` waypoints, normally from 15 Hz to 200 Hz | Interpolated absolute `q_d` + zero `dq_d` | Exact source policy `q_d` + continuous gripper at 15 Hz |
| Eval `delta_qpos` | Policy deltas are accumulated into absolute `q_d`; no EMA | Absolute `q_d` + zero `dq_d` at the policy rate | Exact policy delta + continuous gripper |
| Skill or reset replay | Linear interpolation between adjacent taught `q_d` waypoints at 200 Hz | Interpolated absolute `q_d` through the shared `qpos` path | Exact taught `q_d` + recorded continuous gripper at the skill FPS |

Collection, policy evaluation (including streaming), and skill replay preserve
normalized gripper commands continuously: 0 is fully open, 1 fully closed, and
intermediate values request intermediate widths. Values are held between source
frames. Gripper width mapping, velocity, force, rate limits, and deadband still
apply. The legacy binarization options have been removed.

Grippers are discrete: their source value is held across each interpolated joint
segment and switches at the next source waypoint; `>0.65` is closed. Raw policy
predictions and horizon visualization remain unchanged; eval stores the raw chunk
endpoint separately in `eval.raw_prediction`
and the packed arm command in `eval.controller_action.<side>`.

These are not three independent robot controllers. Collection has its own teleop
producer; eval and skill replay share `ActionExecutor`; all three ultimately use
the persistent arm interface, its deadman/safety checks, and the same Flexiv send
boundary. Eval and skill replay use the same q-space interpolation helper and
shared 200 Hz command-rate default. Collection's only host-side smoothing is the
one-time start-pose ramp. The phases may select
different coefficients (`task.collection.coeffs`,
`task.eval.coeffs`, or `skill.coeffs`). Collection and skill replay currently
require joint-position control. Eval can use any configured policy control kind,
although its optional joint-home bootstrap only supports `qpos`/`delta_qpos`.

**Dataset and policy boundary.** `action` remains the standard LeRobot storage and
policy-wire key; it is a container name, not an adequate physical description. In
a qpos demonstration its semantic name is **commanded follower joint target**:
per arm, resolved `q_d` in radians plus a normalized gripper command. Do not call
that value a follower pose—DFC reserves `pose_d` for a Cartesian TCP pose.
`observation.state` is the measured follower state. `layout.py` derives their
element names, dimensions, and per-arm slices from the selected rig and controller;
collection and evaluation both reuse it. An
endpoint adapter only implements an endpoint family's protocol. For OpenPI this
means request key placement, image nesting/layout,
prompt placement, and response parsing. Any checkpoint-specific embodiment
projection is declared in its policy YAML as named `source` → `target` index
copies, constants, and measured-state holds. See
`conf/policy/pi05_aloha.yaml`: the omitted Flexiv joints, ALOHA gripper slots,
camera mapping, and the complete 14-D → 16-D return mapping are readable there;
there is no ALOHA-specific Python adapter.

Cosmos Policy is selectable with `policy=cosmos`. Its adapter sends
`static_left`, `wrist_left`, `wrist_right`, and the full 14-D bimanual measured
joint state to `POST /act`, then accepts only finite `(horizon, 16)` absolute-qpos
actions (seven joints plus gripper for each arm). The default server is
`borabora:8777`; override `policy.host` or `policy.port` for another deployment.

**Streaming policies** (`policy=stream`) are programs you run yourself, as their
own process on the rig machine. A program reads the live streams straight from
shared memory and pushes absolute joint-position targets to the eval run over a
local socket; it never imports this package. Write one with the standalone
client in [clients/dfc_policy_client](clients/dfc_policy_client/README.md):

```python
from dfc_policy_client import PolicyClient

client = PolicyClient("~/dual-flexiv-control/runtime", name="hold_home")
for episode in client.episodes():            # waits for an eval run
    rate = episode.rate()
    while episode.active:
        episode.command(q={side: episode.home(side) for side in episode.sides})
        rate.sleep()
```

Start the program first, then the eval (`policy=stream`, or pick **stream** in
the dashboard's Eval row). The run moves to the task home, holds while it waits
`policy.stream.ready_timeout_s` for the program, then follows the newest valid
target at `brain.rate_hz` and records one frame per eval tick whose action is
the target in force. Every target is validated in
[policy/stream_gateway.py](src/dual_flexiv_control/policy/stream_gateway.py)
(shape, finiteness, and age; optional `policy.stream.jump_guard` is off by default) before
[policy/stream.py](src/dual_flexiv_control/policy/stream.py) posts it through
the same executor and arm guardrails as every other policy. The run ends at the
horizon, on stop, when the program reports `done`, disconnects, or sends no
valid target for `policy.stream.silence_timeout_s`; the episode is saved each
time, with the program's name and its accepted/rejected/late target counts in
the episode metadata. All streaming programs record into the task's
`…_eval_stream` dataset.

For online RL consumers, `EvalLoop(..., on_rl_step=callback)` emits one `RLStep`
per exact source policy waypoint. Each step contains per-arm `q`/`dq`, external
joint torque, the policy action, source timestamps, rollout indices, terminal
flags, and a reward fixed to `0.0`. The callback is independent of evaluation
recording and is not called for intermediate 200 Hz interpolation commands:

```python
from dual_flexiv_control.policy import EvalLoop

def consume(step):
    learner_queue.put(step.to_dict())

loop = EvalLoop(..., on_rl_step=consume)
```

Evaluation datasets also contain a float32 `reward` column fixed to zero. Full
sensor telemetry, including `viz.<side>.tau_ext`, remains available in those
recordings for offline consumers.

**Controller coefficients** (motion/contact limits plus a joint-stiffness scale)
default per phase from the schema. The named presets
(`compliant`/`stiff`/`default`/`very_compliant`) are registered in
[configs.py](src/dual_flexiv_control/configs.py) (single source of truth — no YAML
files); swap one per phase with an appended group override, e.g.
`'+control_coeffs@task.eval.coeffs=compliant'`, or tune fields directly
(`task.eval.coeffs.max_joint_vel=2.0`). `runtime.phase` (`collection`|`eval`)
selects which set the arms apply. The arm applies, after `SwitchMode`, only the
limits its mode accepts.

### Teleoperation (FACTR → follower)

The convention boundary is intentionally at the FACTR interface. `factr/raw/<side>`
is the untouched hardware payload; it is retained for diagnostics and datasets as
`observation.factr_raw.<side>`. `factr/<side>` is converted once into the canonical
DFC/Rizon convention and is what the viewer, brain, and
`observation.factr.<side>` use. All affine calibration lives in DFC under
`conf/factr/<group>.yaml` → `leaders.<side>.raw_to_dfc`. The Calibration tab
loads that YAML object and atomically saves it. For managed FACTR processes, the
DFC supervisor injects the leader object at launch. FACTR composes the calibrated
`raw_to_dfc` mapping with the mechanism's `dfc_to_factr` axis signs for model state
and motor torque; no second home-pose offset is calibrated. The DFC-owned
`joint_torque_gain` vector scales FACTR's final command per arm joint from
`0.0` to `2.0`; `1.0` is nominal and a zero entry commands zero torque.
`control_gains.static_friction_comp.gain` is likewise ordered J1 through J7,
but its seven non-negative entries scale the static-friction term independently
for each joint. FACTR still broadcasts a scalar value received from an older
launch contract for backward compatibility.
FACTR's hardware config retains only its gripper direction.

The task row's **Enable leaders** action sends each configured
`task.collection.start_qpos.<side>` in canonical DFC/Rizon coordinates together
with `enabled=true`, enables follower force feedback, and then raises the
gravity/static-friction and master torque ramps. FACTR converts that task vector
to its model axes and ramps null-space regulation on. The configured
`null_space_regulation.torque_gain` weights the J1..J7 posture PD objective
before projection; the bimanual profile uses `[1.2, 1, 1, 1, 1, 1, 1]` so the
base joint is held more strongly without scaling gravity or force feedback.
Collection
repeats the same task target at startup and sends it with `enabled=false` during teardown,
including error and operator-stop paths. The per-leader torque toggles remain
task-agnostic; use the task-row action when null-space torque is required. The
task row's **Disable leaders** action uses the existing three-second master
ramp-down path and explicitly clears the force-feedback and null-space activation
targets so neither term returns on a later master re-enable. The leader's
instantaneous pose is never captured as the null-space reference.

Each leader WebSocket carries two outbound frame types: `reading` (raw encoder
packet) and `telemetry` (live FACTR model/control state). DFC publishes telemetry
as individual `factr/telemetry/<side>/<field>` streams: raw/model position,
model velocity, home error, model offsets/signs, null-space target/gain,
limit/null/gravity/friction/
force-feedback torque, the calculated torque, exact post-limit command, measured
Present Current, current-derived torque estimate, and the gravity/feedback gain
values and targets. The current-derived value is an actuator-model estimate, not
a direct joint torque-sensor measurement.

With `arm.control_enabled=true`, the brain posts the already-converted FACTR pose as
the Rizon qpos setpoint. A hardware-free run:

```bash
dual-flexiv-control runtime.sim=true runtime.duration_s=3 \
    arms.left.control_enabled=true arms.right.control_enabled=true
```

## Run

Hardware-free smoke run — spawns all four processes against simulated sources.
Override anything from the CLI, Hydra-style:

```bash
python scripts/run_system.py runtime.sim=true runtime.duration_s=10
# or: dual-flexiv-control runtime.sim=true runtime.duration_s=10
```

Against two real arms:

```bash
dual-flexiv-control arms.left.serial=Rizon4-XXXXXX arms.right.serial=Rizon4-YYYYYY
```

More overrides:

```bash
dual-flexiv-control control@policy.control=force arms.left.wrench_frame=world \
                  brain.rate_hz=200 arms.right.streams.tau.capacity=8192
dual-flexiv-control factr.host=192.168.1.50 factr.port=8080   # FACTR server location
dual-flexiv-control --cfg job        # print the fully composed config and exit
```

## Dashboard

A dark-mode experiment dashboard using [Viser](https://viser.studio) for live 3D,
[Plotly Dash](https://dash.plotly.com/) for live plots, and
[Rerun](https://rerun.io/) for recorded-episode replay, coupled to a long-lived
**session daemon** (`dfc-session`, `session.py`) that holds the rig
for the dashboard's whole lifespan and runs a three-mode state machine:

* **VIEWING** (default while stopped) — arms connected **read-only**, cameras
  streaming; live status (operation mode, E-stop), proprio plots, and the 3D
  scene all work with **no control of any kind**.
* **COLLECTION** — FACTR teleop + LeRobot recording (the real `CollectionNode`).
* **EVAL** — a real policy rollout recorded as a LeRobot evaluation episode
  (the real `EvalNode`).

The dashboard spawns the daemon on startup and talks to it over JSON lines on
stdin (`start`/`stop`/`shutdown`; stdin EOF = shutdown, so a dead dashboard can
never orphan robot connections) and reads its state from
`<runtime_dir>/session.json`. Per run, the daemon hands each control-enabled arm
that phase's controller coefficients and spawns the consumer; when it exits the
arms `Stop()` and drop back to read-only VIEWING — connections, streams, and
cameras persist across runs, so runs start fast and status is always live.
Supervision: an **arm** node dying is session-fatal; a **camera** node dying is
reported as down and retried automatically. Collection, eval and skill replay
can start with any subset of cameras, including none. Each run records the
views available at launch. For example, if both wrist cameras are offline,
the dataset name ends in `__without_wrist_left__wrist_right` to keep its
schema separate. Recovered cameras rejoin on the next launch. A policy that
uses an unavailable view can still fail when it requests that data.

**Detached session daemon** (opt-in: `DFC_SESSION_DETACHED=1`). The daemon is
then started with `--detached` and reached over a private control socket
(`session_socket.py`: every command gets its own acknowledged reply, and state is
pushed to subscribers) instead of stdin. It outlives the dashboard: a restarted
dashboard adopts the running daemon instead of tearing the rig down and bringing
it up again. Safety moves from "stdin EOF" to an *owner lease*: when no dashboard
has held the session for `--orphan-grace-s` (10 s), the daemon stops any active
run and de-energizes the leaders, keeping the hardware up read-only
(`--on-orphan=shutdown` restores the old behaviour). The daemon is placed in its
own systemd scope when a user systemd manager is available
(`DFC_SESSION_SCOPE=0` opts out), so stopping or restarting the unit the
dashboard runs in does not kill it. `dfc-sessionctl state|watch|<cmd>` talks to
a running daemon from a shell.

The dashboard's top **User** card selects a training host and account and tracks a reusable SSH
connection to either Killarney or Borabora. Killarney includes
`jross02@killarney.alliancecan.ca`, `kutyash@killarney.alliancecan.ca`, and
`qtcc@killarney.alliancecan.ca`; Borabora defaults to `james@borabora` for its
RTX PRO 6000 Blackwell GPUs. Every host/account pair has a separate protected
Unix socket. **Connect** opens a local terminal
for the password/2FA ceremony, then
OpenSSH backgrounds a `ControlMaster`; switching the dropdown swaps the remote
identity used by training and OopsieData exports. **Disconnect** explicitly
closes the selected connection. Override or extend the Killarney accounts with
`DFC_CLUSTER_USER` and `DFC_CLUSTER_USERS`, and override the endpoint with
`DFC_CLUSTER_HOST` or `DFC_CLUSTER_SOCKET`. Socket overrides are automatically
scoped by username; a `{user}` placeholder controls its exact placement. The
workstation's `~/.ssh/id_ed25519_claude` default is used only for `jross02`.
Configure another Killarney account with `DFC_CLUSTER_IDENTITY_<USERNAME>` (for example,
`DFC_CLUSTER_IDENTITY_KUTYASH`) or use `DFC_CLUSTER_IDENTITY` as a global
override. If a configured identity is rejected, the login terminal retries with
normal interactive authentication. Failed authentication remains visible in
the terminal until the operator closes it. Training-host profiles, the Borabora
direct runner, and the complete polling contract are documented in
[docs/training-hosts.md](docs/training-hosts.md).

The **left column** drives experiments — pick a **rig** (`conf/rig`) and a
**task** (`conf/task`), ✏️ open either YAML in VSCode, then launch **Collection**
or **Eval**. Switching the rig restarts the session onto that hardware set (and
re-points the arm-status rows, camera tab, and storage root). The **right area**
is tabbed: **📊 Viewer** embeds a live Viser web viewer (live in every mode,
including VIEWING) topped by the teach-and-repeat bar (pick a taught skill,
**▶ Repeat**, ✏️ rename, 🗑 delete); **📷 Camera** shows a live view of any camera stream
(`cam/<camera>/<view>`, streaming continuously while the session is up);
**💾 Storage** lists demonstration and evaluation episodes with streamed
per-episode archives (Parquet data, camera MP4s, and an episode manifest), replay,
move, and bulk delete. Moving a whole recording to a new task preserves the
original Parquet and video files. Partial moves reindex the selected and remaining
episodes. Appending or combining recordings merges their data and statistics.
Local LeRobot readers load only the episode routing fields from Parquet. The
per-feature statistics stay on disk for operations that need them.
Eval rows retain the policy identity,
rollout status, and a metrics object for success/reward annotations. While Eval
is running, the **Success** and **Failure** buttons below its launch row write the
chosen result to the episode's DFC-native `metrics.success`; opening OopsieData
annotation prefills that outcome without creating a human annotation until the
annotator saves. Teaching is available only for demonstrations. **Policy
Learning** is a separate workspace
with its own dataset selector, a π0/π0.5 base checkpoint, LoRA or full
fine-tuning, a host-specific GPU choice and count, and per-camera masks. Jobs
run through either Slurm or a detached direct-host runner. Persistent
history below the launch form records their state, configuration, artifacts, and
logs across dashboard restarts. Downloads stream finalized files from disk
instead of buffering copies in the dashboard process.
Pulled OpenPI checkpoints can be launched from the Policies shelf as either a
standard **OpenPI** server or **OpenPI RTC**. For full test-time RTC, select the
RTC server version there and the matching `openpi_rtc` policy type in Eval;
inference then runs asynchronously while the current action tail executes, and
the replacement chunk is flow-guided against that committed tail.
Existing systemd-managed learners can be attached with **Register remote policy
training**. DFC then mirrors their logs, parses native progress/loss/checkpoint
events, polls the user service, and routes **Resume** back to that same unit.

The PCsensor USB foot switch (`3553:b001`) toggles the selected Collection task:
one tap starts it while VIEWING, and one tap stops and saves it. A double tap
resets the active run: the first tap stops/saves immediately and the second queues
an exact restart after cleanup. This applies to Collection, Eval, skill replay,
and home-pose capture, preserving their launch parameters. Stop has priority and
also cancels a queued follow-up. The dashboard reads the pedal's dedicated Linux
event node, so its programmable keyboard character cannot collide with normal
typing. Install the repository's narrowly scoped device permission once:

```bash
sudo install -o root -g root -m 0644 deploy/udev/70-dfc-foot-pedal.rules \
  /etc/udev/rules.d/70-dfc-foot-pedal.rules
sudo udevadm control --reload-rules
# Replug the pedal (or trigger its event devices) before starting the dashboard.
```

```bash
pip install -e ".[dashboard]"     # adds NiceGUI + Viser + Plotly Dash + Rerun
dfc-dashboard --rig right_wrist   # serves the page on port 8502 (--port to change)
# 3D: DFC_VISER_PORT (9090); plots: DFC_PLOTLY_PORT (9094)
# replay: DFC_REPLAY_WEB_PORT (9093) + DFC_REPLAY_GRPC_PORT (9880)
# episode-archive downloads: DFC_DOWNLOAD_PORT (default 9092)
```

The live view uses two isolated, read-only stream consumers. Viser polls only
scene inputs and owns the robot scene; Plotly Dash polls plot inputs and owns the
Leader/Follower/Policy tabs. Viser polls newest shared-memory values at **3 Hz**;
Plotly Dash drains every pending shared-memory sample and publishes the complete
batch to the browser at **3 Hz**.
While a configured follower gripper is active, its measured RDK state is published
as `<side>/gripper = [width_m, force_N, is_moving]` and shown as three separate
Follower plots so their units remain readable.
Dash sends incremental trace extensions to the browser instead of retransmitting
full histories. Its live graphs retain a contiguous 1,024-point rolling window,
while disk history receives every drained sample; no time-based sampling is
applied to live batches. The viewers remain non-authoritative: control and
recording run independently at their producer/native rates. Multiple readers
attach to producer-owned rings, so visualization adds no producer backpressure.
The page embeds both URLs and sends only low-rate scene commands such as
calibration targets. Episode replay lazily starts its own Rerun
web viewer on port 9093 and gives each selected episode a fresh, synchronized
recording containing the 3D arms, camera video, measured-state, and commanded-
follower-target (`action`) timelines.

The dashboard uses Rerun only for Storage-tab episode replay.

```
 ┌──────────────┬─[ 📊 Viewer ]──[ 📷 Camera ]─[ 💾 Storage ]─┐
 │  Rig:  [▼]   │  Skill: [▼]  ▶ Repeat  🗑                   │
 │  Task: [▼]   │   ┌────────────┬───────────────┐            │
 │  ✏️ YAML  ✏️  │   │        Viser 3D robot scene             │  Viewer  → skills bar + live 3D scene/plots
 │  ▶ Collection│   ├─────────────────────────────────────────┤  Camera  → live cam/<cam>/<view>
 │  ▶ Eval      │   │ Plotly Dash: Leader | Follower | Policy│  Storage → MP4 ⬇, ▶ replay, 🎓 teach, 🗑 delete
 │  Running ▣   │                                             │
 └──────────────┴─────────────────────────────────────────────┘
```

**Collection** and **Eval** run the real consumers inside the session; the
Viewer tab consumes live proprio/FACTR/policy/RGB-D streams in every mode, and run outcomes
surface as popups (episode saved / crash with log tail). Stop is asynchronous —
the consumer gets `runtime.save_grace_s` to finalize the episode video while the
arms return to VIEWING. The one-shot CLI (`dual-flexiv-control
runtime.phase=collection|eval|skill`) still works standalone, spawning and
tearing down its own hardware nodes; the headless session daemon does too
(`dfc-session rig=<r>`, commands on stdin).

### Teach and repeat (skills)

A **skill** is a taught joint trajectory saved as one JSON file under
`skills/` (`skill.root`). Teach type 1 works **from a recorded episode**: every
episode row in the Storage tab has a **🎓 Teach** button (beside ▶ replay) — one
click extracts the episode's commanded follower joint-target trajectory (the
`<side>.q_d.*` elements of the LeRobot `action` field), retains measured `q` as a
diagnostic reference, and includes the recorded gripper command (no video decode)
and saves it as `<dataset>-ep<index>`. The Viewer tab's bar then
repeats it: **▶ Repeat** launches a `skill` run through the session daemon — the
arm gets the `skill.coeffs` controller coefficients, MoveJ-bootstraps to the
skill's start pose, and retraces the trajectory as `qpos` setpoints at the
taught fps through the normal control channel (deadman, L-inf safety gate,
dropout watchdog, and E-stop all apply; purple ghost = the skill's end pose).
flexivrdk 1.8 has no native record-and-replay API (plans are authored in Flexiv
Elements), so replaying through the existing control path — with all of its
guardrails — is deliberate. Also usable headless:
`dual-flexiv-control runtime.phase=skill skill.name=<name>`.

A task can designate one taught trajectory as its reusable physical-scene reset:

```yaml
reset_skill: replug-reset
```

Selecting that task adds **Reset task** to the Eval controls and **Reset +
Collect** to the Task row; the actions become available when the named skill
exists under `skill.root`. Reset + Collect runs the guarded reset skill first,
waits for it and the arm control sessions to finish cleanly, then starts
Collection automatically. Stopping or failing the reset cancels Collection.
The setting belongs to the task, not either individual phase.
The explicit task-to-skill link permits the reset demonstration to come from a
separate reset-only task while ordinary skill replays retain their source-task
provenance check.

## Use the brain API directly

```python
from dual_flexiv_control.streams import StreamRegistry, StreamReader

reg = StreamRegistry(runtime_dir, run_id)
reader = StreamReader.attach(reg.get("right/tau"))
window = reader.last(50)        # (n<=50, 7) oldest -> newest, with .t_ns and .seq
latest = reader.latest().newest # (7,) most recent torque vector
```

## Tests

```bash
pytest                # ring-buffer correctness, stream stack, cross-process flow
pytest -m "not slow"  # skip the full-system spawn test
```

## Layout

```
src/dual_flexiv_control/
  streams/      ring.py (shm SPMC ring) · stream.py · registry.py · spec.py
  interfaces/
    flexiv/     source.py (real flexivrdk + sim) · states.py (mapping) · interface.py
    zed/        source.py (real pyzed + sim) · interface.py (ZedInterface)
    factr/      backend.py (black-box skeleton) · interface.py
  brain/        brain.py (Brain + BrainNode)
  visualization/ backend-neutral typed viewer schema + robot geometry/FK
  viser/        3 Hz scene consumer + live 3D scene
  plotly_dash/  3 Hz full-stream batching + incremental Plotly Dash application
  dashboard/    NiceGUI page + session facade + viewer embedding:
                launch.py · page.py · logic.py · bus.py · session.py · runner.py ·
                tasks.py · replay.py
  process.py    RateLimiter · ProcessNode · StreamProducerNode · run_node
  configs.py    structured config schema (StreamCfg, ArmCfg, CameraCfg, ControlCfg, …)
  conf/         Hydra YAML tree (rig/task/recording/runtime/brain/factr/arm/camera/control)
  proprio.py    Side · canonical signals · config→StreamSpec builder
  cameras.py    canonical camera views · config→StreamSpec builder · reshape_frame
  system.py     Hydra @main orchestrator / console entry point (one-shot runs)
  session.py    session daemon (dfc-session): persistent hardware + the
                VIEWING ↔ COLLECTION ↔ EVAL state machine the dashboard drives
```

## Status / TODO

* FACTR streams raw **joint positions** and live telemetry as typed JSON frames on one
  persistent WebSocket per leader, and accepts `force_feedback` frames back on
  the same socket. Calibration is DFC-owned and not part of the wire protocol.
* **Control is implemented** over the control channel (`control/`). `qpos` FACTR
  teleop is verified end-to-end in sim; `delta_qpos`/`end_effector`/`eef_vel`/`force` send
  paths are wired and verified against the flexivrdk 1.8 docs but **not yet
  hardware-tested**. The brain's `process()` runs FACTR→follower teleop by default;
  override it to post policy setpoints (`pack_streamed` + `Brain.command`).
* Both leaders have independent DFC-owned calibration; do not assume symmetry.
