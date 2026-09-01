# dual-flexiv-control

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
| `<side>/q`        | 7   | `q` (link-side joint positions)        |
| `<side>/dq`       | 7   | `dq` (link-side joint velocities)      |
| `<side>/tau`      | 7   | `tau` (measured joint torques)         |
| `<side>/tau_ext`  | 7   | `tau_ext` (estimated external joint torques) |
| `<side>/tau_interact` | 7 | `tau_interact` (interaction joint torques) |
| `<side>/wrench`   | 6   | `ext_wrench_in_tcp` (TCP frame) — or `ext_wrench_in_world` (world) via `--wrench-frame` |
| `<side>/eef`      | 7   | `tcp_pose` `[x,y,z,qw,qx,qy,qz]`       |
| `<side>/eef_vel`  | 6   | `tcp_vel` `[v(3), ω(3)]`               |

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
native/flexiv_rt_controller/build.sh          # build the RDK 1.8 qpos sidecar
```

The native build links against the installed `flexivrdk==1.8.0` extension, whose
C++ image exports the RT methods omitted by its Python bindings. It needs the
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
    qpos.yaml  qvel.yaml  end_effector.yaml  eef_vel.yaml  force.yaml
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

Cameras compose just like arms: `camera@cameras.<name>: <template>` places a
template at `cameras.<name>`, with per-camera `serial`/`placement` set in the rig
file. Override resolution/fps/views from the CLI, e.g.
`cameras.static.resolution=HD1080 cameras.static.width=1920 cameras.static.height=1080`
or `'+cameras.static.views=[left,right,depth]' cameras.static.depth_mode=NEURAL`.
Camera streams are produced unconditionally but are **not** in the brain's default
subscription (proprio only); subscribe to them explicitly, e.g.
`'brain.subscribe=[left/q, cam/static/left]'`.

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
setpoints over IPC at its own rate. Real hardware `qpos` uses the native sidecar;
simulation, `arm.rt_streaming=false`, and other control kinds use the Python path:

| Controller | RDK mode | send fn | streamed (per-tick) |
|---|---|---|---|
| `qpos` | `RT_JOINT_POSITION` | `StreamJointPosition` at 1 kHz | `q_d`, `dq_d` |
| `qpos_impedance` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` |
| `qpos_overdamped` | `NRT_JOINT_IMPEDANCE` | `SendJointPosition` | `q_d`, `dq_d` (overdamped) |
| `qvel` | `NRT_JOINT_POSITION` | `SendJointPosition` | `dq_d` (arm integrates `q_d`) |
| `end_effector` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `pose_d`, `twist_d` |
| `eef_vel` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `twist_d` (arm integrates `pose_d`) |
| `force` | `NRT_CARTESIAN_MOTION_FORCE` | `SendCartesianMotionForce` | `wrench_d`, `pose_d` |

Each policy imports its action/controller semantics under `policy.control`, and
each arm in the selected rig uses that controller for the run. Tasks contain the
instruction, observation schema, dataset identity, and phase counts only. Collection
still records its complete configured frame and teleop action regardless of the
selected policy controller. ``qpos_impedance`` is the neutral absolute-joint preset;
plain ``qpos`` leaves stiffness to Flexiv's SDK, while ``qpos_overdamped`` and
Cartesian controllers carry their own impedance blocks.

**Policy boundary.** DFC owns the canonical observation and action vectors.
`layout.py` derives state/action names, dimensions, and per-arm slices from the
selected rig and controller; collection and evaluation both reuse it. An
endpoint adapter only implements an endpoint family's protocol. For OpenPI this
means request key placement, image nesting/layout,
prompt placement, and response parsing. Any checkpoint-specific embodiment
projection is declared in its policy YAML as named `source` → `target` index
copies, constants, and measured-state holds. See
`conf/policy/pi05_aloha.yaml`: the omitted Flexiv joints, ALOHA gripper slots,
camera mapping, and the complete 14-D → 16-D return mapping are readable there;
there is no ALOHA-specific Python adapter.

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
`joint_torque_gain` vector scales FACTR's final
command per arm joint from `0.0` to `1.0`; a zero entry commands zero torque.
`control_gains.static_friction_comp.gain` is likewise ordered J1 through J7,
but its seven non-negative entries scale the static-friction term independently
for each joint. FACTR still broadcasts a scalar value received from an older
launch contract for backward compatibility.
FACTR's hardware config retains only its gripper direction.

Null-space regulation is collection-scoped. Energizing a leader from the
dashboard leaves its null-space gain target at zero. When collection starts, DFC
sends each configured `task.collection.start_qpos.<side>` in canonical DFC/Rizon
coordinates together with `enabled=true`; FACTR converts that task vector to its
model axes and ramps the term on. Collection sends the same target with
`enabled=false` during teardown, including error and operator-stop paths. The
leader's instantaneous pose is never captured as the null-space reference.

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
not — it reads as down (launches are gated until every rig camera streams) and
is respawned periodically, so a replugged/recovered camera rejoins on its own.

The dashboard's top **User** card selects and tracks a reusable SSH connection
to the training cluster. It includes `jross02@killarney.alliancecan.ca` and
`kutyash@killarney.alliancecan.ca`, and `qtcc@killarney.alliancecan.ca`; each
account has a separate protected Unix socket. **Connect** opens a local terminal
for the password/2FA ceremony, then
OpenSSH backgrounds a `ControlMaster`; switching the dropdown swaps the cluster
identity used by training and OopsieData exports. **Disconnect** explicitly
closes the selected user's connection. Override or extend the accounts with
`DFC_CLUSTER_USER` and `DFC_CLUSTER_USERS`, and override the endpoint with
`DFC_CLUSTER_HOST` or `DFC_CLUSTER_SOCKET`. Socket overrides are automatically
scoped by username; a `{user}` placeholder controls its exact placement. The
workstation's `~/.ssh/id_ed25519_claude` default is used only for `jross02`.
Configure another account with `DFC_CLUSTER_IDENTITY_<USERNAME>` (for example,
`DFC_CLUSTER_IDENTITY_KUTYASH`) or use `DFC_CLUSTER_IDENTITY` as a global
override. If a configured identity is rejected, the login terminal retries with
normal interactive authentication. Failed authentication remains visible in
the terminal until the operator closes it.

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
and (bulk) delete. Eval rows retain the policy identity,
rollout status, and a metrics object for success/reward annotations; teaching is
available only for demonstrations. **Policy Learning** is a separate workspace
with its own dataset selector, a π0/π0.5 base checkpoint, LoRA or full
fine-tuning, an L40S/H100 GPU choice and count, and per-camera masks. Jobs run
with a configurable Slurm walltime, detached from the dashboard. Persistent
history below the launch form records their state, configuration, artifacts, and
logs across dashboard restarts. Downloads stream finalized files from disk
instead of buffering copies in the dashboard process.

```bash
pip install -e ".[dashboard]"     # adds Viser + Plotly Dash + Rerun + Streamlit
dfc-dashboard                      # streamlit run; open the URL it prints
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
Streamlit embeds both URLs and sends only low-rate scene commands such as
calibration targets. Episode replay lazily starts its own Rerun
web viewer on port 9093 and gives each selected episode a fresh, synchronized
recording containing the 3D arms, camera video, state, and action timelines.

The former Rerun *live-stream* implementation is retained but detached and
deprecated. Launch `dfc-rerun` explicitly if that compatibility view is needed;
the normal dashboard uses Rerun only for Storage-tab episode replay.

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
click extracts the episode's *measured* joint trajectory (plus the recorded
gripper channel) straight from the dataset's proprio columns (no video decode)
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
  rerun/        deprecated detached live-stream compatibility service
  dashboard/    Streamlit controls + session facade + viewer embedding:
                app.py · replay.py · tasks.py · runner.py · session.py · launch.py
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
  teleop is verified end-to-end in sim; `qvel`/`end_effector`/`eef_vel`/`force` send
  paths are wired and verified against the flexivrdk 1.8 docs but **not yet
  hardware-tested**. The brain's `process()` runs FACTR→follower teleop by default;
  override it to post policy setpoints (`pack_streamed` + `Brain.command`).
* Both leaders have independent DFC-owned calibration; do not assume symmetry.
