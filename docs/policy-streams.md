# Depth the rig makes, and streams a policy asks for

Three kinds of stream exist.

- **The rig's own streams** always run: arm proprioception, every camera view,
  the FACTR leaders. The persistent hardware nodes produce them whether or not
  anything is running.
- **The rig's depth** (`cam/<camera>/depth`): how each camera's metric depth is
  made is said once, in the rig config under `depth.<camera>`. A policy or
  skill only names the cameras whose depth it reads. See below.
- **Policy streams** run only while a run of the policy that asked for them is
  active. The session daemon starts their producers with the run and stops them
  when it ends. Idle viewing, collection and skill replay never start them, and
  a policy that asks for none gets none.

The code is in `dual_flexiv_control/policy_streams.py`; the one kind so far,
stereo-model depth, is produced by `interfaces/stereo_depth.py`.

## The rig's depth

```yaml
depth:                       # conf/rig/<rig>.yaml, keyed by camera
  static:
    left: left               # the rectified pair to match
    right: right
    model: foundationstereo_fast
    url: http://127.0.0.1:28093
    rate_hz: 2.0             # when nothing asks for more
    calibration_file: calibrations/static_stereo.json  # focal length + baseline
    during_runs: true        # keep it through every run
    min_depth_m: 0.15        # outside this range: NaN
    max_depth_m: 3.0
  wrist_right:
    left: ir_left
    right: ir_right          # no calibration_file: the camera's own cam/<camera>/stereo
    model: foundationstereo_fast
    url: http://127.0.0.1:28093
    rate_hz: 2.0
```

The session daemon runs one producer per camera: all of them while idle; during
a run the `during_runs` ones and those the run reads, at the rate it asks for (a
running producer is kept and its rate changed in place, never started twice).
The static camera's `calibration_file` is also the scene the workspace gate and
the viewer's static cloud are built from, and its depth is what
`robot.scene_depth()` reads. A run that reads depth the rig cannot make (no
entry, no calibration, no server) is refused at start.

A policy reads it through `policy.depth` (`{camera: rate_hz}`, 0 for the rig's
rate). A skill lists `<camera>/depth` among its `cameras` in `LAUNCH`, with an
optional `rate_hz`, and reads it as `robot.stream("<camera>_depth")`; the
control service fills `policy.depth` from that list.

`session.json` lists the depth being made now as `depth_streams`.

## Table clearance

The host checks streamed joint targets and the motion between them.
`policy.stream.workspace_clearance_m` sets the base clearance (5 mm).
`policy.stream.workspace_fingertip_table_clearance_m` sets a separate
minimum (2 mm) for the two GN01 fingertips on each arm against the
calibrated table. Finger mounts, the rest of the gripper and all other
body pairs retain their usual margins. The episode's `workspace_coverage`
records both settings. The calibrated skill planner keeps its own 5 mm
minimum for the table.

## Asking for a policy stream

A policy can also start its own producers, under `streams` in its config
(`conf/policy/<name>.yaml`). Prefer the rig's depth above: a request here
repeats how depth is made, and a recalibration leaves its numbers stale.

```yaml
streams:
  static_depth:              # the name the policy reads it under
    kind: stereo_depth
    camera: static           # a camera of the rig
    left: left               # the rectified pair to match
    right: right
    model: foundationstereo_fast
    url: http://127.0.0.1:28093
    rate_hz: 10.0
    focal_length_px: 989.6666870117188
    baseline_m: 0.120038
```

| Field | Meaning |
| --- | --- |
| `camera`, `left`, `right` | The camera and the two of its views that form the pair. |
| `view` | Published as `cam/<camera>/<view>`. Default `depth_fs`, which the live viewer draws. |
| `model` | `foundationstereo_fast` or `foundationstereo`. |
| `url` | That model's `dfc-tool-server` (see `perception-servers.md`). Required outside sim. |
| `rate_hz` | Upper bound on depth frames per second. Never faster than the camera. |
| `focal_length_px`, `baseline_m` | The pair's calibration at the published size. Leave both out to use the camera's own. |

The start is refused, before any arm is touched, when the rig cannot serve a
request: an unknown camera, a view the camera does not publish, an empty `url`,
or no calibration.

## What is published

`cam/<camera>/depth_fs`: float32 `(H, W)`, metres, aligned to the left view,
NaN where the model matched nothing. Each frame carries the timestamp of the
camera frame it was computed from, so its age is the age of the scene, model
time included.

A model server that is down does not end the run. The stream stops advancing
and a reader that insists on a fresh frame sees it is stale. A producer that
dies is reported in `session.json` (`policy_streams_down`) and the run goes on.

`session.json` lists the active run's policy streams as `policy_streams`.

## Reading one

- A code program: `robot.stream("static_depth")` returns the newest frame, and
  raises if it is older than `max_age_s` (default 1 s). `robot.stream_age(name)`
  returns its age, or None before the first frame, for waiting without raising.
  `robot.streams` lists the names. These read the live stream at the moment of
  the call, unlike `robot.camera()`, which returns the chunk's observation.
- An external streaming policy: by registry name, like any other stream
  (`streams.image("cam/static/depth_fs")` in `dfc_policy_client`).
- The live viewer draws the rig's depth as the camera's point cloud while it
  exists: the static one in the scene, a wrist one on its arm (aligned to the
  pair's left view, `ir_left`).

## Cameras and their pairs

- **ZED** (`left`/`right`): set `focal_length_px` and `baseline_m` in the
  request. The ZED producer does not publish its calibration.
- **RealSense** (`ir_left`/`ir_right`): the two infrared imagers, rectified by
  the camera. Add them to the camera's `views` in the rig; the camera then also
  publishes `cam/<camera>/stereo` (`[focal_length_px, baseline_m]` from its
  SDK), which a request without calibration uses. The colour view has no stereo
  partner, so this depth is aligned to `ir_left`, not to the colour image. The
  projector stays on for the camera's own depth view, so its dot pattern is in
  the infrared images.

The infrared pair is a rig stream: it is published all the time, like every
camera view, and is never recorded. `rig=right_wrist` has it on the wrist
camera.

## Wooden Jenga

`policy=wooden_jenga task=wooden_jenga` asks for `static_depth` and
`wrist_depth`, both Fast-FoundationStereo. It is a streaming policy: its
program runs outside the control service and reads the streams with
`robot.stream()`. See [wooden-jenga.md](wooden-jenga.md).

## Not checked on hardware

Everything above is tested in sim and with stand-in cameras. Not yet run on the
rig: the RealSense infrared streams and their calibration read-out, the fast
stereo model on infrared images with the projector pattern, and two depth
streams sharing one model server alongside a program's own calls.

## Adding another kind

A kind is a `StreamProducerNode` built from a `PolicyStreamCfg`. Add the kind to
`PolicyStreamCfg`'s check, validate it in `validate_policy_streams`, and build
its node in `build_policy_stream_nodes`. The daemon, the reader and the state
file need no change.
