# Streams a policy asks for

Two kinds of stream exist.

- **The rig's own streams** always run: arm proprioception, every camera view,
  the FACTR leaders. The persistent hardware nodes produce them whether or not
  anything is running.
- **Policy streams** run only while a run of the policy that asked for them is
  active. The session daemon starts their producers with the run and stops them
  when it ends. Idle viewing, collection and skill replay never start them, and
  a policy that asks for none gets none.

The code is in `dual_flexiv_control/policy_streams.py`; the one kind so far,
stereo-model depth, is produced by `interfaces/stereo_depth.py`.

## Asking for one

A policy lists them under `streams` in its config (`conf/policy/<name>.yaml`):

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
- The live viewer draws `depth_fs` as the camera's point cloud while it exists,
  in place of the camera's own depth view. Only cameras with a `left` colour
  view are drawn, so the wrist RealSense's infrared-aligned depth is not.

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
