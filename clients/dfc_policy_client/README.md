# dfc-policy-client

Write a policy for dual-flexiv-control as an ordinary Python program. The
program runs as its own process on the rig machine, reads the robot's live
streams directly from shared memory, and streams absolute joint-position
targets to the control service.

It does not import the control service, and the control service does not import
it. The two share only a ring-buffer layout (versioned) and a small socket
protocol (versioned).

The control-service side is the `stream` policy kind
(`src/dual_flexiv_control/policy/stream.py`, `stream_gateway.py`).

## Install

```bash
pip install -e clients/dfc_policy_client      # numpy, websockets, msgpack
```

Any Python >= 3.10 environment works; it does not have to be the control
service's environment.

## Look at the streams

```bash
dfc-streams ~/dual-flexiv-control/runtime            # every stream: shape, rate, age
dfc-streams ~/dual-flexiv-control/runtime right/q    # print one stream live
```

This is read-only and needs only a running session (the dashboard up); no
policy run is required.

```python
from dfc_policy_client import Streams

with Streams.open("~/dual-flexiv-control/runtime") as streams:
    q = streams.value("right/q", max_age_s=0.5)       # (7,) rad, or None if stale
    history = streams.last("right/tau_ext", 200)      # .data (200, 7), .t_ns, .seq
    frame = streams.image("cam/static/left")          # (H, W, 3) uint8 RGB
```

## Write a policy

```python
from dfc_policy_client import PolicyClient

client = PolicyClient("~/dual-flexiv-control/runtime", name="hold_home")
for episode in client.episodes():            # blocks until an eval run starts
    rate = episode.rate()                    # the rate the service consumes targets at
    while episode.active:
        episode.command(q={side: episode.home(side) for side in episode.sides})
        rate.sleep()
```

Start the program whenever you like and leave it running. It connects when an
eval run with the `stream` policy starts, drives that run, and goes back to
waiting when the run ends. See `examples/`.

Then start the eval: pick **stream** as the policy type in the dashboard's Eval
row, or

```bash
dual-flexiv-control runtime.phase=eval policy=stream
```

The run first moves the arm to the task's home pose (as every eval does), then
holds it there while it waits for the program — 60 s by default
(`policy.stream.ready_timeout_s`), after which the run fails with a message
saying no program connected.

Inside a run:

| Call | What it does |
|---|---|
| `episode.q(side)` | Newest measured joint positions. Raises `StaleDataError` if older than 0.5 s. |
| `episode.latest(name)`, `episode.last(name, k)` | Any stream, with timestamps. |
| `episode.image(name)` | Newest camera frame in its real shape. |
| `episode.command(q={side: [...]}, gripper={side: 0..1})` | Send one absolute joint target per arm. Returns `False` once the run is over. |
| `episode.home(side)` | The task's home joint configuration. |
| `episode.task_name`, `episode.task`, `episode.info["policy"]` | The task's config name (`task=<name>`; empty from an older service), its dataset repo id, and the eval's policy. |
| `episode.done(success=True)` | Finish the episode; the service ends the run and saves it. |
| `episode.done(error="...")` | Finish because the program failed (it raised, or refused to go on). The service reports the run as failed with that reason, not as a normal finish. |
| `episode.active`, `episode.end_reason` | Whether the run is live, and why it ended. |
| `episode.rejected`, `episode.late`, `episode.status` | Targets the service refused or received too late, and its last reason. |

## What the program can and cannot do

- **Targets are joint positions only**, absolute, in radians. Arms left out of a
  `command` hold their last target.
- **Latest wins.** The service follows the newest fresh target at its command
  rate (`episode.command_rate_hz`). Sending more slowly holds each target
  longer; the service does not interpolate between them, so send smooth targets.
- **The service validates every target** and refuses, without actuating, any
  that is malformed or further from the previous target than the velocity cap
  allows. Rejections are counted in `episode.rejected` and logged with a reason.
- **A target older than `episode.max_age_ms`** by the time the service looks at
  it is dropped and counted in `episode.late`. A few at the start of a run are
  normal (the recorder's video encoders start up then); a steady stream of them
  means the program or the machine is not keeping up.
- **If the program exits, crashes or disconnects** the run ends and the episode
  recorded so far is saved. Leaving the `for episode` body does the same. If it
  stays connected but sends no valid target for 2 s
  (`policy.stream.silence_timeout_s`) the arm holds its last target and the run
  then ends the same way.
- **The gripper is left alone until you command it.** Omitting `gripper` never
  opens or closes a hand. Once commanded, the task's gripper threshold applies
  (by default a value above 0.65 closes, anything else opens).
- **Reads cannot disturb the robot.** Streams are mapped read-only. A reader
  that falls behind gets fewer samples (`Samples.overrun`), never torn ones.
- **Timestamps are `CLOCK_MONOTONIC` nanoseconds** on the rig machine, which is
  why the program must run on that machine: `Samples.age_s()` and the service's
  freshness check both rely on the shared clock.

## Compatibility

`dfc_policy_client.RING_VERSION` and `PROTOCOL_VERSION` name the ring layout and
socket protocol this package understands. A mismatch is an immediate, explicit
error (`RingFormatError`, `ProtocolError`) telling you to update the package; it
never degrades into misread data. The protocol is specified in
`src/dfc_policy_client/protocol.py`.

## Tests

```bash
cd clients/dfc_policy_client && python -m pytest
```

These run without the control service. The control service's own suite
(`tests/test_policy_client.py`) checks this package against the real producer
code and a live simulated session.

## Agent sessions

Use [Session.attach](../../docs/agentic-policies.md#attach-a-decision-agent) to choose the first skill, replace it or resume at a checkpoint. The operator controls Run and Stop. Disconnecting from a continuous rollout leaves the host sender active.
