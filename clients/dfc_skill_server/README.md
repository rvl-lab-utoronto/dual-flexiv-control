# dfc-skill-server

Each dashboard **Run** creates one continuous rollout. It begins holding the
measured joint pose with no skill active. The operator owns Run and Stop. The
[attached agent](../../docs/agentic-policies.md#attach-a-decision-agent) chooses
which compatible skill to run, replace or resume. The host keeps sending
the latest joint targets, grip and controller settings throughout decisions and
worker changes. Idle commands clear arm wrenches. Every command passes the
control service's freshness, jump and workspace gates.

## Controller changes during a skill

The [Flexiv reference](../../docs/agentic-policies.md#flexiv-reference) is
available through `docs`. Each RDK-backed Python topic includes the official
signatures and full native documentation under `rdk.entries`. Try
`docs(topic="robot.switch_controller")` or `docs(topic="rdk.Robot.SwitchMode")`.

Each driven arm starts in joint impedance. On a service advertising
`dynamic_control=1`, a generator can change one arm's mode or gains on its next
yielded row. The other arm keeps its own controller. For example, this generator
requests a short WORLD Z force on the left and tunes the right arm independently.

```python
def run(robot):
    robot.set_control_coefficients("right", stiffness_scale=0.5)
    robot.switch_controller("left", "cartesian_force", damping_ratio=0.7)
    yield from robot.hold(robot.dt)
    robot.set_wrench("left", [0, 0, 2, 0, 0, 0])
    yield from robot.hold(0.1)
    robot.set_wrench("left", [0] * 6)
    yield from robot.hold(robot.dt)
    robot.switch_controller("left", "joint_impedance")
    yield from robot.hold(robot.dt)
```

* `robot.controllers` gives a copy of the requested profiles. Arms without an
  explicit profile use the initial joint settings. Call `switch_controller`
  to choose a fresh profile or `set_control_coefficients` to update its gains.
* Joint `stiffness_scale` takes one or seven multipliers in (0, 1] relative to
  startup stiffness. Cartesian `stiffness` takes six positive values up to
  2000 N/m on each linear axis and 200 Nm/rad on each angular axis.
  `damping_ratio` takes a scalar or one value per joint or axis in [0.3, 0.8].
* `cartesian_force` accepts six boolean `axes` flags for WORLD X, Y, Z and
  rotations. Enable one or more translations and keep the last three false.
  Z alone is the default. The force vector must be on selected axes with norm
  at most 10 N and zero torque. The remaining axes hold the measured entry pose.
* The host drains prior ordered motion and sends a zero-wrench transition.
  It waits for the controller to acknowledge the settings before resuming the
  generator or sending a requested nonzero wrench. A change with a simultaneous
  nonzero wrench adds an extra row. A timeout ends the run. Wrench changes alone
  can stream with each generated row. Yield active rows for the entire contact.
* **A hardware mode switch stops the switching arm.** The agent can request a
  change during motion. Entry into force mode calls `Stop()` and waits for rest.
  Returning to joint impedance releases the force command and `SwitchMode()`
  stops any remaining motion before changing modes. An interrupted move may
  end short of its target. Check `robot.q(side)` after the change. The other
  arm keeps its controller. Both commanded wrenches clear during the wait.
  Changing gains in the current mode skips the stop.
* During contact and the first row back in joint mode the joint companion stays
  at its prior target. Resume joint motion from `robot.target(side)`. Handoffs
  and idle refreshes preserve gains and clear force. Explicitly request contact
  again after a handoff. `robot.set_grip_force` controls the gripper separately.

The offline preflight checks profile values. The joint-motion physics preview
does not model the response to controller changes. Rebuild the isolated skill
worker image when deploying the new API.

## Collision lookahead

For continuous skills commanding the whole rig, the control service checks
upcoming targets in a separate thread. It checks every joint position and
the motion from its exact predecessor. The command loop posts the checked
rows in sequence at the skill rate. If the next check is still running, the
arm holds the previous command. The loop never skips ahead to catch up.

`policy.stream.collision_lookahead_steps` defaults to 3 outstanding commands,
including the next one to post. At 100 Hz this allows two more rows of
preview. A generator can read sensors before those earlier rows have
reached the controller. Use 1 for skills that need every previous command
posted before the next observation. Acknowledgement confirms a command was
posted to the controller. Measured telemetry tells you where the arm is.

The control service limits the window to fit the target freshness budget.
The 50 ms default target age includes queue and validation time. If the head
expires or the workspace gate refuses a proposed target or segment, the gateway
discards all unposted rows. The sender holds the last posted joints, grip and
grip force, with zero arm wrench. The active skill and its remaining sequence
are interrupted. The same agent receives the reason, held command and fresh
observations and can choose another skill in the same recording.

An unsafe initial or measured pose, a failed collision check due to unavailable
geometry, invalid command order, stale telemetry, lost connection or two seconds
without a fresh command still ends the run. Stop also abandons queued motion.

Episode metadata under `policy.server.stream.lookahead` records the window
capacity, scheduled period, peak checked queue depth, longest check time,
expired windows, workspace rejections and discarded rows. Older peers and profiles that omit an
arm retain the existing streaming behavior.

## What it runs

The catalogue uses committed skills. With `--agent-image` or `DFC_AGENT_IMAGE`,
an attached client can also [design, inspect, check and choose skills](../../docs/agentic-policies.md#persistent-opus-sessions)
within the active rollout. The server saves named generators and sequences
by profile in `runtime/agent/designs/designs.sqlite3`, separate from the Git
library. Each generated step gets a fresh check and runs in an isolated worker.

With a project-capable image, design agents can save and run
[simulation projects](../../docs/simulation-projects.md) on any profile.
A separate operator-started coding worker handles optional two-way development requests.

The calibrated Jenga profiles also offer [`simulate`](../../docs/real2sim.md#agent-tool)
when supported by the pinned agent image. It sends the disposable worker a
frozen scene and the selected program. It never grants execution permission,
changes the currently held command or clears a failed check.

To start a library from scratch, commit `skills/profiles.json` in a fresh skill
repository and point `DFC_SKILLS_DIR` at its `skills` directory. This JSON file
maps task names to the same resource declarations used in `LAUNCH`. Use operator
or literal arguments for the task. The server sends them as `task_arguments`
and loads calibration separately. The dashboard lists these profiles under Run.
They have no executable code and never appear as a skill choice.
For a local profile, set `task` to its DFC task name and omit `summary`.
Agent Manager reads the profile summary from the task's `language_instruction`.

With an agent image and no Python modules, the first run can start with zero
skills. Designs persist across runs and restarts for the same rig, profile,
task, arms and cameras. Switching Git repositories alone preserves those
designs. For a one-time reset, archive the design database while the server
is stopped. The next run creates a new database automatically.

A library file declares launchable skills in a `LAUNCH` dict.

```python
LAUNCH = {
    "wooden_jenga_sweep": {
        "summary": "One visit per block: poke, keep the loosest, take it out",
        "task": "wooden_jenga_sweep",          # home pose and dataset
        "sides": ["right"],
        "parameters_file": "wooden_jenga_right",  # runtime/calibrations/<name>.parameters.json
        "cameras": ["static/left", "static/right", "static/depth", "wrist_right/depth"],
        "rate_hz": {"static/depth": 10.0, "wrist_right/depth": 10.0},
        "arguments": {
            "calibration": {"from": "parameters", "key": "*"},
            "push_m": {"type": "float", "default": 0.03, "min": 0.005, "max": 0.05, "unit": "m"},
        },
    },
}
```

`cameras` is the one place a skill says what it looks through, as
`<camera>/<view>`. An image view is in every observation
(`robot.camera("static_left")`). `<camera>/depth` is the rig's depth of that
camera (`robot.stream("static_depth")`): how it is made (pair, model, server,
calibration) is the rig config's `depth.<camera>`, never the skill's, and the
control service starts or keeps that producer for the run at `rate_hz` when
given. The catalogue refuses a skill whose code (its own and every library
function it calls) passes a literal name to `robot.camera`, `robot.stream` or
`robot.stream_age` that its `cameras` do not cover. `wrist_depth`, the name
skills read before, still stands for `wrist_right/depth`.

Files are read from the repository's HEAD commit with `git show`, never from the
working tree: uncommitted edits are reported (`dirty`) and not run. The server
checks HEAD every 2 s, so a new commit shows up in the dashboard without a restart.
Each run records the commit it ran at.

## Run it

It is the boot-enabled user service `dfc-skill-server`
(`~/.config/systemd/user/dfc-skill-server.service`) on 127.0.0.1:28100, log
`runtime/skill_server/server.log`:

```bash
clients/dfc_skill_server/serve.sh status
```

```bash
clients/dfc_skill_server/serve.sh start
```

Choose **skills** or the matching **auto** endpoint and a rollout profile.
The profile determines the task, arms, sensors, calibration and argument form.
It does not select the first skill. The [agent socket](../../docs/agentic-policies.md)
defaults to `runtime/agent/agent.sock` in a private directory. Clients can
attach after Run, including when another agent disconnects. The evaluation
process can [attach a configured agent](../../docs/agentic-policies.md#automatic-attachment)
once the initial hold is streaming. Its connection is bound to the accepted
`launch_id`. A manually connected agent takes precedence.

## Protocol (port 28100)

Websocket, msgpack, the same framing as the openpi servers:

1. The server sends a metadata frame first: `serving_backend: "dfc-skill-server"`,
   `protocol: 1`, `library {repo, commit, short, dirty, branch, error}`,
   `catalog_digest`, `skills`, `busy`. The `skills` policy profile matches it
   automatically (`server_match` in `conf/policy/skills.yaml`).
2. `check {skill, arguments}` → `resolved {skill, arguments, commit, needs}` or
   `refused {reason}`. The daemon sends this when a run starts. `needs` carries the
   task, sides, cameras and perception streams.
3. The checked `skill` field names a profile. The daemon sends `hello` with
   that profile, `agent_mode="continuous"`, arguments and commit. A changed
   mode, profile or commit prevents handover.
4. `start` supplies the validated origin. The server sends `target` and
   `progress` until the controller sends `end`. A skill's return, exception or
   handoff leaves the sender active. A terminal server error is reported in
   `done.error`. Only the operator can choose to end a continuous rollout.
   Controller faults and watchdogs can still terminate the run.

For an ordered stream the controller offers `ordered_targets=true` in
`hello`, the server supplies `ordered_rate_hz` in `accept`, and `start`
confirms `lookahead_steps`. Each `target.order` is a pair of epoch and
one-based ticket. Each `status.order` acknowledges the last posted ticket
inclusively. Expiry and workspace refusals increment the epoch, invalidating
all outstanding tickets. The next command uses the new epoch and the first ticket
after the last posted one. Handovers wait for all pending motion to be posted.
The cumulative `status.workspace_rejections` counts recoverable refusals within
`status.rejected`. The sender consumes each refusal once and reports
`status.last_reject` to the agent. Any other rejection remains terminal.

Both the Python inspection workspace and executing skills expose the
[shared read-only robot API](../../docs/agentic-policies.md#shared-robot-readings-and-flexiv-models).
Use `robot.sensors.last("right/ft_sensor_raw", 50)` to read sensor history
and `robot.model.evaluate("right", fields=("g", "M"))` for RDK predictions.
Use `robot.model.studio.evaluate("right", q=q, fields=("g", "M"))` for
[virtual Rizon predictions](../../docs/real2sim.md#elements-studio) with the arms off.
A frozen rollout check uses the same calls on captured data. The host
selects the arms and owns all device connections.

The dashboard's **Agent Manager** button opens a view of this server.
**Edit task prompt** saves the instruction in the dashboard's local task YAML
for future runs and recordings when the server shares its runtime.
The HTTP GET endpoints share the policy port.

- `/` and `/status` return the server state. `/inspection` adds agent identity
  and decision history for the active and most recent launches. With an agent
  image it also lists `saved_skills` by profile. Camera images are omitted.
  Large events are marked `truncated` and their context is omitted.
- `/catalog` lists the launchable skills, helpers and loaded Python filenames.
  `/files/<filename>` reads a complete file from that in-memory snapshot,
  including modules containing only helpers. `/skills/<name>/source` returns
  the file for one launchable skill.
- `/profiles/<profile>/source` returns the profile from the committed snapshot.
  The catalog flag `profile_inspection` indicates support for these routes.
- With an agent image, `/profiles/<profile>/designs/<name>/source?revision=N`
  returns that saved revision's Python source or ordered steps.
  `/profiles/<profile>/memories` lists the most recent note for each key in
  the same rig and profile scope. These reads leave the database unchanged.
- `/runs?skill=&limit=` reads the run ledger.

## Records

The server writes one ledger row per rollout in `runtime/skill_runs/ledger.jsonl`.
Each row includes a summary of the attempts. The catalogue counts attempts per
skill and separates dry runs. `runtime/skill_runs/<launch_id>/report.json` holds
the attempts, their results, the decision history and the endpoint's stop reason.
A profile is never counted as a successful attempt just because the operator
stopped the rollout.

## Tests

```bash
PYTHONPATH="$PWD/src:$PWD/clients/dfc_policy_client/src:$PWD/clients/dfc_skill_server/src" \
  .venv/bin/python -m pytest -q clients/dfc_skill_server/tests
```

The suite uses a local gateway, disposable skill repositories and synthetic
sensors. Set `DFC_TEST_WORKER_IMAGE` to a locally built worker tag to include Docker.
