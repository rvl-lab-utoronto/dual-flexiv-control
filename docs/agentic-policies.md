# Agent-assisted policy development

**Run** opens a continuous rollout with no active skill. The host streams the
measured joint positions at 100 Hz by default and leaves both grippers alone.
It skips the automatic home move. The operator selects the profile, task and
recording. A [local agent](#attach-a-decision-agent) chooses each skill. With
automatic attachment enabled, **Run can lead to motion without another click**.
The rollout stays in hold until an agent selects a skill or the operator stops the run.

On hardware, the first hold command transfers telemetry to the native
controllers. DFC waits up to 10 seconds for every controlled arm to report
the requested mode and fresh joint positions at the held pose before sending
`START` to the skill server. The sender's 200 ms joint freshness limit still
applies from its first tick.

One controller connection and one recording span all attempts. A successful
return advances to the next queued skill if there is one. At the end of a
sequence, a failed preflight or a Python skill exception, the agent chooses
again while the sender repeats the last command, including grip and force limits.
There is no task timestep cutoff. Use **Stop** to end the recording. Stay at the
controls throughout the rollout, including while holding.

If a sandbox target is over 50 ms old, a continuous rollout discards it,
stops the current skill and clears the queue. The sender holds the previous
command, including grip and force limits. The agent receives the target age
and a fresh observation before choosing again. The interrupted skill cannot
resume. Controller faults, controller rejections, stale joint telemetry and
watchdogs remain terminal.

## Per-arm control

**Run** keeps the same episode and recording open across mode changes. On
seven-joint arms starting in joint impedance, skills can independently select
`joint_impedance` or `cartesian_force` with `robot.switch_controller`, change
stiffness and damping with `robot.set_control_coefficients`, and command
WORLD-frame force with `robot.set_wrench`. See the
[generator example and coefficient ranges](../clients/dfc_skill_server/README.md#controller-changes-during-a-skill).

Changes apply on a yielded row. A hardware mode switch stops the switching
arm before the new mode takes effect. A skill can request the switch during
motion. The previous trajectory can end short of its target. Check measured
state after the transition. Same-mode gain changes skip the stop.

The skill sender clears both commanded arm
wrenches while it waits for a mode or gain acknowledgment. Handoffs, skill
errors and idle refreshes keep modes and gains with zero force. Joint motion
resumes from the measured pose at a bounded rate. Only translation axes can
regulate force. Other axes hold the entry pose. The controller limits the force
target to 10 N total and checks displacement from entry against 3 cm and 0.15 rad.
The simulation preview checks the requests but does not model the force or gain
response. The [full-rate recording](../README.md) includes the requested and
applied profiles, per-sample targets and entry pose.

## Flexiv reference

Call `docs(topic="robot.switch_controller")` to read the Python contract and
the complete official RDK entries for both transitions. The `rdk.entries`
mapping includes native signatures, the full documentation comments and
source links pinned to the same revision as the native controller. DFC can
restrict modes, gains and inputs further. Use the Python signature to call a
tool. Native declarations grant no direct access to the robot.

| Query | Contents |
| --- | --- |
| `docs(topic="rdk")` | SDK version, Git revision and index |
| `docs(topic="rdk.Robot.SwitchMode")` | Single official entry, including automatic stopping |
| `docs(topic="robot.model.studio.evaluate")` | Virtual model queries and the corresponding RDK methods |
| `docs(topic="rdk.signals")` | Published hardware sensor names |
| `docs(topic="rdk.signals.wrench_world")` | Official definition of the world-frame wrench at the TCP |

The [generated reference](../src/dual_flexiv_control/policy/rdk_reference.json)
ships in the worker alongside the [Flexiv license](../src/dual_flexiv_control/policy/LICENSE.flexiv-rdk).
After changing the pinned RDK, run `.venv/bin/python scripts/build_rdk_docs.py`
from the repository root with the native build's header checkout available.
Use `--checkout PATH` to select another local clone or `--check` to verify the
shipped reference without rewriting it. Rebuild the worker after regeneration.

## Build and inspect

From the DFC repository, use `./scripts/dfc` or the installed `dfc` entry point.
The host CLI needs the platform dependencies and msgpack. Inspection uses PyArrow,
and camera export uses PyAV and Pillow. Build the image again after changing worker code.

```bash
docker build -f deploy/sandbox/Dockerfile -t dfc-policy:local .
export PATH="$PWD/scripts:$PATH"
dfc sandbox catalog --skills "$HOME/cijntje-skills/skills"

work="$(mktemp -d)"
dfc episodes inspect 'dfc/wooden_jenga_handoff_eval_wooden_jenga_handoff#25' \
  --frame 3056 --radius-s 5 --out "$work/evidence"
```

The window contains recorded signals, their ages when available, and representative
frames per camera. Use `--no-images` to omit images and `--runtime-dir` to locate
the matching launch report. Each new launch gets its own ID, stored in
`policy.server.skill.launch_id` and `runtime/skill_runs/<launch_id>/report.json`.
The inspector checks launch ID, session run ID, skill and commit before linking a report.
Old runs with ambiguous IDs stay unlinked. New outcome labels record whether the operator
or policy supplied them. A policy verdict alone cannot establish task success.

## Test a candidate

Keep the candidate separate from the served Git repository. The server tracks committed
HEAD and follows new commits automatically. A coding agent can inspect the evidence,
edit the candidate with ordinary file tools and repeat the comparison.

```bash
repo="$HOME/cijntje-skills"
mkdir "$work/candidate"
git -C "$repo" archive HEAD skills | tar -x -C "$work/candidate"
dfc refine --baseline "$repo" --revision aae03f5 \
  --candidate "$work/candidate" --suite examples/refinement/wood_reset \
  --hypothesis 'A visible upper row cannot establish that all lower supports are present.' \
  --falsifier 'A lower hole is accepted as a complete tower.' \
  --out "$work/comparison"
```

This compares the current policy to the archived wooden reset. Omit `--revision` to run an unchanged control. After editing, use a fresh output directory.
Each revision runs in its own container against the same frozen inputs and image digest.
A suite contains `cases.json` and `probe.py` with `decide(skills, case) -> str`.
The host keeps the expected and protected fields for scoring. The evidence manifest is
provenance. The probe defines the actual inputs. See [the reset fixture](../examples/refinement/wood_reset/README.md).

Review `report.json`, the replay command, snapshots, SHA-256 hashes, `skills.diff`,
changed decisions, protected regressions and unknowns. A recommendation never changes
the served checkout. Start a fresh case after the first changed action. Later recorded
frames came from the original policy. The [Jenga physics replay](real2sim.md) covers
probing and pushing. A comparison of complete handoffs needs separate matched,
operator-started trials with independently verified outcomes.

For a generator smoke test, pass an NPZ with `observation.state` (joints concatenated
in layout order) and optional `observation.images.<view>`, `observation.wrench.<side>`,
`observation.gripper.<side>`, `observation.gripper_force.<side>` or `stream.<alias>`
with `stream_age_s.<alias>`. Use a recorded age. Absent ages make depth unavailable.

```bash
dfc sandbox check --skills "$work/candidate/skills" --program /path/to/run.py \
  --observation /path/to/observation.npz --sides left right --rig bimanual \
  --calibration runtime/calibrations/static_stereo.json \
  --parameters runtime/calibrations/wooden_jenga_right.parameters.json --rows 1
```

The equivalent Python API runs only the candidate in Docker.

```python
from dual_flexiv_control import sandbox

report = sandbox.execute(
    "def run(robot):\n    yield from robot.hold(0.1)",
    {"observation.state": [0., 0., 0., 1.57, 0., 0., 0.]},
    skills="/path/to/candidate/skills",
    rows=1,
)
```

The preflight checks joint limits and speed. It assumes perfect tracking and frozen
sensors, and has no connection to live perception. It cannot evaluate contact dynamics.
The host bounds each offline job with `--timeout-s` and fails if Docker is unavailable.

## Attach a decision agent

Before using a model in a new runtime, save its instructions under
**Agent Manager → Agent → System prompt**. Configure **Reviewer → System prompt**
before enabling post-episode model reviews. Each role requires its own saved text.
A human can answer decisions without a prompt.

Use a separate local agent environment. The SDK credentials stay there. The old
`dfc-agent "<task>"` direct runner remains a separate legacy prototype and loads
programs in its own Python environment. Use `dfc sandbox` for untrusted candidates.

```bash
agent="$HOME/dfc-agent/decision-venv"
# On a fresh installation
uv venv --python 3.12 "$agent"
uv pip install --python "$agent/bin/python" -e ./clients/dfc_policy_client \
  -e ./clients/dfc_program_server -e './clients/dfc_agent[claude,openai]'
```

The [agent registry](../clients/dfc_agent/src/dfc_agent/agents.yaml) maps each
alias to a provider, model ID and environment variable name. Both `opus`
(Claude Opus 5.5) and `fable` use
`ANTHROPIC_API_KEY`. The `astra63` (GPT-6.3 Astra), `astra` (GPT-6.2 Astra)
and `astra6` (GPT-6 Astra) aliases use `OPENAI_API_KEY`.
If that variable is unset, the bundled Astra aliases can
read a single API key from `~/.config/dfc/openai.key`. The directory and file
must be private to the operator (modes 700 and 600). The client sends this
file-based credential only to `https://api.openai.com/v1`. Keep keys out of
YAML. A replacement registry supplied through `--registry /path/to/agents.yaml`
always requires its configured environment variable.

### Agent in the loop, or a skill you run yourself

The dashboard's Skill server row has no choice to make: ▶ Run starts the Task
row's own rollout profile holding at the current position. Who selects skills
after that is the **Agent in the loop** switch at the top of the Agent Manager's Skill library
tab (`runtime/agent/loop.json`, `{"agent": true}`; a runtime without the file
has the agent in). The evaluation process follows the switch for the whole
rollout. On, it attaches the configured agent at the next hold. Off, it ends
that agent and the rollout keeps holding; choose any offered skill beside the
switch and press **Run skill**. The Agent Manager then selects that skill on the
decision channel as the peer `operator` and stays attached until the skill
returns. The skill runs as its own Python program under the same gates, with no
agent. **Stop skill** beside it ends the running skill at its next step and
leaves the rollout holding (the dashboard's Stop ends the rollout). An agent that exits by itself is not started again until the switch goes
off and on.

### Automatic attachment

The local evaluation process reads `runtime/agent/auto-attach.yaml` each time it
attaches the agent to a continuous rollout. In the private directory containing `agent.sock`, configure
the agent for future runs. On this rig the active
[agent profile](#skill-banks-in-git) names the agent, so the file has no `agent`
line; a runtime without profiles names it here, as `agent: astra63`.

```yaml
login_shell: true
send_images: true
design_reviewer: ../../scripts/dfc-reflect
```

`login_shell` starts only the agent child via a Bash login shell so it can
inherit credentials from the operator's profile. Omit it when the agent already
inherits its credentials. The default executable is
`~/dfc-agent/decision-venv/bin/dfc-agent`. Set `DFC_AGENT_BIN` in the evaluation
environment to override it. An optional `registry` path in the file is relative
to its directory unless absolute.

The optional `design_reviewer` setting lets the designer
[ask Codex for feedback](#on-demand-design-review). Its path is relative to
the settings directory. Use an absolute path for a separate runtime.

After the first hold target is accepted, the client connects for this launch
only. Automatic attachment applies to local continuous runs with controlled
arms, including simulation when configured in that runtime. A pre-attached
client takes priority. Stop or a terminal fault ends the child. A failed
attachment leaves the hold available for manual attachment. Check the session
log for agent errors. There is no automatic fallback or restart. Rename or
remove the settings file to disable automatic attachment for future runs.

Switch the active agent profile to change the agent for future runs (without
profiles, edit the `agent` line). For a manual
GPT-6.3 Astra attachment, use `dfc-agent attach --agent astra63`. Enable
`send_images: true` or `--send-images` only when the provider may receive
checkpoint images, tool previews and replay frames.

<a id="persistent-opus-sessions"></a>

### Persistent Opus and Astra sessions

One local process keeps the conversation for each attachment. Opus and Astra
share a decision loop, tool definitions, validators, scoped memories and
operator steering. Both replay recent assistant turns and tool results.
Opus uses the Messages API. Astra uses the Responses API with `store=False`
and parallel calls disabled. It keeps encrypted reasoning in process memory
for replay and omits it from the transcript. The system prompt is the exact Agent text
saved in the dashboard. Every model uses the same text even when the server
offers only a choice of existing skills.

The task, choices, skill metadata, arguments and previous results stay in the user messages.
Opus requests enable [automatic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
for the growing conversation. The default cache lifetime is five minutes.
The client counts cached and uncached input plus output toward the context
budget. At 800,000 tokens, or above 96 MiB of serialized history or 560 images,
it drops the oldest half of the complete exchanges in one batch. It keeps
the task and the last 16 earlier skill outcomes and reports how many exchanges
were omitted. The local transcript is unchanged.

Each model has 64,000 output tokens per reply. If the reply is truncated, the
client retries the same prompt once with 128,000 tokens, within the same
decision deadline. A second cutoff leaves the offer unanswered and the agent
attached. The SDK can also retry transient API failures twice. These retries
never replay an action or a tool call.

When Astra returns an empty, malformed or ambiguous decision, the client
rejects the entire reply before dispatch and records a fixed reason in
**Agent**. It requests one correction within the existing deadline
and retry budget. A second invalid reply, a refusal, an unsupported response
item or an unfinished provider response leaves the agent waiting for operator
steering or a fresh offer. Rejected calls never enter the replay history.

The skill server allows 600 seconds for a continuous decision, including
model and tool calls, and 120 seconds of computation between worker actions
or host tool calls. Set `DFC_CAP_DECISION_TIMEOUT_S` or `DFC_CAP_STEP_TIMEOUT_S`
on the skill service to change these defaults. The worker must still provide
heartbeats within two seconds, and targets older than 50 ms are rejected.
The server forwards up to 64 KiB of serialized skill results. If a report is
too large or contains invalid measurements, the server prioritizes diagnostics
and the latest attempt and includes `results_truncated` in the next prompt.

Reconnecting starts a fresh conversation. The isolated Python workspace survives
reconnection to the same rollout until Stop, a terminal fault or a workspace reset.
Saved skills survive new runs and service restarts. The server stores every
revision as a commit in the git repository `runtime/agent/designs/bank.git`, on
a branch per agent profile, rig, launch profile, task, arms and cameras (see
[Skill banks](#skill-banks-in-git)). The reviewed Git library stays read-only.

Build with `docker build -f deploy/sandbox/Dockerfile -t dfc-policy:agent .`.
Build the native joint controller with `native/flexiv_rt_controller/build.sh`
on the machine that owns the arms. The arm processes and skill server must
load the same revision. Restart the arm processes in viewing mode after
updating so they can serve the local model queries.

Set `DFC_AGENT_IMAGE=dfc-policy:agent` on the skill service or use
`--agent-image dfc-policy:agent`. Restart the idle service after rebuilding.
Check `agent_image` on `/status` for the pinned image ID. Omit the setting
to limit attachments to choosing existing skills, holding and resuming.

At the start of each continuous episode, Opus and Astra receive the task,
the offered skills and the review of the last episode. There is no planning
step and no gate before design or execution. They can inspect the
scene and saved code, search the skill bank across tasks, look up earlier
experiments, recall notes, check skills and simulate.
The opening prompt mentions the bank without listing other profiles' skills.
For example, a tower rollout can call `skill_bank(query="layer")`, then
`skill_bank(profile="jenga_layer_bimanual", skill="bridgeLanes", revision=4)`.
Reading a definition leaves the current choices unchanged. To reuse it, adapt
the code with `design` in the active profile and check it against the new scene.
Memories and full reviews remain specific to the active profile.

The review reaches the agent as `last_review` in the opening message, with up
to two `earlier_reviews`. While grading is pending the same slot arrives as
`last_episode_recap`. The client adds no instruction to these fields and does
not list them among the memories. What to do with a review is defined by the
agent's saved system prompt alone.

| Tool | Effect |
| --- | --- |
| `request_review(question, skill=…, evidence=…)` | Ask for [design advice](#on-demand-design-review) on the current decision. Optional for Opus and Astra when a design reviewer is configured. |
| `design(name, declaration=…, source=…)` or `design(name, declaration=…, steps=…)` | Save a complete `def run(robot)` generator or an ordered list of skills. Supply the current `revision` to edit. The saved name becomes available immediately. Saving neither checks nor executes it. |
| `check_wiring(producer, output, consumer, input)` | Compare two declared ports. Review `compatible`, `reasons`, and the preconditions of both endpoints before composing code. |
| `design(name, revision=…, edits=…)` | Update a saved Python skill with 1–32 exact text replacements. The client applies them locally and saves one complete revision. |
| `remember(key, text)` | Save a short observation for future runs. Reuse the key to correct a note. This leaves the decision open. |
| `recall(keys)` | Read one or more named notes from `memory_index` for the current scope. This is optional and leaves the decision open. |
| `skill_bank(query=…, profile=…, offset=…)` | Browse eight saved skills at a time across the current rig's registered profiles. All filters are optional. Match words in the task, profile, skill name or summary. Use `next_offset` for more. The last reviewed run reports whole-episode grades with the revision used, which may be older than the latest revision. |
| `skill_bank(profile=…, skill=…, revision=…)` | Read one saved program or sequence from that profile. Omit the revision for the latest definition. The source is reference material and lookup never executes it. |
| `experiments(query=…, episode=…, axis=…, score=…, offset=…)` | Browse eight completed reviews at a time, newest episode first. All filters are optional. Search executed skills and reviews by keyword. Supply axis and score together for an exact grade. Pass the returned `next_offset` to continue. |
| `experiments(launch_id=…)` | Open one result by its unique ID to read the skill revisions, scores and full assessment. |
| `replay()` or `replay(attempt=…, timestamps_s=…)` | List recorded cameras, readable times and recent skill attempts, or inspect up to eight frames from the active recording. Requires image sharing. |
| `inspect(skill=…)` or `inspect(code=…)` | Read a definition or run a Python cell with read-only sensor access. Try `robot.sensors.names()`, `robot.model.gravity("right")` or `skills.files()`. Each cell has 120 seconds and 65,536 output characters. Saved generators run separately and cannot use workspace variables. |
| `docs(topic=…)` | Omit the topic for the index. Try `robot.model.evaluate`, `robot.sensors.last`, `robot.tools`, `robot.curve`, `robot.geometry`, `robot.planning` or `robot.kinematics.ik` for public members, signatures and documentation from the pinned worker. |
| `source(topic=…)` | Read one API implementation from the pinned worker. Try `robot.kinematics.ik`, `robot.planning.joint_path` or `JointPlan.sample`. For a wrapper, `implementation` includes the underlying method. Use names from `related` to inspect helpers. |
| `list_simulations()`, `inspect_simulation(name, revision=…, filename=…)` | Browse [saved simulation projects](simulation-projects.md) and recent coding jobs in this profile. |
| `save_simulation(name, summary, files=…)` | Save a complete project. Use `template` instead of `files` to initialize a project. Supply the current revision for updates. |
| `develop_simulation(name, agent, instruction, …)`, `simulation_job(job_id, wait_s=…)` | Ask an enabled local coding worker to edit or investigate a project. Read its reply during this or a later decision. |
| `simulate(simulation=…, revision=…, choice=…, rows=…)` | Run a saved project on a fresh snapshot. Pass a draft via `source` instead of `choice` or omit both for a preview. |
| `simulate(choice=…, blocks=…, rows=…)` | [Preview a Jenga scene or try one skill in MuJoCo](real2sim.md#agent-tool). Omit the skill for a numbered registration overlay. Supply `source` in place of `choice` to test a draft. Each call gets a new snapshot and leaves the decision open. |
| `check(choice, rows=1)` | Test the first skill in a fresh container with frozen observations, the held command and launch calibration. Stop after 1–10,000 command rows, a return or a handoff, whichever comes first. The result lists later steps under `untested`. |
| `choose(choice)` | Start a named skill or ordered list, or select `hold` or `resume` individually. |

### Skill declarations

DFC uses a versioned MORSL-style declaration (`dfc.morsl.v1`). Use `docs(topic="robot.tools.sam3")`
for a tool, `inspect(skill="scan", declaration_only=True)` for a local skill, or
`skill_bank(profile="jenga_layer_bimanual", skill="bridgeLanes", declaration_only=True)`
for an indexed skill. Omit `declaration_only` to include the program or steps.
The opening offer carries the schema version. Detailed contracts load on request.

Opus and Astra supply a declaration when creating a skill on a server advertising
this version. The same field is accepted on `LAUNCH` entries, updates and
sequences. For example, a generator that holds for a configurable interval
and records a width could declare the following fields.

```json
{
  "inputs": {"robot": {"type": "Robot"}},
  "outputs": {
    "commands": {"type": "CommandStream"},
    "width": {"type": "float", "unit": "m", "optional": true}
  },
  "parameters": {
    "settle_s": {"type": "float", "unit": "s", "default": 0.5, "description": "Hold duration"}
  },
  "preconditions": ["Right gripper homed and reporting width"]
}
```

Inputs and outputs describe data. Parameters describe intent and tuning.
Use empty objects and an empty list where appropriate. Each port requires a
`type` and can specify `unit`, `frame`, `optional`, `description` and `default`.
The declaration limit is 12 KiB of compact JSON. Metadata describes the
existing Python interface. The implementation still reads the parameters
and writes the results.

An authored declaration is stored atomically with the immutable revision.
Edits of the same kind inherit the last authored declaration until replaced.
Check `declaration_origin` and `declaration_revision` before reuse. Replace the
declaration whenever behavior changes. Older clients can omit declarations.
For legacy programs, DFC infers limited hints from the syntax without
executing the code. These are labeled `inferred` and may be incomplete.

For example, `check_wiring(producer="robot.camera", output="image",
consumer="robot.tools.sam3", input="image")` checks a single connection.
Use `skill:scan` for a local skill or `bank:jenga_layer_bimanual/bridgeLanes`
for the latest indexed revision when the bank is available. The check compares
types, units, frames and optionality. It rejects unknown types and reports
unverified preconditions. It never routes data, executes code, or approves
motion. Use the ordinary check and execution flow after adapting the code.
See [portable skill folders](harbor.md#portable-skill-folders) for export.

### Editing saved skills

For small changes the agent can send just the differences. For example, it can
change a handoff message with this `design` input.

```json
{
  "name": "scan",
  "revision": 2,
  "edits": [{"old": "robot.handoff('inspect')", "new": "robot.handoff('verify image')"}]
}
```

Each `old` string must match exactly once in the original source, including
whitespace. Use an empty `new` string to delete text. The client verifies
the revision and digest, rejects overlapping or missing matches, then submits
the full result to the existing revision-checked save. The model sees the
edit and save result. Agent Manager retains the full source for each revision.

Omit `summary` to retain the current description. The client shortens
oversized skill summaries to 512 UTF-8 bytes, including a trailing ellipsis,
and reports `summary_truncated` on success. It never shortens program source.

The worker build extracts snippets for approved API members and helpers before
compiling the Python modules. The inspection container can use the compiled
planning and perception clients. Its source index stays hidden. The host
caches the index by worker image ID and sends
only requested snippets. A source lookup accepts an exact topic name and
never opens a caller-supplied path, imports a module or runs code. Older images
without the index keep their existing tools. Use `inspect(skill=…)` for a
saved skill. Source requests leave the current decision open.

`check` sends no commands and grants no permission to run. It checks the
transition from the held command, joint limits and speed with perfect tracking.
The result reports the scope of the check. The default first command can be
a stationary hold before any planning. A frozen check has no live perception
services and cannot predict contact or later behavior. Within a rollout, a failed check
on a saved generator requires a successful recheck covering the failed prefix
or a new revision.

Sequences can mix library and saved skills, up to eight steps after expansion.
The server fixes the revisions at selection and runs one step at a time.
A handoff pauses the queue. `resume` continues the suspended generator and
then the remaining steps. Failure, replacement or disconnect drops queued work.

During continuous execution, stereo views must have exactly the same capture
timestamp. The reader matches timestamps in the camera rings before copying
the images and verifies the slots again after copying. It tries up to three
times if the two publications race. If the views still have no matching
capture, the active skill ends, queued steps are cleared and the episode
holds its confirmed command. A new decision requires synchronized views.
The interrupted generator cannot be resumed. The 250 ms observation age limit
still applies. Missing joint telemetry and stale matched frames remain errors.

**Run can execute generated code on hardware without another click.** Before
each saved generator starts, the server checks its first row on a fresh
snapshot. The isolated worker inherits the held pose, grip and force limit.
Only the host issues commands. The launch record saves each executed design's
source as `<name>-r<revision>.source.py` beside `report.json`.

The workspace reads the launched arms' sensors and static, wrist and named
camera streams. The provider receives text returned by tools, which can
include sensor values, calibration and source code. Checkpoint images,
recording replay and `show(rgb)` images require `--send-images` or `send_images: true` in the
automatic attachment file. This setting controls image attachments only.
The other bundled clients retain the single-choice interface.

### Inspect the active recording

At a decision in a local continuous rollout, the agent can read the recorder's
open MP4s. Call `replay()` for each camera's `available_s` and
`encoding_lag_s`. The newest frames can still be encoding. Retry times
listed in `pending_s` after another fragment reaches disk.

* `replay(attempt=3)` shows six frames across the third skill attempt.
* `replay(attempt=3, camera="cam/wrist_right/color", timestamps_s=[0.8, 1.1])`
  shows the right wrist 0.8 and 1.1 seconds after that skill started.
* `replay(camera="cam/static/left", start_s=40, end_s=42, count=8)`
  uses seconds from episode start. A single timestamp returns a larger still.

The recorder writes each camera once. A temporary index maps capture times
to frames and accounts for encoder drops. The response includes actual
capture times and episode rows. A gap over 150 ms from a requested time
is reported in `unavailable_s`. The index expires when the episode ends.
If the writer lacks hybrid MP4 support, recording continues without live replay.
Use fresh observations to assess the current scene.

### Shared robot readings and Flexiv models

Use the same Python function in `inspect(code=…)` and in a skill's
`run(robot)`. For example, this returns recent wrist samples and model
predictions for the right arm.

```python
def read_arm(robot):
    raw = robot.sensors.last("right/ft_sensor_raw", 50)
    temperature = robot.sensors.value("right/temperature", max_age_s=0.25)
    prediction = robot.model.evaluate("right", fields=("g", "c", "M", "J"))
    return raw.t_ns, raw.data, temperature, prediction
```

Use `read_arm(robot)` in either context. The temperature stream measures
the seven joints. The model's gravity and Coriolis torques are joint-space
predictions, so they cannot be subtracted directly from a wrist force reading.

- `robot.sensors.names()` lists the published signals for the launched arms
  and their cameras. These include joint, torque, raw force, filtered and raw
  wrench, gripper, status, limit and camera streams where available.
  `value` and `image` read the latest sample on demand and accept
  `max_age_s`. `last(name, k)` returns up to k samples in timestamp order.
- The aliases `streams`, `tools` and `parameters` refer to `robot.sensors`,
  `robot.tools` and `robot.parameters` in inspection and generated programs.
  Existing `robot.stream(alias)` and `robot.streams` retain their declared
  depth semantics. Observation helpers such as `robot.q(side)` and
  `robot.camera(name)` refresh at each cell or skill step.
- [`robot.tools`](gpu-tools.md) includes SAM3 point and box prompts, video
  tracking, Molmo pointing and visual queries, and optional cuRobo and
  cuTAMP planning services. Use `docs(topic="tools.sam3")` for tracking.
- [`robot.curve`](geometry.md#tracking-a-cable) fits a 3D cable from a mask and
  metric depth and tracks it across frames, including partial occlusions.
- [`robot.geometry`](geometry.md) turns depth and masks into point clouds, fits
  features and proposes grasp, insertion and placement poses locally.
  Use `docs(topic="robot.geometry")` to list the available methods.
- `robot.kinematics` and `robot.planning` use the local URDF and launch
  calibration. Inspection has no action, grip command, handoff or target API.
- With a workspace file, the planner keeps the calibrated table at least
  5 mm away. The stream controller uses a separate 2 mm minimum only
  between GN01 fingertips and the table. The planner retains 5 mm there.
  A smaller `clearance_m` still applies to task boxes. If the stream uses
  a larger minimum, pass that value explicitly. For low grasps, project `robot.planning.gripper_vertices`
  onto the table normal to include the fingers below the TCP. Leaving
  `width_m` unset covers the full gripper travel.
- `robot.planning.pose_path(side, target, obstacles=..., tool=...)` searches
  IK solutions and checks each proposed move with the rig planner. It defaults
  to a 2° joint reserve, a 10° soft buffer and a minimum singular value of
  0.02 for the unscaled flange Jacobian. A start inside the joint reserve
  may retreat. The target must clear the reserve. Use `plan.sample(dt)` to
  time the move and check the command rows before execution.
- `robot.planning.path_cost(waypoints)` weights joint travel by proximity to
  stops and singularities. Only use a complete, checked alternative to set
  a cost bound. For a retreat along the same TCP line, pass
  `prefix=descent.waypoints[::-1]` to `cartesian_path`. The planner checks
  reused waypoints against the supplied scene and computes fresh timing.
  Pass `joint_margin_rad` and `min_singular_value` explicitly to enable the
  same checks on `joint_path` or `cartesian_path`.
- `robot.model.link_names(side)` lists RDK model links. With no explicit inputs,
  `evaluate` pairs positions and velocities from one capture no older than
  250 ms and checks the robot clock when published. Supply `q` and `dq` for
  a hypothetical state. Supplying only `q` assumes zero velocity. Use seven
  joint values in radians and radians per second. The default link is `flange`.
- `robot.model.studio` offers the same read-only methods on the
  [Elements Studio virtual Rizon](real2sim.md#elements-studio). During inspection,
  rollout checks and execution, the ordinary `robot.model` continues to use
  the arm owner's model. For a comparison at the same pose, pass the same
  `q` and `dq` to each. For example, `robot.model.studio.gravity("right", q=np.zeros(7))`
  needs only the virtual model service. Explicit Studio calls fail if the
  service is unavailable. They never select a different provider.
- Request one or more fields in a single call. `g` and `c` are gravity and
  Coriolis torques (7,), `M` and `C` the mass and Coriolis matrices (7×7),
  `J` and `dJ` the world-frame Jacobian and derivative (6×7), and `T` the
  homogeneous transform (4×4). Request `T` explicitly. Some Python RDK
  bindings cannot return this transform. The native controller supports it.
- Model calls are synchronous. For live predictions the existing arm owner computes the requested
  fields on a separate thread with its active tool model. A missing connection,
  unsupported binding or unavailable license raises an error. See the
  [RDK 1.8 Model interface](https://github.com/flexivrobotics/flexiv_rdk/blob/v1.8/include/flexiv/rdk/model.hpp).
  The API excludes blocking controller queries, model reload, file operations
  and direct device access.
- A rollout `check` freezes up to 256 samples per arm signal and one frame per
  camera stream. Model calculations use frozen or explicit joint inputs. The
  check receives no live descriptors. In standalone `sandbox.execute` checks
  both model paths use Studio. Supply `q=robot.q(side)` or another explicit pose
  because there are no live joint streams.
- Jenga `simulate` publishes [simulated force and torque feedback](real2sim.md#force-and-torque-feedback)
  through these same methods. Only camera frames are frozen in `robot.sensors`.
  Model calls use simulated or explicit joint inputs. Each arm prefers
  `flexiv_studio`, followed by the arm owner's `flexiv_rdk` and then the
  local `rizon_urdf`. Check `simulation.dynamics` for the selected provider.
  The simulator omits hardware bias and temperature.

<a id="left-wrist-temperature-correction"></a>

### Wrist temperature correction

Inspection and execution can read each selected arm's experimental
estimate in **local TCP axes**. Each call returns its own copy of
`[Fx, Fy, Fz, Mx, My, Mz]` in N and Nm. For a two-arm launch with
both references available, use the following calls.

```python
left = robot.wrench_tcp_j7("left")
right = robot.wrench_tcp_j7("right")
```

Use the default above to measure contact. For **baseline checks** on hardware,
`robot.wrench_tcp_j7(side, require_quiet=True)` raises unless that wrist has
settled near zero. The check covers joint motion and local Z only. A quiet
reading cannot establish that the gripper is empty or free of contact.

The [publisher](../scripts/publish_wrist_drift.py) reads aligned telemetry
between launches as well as during runs. It keeps a separate 600-second
exponential average of joint 7 temperature for each wrist. After a successful
force zero it subtracts the change in the arm's drift curve between that
average at the zero and now from local Fz. Zeroing updates the reference and
preserves temperature history.

The curve is piecewise linear in the averaged temperature and continues
with its end slopes outside the knots. Values are the local Z bias in N
relative to 42 °C.

| Arm | GN01 robot | Tool mass (kg) | 23 °C | 26 °C | 30 °C | 36 °C | 42 °C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Left | Rizon4s-062841 | 1.231185436 | 1.824 | 1.292 | 0.866 | 0.475 | 0 |
| Right | Rizon4s-062837 | 1.223860383 | 2.402 | 1.427 | 0.906 | 0.292 | 0 |

Both curves pool the cold starts of December 15, 16, 17, 18 and 21. With
each day held out in turn, the drift from a cold zero to the warm plateau
was predicted to about 0.2 N rms (0.5 to 0.6 N for the earlier straight
lines). Only cold starts from 23 °C were fitted, so a restart of a warm arm
is untested. The right wrist also reads about 0.3 N apart between its two
usual start poses, which this model does not correct. Temperature drift and
changes in load can overlap. Both fits depend on a known unloaded reference
and cannot detect contact at zeroing.

The helper returns a copy and raises if the sample is missing, invalid or
older than 250 ms. The original `<side>/wrench_tcp`, world-frame
`robot.wrench(side)`, raw signals, recordings and control limits are
unchanged. For history use `robot.sensors.last(f"{side}/wrench_tcp_j7", 50)`.
The optional hardware stream `<side>/j7_drift` provides four numbers in order
of reference validity (1 or 0), smoothed J7 °C, smoothed J7 °C at zero and
estimated signed drift in N. Ignore the last two fields when invalid.
Match samples by `t_ns` when comparing to original data. The helper checks
the latest common timestamp and rejects a newer invalidation. History rings
can retain old values after reference loss.

On hardware, `robot.sensors.value(f"{side}/j7_load")` returns the load state,
median corrected Z in N, change since the previous median in N and settled
time in seconds. The publisher uses consecutive 40-sample windows (about
200 ms), a joint speed threshold of 0.02 rad/s and a step threshold of
0.25 N. Both arms use the same experimental thresholds, first checked
against the December 16 left-arm recordings.

| State | Interpretation |
| --- | --- |
| 0 | Missing reference or insufficient data. Ignore the other fields. |
| 1 | Quiet for at least 2 seconds with medians within ±0.15 N. |
| 2 | Moving, disturbed or still settling. |
| 3 | At least 10 seconds of same-sign residual of 0.25 N or more with low joint speed. |

State 3 triggers a warning. Check for contact, a held object or changes
around the wrist. If a new zero is needed, use the normal force-zero
procedure with the arms unloaded. The publisher never tares the robot
or subtracts a measured load. A controller clock discontinuity, a live
data gap over five seconds or a confirmed offset change invalidates the
affected wrist's reference. Corrected samples for that arm then wait for a
successful force zero. An existing "done" message alone cannot supply a
missing reference. The other arm can keep reporting independently.

On the standard checkout, the independent user service can be installed with
`systemctl --user enable --now "$PWD/deploy/dfc-j7-drift.service"`.
It watches the physical bimanual session and stores thermal history separately
from the last verified reference in `runtime/j7-history-left.json` and
`runtime/j7-history-right.json`. A service or
session restart can resume a checkpoint less than 25 seconds old on the
same host boot and rig. Both clocks must agree. A restored reference requires
20 matching controller offsets within 0.001 N. A near-zero offset cannot
identify another session. The service logs filter state once a minute
between launches as well as during runs. Start it before opening workers.
They receive read-only stream descriptors at launch. Jenga simulation
supplies the bias-free synthetic local wrench without physical temperature
or load state and rejects `require_quiet=True`.

### Manual attachment

Attach before or after **Run**. Each connection serves one rollout. Disconnect
to change agents. If a skill is already executing, it runs to the next
cooperative checkpoint or return. No reply, an expired offer or a disconnect at
a decision leaves the command unchanged. The next connection gets a fresh offer.

```bash
agent="$HOME/dfc-agent/decision-venv"
"$agent/bin/dfc-agent" attach --agent fable
# The socket defaults to agent/agent.sock under DFC_RUNTIME_DIR or ./runtime.
# To answer at the terminal, replace --agent fable with --model human.
# --model also accepts anthropic:<model-id> and openai:<model-id>.
```

Open **Agent Manager → Skill library**. Under **Tasks**, a profile such as
`jenga_reset` shows its committed definition, including fixed arguments, and
the number beside it counts its saved skills. Selecting the task lists them
under it, and the number hides or lists them again; a search lists every match
under its task. Choose a saved skill to
read its Python source or ordered steps. **Latest** follows edits. Choose a
specific revision to keep it on screen.
When the server is local, the task YAML is also available from the
dashboard's checkout.

**Agent Manager → Agent → System prompt** edits `runtime/agent/system_prompt.txt`.
All decision agents read this file once per attachment, including Opus, Astra,
Fable, custom aliases and Stirrup. With an explicit socket path, the file lives
beside the socket. The direct program runner reads the file under its runtime
and sends its programming contract and API reference in the first user message.
Edits apply to new sessions. A missing or empty prompt stops the model client
before it attaches. Task prompts, memories and
conversation history stay separate.

For a local policy on the dashboard's runtime, choose **Edit task prompt**.
**Save prompt** updates only `language_instruction` in the task YAML. The local
profile summary and library search read that same field. Profiles that share a
task follow the same prompt. Future runs and recordings use the new text. An
active run keeps its original instruction. The shared system prompt stays unchanged.

**Agent Manager → Memories** lists the saved notes, with
the originating run and last update time. Search by key, text or run ID.
Earlier conversations are never imported. Notes use the same rig, profile,
task, arm and camera scope as saved skills. Each scope holds up to 16 agent keys
with up to 1,024 UTF-8 bytes of text per key.

For continuous skills using ordered targets on the full rig, a predicted
clearance or joint-limit violation interrupts the current skill and cancels
pending steps. The agent receives the refusal and the last posted command
in the same episode. It can inspect the scene and choose a new plan. Each
replacement is checked from the held pose. A gate malfunction, unsafe measured
pose or stale telemetry still stops the rollout.

The launcher closes the decision client as the run ends. After
control has ended, the skill server saves one read-only `system.last_failure`
note for the latest failed real run with an attempted skill and a memory-enabled
decision. It records the last skill, revision and command count when available,
plus the gate prediction or a short failure category. A rejected target alone
does not establish physical contact. Dry runs, operator stops and successful
runs leave the previous note intact. The run ID links it to the original report.

On the next launch the agent sees the key in its memory index. It can call
`recall(keys=["system.last_failure"])` for the details and save a verified lesson
under a separate key with `remember`. The stop path never waits for a model response.

### On-demand design review

Enable the tool with `design_reviewer` in the [attachment settings](#automatic-attachment)
or attach manually from the checkout with
`dfc-agent attach --agent astra63 --design-reviewer scripts/dfc-reflect`.
Use a trusted local executable. Each explicit request starts a fresh Codex CLI
session using the local login and consumes account usage. Saving a skill,
running a simulation and choosing a skill never trigger design reviews.

```python
request_review(
    question="Does the final check catch a block that rotates during release?",
    skill="assemble_layer",
    evidence="The center stayed aligned in three simulations. I only measured yaw before release.",
)
```

Only `question` is required.
The client sends the task, question
and the names and descriptions of the tools offered to the acting agent on
this decision. The design reviewer can read those descriptions but cannot
call the tools. Optional `skill` adds the offered saved revision's source or sequence
of names. Optional `evidence` adds the designer's text, such as measurements
from a test. The client omits camera frames, memories and conversation history.
Include relevant context again for a follow-up.

The designer waits for the answer within the current decision deadline. Codex
gets up to 90 seconds. A timeout or unavailable reviewer returns a tool error.
The designer can continue or hold. The reviewer's only output is advice. It
cannot execute code, authorize motion or write grades. The
post-episode grading prompt and `system.last_review` remain separate.

### Post-episode review

Choose **Agent Manager → Reviewer → System prompt** to edit the shared
reviewer instructions.
**Save prompt** stores them in `runtime/agent/reviewer_prompt.txt`. The worker
reads this file once for each new Codex or API review. Edits apply without a
restart and leave ongoing reviews and the acting agent's prompt unchanged.
A missing or empty prompt stops the review before a model call.
The selected prompt is the sole grading policy for every task. It defines
which axes to grade, their scales, how to weigh the evidence, and when to
recommend changes. The worker adds instructions for read-only access to
recorded evidence and the submission format. Each new review records the
SHA-256 digest of its prompt.

During a local continuous evaluation, **Cancel** appears beside **Stop** once
the dashboard identifies the active launch. Cancel saves the partial recording
and skips review for that launch. The previous review stays available to the
agent. **Stop**, Space and the pedal keep the usual review behavior.

**Agent Manager → Reviewer** shows the latest review and up to 100 recent jobs.
A local summary contains recorded facts only. Each new rollout grade
shows a short observation. Recommendations appear with their grades when supplied. **Review details** contains
the original task and the review timeline. For older grades that lack advice,
**Recommendation (follow-up)** identifies a separate annotation added after grading.
When an annotation summarizes the observation, **Review details** also preserves
the original evidence. Historical reviews can also
show previously saved lessons and published revisions. **Memories** shows the current notes for each profile.

**Task at launch** uses the instruction recorded in the episode's decision
context. Editing the task prompt leaves past reviews, saved skills and memories unchanged.
The offline reviewer requests detailed public summaries. Its live timeline
shows public Codex updates, available summaries and expandable tool calls.
**View full summary** also shows the next recorded reviewer update when one
exists. Providers may return only a short heading or omit the summary.
Older reviews retain their original text. Private reasoning is unavailable.

The [worker](../scripts/dfc-reflect) watches the ledger after the skill server
closes a rollout. It matches the report, decision transcript and dataset by
launch ID. It waits up to ten minutes for a recording and identifies missing
evidence. It skips dry runs and sessions without continuous Opus or Astra
decisions and memory opt-in. It needs the repository environment with PyArrow,
a final report and a transcript. It has no decision or robot control socket.

| Command | Result |
| --- | --- |
| `scripts/dfc-reflect --launch <launch_id>` | Prepare private evidence without calling a provider or writing memories. |
| `scripts/dfc-reflect --watch --local` | Publish factual summaries only. |
| `scripts/dfc-reflect --watch --codex` | Run a local Codex session for each eligible episode started after first activation. |
| `scripts/dfc-reflect --watch --live` | Use the rollout model's paid API for a read-only review. |

For a single launch replace `--watch` with `--launch <launch_id>`.
The [service template](../deploy/dfc-reflection.service) defaults to `--local`.
This rig uses a user service drop-in at
`~/.config/systemd/user/dfc-reflection.service.d/codex.conf`.

```ini
[Service]
Environment=DFC_REVIEW_MODE=--codex
```

After changing the mode, run `systemctl --user daemon-reload` and
`systemctl --user restart dfc-reflection.service`. Each mode has a separate
start marker and catches up after restarts. Use
`systemctl --user disable --now dfc-reflection.service` to stop the watcher.

#### Sim agent

A third agent keeps one environment generator per task for the simulated table.
At the start of every real rollout (not dry runs, not simulated sessions) the
skill server saves the first frame of each camera, the rig's depth of the
resting scene when it has one, the task description and the launch's parameters
under `runtime/agent/sim/rollouts/<launch_id>/`. The sim agent then reads them
in one local Codex conversation and either leaves the generator alone or saves
a new revision with the axes it varies. It never touches the rig and it does
not run until a prompt is saved in Agent Manager → Sim → System prompt
(`runtime/agent/sim_prompt.txt`). That prompt is its only policy.

The generator is one Python file defining `generate(rng, scene, enabled)`. It
returns one pose per object in the tabletop frame. It only ever runs in the
offline code sandbox. The host drops the result under gravity and uses the
resting poses, and refuses objects that overlap at the start. Before a revision
is saved it must produce a scene for four seeds with every axis on, and once
with each single axis off.

The Sim tab lists each axis with what varies, the range the agent chose, its
reasoning and the real frame that led to it, next to four sampled scenes. The
switch on an axis turns it off for new simulated scenes without changing the
source. An axis the operator switched off stays off in later revisions.

| Command | Effect |
| --- | --- |
| `scripts/dfc-sim-agent --watch` | Analyze real rollouts that start from now on. |
| `scripts/dfc-sim-agent --launch <launch_id>` | Analyze one recorded rollout. |
| `scripts/sim_tower.py ... --generated` | Start a simulated episode from the task's generator instead of the built-in knocked-over tower. |

The [service template](../deploy/dfc-sim-agent.service) runs the watcher. The
simulated world exists only for tasks whose parameters describe the Jenga table
and block. For other tasks the agent can still write a generator, but it cannot
sample or see it.

#### Simulated table

The table, both arms and the blocks are simulated with
[RoboSimStudio](https://github.com/robosimstudio/robosimstudio). It runs under
its own interpreter, `~/dfc-sim/.venv` (or `DFC_SIM_PYTHON`), as the package
`clients/dfc_sim_world`, which imports nothing from DFC. The rig's interpreter
never imports the simulator. The two sides share one folder:

| File | Written by | Holds |
| --- | --- | --- |
| `world.json` | rig | Calibration, block poses, arm bases and start joints the scene is built from. |
| `joints.f64` | session | Where the session's arms are, newest only. |
| `state.f64` | both | Grip command and force from the session; jaw width, force and motion from the table. |
| `left.u8`, `right.u8`, `depth.f32`, `frame.f64` | table | The static camera's newest stereo pair and depth. |
| `blocks.jsonl` | table | Block poses once a second, with how the loop kept up. |
| `server.json` | table | The process serving this folder and its page's port. |

The table runs in real time whether or not a session is attached: targets are
taken 250 times a second over 500 Hz of physics, and the camera is rendered at
25 Hz while a session reports joints. A simulated session's static camera,
depth stream and gripper read these files in place of the hardware, so skills
run unchanged. The fingertips follow the arc of the real GN01 linkage.

`deploy/dfc-sim-studio.service` serves one table for the Agent Manager's Sim
tab on port 8506. Its page has two buttons:

- **Randomize scene** draws a seed, runs the task's generator from the live
  runtime in the code sandbox and drops the result on the table.
- **Skill** picks what a rollout runs. It lists every skill saved for the task
  in the live skill library ("live library") and in the store that simulated
  episodes under `outputs/sim-tower` refined ("refined in sim"). The list is
  looked up again every 20 s, so a newly saved skill appears on its own.
- **Simulate rollout** starts a private session under `outputs/sim-studio`,
  copies the chosen skill store into it and runs the picked skill once with no
  agent on the scene as it stands. It always runs the newest saved revision.
  The status line reports how it ended. **Stop rollout** ends it.

| Command | Effect |
| --- | --- |
| `scripts/sim_studio.py --port 8506` | Serve the table and its page (what the service runs). |
| `scripts/sim_tower.py --root R --episode N --seed S` | One simulated episode with the agent on its own table. |
| `scripts/sim_tower.py --root R --world <folder> --scripted --skills a,b` | Run saved skills with no agent on a table that is already served. `--skills-from <runtime>` takes the skill store from another runtime. |
| `scripts/sim_studio.py --list` | Print the rollouts the page's dropdown offers. |
| `python -m dual_flexiv_control.real2sim.layouts --runtime runtime --task T --seed S` | Print one settled layout from the task's generator. |

Limits: the session's arm still reports the commanded joints, so a collision
does not hold the simulated arm back in what the skill reads. The jaw closes
with a fixed 25 N whatever force the skill commands. The offline skill-design
checks in [real2sim.md](real2sim.md) still use the fitted MuJoCo contact model.

#### Trials on simulated time

`scripts/sim_trials.py` tries a saved skill on many simulated tables at once,
with no session at all: no daemon, gateway, camera or arm node, dashboard or
agent, and no clock.

```bash
scripts/sim_trials.py --skill build --seeds 100
```

Each trial is three processes in step with each other:

- **The skill** runs in the sandbox worker, as a check of it does. For every
  row it has validated (joint limits, joint speed) it asks its host for the next
  moment (`dfc_skill_server.backend_sim`).
- **The backend** (`real2sim.table_backend`) answers as the rig would one period
  later. It passes the row through the control service's workspace gate, has
  the table advance, and returns the arm streams of that moment under the
  names and shapes the rig interface declares
  (`python -m dual_flexiv_control.rig_interface <rig> --runtime runtime`). A stream it
  would publish differently from the interface stops it from starting. The
  declared streams it cannot make (the wrist cameras, joint temperature and a
  few more) are listed in `missing` and are absent for the skill, never made up.
- **The table** (`python -m dfc_sim_world.table`, the simulator's interpreter)
  advances only when told the time to step to. A camera's frame is remembered
  when it is due and drawn only if the skill reads it.

Time passes only when a row is sent, so a trial takes as long as the computing
does and the same skill on the same layout gives the same result every time.
What a skill computes between two rows takes no simulated time, where on the
rig the arm would hold meanwhile.

A seed is one knocked-over tower, settled once and kept under
`outputs/sim-trials/piles`, so the set is the same on every run. A seed whose
blocks do not come to rest near the site is left out for good. A trial passes
when the task's tower stands 20 s after the last program returned. A program
that fails or is refused ends its trial. `--from <folder>` reads the skills from
files (`<name>.py`, or `<name>.json` for a list of steps) instead of the task's
saved ones, which is how a candidate is tried before it is saved. Results go to
`summary.json` in the output folder, with the rig interface's digest and each
program's revision.

A program's perception tool calls (`robot.tools.sam3` and the others) go to
the rig's own servers (`--sam3-url`, `--stereo-url`, `--stereo-fast-url`), which
must be running. They take no simulated time. Two switches trade that realism
for speed while a skill is being developed:

| Switch | Default | The other choice |
| --- | --- | --- |
| `--sam3` | `server`: the SAM3 server segments the drawn picture | `exact`: one mask per block in view, cut from the simulator's own block poses (`tower_world.block_masks`). Needs no server and never merges two blocks or misses one, which SAM3 does. Only the static camera's newest left picture and a text prompt, and the prompt is not read |
| `--depth` | `exact`: the simulator's own depth, true to the surface | `stereo`: the rig's stereo model on the drawn left and right pictures, with the camera's focal length and baseline, as `cam/static/depth` is made on the rig |

The defaults are not equally real: masks come from the real segmenter, depth
does not come from the real stereo model. A pass counts for the rig only as far
as the choices match it. `summary.json` does not record them yet. Seen
on first looks of the same layouts on 2026-12-21: with exact masks a skill found
no more blocks than with SAM3 (the ones it missed were half covered), and with
stereo depth it found fewer than with exact depth, because block edges come out
rounded. Design sessions do not pass any of this yet: a program's tool
call fails there.

The worker needs an image that has the backend check, built from this
checkout: `docker build -f deploy/sandbox/Dockerfile -t dfc-policy:sim-backend .`

| Engine | One table | Many tables |
| --- | --- | --- |
| `--device cpu` (default): MuJoCo's C library, physics at 3 kHz | about 1.8 times real time | one core each, so they add up: 40 at once on the rig's 24-core machine ran 26 times real time in all, each at about 0.8 |
| `--device cuda`: MuJoCo Warp, physics at 500 Hz, the engine of the Sim tab | about 1.4 times real time | they share the card's time: together no faster than one |

Measured 2026-12-21 with the saved `build` sequence: 97 layouts, 3,732 s of
simulated time, in 142 s with 40 trials at once and 169 s with 24. Both runs
ended with the same block poses to the last digit on every layout: how busy
the machine is changes how long a trial takes, never its result.

The two engines are not the same code. At 500 Hz the C library leaves a block
that leans on another trembling and creeping about a millimetre a second, which
is why it runs at 3 kHz here. Run on the same nine layouts with the same skill,
the two ended with the same blocks in each layer on seven.

Limits: the wrench streams hold the arm's own dynamics only, with no contact
force. The jaw closes with a fixed 25 N. The controller's joint limits are the
robot model's. `robot.scene_depth()` answers that it has no shot, and
`robot.image` has no per-row camera copies: a skill reads cameras through
`robot.sensors` or `robot.stream`.

#### Design sessions

`scripts/sim_design.py` lets an agent improve a task's saved skills with no
robot, no session and no simulated table under it. The agent is never in the
loop of a simulated run: it edits a skill, the skill as saved is tried on the
test set with no agent, and the agent is shown the result.

```bash
scripts/sim_design.py --profile jenga_tower_bimanual --minutes 60
```

The test set is the settled layout of each seed, the ones `scripts/sim_trials.py`
uses, the same every time. Nothing judges a change: one that passes fewer
layouts is saved like any other, and the agent sees that it did.

The agent is the one the runtime's agent profile (or `agent/auto-attach.yaml`)
names. It attaches as it does to a rollout and has the same tools, which here
mean:

| Tool | In a design session |
| --- | --- |
| `design` | Saves the change, then runs every saved skill the change is part of that is itself no step of another (a change to `edges` runs `build`) on the whole test set. The call returns with the result. |
| Choosing a skill or a sequence | Runs it on the test set. Nothing is saved. |
| `check` | Runs a skill or a source on the first layout until a program has sent the rows asked for. Returns what the programs put in `robot.results`, the score and a picture of the table. |
| `inspect` | With a skill name, its definition. With code it answers that there is no live scene. |
| `docs`, `source`, notes, the skill bank | As in a rollout. |

For each set the agent is shown:

- how many layouts pass, and which;
- the last result of the same skill and the best so far, with the layouts
  newly passing and newly failing;
- how the trials ended, grouped (endings that differ only in a row number or a
  distance are one kind), with how each group left the blocks;
- per program, in how many trials it ran, failed and returned without moving;
- one example trial of each of the commonest endings, and a picture of those
  tables at the end.

The same summary is in every later checkpoint under `trials`.

A set of 97 layouts takes two to three minutes with 40 trials at once, and the
`design` call waits for it. An offer lasts 30 minutes; a set that outlasts its
offer is carried by the next checkpoint. A newer change calls off a set still
running. The same programs on the same layouts are never simulated twice: the
kept result is shown again.

| Where | Holds |
| --- | --- |
| `<runtime>/agent/design/system_prompt.txt` | The agent's instructions for a design session. Written with a starting text on the first run; edit it. A rollout's instructions are not used. |
| `<runtime>/agent/design/transcripts` | The agent's transcripts of design sessions. The Agent tab does not show them yet. |
| `outputs/sim-trials/piles` | The layouts, by seed. |
| `outputs/sim-trials/results/<key>` | One set: `summary.json`, each table's log, each table's last picture. |
| `outputs/sim-trials/history.jsonl` | One line per set shown, which is where "before" and "best" come from. |

Limits: the layouts and the score are the tower task's
(`real2sim.tower_world`), so only that task has a test set. A sequence with a
skill of the library in it is not run. The agent cannot run read-only code on a
scene; it measures through `robot.results` in a `check`.

#### Bimanual Jenga assembly

Select `jenga_layer_bimanual` on the bimanual rig. Start with three loose wooden
blocks. Leave a single tight row of three flat, parallel blocks,
short ends toward the static camera. The target is the existing Jenga site
at (−11, 529) mm in the tabletop frame defined by the projected mount origin
and x axis.

Select [`jenga_tower_bimanual`](../src/dual_flexiv_control/conf/task/jenga_tower_bimanual.yaml)
for nine loose wooden blocks and a 24-minute evaluation. Build three layers of
three blocks each at the same target. The bottom and top layers
face short ends toward the static camera. The middle layer turns 90 degrees.
The task prompt in the YAML is the whole instruction; it assigns no hand roles
and adds no grading criteria. Each task has its own dataset, skill library and
memories.

The reviewer receives the task instruction and arguments recorded at launch.
Both Codex and API reviews include the acting agent's tool names and descriptions
from the last recorded request with a tool list. These describe the agent's
capabilities and do not grant the reviewer permission to use them.

When the recorded worker image is available, the episode reviewer can call
`docs()` to list API groups and `docs(topic="robot.planning")` to list methods.
If the image includes a source index, `source(topic="robot.planning.bimanual_path")`
returns the indexed implementation. These lookups are read-only and use the
image digest recorded for that rollout. Missing images leave the other review
tools available. The worker never substitutes the current checkout for a missing image.

Review evidence is the same for every task. The worker adds no task-specific
measurements, target projections, motion statistics or thresholds. The
reviewer's saved prompt is the only grading policy.

The evidence includes `interventions`, counted from the recorded tool calls.
The first launch is the first skill the agent executed. Every later launch
or `resume` is one intervention. The count also lists skill edits before and
after the first launch and the agent's tool calls after it. It carries no
threshold or score. The published review and the preliminary recap repeat it
on one line, so the next agent sees it with the review.

#### Review format

Both providers use the same `finish_review` tool. The reviewer submits a
summary and, when requested by the system prompt, an ordered JSON object
of grades. Each lowercase axis key has a numeric `score` or null for unknown,
a positive `out_of` scale, evidence, and optional advice in `recommendation`.
The server
checks the format, size and score range. It accepts summary-only reviews
and preserves the submitted scores and order. Historical reviews retain
their original marks and labels.

#### What Codex reviews

A fresh local Codex CLI process uses the real2sim MCP transport and the
signed-in Codex account. The model receives the episode timeline, attempts,
available outcome and telemetry summary. The outcome comes from the matched episode's `metrics.success` and label
source at review time. An unlabeled stop remains unscored. A later change to
the dashboard label does not rerun a review.

The reviewer can page through visible exchanges and executed skill source,
inspect images, list and sample every recorded full-rate sensor channel and
aligned frame column, and retrieve individual video frames. It can correlate
attempt timestamps with recorded samples. The CLI sends selected evidence to the model provider.
HTTP headers and private reasoning blocks are excluded. Treat recordings,
transcripts, code and notes as sensitive.

Evaluations record each depth stream requested by the policy in
`live_visualization/episode-NNNNNN/`. Each camera has a lossless FFV1 Matroska
file with unsigned 16-bit millimetres. Zero marks missing or out-of-range
pixels. The largest stored distance is 65,535 mm. The manifest pairs each
recording tick with the latest sample's original monotonic timestamp. A
slower or stalled camera repeats that timestamp. Check sample ages in
`read_stream` before using a depth image. The `frame` tool shows relative
brightness and `depth_patch` returns exact millimetres. Frozen trials expose
depth in metres at the selected attempt's starting frame. Images stay fixed
during simulation. Earlier episodes without depth files remain RGB-only.

The reviewer provides advice only. It cannot change a saved policy, simulation
or lesson. The acting agent decides which recommendations to pursue.
The worker replaces the preliminary recap in the read-only `system.last_review`
entry with the scores, evidence, recommendations and a brief recap. This entry
has a separate 24 KiB limit. The worker leaves out tool logs, source files and
saved lesson bodies. A late review cannot replace a newer episode’s recap.

The opening request includes up to three assessments for this scope, newest
first. The latest slot is `system.last_review`, which can be a preliminary
recap while grading is pending. The
other two are the preceding completed reviews in episode end-time order.
If grading finishes during a rollout, the next decision can pick up the full
review. Each version appears once per retained conversation window.

The worker indexes completed reviews with their scores
and executed skill revisions. Run `scripts/dfc-reflect --index-history` once
after upgrading to import earlier reviews with matching publication receipts.
This runs offline and leaves grades, memories and transcripts unchanged.
Use `experiments(axis="correctness", score=5)` to compare high-scoring runs,
then pass a returned launch ID to read the full review. Older runs may use the earlier Precision rubric. Episode numbers can
repeat across recordings. The launch ID identifies an individual run.

Codex can inspect saved skills and simulator projects. It has 20 minutes and
up to 12 read-only replays. A trial reconstructs an attempt's initial state
from the recording, calibrated inputs and pinned library and worker image.
The selected saved skill can differ from the revision used in the episode.
Only the isolated worker loads the saved sources. Replay cannot establish
real-world performance or safety.

The private directory `runtime/agent/reflections/<launch_id>/` stores
`status.json`, `evidence.json`, `summary.json` and, after a model responds,
`review.json` with feedback, tools and available usage.
During a Codex review, `trace.jsonl` stores public text and selected tool
references so partial progress remains visible after an interruption.
The worker saves the completed review and a receipt together. On restart,
it can finish saving a validated answer. It rejects requests to write lessons
or publish revisions, including in recovered answers. It never automatically
retries interrupted requests.

The separate `--live` API mode uses the decision environment and bundled agent
registry. It allows at most six requests for archived exchanges, images and
attempts, with charges based on token usage. It cannot change code.

On design-enabled connections, Opus and Astra use `Session.attach(path, memories="indexed")`.
The model receives the other saved keys in `memory_index`. Only requested note
bodies enter the conversation via `recall`. The Memories tab displays all saved notes.
The SDK retains `memories=True` for clients that need a full snapshot. With older
servers the decision client indexes that private snapshot locally before contacting
the model. Recalled notes can appear in the local transcript. Verify observations
against current readings. Never store credentials or commands.

Open **Agent Manager → Active run** (port 8505, or the dashboard's Agent Manager
button) to follow the session,
tool calls, check results and queued steps. When idle, Agent Manager lists
saved skills by profile. The controller context includes fields that the agent
can query but does not automatically receive.

**Active run** and **Agent** show the estimated USD cost of decision
requests across all attachments to the rollout. **Agent** also shows the
selected request's cost. Estimates use standard [Astra rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra),
[cache pricing](https://developers.openai.com/api/docs/guides/prompt-caching)
and [Opus rates](https://platform.claude.com/docs/en/about-claude/pricing).
Missing usage, unknown pricing or older recordings without cache counts produce
a partial estimate or an unavailable amount. Unclassified input uses the
ordinary rate. These estimates exclude Codex account usage, other agents and
account-specific adjustments.

**Agent Manager → Agent** shows the current or last local rollout.
Choose **Follow latest** to resume live updates.
Open **Episode context** here or in **Reviewer** for a past rollout. The viewer
loads the first recorded request for that launch, including the system prompt,
task, memory index and review as delivered, camera inputs, tool definitions and
recorded settings. Later steering, prompt edits and reconnects leave that snapshot
unchanged. Expand **Original input text** to inspect the exact task envelope.
The timeline displays the replies, any available reasoning summaries
and the tools the model called. Expand an action to inspect its arguments and result.
For recorded tool calls, the client requests a public **Decision note** explaining
what prompted the action and its intended outcome. The note appears above the
action and stays in the transcript. The client strips it before dispatch and
allows an otherwise valid tool call to proceed if the note is missing.
When available, **Reasoning tokens** counts the portion of the output token
total used for reasoning. A count can be present even when there is no summary.
For Astra, the decision client requests detailed summaries. Only public
summary text appears under **Reasoning summary**. Encrypted replay data stays
in the agent process. A tool call can arrive without a summary.
**View full summary** shows the complete recorded summary, nearby public
updates and related tool activity when available. The provider can still
return a short summary even when detailed summaries are requested.
Calls recorded without summaries still show the original actions and replies.
Follow the latest API request or select an earlier one by session and decision.
The selected response shows total input and output tokens, including counts
for cache reads and writes when the provider reports them. Incomplete tool
requests are marked separately.
Expand **Earlier messages** to see exactly which turns were replayed, including
tool calls and results. Expand **Tool definitions and request settings** for the
schemas. **JSON** shows Messages API bodies for Opus and the equivalent visible
conversation blocks and usage counts for Astra.
A local result is shown separately until it appears in a subsequent request.
Reconnecting starts another session in the same rollout. Earlier requests
remain available even when the agent drops them from its context window.

To steer a live, local continuous run, select **Follow latest** and type in
**Message agent** at the bottom. Press **Enter** or the arrow to send.
**Shift+Enter** inserts a line break. You can queue up to eight messages of
2,000 characters each. Anyone with access to this dashboard can steer the
attached agent. Messages are stored in the local transcript and sent
to the model as operator input. Sending a message does not create a memory.

**Queued** means the message is waiting locally. The agent gets the messages in order
on its next request, including between tool calls. After a text-only reply,
the client checks the inbox every 250 ms while the decision is open. It waits
locally without requesting another model response until a message arrives or
the host sends the next decision. Each decision keeps its original deadline.
If the client sees a new message just before submitting a choice or program,
it asks the model to reconsider first. **Received** means the model returned a response to the indicated request.
Check the reply and tool calls to see what it did. Steering cannot interrupt an
action already submitted. Use **Stop** to interrupt motion. Unsent messages
never carry over to a new attachment or episode. Pinned and archived requests
are read-only.

The client writes one SQLite file per launch under
`runtime/agent/transcripts/` next to the local socket. These files persist
on disk and can include source code, sensor readings and any images actually
sent. Anyone with dashboard access can view the current or last transcript.
HTTP headers and provider error bodies are excluded. Old runs without a
recording cannot be reconstructed from the controller log.

`dfc-agent attach` reports its model when connecting.
Custom clients can pass
`Session.attach(path, model="my-agent")` to identify themselves before the first
reply. Otherwise Agent Manager uses the model reported with a decision.

For individual skill checkpoints, remote models receive the question, choices
and checkpoint context. Add `--send-images` only
when the checkpoint images can be shared. Context can contain task data. Review it
before using a remote provider. Each call uses the supplied context, without automatic
provider fallback. A custom Python agent can manage its own history.

### Choose the next skill

```python
from dfc_policy_client import Session

with Session.attach("runtime/agent/agent.sock", model="my-agent") as session:
    for offer in session.events():
        # Use a reviewed decision function. Only the offered names are accepted.
        choice = decide(offer.data["context"], offer.data["images"], offer.data["choices"])
        offer.respond(choice, model="my-agent")
```

A skill name starts a fresh attempt. `resume` continues a suspended generator.
`hold` keeps the current target and asks again after ten seconds. The agent can
also leave an offer unanswered. Expiry keeps the last command held.
`session.cancel()` detaches the peer and leaves the rollout active.
The operator controls **Run** and **Stop**. The agent cannot end the rollout.

Custom clients can use the tools advertised in `offer.data.get("tools", [])`.
Before responding to a design-capable offer, this example saves and checks
a new generator supplied in `source`.

```python
saved = offer.tool("design", name="scan", source=source)
if saved.get("ok"):
    definition = offer.tool("inspect", skill="scan")
    report = offer.tool("check", choice="scan", rows=20)
```

To revise it, pass `revision=definition["revision"]` with the new source.
When `compose` is available and both names are offered, a client can save
`offer.tool("design", name="routine", steps=["scan", "place"])` for later.
To select that order directly, use `offer.respond(["scan", "place"])`.
The older `python`, source-based `check` and `run_program` interface remains
available to compatible clients. Opus and Astra see the tools advertised for this worker.

<a id="skill-banks-in-git"></a>

## Skill banks in git: agent profiles, snapshots and starting over

Everything the loop learns is in one bare git repository,
`runtime/agent/designs/bank.git`. A **bank** is what one agent profile has
learned for one task on one rig configuration, and it is a branch:
`<agent profile>/<task profile>`, such as `astra/jenga_reset`. Its tree is plain files:

```text
bank.json                  the scope: rig, task, arms, cameras, agent profile
skills.json                per skill: revision, summary, digest, steps or declaration
skills/<name>.py           the latest source of each program skill
notes.json                 the agent's and the reviewer's notes
reviews/<launch>.json      each reviewed run: scores, skills used, the review
receipts.json              which reviews have been applied
simulations.json           per simulation project: revision, summary, digest
simulations/<name>/...     its files
```

Each saved revision is one commit with a `Skill: <name> r<N>` (or
`Simulation:`) trailer; an earlier revision is read from the commit that saved
it. A review's skill edit, notes and receipt are a single commit. Another arm or
camera set of the same task is its own branch, `<agent>/<task>.<digest>`. The
coding worker's mailbox stays in `simulations.sqlite3`; it holds jobs, not
anything learned.

It is ordinary git, so the usual commands answer the usual questions:

```bash
G="git --git-dir runtime/agent/designs/bank.git"
$G branch                                             # every bank
$G log --stat astra/jenga_reset                       # how a bank grew
$G show astra/jenga_reset:skills/sweep.py             # a skill's source now
$G diff astra/jenga_reset claude/jenga_reset          # two agents on one task
$G diff <snapshot tag> astra/jenga_tower_bimanual     # what a loop changed
git clone runtime/agent/designs/bank.git ~/skill-bank # plain files to browse
```

Read with git as you like. Write only through the skill server, the Agent
Manager or `skill_bank`: they hold the store's lock and keep `skills.json` in
step with the files.

### Agent profiles

An agent profile is a name, an agent and that agent's banks. One profile is
active: runs attach its agent and read and grow only its branches. In the Agent
Manager's **Skill library** tab, the selector above the task list switches the
active profile, and the button beside it creates, renames and deletes profiles
and changes a profile's agent. Switching is refused while a run is in progress;
a run keeps the profile it started with. A profile is deleted only once it holds
nothing.

Profiles are `runtime/agent/profiles.json`. When it exists, it is the one place
that names the agent: an `agent` line in `auto-attach.yaml` is then refused. An
agent attached by hand still writes into the active profile's banks, so attach
the profile's own agent. A runtime without the file has no profiles: its banks
are the branches `unnamed/<task>`, and `auto-attach.yaml` names the agent.

```bash
python -m dual_flexiv_control.agent_profiles list
python -m dual_flexiv_control.agent_profiles create "Astra" --agent astra63
python -m dual_flexiv_control.agent_profiles activate astra
```

### Save a bank, start a task over, restore

Select the task under Tasks and open **Skill bank** (a saved skill's page has
the same button). It shows the active profile's bank of that task and the
task's snapshots from every profile:

- **Save a copy** tags the bank as a snapshot under a label.
- **Save and start fresh** tags it, then points the branch at a new, empty
  history. The next run of the task starts with no saved skill, note or review.
  Other tasks and other profiles are not touched.
- **Restore** points the branch at a snapshot, after tagging what is live. A
  snapshot of another profile's bank of the same task can be restored too; its
  history comes with it, so one agent can start from what another learned.

Nothing is deleted from the repository: the old history stays under its tag. A
change is refused while the task is running or one of its runs is still being
reviewed, since that review's notes would land in the new bank.

A snapshot is an annotated tag, `<agent>/<task>/<time>-<label>`. Its message
holds the label, the note, the platform commit and the commit of the `prompts`
branch that holds the operator prompts in force when it was saved.

The same from a shell, where `--from` copies a bank out of another runtime, such
as the one simulated episodes refined skills in:

```bash
python -m dual_flexiv_control.skill_bank list
python -m dual_flexiv_control.skill_bank save jenga_tower_bimanual --label "loop A"
python -m dual_flexiv_control.skill_bank save jenga_tower_bimanual --label "sim" --from outputs/sim-tower/runtime
python -m dual_flexiv_control.skill_bank fresh jenga_tower_bimanual --label "loop A"
python -m dual_flexiv_control.skill_bank restore <tag>
```

The skill server names the scope of a profile at `/profiles/<profile>/scope`.
`scripts/import_skill_store.py` is the one-off that turned the earlier SQLite
store and snapshot folders into this repository.

## Add a checkpoint to a reviewed skill

```python
yield from robot.handoff("Release verified")
# Recheck the scene and feedback here before issuing another target.
```

Use a checkpoint only where the current pose, grip and force cap can be held.
A fresh attempt inherits the command in `robot.target(side)` while
`robot.q(side)` reads new telemetry. Start from the inherited command. Use
`robot.action(..., gripper=...)` for explicit grip changes. A replacement
whose first row jumps, changes an inherited grip or changes its force cap is
refused before that row reaches the sender. On a motion abort, record the
phase and reason in `robot.results` and raise an exception. The host ends
the failed skill, clears the queue and holds the last command. The agent
receives the error and a fresh observation before choosing again. A skill
cannot suppress the next decision through a result field.

The profile fixes the arms, cameras, depth rates, parameter file and library
revision. Cross-task swaps require an explicitly shared `rollout_group` in
the catalogue. A profile's arguments apply to its namesake skill. Other skills
use their checked defaults and are omitted if required arguments are absent.
The [wooden policies](wooden-jenga.md) share a group. Each selection creates
a new attempt in the rollout report. A later Git commit applies on the next Run.

## Isolation and validation

The worker runs as UID 65534 with a read-only filesystem, private IPC, no network,
dropped capabilities, bounded memory, CPU, processes and temporary storage.
Use a rootless Docker context where available. The launcher uses the configured
local engine and does not change daemon settings. Only a disposable snapshot and a
private Unix socket are mounted. Offline jobs get no live descriptors. The live
backend passes only selected read-only ring descriptors. The host brokers
SAM3 and stereo calls and routes validated model requests to the arm owner.
The native controller receives a private model socket alongside its existing
telemetry handles. A model query never enters the command queue.
If a producer replaces a ring, the mapping stops updating and ages out.
Restart the episode after restoring the producer.

The controller and sender stay on the host. With `--worker-image dfc-policy:local`,
each attempt has a fresh worker. A suspended attempt keeps its worker until
resume, replacement or Stop. A Unix socket carries one requested row at a time.
Omit the worker flag for native execution. Both backends use the same rollout
and local decision socket.

```bash
DFC_TEST_WORKER_IMAGE=dfc-policy:local .venv/bin/python -m pytest -q -s \
  clients/dfc_skill_server/tests/test_isolated.py
```

The timing test measures host sender intervals and the delay from a completed worker
row to receipt. It uses synthetic rings. Before deploying, compare native and Docker
under full camera, perception and recording load, including controller tick gaps,
sensor age, late targets and rejected commands. Keep the hardware baseline until
those checks pass.
