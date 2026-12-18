# Simulation projects and local coding agents

A simulation is a named Python project with immutable revisions. A skill is a
program that controls the robot. The decision agent can run the same skill in
different simulations, or test several drafts against one version of a model.
The simulation library uses the same rig, profile, task, arm and camera scope
as [saved skills](agentic-policies.md#persistent-opus-sessions). Reconnecting or
starting a new episode preserves the projects and coding replies.

## Use a saved project

Each decision with library access includes the 16 most recently updated
projects in this scope, with the name, latest revision, digest and a short
summary. Opus is prompted to consult relevant projects before another attempt
and check historical layouts against live observations. Use `list_simulations`
to see older entries or retry a busy catalog. Selecting a saved scene still
requires naming the project in `simulate`.

These examples use a continuous design decision from the Python client.
The Claude tools take the same arguments.

```python
catalog = offer.tool("list_simulations")
print(catalog["simulations"], catalog["jobs"])

# Start an editable Jenga model with a known layout. Use all known supports.
saved = offer.tool("save_simulation", name="two_blocks", template="jenga",
                   blocks=[[0, 0, .015, 0], [0, 0, .045, 1, 0, 0, 0]],
                   summary="Fixed two-piece stack for regression tests")
print(offer.tool("inspect_simulation", name="two_blocks", filename="scene.json"))

# Omit choice and source for a preview. A skill revision and project revision
# are independent. The response identifies the project under report["project"].
report = offer.tool("simulate", simulation="two_blocks", revision=saved["revision"],
                    source="def run(robot):\n    yield from robot.hold(.1)", rows=10)
print(report["project"], report["simulation"])
```

- Omitting `revision` when reading or running selects the latest revision.
  Supply the current revision for every update. Stale saves fail.
- Every `simulate` call captures new robot observations. Pinning the project
  freezes code and assets. The Jenga template uses explicit trial `blocks`
  first, a saved `scene.json` second, and fresh static detection otherwise.
  A historical scene may differ from the physical table. Check the registration,
  supports and block count before interpreting any result.
- For Jenga, each pose is `[u, v, h_center, yaw]` or
  `[u, v, h_center, qw, qx, qy, qz]` in tabletop metres and radians with a unit
  quaternion. Pass up to 64 poses. An explicit empty list means an empty table.
  The named Jenga project uses the local URDF dynamics model. The calibrated
  [built-in preview](real2sim.md#agent-tool) remains available without a
  simulation name on supported Jenga profiles.
- Use `template="empty"` for an ideal joint tracker without contacts. Other
  tasks need an explicit simulation name. The project defines the world and
  physics. Choosing a profile does not reconstruct an arbitrary scene.

## Ask Codex or Fable to develop the project

Use the same checkout as the skill service. The
[worker build and service settings](agentic-policies.md#persistent-opus-sessions)
must include the project-capable image. Start the local coding worker before
the next decision offer. It resolves the same image digest as the service.

```sh
scripts/dfc-simulation-coder --agents codex --jobs 2
```

This authorizes **up to two paid coding requests** from design agents across
profiles on this runtime. The worker accepts one job at a time. It advertises
`develop_simulation` while a slot is available. Use `--agents codex fable`
to let the decision agent pick either installed CLI. Codex uses its account
limits. Fable runs through Claude Code with `ANTHROPIC_API_KEY` and a per-job
`--budget-usd` cap, default $0.50. The worker defaults to one job, six total
replays and scratch experiments per job, a 480-second CLI timeout, and a
one-hour wait per job. Use `--help` for the options. Stopping the worker
prevents new jobs. A restarted worker never picks up an earlier slot.

**Data sharing** includes project source and assets, instructions, recent
project exchanges, optional skill source and diagnostics. Scratch Python can
inspect the captured sensor snapshot. A result or error can expose that data
to the coding provider and the decision agent. Only enable a worker on a
runtime whose data you are authorized to share.

```python
request = offer.tool("develop_simulation", name="two_blocks", revision=1,
                     agent="codex", instruction="Measure lateral drift and report it in mm.",
                     source="def run(robot):\n    yield from robot.hold(.5)")
reply = offer.tool("simulation_job", job_id=request["job_id"], wait_s=10)
if reply["status"] == "completed":
    print(reply["summary"], reply["diagnostics"])
    revision = reply["revision"]
    report = offer.tool("simulate", simulation="two_blocks", revision=revision)
    follow_up = offer.tool("develop_simulation", name="two_blocks", revision=revision,
                           agent="codex", instruction="Explain the drift and test a smaller timestep.")
```

`develop_simulation` returns immediately after saving the frozen inputs and
request locally. Use `simulation_job` again if the job is queued or running.
Each poll can wait up to 15 seconds. A decision timeout or the end of the
episode does not cancel the separate coding job. Recover its ID with
`list_simulations` on a later decision. Failed jobs include an error.
The last four completed instruction and reply pairs for that project
accompany a follow-up in a fresh CLI session. The worker never resumes a personal chat.
For a new project omit `revision` and choose a template. Blocks supplied to
`develop_simulation` are trial inputs. To keep a layout across trials, save it
in the project first or ask the coding agent to include it as an asset.

The local coding agent can read, create, edit and delete project files,
run scratch Python and replay the trial through its private MCP tools.
Each experiment starts in a fresh network-disabled container on the same
frozen snapshot. An optional skill runs before the experiment.
A new or changed project must pass a replay of its final code before publication.
A question can return an answer about the unchanged base revision.
A successful preview means the model initialized. A successful replay
means the requested trial ran. Use the separate [system identification
workflow](sysid.md) for held-out replay accuracy against measured data.

## Project interface

`save_simulation(name, summary, files, revision=...)` takes the complete map
of basenames to UTF-8 text. A save creates a revision without executing it.
Using a template instead of files replaces the whole project. The limits are
32 files and 256 KiB total, with extensions py, json, txt, xml, obj or csv.
Use package-relative imports and read assets beside `__file__`.

The entry point in `simulator.py` is `build(rig, obs, held, blocks, sensors)`.
Return an object with `advance(commands, robot, obs)` and `metrics()`.
The latter returns a small JSON dictionary. Optional `image()` supplies
an RGB preview and `query(side, request)` handles numerical model requests.
Call `docs(topic="simulation_project")` for stream and state conventions.
Available dependencies are those in the pinned worker image.

The service stores projects, replies and temporary job inputs in
`runtime/agent/designs/simulations.sqlite3`. Completing a job atomically
publishes its reply and any new revision, and releases its snapshot.
An abandoned queue slot expires after 90 seconds and a running job after
one hour. The next queue or status check reclaims expired snapshots.
Simulator code executes only in the disposable worker. It gets no live
sensor stream, host model calls or robot command channel. Its output is
untrusted and cannot authorize motion or add a skill to the execution queue.
