# dfc-agent

Save **Agent Manager → Agent → System prompt** before using a model. Every
attachment reads `system_prompt.txt` beside the decision socket. The direct
runner reads `agent/system_prompt.txt` under its runtime directory. Both use
the saved text verbatim for the session. Human decisions require no prompt.

From the DFC checkout, `dfc-agent attach --agent fable` resolves the
[alias registry](src/dfc_agent/agents.yaml) in the agent process. The registry
contains environment variable names only for credentials. For automatic
startup on Run, see [automatic attachment](../../docs/agentic-policies.md#automatic-attachment).

Use [dfc-agent attach](../../docs/agentic-policies.md#attach-a-decision-agent) to answer checkpoints in an operator-started skill with a human, Anthropic model or OpenAI model. Use [the Docker sandbox](../../docs/agentic-policies.md#build-and-inspect) for offline development. The direct program loop below uses its own Python environment and does not isolate generated programs.

Use `dfc-agent attach --agent astra63` for GPT-6.3 Astra or `--agent opus`
for Claude Opus. They share the same
[local conversation and tools](../../docs/agentic-policies.md#persistent-opus-and-astra-sessions).
The bundled Astra aliases use `OPENAI_API_KEY` or the
[private DFC key file](../../docs/agentic-policies.md#attach-a-decision-agent).

The process replays recent history on sequential API requests. Reconnecting
starts a new conversation. With an agent image configured on the skill server,
the agent can `design` persistent skills, `inspect` skill source or live sensor data,
read API documentation via `docs`, `check` a frozen snapshot and `choose` a
skill or sequence. On calibrated Jenga profiles, [`simulate`](../../docs/real2sim.md#agent-tool)
previews a scene or runs a saved skill or draft offline. The agent can also choose `hold` or `resume` when offered.
The operator can end the episode with Stop.

## Persistent simulations

See [simulation projects](../../docs/simulation-projects.md) to save code and assets,
run a specific revision and ask a local Codex or Claude Code worker for edits.
The two-way workflow can return a reply during the current decision.

## Queue an offline force replay

To let Opus or Astra flag a contact force discrepancy during a continuous, design-enabled
rollout, attach from the DFC checkout with
`dfc-agent attach --agent astra63 --sysid-outbox runtime/agent/sysid-outbox`.
Without this flag the tool is absent.

`queue_sysid(focus, hypothesis)` writes one local JSON file with the format
version, launch ID, decision ID, focus and a short physical hypothesis. Focus
can be `impact`, `release`, `sliding` or `general`. The request leaves the
decision open. It starts no job, selects no skill and sends no robot commands.

After the episode ends, review the file and run
`scripts/dfc sysid brief --handoff <request.json>` for a local preview.
Running `scripts/dfc sysid compare --handoff <request.json>` sends the focus
and training summaries to model providers. The hypothesis stays local to
the handoff unless you explicitly include `--share-hypothesis`.

For a single automatic comparison, start
`scripts/dfc sysid --wait-for-opus runtime/agent/sysid-outbox compare`
before attaching. The listener ignores old requests, waits for a new request
and its final rollout report, calls Codex and Fable, then exits. Provider
usage may incur charges. See the [handoff guide](../../docs/sysid.md#hand-off-an-opus-observation)
for budgets, privacy and snapshot selection.

Use `code` in place of `compare` to authorize [direct Python simulator
edits](../../docs/sysid.md#let-codex-and-fable-edit-simulator-source) in private
copies. This also shares simulator source and potentially training examples
with the providers. Coding sessions use Docker for experiments and replays.
The original simulator stays unchanged.

## Legacy program loop

An agent layer for dual-flexiv-control. You give a task in plain language; a
model writes a `run(robot)` program for it, the program is checked offline, you
start an eval run to execute it, and the model revises the program from what
happened.

It is a separate program. The control service does not import it and it never
starts motion: a program reaches the arm only through the `stream` policy, in a
run that a person starts.

```
task ──> model writes program_01.py
            │
            ▼
        offline check ──fails──> model gets the failure, writes the next program
            │ passes
            ▼
        waits for you to start a stream eval        <- the only step that moves the arm
            │
            ▼
        runs it as its own stream client
            │
            ▼
        model gets the report + before/after frames ──> next program, or DONE
```

## Run it

It needs an environment that can import `dual_flexiv_control` (for the program
library: `policy/code.py`, `tools/`) and the `anthropic` package. One way that
leaves the control service's environment untouched is a second environment with
only `anthropic` in it, borrowing the rest:

```bash
uv venv --python 3.12 ~/dfc-agent/venv
```

```bash
uv pip install --python ~/dfc-agent/venv/bin/python anthropic
```

```bash
cd ~/dual-flexiv-control/.claude/worktrees/stream-policy
export PYTHONPATH=$PWD/src:$PWD/clients/dfc_policy_client/src:$PWD/clients/dfc_program_server/src:$PWD/clients/dfc_agent/src:$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
```

Credentials are read by the SDK: `ant auth login`, or `ANTHROPIC_API_KEY`.

With the dashboard up:

```bash
~/dfc-agent/venv/bin/python -m dfc_agent.cli "Put the orange sponge in the front-right compartment" \
    --rig right_wrist --sides right --task pick_orange_sponge_to_box \
    --parameters runtime/calibrations/pick_orange_sponge_to_box.parameters.json \
    --example pick_orange_sponge
```

It prints the path of each program it writes. When one passes the offline check
it waits for a run: read the program, then start an eval with the **stream** policy
in the dashboard (or start it as a dry run first). Ctrl-C stops the agent without a
run. After the run the model either writes the next program or ends with
`DONE: success` / `DONE: failure`. A program the agent writes never joins the skill
library on its own: a person adds it with `dfc-agent-skills accept`.

`--runner server` is retired (2026-12-10). The program server it used was replaced
by the [skill server](../dfc_skill_server/README.md), which owns continuous rollouts. The agent still imports `execute` and `rig` from
`clients/dfc_program_server/src`, so that folder stays on its PYTHONPATH.

`--task` names the task you will start the eval with (default `default`). An
eval first moves the arm to that task's home pose (`collection.start_qpos`,
unless `eval.move_to_home` is off), so every program starts there: the model is
told so and the offline check starts from that pose. If the run turns out to
have started somewhere else, the agent says so and uses what the service
reported from then on.

Programs also read the arm's external force estimate, `robot.wrench(side)`, when
the session publishes `<side>/wrench_world`; in the offline check it stays at
its value when the check started.

`--check-only` stops after the first program that passes the offline check and
never waits for a run. `dfc-agent --help` lists the rest (model, effort, limits,
camera streams, perception tool URLs).

## What is saved

Each session gets a directory under `~/dfc-agent/sessions/` (`--out`):

| File | Contents |
|---|---|
| `task.txt`, `system_prompt.md`, `transcript.jsonl` | what the model was asked and what it said |
| `scene.<camera>.jpg` | the scene when the session started |
| `program_NN.py` | every program the model wrote, in order |
| `program_NN.notes.md` | what the model wrote around the program for the operator (also printed before the run prompt) |
| `program_NN.check.json` | its offline check: passed or the failure, rows, peak joint speed, `robot.results` |
| `program_NN.run.json` | its run: error, rows sent, measured joints before/after, the service's accepted/rejected/late counts, `robot.results` |
| `program_NN.run.before.<camera>.jpg`, `...after...` | camera frames around the run |
| `final.py` | the last program that ran, if the model's verdict was success |
| `outcome.json` | `success`, `failure`, `checked`, `gave_up` or `stopped`, with the reason and the skill library digest |

A saved program is an ordinary `run(robot)` program: it can be run again without
the agent or a model through `examples/run_code_policy_stream.py`.

## The offline check

Before any run, the program is executed to completion with no robot. The arm
starts at the task's home pose (or where it is, if the task has none) and is
assumed to reach every target exactly; camera frames are the live ones from when
the check starts and do not change; perception tools are really called. It fails
if the program does not load, raises, leaves the joint limits of the arm model,
moves a joint faster than `--max-joint-vel` (default 1.0 rad/s), or is still
commanding after `--max-seconds`.

It shows that a program is well formed and within limits. It does not show that
the program does the task, and it does not check for collisions.

## The skill library

Programs can call the shared, reviewed functions of the skill library as
`skills.<name>`: stereo perception, top-face fitting, top-down grasps and their
plans, row generators that hold, follow a plan or ramp the gripper, and one
round of Jenga (`skills.jenga_round`, see `docs/jenga-take-block.md`). The
model gets their source as part of its API reference and is told to build on
them. One library is loaded per session (`--skills DIR` picks another), so the
offline check and the runs mean the same thing throughout; its digest goes into
`outcome.json`.

`dfc-agent-skills` grows the library from programs that worked, after CaP-X:

```bash
dfc-agent-skills propose [--builtins] [--program FILE]   # candidates + report.md
```

```bash
dfc-agent-skills accept ~/dfc-agent/skill_candidates/<time>/<file>.py
```

`propose` reads the `final.py` of every session whose verdict was success (and
the built-in programs with `--builtins`), asks the model for task-agnostic skill
files, checks that each loads next to the library, and writes them with a report
under `~/dfc-agent/skill_candidates/`. It never writes to the library. `accept`
is the human step: it re-checks the file and copies it into
the skill library's own repository (`~/cijntje-skills/skills`), to test and commit
there. `check FILE` and `list` are also there. See `docs/skill-library.md`.

## What it does not do

- It does not check collisions. The service's own guards (jump guard, workspace
  box, joint limits) still apply during a run.
- It does not judge success itself: the verdict is the model's reading of the
  frames and the report. The episode is recorded with no success label unless
  the run failed.
- Nothing is carried from one session to the next automatically. What carries
  over is the skill library, which grows only through `dfc-agent-skills accept`.
- Objects are not reset between runs; only the arm goes back to home.

## Tests

```bash
cd clients/dfc_agent && PYTHONPATH=$PWD/../../src:$PWD/../dfc_policy_client/src:$PWD/src \
    ../../../../../.venv/bin/python -m pytest tests -q -p no:cacheprovider
```

`tests/test_skills.py` covers the skill library in the loop and
`dfc-agent-skills` with a scripted model. `tests/test_agent.py` uses fakes for the session's streams and the eval run, and
a scripted model. `tests/test_e2e_sim.py` (marked `slow`, about 10 s) starts the
real control service in simulation and has the loop drive a run through the real
stream policy and policy client.
