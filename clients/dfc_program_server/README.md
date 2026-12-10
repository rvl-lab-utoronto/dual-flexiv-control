# dfc-program-server

A long-running process that holds the program library and the skill library and
runs one chosen entry each time a person starts a **stream** eval. The
dashboard's Program row (under the Run row, shown for stream policies) and
the agent talk to it over a localhost HTTP API.

It is a separate process, like every policy. The control service does not
import it, and the dashboard never starts, restarts or signals it (it is a user
service that starts with the session). It never
starts motion: arming an entry and running a preflight move nothing. An entry
reaches the arm only through the stream gateway, in a run that a person starts
with ▶ Run. The service's gates (workspace, jump guard, target validation)
check every target, as for any stream program.

```
idle ──Arm──> armed ──a person starts a stream eval──> running ──run ends──> armed
  ^             │                                                              │
  └──Disarm─────┘<─────────────────────────────────────────────Disarm──────────┘
```

## Running it

It runs all the time as the boot-enabled user service `dfc-program-server`
(`~/.config/systemd/user/dfc-program-server.service`, `WantedBy=default.target`,
`Restart=on-failure`): it starts with the user session and comes back if it
crashes. Idle, it holds the catalog and waits; loading a program moves nothing.

```bash
clients/dfc_program_server/serve.sh start
```

```bash
clients/dfc_program_server/serve.sh status
```

It listens on `127.0.0.1:28100`, runs the live rig's tree (the
`nicegui-dashboard` worktree, set in the unit file) with the main checkout's venv
(it needs `dual_flexiv_control` and nothing more). Its log is
`runtime/program_server/server.log`. `serve.sh stop` stops it until the next
`start` or login. `start` restarts it, which is how it picks up code changes.
The user has no linger, so "boot" means the desktop login after a boot. `Reload` in the panel
re-reads programs and skills without a restart.

`python -m dfc_program_server --help` lists the options: runtime directory,
port, rig, default arms, extra program folders, perception tool URLs, rate and
joint speed limit.

## What it lists

- **Programs**: `run(robot)` files in `src/dual_flexiv_control/policy/programs/`,
  `runtime/programs/` and any `--program-dir`.
- **Skill entries**: skill library functions with an `ENTRY` declaration next
  to them.
- **Submitted programs**: what the agent sent. They are kept under
  `runtime/program_server/submitted/` and never join either library. Only
  `dfc-agent accept` adds to the skill library, and only when a person runs it.

A program without an `ENTRY` is still listed and runnable, with no task, policy
or success check.

## Declaring an entry

`ENTRY` is a literal dict, read without running the file:

```python
ENTRY = {"jenga_take_block": {
    "summary": "Find a loose block by force and take it out (one arm)",
    "task": "jenga_take_block",        # refuse a run of another task (config name)
    "policy": "stream",                # listed only for evals of this policy
    "sides": ["right"],                # the arms it drives (else parameters' side, else --sides)
    "parameters_file": "jenga_take_block",  # runtime/calibrations/<name>.parameters.json
    "success_status": ["removed"],     # a results "status" that counts as success
    "arguments": {
        "max_attempts": {"type": "int", "default": 4, "min": 1, "max": 8,
                         "key": "jenga.max_attempts", "doc": "Blocks to poke before giving up"},
    },
}}
```

An argument comes from one of three places:

| Spec | Source |
|---|---|
| `{"type": "int"\|"float"\|"bool"\|"str"\|"choice", ...}` | The operator, in the panel. Optional fields: `min`, `max`, `default`, `unit`, `choices`, `doc`. |
| `{"from": "literal", "value": ...}` | Fixed in the declaration. |
| `{"from": "parameters", "key": "a.b"}` | The parameters file. `"*"` passes the whole file. Skills only. |

For a **program**, each operator value is written into `robot.parameters` at its
`key` (default: its name). If the operator leaves a value alone, the parameters
file's value is kept, and the default is used only when the file has none. Both
are range-checked.

For a **skill**, the server writes a small wrapper program that calls
`skills.<name>(robot, **arguments)`. The function must be a generator, and every
argument it requires must be declared.

A declaration with a mistake does not stop the server. It is listed under
"catalog" problems in the panel and in `/status`.

`skills.jenga_best_round` takes callables (`look`, `observe`) that no declaration
can supply, so Jenga is offered through its programs. `jenga_take_block` declares
its `jenga.*` options as arguments.

## A run

When a stream eval connects, the server checks that the armed entry's task,
policy and arms match the eval. If they don't, it ends the episode before
sending any target, and the panel shows why. Otherwise it runs the entry, and the
dashboard shows its status counts, results and log. **Cancel run** ends the
program and the episode, and the episode is saved.

The server tells the service which entry it is running, with its arguments and
parameters file. The recording keeps that under `policy.server.stream.program_entry`
in the episode metadata. All runs of a policy go to one dataset.

Each run is saved under `runtime/program_runs/<run_id>/`: `report.json`
(entry, arguments, results, status counts, joint positions before and after,
success), `source.py`, `log.txt` and before/after camera frames.

**Preflight** runs the armed entry on the live scene with the arm still, up to
its first target. Perception, planning and argument use are all checked, and
nothing is sent to the arm. `{"full": true}` over HTTP runs the whole program
offline, as the agent's check does.

If ▶ Eval is pressed with nothing armed, a stream eval waits for a program you
start yourself, as before. The panel says so.

## HTTP API

All routes are on `127.0.0.1` only and take and return JSON.

| Route | |
|---|---|
| `GET /status` | State, selection, current run, last run, catalog problems, log position. |
| `GET /catalog` | Every entry with its arguments. |
| `GET /log?since=N` | Log lines after sequence number `N`. |
| `GET /runs/<run_id>` | A saved run report. |
| `POST /select` | `{"entry", "arguments", "parameters_file", "sides"}`: arm an entry. |
| `POST /deselect` | Disarm. |
| `POST /preflight` | `{"full": false}` |
| `POST /cancel` | End the running program and its episode. |
| `POST /programs` | `{"name", "source"}`: submit a program (the agent). |
| `POST /reload` | Re-read programs and skills. |

Errors: 400 for a bad entry or argument, 409 when the state refuses the request
(for example, arming during a run), 404 for an unknown route or run.

## Tests

```bash
W=$PWD; PYTHONPATH=$W/src:$W/clients/dfc_policy_client/src:$W/clients/dfc_program_server/src:$W/clients/dfc_program_server/tests .venv/bin/python -m pytest clients/dfc_program_server/tests
```

`test_e2e_sim.py` (marked `slow`) starts the control service in simulation. It
arms an entry over HTTP, runs a preflight, starts the eval through the session
socket, and checks that the simulated arm moved and that the recording names
the entry. Simulation proves the plumbing only: the arm tracks targets
perfectly, the cameras are synthetic, and there is no contact or force.
