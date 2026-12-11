# dfc-skill-server

Launches skills from the skill library (`~/cijntje-skills`) on the arms. It works like a
pi0.5 policy server: it listens, the control service connects to it when a person
presses **▶ Run** in the dashboard, and every joint target it sends passes the
control service's gates (well-formed, fresh, jump guard, workspace gate). It never
starts motion on its own and has no route that does.

Design: the Claude Docs doc "DFC Skill Server — Design".

## What it runs

Only skills **committed** to the library repository. A file lists the skills a person
may launch in a `LAUNCH` dict (see `src/dfc_skill_server/catalog.py` for the fields):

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

In the dashboard, choose **skills** in the Run row (or **auto**, when the task's policy
endpoint is this server). The **Skill** row under it lists the launchable skills,
the library commit, an argument form for the values a person sets, and how
often each skill succeeded. Choosing a skill moves nothing and switches the Task row to
the skill's task. ▶ Run sends the skill and its arguments to the session daemon,
which checks them with the server before any arm moves.

## Protocol (port 28100)

Websocket, msgpack, the same framing as the openpi servers:

1. The server sends a metadata frame first: `serving_backend: "dfc-skill-server"`,
   `protocol: 1`, `library {repo, commit, short, dirty, branch, error}`,
   `catalog_digest`, `skills`, `busy`. The `skills` policy profile matches it
   automatically (`server_match` in `conf/policy/skills.yaml`).
2. `check {skill, arguments}` → `resolved {skill, arguments, commit, needs}` or
   `refused {reason}`. The daemon sends this when a run starts. `needs` carries the
   task, sides, cameras and perception streams.
3. `hello` (the control service's stream hello, plus `skill`, `arguments`, `commit`) →
   `accept {run_id}` or `refused`. The server refuses if HEAD moved since the check.
4. `start {origin, t_ns}`, then the server pushes `target` and `progress` and
   ends with `done`. The control service sends `status` and `end`. When the skill
   raised, or the run broke off on the server's side (stale telemetry, a rejected
   target, the server shutting down), `done` carries `error`: the control service
   then reports the run as failed with it (`last_outcome.outcome: failed`), not
   as a finished eval. A skill run that ends without `done` (the server
   disconnects, goes silent, or the run's time limit cuts the skill off) is
   failed too; the operator's stop is not. A failed run's episode is saved and
   marked (`rollout.failed: true`, `rollout.failure`), with no success label
   unless the operator gives one.

HTTP GET on the same port (read-only): `/`, `/status`, `/catalog`,
`/skills/<name>/source`, `/runs?skill=&limit=`.

## Records

`runtime/skill_runs/ledger.jsonl` gets one line per run (skill, commit, arguments,
success, status, error, dry run), and `runtime/skill_runs/<run_id>/` the run's
report. The catalog's per-skill record (`3 of 5 succeeded (2 of 2 at this commit)`)
is read from it. Dry runs are counted apart.

## Tests

```bash
W=$PWD; PYTHONPATH=$W/src:$W/clients/dfc_policy_client/src:$W/clients/dfc_skill_server/src \
  /home/flexiv/dual-flexiv-control/.venv/bin/python -m pytest -q clients/dfc_skill_server/tests
```

They run the real control-service gateway against the server on a throwaway skill
repository. The robot side is a stand-in. `tests/test_skill_panel.py` (dashboard
venv) and `tests/test_skill_launch.py` cover the dashboard and daemon ends.
