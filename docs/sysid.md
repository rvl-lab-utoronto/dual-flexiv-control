# Simulator calibration with a local agent

Run `scripts/dfc sysid` from the DFC checkout with the [real2sim dependencies and a staged Jenga snapshot](real2sim.md#run-on-the-collection-host). The same entry point is available as `python -m dual_flexiv_control.real2sim.sysid`. No controller, robot, Studio service, or model account is needed for local fitting.

## Let Codex and Fable edit simulator source

Use `code` to give each agent its own copy of the current Python simulator. Both start from the exact same files, including uncommitted changes. The host builds a private directory for each session. It never checks out branches, changes the original simulator, installs a patch or connects to a robot.

From the checkout, preview the prompt, tool schemas, source and baseline training diagnostics locally. The preview runs the unmodified baseline in Docker without calling either provider.

```sh
scripts/dfc sysid code --preview
scripts/dfc sysid --task tower code --preview
```

**Live coding sends the editable simulator source and tool feedback to the model providers and can incur charges.** Experiments can access training examples. The prompt asks agents to return aggregates, but experiment outputs and error messages can include training data. Use a dataset and source you can share with both providers. The host withholds validation labels, test recordings, participant identities and the other agent's work. No personal chat history is resumed.

```sh
scripts/dfc sysid code --budget 3 --experiments 2 --budget-usd 1.00
scripts/dfc sysid --task tower code --agents codex fable --budget 3
```

* `compliant` is the default. Both sessions start from [compliant.py](../src/dual_flexiv_control/real2sim/candidates/compliant.py). The editable functions are `fit(train)` and `rollout(data, scalars, dt, n_steps)`. Each training score holds out one entire recording session at a time in a fresh worker. Validation refits on all training contacts. The primary error is wrist-force MAE in N over 16 samples at 15 Hz.
* `tower` starts from [scene.py](../src/dual_flexiv_control/real2sim/scene.py). Agents can edit MuJoCo XML generation, dynamics and replay. The worker returns block poses. Host code checks these and measures final protrusion MAE in mm against camera labels. The input includes prescribed finger motion and scene geometry. No camera measurements are sent to scored workers.
* Both tasks allow new Python modules, physical models, solvers and fitting routines within the installed runtime. File names are flat, so import helper modules by name. Review package imports and dependencies before using a patch in DFC. A good replay score does not establish physical validity, causality or real robot performance. Inspect the source for leakage, future motion dependence and brittle assumptions. Keep a separate test set for final evaluation.

### How the agents work

The [session driver](../src/dual_flexiv_control/real2sim/sysid/code_agents.py) runs one [Codex CLI](https://developers.openai.com/codex/mcp/) session and one [Claude Code](https://code.claude.com/docs/en/cli-reference) session sequentially. The session persists across experiments and edits within the match. Use `--agents codex` or `--agents fable` for one participant. Codex uses its CLI default model or `--codex-model`. Fable uses `claude-fable-5-2` and Claude Code bare mode with `ANTHROPIC_API_KEY` in the launch environment. Both clients need local CLI support for the flags used by the driver.

The session gets five local [MCP tools](../src/dual_flexiv_control/real2sim/sysid/code_mcp.py). The host provides no general shell or repository browser.

| Tool | Effect |
| --- | --- |
| `status()` | List workspace files, remaining calls and best training score. |
| `read_source(filename)` | Inspect current Python source in that agent's workspace. |
| `edit_source(filename, text, old?)` | Create or overwrite a module, or replace one exact substring. |
| `run_experiment(program)` | Run arbitrary Python on training data in an isolated scratch worker and return a small JSON result. |
| `replay()` | Freeze the current revision, run the host's fixed training protocol, and return metrics and residual diagnostics. |

Each participant has the same limits. `--budget` defaults to three distinct scored revisions. Runtime failures consume a revision, while duplicates and unchanged baselines are rejected. `--experiments` defaults to two scratch runs. These are limits on external replay and experiment calls. Internal optimizer iterations are bounded by runtime and resources. `--timeout-s` defaults to 480 seconds per CLI session, and `--worker-timeout-s` to 120 seconds per container. `--budget-usd` sets the Claude CLI cap for the **whole coding session**, default $0.50. Codex uses normal account limits. Agents may finish early.

Only the local host accesses Docker. It resolves `--image` (default `dfc-policy:agent`) once to a local image ID. Use a trusted image containing Python, NumPy, SciPy and MuJoCo and no confidential data. The [worker launcher](../src/dual_flexiv_control/real2sim/sysid/codebox.py) sends source and inputs through standard input. Each invocation starts a new network-disabled, unprivileged container with a read-only root, temporary scratch space, no host mounts, two CPUs and 2 GB of memory. Candidate Python runs only inside the container. Output is bounded JSON. Docker access and local Unix sockets are required. There is no automatic fallback to host execution.

### Review and reproduce a match

The host selects the lowest training MAE for each participant, with RMSE as the tiebreaker. After all sessions close, the host evaluates only the selected revisions and unchanged reference on validation. The ranking uses validation MAE then RMSE. The separate `improved` flag also requires no regression in RMSE or peak MAE where applicable. Provider failure or a missing valid candidate makes the comparison incomplete and suppresses ranking.

The returned `folder` is under `outputs/real2sim/sysid/<task>/coding/`. Review `comparison.json`, `prompt.txt`, each agent's `session.json`, and the separate `experiment-*` and `trial-*` directories. The agent's last edit is in `work/`. The training winner is in `selected/`, with a repository-relative `changes.patch` and `val.npz`. Treat all agent-generated files as untrusted, including scripts saved for review. To replay the selected source and recheck the metrics, ranking and patch locally, use the same code, image and snapshot. Supply `--snapshot` before the subcommand if the current snapshot has changed.

```sh
scripts/dfc sysid code-verify outputs/real2sim/sysid/compliant/coding/match-EXAMPLE
```

For an Opus-triggered coding session, use `code --handoff <request.json>` or arm the one-shot listener with `scripts/dfc sysid --wait-for-opus runtime/agent/sysid-outbox code --budget 3 --budget-usd 1.00`. See [Opus handoff](#hand-off-an-opus-observation) for how to attach and what is shared. This is an explicit authorization to start paid coding sessions after a matching rollout ends.

## Compare Codex and Fable using equations

The model-design loop lets an agent change the contact law itself. It chooses equations, state updates, parameters and bounds, readout, training loss and optimizer. The host fixes the inputs, sample order, train and validation split, score and evaluation allowance. Nothing installs a winning model or changes the active simulator.

Run `brief` locally to see the first JSON request and reply schema. **`compare` contacts both providers by default and can incur charges.** It uses the logged-in [Codex CLI](https://developers.openai.com/codex/noninteractive/) and [Claude Code CLI](https://code.claude.com/docs/en/headless) with fresh sessions for each round. It requires recent CLIs supporting the flags in [codex.py](../src/dual_flexiv_control/real2sim/sysid/codex.py) and [claude.py](../src/dual_flexiv_control/real2sim/sysid/claude.py).

```sh
scripts/dfc sysid brief
scripts/dfc sysid compare --rounds 2 --budget 24 --budget-usd 0.50
scripts/dfc sysid verify <comparison-folder>
```

* `brief` and `compare` default to `--task compliant`. Both agents start with the same reference, training diagnostics and equation language. Round two includes each agent's own prior proposal, fitted values and training feedback. Neither sees the other's proposals or validation data. Run just one with `--agents codex` or `--agents fable`. Codex uses the CLI default unless you pass `--codex-model`. Fable uses `claude-fable-5-2`.
* The default is two proposals per agent. `--budget` limits training evaluations **per proposal**, including the initial guess. Defaults are 24 for force and 3 for tower. Both agents get the same random seed plus the zero-based round index. `--budget-usd` sets the Claude CLI cap per request. Codex uses normal account limits. `--timeout-s` defaults to 180 per call. An invalid proposal consumes a round. A provider error stops calls for that agent, preserves any results, and suppresses the ranking.
* The host interprets a [small arithmetic language](../src/dual_flexiv_control/real2sim/sysid/equations.py). It supports state, conditionals and nonlinear functions. It has no file, process, network, future force or label access. A proposal cannot run arbitrary Python, change the solver implementation or redefine the comparison metric.
* For wrist force, `direct` predicts one value per sample. With `ridge`, the agent designs up to 16 features. The host fits weights on all but one training session and predicts the excluded session, rotating through all training sessions. This requires at least two identified training sessions. The selected model fits its final weights on all training sessions. `--task force` changes the starting reference to the simple spring and slider.
* For physical block motion, use `scripts/dfc sysid --task tower brief` or `scripts/dfc sysid --task tower compare`. The agent defines a per-block law for sliding friction, contact time and damping. The host builds MuJoCo XML, replays the prescribed motion and measures final camera protrusion error in mm. Allow more time for the replays than for force prediction.
* The inner loss can be MAE, RMSE or, for force, peak MAE. Selection across proposals always uses training MAE, with RMSE breaking ties. Once all agents finish, their selections and the unchanged reference are scored on validation. The ranking uses validation MAE then RMSE. `improved` additionally requires no regression in RMSE or peak MAE relative to the reference. Repeating matches on the same validation set can overfit it. Test data stays unused.

Each run creates a private directory in `outputs/real2sim/sysid/<task>/comparisons/`. Inspect `brief.json`, `settings.json`, each agent's `round-*.json` with the complete search history, `selected.json`, `val.npz`, exported models, and `comparison.json`. The scores are for the task and snapshot shown. Keep the original snapshot and code for verification. `verify` recomputes predictions and validation metrics for the listed selections locally. It checks numerical reproducibility, not the authenticity of the files.

To test your own candidate or rerun both searches offline, pass `compare --submissions proposals.json`. The file is a JSON object mapping simple entrant names to equally long lists of proposals matching the schema in `brief`. Use the same `--rounds`, `--budget`, `--seed`, task and snapshot. For example, after a successful two-round run with default options, extract the submissions and replay them locally.

```sh
folder=outputs/real2sim/sysid/compliant/comparisons/<match-directory>
.venv/bin/python - "$folder" <<'PY'
from pathlib import Path
import json, sys
folder = Path(sys.argv[1])
settings = json.loads((folder / "settings.json").read_text())
entries = {
    agent: [json.loads((folder / agent / f"round-{i+1}.json").read_text())["result"]["proposal"]
            for i in range(settings["rounds"])]
    for agent in settings["agents"]
}
(folder / "proposals.json").write_text(json.dumps(entries, indent=2))
PY
scripts/dfc sysid compare --submissions "$folder/proposals.json"
```

To reuse a designed force model in Python, pass the decoded `model.json`, the force prefix of shape `[B, 4]` and the prescribed inputs of shape `[B, 22]` to `dual_flexiv_control.real2sim.sysid.discovery.forecast`.

## Hand off an Opus observation

The continuous Opus [decision agent](../clients/dfc_agent/README.md#queue-an-offline-force-replay) can call `queue_sysid(focus, hypothesis)` on a design-enabled offer when launched with `--sysid-outbox`. It saves a local request and leaves the decision open. The handoff supplies a diagnostic focus for the staged Jenga corpus. It does **not** import the new recording into that corpus. Stage a separate snapshot to change which recordings are scored.

For a one-shot automatic handoff, start the following command first. It authorizes one provider comparison for a new request and waits up to an hour. Existing requests are ignored. It checks for a matching final continuous report under `runtime/skill_runs/<launch_id>/report.json` before calling providers. A stopped rollout can still supply a useful discrepancy. Use `--runtime` after `compare` to override the report root.

```sh
scripts/dfc sysid --wait-for-opus runtime/agent/sysid-outbox --wait-s 3600 compare --rounds 2 --budget-usd 0.50
```

In the normal [manual attachment workflow](agentic-policies.md#manual-attachment), use the following command from a second terminal at the same checkout. This connects the decision agent to an operator-started session. Follow the normal rig procedures for that session. The replay worker itself has no robot control channel.

```sh
"$HOME/dfc-agent/decision-venv/bin/dfc-agent" attach --agent opus --sysid-outbox runtime/agent/sysid-outbox
```

For manual review, omit the listener and run `scripts/dfc sysid brief --handoff <request.json>`. After the rollout, `scripts/dfc sysid compare --handoff <request.json>` runs the match. By default the only field forwarded from Opus is the focus, one of impact, sliding, release or general. `--share-hypothesis` explicitly forwards the short text too. This may contain sensitive information. The application excludes raw transcripts, identifiers, reports and images. A handoff starts fresh model sessions and never resumes a personal chat.

## Fit fixed parameters locally

This fits the existing compliant wrist-force model and compares the best training candidate to its original settings on separate validation windows.

```sh
scripts/dfc sysid --task compliant describe
scripts/dfc sysid --task compliant fit --rounds 6
scripts/dfc sysid --task compliant validate
```

For a swappable numerical search, choose `--optimizer pattern`, `--optimizer cmaes` or `--optimizer de` (differential evolution). These are bounded derivative-free optimizers. The budget includes the starting point and cached calls. A fresh output directory starts from defaults. An existing study starts from its best training result and fixes unselected parameters there. Use separate output directories to compare optimizers. For example,

```sh
scripts/dfc sysid --task compliant --output outputs/real2sim/cmaes fit --optimizer cmaes --budget 48 --seed 0
scripts/dfc sysid --task compliant --output outputs/real2sim/cmaes validate
```

The [optimizer registry](../src/dual_flexiv_control/real2sim/sysid/optimizers.py) accepts a local backend taking a score callback, normalized starting vector, initial loss and NumPy random generator. The wrapper enforces the common evaluation budget and returns the best observed vector.

For a physical MuJoCo model, try a friction change, then compare it with a local sweep.

```sh
scripts/dfc sysid --task tower trial --params '{"friction_scale":1.1}' --reason 'Test higher wood resistance'
scripts/dfc sysid --task tower fit --vary friction_scale --rounds 2
scripts/dfc sysid --task tower validate
```

Each candidate starts from the same recorded commands. Every parameter omitted in a manual trial resets to its default. A sweep starts from the best candidate in that study. It tries both signs of one change at a time, starting at a quarter of the parameter range, then halves the step each round. It clips at bounds and reuses exact duplicates. The default is one pass over all parameters. Use `--jobs 1` for serial MuJoCo replay. With only a few camera labels, try one parameter at a time.

| Task | What changes | Score and candidate file |
| --- | --- | --- |
| `tower` | Wood friction scale, weight of per-slot vs pooled friction, MuJoCo contact time constant | Final protrusion against camera measurements in mm. Each layout has a standalone `tower_*.xml`. |
| `compliant` | Impact decay time, travel scales and ridge regularization of the [existing DFC predictor](../src/dual_flexiv_control/real2sim/candidates/compliant.py). Each trial refits the linear coefficients on training contacts. | Axial force in N. `compliant.json` stores parameters and fitted coefficients. |
| `force` | Simple spring and slider with a load cap, center-slot multiplier, stiffness and sensor lag. Defaults reproduce the unfitted sliding model. | Axial force in N. `force_model.json` stores the parameters. |

The two force tasks forecast the next 16 samples at 15 Hz from a four-sample prefix ending at touch and the prescribed tip travel. They measure the wrist observation model separately from MuJoCo dynamics. A force improvement cannot establish that simulated blocks move correctly. The tower task keeps the nominal block mass fixed because friction and mass are confounded.

## Let an agent choose trials

An existing agent can call `describe`, `trial`, and `validate` through the CLI and read JSON on stdout. It can use `fit` for numerical search. There is no need to start a second model for that workflow.

To let the harness ask Claude Code for proposals, use the explicit `claude` command. This contacts the configured model provider and can incur charges. Use a fresh output directory to keep agent proposals independent of local experiments.

```sh
scripts/dfc sysid --task compliant --output outputs/real2sim/claude-study describe
scripts/dfc sysid --task compliant --output outputs/real2sim/claude-study claude --steps 3 --budget-usd 0.50
scripts/dfc sysid --task compliant --output outputs/real2sim/claude-study validate
```

Each step launches [Claude Code in print mode](https://code.claude.com/docs/en/headless) in a temporary directory with a JSON schema. The harness disables built-in tools, customizations and MCP, requests no persisted session, and sets a timeout. Use a recent CLI that supports the [restricted and safe modes](https://code.claude.com/docs/en/cli-reference) and has working provider authentication. Managed organization settings can still apply. The budget flag goes to the CLI **per request**. Defaults are one step, 90 seconds, and $0.50 per request. Use `--model` to override the CLI's model. A duplicate stops the loop.

The application prompt contains the task, units, parameter descriptions and bounds, objective, best training result and up to 12 recent numerical training summaries. Inspect the `context` field from `describe` to see this payload. The first model call follows the baseline replay. The harness excludes raw recordings, user notes, paths, session IDs and validation scores. Model output must contain a complete numeric parameter map and a reason. The local adapter checks names, bounds and types before applying parameters. It never executes a model-generated command or program.

## Compare and reuse candidates

The default data source is the revision in `outputs/real2sim/jenga/current.json`. Pin it across commands with `--snapshot outputs/real2sim/jenga/snapshots/<revision>`. Put global options before the subcommand. Output defaults to `outputs/real2sim/sysid/<task>/<fingerprint>/`. A different data or evaluator fingerprint starts another study. The returned `folder` locates the following files.

* `study.json` stores the complete trial history and parameters. A per-study lock serializes concurrent writers. Use a fresh `--output` to start an independent search with different parameter restrictions.
* Each trial directory contains the model, `trial.json` and `train.npz` with `actual` and `predicted` arrays. A validated trial also has `val.npz`.
* `comparison.json` records the last explicit validation. Re-run `validate` after adding candidates. The training winner minimizes MAE with RMSE as the tiebreaker. It earns a recommendation only if validation MAE drops without increasing RMSE or, for force traces, peak MAE. This comparison is within one task. The original snapshot, active simulator and robot configuration remain unchanged.

`validate` only evaluates the baseline and training winner. Test trajectories and test force arrays are excluded. Repeated manual tuning based on validation can still overfit that split. Preserve independent sessions for final evaluation. The offline replay cannot establish that a new robot policy will succeed.

To reuse a compliant model, load the recommended trial's JSON and call the forecast function on new batches. The scalars contain layers above, slot and 20 relative travel samples in mm.

```python
import json
from pathlib import Path
from dual_flexiv_control.real2sim.sysid.compliance import forecast

def predict_force(study_folder, prefix, scalars):
    folder = Path(study_folder)
    report = json.loads((folder / "comparison.json").read_text())
    path = folder / report["recommended"] / "compliant.json"
    return forecast(json.loads(path.read_text()), prefix, scalars)
```

For a tower, pass the trial's XML string, the snapshot's `manifest["config"]` and a matching probe to [`scene.replay`](../src/dual_flexiv_control/real2sim/scene.py). Keep geometry, layer count and gap consistent.

## Add another simulator

Implement the [Problem protocol](../src/dual_flexiv_control/real2sim/sysid/core.py) in trusted local code. Declare a title, unit, numeric bounds and a fingerprint covering solver version, input data and adapter code. Implement `evaluate(parameters, split)` returning aligned measured and predicted arrays, and `export(parameters, folder)` writing a reusable model. Keep train and validation disjoint by recording session. For a caller with its own controller or optimizer, use the Python API directly.

```python
from pathlib import Path
from dual_flexiv_control.real2sim.sysid.core import study

def tune(problem, propose):
    with study(problem, Path("outputs/real2sim/custom")) as run:
        run.ask(propose)  # propose(context, schema) -> {"parameters": {...}, "reason": "..."}
        return run.validate()
```

The Python adapter and in-process callback are trusted code. For changes to the contact law beyond these parameters, the existing [reviewed AutoSim program workflow](real2sim.md#agent-workflow-after-each-rollout) remains available.
