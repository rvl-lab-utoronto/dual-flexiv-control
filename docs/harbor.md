# Harbor exports and the Stirrup baseline

Run `scripts/dfc harbor` from the DFC checkout. The exporters read local files.
They never attach to a robot, call a model, publish a task or start Harbor.
The native agent, launch configuration, SQLite transcripts and LeRobot recordings
stay in place. Manual exports require a new output path. The optional local
timer manages a separate directory for automatic exports.

| Goal | Command | Result |
| --- | --- | --- |
| Share a runnable benchmark | `dfc harbor task` | A self-contained Harbor task |
| Compare recorded decisions | `dfc harbor trajectory` | ATIF v2 JSONL or ATIF v1.8 JSON |
| Read a published score | `dfc harbor reward` | Harbor reward JSON |
| Inspect one launch | `dfc harbor export` | Local archive with instruction, trajectory, grades and hashes |
| Run an independent agent | [dfc-stirrup](../clients/dfc_stirrup/README.md) | Separate client on the existing DFC decision socket |

## Portable skill folders

Export the checkout's public SDK references or the exact saved revisions in a
launch's final skill list. Each command requires a new directory.

```bash
scripts/dfc harbor skills --out outputs/sdk-skills
scripts/dfc harbor skills --launch "$launch_id" --out outputs/launch-skills
```

Each child directory contains a `SKILL.md` with flat `name` and `description`
frontmatter, a readable interface summary and a `declaration.json` file
with the [DFC declaration](agentic-policies.md#skill-declarations) and provenance.
The launch export checks each digest against the local revision store.
Point Stirrup's skills loader or Harbor's `--skill` option at the directory.
These are reference materials. The host retains the executable implementation
and control permissions. Review summaries, defaults and preconditions before
sharing. Automatic archives stay unchanged.

## Automatic launch exports

`scripts/dfc harbor sync` scans finished native DFC launches and writes one
private ZIP per launch in `outputs/harbor/auto/<launch_id>.zip`. The first scan
starts with the newest launch that has a report and SQLite transcript. The
start time in `.start.json` lets later scans catch up across restarts. Use the
manual export command below for older launches.

The ZIP contains the default ATIF v2 trace, archived task description,
manifest and verifier files. The exporter checks for a late LeRobot index
and refreshes the ZIP when a review arrives or changes. Until correctness
is available, the verifier report explains the missing reward. No review
is requested. A failed refresh leaves the previous ZIP intact and the
next scan retries. Copy a ZIP outside the managed directory to keep a
specific revision. Stirrup writes its own trace separately.

To install the timer for a checkout at `~/dual-flexiv-control`, run these
commands as the DFC user from the checkout. The timer runs about once per
minute, independently of the robot services.

```bash
mkdir -p ~/.config/systemd/user
install -m 644 deploy/dfc-harbor-export.{timer,service} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now dfc-harbor-export.timer
systemctl --user list-timers dfc-harbor-export.timer
```

Check `journalctl --user -u dfc-harbor-export.service` for status. To stop
future scans, run `systemctl --user disable --now dfc-harbor-export.timer`.
Existing exports stay on disk. No archives are uploaded.

## Share the first task

```bash
scripts/dfc harbor task jenga-reset-decision --out outputs/aa/jenga-reset-decision
```

The [checked-in task](../benchmarks/tasks/jenga-reset-decision) and the exported
directory both follow the [Harbor task format](https://docs.harborframework.com/tasks/overview).
The alias `jenga_reset` selects this same decision task. It asks whether a tower
can be certified complete from seven synthetic layouts. It measures neither
perception nor physical manipulation. Use it to check that another installation
can run and grade a DFC benchmark before comparing agents.

The exporter regenerates observations and labels from the reviewed
[wood reset cases](../examples/refinement/wood_reset/cases.json). The task
configuration includes their SHA-256, version, timeouts, CPU, memory, storage
and network settings. The environment contains anonymous scene IDs and public
observations. Only the verifier has the expected labels. Share the entire
directory with the evaluator. Give the agent only the instruction and the
environment. The reference answer and tests are included for the evaluator.

The agent writes `/app/answers.json`. A separate verifier reads that artifact as
data and writes `/logs/verifier/reward.json`. The primary reward requires all
seven answers to be right. Accuracy is the fraction correct. Invalid, incomplete
or duplicate-key submissions receive zero. A missing file can trigger a Harbor
artifact collection warning before the verifier scores it zero.

To repeat the integration checks, use Docker and a disposable Python 3.12
environment with Harbor 0.29.0. The first build needs the Python base image.
Neither test uses a provider.

```bash
HARBOR_TELEMETRY=0 harbor run --path outputs/aa/jenga-reset-decision --agent oracle
HARBOR_TELEMETRY=0 harbor run --path outputs/aa/jenga-reset-decision --agent nop
```

The oracle should earn 1 and the no-op agent 0. This checks the task and scoring. Model performance requires separate trials.

## Test both agents in simulation

The [opt-in test](../tests/test_agent_sim_loop.py) starts a fresh simulated
bimanual DFC session, skill repository, skill server, Docker worker and recorder
for each client. It uses the installed agent CLIs and a loopback Responses
endpoint with a dummy key. The endpoint scripts the tool calls and checks
feedback. No model service or robot is needed.

Use the DFC development environment with recording dependencies, a local
Docker worker image, the [Stirrup installation](../clients/dfc_stirrup/README.md)
and a DFC decision client with the OpenAI SDK. Adjust the executable and image
names for your installation. Run from the checkout.

```bash
export DFC_TEST_AGENT="$HOME/dfc-agent/decision-venv/bin/dfc-agent"
export DFC_TEST_WORKER_IMAGE=dfc-policy:agent
mkdir -p outputs
results=$(mktemp -d outputs/agent-loop-XXXXXX)
.venv/bin/python -m pytest -qs tests/test_agent_sim_loop.py --basetemp="$results/trial"
```

Expect two passes. A missing client or worker setting can skip a case. Use a
new directory for each run because pytest clears its base directory.

1. Each client receives simulated camera images and inspects the right arm.
2. It selects a discontinuous design. The next checkpoint must report a
   preflight rejection, with no corresponding attempt or measured excursion.
3. The client revises and checks a 0.06 radian move of joint 6. A fresh
   inspection must confirm the move before the endpoint requests a return
   to the measured start. The client chooses hold and the test stops the run.
4. The test compares the 200 Hz joint samples during control against the
   start, excursion and return, checks the recorded target and observation
   channels, and matches checkpoint IDs, tool calls and choices to ATIF.
   The native case also exports its SQLite transcript, verifies archive
   hashes and checks the two executed revisions. No review means no reward.

The trial directory retains logs, `measurements.json`, the launch report,
LeRobot recording and traces for each client. Agent model identifiers in these
test files describe the client configuration. All replies are scripted.
The simulator follows targets with synthetic sensor noise. This exercise
cannot measure model capability, real robot tracking, contact dynamics or
Jenga performance. The portable Harbor decision task above is a separate test.

## Export a recorded DFC launch

Set `LAUNCH` to the 32-character launch ID in Agent Manager. A session run ID
can span many launches. The commands below use the default `runtime/` tree.
Use `--runtime-dir` for another archive.

```bash
scripts/dfc harbor trajectory --launch "$LAUNCH" --out outputs/aa/trajectory.atif.jsonl
scripts/dfc harbor trajectory --launch "$LAUNCH" --atif-version 1 --out outputs/aa/trajectory.json
scripts/dfc harbor reward --launch "$LAUNCH" --out outputs/aa/reward.json
scripts/dfc harbor export --launch "$LAUNCH" --datasets datasets --out "outputs/aa/$LAUNCH"
```

The transcript must match the launch report's decision IDs. The exporter
reads a consistent SQLite snapshot, checks message digests, emits each checkpoint
once and pairs tool results by call ID. Incomplete or failed requests remain
visible. Token counts use the provider's cache accounting. Timestamps on agent
steps refer to request start.

Add `--datasets datasets` to either trajectory or archive export for an optional
LeRobot reference. The join verifies launch, run, profile and skill commit.
Multiple matches or inconsistent identities stop export. No match leaves the
recording reference empty. The original MP4 and Parquet data stay local.
For accepted choices, the exporter links matching skill attempts within the
decision's monotonic time window. Older attempts without monotonic timestamps
remain in the archive manifest without a guessed link. Attempt rows refer to
the skill rollout. They can differ from LeRobot frame indices.

The archive contains the following files.

- `task/instruction.md` and `task/task.toml` preserve the recorded task and launch
  identity. This snapshot is marked `archive_only`. Physical launches cannot be
  rerun from an instruction alone. Use the task command for a runnable benchmark.
- `agent/trajectory.atif.jsonl` contains the [ATIF v2](https://github.com/harbor-framework/atif)
  records. DFC-specific fields live under `extensions["org.dfc.robotics"]`.
  For [Harbor's 1.8 reader](https://docs.harborframework.com/agents/atif),
  `--atif-version 1` writes `agent/trajectory.json` and uses `extra`.
- `verifier/report.json` describes the review status, scoring rule and missing axes.
  A completed review with known correctness produces `verifier/reward.json`.
  Each known grade is divided by its submitted scale. Older reviews used five. The primary reward equals normalized correctness.
  This is a reviewer score. It is distinct from the synthetic benchmark's all-correct reward.
- `manifest.json` records SHA-256 checksums, model, task, attempts, available image
  and skill revisions, configuration hashes and optional dataset provenance.

The exporter never infers task success from a skill return. A pending or skipped
review, a legacy precision-only rubric or unknown correctness leaves the archive
without a primary reward. The standalone reward command fails in this case.
Unknown secondary axes are omitted. Known zeros remain zero.

## Review before sharing

The default export includes task text, choices, structural tool fields, token
usage, IDs and available execution references. It omits provider reasoning,
request headers, system prompts, operator steering blocks, memory context,
free-form tool output, source code and camera images.

- `--include-content` adds public model text and detailed tool arguments and
  results. These can include source, tool-returned memories, calibration,
  diagnostics and private observations. Filtering common credential patterns
  cannot catch every sensitive value in free text.
- `--include-images` on the archive command includes transcript JPEGs in
  `agent/media/` with relative links. Repeated image bytes are stored once.

Inspect the files before sharing, including the instruction, names and any
opted-in content. The portable synthetic task contains no launch data.

## Validate the formats locally

In a separate environment with `harbor==0.29.0` and `atif[pydantic]==2.0.0rc1`,
run the following against the example output paths. These packages are optional
validators, outside the DFC runtime.

```python
from pathlib import Path
import atif
from harbor.models.task.task import Task
from harbor.models.trajectories.trajectory import Trajectory

root = Path("outputs/aa")
Task(root / "jenga-reset-decision")
Trajectory.model_validate_json((root / "trajectory.json").read_bytes())
assert not atif.validate_bytes((root / "trajectory.atif.jsonl").read_bytes())
```
