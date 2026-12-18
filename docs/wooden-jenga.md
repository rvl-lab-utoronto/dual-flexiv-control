# Wooden Jenga on the bimanual rig

The two Jenga profiles share the `wooden_jenga` rollout group. **Run** holds
the current pose and starts recording. A [local agent](agentic-policies.md)
selects the first skill. Start with empty hands, the calibrated right-base
workspace and the task observation poses. Keep the left gripper closed.
Run does not home the arms.
Both launches need fresh static and right wrist depth at 10 Hz. They use the
150 × 50 × 30 mm blocks and a table-frame site at (−11, 529) mm. The first
layer runs along mount y. Slot pitch is 52 mm and layers are numbered from one.

| Launch | What it does | Success |
| --- | --- | --- |
| `jenga_reset` | Build from loose blocks, resume a partial build, or unstack above a confirmed hole and rebuild | `built` |
| `wooden_jenga_handoff` | Play one turn on a full seven-layer tower | `placed` |

The task names and dataset IDs remain unchanged. The new implementations live
in the separate `cijntje-skills` repository. Only `layers` (1–7, default 7) and
`max_actions` (1–100, default 60) are reset controls. Remove old saved arguments
such as site offsets, push and pull overrides before launching.

## Reset

The observer fits SAM3 instances to depth and tests visible faces against the
tower grid. Unseen slots remain unknown. The policy remembers confirmed supports
as higher layers hide them. An observed hole supersedes any earlier observation.
The right hand handles loose flat blocks and can tip an exposed side block onto
a measured clear patch. End-standing or covered pieces can require intervention.

The controller picks one move at a time and verifies each landing. For a played
tower, it removes the top down to the gap and temporarily stores up to ten blocks
in three columns on the right. It checks exposed table or the measured top of a
previously staged stack before storing another block. A tight outer block needs
a guarded slide and a new view before pickup. A normal one-turn reset needs
ten unstacking moves and ten placements. Clutter in these columns, insufficient
supply, uncertain slot evidence or an unverified release can stop the build.

## Play

The left closed fingertips push the outer block at layer 4, slot +1. The stroke
targets 28 mm beyond the support face, allowing another 2 mm for the layer spacing.
The right hand can also take an already protruding layer-four outer block.
The measured clearance must be 25–38 mm, with a stable tower and an empty top.
The right hand withdraws the block and releases it over the center of layer 8.
Success requires new evidence of a vacant source, an occupied destination and
the remaining tower. There is no automatic second push, subsequent turn or reset.

The [handoff](agentic-policies.md) before a push or take offers `resume` or a
different skill. Reset offers the same choice after a verified release.
Resuming requires a fresh observation. A skill name starts from scratch.
In a continuous rollout, a motion abort ends the skill and clears queued
steps. The host holds the last command while the agent receives the error
and chooses again. The aborted transfer cannot resume.

## Reading a run

Read `attempts` in the rollout report. Each attempt records its source hash,
result and outcome. Only `built` and `placed` indicate reset and play success
respectively. A return leaves the rollout holding the last command. The
dashboard shows the reason. The operator ends the recording with Stop.
The left push, right transfer and placement remain unvalidated on hardware.
If the exposed table in static depth differs from the configured height by
more than 9 mm, reset reports `invalid_observation` and the measured difference.
Check the camera and tabletop calibration before retrying. The skill leaves
the world frame, collision geometry and grasp targets unchanged.
`no_block_fit` means the camera segmented potential blocks but none fit the
block model. A `short_of_blocks` result refers only to observed supply.

## Offline evidence and reproduction

The [real2sim pipeline](real2sim.md) fits the contact model from recorded episodes.
The original seven-layer choice was a 28 mm stroke at layer 4, slot +1. In the
two eligible held-out approach histories that stroke gave 23.22 and 24.41 mm
of overhang. Both missed the grip band. Those replays include earlier contacts
from the old controller. They do not evaluate the full new turn.

The 2 mm spacing study retained the same slot and compared the original stroke
to one compensated for the extra width. The 30 mm stroke gave 27.84 mm nominal
overhang and 26.32–29.37 mm in four synthetic perturbations. The reset release
study passed one nominal and 64 perturbed builds with ideal supply and sensing.
It releases each successive block into a dynamic tower, up to ±1 mm and ±0.5°
from the target. Arm paths, grasping, unstacking and real camera errors are
outside that study. Neither study estimates a physical success rate.

From the DFC checkout with the real2sim dependencies and frozen local snapshot
`outputs/real2sim/jenga/snapshots/f2e288b8a28d1aec` available, use a fresh output
directory. The scene builder verifies that the historical seven-layer XML
remains byte-identical before selection.

```bash
export DFC_SKILLS_DIR="$HOME/cijntje-skills/skills"
out="$(mktemp -d)"
.venv/bin/python -m dual_flexiv_control.real2sim.play_design select --output "$out"
.venv/bin/python -m dual_flexiv_control.real2sim.play_design test --output "$out"
.venv/bin/python -m dual_flexiv_control.real2sim.play_spacing --output "$out"
.venv/bin/python -m dual_flexiv_control.real2sim.reset_design --output "$out" --seeds 16
PYTHONPATH="$PWD/clients/dfc_skill_server/src:$PWD/clients/dfc_policy_client/src" \
  .venv/bin/python -m pytest -q tests/test_wood_*.py tests/test_skill_library.py \
  tests/test_play_design.py tests/test_reset_design.py tests/test_real2sim.py
```

The [Docker comparison](agentic-policies.md) uses the archived reset's completion
criterion as its baseline. New runs record their pitch, measured overhang and
table height reference so replay can distinguish both geometries.

## Archive

The legacy single-arm and sweep programs are in DFC revision `ea3c311`. Their
skill sources are in `cijntje-skills` revision `aae03f5`. The older regression
tests read the paired historical sources through `tests/legacy_jenga.py`.
Use a separate offline checkout to inspect them. Changing the skill repository's
HEAD changes the local catalogue. The independent foam stacking demonstration
`jenga_stack` and recorded datasets are unaffected.
