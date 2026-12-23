# Simulator fidelity

How closely the simulated table (`clients/dfc_sim_world`, behind
`real2sim/table_backend.py`) follows the real rig, measured from recorded real
rollouts. No agent takes part in the measurement.

```bash
scripts/sim_fidelity.py --launch <launch id>            # one rollout
scripts/sim_fidelity.py --task jenga_tower_bimanual     # every recorded real rollout of a task
scripts/sim_fidelity.py --check <launch id>             # is the measurement itself sound?
```

Each launch gets a folder under `outputs/sim-fidelity/<launch>/`: `report.json`,
`looks/NN.png` (the table from above at each look: real, simulated, and in red
where they differ; `NN_put_right.png` after the simulated blocks were put
right), `sim.npz` (the simulated arms and jaws, sample for sample) and
`table.log`. Run it while no rollout is in progress: a launch takes one core
for about half as long as the rollout lasted.

## What is measured

The recording's commands (`command/<side>/q_d`, `cmd/<side>/gripper`) are read
at 100 Hz and played to a simulated table whose arms start at the recorded
joints and whose blocks are the ones found in the recording's first depth
picture. The rollout is cut into **spans** where the recording itself marks
them: a **grasp** runs from the command that starts a jaw closing to the jaw
at rest after the command that opens it again, and a **move** is what lies
between two grasps. A jaw that never moves (a hand stuck shut) makes no
grasps. For each span the report has:

| | real against simulated |
|---|---|
| `arm` | how far apart the two tool points are under the same targets (`tool_apart_mm`), and how far each arm runs behind its targets (`behind_targets_ms`) |
| `jaw` (grasps) | time to close and to open, the width the jaw stops at, its force, and what that width says is between the pads when it stops (`gripped`) and just before it opens (`kept`): `nothing`, a block by its `thickness`, a block by its `width` |
| `same_outcome` (grasps) | `gripped` and `kept` are the same in both |
| `table` | the area where the two tables' heights seen from above differ by more than half a block's thickness, in blocks: once the simulated blocks were put right at the span's start (`apart_before_blocks`) and as the simulation left them at its end (`apart_after_blocks`); and the blocks that had to be put right after it (`drifted`: how many, the furthest in mm, and how many could not be judged because an arm stood over them) |

**Putting right.** So that one span's difference does not spoil the next, at
every look (where each span starts and ends, and halfway through each move)
the blocks the recording shows at rest are paired with the simulated ones, and
a simulated block more than 5 mm or 3° from its pair is moved there. How far
it had drifted since the last look is the span's `drifted`. `--no-sync`
(`measure(sync=False)`) leaves the blocks to the simulation from the first
look on.

## What it cannot see

- **Blocks the camera does not make out**: leaning, in a heap, side by side
  with no gap (a finished layer), or under an arm. Later in a rollout they
  stay where the simulation has them. At the start they are missing from the
  simulated table altogether: `start.wood_not_placed_blocks` says how much
  wood the first look had that was not placed, and from half a block up the
  grasp outcomes and table numbers of that rollout say little about the
  simulator (the arm and jaw numbers still do). Of the 21 tower rollouts
  recorded up to 2026-12-22, one starts from blocks lying apart and is placed
  in full; the other 20 start from a heap.
- **Contact at the wrist.** On the CPU engine the simulated wrench holds the
  arm's own dynamics only, so forces are compared at the jaw alone.
- **Pushes with a closed or stuck hand** have no command to mark them: they
  are inside the moves, and show only in the table numbers.
- **The simulator's depth is exact**, the recording's is the rig's stereo
  model (`"sim_depth": "exact"` in the report). The table comparison counts
  only differences of half a block's thickness.
- **No spread yet.** One replay per rollout: the report does not say how much
  of a difference the uncertainty of the starting poses alone would make.
- The task's parameters file is read as it is now; `sim.parameters_as_run`
  says whether it is still the file the launch ran with.

## Checking the measurement

`--check` replays a launch's commands in the simulation as it is, then
measures further replays against that one as if it were a recording: in the
same world every number must be zero, and in a world that is wrong on purpose
(`--wrong pad_friction=0.02`, the values of `dfc_sim_world.world.PHYSICS`) it
must not be. `tests/test_sim_fidelity.py` holds the same check on a short
pick-and-set-down.
