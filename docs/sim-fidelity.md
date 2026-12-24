# Simulator fidelity

How closely the simulated table (`clients/dfc_sim_world`, behind
`real2sim/table_backend.py`) follows the real rig, measured from recorded real
rollouts. No agent takes part in the measurement.

```bash
scripts/sim_fidelity.py --blocks 9 --objects "wooden block" --launch <launch id>            # one rollout
scripts/sim_fidelity.py --blocks 9 --objects "wooden block" --task jenga_tower_bimanual     # every recorded real rollout of a task
scripts/sim_fidelity.py --blocks 9 --check <launch id>             # is the measurement itself sound?
scripts/sim_fidelity.py --blocks 9 --check-start 8                 # is the start reconstruction?
```

`--blocks` is how many blocks the task has. No recording says, so it has no
default.

Each launch gets a folder under `runtime/agent/sim/fidelity/<launch>/` (`--out`
puts it elsewhere; `real2sim/fidelity_reports.py` is the one place that knows
the folder and reads it): `report.json`,
`start.png` (the start picture with the blocks made out in it drawn on, and in
red the wood no block accounts for), `looks/NN.png` (the table from above at
each look: real, simulated, and in red where they differ; `NN_put_right.png`
after the simulated blocks were put right, with `--resets`), `sim.npz` (the simulated arms and
jaws, sample for sample), `bodies.npz` (every simulated body's pose 30 times a
second, which the player below shows) and `table.log`. Run it while no rollout is in
progress: a launch takes one core for about as long as the rollout lasted.

## Where to see it

Agent Manager → **Sim** (`dashboard/cap_sim.py`, player
`dashboard/static/cap_replay.js`). The tab is a player for the measured
rollouts of the chosen task; it shows whatever is in that folder and picks up
a new measurement within a few seconds.

- **Real rollout** picks one, newest first; the arrows beside it go to the
  rollout before and after.
- **Side by side**: on the left the simulated table, showing the simulated
  replay as it was measured, from where the static camera stands; on the right
  the recording's own video from that camera. They show the same moment.
- **The timeline under them** carries how far the blocks overlap in the two
  pictures (IoU, below; 0 at the foot, 1 at the top) as a curve, over the
  rollout's chunks: each grasp, and each move between two. Click
  anywhere on it to go to that moment; the number for the frame shown stands
  beside the time. Play runs to the end of the chunk and stops (untick *Stop at
  the end of each chunk* to play on); the buttons beside it go to the previous
  and next chunk.
- **Environment generator**, collapsed under the player, is what the Sim tab
  showed before: the sim agent's generator, its axes and the real rollouts it
  was grown from.

How the two stay together: the video is the clock. The page tells the Agent
Manager which moment it shows, the Agent Manager writes that into
`runtime/agent/sim/replay/` (`dfc_sim_world.link.Replay`), and the simulated
table's server (`dfc_sim_world.server --replay`) draws that moment of
`bodies.npz` and holds its own physics still. What is drawn is the replay that
was measured, not a new simulation.
The table's own buttons still work: **Randomize scene** or **Simulate
rollout** takes the table back until the player is moved again, a running
rollout is never interrupted, and the table goes back to its own scene 3 s
after the tab is left. The video is read straight from the dataset (its path
is in the report under `recording.video`); nothing is copied. The same entry's
`offsets` say how far the video's seconds are ahead of the rollout's: one
number for most recordings, a second one from the point where the recorder
stalled (three of the first 21 rollouts lose about 0.2 s that way), and the
player follows them.

A rollout measured before replays were recorded has no `bodies.npz`: its video
and timeline play, the simulated table does not follow, and the page says so.
`fidelity_reports.totals` adds a task's rollouts up; a `--task` run prints the
totals at its end.

A measurement made with `--seconds`, `--resets` or a changed simulator
replaces that launch's report like any other.

## How far the objects overlap

`sim_fidelity.py` ends each measurement by filming the simulated replay from the
static camera (`dfc_sim_world.film`, one frame for each of the recording's
video, `sim.mp4`). SAM 3 then finds the objects `--objects` names (there is no
default: "wooden block" for the tower) in the real picture and in the simulated
one, and the score is the IoU of the two masks: every pixel of any such object
in both, over every one in either (`scripts/frame_iou.py`, `iou.npz`). 1 is
every object where it was. What the arm hides is left out on both sides. It
is scored from the start of the recording to the end of the last skill (`ended`
in the run report), not while people clear the table after it. Every
8th frame is scored, about two a second: SAM 3 does 14 pictures a second. It runs
in the perception environment, one at a time, in 8 GB of the GPU.

`--frames-only` does just this for replays already measured. The real masks are
kept (`masks_real.npz`) and used again, so a changed simulator costs half.

What the number responds to, tried on one rollout (0842cb59, 806 frames):

| compared with the real frame | mean IoU |
|---|---|
| the simulated frame of the same moment | 0.70 |
| the same, slid 40 of 1280 pixels sideways | 0.49 |
| the simulated frame 3 s / 60 s / 180 s off | 0.67 / 0.54 / 0.40 |
| a real frame 3 s / 180 s later | 0.92 / 0.42 |

Over that whole recording it starts at 0.94 and ends at 0.19, as the simulated table comes apart from
the real one. Two things to know when reading it: it takes all the blocks as one
shape, so two that have changed places score as in place; and a person's hands
hide blocks on the real side only, which lowers it.

## What is measured

The recording's commands (`command/<side>/q_d`, `cmd/<side>/gripper`) are read
at 100 Hz and played to a simulated table whose arms start at the recorded
joints and whose blocks are the ones made out in the recording's start picture
(below). The rollout is cut into **spans** where the recording itself marks
them: a **grasp** runs from the command that starts a jaw closing to the jaw
at rest after the command that opens it again, and a **move** is what lies
between two grasps. A jaw that never moves (a hand stuck shut) makes no
grasps. For each span the report has:

| | real against simulated |
|---|---|
| `arm` | how far apart the two tool points are under the same targets (`tool_apart_mm`), and how far each arm runs behind its targets (`behind_targets_ms`) |
| `jaw` (grasps) | time to close and to open, the width the jaw stops at, its force, and what that width says is between the pads when it stops (`gripped`) and just before it opens (`kept`): `nothing`, a block by its `thickness`, a block by its `width` |
| `same_outcome` (grasps) | `gripped` and `kept` are the same in both |
| `looks` | which of the report's `looks` (in order, with what putting right did at each) show the table as the span began and ended: `looks/NN.png` |
| `table` | the area where the two tables' heights seen from above differ by more than half a block's thickness, in blocks, at the span's start (`apart_before_blocks`; with `--resets`, once the blocks were put right) and at its end (`apart_after_blocks`); and with `--resets` the blocks that had to be put right after it (`drifted`: how many, the furthest in mm, and how many could not be judged because an arm stood over them) |

## The start, and putting right

**The start** is the last picture before an arm first moves (until then people
may still be setting blocks out). `real2sim/blocks_from_depth.py` makes the
blocks out in it whatever way up they lie: it cuts the depth picture into flat
faces, lets every face propose the boxes it could be a face of, and takes
boxes one at a time, each the one that accounts for the most of the picture
not yet accounted for. A box may not stand where the camera saw something
further away through it, nor inside the table or another box. Blocks lying
flush against each other show the depth one face: the colour picture's thin
dark lines between them (seams) tell them apart. The report's `start` says how
many of `--blocks` were placed, how much of the wood in the picture they
account for, and for each block how much of it was seen and how well it fits.
A block the picture does not show (wholly behind others) waits flat at a far
corner of the simulated table, past the camera's picture and the arms' reach,
and is missing from the simulation.

**Left to itself.** From there on nothing corrects the simulation: a block that
ends up elsewhere stays there, and what follows starts from it. So the errors of
the simulated dynamics add up over the rollout, and IoU, grasp outcomes and the
table numbers all show them adding up. A grasp late in a rollout can differ
because of something that happened long before it.

**With `--resets`** (`measure(resets=True)`) each span is judged on its own
instead. At every look (where each span starts and ends, and halfway through each move)
the real picture is read knowing where the simulation has each block. A block
the picture still shows there stays; what else it shows is paired with the
simulated blocks it does not show where they are. A simulated block more than
5 mm or 3° from where the picture has it is moved there, and how far it had
drifted since the last look is the span's `drifted`. A simulated block behind
something, or with an arm over it, stays, and a block missing from the start is
put in once a look shows it (`came_to_light`). In the player the
moves show as blocks jumping at chunk borders and halfway through moves. Known
fault: a block set down leaning is often thrown by the simulator in the next
frames (155 times over the 21 rollouts), so the span after starts disturbed.

`summary.start_at_rest` says how much of the start stayed put: how many simulated
blocks moved, and how far, in the seconds before any arm did.

## What it cannot see

- **A reconstructed heap does not always rest.** Real blocks leaning on each
  other stay put; placed in the simulation where the picture shows them, some
  slide or tip within seconds. Raising the wood's friction does not stop it (tried at 0.6 and 1.0
  against the simulator's 0.3 on four heaps), so it is the reconstruction: a
  leaning block placed a millimetre or two off its support, or resting on a
  block that was not seen. `start_at_rest` says how much. Such a
  rollout is wrong before the first grasp, and stays so.
- **Blocks behind others** in the start picture are missing from the simulation, and
  **blocks flush in one slab** can be read running the other way where the
  colour picture shows no seam (always so in the simulator's own pictures).
- **Contact at the wrist.** On the CPU engine the simulated wrench holds the
  arm's own dynamics only, so forces are compared at the jaw alone.
- **Pushes with a closed or stuck hand** have no command to mark them: they
  are inside the moves, and show only in the table numbers.
- **The simulator's depth is exact**, the recording's is the rig's stereo
  model (`"sim_depth": "exact"` in the report). The table comparison counts
  only differences of half a block's thickness.
- **No spread yet.** One replay per rollout: the report does not say how much
  of a difference the uncertainty of the starting poses alone would make.
- The table in the simulation is the parameters file's 1.6 m by 0.96 m. Where
  the real table's edge is in the picture (it stood further back on
  2026-12-18) the simulation has table and the recording has floor.
- The task's parameters file is read as it is now; `sim.parameters_as_run`
  says whether it is still the file the launch ran with.

## Checking the measurement

`--check` replays a launch's commands in the simulation as it is, then
measures further replays against that one as if it were a recording: in the
same world every number must be zero, and in a world that is wrong on purpose
(`--wrong pad_friction=0.02`, the values of `dfc_sim_world.world.PHYSICS`) it
must not be. `tests/test_sim_fidelity.py` holds the same check on a short
pick-and-set-down.

`--check-start N` has the simulator knock over N towers, so that every block's
pose is known, reads each heap's depth picture and counts the blocks placed
within 5 mm and 3° of where they are, then leaves the reconstructed heap alone
for 3 s to see whether it rests. On 2026-12-23: 61 of 72 blocks on 8 heaps.
The misses are blocks of a flush slab read running the other way (the
simulator's picture has no seams) and blocks mostly behind others; the five
heaps placed in full all rested (nothing moved more than 5 mm).
