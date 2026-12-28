# Simulator fidelity

How closely the simulated table (`clients/dfc_sim_world`, behind
`real2sim/table_backend.py`) follows the real rig, measured from recorded real
rollouts. No agent takes part in the measurement.

```bash
scripts/sim_fidelity.py --blocks 9 --objects "wooden block" --launch <launch id>            # one rollout
scripts/sim_fidelity.py --blocks 9 --objects "wooden block" --task jenga_tower_bimanual     # every recorded real rollout of a task
scripts/sim_fidelity.py --blocks 9 --check <launch id>             # is the measurement itself sound?
scripts/sim_fidelity.py --blocks 9 --check-start 8                 # does it find the start layout?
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
32nd frame is scored, one in about two seconds: SAM 3 does 14 pictures a second. It runs
in the perception environment, one at a time, in 8 GB of the GPU.

The replay stops 2 s after the last skill ends. Only the frames that are scored are rendered. The whole film (`sim.mp4`, for the
Sim tab) is made for the results that tab shows, or with `--film`; a frame in which
nothing moved is the one before it again.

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

## How alike the pictures look

Beside the overlap, `iou.npz` keeps DISTS of the same frames (`dists`, by
`scripts/frame_dists.py`), and the script's last line of a launch gives its mean.
0 is identical, larger is further apart; pictures are scored at 256 pixels on
the short side, as DISTS's authors do. It runs in `~/dfc-sim/metrics/.venv`
(torch 2.8 for CUDA 12.8, torchvision, av, `dists-pytorch`) and is left out
where that is missing. Nearly all of it is looks, not where things are: of one
rollout, two real frames 3 s apart score .075, 180 s apart .188.

The simulator's pictures are drawn with photographs of the rig
(`dfc_sim_world.look`): the blocks wear the real ones' faces, the table and the
room are the empty rig through the static camera, and the light is a patch of
ceiling with soft shadows, fitted to how bright real block faces are by the way
they point. `scripts/sim_look.py --launch <id> ...` makes the photographs from
measured rollouts into `runtime/agent/sim/look/` (never into the repository:
they show the room), and every simulated world on a GPU uses them from then on.
Make them anew when the camera, the table or the lights change. On a CPU the
pictures stay plain shapes: a photographed one takes 17 s there and .03 on the
GPU. `DFC_SIM_LOOK=` (empty) turns them off, a file name replaces them.

On 2026-12-27, made from 8 rollouts and judged at moments when the simulated
blocks were where the real ones are (IoU above .86):

| | the 8 rollouts | 4 others |
|---|---|---|
| plain shapes | .327 | .328 |
| photographs | .133 | .140 |

What is still off: which face each block shows (its number, its grain) is not
the real block's, the arms are one flat black, and three rollouts of 2026-12-18
have the table elsewhere than the photograph does.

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

## How the simulator follows a command

`dfc_sim_world.drive` stands between a command and the simulated motors, fitted
to the 21 recordings (half held out). An arm runs its seven joints on one speed
profile within 2.1 rad/s² (skills run under a limit of 2.0): the joints are then
4.4 mrad from the recorded ones while moving, against 28 before. A jaw waits
.33 s and runs at .17 m/s. Wood friction is .5: real heaps that stood still slid
in the simulation at the earlier .3 and stay put from .4 on (1a1f0305: 11 mm
against 2; 29a9a6fb: 13 against 2). `--physics arm_acc=0`, `jaw_speed_mps=0` and
`wood_friction=0.3` bring back the simulator of before.

What each step did over the same 21 rollouts (2026-12-27, no resets, to the skill's end):

| | mean IoU | IoU at the end | block grasps that end the same | starts at rest | DISTS |
|---|---|---|---|---|---|
| blocks read one at a time | .629 | .524 | 87 of 224 | 6 | |
| starts by `start_layout.py` | .660 | .541 | 100 | 16 | .352 |
| wood friction .5 | .668 | .532 | 103 | 20 | |
| arms and jaws as the rig's, photographs | .678 | .544 | 112 | 20 | .169 |
| the hand where the blocks are (next section) | .711 | .604 | 117 of 211 firm ones (103 before) | 20 | .164 |
| every start block on its own pixels, faces that carry evenly | .751 | .660 | 133 of 211 firm ones | 19 | .159 |

The camera, fingers and arms gain .033 ± .013 over the row above, and 15 of the 21 rollouts are
better. Three are clearly worse: a3c670a4 (-.10), 190c6063 (-.06) and 7725d6f4
(-.04). Grasps are counted by the stricter rule below, with the row above
recounted the same way. These rows are scored at the same frames, one in two seconds.

The new starts gain .040 ± .021 more, most of it where the start was wrong. The
fit was worked out on the worst of these same starts, so rollouts to come may
gain less: 820ca632 .37 to .74, 190c6063
.58 to .77, a3c670a4 .49 to .61. Two are worse, ae35efec and b6aaee02, by .07.
2578b985 is measured with its ten blocks.

## Where the hand meets the blocks

With the four steps above, 108 of the 112 grasps that ended differently were the
simulated jaw closing on nothing. The blocks were not where the hand was, for
three reasons, each measured on the recordings and none fitted to the overlap:

* **The static camera's pose is 6.8 mm off along the table's y** (away from the
  arms' pedestal). A block a jaw lets go of lies centred between the pads; over
  60 releases the camera saw it within 1 mm of there when the jaws closed along
  x, and 5 to 9 mm nearer the pedestal when they closed along y, in every rollout
  alike. The outline of the hand in the video says the same. A replay moves the
  camera by that (`CAMERA_FOUND_OFF` in `dfc_skill_server/fidelity.py`), only
  while the rig has the very pose it was measured for. **The rig's own file is
  not changed**: skills on the real arm still see blocks 6.8 mm off.
* **The fingers end 3.5 mm past the tool centre point**, not at it.
* **An arm gives when it touches something**: 2000, 2010, 1360, 1445, 540, 505
  and 565 N m/rad by joint, from the rig's own torque over deflection. The
  simulated one had 4000 on every joint. A free arm follows as before.

The table also has a friction of its own now (.4; it had the simulator's default
of 1, which wins over the wood's), and the fingers and their bars are solid, not
only their pads. Neither changes the scores by more than they vary by themselves;
they are there because the rig's are so. `--physics arm_kp=4000`,
`table_friction=1` and `finger_shells=0` bring back the earlier values.

A jaw holds something only if it presses with 5 N and has stopped. Nine closings
the skill turned around on halfway used to count as holds of whatever width the
jaw was passing.

**A block lies on its whole face.** The engine holds a flat block at its four
corners, which stand 1.9 times as far out as the face does on average, so a push
turned it too little: 39 and 19 degrees in two pushes of 7725d6f4 where the real
blocks turned about 90 and 35. The rim of the large faces now lies .1 mm lower
(.4 on a GPU, whose contacts are softer): 64 and 32 degrees. Over all rollouts
this changes no score; it is there because blocks are so. `--physics
block_crown=0` brings the corners back.

What is left: errors that add up. With the blocks put right before each one, 186
of 211 firm grasps end as on the rig.

## The start, and putting right

**The start** is the last picture before an arm first moves (until then people
may still be setting blocks out). `real2sim/start_layout.py` finds every block's
place in it:

1. **Each block on its own pixels** (`real2sim/blocks_from_masks.py`). SAM 3 gives
   a mask for every one of `--objects` in the start picture
   (`scripts/block_masks.py`). A block has to cover its mask and show nowhere
   else, may be behind another block's pixels but not in front of them, and has
   to be as far away as the depth says where there is one. Two masks one block
   explains, left and right of something on top of it, are joined. If the
   blocks then stand more than 10 mm in one another the masks were not one for
   each block (SAM 3 cuts across slats lying flush), and the layout is read from
   the depth alone: blocks are added, taken out and replaced as long as that
   brings the picture they would give closer to the camera's.
2. **Hidden blocks, from later looks.** A pose a later look shows a block in is
   tried at the start too. If the start picture could not have shown it there,
   it was there all along.
3. **Supports.** A block that falls in the simulator was held up by one nobody
   saw; one still missing is put under it where the picture could not have
   shown it.
4. **At rest.** The layout settles in the simulator, every block is put back on
   its own pixels, and so on; the settled layout nearest the picture is the
   start. A block that falls is tried in the other poses its mask allows.

On 13 heaps the simulator made, 115 of 117 blocks come out within 5 mm of where
they are, against 93 from the depth alone. The masks there are cut from the true
poses, so this checks the fit and not SAM 3. On the 21 recorded starts, a block's
pixels and its mask overlap .90 on average (IoU), .85 before.

The report's `start` says how many of `--blocks` were placed, how many of them
came from later looks (`from_later_looks`) or as supports (`as_supports`), how
much of the wood in the picture they account for, and how far the layout moved
as it settled (`settled`). This takes three to five minutes a launch. A block
nothing places (outside the picture, or never seen) waits flat at a far corner
of the simulated table, past the camera's picture and the arms' reach, and is
missing from the simulation.

`--physics name=value` measures a simulated world with another physics value,
to try it before it becomes the simulator's; it needs its own `--out`.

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

## The agent that improves the simulator

After every real rollout `dfc-variant-agent.service` (`dfc_skill_server/variant_agent.py`)
gives a model one session. It looks at the rollout's first frame, says how many objects there are and what
they are called, has the rollout measured, and goes through its interactions and
pictures to find where simulation and recording part and why. Then it works on
the simulator as an evolutionary strategy would.

* **Variants** (`real2sim/variants.py`). A variant is a set of numbers in place of
  the simulator's own: the world's `PHYSICS` and the pictures' `LIGHT`. Each has a
  parent and the idea it was made for. Variant 0 is the code as it is.
* **The agent decides** which variants to branch from, how many lines to pursue, on
  which rollouts to test, what to prune and when to try something else. No
  rule keeps or drops a variant, and nobody approves one.
* **The leader** is the best scorer, and what the Sim tab shows: the highest mean
  IoU among the variants tested on every rollout and not pruned; of those behind it by no more than
  one standard error, the lowest DISTS. Its films replace the Sim tab's when it changes.
* **A score holds** for one simulator code, one start and one variant. After a change to
  `clients/dfc_sim_world` or to a start, it has to be measured again.

It cannot touch the scoring, the recordings, the code or the rig. Skill trials
(`scripts/sim_trials.py`) use the simulator as its code has it, unless
`DFC_SIM_SETTINGS` names a variant's file.

A replay lasts about as long as its rollout and takes a core; up to 40 run at
once. The moment a rollout starts they are all stopped, and started again once the
rig has been idle for a minute. A model that cannot be reached is tried again
every 15 minutes. `--budget-usd` and `--hours` bound a session, `--profile` says whose
model works (the Agent Manager's profiles).

    scripts/dfc-variant-agent --launch <id> --profile claude --budget-usd 5 --hours 8
    scripts/sim_fidelity.py --settings runtime/agent/sim/variants/3.json --starts-from runtime/agent/sim/fidelity ...

## What it cannot see

- **Some starts are still wrong.** On 2026-12-26, 180 of the 189 blocks of 21
  rollouts were placed. The missing ones lie outside the picture or under a
  heap that is never seen from above, and a few heaps (820ca632, ffc00d49,
  0c2d0ae5, 521668a3) settle visibly away from their picture. `settled` and
  `wood_accounted_for` say so for each launch.
- **Blocks flush in one slab** can be read running the other way where the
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
within 5 mm and 3° of where they are. On 2026-12-26: 95 of 108 blocks on 12
heaps (reading one block at a time: 88). Twelve of the misses are blocks of a
flush slab read running the other way, since the simulator's picture has no
seams; the last is 6 mm off.
