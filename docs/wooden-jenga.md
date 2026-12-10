# Wooden Jenga: feel every block, take the loosest

`policy=wooden_jenga task=wooden_jenga` plays one round of Jenga with the right
arm on the wooden tower (layers of three 15 x 5 x 3 cm blocks). It does not pull
the first block that gives way. It touches every block it could take, measures
how much force each needs to slide, and only then removes the one that slid
most easily. The block is set down on the table, not put back on top.

It has run in simulation and been checked offline against the real tower's
camera frames. **It has not run on the arm.**

## What it does

1. **Look.** With the arm at its starting pose, out of the static cameras'
   view, the tower is measured from the `static_depth` stream: where it stands,
   its height, which layers face the camera end-on, which blocks are there.
2. **Plan.** Every block that may be taken (an end toward the camera, in a
   layer that stands without it, not in the top layer or the bottom two) is
   planned completely: poke, grip, pull, set-down. Blocks the arm cannot take
   are dropped here, before anything moves.
3. **Test.** Each remaining block gets a 5 mm push with the closed fingertips
   at 4 mm/s. The arm's external force is read on every 100 Hz target:
   - contact is where the force passes 0.25 N;
   - the force while the block slides is recorded (`slide_force_n`): it is the
     friction of whatever rests on that block;
   - past `max_push_force_n` (1.5 N), or one raw reading past twice that, the
     block is tight and the fingertips back off on the next target.

   After each test the arm returns to its starting pose and the tower is
   measured again. If it moved more than 1 cm or changed height, the round
   stops with an error.
4. **Choose.** Tight blocks are out. Of the rest, the one that slid with the
   least force is taken; a block where no contact was felt (it may have been
   missed) ranks after every block that was felt.
5. **Remove.** The chosen block is pushed on until 3 cm of it sticks out the
   far side, the tower is measured again (its end must be gone from the near
   face), and the block is gripped by the protruding end, drawn out at 1 cm/s
   under a 3 N limit, rolled a quarter turn, set on the table and released. A
   last look confirms the tower still stands.

The skills are `jenga_push`, `jenga_rank` and `jenga_best_round` in
`~/cijntje-skills/skills/jenga.py`; the planning, grip and pull are the ones
`jenga-take-block.md` describes. The program is `policy/programs/wooden_jenga.py`.

## Temporary poke-only mode

Set `"poke_only": true` under `jenga` in the runner's parameters JSON to
stop after pushing the loosest reachable block 3 cm (the default `push_m`).
It tests and ranks blocks as usual, checks the tower after the final push,
then returns home with the gripper open. The block stays partly in the tower.
Grasp, pull and set-down paths are neither planned nor executed; force limits,
tower checks and collision checks still apply. Success is reported as `pushed`;
`push_not_seen` still means the camera could not confirm the push.
On this rig, `runtime/calibrations/wooden_jenga_poke.parameters.json` enables
this mode for the original `wooden_jenga` program. The shared take-block
parameters file is unchanged. Set `"poke_only": false` or remove the key to
restore full removal.

## The two depth streams

The policy asks for both (see `policy-streams.md`); they run only during its run.

- `static_depth` measures the tower at the start and after every test, push and
  pull. No model call is made by the program: the stream is already flowing, so
  a look costs a 0.6 s pause, not a round trip.
- `wrist_depth` is read from the staging pose 12 cm in front of a block, before
  and after it is pushed. The difference between the two frames, taken from the
  same pose, needs no camera calibration: `seen.moved_m` is how far the block's
  end went in, `seen.elsewhere_px` how many other pixels changed by more than
  2 mm (neighbours dragged along). **It is recorded with each test and decides
  nothing yet**: the wrist camera's infrared stream has never run on the rig.

## In the dark

The tower was measured from the rig's frames on 2026-12-09 with the room dark
(static left image mean brightness 27 of 255): 6 layers, 18.2 cm, layers 1, 3
and 5 end-on, every visible block in place, the same spot as on 2026-12-08.
Depth is unaffected. The one thing darkness weakens is telling end-on layers
from the seams between block ends: the contrast ratio was 1.79, where 1.5 is
required and 2.3 to 4.0 was measured in the light. If the look fails with "the
image does not show clearly which layers face the camera end-on", it needs more
light on the tower's camera-facing side.

## Running it

It is a streaming policy: the program runs outside the control service, sends
targets at 100 Hz and gets the arm's force reading with each observation.
In-process code policies get no force reading, so it cannot run as one.

Perception server first:

```bash
~/dfc-perception/serve.sh start foundationstereo_fast
```

The program, which then waits for a run:

```bash
python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime runtime/calibrations/jenga_take_block.parameters.json --program wooden_jenga --policy wooden_jenga
```

Then start an eval with `policy=wooden_jenga task=wooden_jenga` on
`rig=right_wrist`. The control service must run code that has this policy, this
task, the policy streams and the wrist camera's `ir_left`/`ir_right` views.

Offline check, nothing sent to the arm (needs the arm's telemetry; uses one
stereo model call instead of the streams):

```bash
python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime runtime/calibrations/jenga_take_block.parameters.json --program wooden_jenga --preflight
```

Settings go in the parameters file under `jenga` (keyword arguments of
`skills.jenga_best_round`):

| Argument | Default | Meaning |
| --- | --- | --- |
| `poke_only` | false | Test, rank and push only; skip grasp, extraction and set-down |
| `test_m` | 0.005 | How far each block is pushed to test it |
| `max_tests` | 6 | Blocks tested at most |
| `max_push_force_n` | 1.5 | Above this a block is tight |
| `max_pull_force_n` | 3.0 | Pulling force that stops the pull |
| `push_m` | 0.03 | How far the chosen block ends up pushed out |
| `creep_speed_m_s` | 0.004 | Speed of every push |
| `settle_s` | 0.6 | Pause before each look, so the depth frame is of a still scene |
| `protect_top_layers` | 1 | Top layers never touched |
| `keep_out` | true | How the skill's own planning treats the calibration's `obstacles`: `true` plans around them, a number of metres plans as if the arm may reach that far in, `false` plans as if they were not there. It does not change what the arm may do: the control service's workspace gate enforces the rig's keep-out volumes regardless |

`robot.results["jenga"]` carries `status` (`removed`, `no_loose_block`,
`push_not_seen`, `stuck`), the `tower`, one entry per candidate in `tests`
(why skipped, or contact, forces, distance, what the cameras saw), the
`ranking`, and the `block` taken.

## Before a run on this rig

- **Reach.** The tower stands where it did on 2026-12-08, at the edge of the
  calibration's obstacle (the box over the left half of the table). Every
  candidate needs the forearm inside that box, so with it respected the round
  stops before moving: "none of the 6 candidate blocks can be reached". The
  tower has to move away from the centre line and the mount. Dropping the box
  in the skill's planning (`"keep_out": false`) led to the E-stopped run of
  2026-12-09. The skill still accepts that setting, since it only proposes
  moves; the control service's workspace gate now ends such a run when the
  first target would enter the box, the mount or the table.
- **The arm.** On 2026-12-09 the right arm's node was down (`arms_down`), so
  no check with the arm's real joint angles was possible.

## Not known yet

- Force numbers on wood: 0.25 N contact, 1.5 N tight and 3 N pull are
  estimates. A block carrying its even share of three layers may need more
  than 1.5 N and be called tight; that is the cautious side.
- What the wrench reads while the arm creeps in joint impedance.
- Whether 5 mm is enough to tell blocks apart, and whether a 5 mm push
  disturbs the layers above.
- Everything about `wrist_depth` on the real camera.

## Validation

`tests/test_wooden_jenga.py`, on the simulated tower of `test_jenga_round.py`
with the real arm model, IK and planner: blocks with different friction are all
tested before any is gripped and the one with the least is taken; tight blocks
are never chosen; nothing is taken when all are tight; both depth streams are
read and the wrist view reports each push; a stale static frame stops the round
before it moves; a missing wrist frame does not; a tower that moves during the
tests stops it; the frozen offline check; no force reading.

## Right-arm-side variant

`wooden_jenga_right` is a separate program, policy and task. It approaches the
lateral tower face nearest the right arm's base, not the right side of the
camera image. Its block IDs are relative to that approach; it targets the
alternating layers whose ends face that side. It always uses poke-only mode:
test, rank, push the loosest block 3 cm, check the tower and return home.

Run the external program with the dedicated parameters file:

```bash
PYTHONPATH=src:clients/dfc_policy_client/src /home/flexiv/dual-flexiv-control/.venv/bin/python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime /home/flexiv/dual-flexiv-control/runtime/calibrations/wooden_jenga_right.parameters.json --program wooden_jenga_right --policy wooden_jenga_right
```

Use the checkout containing this variant as the working directory. Select
`policy=wooden_jenga_right task=wooden_jenga_right` for the eval. It inherits both depth streams and uses its own starting pose for the wrist camera side view.

The variant considers rows **1, 3 and 5** counting from zero at the table.
Static stereo locates the tower and measures its height and orientation.
With the rig's dedicated parameters, calibrated wrist depth verifies which
block ends are present on the approach face. The arm holds its starting pose
while the camera captures the depth frame. Full-length block sides on two
different layers must agree on the face location before the arm plans a poke.
Unknown slot occupancy, insufficient table clearance, and collisions can each
exclude a candidate. A successful round reports `pushed`.

## One visit to the face: `wooden_jenga_sweep`

`wooden_jenga_sweep` is the faster successor of `wooden_jenga_right`: the same
face (nearest the right arm), the same rows (1, 3 and 5 from zero), the same
starting pose, parameters file and depth streams, and the same result: the
loosest block pushed 3 cm and left protruding, status `pushed`. It is a
separate program, policy and task; `wooden_jenga_right` is unchanged. The
skills are in `~/cijntje-skills/skills/jenga_sweep.py` (`jenga_sweep_round`,
`jenga_sweep_plan`, `jenga_touch`, `jenga_hide_far_side`).

```bash
PYTHONPATH=src:clients/dfc_policy_client/src /home/flexiv/dual-flexiv-control/.venv/bin/python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime /home/flexiv/dual-flexiv-control/runtime/calibrations/wooden_jenga_right.parameters.json --program wooden_jenga_sweep --policy wooden_jenga_sweep
```

Then start an eval with `policy=wooden_jenga_sweep task=wooden_jenga_sweep` on
`rig=right_wrist`.

What it does differently, from the three runs of `wooden_jenga_right` on
2026-12-09 (recorded in `datasets/dfc/wooden_jenga_right_eval_wooden_jenga_right`):

| In those runs | Here |
| --- | --- |
| A block took 44 s to test: 9 s to the tower, 5 s in, 7 s creeping, 5 s out, 9 s back to the start, and looks in between | The arm goes to the face once and moves block to block 4 cm in front of it, top row first, each row the other way. About 5 s a block |
| Straight moves stopped at every 5 mm waypoint (22 mm/s on average) | The planner's path is followed at a steady 80 mm/s |
| The gripper was turned with the wrist camera underneath: at row 3 its mount was 11 mm below the table top in the model, and the run was stopped by hand | The gripper is turned whichever way keeps it and its mount highest (camera on top: 49 mm clear at row 3). Each planned block reports `table_gap_m`; a block is offered only if every pose of its moves keeps `table_margin_m` |
| Row 1 was left out: a level gripper body would lie on the table | Row 1 is poked with the gripper tilted 16 degrees, fingertips down, 19 mm clear; the push there is shortened to 22 mm so the tilted fingertips stay inside the block's end |
| The cameras put the face 12 to 14 mm from where it was felt; the creep covered 25 mm at 4 mm/s for every block | The first touch searches 25 mm at 12 mm/s; each touch tells the next where the end is, and from then on only the last 8 mm are slow |
| A run with a gripper that had not been homed tested blocks with open fingers | The fingers' measured opening is read open and closed (`robot.gripper_width`), waiting up to 3 s for them to close (in run 3 they finished 1.2 s after the command did); if they did not close the round stops before the arm leaves its starting pose |
| The second look could fail on its own evidence | After the push the block sticks out of the far side: that is left out of the second measurement, and which layers lie which way is taken from the first look |

The tower is looked at twice, before and after, not after every block: between
blocks the only check on it is the force limit. If the second look finds the
tower moved, the round ends with that error.

### What went wrong on the first run, and what changed (2026-12-10)

The video and force record of run 5 (2026-12-09 18:38) show two planks pulled
out of the tower, both by the fingertips on their way back from a block's end.
At 23 s, testing layer 6 slot 0, the top plank above came out with them and
fell off at 25 s. At 41 s, testing layer 4 slot -1, the plank above (layer 5)
came out the same way. At 64 s a person pushed it back in. The round went on
both times and reported nothing. The raw force sensor tells the same story: on
the way out of both blocks (and, more weakly, out of layer 6 slot -1, the
first one) the fingertips carried 0.65 to 1.2 N pushing down on them and were
held back. Clean retreats carried under 0.2 N. The fingertips' middle was at
the modelled middle of each block. The wrist camera, with the fingertips drawn
into its image, puts their top edge in the seam above at rows 3 and 5. The
model's layers sat about 7 mm high, because their height comes only from the
table and static camera calibration (see the calibration state: the static
camera's pose is known to be off by 1 to 2 cm). Touch had corrected only the
depth of the face.

| In run 5 | Now |
| --- | --- |
| Layer heights came only from the table model and the static camera | Before any block, the fingertips come down on the top of the tower from above the first block: up, over to 16 mm inside the face, down at 12 mm/s for the last 12 mm. Every block is aimed from the height felt and the visit is planned again (about 9 s, plus 4 s planning with the arm still). If nothing is felt within 20 mm below the modelled top the round goes back: `top_not_felt` |
| The way back from a block ignored force | The first 8 mm back are at 15 mm/s and watched. Force over 0.35 N held for 1 mm, once the fingertips are 1.5 mm off the end, means something rides on them. They stop, step down until the load has been gone 1 mm (at most 4 mm), and come back that much lower |
| Nothing noticed what was pulled out | The block above is poked at the same place, 4 mm under its middle, until its face is back where the end below it was felt. Every later poke runs 4 mm lower (each block's lowered line is planned with the rest). If it will not go back, no other block is touched, the arm goes back, and the status is `disturbed` |
| `push_not_seen` although the block was 22 mm in: the slot test measures against the modelled face | The second look also measures each block's end against the faces of the layers above and below it at the same place, in the same image (`recess_m`). Half the push or more (at least 8 mm) counts as `pushed` |

Second run with these changes, 2026-12-10 14:50 (skill server, commit
`c5162c2`): the top was felt 8.9 mm under the model and the visit planned
again; row 1 left out as expected. Layer 6 slot -1 slid (0.56 N). Layer 6
slot 0 was tight (1.57 N), and on the way back the guard took the block's own
push, still in the smoothed reading 1.5 mm back, for 1.37 N riding on the
fingertips. Nothing had moved: the raw sensor and the arm's estimate both had
the force across the fingers under 0.3 N. The plank above was then poked, felt
nowhere short of its face, and the round ended `disturbed` after two blocks.
In the force records of both runs, what rode out pushed across the fingers
(0.5 to 1.3 N for 15 mm or more) while a block's push and the arm speeding up
show along them (at most 0.3 N across on clean retreats). Since then the guard
watches only the force across the fingers, with their axis taken from how the
block pushed back, starting once that push has let go (0.4 N held 1.5 mm). A
plank felt in its place when it is poked to be put back counts as in place
(`in_place`), and the round goes on without aiming lower. The operator's
`push_m` is limited to 30 mm, what the skill accepts (a launch with 0.05 m
started and stopped at once). Runs from the skill server did not get the
measured finger opening, so the closed-finger check was skipped; the skill
server now passes it on (`observation.gripper.<side>`).

What the change costs on this rig: with the tower felt about 7 mm lower, row 1
(tilted 16 degrees) comes 12 mm from the modelled table, under the 15 mm
`table_margin_m`, so it is left out. That stays so until the table model is
corrected (a person's decision) or the margin lowered.

Settings go in the parameters file under `jenga` (keyword arguments of
`skills.jenga_sweep_round`; `poke_only`, `max_tests`, `creep_speed_m_s` from
the older programs are ignored):

| Argument | Default | Meaning |
| --- | --- | --- |
| `allowed_rows` | [1, 3, 5] | Rows (from zero at the table) that may be tested |
| `table_margin_m` | 0.015 | Least gap between the table and the gripper, camera or mount for a block to be offered. 0.03 leaves row 1 out on this rig |
| `tilts_deg` | [0, 8, 12, 16] | Gripper tilts tried, the smallest that keeps the margin wins |
| `standoff_m` | 0.04 | How far in front of the expected face the arm travels between blocks |
| `test_m` | 0.005 | How far each block is pushed to test it |
| `push_m` | 0.03 | How far the chosen block ends up pushed |
| `max_push_force_n` | 1.5 | Above this a block is tight |
| `contact_force_n` | 0.25 | Change in force that counts as touching the end |
| `search_m` / `refine_m` | 0.025 / 0.008 | Slow distance before the expected end: first touch / later ones |
| `approach_speed_m_s`, `touch_speed_m_s`, `slide_speed_m_s`, `push_speed_m_s` | 0.03, 0.012, 0.006, 0.01 | Fingertip speeds: before the slow part, feeling for the end, the test push, the final push |
| `speed_m_s` | 0.08 | Fingertip speed between blocks |
| `wrist_speed` | 0.5 | Joint speed [rad/s] of the three wrist joints on the move to and from the tower (they turn the gripper over). The other four keep 0.25 rad/s and the fingertips 0.2 m/s |
| `feel_top` | true | Feel the top of the tower before any block and aim from it |
| `top_search_m` | 0.012 | Slow distance before the modelled top on the way down |
| `drop_m` | 0.004 | How far a lowered poke runs under the planned one |
| `drag_force_n` | 0.4 | Force across the fingers on the way back, once the block's push has let go, that means something rides on them |
| `protect_top_layers`, `keep_out`, `settle_s` | 1, true, 1.2 | As above |

`robot.results["jenga"]` adds, per tested block, `tilt_deg`, `table_gap_m`,
`contact_m` and `contact_offset_m` (where the end was felt, and how far that
is from where the cameras put it), `dragged_m`, `drag_force_n`, `lowered_m`,
`released` (what rode out, how hard, how far the fingertips stepped down) and
`aim_lowered_m`; and for the round `top` (felt or why not, `height_m`,
`offset_m` from the model), `disturbances` (each dragged block, whether it was
put back or found `in_place`, and why not), `aim_lowered_m`, `face_offset_m`, `gripper_mm`
(measured open and closed) and `seconds` per stage (`top` among them). Final
`status`: `pushed`, `push_not_seen`, `no_loose_block`, `disturbed`,
`top_not_felt` or `not_reachable` (no block plans at the height felt).

### Checked, and not

- `tests/test_wooden_jenga_sweep.py` (13 tests then, 2 min), on the simulated tower
  with the real arm model, IK and planner: every block of the face is felt in
  one visit and the loosest pushed; the low row is reached tilted with the
  margin kept; the gripper turn follows where the camera hangs; tight blocks;
  no loose block; fingers that do not close; a face 12 mm from where the camera
  put it; a pushed block that widens the camera's view of the tower. Two more
  drive `jenga_touch` alone along a made-up line: a 1 N jolt that is gone
  within half a millimetre is not taken for the block, and a tight block stops
  the push within 3.5 mm.
- Offline, with this rig's calibration and the frames saved of the seven-layer
  tower on 2026-12-09, the arm taken to follow every target and block ends
  12.6 mm nearer than the cameras say: nine blocks tested in 41 s, the whole
  round 77 s (`wooden_jenga_right` in the same replay: six blocks, 324 s). The
  lowest gap between any tool box and the table was 18.7 mm (row 1). Every
  target was accepted by the control service's workspace gate as it stood that
  evening.
- **One run on the real arm, 2026-12-09 18:38** (run 5, dataset
  `dfc/wooden_jenga_sweep_eval_wooden_jenga_sweep`, report
  `outputs/wooden_jenga_sweep/live-01.json`), a person on the E-stop, not
  stopped. Nine blocks tested in 37.5 s, the round 73.2 s. Every touch found
  its block 11 to 16 mm nearer than the cameras put it; five were tight
  (1.5 to 1.7 N within 0.6 mm), four slid at 0.46 to 0.79 N. The gripper read
  99.8 mm open and 1.0 mm closed. The gate accepted all 7782 targets. The
  loosest block was row 1, slot +1 (0.457 N), pushed 22 mm with the gripper
  tilted 16 degrees.
- It ended `push_not_seen`. The second look still counted the pushed block
  as in place: a slot counts as empty only when its face is 18 mm behind where
  the cameras put the tower's face, and they put that face 12 mm too far, so a
  22 mm push read as about 10 mm. It pulled out two planks and reported neither
  (see "What went wrong on the first run" above).
- **The 2026-12-10 changes.** `tests/test_wooden_jenga_sweep.py`
  (20 tests) adds: the top felt where the cameras put it and 7 mm under it
  (fingertips then within 1.5 mm of every end's middle, nothing caught); last
  night's case without the top felt: the plank above rides out 2.5 mm, the
  fingertips step down 3.2 mm, it is pushed back to 1.4 mm, later pokes run
  4 mm lower; a plank that will not go back ends the round `disturbed` with no
  other block touched; no top where it can be ends it `top_not_felt`; and
  `jenga_touch` alone stepping down off a load; a tight block still in a
  reading 0.2 s late, not taken for a load (the committed `c5162c2` takes it
  for 2.5 mm of drag), while a load across the fingers still is; and a load
  on the way back that moved nothing, after which the plank above is found in
  place and the round goes on. The simulated tower
  (`tests/test_jenga_round.py`) now has 2 mm rounded edges: fingertips whose
  upper edge reaches into a seam lift the block above, and it rides out on
  them. Against that, the round as it was on 2026-12-09 pulled the plank 117 mm
  and reported `pushed`. `tests/test_wooden_jenga.py` has the recess check on
  a face 12 mm nearer than modelled with one end 22 mm in. On this rig's model
  (mount, keep-out, the run's start pose and tower), the probe's moves and,
  with the tower 7 mm lower, every move of the visit again pass the control
  service's workspace gate. On the real arm once (above, 14:50), before the
  guard was changed to watch across the fingers.
