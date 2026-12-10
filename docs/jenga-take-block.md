# One round of Jenga: take a loose block out

`skills.jenga_round` (in `~/cijntje-skills/skills/jenga.py`) finds a loose block in
a Jenga tower and takes it out with the right arm alone, without putting it back
on top. `jenga_take_block` is the built-in `run(robot)` program that calls it
with the rig's calibration; a program written by `dfc-agent` can call the same
skill.

It was written on 2026-12-08 for the wooden tower on the rig: 6 layers of three
15 x 5 x 3 cm blocks. It has run in simulation and through the agent's offline
check against that tower. **It has not yet run on the arm.**

## Sequence

1. **Look.** From its starting pose the arm is out of the picture. Stereo depth
   gives the tower's place, turn and height; the seams between block ends in
   the left image tell which layers face the camera end-on.
2. **Choose.** Blocks with an end toward the camera, in a layer that stands
   without them (any block of a full layer; the side block of a layer that has
   lost its other side block). The top layer is left alone, and layers too low
   for the gripper to lie level over the table (the bottom two for 3 cm blocks).
   Higher layers first, the middle block before the sides.
3. **Probe.** The closed fingertips (18 x 14.5 mm) push the block's near end
   at 4 mm/s while the arm's external force is read. Past `max_push_force_n`
   (1.5 N) the block is tight: the push stops and the next candidate is tried.
   A block that slides is pushed 3 cm out the far side.
4. **Check.** Back at the starting pose the camera looks again. If the tower
   moved more than 1 cm or changed height, the round stops with an error. If
   the block's end is still seen flush with the near face, it stops too
   (`push_not_seen`).
5. **Pull.** The gripper comes round the side, takes the protruding end with one
   finger above and one below, and draws the block straight out at 1 cm/s,
   again reading force (3 N stops it and lets go: `stuck`). The block is rolled
   a quarter turn so the fingers point down, set on the table on its side
   beyond the tower, and released. The arm returns and the camera confirms the
   tower still stands.

Every move is planned before the first one starts, and the gripper's path is
checked against the tower and the table with a simple model of the gripper. The
arm's links are checked by the planner against each other, the table and the
calibration's `obstacles` (`skills.jenga_motion` builds those planner
arguments). The links are not checked against the tower, and the rig's coarse
`tool_boxes` are left out, since they would rule out every pose at the tower.

If no candidate block can be reached under those checks the round raises an
error before anything moves, and says so when a calibration obstacle is the
reason.

## What the scene has to look like

- A whole tower of three-block layers on the calibrated table, one side facing
  the static cameras within about 35 degrees, its camera-facing side and its
  top inside both images.
- The arm at rest out of the cameras' view of the tower, gripper empty. The
  `jenga_take_block` task homes to the default task's home pose, which is.
- Room beyond the tower (away from the camera) for a block to come out: about
  20 cm of free table.
- The arm must publish its wrench (`<side>/wrench_world`). Without it the
  program stops before moving.

## Running it

With the agent (a model writes the program, which calls the skill):

```bash
dfc-agent "Play one round of Jenga with the right arm: find a loose block in the tower and take it out without knocking the tower over. Do not put it back on top." \
    --rig right_only --sides right --task jenga_take_block \
    --parameters runtime/calibrations/jenga_take_block.parameters.json \
    --example jenga_take_block --stereo-url http://127.0.0.1:28093
```

Without a model:

```bash
python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime \
    runtime/calibrations/jenga_take_block.parameters.json --program jenga_take_block
```

Either waits for you to start an eval with `policy=stream task=jenga_take_block`.
The control service runs from another checkout: that task file has to exist
there too (it sets the home pose and a 10-minute horizon; the `default` task's
horizon is too short).

`runtime/calibrations/jenga_take_block.parameters.json` is the stacking
calibration plus `block_size_m`. Optional `jenga` in it holds keyword arguments
for `skills.jenga_round`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `max_push_force_n` | 1.5 | A block that resists more than this is tight |
| `max_pull_force_n` | 3.0 | Pulling force that stops the pull |
| `push_m` | 0.03 | How far a loose block is pushed out (at most the 3.5 cm slender fingertips) |
| `creep_speed_m_s` | 0.004 | Speed of the probing push |
| `protect_top_layers` | 1 | Top layers never touched |
| `max_attempts` | 4 | Blocks probed before giving up |
| `fast` | true | Use the fast stereo model |
| `finger_m` | [0.009, 0.0145, 0.035] | Slender fingertip: thickness, width, length (GN01) |
| `motion`, `slow_motion` | `skills.jenga_motion(calibration, gripper=True)` at 0.25 rad/s / `skills.jenga_motion(calibration, 0.15, 0.4)` | Planner arguments for the long moves and for moves near the tower. The long moves also check the gripper and wrist camera (`tool_boxes`) and are slowed until the fingertips stay under 0.2 m/s |
| `keep_out` | true | How the skill's own planning treats the calibration's `obstacles`. `true`: it plans around them. A number: it plans as if the arm may reach that many metres into them (each box shrunk by that on every face). `false`: it plans as if they were not there. This shapes what the skill proposes, not what the arm may do: the control service's workspace gate checks every streamed target against the rig's keep-out volumes, mount and table and ends the run at the first that fails |

`robot.results["jenga"]` carries `status` (`removed`, `no_loose_block`,
`push_not_seen`, `stuck`), the measured `tower`, and per block tried: forces,
distances, what the camera saw after the push and after the pull.

## The mount is always an obstacle

Every collision-checked plan a program asks for (`robot.planning.joint_path`,
`cartesian_path`) also checks the arm's links, base link excepted, against the
rig's mount: the pedestal, part by part, and the static camera on it
(`tools/rig_model.py`, boxes in `assets/robot/mount_collision.json`). No
argument leaves it out, and `keep_out` does not touch it: that setting
only concerns the calibration's own `obstacles`. A collision is reported by part,
for example `active.link5 / static_camera`. The viewer shows the boxes as the
"Mount collision boxes" layer. Not covered: the other arm (give it as
`other_arms`), and the gripper against the mount (the Jenga skills check the
gripper only against the tower and the table).

## The offline check stops after the first probe

In `dfc-agent`'s offline check and in `--preflight`, camera frames and force
never change. The round therefore plans everything for its first candidate,
goes through the probe, sees the block's end still in place and ends with
`push_not_seen`. That covers perception of the real tower, reach of every
planned pose, joint limits and speeds of the probe; the grip, pull and set-down
are planned but their rows are not replayed.

## Validation

`tests/test_jenga_round.py`: the skill against a simulated tower at the rig's
calibration, with the real arm model, IK and planner. Blocks slide when pushed
if loose and press back at 1 N/mm if tight; the tower counts as knocked over
above 8 N; fingers entering any other block, or the fingertips missing a block's
end face, fail the test. Covered: measuring the tower, missing blocks,
candidates, a loose block taken out and set down, tight blocks left alone, no
loose block, a block that jams on the way out, a tower seen to move, the frozen
offline check, no force reading, blocks too low.

On the real tower (2026-12-08, nothing sent to the arm): 6 layers, layers 1, 3
and 5 end-on, every visible block in place. Three of the six candidates plan
without the arm touching itself (layer 5 slot +1, layer 3 slots 0 and +1). All
three need the forearm 10 to 20 cm inside the calibration's one obstacle, the
box over the left half of the table: the tower stands at its edge (table x =
0.01 m; the box covers x < 0). With that box respected the offline check
fails with "none of the 6 candidate blocks can be reached".

On 2026-12-09 the round was run on the real arm with the box dropped
(`"keep_out": false`). The first move folded the arm over
towards the left half and its own mount and was E-stopped after 3.5 s. With
the mount modelled, those same poses put link 5 or 6 inside the pedestal.
Since then the control service checks every streamed target itself (the
workspace gate, `policy/workspace_gate.py`): arm, gripper and wrist camera
against the arm, the mount, the table and the keep-out volumes of the rig's
calibration file. The first target that fails ends the run with the arm
holding the last clear target; replayed, the E-stopped move ends about two
thirds of the way along, at the keep-out box. The skill is not the gate: it
still accepts `keep_out: false`. Its own planning now also checks the gripper
and wrist camera on the long moves, and those moves are slower.
With the tower where it stood that day no block is reachable; the tower has to
move away from the mount and the centre line.

## What is not known yet

- **Force numbers on wood.** 1.5 N and 3 N come from block weight and friction
  estimates, not from measurement. The wrench was quiet at rest (0.01 N); what
  it reads while the arm creeps is unmeasured. Expect to tune both limits on
  the first runs.
- **How stiff the push is.** The stream policy runs the arm in joint impedance.
  If force on a tight block rises faster than the 100 Hz loop can react, the
  push overshoots the limit; the simulation assumes 1 N/mm.
- **Calibration error at the fingertips.** The fingertips have about 8 mm of
  room above and below inside a block's end face.
- **Seam reading.** Which layers are end-on comes from image contrast (ratio
  2.3 to 4.0 on the rig's frames; 1.5 is required). Different light may need a
  look at `end_on_margin`.
- Blocks whose long side faces the camera are never taken: only one of their
  layer's three blocks is visible, and the arm cannot reach the far side.
