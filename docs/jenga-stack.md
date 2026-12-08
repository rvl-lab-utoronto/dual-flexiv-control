# Jenga-style stack of the foam blocks

`jenga_stack` is a `run(robot)` program for the right arm. It finds the loose
foam blocks (orange, green, blue) with SAM3, measures them with FoundationStereo
and stacks them at a fixed spot on the table: two blocks per layer, side by side
with a finger-wide gap, each layer turned 90 degrees from the one below. Longer
blocks go lower. A block left over, or one whose thickness matches no partner,
becomes a single centred layer.

## Sequence

1. From its starting pose, look once: segment each colour, measure every block.
2. Refuse to start if the arm is waiting over the stack site, if the site is
   occupied or not seen by both cameras, if fewer than two blocks can be
   measured, or if the arm cannot reach every slot.
3. For each block, bottom layer first: find it again, approach, grasp across its
   width, lift, carry over the stack, set it down, open just enough to let go,
   back up, and return to the starting pose.
4. Measure the top of the block just placed from fresh stereo. If it is not
   where it should be, stop; nothing else is picked up.

The next layer is built on the measured height of the one below, not the planned one.

## What the scene has to look like

- Each block lies flat on the table, completely inside the left image and seen
  by the right camera too. A block the right camera sees only part of is passed
  over, because its measured centre would be wrong. On 2026-12-07 the blocks in
  the tray were mostly outside the right camera's view: both cameras cover only
  about 0.45 x 0.35 m of table, to the right of the tray.
- A leaning block is passed over unless `block_thickness_m` is set; it is then
  grasped by its sloping face and set down level.
- Nothing is on the stack site (`stack_center_table`, within about 12 cm).
- The arm starts off to the side of the stack site: its gripper at least 27 cm
  from `stack_center_table`, measured across the table. It returns there to
  look after every block. The 2026-12-07 demos start with the gripper 15 cm
  above the middle of the table the cameras see, which is over any stack site
  in view, so a run started from that pose is refused. The arm is not moved
  for you: jog it aside, or give the task a start pose and let the evaluation
  home to it.
- The gripper may be in the picture. Its points are left out of the depth, and a
  block it partly hides is passed over.

Every block passed over is listed with its reason in `results["jenga_stack"]["skipped"]`.

## Running it

Select `policy=stream task=jenga_stack` and use the stream runner:

```bash
python examples/run_code_policy_stream.py /home/flexiv/dual-flexiv-control/runtime \
  runtime/calibrations/jenga_stack.parameters.json --program jenga_stack --preflight
```

`--preflight` reads the live cameras, plans the first block and sends nothing.
Omit it and start the evaluation to run. The SAM3 and FoundationStereo services
must be up; they run on this machine, see [perception-servers.md](perception-servers.md).

`runtime/calibrations/jenga_stack.parameters.json` is the sponge calibration plus
the stack settings; `examples/jenga_stack.parameters.json` is the uncalibrated template.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `stack_center_table` | required | Stack centre, `[x, y]` in the calibrated table frame [m]. Locally `[0.04, -0.20]` |
| `stack_yaw_rad` | 0 | Direction of the bottom layer's blocks in the table frame |
| `max_layers` | 4 | Layers to build at most |
| `blocks_per_layer` | 2 | 1 gives a single crossed column |
| `layer_gap_m` | 0.04 | Space between the two blocks of a layer, for the fingers |
| `block_thickness_m` | none | Thickness to assume for a leaning block |
| `thickness_tolerance_m` | 0.012 | Two blocks share a layer only if this close in thickness |
| `height_tolerance_m` | 0.015 | Allowed error in a placed block's measured top |
| `stack_clearance_m` | 0.06 | Clearance of a carried block over the stack |
| `release_gap_m` | 0.006 | Height the block is let go from |
| `release_margin_m` | 0.012 | How far each finger opens away from the block |
| `stack_zone_radius_m` | 0.16 | Blocks inside this radius of the centre count as the stack |
| `block_colors`, `color_hsv` | orange, green, blue | Colours to look for and their HSV ranges |
| `arm_radius_m` | 0.15 | Points this close to the tool axis are the gripper, not the scene |
| `arm_wrist_m` | 0.25 | How far up the wrist from the flange that applies |

Collision checking is off, as in the sponge programs: the arm's path between
the stock and the stack is not checked against the tray or other blocks.

## Validation

`tests/test_jenga_stack_policy.py` runs the program against a simulated block
world built from this rig's calibration: boxes that can be grasped, carried and
dropped, a rendered stereo camera, and stand-ins for the two services. The arm
model, IK and planner are the real ones. The camera also sees the gripper. It
covers a four-block stack, a leftover block, a leaning block, blocks the right
camera cannot or can only partly see, a block hidden behind the arm, an arm
waiting over the site, a failed grasp, and the refusals before moving.

With the real SAM3 and FoundationStereo (2026-12-08, on stored frames from the
2026-12-07 demos, nothing sent to the arm):

- SAM3 returns one clean mask per block for all three colours with the
  program's prompts, at scores of 0.86 to 0.98.
- The loose orange block measures 12.1 x 4.4 x 3.7 cm in four episodes, the
  same to within a millimetre with `foundationstereo_fast`.
- Blocks in the tray are passed over for the right reasons: no depth, clipped,
  partly seen, or leaning 29 to 40 degrees.
- The first real frames showed the program taking its own gripper for
  "something 0.24 m tall" on the stack site. That is what the arm handling
  above fixes. With the real gripper's points removed, sites beside the block
  read as clear and a site on the tray wall reads as occupied.

Not yet done: a run on the arm, and a real scene the program accepts. The demos
have one loose block and the arm over the site, so every stored frame is
refused. Planning a first pick from real perception needs at least two blocks
lying flat in view of both cameras and the arm parked aside; `--preflight` on
such a scene is the next check.
