# Orange sponge into the front-right compartment

`pick_orange_sponge_to_box` is a separate policy with its own task, dataset and
stream runner. It uses the right arm, SAM3, FoundationStereo, and the existing
streaming controller. Trajectories and commands run at 100 Hz; collision handling
is external. The original pickup policy is unchanged.

## Full sequence

1. Detect the sponge and front-right compartment and plan the complete sequence.
2. Approach, reacquire both targets, and replan the grasp.
3. Grasp and lift. Verify the height increase from the visible 3D surface;
   a clipped lift image does not trigger grasp-geometry rejection.
4. Reacquire the destination, raise above the rim, and transfer.
5. Rotate and lower the sponge, open gradually, then retreat.
6. Verify that the sponge rests in the compartment after the gripper leaves.

The grasp estimator fits the broad upward-facing sponge surface, including a
surface tilted against a divider. It preserves the measured size and the known
thickness for placement. Full visibility is required to estimate a new grasp;
post-grasp verification does not attempt to estimate a new grasp.

The current calibrated setup uses **upright placement**: the long sponge stands
on its short end. The flat attempt released the sponge leaning across a divider,
so upright placement uses its width and thickness as the horizontal footprint.
The hand approaches from the image-right exterior of the tray. Upright success
requires the observed sponge center in the compartment, its lower points near
the floor, and its top near the expected standing height.

## Configuration and execution

Select `policy=pick_orange_sponge_to_box task=pick_orange_sponge_to_box`, with
`policy.code.parameters_file` pointing to the calibrated JSON. For streaming,
select `policy=stream task=pick_orange_sponge_to_box` and use the dedicated runner:

```bash
python examples/run_sponge_to_box_stream.py /home/flexiv/dual-flexiv-control/runtime \
  /absolute/path/to/pick_orange_sponge_to_box.parameters.json --preflight
```

Put this checkout's `src` and the stream checkout's
`clients/dfc_policy_client/src` on `PYTHONPATH`. Preflight reads live observations
and plans all stages without sending commands. To execute, omit `--preflight`
and start the evaluation in the existing session. Automatic homing is disabled.

The calibrated local file is
`runtime/calibrations/pick_orange_sponge_to_box.parameters.json`; the uncalibrated
template is `examples/pick_orange_sponge_to_box.parameters.json`.

| Parameter | Default | Current local value / meaning |
| --- | --- | --- |
| `placement_orientation` | `flat` | `upright` for the current short compartment |
| `sponge_thickness_m` | Initial surface height above table | `0.037`, from the prior table observation; required to correctly place a sponge grasped from a raised or tilted support |
| `compartment_region` | None; segment empty floors | `[0.58, 0.58, 0.94, 0.86]`, a visible front-right floor patch relative to the detected box bounding box |
| `check_compartment_fit` | true | false at the operator's request |
| `box_clearance_m` | 0.04 | Clearance above the rim during transfer |
| `placement_margin_m` | 0.005 | Margin for optional footprint checks |
| `release_gap_m` | 0.008 | Gap above the support before opening |
| `placement_height_tolerance_m` | 0.02 | Flat-placement height tolerance |
| `release_seconds` | 1.0 | Opening duration |

The configured region bypasses the empty-floor classifier; its metric position
still comes from fresh stereo. Update it if the tray layout or camera viewpoint
changes. Disabling the fit gate does not disable final placement verification.
Joint limits and trajectory velocity/acceleration limits remain in the planner;
stale telemetry and controller rejection still stop the stream runner.

## Validation

79 targeted policy, code-runtime and planning tests pass. Coverage includes
clipped post-lift views, a clipped sponge that failed to lift, tilted-face pose
recovery, complete sequencing, upright support geometry, and distinguishing an
upright sponge resting in the cell from one still held above it.

The physical flat-placement run completed grasp, verified a 119 mm lift,
transferred, opened, and retreated with zero rejected controller targets. Final
verification correctly rejected the sponge leaning across the divider.

The corrected tilted-grasp/upright sequence passed live preflight. Its physical
retry was blocked by the right arm's E-stop and never moved the arm. That dry-run
evaluation ended; its waiting runner was terminated. Upright placement still
needs physical validation after the operator makes the robot ready.
