# Geometry for robot policies

Use `robot.geometry` in inspection cells or `run(robot)`. The methods run
locally on NumPy arrays. They issue no commands. In the agent, open
`docs(topic="robot.geometry")` for the index or
`docs(topic="robot.geometry.fit_linear_feature")` for a signature and example
of the returned fields. Use `source` with the same topic for implementation details.

For example, given a shaft mask and aligned metric depth from the static camera,
estimate its axis and endpoints in the calibrated arm base.

```python
g = robot.geometry
view = robot.camera_model("static", depth.shape)
points = g.mask_to_world_points(mask, depth, view["K"], view["T_base_camera"])
points = g.filter_noise(points, eps=0.005, min_samples=5)
if len(points) >= 8:
    shaft = g.fit_linear_feature(points, axis_hint=[0, 0, 1])
    print(view["side"], shaft["linearity"], shaft["endpoint_min"], shaft["endpoint_max"])
```

The hint chooses which end is positive. Confirm the tip visually and check
the fit before using it. The default endpoints discard 5% of projections at
each end. A partial mask can shorten the estimated shaft.

## Choosing a method

| Goal | Methods |
| --- | --- |
| Recover camera or base coordinates | `depth_to_point_cloud`, `mask_to_world_points`, `pixel_to_world_point`, `transform_points` |
| Remove arm returns and isolated depth samples | `exclude_robot_points`, `filter_noise` |
| Localize a shaft, rim or face and propose mating poses | `fit_linear_feature`, `fit_planar_feature`, `compute_feature_mate` |
| Estimate upright boxes and drop positions | `compute_obb`, `filter_and_compute_obb`, `compute_drop_position` |
| Propose and rank parallel-jaw grasps | `top_down_grasp_from_obb`, `top_down_grasp_candidates`, `select_top_down_grasp`, `front_grasp_from_obb` |
| Approximate obstacles or a held object | `build_world_config`, `cloud_to_attachment` |
| Compare detections or positions and rotate orientations | `iou`, `compute_xy_distance`, `pose_distance`, `rotate_quat_z90` |

## Frames and planning

- Use metres, XYZ rows, 4×4 parent-from-child transforms and wxyz quaternions.
  For a moving wrist, pass capture-time joints to `camera_model`. Transform
  all views to one base before combining them. Upright boxes assume +Z up.
- Box `size` contains full lengths. The box pose's X axis follows the longer
  horizontal edge. A single visible face cannot tell you the full thickness.
  The grasp TCP closes along X and approaches along +Z. Verify that convention
  against your tool calibration and check jaw span, IK and collision clearance.
- `build_world_config` takes views such as `dict(view, depth=depth, exclude_mask=mask)`
  and returns boxes for `obstacles=`. Review the result. The 16-box budget can
  merge separate objects. Missing depth can hide obstacles.
- `cloud_to_attachment` returns TCP-frame spheres for explicit geometric checks
  and `compute_feature_mate(..., attached_object=...)`. The calibrated planner
  does not include those spheres in its collision checks.

## Tracking a cable

Use `robot.curve` in inspection or a policy. Start with a mask of one open
cable, rope or hose and aligned depth in metres. Pass each result into the
next call to retain the node order and radius estimate. For a moving camera,
update the camera model for each frame and keep the same output base.

```python
view = robot.camera_model("static", depth.shape)
K, pose = view["K"], view["T_base_camera"]
line = robot.curve.fit_centerline(mask, depth, K, pose)
if line["ordered"]:
    line = robot.curve.track_centerline(line, next_mask, next_depth, K, pose)
    print(line["arclength_m"], line["points"][20], line["visibility"][20])
```

A fit returns 40 XYZ points by default. The first endpoint is arbitrary.
An unsuccessful fit returns `ordered=False` and a NumPy array of shape
`(0, 3)`. The fit uses the mask area and curve length to estimate a circular
radius. Pass `radius=` in metres to override it during tracking.

Check `visibility` before using a tracked point. Zero means no local support.
Hidden nodes follow their neighbours, and a wholly missing observation leaves
the previous positions unchanged. A crossing can connect the wrong branches.
Inspect the order and refit after large motions or prolonged loss of visibility.
See `docs(topic="robot.curve")` for the signatures.
