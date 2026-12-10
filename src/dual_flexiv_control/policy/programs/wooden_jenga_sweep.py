"""Feel every block on the tower face nearest the right arm in one visit; push the loosest.

The faster successor of wooden_jenga_right: the same face, the same rows
(zero-based 1, 3 and 5), the same result (the loosest block pushed 3 cm and
left protruding; no grasp), by ``skills.jenga_sweep_round``:

- the arm goes to the face once and moves block to block there, instead of
  returning to the starting pose after every block;
- the gripper is turned so the wrist camera and its mount are on top, away from
  the table, and every planned pose keeps ``table_margin_m`` above the table;
- each block's end is found by touch, so the cameras' error in where the face
  is (12 to 14 mm on 2026-12-09) costs nothing;
- the round stops before the arm moves if the fingers do not close.

Options under ``parameters["jenga"]`` are passed to ``jenga_sweep_round``
(``allowed_rows``, ``table_margin_m``, ``push_m``, speeds, force limits).
"""

#: At the starting pose the arm has stood still for longer than this.
LOOK_MAX_AGE_S = 1.0
#: Options of the older Jenga programs that mean nothing here.
IGNORED = ("poke_only", "max_tests", "creep_speed_m_s", "max_pull_force_n", "fast")


def face_look(robot, p, before=None):
    """The tower as seen now, framed for the face nearest the right arm.

    The static camera measures the tower; the wrist camera, which faces that
    side from the starting pose, places the face and says which blocks are in.
    ``before`` is the tower from the look before a push: what now sticks out
    of its far side is left out of the measurement, and which layers lie which
    way is taken from it.
    """
    known = None if before is None else [not end for end in before["end_on"]]
    size = p["block_size_m"]
    if "static_depth" in robot.streams:
        image = robot.camera(p["left_camera"])
        depth = robot.stream("static_depth", LOOK_MAX_AGE_S)
        if depth.shape != image.shape[:2]:
            raise ValueError("static depth shape differs from the calibrated camera image")
        valid = np.isfinite(depth) & (depth > 0)
    else:
        image, right = skills.stereo_pair(robot, p)
        depth, valid = skills.stereo_depth(robot, p, image, right, fast=True)
    if before is not None:
        valid = skills.jenga_hide_far_side(p, depth, valid, before)
    tower = skills.jenga_tower_from_depth(p, image, depth, valid, size, end_on=known)
    wrist = (p.get("wrist_cameras") or {}).get("wrist_right")
    if wrist is None or "wrist_depth" not in robot.streams:
        return skills.jenga_right_arm_view(tower, p, depth, valid)
    wrist_depth = robot.stream("wrist_depth", LOOK_MAX_AGE_S)
    if list(wrist_depth.shape[::-1]) != list(wrist["image_size"]):
        raise ValueError("wrist depth size differs from the calibrated IR image")
    extrinsic = skills.rigid_transform(wrist["T_flange_camera"], "T_flange_camera")
    pose = robot.kinematics.fk("right", robot.q("right")) @ extrinsic
    calibration = {"side": "right", "K": wrist["K"], "T_base_camera": pose}
    return skills.jenga_right_arm_view(tower, calibration, wrist_depth,
                                       np.isfinite(wrist_depth) & (wrist_depth > 0),
                                       align_wrist=True)


def run(robot):
    p = robot.parameters
    required = ("side", "left_camera", "right_camera", "image_size", "K", "baseline_m",
                "T_base_camera", "T_flange_tcp", "table", "block_size_m")
    missing = [key for key in required if key not in p or p[key] is None]
    if missing:
        raise ValueError("wooden_jenga_sweep requires calibrated parameters: " + ", ".join(missing))
    if robot.sides != (p["side"],):
        raise ValueError("wooden_jenga_sweep requires exactly one driven arm matching "
                         "parameters.side")
    options = {key: value for key, value in (p.get("jenga") or {}).items()
               if key not in IGNORED}
    options.setdefault("allowed_rows", [1, 3, 5])
    options["settle_s"] = max(float(options.get("settle_s", 1.2)), LOOK_MAX_AGE_S + 0.2)
    report = robot.results.setdefault("jenga", {})
    report["approach"] = "right_arm"
    report["depth_streams"] = [name for name in ("static_depth", "wrist_depth")
                               if name in robot.streams]
    yield from skills.jenga_sweep_round(
        robot, p["side"], p, p["block_size_m"],
        skills.rigid_transform(p["T_flange_tcp"], "T_flange_tcp"),
        look=lambda before: face_look(robot, p, before),
        gripper_width=lambda: robot.gripper_width(p["side"]),
        report=report, **options)
