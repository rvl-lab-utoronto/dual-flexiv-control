"""Poke the loosest block from the tower face nearest the right arm.

A separate poke-only variant of wooden_jenga. Uses the lateral face nearest
that arm's base, regardless of where it appears in the static camera image.
Targets zero-based rows 1, 3 and 5 when their ends face that side. Depth must confirm
the blocks supporting each candidate; hidden blocks remain unknown and such
layers are skipped. No far-side grasp, pull or set-down is planned or executed.
The chosen block is pushed 3 cm by default, verified, and left protruding.
"""

#: A depth frame older than this was taken before the arm stopped.
MAX_AGE_S = 0.4
# At the starting pose the arm holds still for longer than this age limit.
LOOK_MAX_AGE_S = 1.0
#: A wrist-depth change smaller than this is noise, not motion.
MOVED_M = 0.002


def static_look(robot, p):
    """The tower as the static camera sees it now."""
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
    tower = skills.jenga_tower_from_depth(p, image, depth, valid, size)
    wrist = (p.get("wrist_cameras") or {}).get("wrist_right")
    if wrist is None or "wrist_depth" not in robot.streams:
        return skills.jenga_right_arm_view(tower, p, depth, valid)
    # settled_look holds the measured arm still before reading both frames.
    wrist_depth = robot.stream("wrist_depth", LOOK_MAX_AGE_S)
    if list(wrist_depth.shape[::-1]) != list(wrist["image_size"]):
        raise ValueError("wrist depth size differs from the calibrated IR image")
    extrinsic = skills.rigid_transform(wrist["T_flange_camera"], "T_flange_camera")
    pose = robot.kinematics.fk("right", robot.q("right")) @ extrinsic
    calibration = {"side": "right", "K": wrist["K"], "T_base_camera": pose}
    return skills.jenga_right_arm_view(tower, calibration, wrist_depth,
                                       np.isfinite(wrist_depth) & (wrist_depth > 0),
                                       align_wrist=True)


def wrist_change(before, after):
    """What moved between two wrist depth frames taken from the same pose.

    The pushed block's end is the largest patch that went further away:
    ``moved_m`` is how far, ``area_px`` its size. ``elsewhere_px`` counts the
    other pixels that changed by more than 2 mm, nearer or further: neighbours
    dragged along, or the tower shifting.
    """
    both = np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
    change = np.where(both, after - before, 0.0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (change > MOVED_M).astype(np.uint8))
    changed = np.abs(change) > MOVED_M
    if count < 2:
        return {"moved_m": 0.0, "area_px": 0, "elsewhere_px": int(np.sum(changed))}
    patch = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return {"moved_m": round(float(np.median(change[patch])), 4),
            "area_px": int(np.sum(patch)),
            "elsewhere_px": int(np.sum(changed & ~patch))}


def wrist_observer(robot):
    """``observe`` for ``skills.jenga_push``, or None without the wrist stream."""
    if "wrist_depth" not in robot.streams:
        return None
    frames = {}

    def observe(when):
        # The wrist view is extra evidence: a missing frame must not stop a round.
        age = robot.stream_age("wrist_depth")
        frame = robot.stream("wrist_depth", 10.0) if age is not None and age <= MAX_AGE_S else None
        if when == "before":
            frames["before"] = frame
            return None
        if frame is None or frames.get("before") is None:
            return None
        return wrist_change(frames["before"], frame)

    return observe


def run(robot):
    p = robot.parameters
    required = ("side", "left_camera", "right_camera", "image_size", "K", "baseline_m",
                "T_base_camera", "T_flange_tcp", "table", "gripper_max_open_m", "block_size_m")
    missing = [key for key in required if key not in p or p[key] is None]
    if missing:
        raise ValueError("wooden_jenga requires calibrated parameters: " + ", ".join(missing))
    if robot.sides != (p["side"],):
        raise ValueError("wooden_jenga requires exactly one driven arm matching parameters.side")
    options = dict(p.get("jenga") or {})
    # The wrist bracket travels low during straight approaches and retreats too.
    if not p.get("tool_boxes"):
        raise ValueError("right-side Jenga needs calibrated flange tool boxes for the wrist mount")
    slow = skills.jenga_motion(p, 0.15, 0.4, keep_out=options.get("keep_out", True), gripper=True)
    options["slow_motion"] = {**slow, **(options.get("slow_motion") or {}),
                              "check_collisions": True, "tool_boxes": slow["tool_boxes"]}
    options["poke_only"] = True
    options["allowed_rows"] = [1, 3, 5]
    options.setdefault("max_tests", 9)
    options["settle_s"] = max(float(options.get("settle_s", 0.6)), LOOK_MAX_AGE_S + 0.2)
    report = robot.results.setdefault("jenga", {})
    report["approach"] = "right_arm"
    report["depth_streams"] = [name for name in ("static_depth", "wrist_depth")
                               if name in robot.streams]
    yield from skills.jenga_best_round(
        robot, p["side"], p, p["block_size_m"],
        skills.rigid_transform(p["T_flange_tcp"], "T_flange_tcp"), float(p["gripper_max_open_m"]),
        report=report, look=lambda: static_look(robot, p), observe=wrist_observer(robot),
        **options)
