"""Wooden Jenga, one round: feel every reachable block, then take the loosest.

The arm first touches each block it could take, pushing its end 5 mm with the
closed fingertips while reading its own external force. How much force a block
takes to slide is how much of the tower rests on it. Only when all of them have
been felt does it choose: the block that slid most easily is pushed out the far
side, gripped by the protruding end, drawn out and set down on the table. The
block is not put back on top. All of that is ``skills.jenga_best_round``; this
program supplies the rig's calibration and the two depth streams.

Depth streams (conf/policy/wooden_jenga.yaml asks for them; they run only
during this policy's run):

    static_depth  the tower's place, height and which blocks are there. Read
                  with the arm back at its starting pose, out of the picture,
                  at the start and after every touch, push and pull.
    wrist_depth   seen from just in front of a block, before and after it is
                  pushed: how far its end went in, and how much else in view
                  moved. Recorded with each test; it decides nothing yet.

Without the streams (an offline check) the tower is measured with one call to
the fast stereo model instead, and nothing is recorded from the wrist.

Run it through the stream runner, which sends targets at 100 Hz and supplies
the force reading (docs/wooden-jenga.md). Start with the arm at rest out of the
static cameras' view of the tower and the gripper empty. It works in the dark
as long as the static camera still shows the seams between block ends.

Set ``jenga.poke_only=true`` to test, rank and push the loosest block only,
then retreat. This skips far-side grasp planning and execution; the default
3 cm push leaves the block protruding, not fully removed.

Parameters: the stereo calibration plus ``side``, ``T_flange_tcp``, ``table``,
``gripper_max_open_m``, ``block_size_m`` and optionally ``jenga`` (keyword
arguments for ``skills.jenga_best_round``: force limits, ``test_m``,
``keep_out`` ...). Needs chunk_steps=1.
"""

#: A depth frame older than this was taken before the arm stopped.
MAX_AGE_S = 0.4
#: A wrist-depth change smaller than this is noise, not motion.
MOVED_M = 0.002


def static_look(robot, p):
    """The tower as the static camera sees it now."""
    size = p["block_size_m"]
    if "static_depth" not in robot.streams:
        return skills.jenga_tower(robot, p, size, fast=True)
    image = robot.camera(p["left_camera"])
    depth = robot.stream("static_depth", MAX_AGE_S)
    if depth.shape != image.shape[:2]:
        raise ValueError("static_depth is %s but %s is %s"
                         % (depth.shape, p["left_camera"], image.shape[:2]))
    valid = np.isfinite(depth) & (depth > 0)
    return skills.jenga_tower_from_depth(p, image, depth, valid, size)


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
    report = robot.results.setdefault("jenga", {})
    report["depth_streams"] = [name for name in ("static_depth", "wrist_depth")
                               if name in robot.streams]
    yield from skills.jenga_best_round(
        robot, p["side"], p, p["block_size_m"],
        skills.rigid_transform(p["T_flange_tcp"], "T_flange_tcp"), float(p["gripper_max_open_m"]),
        report=report, look=lambda: static_look(robot, p), observe=wrist_observer(robot),
        **dict(p.get("jenga") or {}))
