"""Hold the wrist camera still at a list of joint poses, for calibrating its pose.

Every leg (start -> pose 1 -> ... -> back to the start) is a direct joint move,
planned before anything moves: if one of them would touch the table, a keep-out
volume, the arm itself, the gripper boxes, or come within ``floor_m`` of the
table top, the program stops with the reason and the arm stays where it is.
At each pose the arm holds ``hold_s`` so depth frames of a still scene can be
captured from outside (``robot.results["wrist_calibration"]["status"]`` says
which pose is being held).

Parameters: the stereo calibration's ``side``, ``table``, ``obstacles`` and
``tool_boxes``, plus ``wrist_calibration``: ``{"poses": [[7 joints], ...],
"hold_s": 4.0, "floor_m": 0.30, "max_velocity": 0.25, "max_acceleration": 0.4}``.
Needs chunk_steps=1. The gripper is left open.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"wrist_camera_poses": {
    "summary": "Hold the wrist camera still at listed poses, for calibration",
    "policy": "stream",
    "success_status": ["done"],
}}



def run(robot):
    p = robot.parameters
    spec = p.get("wrist_calibration") or {}
    side, poses = p["side"], [np.asarray(q, dtype=float) for q in spec.get("poses", [])]
    if robot.sides != (side,) or not poses or any(q.shape != (7,) for q in poses):
        raise ValueError("wrist_camera_poses needs one driven arm and wrist_calibration.poses "
                         "as a list of 7 joint angles")
    hold_s, floor_m = float(spec.get("hold_s", 4.0)), float(spec.get("floor_m", 0.30))
    motion = skills.jenga_motion(p, float(spec.get("max_velocity", 0.25)),
                                 float(spec.get("max_acceleration", 0.4)))
    # Nothing on the table is modelled, so the space up to floor_m above it is closed.
    table = np.asarray(p["table"]["pose"], dtype=float)
    slab = table.copy()
    slab[:3, 3] += table[:3, 2] * (p["table"]["size"][2] / 2 + floor_m / 2)
    motion["obstacles"] = motion["obstacles"] + [
        {"pose": slab.tolist(), "size": [p["table"]["size"][0], p["table"]["size"][1], floor_m]}]
    motion.update(tool_boxes=list(p.get("tool_boxes", [])), allow_detour=False)
    report = robot.results.setdefault("wrist_calibration", {})
    report.update(status="planning", poses=len(poses))
    start = robot.q(side).copy()
    goals, plans, at = poses + [start], [], start
    for goal in goals:
        plans.append(robot.planning.joint_path(side, goal, start=at, **motion))
        at = goal
    for index, (goal, plan) in enumerate(zip(goals, plans)):
        last = index == len(poses)
        report["status"] = "returning" if last else "moving to %d" % index
        yield from skills.follow(robot, side, plan, 0.0)
        report["status"] = "back at start" if last else "holding %d" % index
        yield from skills.hold(robot, side, goal, 0.0, 1.0 if last else hold_s)
    report["status"] = "done"
