"""One round of Jenga with the right arm: find a loose block and take it out.

Everything is in the skill library (cijntje-skills: skills/jenga.py): this program only
hands it the rig's calibration. It looks at the tower, pokes candidate blocks
with the closed fingertips while reading the arm's external force, pushes the
first one that slides freely part-way out the far side, looks again, then grips
the protruding end from the side, draws the block out and sets it down on the
table. The block is not put back on top.

Start with the arm at rest out of the cameras' view of the tower and the
gripper empty. Parameters, on top of the stereo calibration (see
docs/jenga-take-block.md): ``side``, ``T_flange_tcp``, ``table``,
``gripper_max_open_m``, ``block_size_m`` ([length, width, thickness]) and
optionally ``jenga`` (keyword arguments for ``skills.jenga_round``).

Loaded through compile_program, which provides np/cv2/math/skills; imports are
unavailable. Needs chunk_steps=1 and a wrench reading for the arm.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"jenga_take_block": {
    "summary": "Find a loose block by force and take it out (one arm)",
    "task": "jenga_take_block",
    "policy": "stream",
    "parameters_file": "jenga_take_block",
    "success_status": ["removed"],
    "arguments": {
        "max_attempts": {"type": "int", "default": 4, "min": 1, "max": 8, "key": "jenga.max_attempts",
                         "doc": "Candidate blocks to poke before giving up"},
        "max_push_force_n": {"type": "float", "default": 1.5, "min": 0.2, "max": 5.0, "unit": "N",
                             "key": "jenga.max_push_force_n",
                             "doc": "A block that needs more force than this to slide is tight"},
        "max_pull_force_n": {"type": "float", "default": 3.0, "min": 0.5, "max": 8.0, "unit": "N",
                             "key": "jenga.max_pull_force_n",
                             "doc": "Stop drawing a block out above this force"},
    },
}}



def run(robot):
    p = robot.parameters
    required = ("side", "left_camera", "right_camera", "image_size", "K", "baseline_m",
                "T_base_camera", "T_flange_tcp", "table", "gripper_max_open_m", "block_size_m")
    missing = [key for key in required if key not in p or p[key] is None]
    if missing:
        raise ValueError("jenga_take_block requires calibrated parameters: " + ", ".join(missing))
    if robot.sides != (p["side"],):
        raise ValueError("jenga_take_block requires exactly one driven arm matching parameters.side")
    report = robot.results.setdefault("jenga", {})
    yield from skills.jenga_round(
        robot, p["side"], p, p["block_size_m"],
        skills.rigid_transform(p["T_flange_tcp"], "T_flange_tcp"), float(p["gripper_max_open_m"]),
        report=report, **dict(p.get("jenga") or {}))
