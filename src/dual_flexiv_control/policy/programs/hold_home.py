"""Hold every driven arm at its home pose (task.collection.start_qpos), gripper open.

The simplest program: a check that a program runner observes and commands end
to end. With task.eval.move_to_home enabled the arms are already at home when
this starts, so they stay put.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"hold_home": {
    "summary": "Hold every driven arm at its home pose, gripper open",
}}



def run(robot):
    yield from robot.hold_home()
