"""Hold every driven arm at its home pose (task.collection.start_qpos), gripper open.

The simplest code-as-policy program: a serverless check that the code-policy
path observes, commands, and records end to end. With task.eval.move_to_home
enabled the arms are already at home when this starts, so they stay put.
"""


def run(robot):
    yield from robot.hold_home()
