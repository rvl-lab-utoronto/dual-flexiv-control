"""Rebuild a played tower through the reset loop, with ideal block transfers."""

import numpy as np
import pytest

from dual_flexiv_control.policy.code import load_skill_library
from test_wood_scene import GAP, RIG_CAL, SITE, SIZE, handoff, tower


def test_rebuild_played_tower_from_fresh_views():
    skills = load_skill_library()
    boxes = tower(SITE, 0, levels=8, gap=GAP, omit={(4, 1), (8, -1), (8, 1)})
    robot = handoff(boxes)
    robot.results = {}
    robot.sides = ["left", "right"]
    robot.chunk_steps = 1
    robot.hold = lambda seconds, gripper: ()

    def transfer(robot, calibration, source, target, points, report):
        # The policy must select a real, exposed block. Change only that one
        # box, then raycast both views so nothing else is supplied to the loop.
        matches = [i for i, (center, _, _) in enumerate(boxes)
                   if np.linalg.norm(source["center"] - center) < 0.010]
        assert len(matches) == 1
        i = matches[0]
        assert abs(np.sin(source["yaw"] - boxes[i][1])) < 0.06
        if not target.get("stage"):
            assert source["staged"] and source["clear"]
        assert all(np.linalg.norm(target["center"] - center) > 0.020 for center, _, _ in boxes)
        boxes[i] = target["center"].copy(), target["yaw"], SIZE
        robot.cameras = handoff(boxes).cameras
        yield from ()
        return True

    skills.wood_transfer = transfer
    with pytest.raises(StopIteration) as done:
        next(skills.jenga_reset(robot, RIG_CAL, max_actions=20))
    log = robot.results["jenga_reset"]
    assert done.value.value == log["status"] == "built", log
    assert [a["action"] for a in log["actions"]] == ["unstack"] * 10 + ["place"] * 10
    assert all(a["verified"] for a in log["actions"])
    for xyz, yaw, _ in tower(SITE, 0, gap=GAP):
        assert any(np.linalg.norm(xyz - center) < 1e-6 and abs(np.sin(yaw - angle)) < 1e-6
                   for center, angle, _ in boxes)
