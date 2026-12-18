"""Replay a known table with one loose block and a misregistered static camera."""

from types import SimpleNamespace

import numpy as np


def decide(skills, case):
    size = [0.15, 0.05, 0.03]
    table = np.eye(4)
    table[2, 3] = -0.05
    cal = dict(block_size_m=size, table=dict(pose=table, size=[1, 1, .1]))
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = .60 + case["offset_mm"] / 1000
    model = dict(side="right", T_base_camera=pose, K=[[360, 0, 240], [0, 360, 180], [0, 0, 1]])
    depth = np.full((360, 480), .60, np.float32)
    masks = []
    if not case.get("empty"):
        depth[164:196, 299:394] = .57
        masks.append(depth < .59)
    robot = SimpleNamespace(
        base_pose=lambda side: np.eye(4), camera_model=lambda *args: model,
        camera=lambda name: np.zeros((*depth.shape, 3), np.uint8), scene_depth=lambda: None,
        streams=["static_depth"], stream=lambda *args: depth,
        tools=SimpleNamespace(sam3=lambda *args, **kwargs: SimpleNamespace(masks=masks)),
    )
    try:
        view = skills.wood_observe(robot, cal, "reset", [0, 0], 0., .002)
    except ValueError as exc:
        if "from calibration" in str(exc):
            return "misaligned"
        raise
    return skills.wood_reset_plan(view, size, 7)["status"]
