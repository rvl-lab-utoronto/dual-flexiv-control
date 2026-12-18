"""Compare completion decisions on one geometric input, independent of the motion planner."""

import numpy as np


def decide(skills, case):
    length, width, height = size = [0.15, 0.05, 0.03]
    x, y, up = np.eye(3)
    center = np.zeros(3)
    n = case["layers"]
    slots, old, points = {}, [], []
    for k in range(1, n + 1):
        for s in (-1, 0, 1):
            if [k, s] in case["empty"]:
                slots[k, s] = None
                continue
            if [k, s] in case.get("hidden", []):
                continue
            axis, across = (y, x) if k % 2 else (x, y)
            top = center + k * height * up + s * width * across
            slots[k, s] = dict(center=top - up * height / 2, yaw=k % 2 * np.pi / 2,
                               face="flat", clear=k == n)
            old.append(dict(top=top, along=axis, face="flat", tilt_deg=0, size_m=size))
            for u in np.linspace(-0.06, 0.06, 10):
                for z in np.linspace(0.009, 0.021, 6):
                    points.append(top + axis * u - up * z)
    cloud = np.array(points).reshape(-1, 3)
    if "wood_reset_plan" in skills.names():
        scene = dict(slots=slots, blocks=[], center=center, yaw=0, layers=n,
                     points=cloud, table_points=np.empty((0, 3)))
        result = skills.wood_reset_plan(scene, size, n)
        built = result["status"] == "built"
    else:
        site = dict(length_m=length, width_m=width, thickness_m=height, gap_m=0.0,
                    center=center, up=up, axes=[y, x])
        measured = skills.jenga_reset_tower(site, old, n, scene=cloud)
        built = measured["next"] is None
    return "built" if built else "incomplete"
