"""Trace each actual launch through calibrated views, planning and feedback.

Depth and segmentations come from synthetic boxes. Simulated arms follow their
targets and scripted grasp, contact and release updates drive the sensor loop.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from dfc_skill_server.catalog import Catalog
from dual_flexiv_control.policy.code import compile_program
from dual_flexiv_control.policy.workspace_gate import WorkspaceGate, load_scene
from test_wood_motion import scene  # noqa: F401
from test_wood_scene import GAP, SITE, SIZE, render, tower


def _view(s, boxes):
    views = {}
    world = np.linalg.inv(s.skills.wood_frame(s.robot, s.cal))
    for name, shape in (("static", (360, 640)), ("wrist_right", (480, 640))):
        model = s.robot.camera_model(name, shape)
        k = np.asarray(model["K"])
        pose = world @ model["T_base_camera"]
        _, depth, masks = render(boxes, calibrated=(*shape, k[0, 0], k[0, 2], k[1, 2], pose[:3]))
        views[name + "_depth"] = depth
        if name == "static":
            views["masks"] = masks
    return views


def _run(s, name, scenes):
    frames = [_view(s, boxes) for boxes in scenes]
    view = frames[0]
    s.robot._policy_streams = SimpleNamespace(
        keys=("static_depth", "wrist_right_depth"),
        age_s=lambda stream: 0.02,
        read=lambda stream, timeout: view[stream])
    s.robot.tools = SimpleNamespace(sam3=lambda *args, **kw: SimpleNamespace(masks=view["masks"]))
    s.obs["observation.images.static_left"] = np.zeros((360, 640, 3), dtype=np.uint8)
    s.robot._observe(s.obs)
    entry = Catalog.build(s.skills).get(name)
    args, _ = entry.resolve({}, s.cal)
    s.robot.parameters["_launch_arguments"] = args
    program = compile_program(*entry.program(), skills=s.skills)(s.robot)
    left = (np.linalg.inv(s.skills.wood_frame(s.robot, s.cal))
            @ np.linalg.inv(s.robot.base_pose("right")) @ s.robot.base_pose("left"))
    gate = WorkspaceGate(s.rig.sides, load_scene(s.rig.workspace_file))
    previous = s.rig.home
    for count, row in enumerate(program):
        assert count < 15000
        commands = s.rig.layout.split(row)
        q = {side: cmd[s.rig.layout.field(side)] for side, cmd in commands.items()}
        for side in q:
            assert np.max(np.abs(q[side] - previous[side])) <= s.robot.dt
        rejection = gate.check(q, previous)
        assert rejection is None, rejection
        previous = q
        s.obs["observation.state"] = s.rig.pack_q(q)
        log = s.robot.results.get("jenga", {})
        push = log.get("push", {})
        if push.get("phase") == "pushing":
            tcp = left @ s.robot.kinematics.fk("left", q["left"], tool=s.cal["T_flange_tcp"])
            s.obs["observation.wrench.left"][0] = 0.6 if tcp[0, 3] + 0.0093 >= SITE[0] - 0.075 else 0
        else:
            s.obs["observation.wrench.left"][0] = 0
        if push.get("status") == "pushed":
            view = frames[1]
        transfers = s.robot.results.get("jenga_reset", {}).get("actions") or [log.get("transfer", {})]
        latest = transfers[-1]
        gap = (1 - commands["right"]["gripper"]) * 0.1
        held = latest.get("phase") in ("grasp", "pull", "lift", "carry", "place") and gap < .045
        s.obs["observation.gripper.right"] = .045 if held else gap
        s.obs["observation.gripper_force.right"] = 12.0 if held else 0.0
        if latest.get("status") == "placed":
            view = frames[-1]
        s.robot._observe(s.obs)
    gate.close()
    success = entry.judge({"finished": True, "results": s.robot.results})
    assert success, str(s.robot.results)


def test_one_turn_from_camera_to_camera(scene):
    _run(scene, "wooden_jenga_handoff", [
        tower(SITE, 0, gap=GAP),
        tower(SITE, 0, gap=GAP, protrude=(4, 1), displacement=.030),
        tower(SITE, 0, gap=GAP, levels=8, omit={(4, 1), (8, 1), (8, -1)}),
    ])
    log = scene.robot.results["jenga"]
    assert log["push"]["travel_m"] == pytest.approx(.030)
    assert log["take"]["out_m"] == pytest.approx(.028, abs=.001)


def test_reset_last_block_from_camera_to_camera(scene):
    loose = (SITE + [.19, .085, .015], np.pi/2, SIZE)
    _run(scene, "jenga_reset", [
        tower(SITE, 0, gap=GAP, omit={(7, 1)}) + [loose],
        tower(SITE, 0, gap=GAP),
    ])
    assert scene.robot.results["jenga_reset"]["actions"][-1]["verified"]
