"""The Jenga reset's own reasoning (cijntje-skills: skills/jenga_reset.py), without a robot.

Where the tower's slots are, how the tower is read back from what the cameras
fit, how a block is fitted from depth, and when the gripper has room. The
library comes from ``DFC_SKILLS_DIR`` (default: the cijntje-skills checkout).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.policy.code import load_skill_library

skills = load_skill_library()
if "jenga_reset_tower" not in skills.names():
    pytest.skip("the skills checkout has no jenga_reset", allow_module_level=True)

L, W, H = 0.145, 0.0465, 0.03
#: Table top at z = 0 in a base frame with z up; mount frame = base frame.
CAL = {"table": {"pose": np.diag([1.0, 1.0, 1.0, 1.0]) + np.array(
    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -0.05], [0, 0, 0, 0]]), "size": [1.6, 1.0, 0.1]},
       "side": "right"}
ROBOT = SimpleNamespace(base_pose=lambda side: np.eye(4))


def site():
    return skills.jenga_reset_site(ROBOT, CAL, [0.15, 0.05, H], site_xy=(0.0, 0.5), width_m=W,
                                   gap_m=0.02)


def block_at(top, along, face="flat", tilt=0.0):
    along = np.asarray(along, float) / np.linalg.norm(along)
    normal = np.array([0.0, 0.0, 1.0])
    size = {"flat": [L, W], "side": [L, H], "end": [W, H]}[face]
    thick = {"flat": H, "side": W, "end": L}[face]
    top = np.asarray(top, float)
    return {"face": face, "top": top, "normal": normal, "along": along,
            "across": np.cross(normal, along), "size_m": size, "thickness_m": thick,
            "center": top - normal * thick / 2, "height_m": float(top[2]), "tilt_deg": tilt,
            "covered": 0, "complete": True}


def test_slots_alternate_and_outer_blocks_are_laid_out_by_the_gap():
    s = site()
    assert np.allclose(s["center"], [0.0, 0.5, 0.0])
    bottom = skills.jenga_reset_slot(s, 0, 0)
    assert np.allclose(bottom["top"], [0.0, 0.5, H]) and np.allclose(abs(bottom["along"]), [0, 1, 0])
    second = skills.jenga_reset_slot(s, 1, 1)
    assert np.allclose(abs(second["along"]), [1, 0, 0])
    assert second["top"][2] == pytest.approx(2 * H)
    laid = skills.jenga_reset_slot(s, 1, 1, laid=True)
    assert np.linalg.norm(laid["top"] - second["top"]) == pytest.approx(0.02)
    assert float((laid["top"] - s["center"]) @ second["across"]) == pytest.approx(W + 0.02)


def tower_blocks(s, layers, missing=()):
    out = []
    for layer in range(layers):
        for slot in (-1, 0, 1):
            if (layer, slot) in missing:
                continue
            spec = skills.jenga_reset_slot(s, layer, slot)
            out.append(block_at(spec["top"], spec["along"]))
    return out


def test_tower_is_read_back_layer_by_layer():
    s = site()
    state = skills.jenga_reset_tower(s, tower_blocks(s, 2, missing=[(1, -1), (1, 1)]), 6)
    assert state["layers"] == 1 and state["next"] == (1, -1)
    assert not state["junk"] and not state["pile_on_site"]
    assert skills.jenga_reset_tower(s, tower_blocks(s, 6), 6)["next"] is None
    assert skills.jenga_reset_tower(s, [], 6)["next"] == (0, 0)


def test_an_outer_block_laid_out_by_the_gap_fills_its_slot():
    s = site()
    blocks = tower_blocks(s, 1, missing=[(0, 1)])
    laid = skills.jenga_reset_slot(s, 0, 1, laid=True)
    blocks.append(block_at(laid["top"], laid["along"]))
    state = skills.jenga_reset_tower(s, blocks, 6)
    assert (0, 1) in state["slots"] and state["loose"] == [(0, 1)]
    assert state["next"] == (1, 0)


def test_a_block_lying_across_the_place_makes_it_a_pile():
    s = site()
    blocks = tower_blocks(s, 1)
    # A block on top, turned 30 degrees: it fits no slot and lies inside the square.
    blocks.append(block_at([0.01, 0.5, 2 * H], [math.sin(0.5), math.cos(0.5), 0.0]))
    state = skills.jenga_reset_tower(s, blocks, 6)
    assert state["pile_on_site"] and len(state["junk"]) == 4 and state["next"] == (0, 0)


def test_a_block_at_layer_height_with_nothing_seen_under_it_is_not_a_tower():
    s = site()
    spec = skills.jenga_reset_slot(s, 1, 0)
    lone = block_at(spec["top"], spec["along"])
    scene = np.array([[0.3, 0.3, 0.01]])                  # depth, but none inside the square
    state = skills.jenga_reset_tower(s, [lone], 6, scene=scene)
    assert state["pile_on_site"] and state["next"] == (0, 0)
    # The same block with the layer under it seen from the side is the tower's second layer.
    under = np.array([[x, 0.5 - L / 2 + 0.002, z] for x in np.linspace(-0.07, 0.07, 30)
                      for z in (0.01, 0.015, 0.02)])
    state = skills.jenga_reset_tower(s, [lone], 6, scene=under)
    assert not state["pile_on_site"] and state["layers"] == 1



def test_after_a_pile_only_layers_seen_or_laid_hold_up_the_next():
    s = site()
    outer = skills.jenga_reset_slot(s, 1, 1)
    leftover = block_at(outer["top"], outer["along"])
    under = np.array([[x, 0.5 - L / 2 + 0.002, z] for x in np.linspace(-0.07, 0.07, 30)
                      for z in (0.01, 0.015, 0.02)])         # what is left of the pile
    state = skills.jenga_reset_tower(s, [leftover], 6, scene=under, built=[])
    assert not state["slots"] and state["junk"] == [leftover] and state["pile_on_site"]
    # Layer 0 laid by the run itself: the same block is the second layer's outer one.
    built = [[0, -1], [0, 0], [0, 1]]
    state = skills.jenga_reset_tower(s, [leftover], 6, scene=under, built=built)
    assert (1, 1) in state["slots"] and state["next"] == (1, 0) and not state["junk"]


def render_box(camera, frame, size, thick, shape=(480, 640)):
    """Depth image of a box (top face at ``frame``'s origin, z out of it) on an empty table."""
    K, T = np.asarray(camera["K"]), np.asarray(camera["T_base_camera"])
    height, width = shape
    v, u = np.mgrid[0:height, 0:width]
    rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    origin, dirs = T[:3, 3], (T[:3, :3] @ rays).T
    best = np.full(u.size, np.inf)
    # The table (z = 0)
    t = -origin[2] / dirs[:, 2]
    best = np.where(t > 0, t, best)
    # The box: slab test in its frame
    R, c = frame[:3, :3], frame[:3, 3]
    o = R.T @ (origin - c)
    d = dirs @ R
    low, high = np.array([-size[0] / 2, -size[1] / 2, -thick]), np.array([size[0] / 2, size[1] / 2, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (low - o) / d, (high - o) / d
    near = np.max(np.minimum(t1, t2), axis=1)
    far = np.min(np.maximum(t1, t2), axis=1)
    hit = (near <= far) & (near > 0)
    mask = hit & (near < best)
    best = np.where(mask, near, best)
    z = best * (np.linalg.inv(T[:3, :3]) @ dirs.T)[2]
    return z.reshape(shape).astype(np.float32), mask.reshape(shape)


CAMERA = {"K": [[390.0, 0, 320.0], [0, 390.0, 240.0], [0, 0, 1]],
          # 0.45 m up, looking down and forward at 40 degrees from vertical
          "T_base_camera": None}


def camera():
    tilt = math.radians(40)
    R = np.array([[1, 0, 0], [0, -math.cos(tilt), math.sin(tilt)], [0, -math.sin(tilt), -math.cos(tilt)]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [0.0, 0.2, 0.45]
    return dict(CAL, K=CAMERA["K"], T_base_camera=T)


@pytest.mark.parametrize("face,size,thick", [("flat", (L, W), H), ("side", (L, H), W),
                                             ("end", (W, H), L)])
def test_a_block_is_fitted_with_the_face_it_shows(face, size, thick):
    cam = camera()
    yaw = math.radians(25)
    frame = np.eye(4)
    frame[:3, 0] = [math.cos(yaw), math.sin(yaw), 0]
    frame[:3, 1] = [-math.sin(yaw), math.cos(yaw), 0]
    frame[:3, 3] = [0.02, 0.5, thick]
    depth, mask = render_box(cam, frame, size, thick)
    blocks = skills.jenga_pile_blocks(cam, depth, np.isfinite(depth), [(0.9, mask)],
                                      [0.15, 0.05, H], erode_px=1)
    assert len(blocks) == 1
    block = blocks[0]
    assert block["face"] == face
    assert np.linalg.norm(block["top"] - frame[:3, 3]) < 0.006
    assert block["tilt_deg"] < 3.0     # narrow faces: RANSAC on a 30 mm strip
    if face != "end":
        assert abs(float(block["along"] @ frame[:3, 0])) > math.cos(math.radians(3))


def face_points(top, along, size, thick, step=0.003):
    """Points on the top and long sides of a block (as depth would give them)."""
    along = np.asarray(along, float)
    across = np.cross([0, 0, 1.0], along)
    pts = []
    for a in np.arange(-size[0] / 2, size[0] / 2 + 1e-9, step):
        for b in np.arange(-size[1] / 2, size[1] / 2 + 1e-9, step):
            pts.append(top + along * a + across * b)
        for z in np.arange(0, thick, step):
            for b in (-size[1] / 2, size[1] / 2):
                pts.append(top + along * a + across * b - np.array([0, 0, z]))
    return np.array(pts)


def _robot():
    """A robot with the platform's planning (the GN01 meshes) on the test calibration."""
    from dual_flexiv_control.tools.kinematics import DEFAULT_URDF, ArmKinematics
    from dual_flexiv_control.tools.planning import RobotPlanning
    from test_jenga_stack_policy import CALIBRATION

    robot = SimpleNamespace(sides=["right"], results={}, q=lambda side: np.zeros(7),
                            parameters=CALIBRATION)
    robot.planning = RobotPlanning(SimpleNamespace(model=ArmKinematics(DEFAULT_URDF), robot=robot,
                                                   _q=lambda side, start: start))
    return robot


MESHES = _robot()


def test_a_grip_needs_room_for_the_fingers_beside_the_block():
    target = block_at([0.0, 0.5, H], [0, 1, 0])
    up = np.array([0.0, 0.0, 1.0])
    alone = face_points(target["top"], target["along"], (L, W), H)
    assert skills.jenga_reset_grips(MESHES, target, alone, W, H, up=up)
    # A neighbour touching one long side leaves no room for that finger.
    touching = np.vstack([alone, face_points(np.array([W, 0.5, H]), [0, 1, 0], (L, W), H)])
    assert not skills.jenga_reset_grips(MESHES, target, touching, W, H, up=up)
    # 4 cm apart, the finger fits between them.
    apart = np.vstack([alone, face_points(np.array([W + 0.04, 0.5, H]), [0, 1, 0], (L, W), H)])
    grips = skills.jenga_reset_grips(MESHES, target, apart, W, H, up=up)
    assert grips and grips[0]["blocked"] == 0
    # A block twice as high right beside it: the gripper body would land on it.
    tall = np.vstack([alone, face_points(np.array([W / 2 + 0.06, 0.5, 3 * H]), [0, 1, 0], (L, W), 3 * H)])
    assert all(g["open_m"] < 0.09 for g in skills.jenga_reset_grips(MESHES, target, tall, W, H, up=up))


def _skill_namespace():
    """jenga_reset.py run as the skill server runs it, private helpers included."""
    from dual_flexiv_control.policy.code import SKILLS_DIR, _namespace

    namespace = _namespace("jenga_reset_test", skills)
    path = SKILLS_DIR / "jenga_reset.py"
    exec(compile(path.read_text(), str(path), "exec"), namespace)  # noqa: S102 - the skill's own source
    return namespace


def _drive(generator):
    try:
        while True:
            next(generator)
    except StopIteration as stop:
        return stop.value


def test_clearing_turns_a_block_the_wrist_sees_on_its_side():
    """Seen flat from the static camera, on its side by the wrist: clearing turns it.

    Before, the pick's ``turn`` answer was dropped, and the next look brought the
    same pick back (the repositioning loop of run 2823740_ec75b7ca).
    """
    ns = _skill_namespace()
    junk = block_at([0.0, 0.5, H], [1.0, 0.0, 0.0], tilt=40.0)
    seen = block_at([0.0, 0.5, W], [1.0, 0.0, 0.0], face="side")
    calls = []

    def pick(ctx, b, how="width"):
        calls.append(("pick", how))
        return {"ok": False, "kind": "pick", "why": "turn", "face": "side", "block_seen": seen}
        yield  # noqa: unreachable - makes this a generator like the real one

    def turn(ctx, b, face):
        calls.append(("turn", face, b is seen))
        return {"ok": True, "kind": "flip"}
        yield  # noqa: unreachable

    ns["_pick"], ns["_turn"] = pick, turn
    ns["_free_spot"] = lambda ctx, size: (np.array([0.3, 0.3, 0.0]), np.array([1.0, 0.0, 0.0]))
    ctx = {"report": {"actions": []}, "size": np.array([L, W, H]), "site": site(),
           "blocks": [junk], "failed": [],
           "scene": np.zeros((0, 3)), "width_m": W, "p": {}, "robot": MESHES, "table_top": np.zeros(3)}
    state = {"junk": [junk], "next": [0, -1], "slots": {}, "loose": []}
    assert _drive(ns["_step"](ctx, state)) is None
    assert calls == [("pick", "width"), ("turn", "side", True)]
    assert [a.get("why") or a["kind"] for a in ctx["report"]["actions"]] == ["turn", "flip"]
    # Nothing was picked, so the put-aside spot it chose is free again. Before, every
    # failed pick kept one, and the same run stopped: "no free place on the table".
    assert ctx["spots_taken"] == []


def test_clearing_only_grasps_and_stops_on_a_block_it_cannot_grip():
    """No clear grip: the block is tried twice, by picks only, and then the run stops and
    says why. Nothing is slid, shoved or swept (user rule 2026-12-11: grasp only)."""
    ns = _skill_namespace()
    junk = block_at([0.0, 0.5, H], [1.0, 0.0, 0.0])

    def pick(ctx, b, how="width"):
        return {"ok": False, "kind": "pick", "why": "no_clear_grip", "block_seen": junk}
        yield  # noqa: unreachable

    ns["_pick"] = pick
    ns["_free_spot"] = lambda ctx, size: (np.array([0.3, 0.3, 0.0]), np.array([1.0, 0.0, 0.0]))
    ctx = {"report": {"actions": []}, "size": np.array([L, W, H]), "site": site(),
           "blocks": [junk], "failed": [],
           "scene": np.zeros((0, 3)), "width_m": W, "p": {}, "robot": MESHES, "table_top": np.zeros(3)}
    state = {"junk": [junk], "next": [0, -1], "slots": {}, "loose": []}
    for _ in range(2):
        assert _drive(ns["_step"](ctx, state)) is None
    assert _drive(ns["_step"](ctx, state)) == ("stuck", "the tower's place holds blocks that cannot be grasped")
    assert [a["kind"] for a in ctx["report"]["actions"]] == ["pick", "pick"]
    assert ctx["spots_taken"] == []
    for gone in ("_push", "_slide", "_shove", "_sweep", "_herd", "_squeeze", "_topple"):
        assert gone not in ns


def test_a_block_standing_on_its_end_is_left_alone():
    ns = _skill_namespace()
    standing = block_at([0.0, 0.5, L], [1.0, 0.0, 0.0], face="end")
    ctx = {"report": {"actions": []}, "failed": []}
    out = _drive(ns["_turn"](ctx, standing, "end"))
    assert out["why"] == "on_end" and not out["ok"]
    assert ns["_failures"](ctx, standing) >= 2          # not tried again


def test_the_wrist_view_leaves_out_the_gripper_in_front_of_the_camera():
    """The fingers hang 6-15 cm in front of the right wrist camera. Depth that near is the
    gripper: fitted as a block, it made a "block" where the fingers were, and every second
    look from above was refused for it (run 2823740_ec75b7ca, 20:12). The cut lies past
    every finger corner, wide open, and short of a block seen from a pick's look 16 cm up."""
    tilt = np.radians(20.0)                     # a camera on the flange, looking past the fingers
    flange_camera = np.eye(4)
    flange_camera[:3, :3] = [[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]
    flange_camera[:3, 3] = [0.0, -0.06, 0.03]
    flange_tcp = np.eye(4)
    flange_tcp[2, 3] = 0.20
    cal = {"wrist_cameras": {"wrist_right": {"T_flange_camera": flange_camera.tolist()}},
           "T_flange_tcp": flange_tcp.tolist(), "gripper_max_open_m": 0.1}
    cut = skills.gripper_depth_m(cal)
    to_camera = np.linalg.inv(flange_camera) @ flange_tcp
    fingers = [to_camera @ np.array([x, y, z, 1.0]) for x in (-0.06, 0.06) for y in (-0.015, 0.015)
               for z in (-0.10, 0.012)]
    assert cut > max(f[2] for f in fingers)
    block_at_pick_look = to_camera @ np.array([0.0, 0.0, 0.16, 1.0])
    assert cut < block_at_pick_look[2]


def _flat_block(top, along=(1.0, 0.0, 0.0)):
    up = np.array([0.0, 0.0, 1.0])
    along = np.asarray(along, float)
    top = np.asarray(top, float)
    return {"face": "flat", "top": top, "normal": up, "along": along, "across": np.cross(up, along),
            "size_m": [L, W], "thickness_m": H, "center": top - up * H / 2, "height_m": float(top[2]),
            "tilt_deg": 0.0, "covered": 0, "complete": True}


def _table_around(blocks, extent=0.25, step=0.004):
    """Table points (z 0) round ``blocks``, and each block's top face, as a depth view gives them."""
    g = np.mgrid[-extent:extent:step, -extent:extent:step].reshape(2, -1).T
    pts = np.c_[g, np.zeros(len(g))]
    keep = np.ones(len(pts), bool)
    faces = []
    for b in blocks:
        rel = pts - b["center"]
        inside = (np.abs(rel @ b["along"]) < L / 2 + 0.002) & (np.abs(rel @ b["across"]) < W / 2 + 0.002)
        keep &= ~inside
        u = np.mgrid[-L / 2:L / 2:step, -W / 2:W / 2:step].reshape(2, -1).T
        faces.append(b["top"] + u[:, :1] * b["along"] + u[:, 1:] * b["across"])
        side = np.mgrid[-L / 2:L / 2:step, -H:0:step].reshape(2, -1).T
        for sign in (-1.0, 1.0):
            faces.append(b["top"] + side[:, :1] * b["along"] + sign * W / 2 * b["across"]
                         + side[:, 1:] * b["normal"])
    return np.vstack([pts[keep]] + faces)


def test_the_gripper_seen_from_a_picks_look_no_longer_blocks_every_grip():
    """Run 2823740_ec75b7ca (20:12): a block lying alone was refused "no clear grip". The
    wrist camera, 16 cm above it, saw its own fingers; those points, where the gripper's
    body goes as it grips, blocked every grip. The view's gripper cut leaves them out."""
    ns = _skill_namespace()
    block = _flat_block([0.0, 0.0, H])
    table = _table_around([block])
    assert ns["jenga_reset_grips"](MESHES, block, table, W, H)
    up = block["normal"]
    look = ns["_pose"](block["top"] + up * 0.16, -up, block["across"])
    fingers = MESHES.planning.gripper_vertices("right", look, width_m=0.0)     # the GN01 meshes
    assert ns["jenga_reset_grips"](MESHES, block, np.vstack([table, fingers]), W, H) == []
    # The cut, with a wrist camera at the flange looking past the fingers.
    flange_tcp = np.asarray(MESHES.parameters["T_flange_tcp"], float)
    flange_camera = np.eye(4)
    flange_camera[:3, 3] = [0.0, -0.06, 0.03]
    cal = {"wrist_cameras": {"wrist_right": {"T_flange_camera": flange_camera.tolist()}},
           "T_flange_tcp": flange_tcp.tolist(), "gripper_max_open_m": 0.1}
    camera = look @ np.linalg.inv(flange_tcp) @ flange_camera
    depth = ((fingers - camera[:3, 3]) @ camera[:3, :3])[:, 2]
    seen = fingers[depth > skills.gripper_depth_m(cal)]
    assert ns["jenga_reset_grips"](MESHES, block, np.vstack([table, seen]), W, H)


def test_a_block_with_room_for_the_fingers_is_cleared_before_a_higher_one_without():
    ns = _skill_namespace()
    hemmed = _flat_block([0.0, 0.5, 2 * H])                   # higher, a block flush either side
    neighbours = [_flat_block([0.0, 0.5 + s * W, 2 * H]) for s in (-1.0, 1.0)]
    for n in neighbours:
        n["covered"] = 1                                      # not themselves to be taken now
    free = _flat_block([0.3, 0.5, H])
    picked = []

    def pick(ctx, b, how="width"):
        picked.append(b)
        return {"ok": False, "kind": "pick", "why": "unreachable"}
        yield  # noqa: unreachable

    ns["_pick"] = pick
    ns["_free_spot"] = lambda ctx, size: (np.array([0.6, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    ctx = {"report": {"actions": []}, "size": np.array([L, W, H]), "site": site(),
           "blocks": [hemmed, free] + neighbours, "failed": [],
           "scene": _table_around([hemmed, free] + neighbours), "width_m": W, "p": {},
           "robot": MESHES, "table_top": np.zeros(3)}
    state = {"junk": [hemmed, free] + neighbours, "next": [0, -1], "slots": {}, "loose": []}
    assert _drive(ns["_step"](ctx, state)) is None
    assert picked == [free]


def test_a_grip_stops_short_of_the_table_and_still_holds_the_block():
    """Run 2823740_ec75b7ca (20:42): a block seen only 17 mm above the table model was
    refused "no straight way down": the TCP went 8 mm below its top whatever its height, and
    the fingertips came within the planner's 4 mm of the table. Now the grip stops 6 mm
    above it (the gripper's meshes, fingers anywhere in their travel), as long as the
    closed fingers still hold 8 mm of the block's side."""
    ns = _skill_namespace()
    up, top = np.array([0.0, 0.0, 1.0]), np.zeros(3)
    for height in (H, 0.017):
        block = _flat_block([0.0, 0.5, height])
        grips = ns["jenga_reset_grips"](MESHES, block, None, W, H, up=up, table=(top, up))
        assert grips, height
        for g in grips:
            anywhere = MESHES.planning.gripper_vertices("right", g["tcp"])
            assert float(np.min(anywhere @ up)) >= ns["_TABLE_CLEAR_M"] - 1e-6
            closed = MESHES.planning.gripper_vertices("right", g["tcp"], width_m=W)
            assert float(np.max((block["top"] - closed) @ up)) >= ns["_HOLD_M"] - 1e-6
    # A full-height block keeps the usual depth.
    assert all(g["depth_m"] == 0.008 for g in
               ns["jenga_reset_grips"](MESHES, _flat_block([0.0, 0.5, H]), None, W, H, up=up, table=(top, up)))
    # Seen barely above the table, nothing would be held: no grip, not a grip into the table.
    assert ns["jenga_reset_grips"](MESHES, _flat_block([0.0, 0.5, 0.008]), None, W, H, up=up,
                                   table=(top, up)) == []
