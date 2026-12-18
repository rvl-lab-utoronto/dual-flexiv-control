"""Calibrated synthetic pinhole views for the candidate's wooden block observer."""

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.policy.code import load_skill_library

skills = load_skill_library()
if "wood_observe" not in skills.names():
    pytest.skip("select the wood candidate with DFC_SKILLS_DIR", allow_module_level=True)

SIZE = np.array([0.15, 0.05, 0.03])
TABLE = np.eye(4)
TABLE[2, 3] = -0.05
CAL = {"side": "right", "table": {"pose": TABLE, "size": [1.2, 1.2, 0.1]}, "block_size_m": SIZE}


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def render(boxes, origin=None, calibrated=None):
    """Intersect pinhole rays with the table and each oriented box."""
    if calibrated is None:
        h, w = 300, 440
        forward = np.array([0, 0, 0.095]) - origin
        forward = forward / np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        camera = np.eye(4)
        camera[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
        camera[:3, 3] = origin
        f, cx, cy = 375, w / 2, h / 2
    else:
        h, w, f, cx, cy, pose = calibrated
        camera = np.vstack([pose, [0, 0, 0, 1]])
        origin = camera[:3, 3]
    k = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    v, u = np.indices((h, w))
    rays = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u)], axis=2) @ camera[:3, :3].T
    depth = -origin[2] / rays[:, :, 2]
    depth[depth < 0] = np.inf
    owner = np.full((h, w), -1)
    for i, (xyz, yaw, size) in enumerate(boxes):
        axes = yaw_matrix(yaw)
        center = (xyz - origin) @ axes
        with np.errstate(divide="ignore", invalid="ignore"):
            a = (center + size / 2) / (rays @ axes)
            b = (center - size / 2) / (rays @ axes)
        near = np.minimum(a, b).max(axis=2)
        far = np.maximum(a, b).min(axis=2)
        select = (near > 0) & (near < far) & (near < depth)
        owner[select] = i
        depth[select] = near[select]
    model = {"K": k, "T_base_camera": camera, "side": "right"}
    return model, depth.astype(np.float32), [owner == i for i in range(len(boxes))]


class Scene:
    def __init__(self, boxes, wrist=True):
        self.streams = ["static_depth"]
        self.cameras = {"static": render(boxes, np.array([-0.052, -0.36, 0.35]))}
        if wrist:
            self.cameras["wrist_right"] = render(boxes, np.array([0.4, 0.04, 0.38]))
            self.streams.append("wrist_right_depth")
        self.tools = SimpleNamespace(sam3=self.sam3)

    def base_pose(self, side):
        assert side == "right"
        return np.eye(4)

    def camera_model(self, name, shape):
        assert shape == self.cameras[name][1].shape
        return self.cameras[name][0]

    def camera(self, name):
        assert name == "static_left"
        return np.zeros((*self.cameras["static"][1].shape, 3), dtype=np.uint8)

    def stream(self, name, max_age_s):
        assert name in self.streams and 0 < max_age_s < 1
        return self.cameras[name.removesuffix("_depth")][1]

    def stream_age(self, name):
        return 0.1

    def scene_depth(self):
        return None

    def sam3(self, image, prompt, threshold):
        assert "block" in prompt
        return SimpleNamespace(masks=self.cameras["static"][2])


def tower(center, yaw, levels=7, omit=(), protrude=None, gap=0.0, displacement=0.032):
    boxes = []
    for layer in range(1, levels + 1):
        for slot in [-1, 0, 1]:
            if (layer, slot) in omit:
                continue
            xyz = np.array([0.0, 0.0, SIZE[2] * (layer - 0.5)])
            xyz[0 if layer % 2 else 1] = slot * (SIZE[1] + gap)
            if (layer, slot) == protrude:
                xyz[0] += displacement
            boxes.append((center + yaw_matrix(yaw) @ xyz, yaw + (layer % 2) * np.pi / 2, SIZE))
    return boxes


def test_world_projects_mount_onto_calibrated_plane():
    base = yaw_matrix(0.31)
    pose = np.eye(4)
    pose[:3, :3] = base
    pose[:3, 3] = [0.18, -0.04, 0.22]
    robot = SimpleNamespace(base_pose=lambda side: pose)
    world = skills.wood_frame(robot, CAL)
    np.testing.assert_allclose(world[:3, 3], -base.T @ [0.18, -0.04, 0], atol=1e-8)
    np.testing.assert_allclose(world[:3, :3], base.T, atol=1e-8)


def test_localizes_tower_and_right_face_tip_from_two_views():
    center, angle = np.array([0.018, -0.012, 0]), 0.11
    robot = Scene(tower(center, angle, protrude=(4, 0)))
    scene = skills.wood_observe(robot, CAL, "play", [0, 0], 0.0, 0.0)
    np.testing.assert_allclose(scene["center"], center, atol=0.004)
    assert scene["yaw"] == pytest.approx(angle, abs=0.025)
    assert scene["layers"] == 7
    assert scene["top_height_m"] == pytest.approx(0.21, abs=0.005)
    for slot in (-1, 0, 1):
        assert scene["slots"][7, slot] is not None
        assert scene["slots"][8, slot] is None
    tip = scene["slots"][4, 0]
    assert tip["overhang_m"] == pytest.approx(0.032, abs=0.005)
    np.testing.assert_allclose(tip["center"], center + yaw_matrix(angle) @ [0.032, 0, 0.105],
                               atol=0.005)


def test_missing_wrist_leaves_occluded_slot_unknown():
    robot = Scene(tower(np.zeros(3), 0, levels=5), wrist=False)
    scene = skills.wood_observe(robot, CAL, "play", [0, 0], 0, 0)
    assert (2, 0) not in scene["slots"]
    assert scene["slots"][3, 0] is not None


def test_visible_gap_in_partial_layer_is_known_empty():
    robot = Scene(tower(np.zeros(3), -0.12, omit={(7, 0)}, gap=0.003))
    scene = skills.wood_observe(robot, CAL, "play", [0, 0], 0, 0.003)
    assert scene["layers"] == 7
    assert scene["slots"][7, 0] is None
    assert all(scene["slots"][7, s] for s in (-1, 1))


def test_reset_splits_out_placed_blocks_and_finds_flat_and_side_faces():
    placed = tower(np.zeros(3), 0, levels=1, omit={(1, 0), (1, 1)})
    loose = [(np.array([-0.178, 0.05, 0.015]), 0.4, SIZE),
             (np.array([0.144, 0.0, 0.025]), 1.32, SIZE[[0, 2, 1]])]
    robot = Scene(placed + loose, wrist=False)
    scene = skills.wood_observe(robot, CAL, "reset", [0, 0], 0, 0)
    assert scene["slots"][1, -1] and scene["slots"][1, 0] is None
    assert len(scene["blocks"]) == 2
    a, b = sorted(scene["blocks"], key=lambda block: block["center"][0])
    assert a["face"] == "flat" and b["face"] == "side"
    for found, (center, angle, _) in zip([a, b], loose):
        assert found["clear"]
        assert abs(np.sin(found["yaw"] - angle)) < 0.04
        np.testing.assert_allclose(found["center"], center, atol=0.005)
    assert len(scene["table_points"]) > 200


def test_reset_diagnoses_shifted_camera_before_discarding_blocks():
    box = (np.array([0.14, 0.0, 0.015]), 0.0, SIZE)
    robot = Scene([box], wrist=False)
    # Episode 12 had a visible pile with a measured table around -19 mm.
    robot.cameras["static"][0]["T_base_camera"][2, 3] -= 0.019
    with pytest.raises(ValueError, match=r"table -19.0 mm from calibration"):
        skills.wood_observe(robot, CAL, "reset", [0, 0], 0, 0)


def test_missing_depth_never_implies_a_clear_site():
    robot = Scene([], wrist=False)
    robot.cameras["static"][1][:] = np.nan
    with pytest.raises(ValueError, match="depth"):
        skills.wood_observe(robot, CAL, "reset", [0, 0], 0, 0)


# World-camera geometry at the documented handoff start pose, half-resolution
# rays for speed. The static view clips the tower top and all of layer eight.
HANDOFF = {
    "static": (360, 640, 494.83334, 333.3432, 171.78806, [
        [0.9999699, -0.0010361, 0.0076918, -0.0551479],
        [-0.0061081, -0.7164962, 0.6975643, 0.1682912],
        [0.0047883, -0.6975903, -0.7164809, 0.3562734],
    ]),
    "wrist_right": (240, 320, 193.85413, 161.3, 118.595, [
        [-0.1385252, -0.5306057, -0.8362234, 0.4111665],
        [-0.9756842, 0.2179348, 0.0233423, 0.5681086],
        [0.1698555, 0.8191226, -0.5478928, 0.3774832],
    ]),
}


GAP = 0.002
SITE = np.array([-0.011, 0.529, 0.0])
TABLE_ON_RIG = TABLE.copy()
TABLE_ON_RIG[1, 3] = 0.65
RIG_CAL = dict(CAL, table={"pose": TABLE_ON_RIG, "size": [1.6, 0.96, 0.1]})


def handoff(boxes):
    robot = Scene([])
    robot.cameras = {name: render(boxes, calibrated=spec) for name, spec in HANDOFF.items()}
    return robot


def test_staging_targets_require_live_top_geometry():
    column = [(np.array([0.240, 0.740, z]), np.pi / 2, SIZE) for z in (0.015, 0.045)]
    staged = [dict(center=c, yaw=yaw) for c, yaw, _ in column]

    def measured(robot):
        scene = skills.wood_observe(robot, RIG_CAL, "reset", SITE[:2], 0, GAP, staged)
        return [b for b in scene["blocks"] if b.get("staged")]

    robot = handoff(column)
    top, = measured(robot)
    assert top["clear"] and top["face"] == "flat"
    np.testing.assert_allclose(top["center"], column[-1][0], atol=0.003)
    # The upper block is clipped in the static camera. Without the wrist,
    # the history alone cannot justify adding another block to the column.
    robot.streams = ["static_depth"]
    assert measured(robot) == []
    assert measured(handoff(column[:1])) == []
    shifted = (column[-1][0] + [0.018, 0, 0], np.pi / 2, SIZE)
    assert measured(handoff(column[:1] + [shifted])) == []


@pytest.mark.parametrize("origin,placed", [(None, None), (-1, 0), (1, 0)])
def test_clipped_handoff_view_observes_original_and_next_layer(origin, placed):
    omit = {(4, origin)} | {(8, slot) for slot in [-1, 0, 1] if slot != placed}
    boxes = tower(SITE, 0, gap=GAP, levels=8, omit=omit)
    robot = handoff(boxes)
    scene = skills.wood_observe(robot, RIG_CAL, "play", SITE[:2], 0, GAP)
    assert scene["layers"] == (7 if placed is None else 8)
    for slot in [-1, 0, 1]:
        assert (scene["slots"][4, slot] is None) == (slot == origin)
        assert (scene["slots"][8, slot] is not None) == (slot == placed)
        assert scene["slots"][7, slot] is not None
    if placed is None:
        assert skills.wood_play_plan(scene, SIZE)["status"] == "push"
    else:
        reset = skills.wood_observe(robot, RIG_CAL, "reset", SITE[:2], 0, GAP)
        assert skills.wood_reset_plan(reset, SIZE, 7)["status"] == "unstack"


@pytest.mark.parametrize("slot", [-1, 1])
def test_visible_post_push_position_is_the_only_take_source(slot):
    robot = handoff(tower(SITE, 0, gap=GAP, protrude=(4, slot), displacement=0.028))
    rng = np.random.default_rng(1)
    for _, depth, _ in robot.cameras.values():
        depth += rng.normal(0, 0.0012, depth.shape)
        depth[rng.random(depth.shape) < 0.08] = np.nan
    scene = skills.wood_observe(robot, RIG_CAL, "play", SITE[:2], 0, GAP)
    plan = skills.wood_play_plan(scene, SIZE)
    assert plan["status"] == "take" and plan["slot"] == slot
    assert plan["source"]["overhang_m"] == pytest.approx(0.028, abs=0.003)


def test_top_placement_is_measured_after_release():
    boxes = tower(SITE, 0, gap=GAP, levels=7, omit={(4, 1)})
    target = SITE + [0, 0, 0.225]
    boxes.append((target + [0, 0.012, 0], 0.0, SIZE))
    scene = skills.wood_observe(handoff(boxes), RIG_CAL, "play", SITE[:2], 0, GAP)
    measured = scene["slots"][8, 0]["center"]
    assert measured[1] - target[1] == pytest.approx(0.012, abs=0.003)


def test_build_sequence_with_hidden_support_memory():
    known = {}
    order = [(level, slot) for level in range(1, 8) for slot in (0, -1, 1)]
    hidden = []
    for count in range(22):
        boxes = tower(SITE, 0, gap=GAP, omit=set(order[count:]))
        if count < 21:
            boxes.append((np.array([-0.185, 0.51, 0.015]), 1.51, SIZE))
        scene = skills.wood_observe(handoff(boxes), RIG_CAL, "reset", SITE[:2], 0, GAP)
        slots = scene["slots"]
        hidden.append(len(set(order[:count]).difference(slots)))
        for key, block in known.items():
            if key[0] < scene["layers"] and key not in slots:
                slots[key] = dict(block, clear=False)
        known = {key: b for key, b in slots.items() if b}
        assert set(known) == set(order[:count])
        plan = skills.wood_reset_plan(scene, SIZE, 7)
        if count < 21:
            assert plan["status"] == "place"
            assert (plan["target"]["layer"], plan["target"]["slot"]) == order[count]
        else:
            assert plan["status"] == "built"
    assert max(hidden) == 1 and hidden[-1] == 0


@pytest.mark.parametrize("level,slot", [(6, 1), (7, -1), (7, 1)])
def test_unstack_tip_needs_a_measured_end_and_an_unchanged_tower(level, slot):
    before = handoff(tower(SITE, 0, gap=GAP, levels=level))
    scene = skills.wood_observe(before, RIG_CAL, "reset", SITE[:2], 0, GAP)
    source = scene["slots"][level, slot]
    assert source["gap_m"] == GAP
    boxes = tower(SITE, 0, gap=GAP, levels=level, omit={(level, slot)})
    tip = np.array([0, -0.028, 0]) if level % 2 else np.array([0.028, 0, 0])
    initial = skills.wood_target(SITE, 0, level, slot, SIZE, GAP)
    boxes.append((initial["center"] + tip, initial["yaw"], SIZE))
    after = handoff(boxes)
    verified = {"points": scene["points"]}
    measured = skills.wood_verify_tip(after, RIG_CAL, source, verified)
    assert measured == pytest.approx(0.028, abs=0.003)
    tip_center = initial["center"] + tip * (1 + SIZE[0] / (2 * 0.028))
    assert np.min(np.linalg.norm(verified["points"] - tip_center, axis=1)) < 0.006
    assert np.min(np.linalg.norm(scene["points"] - tip_center, axis=1)) > 0.022
    after.stream_age = lambda _: 1.0
    assert skills.wood_verify_tip(after, RIG_CAL, source, verified) is None
    assert "points" not in verified
    shifted = [(c + [0.012, 0.012, 0], a, sz) for c, a, sz in boxes]
    assert skills.wood_verify_tip(handoff(shifted), RIG_CAL, source) is None
