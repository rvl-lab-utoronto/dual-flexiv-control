"""The jenga_stack program against a simulated block world.

Real: the program, the code-policy runtime, the arm model, IK and the planner.
Simulated: the blocks (boxes that can be grasped, carried and dropped), the
static stereo camera (rendered colour and depth from the rig's calibration) and
the two perception services (masks and depth read off the render). The arm
follows every target exactly.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import (
    CodePolicy, CodePolicyError, Robot, compile_program, resolve_program,
)
from dual_flexiv_control.session import compose_config
from dual_flexiv_control.tools import ToolLibrary

# The right_wrist rig's calibration on 2026-12-07 (static ZED, 45-degree arm mount).
CALIBRATION = {
    "side": "right", "left_camera": "static_left", "right_camera": "static_right",
    "image_size": [1280, 720],
    "K": [[989.6666870117188, 0, 666.6864013671875], [0, 989.6666870117188, 343.57611083984375],
          [0, 0, 1]],
    "baseline_m": 0.120038,
    "T_base_camera": [
        [-0.006108614390678282, -0.7070935881586773, 0.7070935881586773, 0.13939999999999994],
        [-0.7070935881586773, -0.4969456928046609, -0.5030543071953391, 0.3448792692820515],
        [0.7070935881586772, -0.5030543071953393, -0.4969456928046609, -0.05223189903231354],
        [0.0, 0.0, 0.0, 1.0]],
    "T_flange_tcp": [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.19], [0, 0, 0, 1]],
    "table": {
        "pose": [
            [6.3007465973082e-05, 0.9999103918122888, -0.013386723865632508, 0.6506693361932816],
            [-0.7104267625189042, 0.009465948071785133, 0.703707475393015, 0.006867755006817411],
            [0.7037711354744295, 0.009465948071785024, 0.7103636988896144, -0.3079154417616703],
            [0.0, 0.0, 0.0, 1.0]],
        "size": [1.6, 0.96, 0.1]},
    "gripper_max_open_m": 0.1,
    "stack_center_table": [0.10, -0.20],
}
# Where the arm sat at the start of the 2026-12-07 demos: clear of the camera's view.
# Where the demonstrations start: the gripper hangs 15 cm above the middle of the table.
DEMO_START_Q = np.array([0.9575, -0.945, -0.3116, 2.1207, -0.5076, 0.8752, -0.1649])
# The same gripper pose 35 cm from the stack site, in front of the stock: in the
# picture at every look, hiding no block.
WATCH_Q = np.array([1.0411, -1.7031, 0.0684, 1.0254, -0.4644, 0.4009, 0.0482])
# 6 cm to the side: now the gripper stands between the camera and the first block.
HIDING_Q = np.array([0.9865, -1.5676, 0.047, 1.3458, -0.5304, 0.5771, 0.1139])
# The gripper and wrist as a box in the tool frame (z runs flange -> fingertips).
ARM_SIZE, ARM_CENTER = np.array([0.10, 0.06, 0.31]), np.array([0.0, 0.0, -0.145])
RGB = {"orange": (240, 140, 20), "green": (130, 215, 70), "blue": (40, 160, 200)}
BIG, SMALL = (0.19, 0.065, 0.04), (0.125, 0.047, 0.037)   # length, width, thickness [m]
RATE_HZ = 100.0


class World:
    """Boxes on a table, a camera, and a parallel gripper that follows the arm."""

    def __init__(self, blocks, *, grip_works=True):
        self.K = np.array(CALIBRATION["K"])
        self.T_base_camera = np.array(CALIBRATION["T_base_camera"])
        table = np.array(CALIBRATION["table"]["pose"])
        self.basis, self.normal = table[:3, :2], table[:3, 2]
        self.top = table[:3, 3] + self.normal * CALIBRATION["table"]["size"][2] / 2
        self.blocks = [self._block(*spec) for spec in blocks]
        self.grip_works = grip_works
        self.held = None                      # (block, T_tcp_block)
        self.arm = None                       # TCP pose; None draws no arm
        self._arm_still = True
        self._drawn_arm = None
        self.looks = 0                        # stereo calls: each is one look at the scene
        self.arm_pixels = 0                   # least the arm ever covered in a look
        self._ids = self._depth = self._rgb = None
        self.tools = ToolLibrary()
        self.tools.register("sam3", self.sam3)
        self.tools.register("foundationstereo_fast", self.stereo)

    # -- geometry ----------------------------------------------------------------

    def _block(self, color, size, xy, yaw, tilt=0.0, lift=0.0):
        """Block frame: x along its length, y across its width, z out of its top."""
        along = self.basis @ np.array([math.cos(yaw), math.sin(yaw)])
        up = self.normal
        if tilt:                              # propped up along its length
            along, up = (math.cos(tilt) * along + math.sin(tilt) * up,
                         math.cos(tilt) * up - math.sin(tilt) * along)
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 2] = along, up
        pose[:3, 1] = np.cross(up, along)
        low = size[2] / 2 * abs(up @ self.normal) + size[0] / 2 * abs(along @ self.normal)
        pose[:3, 3] = self.top + self.basis @ np.asarray(xy, float) + self.normal * (low + lift)
        return {"color": color, "size": np.asarray(size, float), "pose": pose}

    def xy(self, block):
        return (block["pose"][:3, 3] - self.top) @ self.basis

    def height(self, block):
        """Height of the block's top face above the table."""
        return float((block["pose"][:3, 3] - self.top) @ self.normal + block["size"][2] / 2)

    def yaw(self, block):
        along = block["pose"][:3, 0] @ self.basis
        return math.atan2(along[1], along[0])

    # -- gripper -----------------------------------------------------------------

    def step(self, tcp, grip):
        """Advance one control tick: the TCP pose the arm reached and the gripper command."""
        opening = (1.0 - grip) * CALIBRATION["gripper_max_open_m"]
        self._arm_still = self.arm is not None and np.allclose(tcp, self.arm, atol=1e-9)
        self.arm = tcp
        if self.held is not None:
            block, offset = self.held
            if opening >= block["size"][1] + 0.004:
                self.held = None
                self._drop(block)
            else:
                block["pose"] = tcp @ offset
            self._ids = None
            return
        if not self.grip_works:
            return
        for block in self.blocks:
            local = np.linalg.inv(block["pose"]) @ np.append(tcp[:3, 3], 1.0)
            half = block["size"] / 2
            closing = abs(tcp[:3, 0] @ block["pose"][:3, 1])    # jaws close across the width
            if (opening <= block["size"][1] - 0.002 and closing > 0.95
                    and abs(local[0]) < half[0] and abs(local[1]) < 0.01 and abs(local[2]) < half[2]):
                self.held = (block, np.linalg.inv(tcp) @ block["pose"])
                return

    def _drop(self, block):
        """Let go: the block levels out and falls until something under it holds it."""
        along = block["pose"][:3, 0] - self.normal * (block["pose"][:3, 0] @ self.normal)
        along /= np.linalg.norm(along)
        xy = self.xy(block)
        length, width, thickness = block["size"]
        support = 0.0
        samples = [xy + (self.basis.T @ along) * u + (self.basis.T @ np.cross(self.normal, along)) * v
                   for u in np.linspace(-length / 2, length / 2, 9)
                   for v in np.linspace(-width / 2, width / 2, 5)]
        for other in self.blocks:
            if other is block:
                continue
            other_along = other["pose"][:3, 0] @ self.basis
            other_across = other["pose"][:3, 1] @ self.basis
            center = self.xy(other)
            for point in samples:
                d = point - center
                if (abs(d @ other_along) <= other["size"][0] / 2
                        and abs(d @ other_across) <= other["size"][1] / 2):
                    support = max(support, self.height(other))
                    break
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 2] = along, self.normal
        pose[:3, 1] = np.cross(self.normal, along)
        pose[:3, 3] = self.top + self.basis @ xy + self.normal * (support + thickness / 2)
        block["pose"] = pose

    # -- camera ------------------------------------------------------------------

    def _render(self):
        if self._ids is not None:
            return
        height, width = CALIBRATION["image_size"][1], CALIBRATION["image_size"][0]
        R, t = self.T_base_camera[:3, :3], self.T_base_camera[:3, 3]
        to_camera = lambda p: R.T @ (p - t)  # noqa: E731
        vv, uu = np.mgrid[0:height, 0:width]
        rays = np.linalg.inv(self.K) @ np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
        n, p0 = R.T @ self.normal, to_camera(self.top)
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = ((n @ p0) / (n @ rays)).reshape(height, width)
        depth[(depth <= 0) | ~np.isfinite(depth)] = 50.0
        rgb = np.full((height, width, 3), 95, np.uint8)
        ids = np.full((height, width), -1, np.int32)
        rays = rays.reshape(3, height, width)
        boxes = [(index, block["size"], block["pose"], RGB[block["color"]])
                 for index, block in enumerate(self.blocks)]
        if self.arm is not None:
            pose = self.arm.copy()
            pose[:3, 3] += pose[:3, :3] @ ARM_CENTER
            boxes.append((-2, ARM_SIZE, pose, (35, 35, 38)))
        self._drawn_arm = self.arm
        for index, size, pose, color in boxes:
            block = {"size": size, "pose": pose}
            half = block["size"] / 2
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    normal = sign * (R.T @ block["pose"][:3, axis])
                    center = to_camera(block["pose"][:3, 3]) + normal * half[axis]
                    if normal @ center >= 0:          # facing away from the camera
                        continue
                    a, b = [i for i in range(3) if i != axis]
                    corners = [center + sa * half[a] * (R.T @ block["pose"][:3, a])
                               + sb * half[b] * (R.T @ block["pose"][:3, b])
                               for sa, sb in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
                    if min(corner[2] for corner in corners) <= 0.05:
                        continue
                    pixels = np.array([(self.K @ c)[:2] / c[2] for c in corners])
                    mask = np.zeros((height, width), np.uint8)
                    cv2.fillConvexPoly(mask, np.round(pixels).astype(np.int32), 1)
                    mask = mask > 0
                    with np.errstate(divide="ignore", invalid="ignore"):
                        face_depth = (normal @ center) / np.einsum("i,ihw->hw", normal, rays)
                    front = mask & (face_depth > 0) & (face_depth < depth)
                    depth[front] = face_depth[front]
                    ids[front] = index
                    shade = 1.0 if axis == 2 else 0.72
                    rgb[front] = (np.array(color) * shade).astype(np.uint8)
        self._rgb, self._depth, self._ids = rgb, depth.astype(np.float32), ids

    def images(self):
        # The program only looks while the hand is empty and the arm is at rest:
        # skip drawing a carried block or an arm in motion.
        if self._rgb is None:
            self._render()
        elif self.held is None and self._arm_still and self.arm is not self._drawn_arm:
            if self._drawn_arm is None or not np.allclose(self.arm, self._drawn_arm, atol=1e-9):
                self._ids = None
            self._render()
        return self._rgb, self._rgb           # only the depth below depends on the right view

    def sam3(self, image, prompt, *, threshold=0.5):
        self._render()
        masks = [self._ids == index for index, block in enumerate(self.blocks)
                 if block["color"] in prompt and np.any(self._ids == index)]
        shape = (len(masks), *self._ids.shape)
        return SimpleNamespace(masks=np.array(masks, bool).reshape(shape),
                               boxes=np.zeros((len(masks), 4), np.float32),
                               scores=np.full(len(masks), 0.9, np.float32))

    def stereo(self, left, right, *, focal_length_px=None, baseline_m=None):
        self._render()
        seen = int(np.sum(self._ids == -2))
        self.arm_pixels = seen if not self.looks else min(self.arm_pixels, seen)
        self.looks += 1
        disparity = focal_length_px * baseline_m / self._depth
        # As on the rig: no depth where the right camera does not see the point.
        valid = np.arange(disparity.shape[1])[None, :] - disparity >= 0
        depth = np.where(valid, self._depth, np.nan).astype(np.float32)
        return SimpleNamespace(disparity=disparity.astype(np.float32), valid=valid, depth_m=depth)


@pytest.fixture(scope="module")
def layout():
    cfg = compose_config(["rig=right_wrist"])
    return DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])


@pytest.fixture(scope="module")
def program():
    path = resolve_program("jenga_stack")
    return compile_program(path.read_text(), str(path))


def rollout(layout, program, world, *, parameters=None, max_rows=30000, start_q=WATCH_Q,
            depth_stream=False):
    """Run the program to its end against the world. Returns (results, rows, error).

    ``depth_stream`` offers each observation the rig's stereo depth stream, as
    the stream runners do; ``world.shots`` counts the frames the program took.
    """
    import time

    from dual_flexiv_control.scene_depth import SceneDepthShot

    world.shots = 0

    def shot():
        result = world.stereo(None, None, focal_length_px=float(np.array(CALIBRATION["K"])[0, 0]),
                              baseline_m=float(CALIBRATION["baseline_m"]))
        world.looks -= 1  # that was the rig's producer, not a call by the program
        world.shots += 1
        return SceneDepthShot(left=world.images()[0], depth_m=result.depth_m,
                              valid=result.valid & np.isfinite(result.depth_m), t_ns=time.monotonic_ns())

    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, RATE_HZ, tools=world.tools)
    robot.parameters = {**CALIBRATION, **(parameters or {})}
    policy = CodePolicy(program, robot, chunk_steps=1, name="jenga_stack")
    tool = np.array(CALIBRATION["T_flange_tcp"], float)
    q, rows, error = np.array(start_q, float), 0, None
    world.arm = robot.kinematics.fk("right", q, tool=tool)
    while rows < max_rows:
        left, right = world.images()
        try:
            obs = {"observation.state": q.astype(np.float32),
                   "observation.images.static_left": left,
                   "observation.images.static_right": right}
            if depth_stream:
                obs["scene_depth"] = shot
            row = policy.infer(obs)[0]
        except CodePolicyError as exc:
            error = str(exc)
            break
        if policy.finished:
            break
        command = layout.split(row)["right"]
        target = next(np.asarray(v, float) for name, v in command.items() if name != "gripper")
        step = np.max(np.abs(target - q))
        assert step <= 1.0 / RATE_HZ * 1.5, f"row {rows}: joint step of {step:.4f} rad"
        q = target
        assert 0.0 <= command["gripper"] <= 1.0
        world.step(robot.kinematics.fk("right", q, tool=tool), float(command["gripper"]))
        rows += 1
    return robot.results.get("jenga_stack", {}), rows, error


# Both cameras see roughly 0.45 x 0.35 m of table: the stock sits left of and behind the site.
FOUR = [("blue", BIG, (-0.18, -0.13), 1.67), ("blue", BIG, (-0.08, -0.13), 1.42),
        ("green", BIG, (0.07, -0.01), 0.1), ("orange", SMALL, (-0.13, -0.29), 0.3)]


LEANING = ("green", BIG, (-0.07, -0.15), 1.5, 0.45)    # one end propped up 26 degrees


def test_four_blocks_become_two_crossed_layers(layout, program):
    world = World(FOUR)
    result, rows, error = rollout(layout, program, world)
    assert error is None and result["status"] == "stacked", (error, result)
    assert result["placed"] == 4 and result["layers"] == 2 and result["skipped"] == []
    center = np.array(CALIBRATION["stack_center_table"])
    # The three long blocks sort first; the short orange one ends up in the top layer.
    lower = [b for b in world.blocks if abs(world.height(b) - 0.04) < 0.003]
    upper = [b for b in world.blocks if world.height(b) > 0.07]
    assert len(lower) == 2 and len(upper) == 2 and world.blocks[3] in upper
    for layer, expected_yaw in ((lower, 0.0), (upper, math.pi / 2)):
        offsets = sorted(float((world.xy(b) - center) @ [-math.sin(expected_yaw), math.cos(expected_yaw)])
                         for b in layer)
        # Side by side across the layer's direction, a finger's gap apart, centred.
        assert offsets[0] == pytest.approx(-0.0525, abs=0.008), offsets
        assert offsets[1] == pytest.approx(0.0525, abs=0.008), offsets
        for block in layer:
            along = (world.xy(block) - center) @ [math.cos(expected_yaw), math.sin(expected_yaw)]
            assert abs(along) < 0.008
            turn = (world.yaw(block) - expected_yaw + math.pi / 2) % math.pi - math.pi / 2
            assert abs(turn) < 0.05, (block["color"], world.yaw(block))
    # Each upper block rests on the lower layer, not on the table.
    assert sorted(round(world.height(b), 3) for b in upper) == [0.077, 0.08]
    assert result["top_heights_m"][:2] == pytest.approx([0.04, 0.04], abs=0.004)
    assert result["height_m"] == pytest.approx(0.08, abs=0.005)
    # It looked once per block, plus the check after each placement.
    assert world.looks == 8 and rows > 2000
    # The gripper was in the picture every time and was not taken for something on the table.
    assert world.arm_pixels > 2000


def test_the_stack_is_built_from_the_rigs_depth_stream_when_it_is_offered(layout, program):
    """With the depth stream on offer the program makes no stereo call of its
    own, and builds the same stack; switched off by parameter, it goes back to
    calling the stereo tool."""
    world = World(FOUR)
    result, _, error = rollout(layout, program, world, depth_stream=True)
    assert error is None and result["status"] == "stacked", (error, result)
    assert result["placed"] == 4 and result["layers"] == 2
    assert world.shots > 0 and world.looks == 0

    world = World(FOUR)
    result, _, error = rollout(layout, program, world, depth_stream=True,
                               parameters={"use_depth_stream": False})
    assert error is None and result["placed"] == 4
    assert world.shots == 0 and world.looks > 0


def test_a_block_that_slips_out_of_the_gripper_stops_the_stack(layout, program):
    world = World(FOUR, grip_works=False)
    before = [world.xy(b).copy() for b in world.blocks]
    result, rows, error = rollout(layout, program, world)
    assert error is not None and "is not on the stack" in error, error
    assert result["status"] == "placement_unverified" and result["placed"] == 0
    # It stopped after the first block: nothing else was touched.
    assert all(np.allclose(world.xy(b), xy) for b, xy in zip(world.blocks, before))


def test_a_block_the_right_camera_cannot_see_is_passed_over(layout, program):
    hidden = ("green", SMALL, (-0.30, -0.22), 1.57)          # left of the right camera's view
    world = World([FOUR[0], FOUR[1], hidden])
    result, _, error = rollout(layout, program, world)
    assert error is None and result["status"] == "stacked", (error, result)
    assert result["placed"] == 2 and result["layers"] == 1
    assert len(result["skipped"]) == 1 and "green" in result["skipped"][0]
    assert "outside the right camera" in result["skipped"][0]
    assert world.height(world.blocks[2]) == pytest.approx(0.037)  # never moved


def test_a_block_half_out_of_the_right_cameras_view_is_passed_over(layout, program):
    # Measured from the part with depth, its centre would be 4 cm off and so would the grasp.
    partly = ("blue", BIG, (-0.20, -0.27), 0.1)
    world = World([FOUR[1], FOUR[2], partly])
    result, _, error = rollout(layout, program, world)
    assert error is None and result["placed"] == 2, (error, result)
    assert len(result["skipped"]) == 1 and "only partly seen" in result["skipped"][0]
    assert world.xy(world.blocks[2]) == pytest.approx([-0.20, -0.27])


def test_a_leftover_block_goes_on_top_alone_and_centred(layout, program):
    world = World(FOUR[:3])
    result, _, error = rollout(layout, program, world)
    assert error is None and result["placed"] == 3 and result["layers"] == 2, (error, result)
    top = max(world.blocks, key=world.height)
    assert world.height(top) == pytest.approx(0.08, abs=0.002)
    assert np.linalg.norm(world.xy(top) - CALIBRATION["stack_center_table"]) < 0.008


def test_a_leaning_block_is_taken_by_its_sloping_face_and_set_down_level(layout, program):
    world = World([FOUR[0], LEANING])
    result, _, error = rollout(layout, program, world, parameters={"block_thickness_m": 0.04})
    assert error is None and result["placed"] == 2 and result["layers"] == 1, (error, result)
    center = np.array(CALIBRATION["stack_center_table"])
    for block in world.blocks:
        assert world.height(block) == pytest.approx(0.04, abs=0.001)      # flat on the table
        assert abs(abs((world.xy(block) - center)[1]) - 0.0525) < 0.012
        assert abs((world.yaw(block) + math.pi / 2) % math.pi - math.pi / 2) < 0.06


@pytest.mark.parametrize("blocks, parameters, text", [
    ([FOUR[0], FOUR[1], ("green", BIG, (0.12, -0.18), 0.0)], {}, "lying on the stack site"),
    ([FOUR[0]], {}, "need at least two measurable blocks"),
    (FOUR, {"stack_center_table": [0.45, -0.20]}, "not visible to both cameras"),
    (FOUR, {"stack_center_table": None}, "requires calibrated parameters: stack_center_table"),
    ([FOUR[0], LEANING], {}, "lay it flat, or set block_thickness_m"),
])
def test_it_refuses_before_moving(layout, program, blocks, parameters, text):
    result, rows, error = rollout(layout, program, World(blocks), parameters=parameters)
    assert rows == 0 and error is not None and text in error, (rows, error, result)


def test_an_arm_waiting_over_the_stack_site_is_judged_by_what_the_cameras_see(layout, program):
    # No geometric rule about where the arm waits: from where the demonstrations
    # start, the run either goes ahead or stops on what the cameras cannot see.
    result, rows, error = rollout(layout, program, World(FOUR), start_q=DEMO_START_Q)
    assert error is None or "the arm is waiting over the stack site" not in error, error


def test_a_block_partly_hidden_behind_the_arm_is_passed_over(layout, program):
    # What shows of it measures as a shorter block with its centre in the wrong place.
    world = World(FOUR)
    before = world.xy(world.blocks[0]).copy()
    result, _, error = rollout(layout, program, world, start_q=HIDING_Q)
    assert error is None and result["status"] == "stacked", (error, result)
    assert result["placed"] == 3 and len(result["skipped"]) == 1, result
    assert "blue" in result["skipped"][0] and "partly hidden behind the arm" in result["skipped"][0]
    assert np.allclose(world.xy(world.blocks[0]), before)


def test_layout_rules():
    path = resolve_program("jenga_stack")
    namespace = {"np": np, "cv2": cv2, "math": math}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    p = {"max_layers": 4, "blocks_per_layer": 2, "thickness_tolerance_m": 0.012, "layer_gap_m": 0.04,
         "stack_yaw_rad": 0.0, "stack_center_table": np.zeros(2)}
    block = lambda length, width=0.065, thickness=0.04: {  # noqa: E731
        "length": length, "width": width, "thickness": thickness}
    slots = namespace["_layout"](p, [block(0.125, 0.047, 0.037), block(0.19), block(0.19), block(0.19),
                                     block(0.19)])
    # Longest first, two per layer, the odd one alone on top; each layer a quarter turn on.
    assert [(s["layer"], s["block"]["length"]) for s in slots] == [
        (0, 0.19), (0, 0.19), (1, 0.19), (1, 0.19), (2, 0.125)]
    assert [round(s["angle"] / (math.pi / 2)) for s in slots] == [0, 0, 1, 1, 2]
    assert [round(s["bottom"], 3) for s in slots] == [0.0, 0.0, 0.04, 0.04, 0.08]
    assert slots[0]["xy"] == pytest.approx([0.0, -0.0525]) and slots[3]["xy"] == pytest.approx([-0.0525, 0.0])
    assert slots[4]["xy"] == pytest.approx([0.0, 0.0])
    # Blocks of different thickness do not share a layer.
    slots = namespace["_layout"](p, [block(0.19), block(0.18, thickness=0.065)])
    assert [s["layer"] for s in slots] == [0, 1] and slots[1]["bottom"] == pytest.approx(0.04)
    # A pair that would overhang the short blocks below it is stacked singly instead.
    slots = namespace["_layout"](p, [block(0.10), block(0.10), block(0.09), block(0.09)])
    assert [s["layer"] for s in slots] == [0, 0, 1, 2]
    # A block too short to reach across the pair below cannot be placed.
    with pytest.raises(ValueError, match="too short to bridge"):
        namespace["_layout"]({**p, "layer_gap_m": 0.10}, [block(0.3, 0.05), block(0.3, 0.05),
                                                          block(0.09, 0.04)])
    assert Path(path).name == "jenga_stack.py"
