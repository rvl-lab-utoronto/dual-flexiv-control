"""One round of Jenga (cijntje-skills: skills/jenga.py) against a simulated tower.

Real: the skills, the code-policy runtime, the arm model, IK and the planner.
Simulated: a tower of wooden blocks at the place and size of the one on the rig
on 2026-12-08, which the fingertips can push, the gripper can take and let
fall; the stereo camera of the Jenga stacking test (with the seams between
blocks drawn in); and the arm's force reading. The arm follows every target
exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import test_jenga_stack_policy as stack
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import (
    CodePolicy, CodePolicyError, Robot, compile_program, load_skill_library, resolve_program,
)
from dual_flexiv_control.session import compose_config
from test_jenga_stack_policy import CALIBRATION, RATE_HZ, World

stack.RGB.setdefault("wood", (205, 170, 125))

SIZE = (0.15, 0.05, 0.03)                      # length, width, thickness [m]
LENGTH, WIDTH, THICK = SIZE
CENTER = np.array([0.0135, -0.1305])           # table frame, as measured on the rig
AWAY = np.array([0.0366, 0.9993])              # tower axis pointing away from the camera
ACROSS = np.array([-0.9993, 0.0366])
HOME_Q = np.array([0.0, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0])   # the default task's home
BIAS = np.array([-1.43, 5.78, 1.99, -0.45, -0.08, -0.13])        # the wrench at rest on the rig
PARAMETERS = {**CALIBRATION, "block_size_m": list(SIZE)}


@pytest.fixture(autouse=True)
def no_mount(request, monkeypatch):
    """The simulated world has no pedestal or static-camera body.

    The tower stands where the rig's static camera sees it. On the real rig the
    arm cannot reach it there without folding into its own mount (see
    ``test_the_mount_rules_out_the_tower_where_the_camera_sees_it``), so the
    tests of the round's mechanics leave the mount out.
    """
    from dual_flexiv_control.tools import rig_model

    if request.node.name.startswith("test_the_mount_rules_out"):
        return
    monkeypatch.setattr(rig_model, "mount_obstacles", lambda side: [])


class Tower(World):
    """A Jenga tower the arm can poke, grip and pull blocks out of."""

    def __init__(self, layers=6, *, tight=(), missing=(), jam=(), friction=0.4, chamfer=0.002,
                 rider_weight_n=0.8, rider_friction_n=0.4):
        super().__init__([])
        # The seam between two layers is a groove: each block's edges are rounded
        # by ``chamfer``. Fingertips whose upper edge reaches into it, poking a
        # block's end, lift the block above a little; on the way out it rides on
        # them, pressing down with ``rider_weight_n`` and holding them back with
        # ``rider_friction_n`` while it slides (as on the rig on 2026-12-09).
        self.chamfer = chamfer
        self.rider_weight_n = rider_weight_n
        self.rider_friction_n = rider_friction_n
        self.rider = None
        self.caught = []                        # every block that rode out, once each catch
        self.fell = None                        # the block that slid off the tower, if any
        for layer in range(1, layers + 1):
            end_on = layer % 2 == 1
            along, offset = (AWAY, ACROSS) if end_on else (ACROSS, AWAY)
            for slot in (-1, 0, 1):
                if (layer, slot) in missing:
                    continue
                block = self._block("wood", SIZE, CENTER + offset * slot * WIDTH,
                                    math.atan2(along[1], along[0]), lift=(layer - 1) * THICK)
                block.update(layer=layer, slot=slot, tight=(layer, slot) in tight,
                             jam=(layer, slot) in jam, friction=friction,
                             built=block["pose"].copy(), dropped_m=None)
                self.blocks.append(block)
        self.force = np.zeros(3)
        self.peak_force = 0.0
        self.toppled = False
        self.collided = None                    # what the fingers ran into, if anything
        self.tools.register("foundationstereo", self.stereo)  # the base World has the fast one
        self._noise = np.random.default_rng(0)

    def block(self, layer, slot):
        return next(b for b in self.blocks if (b["layer"], b["slot"]) == (layer, slot))

    def moved(self, block):
        return float(np.linalg.norm(block["pose"][:3, 3] - block["built"][:3, 3]))

    def wrench(self):
        return BIAS + np.r_[self.force, 0, 0, 0] + self._noise.normal(0, 0.01, 6)

    # -- camera ------------------------------------------------------------------

    def _render(self):
        if self._ids is not None:
            return
        super()._render()
        # Where one block ends and the next begins shows as a dark line.
        edge = np.zeros(self._ids.shape, bool)
        edge[:, 1:] |= self._ids[:, 1:] != self._ids[:, :-1]
        edge[1:, :] |= self._ids[1:, :] != self._ids[:-1, :]
        self._rgb = self._rgb.copy()
        self._rgb[edge & (self._ids >= 0)] //= 2

    # -- contact -----------------------------------------------------------------

    def _inserted(self, block):
        """How much of a block that is being drawn out is still inside the tower."""
        far_face = CENTER @ AWAY + LENGTH / 2
        tail = (self.xy(block) - self.basis.T @ block["pose"][:3, 0] * LENGTH / 2) @ AWAY
        return max(0.0, far_face - tail)

    def _fingers_hit(self, tcp, opening, ignore):
        """The first block a finger is inside of, or 'table'."""
        for back in np.linspace(0.0, 0.09, 10):
            for sign in (-1.0, 1.0):
                point = tcp[:3, 3] - tcp[:3, 2] * back + tcp[:3, 0] * sign * (opening / 2 + 0.0045)
                if (point - self.top) @ self.normal < 0.002:
                    return "table"
                for block in self.blocks:
                    if block is ignore:
                        continue
                    local = np.linalg.inv(block["pose"]) @ np.append(point, 1.0)
                    if np.all(np.abs(local[:3]) < block["size"] / 2 - 0.001):
                        return "layer %d slot %d" % (block["layer"], block["slot"])
        return None

    def step(self, tcp, grip):
        opening = (1.0 - grip) * CALIBRATION["gripper_max_open_m"]
        self._arm_still = self.arm is not None and np.allclose(tcp, self.arm, atol=1e-9)
        self.arm = tcp
        self.force = np.zeros(3)
        touched = None
        if self.held is not None:
            block, offset = self.held
            touched = block
            if opening >= THICK + 0.004:
                self.held = None
                self._land(block)
            else:
                moving = not np.allclose(block["pose"], tcp @ offset, atol=1e-9)
                block["pose"] = tcp @ offset
                if moving and self._inserted(block) > 0:     # friction only while it slides
                    self.force = -AWAY_BASE(self) * (12.0 if block["jam"] else block["friction"])
            self._ids = None
        elif grip > 0.9:
            tip = np.append(tcp[:3, 3], 1.0)
            for block in self.blocks:
                local = np.linalg.inv(block["pose"]) @ tip
                if not (abs(local[0]) < LENGTH / 2 and abs(local[1]) < WIDTH / 2
                        and abs(local[2]) < THICK / 2):
                    continue
                touched = block
                # Square on to its end (x) or one of its long sides (y)?
                pointing = block["pose"][:3, :3].T @ tcp[:3, 2]
                axis = 0 if abs(pointing[0]) >= 0.95 else 1 if abs(pointing[1]) >= 0.95 else None
                # How far the fingertips' upper edge is above the flat part of the face.
                high = local[2] + 0.00725 - THICK / 2
                # The closed fingertips are 18 x 14.5 mm: they must fit the face.
                if (axis is None or abs(local[1 - axis]) > SIZE[1 - axis] / 2 - 0.009
                        or local[2] < -(THICK / 2 - 0.00725) or high >= self.chamfer):
                    self.collided = self.collided or "edge of layer %d slot %d" % (
                        block["layer"], block["slot"])
                    break
                sign = 1.0 if pointing[axis] > 0 else -1.0
                inward = block["pose"][:3, axis] * sign
                depth = sign * local[axis] + SIZE[axis] / 2
                if block["tight"]:
                    push = 1000.0 * depth                  # the arm pressing on it: 1 N per mm
                    self.toppled = self.toppled or push > 8.0
                else:
                    block["pose"] = block["pose"].copy()
                    block["pose"][:3, 3] += inward * depth
                    push = block["friction"]
                    self._ids = None
                self.force = -inward * push
                if high > -self.chamfer and self.rider is None:
                    self._catch(block, tcp, inward)
                break
            else:
                self.force = self._underside(tcp)
            self._ride(tcp)
        elif opening <= THICK + 0.002:
            pad = np.append(tcp[:3, 3] - tcp[:3, 2] * 0.01, 1.0)
            for block in self.blocks:
                local = np.linalg.inv(block["pose"]) @ pad
                if (abs(tcp[:3, 0] @ block["pose"][:3, 2]) > 0.95 and abs(local[0]) < LENGTH / 2
                        and abs(local[1]) < WIDTH / 2 and abs(local[2]) < 0.008):
                    self.held = (block, np.linalg.inv(tcp) @ block["pose"])
                    touched = block
                    break
        self.peak_force = max(self.peak_force, float(np.linalg.norm(self.force)))
        self.collided = self.collided or self._fingers_hit(tcp, opening, touched)

    def _underside(self, tcp):
        """Force on the closed fingertips resting on top of a block: 1 N per mm pressed in."""
        down = tcp[:3, 1] if tcp[:3, 1] @ self.normal < 0 else -tcp[:3, 1]
        deepest = 0.0
        for back in (0.002, 0.012, 0.022, 0.032):
            for sign in (-1.0, 1.0):
                point = tcp[:3, 3] - tcp[:3, 2] * back + down * 0.00725 + tcp[:3, 0] * sign * 0.009
                for block in self.blocks:
                    local = np.linalg.inv(block["pose"]) @ np.append(point, 1.0)
                    if np.all(np.abs(local[:3]) < block["size"] / 2):
                        deepest = max(deepest, THICK / 2 - local[2])
        return self.normal * 1000.0 * deepest

    def _catch(self, block, tcp, inward):
        """The fingertips' upper edge went into the seam above ``block``: what lies there rides."""
        above = tcp[:3, 3] + self.normal * (0.00725 + self.chamfer + 0.002)
        for other in self.blocks:
            if other is block or other["layer"] != block["layer"] + 1:
                continue
            local = np.linalg.inv(other["pose"]) @ np.append(above, 1.0)
            if np.all(np.abs(local[:3]) < other["size"] / 2):
                seam = float((other["pose"][:3, 3] - self.top) @ self.normal) - THICK / 2
                self.rider = {"block": other, "inward": inward, "seam": seam,
                              "at": float(tcp[:3, 3] @ inward), "out": False}
                self.caught.append(other)
                return

    def _ride(self, tcp):
        """Carry the block riding on the fingertips out with them, until they drop from under it."""
        if self.rider is None:
            return
        rider = self.rider
        edge = float((tcp[:3, 3] - self.top) @ self.normal) + 0.00725
        if edge < rider["seam"] - self.chamfer - 0.0005:
            self.rider = None                  # it rests on its own layer again
            return
        at = float(tcp[:3, 3] @ rider["inward"])
        moved = at - rider["at"]
        rider["at"] = at
        if moved < 0:
            rider["out"] = True
            block = rider["block"]
            block["pose"] = block["pose"].copy()
            block["pose"][:3, 3] += rider["inward"] * moved
            self._ids = None
            if self.moved(block) > WIDTH / 2 and block["layer"] == max(b["layer"] for b in self.blocks):
                self.fell, self.rider = block, None
                return
        if rider["out"]:
            self.force = self.force - self.normal * self.rider_weight_n
            if moved < 0:
                self.force = self.force + rider["inward"] * self.rider_friction_n

    def _land(self, block):
        """Let go: the block keeps its attitude and falls straight to the table."""
        corners = [block["pose"][:3, 3] + block["pose"][:3, :3] @ (np.array(signs) * block["size"] / 2)
                   for signs in ((x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1))]
        lowest = min(float((corner - self.top) @ self.normal) for corner in corners)
        block["pose"] = block["pose"].copy()
        block["pose"][:3, 3] -= self.normal * lowest
        block["dropped_m"] = lowest


def AWAY_BASE(world):
    return world.basis @ AWAY


PROGRAM = '''
def run(robot):
    p = robot.parameters
    report = robot.results.setdefault("jenga", {})
    yield from skills.jenga_round(robot, p["side"], p, p["block_size_m"], p["T_flange_tcp"],
                                  p["gripper_max_open_m"], report=report, **p.get("jenga", {}))
'''


@pytest.fixture(scope="module")
def skills():
    return load_skill_library()


@pytest.fixture(scope="module")
def layout():
    cfg = compose_config(["rig=right_wrist"])
    return DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])


def make_robot(layout, world):
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, RATE_HZ, tools=world.tools)
    robot.parameters = dict(PARAMETERS)
    return robot


def rollout(layout, world, *, source=PROGRAM, options=None, max_rows=40000, frozen=False,
            wrench=True):
    """Run a program to its end against the world. Returns (report, rows, error, final q).

    ``frozen`` is an offline check: the arm is taken to reach each target but the
    world never hears of it, so frames and force stay as they were.
    """
    robot = make_robot(layout, world)
    if options:
        robot.parameters["jenga"] = options
    policy = CodePolicy(compile_program(source, "jenga_test.py"), robot, chunk_steps=1,
                        name="jenga_test")
    tool = np.array(CALIBRATION["T_flange_tcp"], float)
    q, rows, error = HOME_Q.copy(), 0, None
    world.arm = robot.kinematics.fk("right", q, tool=tool)
    still = world.wrench()
    while rows < max_rows:
        left, right = world.images()
        observation = {"observation.state": q.astype(np.float32),
                       "observation.images.static_left": left,
                       "observation.images.static_right": right}
        if wrench:
            observation["observation.wrench.right"] = still if frozen else world.wrench()
        try:
            row = policy.infer(observation)[0]
        except CodePolicyError as exc:
            error = str(exc)
            break
        if policy.finished:
            break
        command = layout.split(row)["right"]
        target = next(np.asarray(v, float) for name, v in command.items() if name != "gripper")
        step = np.max(np.abs(target - q))
        assert step <= 1.0 / RATE_HZ, f"row {rows}: joint step of {step:.4f} rad"
        q = target
        assert 0.0 <= command["gripper"] <= 1.0
        if not frozen:
            world.step(robot.kinematics.fk("right", q, tool=tool), float(command["gripper"]))
        rows += 1
    assert rows < max_rows, "the program did not finish"
    return robot.results.get("jenga", {}), rows, error, q


def look(skills, layout, world):
    left, _ = world.images()
    depth = world.stereo(left, left, focal_length_px=CALIBRATION["K"][0][0],
                         baseline_m=CALIBRATION["baseline_m"])
    valid = depth.valid & np.isfinite(depth.depth_m)
    return skills.jenga_tower_from_depth(PARAMETERS, left, depth.depth_m, valid, SIZE)


# -- seeing the tower --------------------------------------------------------------


def test_the_tower_is_measured_where_it_stands(skills, layout):
    world = Tower()
    tower = look(skills, layout, world)
    assert tower["layers"] == 6 and abs(tower["top_height_m"] - 0.18) < 0.003
    assert np.linalg.norm(tower["center_xy"] - CENTER) < 0.003
    assert tower["basis"].T @ tower["away"] @ AWAY > 0.9995
    assert tower["end_on"] == [True, False, True, False, True, False]
    assert tower["end_on_margin"] > 2
    for layer in (1, 3, 5):
        assert tower["slots"][layer - 1] == [True, True, True]
    for layer in (2, 4, 6):                      # only the block nearest the camera shows
        assert tower["slots"][layer - 1] == [True, None, None]
    block = skills.jenga_block(tower, 5, 1)
    assert np.allclose(block["center"], world.block(5, 1)["pose"][:3, 3], atol=0.004)
    assert block["along"] @ world.block(5, 1)["pose"][:3, 0] > 0.999


def test_candidates_keep_every_layer_standing(skills, layout):
    full = look(skills, layout, Tower())
    assert skills.jenga_candidates(full) == [
        {"layer": 5, "slot": 0}, {"layer": 5, "slot": 1}, {"layer": 5, "slot": -1},
        {"layer": 3, "slot": 0}, {"layer": 3, "slot": 1}, {"layer": 3, "slot": -1}]
    assert [c["layer"] for c in skills.jenga_candidates(full, protect_top_layers=2)] == [3, 3, 3]
    played = look(skills, layout, Tower(missing={(5, 1), (3, 0)}))
    assert played["slots"][4] == [True, True, False] and played["slots"][2] == [True, False, True]
    # Layer 5 can spare its remaining side block; layer 3 stands on its two side blocks.
    assert skills.jenga_candidates(played) == [{"layer": 5, "slot": -1}]


@pytest.mark.parametrize("layers, size, text", [
    (1, SIZE, "not a whole number"),
    (6, (0.15, 0.05, 0.04), "not a whole number"),
    (6, (0.20, 0.066, 0.03), "not one block length"),
    (6, (0.15, 0.03, 0.03), "three widths"),
])
def test_what_is_not_this_tower_is_refused(skills, layout, layers, size, text):
    world = Tower(layers)
    left, _ = world.images()
    depth = world.stereo(left, left, focal_length_px=CALIBRATION["K"][0][0],
                         baseline_m=CALIBRATION["baseline_m"])
    with pytest.raises(ValueError, match=text):
        skills.jenga_tower_from_depth(PARAMETERS, left, depth.depth_m,
                                      depth.valid & np.isfinite(depth.depth_m), size)


def test_an_empty_table_is_refused(skills, layout):
    world = Tower(0)
    left, _ = world.images()
    depth = world.stereo(left, left, focal_length_px=CALIBRATION["K"][0][0],
                         baseline_m=CALIBRATION["baseline_m"])
    with pytest.raises(ValueError, match="nothing stands on the table"):
        skills.jenga_tower_from_depth(PARAMETERS, left, depth.depth_m,
                                      depth.valid & np.isfinite(depth.depth_m), SIZE)


# -- the round -----------------------------------------------------------------------


def others_untouched(world, taken):
    return all(world.moved(block) < 1e-6 for block in world.blocks if block is not taken)


def tried(report):
    """The attempts that got as far as a poke (the others were out of reach)."""
    return [attempt for attempt in report["attempts"] if "skipped" not in attempt]


# With the arm's links checked against each other, these are the blocks of the
# simulated tower the arm can reach, in the order the round tries them.
FIRST, SECOND, THIRD = (5, 1), (3, 0), (3, 1)


def test_a_loose_block_is_pushed_gripped_drawn_out_and_set_down(layout):
    world = Tower()
    report, rows, error, q = rollout(layout, world)
    assert error is None, error
    assert report["status"] == "removed" and report["block"] == dict(zip(("layer", "slot"), FIRST))
    attempt = tried(report)[0]
    assert attempt["loose"] and attempt["contact"] and 0.2 < attempt["peak_force_n"] < 0.6
    assert abs(attempt["pushed_m"] - 0.03) < 0.003
    assert attempt["after_push"] == {"tower_ok": True, "layers": 6, "shift_m": pytest.approx(0, abs=0.003),
                                     "block_in_place": False}
    assert attempt["pull"]["pulled_out"] and attempt["pull"]["set_down"] == "set down on its side"
    assert attempt["after_pull"]["tower_ok"]
    taken = world.block(*FIRST)
    assert world.collided is None and not world.toppled and world.held is None
    assert others_untouched(world, taken)
    # Out past the far side, on the table on its side, let go from a few millimetres.
    assert (world.xy(taken) - CENTER) @ AWAY > LENGTH + 0.02
    assert abs(world.height(taken) - (WIDTH + THICK) / 2) < 0.005 or abs(
        float((taken["pose"][:3, 3] - world.top) @ world.normal) - WIDTH / 2) < 0.005
    assert 0.0 <= taken["dropped_m"] < 0.008
    assert np.allclose(q, HOME_Q, atol=1e-6)
    assert world.peak_force < 1.0


def test_tight_blocks_are_felt_and_left_where_they_are(layout):
    world = Tower(tight={FIRST, SECOND})
    report, rows, error, q = rollout(layout, world)
    assert error is None, error
    assert report["status"] == "removed" and report["block"] == dict(zip(("layer", "slot"), THIRD))
    first, second, third = tried(report)
    for attempt in (first, second):
        assert not attempt["loose"] and attempt["peak_force_n"] > 1.5 and attempt["pushed_m"] == 0.0
        assert attempt["after_push"]["block_in_place"] is True and "pull" not in attempt
    assert third["loose"] and third["pull"]["pulled_out"]
    # The push stopped within a few newtons of the limit: far from moving the tower.
    assert world.peak_force < 3.0 and not world.toppled and world.collided is None
    assert others_untouched(world, world.block(*THIRD))


def test_with_no_loose_block_nothing_is_taken(layout):
    tight = {(layer, slot) for layer in (3, 5) for slot in (-1, 0, 1)}
    world = Tower(tight=tight)
    report, rows, error, q = rollout(layout, world, options={"max_attempts": 3})
    assert error is None, error
    assert report["status"] == "no_loose_block"
    assert [(a["layer"], a["slot"]) for a in tried(report)] == [FIRST, SECOND, THIRD]
    assert all(not a["loose"] and a["pushed_m"] == 0.0 for a in tried(report))
    assert others_untouched(world, None) and not world.toppled and world.collided is None
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_a_block_that_jams_on_the_way_out_is_let_go(layout):
    world = Tower(jam={FIRST})
    report, rows, error, q = rollout(layout, world)
    assert error is None, error
    assert report["status"] == "stuck"
    pull = tried(report)[0]["pull"]
    assert not pull["pulled_out"] and pull["peak_force_n"] > 3.0 and pull["pulled_m"] < 0.01
    assert world.held is None and not world.toppled
    assert world._inserted(world.block(*FIRST)) > 0.10        # still mostly in the tower
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_an_offline_check_stops_before_gripping(layout):
    """With frames and force that never change, the round ends after the first probe."""
    world = Tower()
    report, rows, error, q = rollout(layout, world, frozen=True)
    assert error is None, error
    assert report["status"] == "push_not_seen"
    assert tried(report)[0]["after_push"]["block_in_place"] is True
    assert "pull" not in tried(report)[0]
    # The agent's offline check allows a program 120 s of rows.
    assert np.allclose(q, HOME_Q, atol=1e-6) and rows / RATE_HZ < 100


def test_without_a_force_reading_nothing_moves(layout):
    world = Tower()
    report, rows, error, q = rollout(layout, world, wrench=False)
    assert "no wrench reading" in error and rows == 0


def test_a_tower_seen_to_move_stops_the_round(layout):
    world = Tower()
    original = world.step

    def step(tcp, grip):
        original(tcp, grip)
        pushed = world.block(*FIRST)
        if world.moved(pushed) > 0.02 and not world.__dict__.get("shoved"):
            world.shoved = True                    # the push drags the whole tower 2 cm
            for block in world.blocks:
                block["pose"] = block["pose"].copy()
                block["pose"][:3, 3] += world.basis @ AWAY * 0.02
            world._ids = None

    world.step = step
    report, rows, error, q = rollout(layout, world)
    assert "the tower moved" in error
    assert report["status"] == "checking" and "pull" not in tried(report)[0]


def test_a_tower_inside_a_keep_out_volume_is_an_error_not_a_quiet_pass(skills, layout, monkeypatch):
    """No block can be reached without entering the rig's obstacle volume: nothing moves."""
    world = Tower()
    pose = np.array(PARAMETERS["table"]["pose"], float)
    pose[:3, 3] = world.top + world.basis @ CENTER + world.normal * 0.3
    monkeypatch.setitem(PARAMETERS, "obstacles", [{"pose": pose.tolist(), "size": [0.6, 0.6, 0.6]}])
    report, rows, error, q = rollout(layout, world)
    assert "none of the 6 candidate blocks can be reached" in error and "keep-out" in error
    assert rows == 0 and not tried(report)
    kept = skills.jenga_motion(PARAMETERS)
    assert len(kept["obstacles"]) == 2 and kept["check_collisions"] and "tool_boxes" not in kept


def test_keep_out_only_shapes_what_the_skill_plans(skills, monkeypatch):
    """The skill proposes; it does not refuse a setting. What the arm may do is
    the control service's workspace gate (tests/test_workspace_gate.py)."""
    pose = np.array(PARAMETERS["table"]["pose"], float)
    monkeypatch.setitem(PARAMETERS, "obstacles", [{"pose": pose.tolist(), "size": [0.6, 0.8, 1.0]}])
    monkeypatch.setitem(PARAMETERS, "tool_boxes", [{"pose": np.eye(4).tolist(), "size": [0.1, 0.1, 0.1]}])
    assert len(skills.jenga_motion(PARAMETERS, keep_out=False)["obstacles"]) == 1   # the table only
    with pytest.raises(ValueError, match="0 to 0.5 m"):
        skills.jenga_motion(PARAMETERS, keep_out=2.0)
    reach = skills.jenga_motion(PARAMETERS, keep_out=0.15)
    assert reach["obstacles"][0]["size"] == pytest.approx([0.3, 0.5, 0.7])       # 15 cm in on every face
    assert len(skills.jenga_motion(PARAMETERS, keep_out=0.3)["obstacles"]) == 1   # nothing left of it
    assert skills.jenga_motion(PARAMETERS)["max_velocity"] == 0.25
    # The long moves carry the gripper and wrist-camera boxes; moves at the tower do not.
    assert len(skills.jenga_motion(PARAMETERS, gripper=True)["tool_boxes"]) == 1


def test_long_moves_keep_the_fingertips_slow(layout):
    """No row of a round moves the fingertips faster than 0.2 m/s."""
    world = Tower()
    tips, step = [], world.step

    def recording(tcp, gripper):
        tips.append(np.array(tcp[:3, 3]))
        return step(tcp, gripper)

    world.step = recording
    report, rows, error, q = rollout(layout, world)
    assert error is None and len(tips) == rows
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=1) * RATE_HZ
    assert speed.max() <= 0.2 * 1.1, speed.max()


def test_the_mount_rules_out_the_tower_where_the_camera_sees_it(layout):
    """What stopped the 2026-12-09 run: reaching this tower folds the arm into its mount."""
    report, rows, error, q = rollout(layout, Tower())
    assert "none of the 6 candidate blocks can be reached" in error
    assert "would hit its own mount" in error and rows == 0


def test_blocks_too_low_for_the_gripper_are_not_planned(skills, layout):
    world = Tower()
    tower = look(skills, layout, world)
    robot = make_robot(layout, world)
    robot._observe({"observation.state": HOME_Q.astype(np.float32)})
    with pytest.raises(ValueError, match="too low"):
        skills.jenga_plan(robot, "right", tower, {"layer": 1, "slot": 0},
                          CALIBRATION["T_flange_tcp"], 0.1)
    with pytest.raises(ValueError, match="end-on"):
        skills.jenga_plan(robot, "right", tower, {"layer": 4, "slot": 0},
                          CALIBRATION["T_flange_tcp"], 0.1)
    with pytest.raises(ValueError, match="slender fingertips"):
        skills.jenga_plan(robot, "right", tower, {"layer": 5, "slot": 1},
                          CALIBRATION["T_flange_tcp"], 0.1, push_m=0.05)


def test_the_built_in_program_runs_the_round(layout):
    world = Tower()
    path = resolve_program("jenga_take_block")
    report, rows, error, q = rollout(layout, world, source=path.read_text())
    assert error is None, error
    assert report["status"] == "removed"
