"""The skill library: how it loads, what each seeded skill does, and a pick built from it.

The pick runs against the simulated table, camera and gripper of the Jenga test,
with the real kinematics and planner.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.policy import code
from dual_flexiv_control.policy.code import (
    CodePolicy, CodePolicyError, Robot, compile_program, load_skill_library, resolve_program,
)
from test_jenga_stack_policy import CALIBRATION, FOUR, RATE_HZ, WATCH_Q, World

SEEDED = {"follow", "hold", "mask_points", "pixels_to_base", "plan_pick", "ramp_gripper",
          "rigid_transform", "segment_one", "stereo_depth", "stereo_pair", "top_down_grasp",
          "top_face", "touches_border"}


@pytest.fixture(scope="module")
def skills():
    return load_skill_library()


def library(tmp_path, files: dict[str, str]):
    for name, source in files.items():
        (tmp_path / name).write_text(source)
    return load_skill_library(tmp_path)


# -- loading ---------------------------------------------------------------------


def test_the_package_library_loads_with_every_seeded_skill_documented(skills):
    assert SEEDED <= set(skills.names())
    for name in skills.names():
        assert getattr(skills, name).__doc__.strip()
    assert len(skills.digest()) == 12


def test_programs_see_the_library_as_skills():
    run = compile_program("def run(robot):\n    yield skills.rigid_transform(np.eye(4))\n")
    assert np.array_equal(next(run(None)), np.eye(4))


def test_a_program_can_be_given_another_library(tmp_path):
    lib = library(tmp_path, {"a.py": 'def two():\n    """2."""\n    return 2\n'})
    run = compile_program("def run(robot):\n    yield skills.two()\n", skills=lib)
    assert next(run(None)) == 2
    with pytest.raises(AttributeError, match="no skill named 'rigid_transform'"):
        next(compile_program("def run(robot):\n    yield skills.rigid_transform(1)\n",
                             skills=lib)(None))


def test_private_helpers_stay_in_their_file_and_skills_call_each_other(tmp_path):
    lib = library(tmp_path, {
        "a.py": 'def _half(x):\n    return x / 2\n\ndef half(x):\n    """Half."""\n    return _half(x)\n',
        "b.py": 'def quarter(x):\n    """Quarter."""\n    return skills.half(skills.half(x))\n',
    })
    assert lib.names() == ["half", "quarter"]
    assert lib.quarter(8) == 2
    with pytest.raises(AttributeError):
        lib._half


@pytest.mark.parametrize("files, message", [
    ({"a.py": 'def f():\n    """F."""\n', "b.py": 'def f():\n    """F again."""\n'},
     "defined in both"),
    ({"a.py": "def f():\n    return 1\n"}, "has no docstring"),
    ({"a.py": 'def run(robot):\n    """Not a skill."""\n    yield 0\n'}, "defines run"),
    ({"a.py": "import os\n"}, "failed to load"),
])
def test_a_bad_skill_file_refuses_to_load(tmp_path, files, message):
    with pytest.raises(CodePolicyError, match=message):
        library(tmp_path, files)


def test_skill_files_have_the_restricted_builtins(tmp_path):
    # Refused when the file loads (before: a NameError when f ran).
    with pytest.raises(code.CodePolicyError, match="uses open"):
        library(tmp_path, {"a.py": 'def f():\n    """F."""\n    return open("/etc/passwd")\n'})


def test_the_digest_follows_the_source(tmp_path):
    a = library(tmp_path, {"a.py": 'def f():\n    """F."""\n'}).digest()
    b = library(tmp_path, {"a.py": 'def f():\n    """F, changed."""\n'}).digest()
    assert a != b


# -- the seeded skills -----------------------------------------------------------


def test_rigid_transform_refuses_what_is_not_one(skills):
    assert np.array_equal(skills.rigid_transform(np.eye(4).tolist()), np.eye(4))
    bad = np.eye(4)
    bad[0, 0] = 2
    with pytest.raises(ValueError, match="T_x is not a rigid transform"):
        skills.rigid_transform(bad, "T_x")
    with pytest.raises(ValueError, match="finite 4x4"):
        skills.rigid_transform(np.eye(3), "T_x")


def _box_top(center, close, along, up, width, length, n=40):
    """Points on a box's top face (with a little depth noise)."""
    u, v = np.meshgrid(np.linspace(-width / 2, width / 2, n), np.linspace(-length / 2, length / 2, n))
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.0005, u.size)
    return center + np.outer(u.ravel(), close) + np.outer(v.ravel(), along) + np.outer(noise, up)


def test_top_face_finds_centre_short_axis_and_size(skills):
    up = np.array([0.0, 0.0, 1.0])
    yaw = 0.4
    close = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    along = np.cross(up, close)
    center = np.array([0.5, -0.1, 0.04])
    points = _box_top(center, close, along, up, 0.06, 0.18)
    found, normal, axis, half = skills.top_face(points, up, np.array([1.0, 0.0, 0.0]))
    assert np.allclose(found, center, atol=0.002)
    assert normal @ up > 0.999
    assert abs(axis @ close) > 0.999 and axis @ np.array([1.0, 0, 0]) > 0
    assert np.allclose(2 * half, [0.06, 0.18], atol=0.004)


def test_top_face_matches_the_copy_it_was_taken_from(skills):
    """Same answer as jenga_stack's own _face: the seeding kept the verified logic."""
    path = resolve_program("jenga_stack")
    namespace = code._namespace("jenga", skills)
    exec(compile(path.read_text(), str(path), "exec"), namespace)  # noqa: S102
    up = np.array([0.1, 0.0, 1.0]) / np.linalg.norm([0.1, 0.0, 1.0])
    close = np.cross(up, [0.0, 1.0, 0.0])
    close /= np.linalg.norm(close)
    points = _box_top(np.array([0.4, 0.2, 0.05]), close, np.cross(up, close), up, 0.05, 0.12)
    reference = np.array([1.0, 0.0, 0.0])
    for ours, theirs in zip(skills.top_face(points, up, reference),
                            namespace["_face"](points, up, reference)):
        assert np.allclose(ours, theirs)


def test_top_down_grasp_pose_and_grip(skills):
    up, close = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    pose, grip = skills.top_down_grasp([0.5, 0, 0.04], up, close, 0.06, 0.1, inset_m=0.01,
                                       compression_m=0.008)
    assert np.allclose(pose[:3, 0], close) and np.allclose(pose[:3, 2], -up)
    assert np.allclose(pose[:3, 3], [0.5, 0, 0.03])
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1)
    assert np.isclose(grip, 1 - 0.052 / 0.1)
    with pytest.raises(ValueError, match="does not fit"):
        skills.top_down_grasp([0, 0, 0], up, close, 0.095, 0.1)


def test_touches_border(skills):
    mask = np.zeros((20, 30), bool)
    mask[5:10, 5:10] = True
    assert not skills.touches_border(mask)
    mask[0, 5] = True
    assert skills.touches_border(mask)
    assert not skills.touches_border(np.zeros((4, 4), bool))


def _sam3_robot(masks_by_prompt):
    calls = []

    def sam3(image, prompt, threshold=0.5):
        calls.append(prompt)
        return SimpleNamespace(masks=masks_by_prompt.get(prompt, []))

    return SimpleNamespace(tools=SimpleNamespace(sam3=sam3)), calls


def test_segment_one_tries_prompts_in_order_and_filters_by_colour(skills):
    image = np.zeros((40, 40, 3), np.uint8)
    image[:20] = (240, 140, 20)     # orange top half
    image[20:] = (40, 160, 200)     # blue bottom half
    orange, blue, tiny = (np.zeros((40, 40), bool) for _ in range(3))
    orange[2:15, 2:15] = True
    blue[25:38, 2:15] = True
    tiny[0, 0] = True
    robot, calls = _sam3_robot({"sponge": [], "foam": [orange, blue, tiny]})
    mask = skills.segment_one(robot, image, ["sponge", "foam"],
                              hsv_range=((3, 80, 50), (35, 255, 255)))
    assert calls == ["sponge", "foam"] and np.array_equal(mask, orange)
    with pytest.raises(ValueError, match="exactly one confidently segmented foam, found 2"):
        skills.segment_one(robot, image, "foam")


def test_mask_points_back_projects_into_the_base_frame(skills):
    K = np.array([[500.0, 0, 32], [0, 500.0, 24], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [0.1, 0.2, 0.3]
    calibration = {"K": K, "T_base_camera": T}
    depth = np.full((48, 64), 2.0)
    valid = np.ones((48, 64), bool)
    mask = np.zeros((48, 64), bool)
    mask[24, 32] = True              # the principal point: straight ahead
    mask[20:30, 40:50] = True
    points = skills.mask_points(calibration, depth, valid, mask, min_points=1)
    assert np.allclose(points[np.argmin(np.linalg.norm(points[:, :2] - [0.1, 0.2], axis=1))],
                       [0.1, 0.2, 2.3])
    valid[20:30, 40:50] = False
    with pytest.raises(ValueError, match="insufficient valid stereo depth on the object"):
        skills.mask_points(calibration, depth, valid, mask, min_points=1)


class _Plan:
    def __init__(self, start, goal, n=5):
        self.waypoints = [np.asarray(start, float), np.asarray(goal, float)]
        self._n = n

    def sample(self, dt):
        return [self.waypoints[0] + (self.waypoints[1] - self.waypoints[0]) * (i + 1) / self._n
                for i in range(self._n)]


def test_plan_pick_takes_the_reachable_turn_needing_least_joint_change(skills):
    here = np.zeros(7)
    solutions = {False: np.full(7, 1.0), True: np.full(7, 0.2)}   # the turned grasp is nearer

    def ik(side, pose, tool=None, **kwargs):
        flipped = pose[0, 0] < 0
        return SimpleNamespace(q=solutions[flipped])

    failing = {"joint": set()}

    def joint_path(side, goal, **kwargs):
        if tuple(np.round(goal, 3)) in failing["joint"]:
            raise RuntimeError("blocked")
        return _Plan(here, goal)

    def cartesian_path(side, pose, start, tool=None, **kwargs):
        return _Plan(start, start + 0.01)

    robot = SimpleNamespace(q=lambda side: here, kinematics=SimpleNamespace(ik=ik),
                            planning=SimpleNamespace(joint_path=joint_path,
                                                     cartesian_path=cartesian_path))
    grasp = np.eye(4)
    chosen, approach, descent, lift = skills.plan_pick(robot, "right", grasp, [0, 0, 1], np.eye(4))
    assert chosen[0, 0] < 0 and np.allclose(approach.waypoints[-1], 0.2)
    failing["joint"].add(tuple(np.full(7, 0.2)))   # the near one is blocked: fall back
    chosen, approach, _, _ = skills.plan_pick(robot, "right", grasp, [0, 0, 1], np.eye(4))
    assert chosen[0, 0] > 0 and np.allclose(approach.waypoints[-1], 1.0)
    failing["joint"].add(tuple(np.full(7, 1.0)))
    with pytest.raises(ValueError, match="no reachable grasp: blocked; blocked"):
        skills.plan_pick(robot, "right", grasp, [0, 0, 1], np.eye(4))


def test_motion_generators_hold_follow_and_ramp(skills):
    rows = []
    robot = SimpleNamespace(sides=("right",), dt=0.01, q=lambda side: np.zeros(7),
                            steps=lambda s: max(1, int(round(s / 0.01))),
                            action=lambda q, gripper=0.0: (q["right"].copy(), gripper))
    rows = list(skills.hold(robot, "right", np.ones(7), 0.3, seconds=0.05))
    assert len(rows) == 5 and all(g == 0.3 for _, g in rows)
    rows = list(skills.follow(robot, "right", _Plan(np.zeros(7), np.ones(7)), 0.5))
    assert np.allclose(rows[-1][0], 1.0) and len(rows) == 5
    rows = list(skills.ramp_gripper(robot, "right", np.ones(7), 0.0, 0.8, seconds=0.04))
    assert [round(g, 3) for _, g in rows] == [0.2, 0.4, 0.6, 0.8]


def test_motion_generators_keep_other_arms_where_they_are(skills):
    seen = []
    robot = SimpleNamespace(sides=("left", "right"), dt=0.01,
                            q=lambda side: np.full(7, 5.0 if side == "left" else 0.0),
                            steps=lambda s: 2,
                            action=lambda q, gripper=0.0: seen.append(q) or q)
    list(skills.hold(robot, "right", np.ones(7)))
    assert np.allclose(seen[0]["left"], 5.0) and np.allclose(seen[0]["right"], 1.0)


# -- a pick built from skills alone ------------------------------------------------

PICK = '''
def run(robot):
    p = robot.parameters
    side = p["side"]
    table = skills.rigid_transform(p["table"]["pose"], "table pose")
    tool = skills.rigid_transform(p["T_flange_tcp"], "T_flange_tcp")
    up = table[:3, 2]
    left, right = skills.stereo_pair(robot, p)
    mask = skills.segment_one(robot, left, "green block")
    if skills.touches_border(mask):
        raise ValueError("the block is cut off by the image")
    depth_m, valid = skills.stereo_depth(robot, p, left, right, fast=True)
    points = skills.mask_points(p, depth_m, valid, mask, erode_px=1, what="green block")
    center, normal, close, half = skills.top_face(points, up, table[:3, 0])
    grasp, grip = skills.top_down_grasp(center, normal, close, 2 * half[0],
                                        p["gripper_max_open_m"])
    motion = {"obstacles": [], "check_collisions": False,
              "max_velocity": 0.4, "max_acceleration": 0.8}
    slow = {**motion, "max_velocity": 0.2, "max_acceleration": 0.4, "timeout_s": 30.0}
    grasp, approach, descent, lift = skills.plan_pick(
        robot, side, grasp, up, tool, motion=motion, descent_motion=slow, lift_motion=slow)
    robot.results["width_m"] = float(2 * half[0])
    yield from skills.follow(robot, side, approach)
    yield from skills.follow(robot, side, descent)
    yield from skills.ramp_gripper(robot, side, descent.waypoints[-1], 0.0, grip, 1.0)
    yield from skills.hold(robot, side, descent.waypoints[-1], grip, 0.5)
    yield from skills.follow(robot, side, lift, grip)
    yield from skills.hold(robot, side, lift.waypoints[-1], grip, 0.5)
'''


def test_a_pick_written_only_with_skills_lifts_the_block():
    from dual_flexiv_control.layout import DFCStateActionLayout
    from dual_flexiv_control.session import compose_config

    cfg = compose_config(["rig=right_wrist"])
    layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])
    world = World(FOUR)
    green = next(block for block in world.blocks if block["color"] == "green")
    height = world.height(green)
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, RATE_HZ, tools=world.tools)
    robot.parameters = dict(CALIBRATION)
    policy = CodePolicy(compile_program(PICK, "pick.py"), robot, chunk_steps=1, name="pick")
    tool = np.array(CALIBRATION["T_flange_tcp"], float)
    q = np.array(WATCH_Q, float)
    world.arm = robot.kinematics.fk("right", q, tool=tool)
    for _ in range(20000):
        left, right = world.images()
        row = policy.infer({"observation.state": q.astype(np.float32),
                            "observation.images.static_left": left,
                            "observation.images.static_right": right})[0]
        if policy.finished:
            break
        command = layout.split(row)["right"]
        target = next(np.asarray(v, float) for k, v in command.items() if k != "gripper")
        assert np.max(np.abs(target - q)) <= 1.5 / RATE_HZ
        q = target
        world.step(robot.kinematics.fk("right", q, tool=tool), float(command["gripper"]))
    assert policy.finished
    assert world.held is not None and world.held[0] is green
    assert world.height(green) - height > 0.10
    assert abs(robot.results["width_m"] - green["size"][1]) < 0.006


def test_the_skill_library_is_its_own_repository_outside_the_package(monkeypatch):
    package = Path(code.__file__).resolve().parents[1]
    assert package not in code.SKILLS_DIR.resolve().parents
    assert not Path(code.PROGRAMS_DIR).with_name("skill_library").exists()
    assert {p.name for p in code.SKILLS_DIR.glob("*.py")} >= {
        "geometry.py", "grasp.py", "motion.py", "perception.py"}
    monkeypatch.setattr(code, "SKILLS_DIR", Path("/nonexistent/skills"))
    with pytest.raises(CodePolicyError, match="DFC_SKILLS_DIR"):
        load_skill_library()


def test_a_skill_using_a_builtin_skills_do_not_have_is_refused_at_load():
    """getattr is not among the restricted builtins: found when the file loads, not as a
    NameError mid-run (jenga_reset at 710aa50 stopped every run at its first look)."""
    from dual_flexiv_control.policy.code import CodePolicyError, SkillLibrary

    library = SkillLibrary(load=False)
    bad = 'def probe(robot):\n    """Look."""\n    return getattr(robot, "planning", None)\n'
    with pytest.raises(CodePolicyError, match="uses getattr"):
        library.add_source(bad, "bad.py")
    own = 'def probe(robot, open=None):\n    """Own name."""\n    return [len(x) for x in open]\n'
    assert library.add_source(own, "own.py") == ["probe"]


def test_the_skill_library_uses_only_the_builtins_skills_have():
    from dual_flexiv_control.policy.code import SKILLS_DIR, _unavailable_builtins

    if not SKILLS_DIR.is_dir():
        pytest.skip("no skills checkout")
    for path in sorted(SKILLS_DIR.glob("*.py")):
        assert _unavailable_builtins(path.read_text(), str(path)) == [], path.name
