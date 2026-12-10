"""Wooden Jenga (programs/wooden_jenga.py): feel every block, take the loosest.

The simulated tower, arm, planner and force reading are those of
test_jenga_round. Here blocks differ in how much force they take to slide.
"""

from __future__ import annotations

import numpy as np
import pytest

import test_jenga_round as jr
from dual_flexiv_control.policy.code import PROGRAMS_DIR
from dual_flexiv_control.policy.code import load_skill_library
from dual_flexiv_control.policy_streams import PolicyStreamError
from test_jenga_round import FIRST, SECOND, THIRD, HOME_Q, Tower, layout, no_mount  # noqa: F401
from test_jenga_stack_policy import CALIBRATION

SOURCE = (PROGRAMS_DIR / "wooden_jenga.py").read_text()
REACHABLE = (FIRST, SECOND, THIRD)


def key(entry):
    return (entry["layer"], entry["slot"])


def felt(report):
    return [entry for entry in report["tests"] if "skipped" not in entry]


def tower(frictions=None, **kwargs):
    world = Tower(**kwargs)
    for block, friction in (frictions or {}).items():
        world.block(*block)["friction"] = friction
    return world


class Streams:
    """The two depth streams, as the simulated cameras would deliver them."""

    keys = ("static_depth", "wrist_depth")

    def __init__(self, world, age_s=0.05):
        self.world, self.age = world, age_s
        self.wrist_reads = 0

    def age_s(self, name):
        return self.age

    def read(self, name, max_age_s=1.0):
        if self.age > max_age_s:
            raise PolicyStreamError(f"stream {name!r} is stale")
        if name == "static_depth":
            left, _ = self.world.images()
            return self.world.stereo(left, left, focal_length_px=CALIBRATION["K"][0][0],
                                     baseline_m=CALIBRATION["baseline_m"]).depth_m
        # From in front of a block its end fills the middle of the wrist view and
        # recedes as the block goes in.
        self.wrist_reads += 1
        frame = np.full((48, 64), 0.25, dtype=np.float32)
        frame[16:32, 24:40] += sum(self.world.moved(block) for block in self.world.blocks)
        return frame


def play(layout, world, *, streams=None, **kwargs):  # noqa: F811
    make = jr.make_robot

    def make_robot(layout, world):
        robot = make(layout, world)
        robot._policy_streams = streams
        return robot

    jr.make_robot = make_robot
    try:
        return jr.rollout(layout, world, source=SOURCE, max_rows=120000, **kwargs)
    finally:
        jr.make_robot = make


def test_every_reachable_block_is_felt_before_the_loosest_is_taken(layout):  # noqa: F811
    world = tower({FIRST: 0.9, SECOND: 0.3, THIRD: 0.6})
    moved_at_first_grip = {}
    original = world.step

    def step(tcp, grip):
        original(tcp, grip)
        if world.held is not None and not moved_at_first_grip:
            moved_at_first_grip.update({b: world.moved(world.block(*b)) for b in REACHABLE})

    world.step = step
    report, rows, error, q = play(layout, world)
    assert error is None, error
    assert report["status"] == "removed" and key(report["block"]) == SECOND
    assert [key(entry) for entry in felt(report)] == list(REACHABLE)
    assert [key(entry) for entry in report["ranking"]] == [SECOND, THIRD, FIRST]
    for entry, friction in zip(felt(report), (0.9, 0.3, 0.6)):
        assert entry["contact"] and not entry["tight"]
        assert entry["slide_force_n"] == pytest.approx(friction, abs=0.05)
        assert entry["pushed_m"] == pytest.approx(0.005, abs=0.001)
        assert abs(entry["contact_offset_m"]) < 0.003
        assert entry["after_test"]["tower_ok"]
    # Nothing was gripped until all three had been tested.
    assert moved_at_first_grip[FIRST] == pytest.approx(0.005, abs=0.001)
    assert moved_at_first_grip[THIRD] == pytest.approx(0.005, abs=0.001)
    assert moved_at_first_grip[SECOND] == pytest.approx(0.03, abs=0.003)
    taken = felt(report)[1]
    assert taken["push"]["pushed_m"] == pytest.approx(0.025, abs=0.003)
    assert taken["after_push"]["block_in_place"] is False
    assert taken["pull"]["pulled_out"] and taken["after_pull"]["tower_ok"]
    # The other two stay where their test left them; the rest never moved.
    for block in world.blocks:
        where = (block["layer"], block["slot"])
        if where in (FIRST, THIRD):
            assert world.moved(block) == pytest.approx(0.005, abs=0.001)
        elif where != SECOND:
            assert world.moved(block) < 1e-6
    assert world.collided is None and not world.toppled and world.held is None
    assert world.peak_force < 1.2
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_tight_blocks_are_never_candidates_for_removal(layout):  # noqa: F811
    world = tower({THIRD: 0.5}, tight={FIRST, SECOND})
    report, rows, error, q = play(layout, world)
    assert error is None, error
    assert report["status"] == "removed" and key(report["block"]) == THIRD
    assert [key(entry) for entry in report["ranking"]] == [THIRD]
    for entry in felt(report)[:2]:
        assert entry["tight"] and entry["slide_force_n"] is None and entry["pushed_m"] == 0.0
        assert "pull" not in entry and "push" not in entry
    # The test stopped close to the limit: far from moving the tower.
    assert world.peak_force < 3.0 and not world.toppled and world.collided is None


def test_with_no_loose_block_nothing_is_taken(layout):  # noqa: F811
    world = tower(tight={(layer, slot) for layer in (3, 5) for slot in (-1, 0, 1)})
    report, rows, error, q = play(layout, world)
    assert error is None, error
    assert report["status"] == "no_loose_block" and report["ranking"] == []
    assert all(world.moved(block) < 1e-6 for block in world.blocks)
    assert not world.toppled and np.allclose(q, HOME_Q, atol=1e-6)


def test_depth_streams_measure_the_tower_and_watch_each_push(layout):  # noqa: F811
    world = tower({FIRST: 0.9, SECOND: 0.3, THIRD: 0.6})
    streams = Streams(world)
    world.tools._tools.pop("foundationstereo_fast")  # the streams are the only depth
    report, rows, error, q = play(layout, world, streams=streams)
    assert error is None, error
    assert report["depth_streams"] == ["static_depth", "wrist_depth"]
    assert report["status"] == "removed" and key(report["block"]) == SECOND
    for entry in felt(report):
        assert entry["seen"]["moved_m"] == pytest.approx(0.005, abs=0.001)
        assert entry["seen"]["area_px"] == 256 and entry["seen"]["elsewhere_px"] == 0
    assert felt(report)[1]["push"]["seen"]["moved_m"] == pytest.approx(0.025, abs=0.003)
    assert streams.wrist_reads == 2 * (3 + 1)  # before and after each test and the push


def test_a_stale_static_depth_frame_stops_the_round_before_it_moves(layout):  # noqa: F811
    world = tower()
    report, rows, error, q = play(layout, world, streams=Streams(world, age_s=2.0))
    assert "stale" in error and report["status"] == "looking"
    assert all(world.moved(block) < 1e-6 for block in world.blocks)


def test_a_missing_wrist_frame_does_not_stop_the_round(layout):  # noqa: F811
    world = tower({SECOND: 0.3})
    streams = Streams(world)
    streams.age_s = lambda name: None if name == "wrist_depth" else 0.05
    report, rows, error, q = play(layout, world, streams=streams)
    assert error is None, error
    assert report["status"] == "removed"
    assert all(entry["seen"] is None for entry in felt(report))


def test_a_tower_seen_to_move_during_the_tests_stops_the_round(layout):  # noqa: F811
    world = tower()
    original = world.step

    def step(tcp, grip):
        original(tcp, grip)
        if world.moved(world.block(*FIRST)) > 0.004 and not world.__dict__.get("shoved"):
            world.shoved = True  # the first touch drags the whole tower 2 cm
            for block in world.blocks:
                block["pose"] = block["pose"].copy()
                block["pose"][:3, 3] += world.basis @ jr.AWAY * 0.02
            world._ids = None

    world.step = step
    report, rows, error, q = play(layout, world)
    assert "the tower moved" in error and "after_test" in error
    assert report["status"] == "testing" and len(felt(report)) >= 1
    assert "pull" not in felt(report)[0]


def test_an_offline_check_ends_after_the_first_long_push(layout):  # noqa: F811
    world = tower()
    report, rows, error, q = play(layout, world, frozen=True)
    assert error is None, error
    assert report["status"] == "push_not_seen"
    assert all(not entry["contact"] for entry in felt(report))
    assert "pull" not in felt(report)[0]
    assert np.allclose(q, HOME_Q, atol=1e-6)


def test_without_a_force_reading_nothing_moves(layout):  # noqa: F811
    report, rows, error, q = play(layout, tower(), wrench=False)
    assert "no wrench reading" in error and rows == 0


def test_ranking_prefers_felt_blocks_that_slide_easily():
    skills = load_skill_library()
    tests = [
        {"tight": False, "contact": True, "slide_force_n": 0.8},
        {"tight": True, "contact": True, "slide_force_n": None},
        {"tight": False, "contact": False, "slide_force_n": 0.02},
        {"tight": False, "contact": True, "slide_force_n": 0.3},
        {"tight": False, "contact": True, "slide_force_n": 0.3},
    ]
    assert skills.jenga_rank(tests) == [3, 4, 0, 2]


@pytest.mark.parametrize("frozen,tight,expected", [
    (False, False, "pushed"), (True, False, "push_not_seen"),
    (False, True, "no_loose_block"),
])
def test_poke_only_ranks_and_retreats_without_grasping(layout, frozen, tight, expected):
    world = tower({SECOND: 0.3}, tight={(layer, slot) for layer in (3, 5)
                                     for slot in (-1, 0, 1)} if tight else ())
    original = world.step

    def step(tcp, grip):
        original(tcp, grip)
        assert world.held is None, "poke-only must never grasp a block"

    world.step = step
    report, rows, error, q = play(layout, world, options={"poke_only": True}, frozen=frozen)
    assert error is None, error
    assert report["status"] == expected
    assert report["poke_only"] is True
    assert all("set_down_plan" not in e and "pull" not in e for e in report["tests"])
    if expected == "pushed":
        assert key(report["block"]) == SECOND
        assert world.moved(world.block(*SECOND)) == pytest.approx(0.03, abs=0.003)
        assert felt(report)[0]["after_test"]["tower_ok"]
    assert np.allclose(q, HOME_Q, atol=1e-6)
    assert world.collided is None and not world.toppled


def test_poke_only_does_not_plan_the_far_side_grasp(layout, monkeypatch):
    skills = load_skill_library()
    world = tower()
    robot = jr.make_robot(layout, world)
    robot._observe({"observation.state": HOME_Q})
    measured = jr.look(skills, layout, world)
    namespace = skills.jenga_plan.__globals__
    original = namespace["_go"]
    calls = []

    def approach_only(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("far-side grasp unavailable")
        return original(*args, **kwargs)

    monkeypatch.setitem(namespace, "_go", approach_only)
    options = dict(motion=skills.jenga_motion(jr.PARAMETERS, gripper=True),
                   slow_motion=skills.jenga_motion(jr.PARAMETERS, 0.15, 0.4))
    args = (robot, "right", measured, dict(zip(("layer", "slot"), FIRST)),
            np.asarray(CALIBRATION["T_flange_tcp"]), CALIBRATION["gripper_max_open_m"])
    plan = skills.jenga_plan(*args, poke_only=True, **options)
    assert "grip" not in plan and len(calls) == 1
    calls.clear()
    with pytest.raises(ValueError, match="far end cannot be gripped"):
        skills.jenga_plan(*args, **options)


@pytest.mark.parametrize("sign", [1, -1])
def test_right_arm_view_selects_nearest_lateral_face_and_alternate_layers(sign):
    skills = load_skill_library()
    measured = dict(center=np.array([0.5, sign * 0.2, 0.0]), up=np.array([0., 0., 1.]),
                    away=np.array([1., 0., 0.]), across=np.array([0., 1., 0.]),
                    block_size_m=[0.15, 0.05, 0.03], layers=6, top_height_m=0.18,
                    end_on=[True, False] * 3, slots=[[True] * 3 for _ in range(6)])
    camera = np.eye(4)
    camera[:3, :3] = np.array([[sign, 0, 0], [0, 0, sign], [0, -1, 0]])
    camera[:3, 3] = [0.5, -sign * 0.8, 0.09]
    calibration = dict(side="right", T_base_camera=camera,
                       K=[[500, 0, 100], [0, 500, 100], [0, 0, 1]])
    depth = np.full((200, 200), 0.925)
    valid = np.ones_like(depth, dtype=bool)
    result = skills.jenga_right_arm_view(measured, calibration, depth, valid)
    assert np.allclose(result["away"], [0, sign, 0])
    assert result["end_on"] == [False, True] * 3
    assert result["approach_face_visible"]
    assert {e["layer"] for e in skills.jenga_candidates(result)} == {2, 4}
    assert all(result["slots"][i] == [True] * 3 for i in (1, 3, 5))
    # Align a real-width wrist depth patch displaced laterally by 14 mm.
    v, u = np.indices(depth.shape)
    offset = 0.014
    side_face = (np.abs((u - 100) * 0.925 / 500 - offset) <= 0.075) & (np.abs(v - 100) < 50)
    measured.update(center_xy=np.zeros(2), basis=np.eye(3)[:, :2])
    wrist = skills.jenga_right_arm_view(measured, calibration, depth, side_face, align_wrist=True)
    assert wrist["center"][0] == pytest.approx(0.5 + sign * offset, abs=0.004)
    assert wrist["slots"][3] == [True] * 3
    with pytest.raises(ValueError, match="two full-length sides"):
        skills.jenga_right_arm_view(measured, calibration, depth, side_face & (u < 100), align_wrist=True)
    # Occlusion and missing depth cannot turn unknown support blocks into candidates.
    for blocked, mask in ((depth - 0.1, valid), (depth, valid & False)):
        hidden = skills.jenga_right_arm_view(measured, calibration, blocked, mask)
        assert skills.jenga_candidates(hidden) == []
        assert hidden["slots"][3] == [None] * 3
    after = skills.jenga_right_arm_view(measured, calibration, depth + 0.03, valid)
    assert after["slots"][3] == [False] * 3
    assert skills.jenga_compare(result, after, 4, 0)["block_in_place"] is False
    # The rig on 2026-12-09: the face 12 mm nearer than modelled, one end pushed 22 mm
    # in. The slot test still calls it present; the faces above and below say it is in.
    v, u = np.indices(depth.shape)
    rays = np.stack([(u - 100) / 500, (v - 100) / 500, np.ones(depth.shape)], axis=-1)
    near = np.full(depth.shape, 0.925 - 0.012)
    points = (rays * near[..., None]) @ camera[:3, :3].T + camera[:3, 3]
    local = points - measured["center"]
    middle = (np.abs(local @ result["across"]) < 0.025) & (np.abs(local[..., 2] - 3.5 * 0.03) < 0.015)
    pushed = near + 0.022 * middle
    seen = skills.jenga_right_arm_view(measured, calibration, pushed, valid)
    assert seen["slots"][3][1] is True                        # what fooled the round
    compared = skills.jenga_compare(result, seen, 4, 0)
    assert compared["block_in_place"] is True and compared["recess_m"] == pytest.approx(0.022, abs=0.002)
    assert skills.jenga_compare(result, seen, 4, 1)["recess_m"] == pytest.approx(0.0, abs=0.002)
    assert np.allclose([d for d in seen["face_depth_m"][2] if d is not None], -0.012, atol=0.002)
    # Seeing the opposite face does not count as seeing the approach face.
    camera[:3, 3] = [0.5, sign * 0.8, 0.09]
    hidden = skills.jenga_right_arm_view(measured, calibration, depth, valid)
    assert not hidden["approach_face_visible"]
    assert skills.jenga_candidates(hidden) == []


def test_right_variant_config_and_forced_poke_mode():
    from dual_flexiv_control.policy.code import compile_program
    from dual_flexiv_control.session import compose_config
    cfg = compose_config(["rig=right_wrist", "task=wooden_jenga_right", "policy=wooden_jenga_right"])
    assert cfg.policy.name == "wooden_jenga_right"
    assert set(cfg.policy.streams) == {"static_depth", "wrist_depth"}
    run = compile_program((PROGRAMS_DIR / "wooden_jenga_right.py").read_text())
    from types import SimpleNamespace
    calls = []
    skills = run.__globals__["skills"]

    def round_stub(*args, **kwargs):
        calls.append(kwargs)
        yield None

    skills.jenga_best_round = round_stub
    boxes = [{"pose": np.eye(4).tolist(), "size": [0.05] * 3}]
    robot = SimpleNamespace(parameters={**jr.PARAMETERS, "tool_boxes": boxes, "jenga": {"poke_only": False}},
                            sides=("right",), streams={}, results={})
    list(run(robot))
    assert calls[0]["poke_only"] is True
    assert calls[0]["allowed_rows"] == [1, 3, 5]
    assert calls[0]["slow_motion"]["tool_boxes"] == boxes
    assert calls[0]["slow_motion"]["check_collisions"]
