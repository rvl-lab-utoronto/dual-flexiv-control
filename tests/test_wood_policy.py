"""Decisions and feedback boundaries. Physics, optics and arm planning have separate tests."""

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.policy.code import load_skill_library
from dual_flexiv_control.policy.decisions import Agent

SIZE = [0.15, 0.05, 0.03]
CAL = {"block_size_m": SIZE}
CENTER = np.array([-0.011, 0.529, 0.0])


@pytest.fixture
def bank():
    return load_skill_library()


def scene(bank, n=7, out=0, slot=1):
    slots = {}
    for k in range(1, n + 2):
        for s in (0, -1, 1):
            slots[k, s] = (dict(bank.wood_target(CENTER, 0, k, s, SIZE), clear=k == n)
                           if k <= n else None)
    if out:
        slots[4, slot].update(overhang_m=out)
        slots[4, slot]["center"][0] += out
    x, y = np.meshgrid(np.arange(-0.35, 0.4, 0.005), np.arange(0.24, 0.8, 0.005))
    table = np.column_stack((x.ravel(), y.ravel(), x.ravel() * 0))
    return dict(slots=slots, layers=n, center=CENTER.copy(), yaw=0, top_height_m=n*SIZE[2],
                points=table, table_points=table, blocks=[])


def loose(x=0.22, y=0.36, face="flat"):
    return dict(center=np.array([x, y, 0.015]), yaw=0.0, face=face, clear=True)


def robot(bank, views, transfer=True):
    robot = SimpleNamespace(agent=Agent(), results={}, sides=["left", "right"], chunk_steps=1,
                            hold=lambda *a, **kw: iter(["rest"]), stream_age=lambda s: 0.02,
                            base_pose=lambda s: np.eye(4), camera=lambda s: np.zeros((1, 1, 3)))
    views = iter(views)
    bank.wood_observe = lambda *a: next(views)
    bank.wood_frame = lambda *a: np.eye(4)

    def push(robot, calibration, source, travel, report):
        yield "push"
        return travel

    def carry(robot, calibration, source, target, points, report):
        yield "transfer"
        report["retry_safe"] = True
        return transfer

    bank.wood_push = push
    bank.wood_transfer = carry
    return robot


def test_only_two_launches_and_both_use_bimanual_calibration(bank):
    from dfc_skill_server.catalog import Catalog
    catalog = Catalog.build(bank)
    assert not catalog.problems
    assert sorted(catalog.entries) == ["jenga_reset", "wooden_jenga_handoff"]
    for entry in catalog.entries.values():
        assert entry.sides == ["left", "right"]
        assert entry.parameters_file == "wooden_jenga_right"
        assert entry.rollout_group == "wooden_jenga"


def test_continuous_play_reobserves_before_motion_after_handoff(bank):
    r = robot(bank, [scene(bank), scene(bank, 6)])
    r.continuous = True
    r.handoff = lambda reason: iter(["checkpoint"])
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest", "checkpoint", "rest"]
    assert r.results["jenga"]["status"] == "scene_changed"


def test_continuous_reset_reobserves_after_verified_release(bank):
    initial = scene(bank, 0)
    initial["blocks"] = [loose()]
    placed = scene(bank, 1)
    placed["slots"][1, -1] = placed["slots"][1, 1] = None
    r = robot(bank, [initial, placed, scene(bank, 1)])
    r.continuous = True
    r.handoff = lambda reason: iter(["checkpoint"])
    assert list(bank.jenga_reset(r, CAL, layers=1)) == [
        "rest", "transfer", "rest", "checkpoint", "rest"]
    assert r.results["jenga_reset"]["status"] == "built"


def test_complete_turn_with_fitted_contact_physics(bank):
    pytest.importorskip("mujoco")
    from dual_flexiv_control.real2sim import pipeline, play_design
    if not play_design.DEFAULT.is_dir():
        pytest.skip("requires the frozen local real2sim snapshot")
    initial = scene(bank)
    plan = bank.wood_play_plan(initial, SIZE)
    fit = play_design.assess(play_design.DEFAULT, 7, plan["layer"], plan["slot"], plan["travel_m"])
    assert fit["passed"]
    measured = fit["out_mm"] / 1000
    # The transfer is a synthetic success, independently subject to final observation.
    final = scene(bank, 8)
    final["slots"][4, 1] = None
    final["slots"][8, -1] = final["slots"][8, 1] = None
    r = robot(bank, [initial, scene(bank, out=measured), final])
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest", "push", "rest", "transfer", "rest"]
    log = r.results["jenga"]
    assert log["status"] == "placed" and log["top"]["felt"] is False
    assert pipeline.observation(log) == {"slot": 1, "layer": 4, "out_mm": fit["out_mm"]}


@pytest.mark.parametrize("out", [0, 0.02322, 0.02441, 0.041])
def test_never_grasp_from_commanded_stroke(bank, out):
    r = robot(bank, [scene(bank), scene(bank, out=out)])
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest", "push", "rest"]
    assert r.results["jenga"]["status"] == "push_unverified"


def test_push_requires_clear_approach(bank):
    blocked = scene(bank)
    obstruction = blocked["slots"][4, 1]["center"] - [0.16, 0, 0.05]
    blocked["points"] = np.vstack([blocked["points"], np.tile(obstruction, (10, 1))])
    assert bank.wood_play_plan(blocked, SIZE)["status"] == "approach_obstructed"


def test_motion_and_sensing_interlocks(bank):
    changed = scene(bank, out=0.028)
    changed["center"][1] += 0.008
    r = robot(bank, [scene(bank), changed])
    assert list(bank.wooden_jenga_handoff(r, CAL))[-1] == "rest"
    assert r.results["jenga"]["status"] == "tower_moved"
    r = robot(bank, [])
    r.stream_age = lambda s: 1.2
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest"]
    assert r.results["jenga"]["status"] == "invalid_observation"


def test_native_server_without_agent_api_and_wider_pitch(bank):
    start = dict(scene(bank), gap_m=0.002)
    assert bank.wood_play_plan(start, SIZE)["travel_m"] == pytest.approx(.030)
    short = dict(scene(bank, out=.0265), gap_m=.002)
    assert bank.wood_play_plan(short, SIZE)["status"] == "outside_grip_band"
    r = robot(bank, [start, short])
    del r.agent
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest", "push", "rest"]
    assert r.results["jenga"]["status"] == "push_unverified"


def test_agent_decision_expires_if_scene_changes(bank):
    r = robot(bank, [scene(bank), scene(bank, 6)])
    r.agent = Agent("assisted")
    g = bank.wooden_jenga_handoff(r, CAL)
    assert next(g) == "rest"
    assert next(g).default == "abort"
    assert g.send("proceed") == "rest"
    assert list(g) == []
    assert r.results["jenga"]["status"] == "scene_changed"


def test_resume_measured_take_and_refuse_unverified_placement(bank):
    r = robot(bank, [scene(bank, out=0.027), scene(bank)])
    assert list(bank.wooden_jenga_handoff(r, CAL)) == ["rest", "transfer", "rest"]
    assert r.results["jenga"]["status"] == "placement_unverified"


def test_missing_neighbor_cannot_certify_a_placement(bank):
    final = scene(bank, 8)
    final["slots"][4, 1] = None
    final["slots"][8, -1] = final["slots"][8, 1] = None
    del final["slots"][3, -1]
    r = robot(bank, [scene(bank, out=0.027), final])
    list(bank.wooden_jenga_handoff(r, CAL))
    assert r.results["jenga"]["status"] == "placement_unverified"


def test_reset_build_with_occlusion_and_exact_budget(bank):
    views = []
    for count in range(22):
        k, done = divmod(count, 3)
        view = scene(bank, k + bool(done))
        if done:
            for s in (0, -1, 1)[done:]:
                view["slots"][k + 1, s] = None
        if k > 1:
            del view["slots"][1, 0]
        view["blocks"] = [loose()] if count < 21 else []
        views.append(view)
    r = robot(bank, views)
    assert list(bank.jenga_reset(r, CAL, max_actions=21)) == ["rest", "transfer"] * 21 + ["rest"]
    log = r.results["jenga_reset"]
    assert log["status"] == "built" and log["confirmed"] == 21
    assert all(a["verified"] for a in log["actions"])


def test_known_hole_and_unknown_support_require_different_responses(bank):
    played = scene(bank)
    played["slots"][4, 1] = None
    plan = bank.wood_reset_plan(played, SIZE, 7)
    assert plan["status"] == "unstack" and plan["source"]["layer"] == 7
    del played["slots"][4, 1]
    assert bank.wood_reset_plan(played, SIZE, 7)["status"] == "unknown_support"
    assert bank.wood_play_plan(played, SIZE)["status"] == "incomplete_layer"


def test_reset_distinguishes_missing_blocks_from_rejected_measurements(bank):
    view = scene(bank, 0)
    assert bank.wood_reset_plan(view, SIZE, 7)["status"] == "short_of_blocks"
    view["mask_count"] = 20
    r = robot(bank, [view])
    assert list(bank.jenga_reset(r, CAL)) == ["rest"]
    log = r.results["jenga_reset"]
    assert log["status"] == "no_block_fit" and log["masks"] == 20 and not log["actions"]


def test_reset_handles_obstructions_only_with_visible_staging(bank):
    view = scene(bank, 0)
    view["blocks"] = [loose(0, 0.52)]
    assert bank.wood_reset_plan(view, SIZE, 7)["status"] == "clear_site"
    view["blocks"] = [loose(face="side")]
    assert bank.wood_reset_plan(view, SIZE, 7)["status"] == "turn"
    view["table_points"] = view["table_points"][:0]
    assert bank.wood_reset_plan(view, SIZE, 7)["status"] == "no_clear_table"
    view["blocks"] = [loose(face="end")]
    assert bank.wood_reset_plan(view, SIZE, 7)["status"] == "no_accessible_block"


@pytest.mark.parametrize("success,stop", [(True, "release_unverified"), (False, "no_accessible_block")])
def test_reset_wont_repeat_a_failed_transfer(bank, success, stop):
    view = scene(bank, 0)
    view["blocks"] = [loose()]
    r = robot(bank, [view, view], transfer=success)
    assert list(bank.jenga_reset(r, CAL)) == ["rest", "transfer", "rest"]
    assert r.results["jenga_reset"]["status"] == stop
