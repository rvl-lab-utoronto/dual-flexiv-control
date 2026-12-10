"""The daemon side of a skill-server run: the ``launch`` field and the checked skill.

The full run (control-service gateway against a real skill server) is covered in
``clients/dfc_skill_server/tests``; here only what the daemon does with a start
command and with the server's ``resolved`` answer.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dual_flexiv_control.session import SessionDaemon
from dual_flexiv_control.dashboard.tasks import discover_policies
from dual_flexiv_control.session import _apply_skill
from dual_flexiv_control.session import compose_config


def _start(**extra):
    return {"cmd": "start", "phase": "eval", "task": "default", **extra}


@pytest.mark.parametrize("launch", [
    {"skill": "wooden_jenga_sweep", "arguments": {}},
    {"skill": "wave", "arguments": {"amplitude": 0.02, "fast": True, "mode": "a", "n": 3}},
    {"skill": "wave"},
])
def test_a_well_formed_launch_passes(launch):
    assert SessionDaemon._validate_start(_start(launch=launch)) is None


@pytest.mark.parametrize("launch", [
    "wave", {"skill": ""}, {"skill": "rm -rf"}, {"skill": "wave", "arguments": []},
    {"skill": "wave", "arguments": {"x": [1, 2]}}, {"skill": "wave", "arguments": {"x": None}},
])
def test_a_malformed_launch_is_refused(launch):
    assert "launch" in SessionDaemon._validate_start(_start(launch=launch))


RESOLVED = {
    "skill": "wooden_jenga_sweep",
    "arguments": {"push_m": 0.03},
    "commit": "f55cbe3" + "0" * 33,
    "needs": {
        "task": "wooden_jenga_sweep",
        "streams": {"static_depth": {"kind": "stereo_depth", "camera": "static",
                                     "url": "http://127.0.0.1:28093", "rate_hz": 10.0,
                                     "focal_length_px": 989.67, "baseline_m": 0.12}},
    },
}


def test_the_checked_skill_goes_into_the_run_config():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    assert cfg.policy.kind == "skills" and int(cfg.policy.port) == 28100
    name = _apply_skill(cfg, SimpleNamespace(skill=RESOLVED), "wooden_jenga_sweep")
    assert name == "wooden_jenga_sweep"
    assert cfg.policy.skill.name == "wooden_jenga_sweep"
    assert cfg.policy.skill.arguments == {"push_m": 0.03}
    assert cfg.policy.skill.commit == RESOLVED["commit"]
    assert list(cfg.policy.streams) == ["static_depth"]
    assert cfg.policy.streams["static_depth"].camera == "static"


def test_a_one_arm_skill_on_the_bimanual_rig_drives_only_its_arm():
    cfg = compose_config(["rig=bimanual", "policy=skills", "runtime.sim=true"])
    assert cfg.arms["left"].control_enabled and cfg.arms["right"].control_enabled
    one_arm = {**RESOLVED, "needs": {**RESOLVED["needs"], "sides": ["right"]}}
    _apply_skill(cfg, SimpleNamespace(skill=one_arm), "wooden_jenga_sweep")
    assert cfg.arms["right"].control_enabled
    assert not cfg.arms["left"].control_enabled
    assert set(cfg.arms) == {"left", "right"}  # the left arm is still observed


def test_a_skill_whose_arm_is_not_control_enabled_is_refused():
    cfg = compose_config(["rig=bimanual", "policy=skills", "runtime.sim=true",
                          "arms.right.control_enabled=false"])
    one_arm = {**RESOLVED, "needs": {**RESOLVED["needs"], "sides": ["right"]}}
    with pytest.raises(ValueError, match="not control-enabled"):
        _apply_skill(cfg, SimpleNamespace(skill=one_arm), "wooden_jenga_sweep")


def test_the_bimanual_rig_builds_a_right_arm_workspace_gate():
    from dual_flexiv_control.system import workspace_file

    cfg = compose_config(["rig=bimanual"])
    assert cfg.scene_depth.enabled
    assert workspace_file(cfg).endswith("calibrations/static_stereo.json")
    assert "ir_left" in cfg.cameras["wrist_right"].views
    assert "ir_right" in cfg.cameras["wrist_right"].views
    assert cfg.viewing_streams["wrist_depth"].camera == "wrist_right"


def test_a_stream_field_the_control_service_does_not_know_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    odd = {**RESOLVED, "needs": {**RESOLVED["needs"], "streams": {
        "static_depth": {"camera": "static", "colour": "blue"}}}}
    with pytest.raises(ValueError, match="colour"):
        _apply_skill(cfg, SimpleNamespace(skill=odd), "wooden_jenga_sweep")


def test_a_skill_for_another_task_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    with pytest.raises(ValueError, match="pick that task"):
        _apply_skill(cfg, SimpleNamespace(skill=RESOLVED), "default")


def test_no_checked_skill_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    with pytest.raises(ValueError, match="choose a skill"):
        _apply_skill(cfg, SimpleNamespace(skill=None), "default")


def test_code_as_policy_is_listed_and_the_skills_profile_is_not():
    policies = discover_policies()
    assert "stream" in policies and "skills" not in policies
