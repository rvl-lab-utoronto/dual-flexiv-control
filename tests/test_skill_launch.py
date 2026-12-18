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
        "cameras": ["static/left", "static/depth", "wrist_right/color", "wrist_right/depth"],
        "rate_hz": {"static/depth": 10.0},
    },
}


def test_the_checked_skill_goes_into_the_run_config():
    cfg = compose_config(["rig=bimanual", "policy=skills", "runtime.sim=true",
                          "runtime.phase=eval"])
    assert cfg.policy.kind == "skills" and int(cfg.policy.port) == 28100
    name = _apply_skill(cfg, SimpleNamespace(skill=RESOLVED), "wooden_jenga_sweep")
    assert name == "wooden_jenga_sweep"
    assert cfg.policy.skill.name == "wooden_jenga_sweep"
    assert cfg.policy.skill.arguments == {"push_m": 0.03}
    assert cfg.policy.skill.commit == RESOLVED["commit"]
    # The skill names views only; the depth among them is the rig's to make.
    assert cfg.policy.depth == {"static": 10.0, "wrist_right": 0.0}
    assert cfg.policy.streams == {}
    from dual_flexiv_control.policy_streams import run_depth_rates

    # The static depth runs through runs at 2 Hz and goes to the asked 10 Hz; the
    # wrist's runs at the rig's rate; the left wrist's stops for this run.
    assert run_depth_rates(cfg) == {"static": 10.0, "wrist_right": 2.0}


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
    assert cfg.depth["static"].during_runs
    assert cfg.depth["static"].calibration_file == "calibrations/static_stereo.json"
    assert workspace_file(cfg).endswith("calibrations/static_stereo.json")
    assert "ir_left" in cfg.cameras["wrist_right"].views
    assert "ir_right" in cfg.cameras["wrist_right"].views
    assert (cfg.depth["wrist_right"].left, cfg.depth["wrist_right"].right) == ("ir_left", "ir_right")


def test_a_skill_that_brings_its_own_stream_requests_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    odd = {**RESOLVED, "needs": {**RESOLVED["needs"], "streams": {
        "static_depth": {"camera": "static", "focal_length_px": 989.67, "baseline_m": 0.12}}}}
    with pytest.raises(ValueError, match="rig config"):
        _apply_skill(cfg, SimpleNamespace(skill=odd), "wooden_jenga_sweep")


def test_a_skill_reading_depth_the_rig_does_not_make_is_refused():
    from dual_flexiv_control.policy_streams import run_depth_rates

    cfg = compose_config(["rig=bimanual", "policy=skills", "runtime.sim=true",
                          "runtime.phase=eval"])
    odd = {**RESOLVED, "needs": {**RESOLVED["needs"], "cameras": ["overhead/depth"]}}
    _apply_skill(cfg, SimpleNamespace(skill=odd), "wooden_jenga_sweep")
    with pytest.raises(ValueError, match="no depth for camera 'overhead'"):
        run_depth_rates(cfg)


def test_a_skill_for_another_task_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    with pytest.raises(ValueError, match="pick that task"):
        _apply_skill(cfg, SimpleNamespace(skill=RESOLVED), "default")


def test_no_checked_skill_is_refused():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    with pytest.raises(ValueError, match="choose a skill"):
        _apply_skill(cfg, SimpleNamespace(skill=None), "default")


def test_continuous_requires_the_checked_profile_to_match_the_requested_one():
    cfg = compose_config(["policy=skills", "runtime.sim=true"])
    resolved = {**RESOLVED, "agent_mode": "continuous", "profile": RESOLVED["skill"]}
    with pytest.raises(ValueError, match="different continuous profile"):
        _apply_skill(cfg, SimpleNamespace(skill=resolved, launch={"skill": "other"}),
                     "wooden_jenga_sweep")


def test_code_as_policy_is_listed_and_the_skills_profile_is_not():
    policies = discover_policies()
    assert "stream" in policies and "skills" not in policies
