"""Hardware-free tests for code as policy (``policy.kind=code``)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.dashboard.policy_servers import policy_is_local
from dual_flexiv_control.policy import CodePolicy
from dual_flexiv_control.policy import CodePolicyError
from dual_flexiv_control.policy import PolicyError
from dual_flexiv_control.policy import build_policy
from dual_flexiv_control.policy.code import builtin_programs
from dual_flexiv_control.policy.code import code_policy_name
from dual_flexiv_control.policy.code import compile_program
from dual_flexiv_control.session import advertised_policy_profile

from test_policy import _FakeBrain  # tests/ is not a package
from test_policy import _StopAfter
from test_policy import _config
from test_policy import _full_observation
from test_policy import _layout
from test_policy import _loop
from test_policy import _observer

HOME = {
    "left": np.linspace(-0.3, 0.3, 7),
    "right": np.linspace(0.3, -0.3, 7),
}


def _code_cfg(*overrides: str):
    return _config("policy=code", *overrides)


def _build(cfg, sides=("left", "right"), home=HOME, program=None, chunk_steps=None):
    if program is not None:
        cfg.policy.code.program = str(program)
    if chunk_steps is not None:
        cfg.policy.code.chunk_steps = chunk_steps
    ob = _observer(cfg)
    layout = _layout(cfg, list(sides))
    policy = build_policy(cfg.policy, layout, ob, home_q=home, frequency_hz=15.0)
    return policy, layout, ob


def _write(tmp_path, source: str, name="prog.py"):
    path = tmp_path / name
    path.write_text(source)
    return path


# --------------------------------------------------------------------------- #
# Config + selection
# --------------------------------------------------------------------------- #


def test_code_policy_config_composes():
    cfg = _code_cfg()
    assert cfg.policy.kind == "code"
    assert cfg.policy.name == "code"
    assert cfg.policy.code.program == "hold_home"
    assert cfg.policy.control.kind == "qpos"
    assert "hold_home" in builtin_programs()


def test_code_policy_records_under_program_name():
    cfg = _code_cfg()
    assert code_policy_name(cfg.policy) == "code_hold_home"
    cfg.policy.code.program = "~/programs/wipe-table.py"
    assert code_policy_name(cfg.policy) == "code_wipe_table"
    # The session daemon's eval dataset identity uses it, with no server probe.
    assert advertised_policy_profile(SimpleNamespace(policy=cfg.policy)) == (
        None, "code_wipe_table"
    )


def test_dashboard_treats_only_serverless_types_as_local():
    assert policy_is_local("code")
    assert not policy_is_local("openpi")
    assert not policy_is_local("does_not_exist")


# --------------------------------------------------------------------------- #
# hold_home
# --------------------------------------------------------------------------- #


def test_hold_home_yields_home_targets_every_chunk():
    cfg = _code_cfg()
    policy, layout, ob = _build(cfg)
    assert isinstance(policy, CodePolicy)
    obs = ob.build(_full_observation(cfg))     # measured q is NOT home
    for _ in range(3):
        chunk = policy.infer(obs)
        assert chunk.shape == (cfg.policy.code.chunk_steps, layout.dim)
        for row in chunk:
            targets = layout.split(row)
            np.testing.assert_allclose(targets["left"]["q_d"], HOME["left"])
            np.testing.assert_allclose(targets["right"]["q_d"], HOME["right"])
            assert targets["left"]["gripper"] == targets["right"]["gripper"] == 0.0
    assert not policy.finished


def test_hold_home_without_a_home_pose_fails_the_rollout():
    cfg = _code_cfg()
    policy, _, ob = _build(cfg, home={"left": HOME["left"]})
    with pytest.raises(CodePolicyError, match="start_qpos.right"):
        policy.infer(ob.build(_full_observation(cfg)))


def test_home_pose_of_wrong_width_is_rejected_at_build():
    cfg = _code_cfg()
    with pytest.raises(ValueError, match="home pose for left"):
        _build(cfg, home={"left": np.zeros(6), "right": HOME["right"]})


def test_eval_loop_commands_home_through_the_control_channel():
    cfg = _code_cfg()
    policy, layout, _ = _build(cfg, sides=["left"], chunk_steps=4)
    brain = _FakeBrain(cfg)
    loop = _loop(cfg, brain, policy, layout, num_timesteps=10)
    loop.run(_StopAfter(100))
    assert loop.timesteps_done == 10
    assert loop.inferences == 3                    # ceil(10 / 4)
    assert len(brain.commands) == 10
    for side, setpoint in brain.commands:
        assert side == "left"
        np.testing.assert_allclose(setpoint[:7], HOME["left"])   # q_d
        np.testing.assert_allclose(setpoint[7:], 0.0)            # dq_d
    assert brain.gripper_commands == [("left", 0.0)] * 10


# --------------------------------------------------------------------------- #
# Program lifecycle and guards
# --------------------------------------------------------------------------- #


def test_finished_program_holds_its_last_target(tmp_path):
    program = _write(tmp_path, (
        "def run(robot):\n"
        "    yield from robot.hold_home(seconds=2 * robot.dt)\n"
        "    yield robot.action({s: robot.home(s) + 0.1 for s in robot.sides}, gripper=1.0)\n"
    ))
    cfg = _code_cfg()
    policy, layout, ob = _build(cfg, program=program, chunk_steps=2)
    obs = ob.build(_full_observation(cfg))
    assert policy.infer(obs).shape == (2, layout.dim)
    last = policy.infer(obs)                  # program returns mid-chunk
    assert last.shape == (1, layout.dim)
    assert policy.finished
    held = policy.infer(obs)
    assert held.shape == (2, layout.dim)
    np.testing.assert_array_equal(held, np.tile(last[0], (2, 1)))
    assert layout.split(held[0])["left"]["gripper"] == 1.0


def test_hold_primitive_holds_measured_pose_at_start(tmp_path):
    program = _write(tmp_path, "def run(robot):\n    yield from robot.hold()\n")
    cfg = _code_cfg()
    policy, layout, ob = _build(cfg, program=program)
    chunk = policy.infer(ob.build(_full_observation(cfg)))
    np.testing.assert_allclose(layout.split(chunk[0])["left"]["q_d"], np.arange(7.0))
    np.testing.assert_allclose(layout.split(chunk[0])["right"]["q_d"], np.arange(7.0) + 10)


def test_program_error_aborts_instead_of_retrying(tmp_path):
    program = _write(tmp_path, "def run(robot):\n    yield 1 / 0\n")
    cfg = _code_cfg()
    policy, _, ob = _build(cfg, program=program)
    obs = ob.build(_full_observation(cfg))
    with pytest.raises(CodePolicyError) as info:
        policy.infer(obs)
    # Not a PolicyError: the eval loop must not treat it as a transient fault.
    assert not isinstance(info.value, PolicyError)
    with pytest.raises(CodePolicyError, match="already failed"):
        policy.infer(obs)


def test_invalid_action_row_is_rejected(tmp_path):
    program = _write(tmp_path, "def run(robot):\n    yield np.zeros(3)\n")
    cfg = _code_cfg()
    policy, _, ob = _build(cfg, program=program)
    with pytest.raises(CodePolicyError, match="invalid action"):
        policy.infer(ob.build(_full_observation(cfg)))


@pytest.mark.parametrize(
    "source, match",
    [
        ("import os\ndef run(robot):\n    yield from robot.hold()\n", "failed to load"),
        ("def run(robot):\n    open('/etc/passwd')\n    yield\n", None),
        ("def go(robot):\n    yield\n", "defines no run"),
        ("def run(robot):\n    return 1\n", "must be a generator"),
    ],
)
def test_program_guards(source, match):
    if match is None:
        run = compile_program(source)       # loads, but open() is unavailable at run time
        with pytest.raises(NameError):
            next(run(None))
        return
    with pytest.raises(CodePolicyError, match=match):
        compile_program(source)


def test_unknown_program_lists_builtins():
    cfg = _code_cfg()
    with pytest.raises(CodePolicyError, match="hold_home"):
        _build(cfg, program="nope")


def test_code_policy_requires_qpos_control():
    cfg = _code_cfg("control@policy.control=delta_qpos")
    with pytest.raises(ValueError, match="qpos controller"):
        _build(cfg, sides=["left"])
