"""Tests for the Hydra structured config: composition, schema, overrides."""

from __future__ import annotations

import pickle

import pytest
from hydra import compose
from hydra import initialize_config_module
from omegaconf import OmegaConf

from dual_flexiv_control.cameras import camera_stream_name
from dual_flexiv_control.cameras import camera_streams_to_specs
from dual_flexiv_control.configs import ArmCfg
from dual_flexiv_control.configs import CameraCfg
from dual_flexiv_control.configs import Config
from dual_flexiv_control.configs import ControlCfg
from dual_flexiv_control.configs import FactrLeaderCfg
from dual_flexiv_control.configs import FactrNullSpaceGainsCfg
from dual_flexiv_control.configs import StreamCfg
from dual_flexiv_control.configs import TaskCfg
from dual_flexiv_control.configs import register_configs


def _compose(*overrides: str, config_name: str = "config"):
    register_configs()
    with initialize_config_module(config_module="dual_flexiv_control.conf", version_base=None):
        return compose(config_name=config_name, overrides=list(overrides))


def test_stream_dummy_flag_defaults_false():
    cfg = _compose()
    assert cfg.arms.left.streams.q.dummy is False  # real hardware by default


def test_default_collection_rates_are_unified_at_200_hz_except_lerobot():
    cfg = OmegaConf.to_object(_compose("rig=bimanual"))

    assert cfg.brain.rate_hz == pytest.approx(200.0)
    for arm in cfg.arms.values():
        assert arm.rate_hz == pytest.approx(200.0)
        assert all(
            stream.rate_hz == pytest.approx(200.0)
            for stream in arm.streams.values()
        )
        assert arm.control.channel.rate_hz == pytest.approx(200.0)

    assert cfg.task.collection.frequency_hz == pytest.approx(15.0)


def test_runtime_save_grace_default_and_override():
    # The shutdown window the recording node gets to finalize its episode video
    # (see system._shutdown). Generous by default; CLI-tunable like any field.
    assert _compose().runtime.save_grace_s == pytest.approx(300.0)
    assert _compose("runtime.save_grace_s=15").runtime.save_grace_s == pytest.approx(15.0)


def test_force_adaln_policy_selects_one_second_right_wrench_window():
    cfg = OmegaConf.to_object(
        _compose("rig=bimanual", "policy=openpi_force_adaln")
    )
    request = cfg.policy.openpi.request
    assert request.wrench_history_stream == "right/wrench"
    assert request.wrench_history_frames == 15
    assert request.wrench_history_hz == pytest.approx(15.0)
    assert request.wrench_history_key == "observation/force_history"


def test_bench_rig_is_dummy_arm_plus_real_static_camera():
    cfg = OmegaConf.to_object(_compose("rig=bench"))
    # single dummy arm, single real camera, left-only FACTR
    assert set(cfg.arms) == {"left"}
    assert set(cfg.cameras) == {"static"}
    assert set(cfg.factr.servers) == {"left"}
    assert cfg.arms["left"].control_enabled is False
    assert all(s.dummy for s in cfg.arms["left"].streams.values())  # whole arm fabricated
    assert cfg.cameras["static"].auto_serial is True                # binds the connected ZED
    assert cfg.recording.root == "datasets/bench"                   # output quarantined


@pytest.mark.parametrize(
    "rig",
    sorted(p.stem for p in (__import__("pathlib").Path(__import__("dual_flexiv_control").__file__).parent / "conf" / "rig").glob("*.yaml")),
)
def test_every_rig_includes_the_static_camera(rig):
    """2026-11-30: recording without the static view is not allowed on any rig (dfc/replug_right lost it)."""
    cfg = OmegaConf.to_object(_compose(f"rig={rig}"))
    assert any(c.placement == "static" for c in cfg.cameras.values()), f"rig {rig} has no static camera"


def test_right_wrist_rig_is_static_plus_right_wrist():
    cfg = OmegaConf.to_object(_compose("rig=right_wrist"))
    assert set(cfg.arms) == {"right"}
    assert set(cfg.cameras) == {"static", "wrist_right"}
    assert cfg.cameras["static"].auto_serial is True


def test_left_only_rig_single_real_arm():
    cfg = OmegaConf.to_object(_compose("rig=left_only"))
    assert set(cfg.arms) == {"left"}
    assert set(cfg.cameras) == {"static"}  # no wrist cam plugged in on this rig
    assert set(cfg.factr.servers) == {"left"}
    assert cfg.factr.servers["left"].endpoint == "ws/left"
    assert not any(s.dummy for s in cfg.arms["left"].streams.values())  # real arm
    assert cfg.recording.root == "datasets"                              # not quarantined


def test_live_rigs_explicitly_select_the_gripper_payload_tool():
    """Every real arm pins its Elements payload/TCP profile independently."""
    for rig in ("left_only", "right_only", "bimanual"):
        cfg = OmegaConf.to_object(_compose(f"rig={rig}"))
        assert all(arm.tool_name == "Flexiv-GN01" for arm in cfg.arms.values())
        assert all(not arm.gripper.init_on_start for arm in cfg.arms.values())
        assert all(
            not arm.control_bootstrap_safety_check for arm in cfg.arms.values()
        )
        assert all(arm.control_safety_check for arm in cfg.arms.values())


def test_dfc_contract_owns_left_zero_indexed_j6_direction():
    cfg = OmegaConf.to_object(_compose("rig=bimanual"))
    leader = cfg.factr.leaders["left"]
    raw_signs = [
        -1.0 if joint in leader.raw_to_dfc.sign_flip_joints else 1.0
        for joint in range(7)
    ]
    model_signs = [
        raw * transform
        for raw, transform in zip(raw_signs, leader.dfc_to_factr.signs)
    ]

    assert model_signs[5] == -1.0
    assert model_signs[6] == 1.0


def test_dfc_contract_owns_all_live_factr_gains():
    cfg = OmegaConf.to_object(_compose("rig=bimanual"))

    expected = {
        "left": {"gravity": 0.75, "feedback": 0.5, "clip": 20.0},
        "right": {"gravity": 0.75, "feedback": 0.5, "clip": 20.0},
    }
    for side, values in expected.items():
        gains = cfg.factr.leaders[side].control_gains
        assert gains.gravity_comp.gain == pytest.approx(values["gravity"])
        assert gains.torque_feedback.gain == pytest.approx(values["feedback"])
        assert gains.torque_feedback.max_torque == pytest.approx(values["clip"])
        assert gains.torque_feedback.motor_scalar == pytest.approx(94.5652173913)
        assert gains.force_feedback_gain_ramp_time == pytest.approx(1.0)
        assert gains.joint_position_control.kp == pytest.approx(1.03561658022)


def test_gripper_spring_contract_uses_angular_units_and_safe_limit():
    cfg = OmegaConf.to_object(_compose("rig=bimanual"))

    left = cfg.factr.leaders["left"].control_gains.gripper_spring
    right = cfg.factr.leaders["right"].control_gains.gripper_spring
    assert left.stiffness_nm_per_rad == pytest.approx(0.08)
    assert right.stiffness_nm_per_rad == pytest.approx(0.0)
    for spring in (left, right):
        assert spring.damping_nm_s_per_rad == pytest.approx(0.0)
        assert spring.max_torque_nm == pytest.approx(0.05)


def test_all_live_factr_profiles_use_three_second_master_torque_ramp():
    for rig in ("left_only", "right_only", "bimanual"):
        cfg = OmegaConf.to_object(_compose(f"rig={rig}"))
        for leader in cfg.factr.leaders.values():
            assert leader.control_gains.grav_comp_gain_ramp_time == pytest.approx(3.0)


def test_bimanual_left_uses_full_factr_hardware_profile():
    bimanual = OmegaConf.to_object(_compose("rig=bimanual"))
    left_only = OmegaConf.to_object(_compose("rig=left_only"))

    assert bimanual.factr.leaders["left"].leader_urdf is None
    assert bimanual.factr.leaders["left"].connected_joint_indices is None
    assert left_only.factr.leaders["left"].leader_urdf is None
    assert left_only.factr.leaders["left"].connected_joint_indices is None


def test_static_friction_gain_is_configured_per_joint():
    bimanual = OmegaConf.to_object(_compose("rig=bimanual"))
    left_only = OmegaConf.to_object(_compose("rig=left_only"))
    right_only = OmegaConf.to_object(_compose("rig=right_only"))

    assert bimanual.factr.leaders["left"].control_gains.static_friction_comp.gain == [
        0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7
    ]
    profiles = ((bimanual, "right"), (left_only, "left"), (right_only, "right"))
    for cfg, side in profiles:
        gains = cfg.factr.leaders[side].control_gains.static_friction_comp.gain
        assert gains == [0.0] * 7


def test_base_joint_torque_gain_for_every_live_leader_profile():
    for rig in ("left_only", "right_only", "bimanual"):
        cfg = OmegaConf.to_object(_compose(f"rig={rig}"))
        for leader in cfg.factr.leaders.values():
            assert leader.joint_torque_gain == [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            ]


def test_joint_torque_gain_accepts_zero_through_two():
    assert FactrLeaderCfg(
        joint_torque_gain=[0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0]
    )
    for invalid in (
        [1.0] * 6,
        [-0.01] + [1.0] * 6,
        [2.01] + [1.0] * 6,
        [float("nan")] + [1.0] * 6,
    ):
        with pytest.raises(ValueError, match=r"7 finite values in \[0, 2\]"):
            FactrLeaderCfg(joint_torque_gain=invalid)


def test_null_space_torque_gain_biases_base_joint_for_every_live_profile():
    base_gain_by_rig = {
        "left_only": 1.5,
        "right_only": 1.5,
        "bimanual": 1.2,
    }
    for rig in ("left_only", "right_only", "bimanual"):
        cfg = OmegaConf.to_object(_compose(f"rig={rig}"))
        for leader in cfg.factr.leaders.values():
            assert leader.control_gains.null_space_regulation.torque_gain == [
                base_gain_by_rig[rig], 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
            ]


def test_null_space_torque_gain_defaults_to_neutral_and_validates_shape():
    assert FactrNullSpaceGainsCfg().torque_gain == [1.0] * 7
    with pytest.raises(ValueError, match="7 finite non-negative"):
        FactrNullSpaceGainsCfg(torque_gain=[1.0] * 6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_single_arm_rig_matches_bimanual_subset(side):
    single = OmegaConf.to_container(_compose(f"rig={side}_only"), resolve=True)
    bimanual = OmegaConf.to_container(_compose("rig=bimanual"), resolve=True)

    # Single-arm rigs retain the selected side and only the static camera.
    bimanual["arms"] = {side: bimanual["arms"][side]}
    bimanual["cameras"] = {"static": bimanual["cameras"]["static"]}
    bimanual["factr"]["servers"] = {
        side: bimanual["factr"]["servers"][side]
    }
    bimanual["factr"]["leaders"] = {
        side: bimanual["factr"]["leaders"][side]
    }
    bimanual["factr"]["launch"]["teleop_modules"] = {
        side: bimanual["factr"]["launch"]["teleop_modules"][side]
    }
    # Without a wrist camera there is no wrist depth to show while idle, and the
    # bimanual rig's scene calibration (static stereo + workspace gate) is a
    # right-arm file the single-arm rigs do not opt into.
    bimanual["viewing_streams"] = {}
    bimanual.pop("scene_depth")
    single.pop("scene_depth")

    assert single == bimanual


def test_rig_composes_with_task_and_field_overrides():
    cfg = _compose("rig=bench", "task=handover", "arms.left.serial=Rizon4-XYZ")
    assert cfg.task.collection.repo_id == "dfc/handover"  # task picks the dataset
    assert cfg.recording.root == "datasets/bench"         # rig picks the destination
    assert cfg.arms.left.serial == "Rizon4-XYZ"           # CLI still wins over the rig


def test_task_reset_skill_is_optional_and_overrideable():
    assert _compose().task.reset_skill is None
    assert _compose("task.reset_skill=replug-reset").task.reset_skill == "replug-reset"


def test_task_reset_skill_rejects_an_invalid_skill_name():
    with pytest.raises(ValueError, match="reset_skill"):
        TaskCfg(reset_skill="not a skill name")


def test_flexiv_interface_uses_fake_source_when_streams_dummy(tmp_path):
    from dual_flexiv_control.configs import RuntimeCfg
    from dual_flexiv_control.interfaces.flexiv import FlexivInterface
    from dual_flexiv_control.interfaces.flexiv.source import FakeFlexivSource

    cfg = OmegaConf.to_object(_compose("rig=bench"))
    runtime = RuntimeCfg(runtime_dir=str(tmp_path), sim=False)  # NOT global sim
    node = FlexivInterface("left", cfg.arms["left"], runtime, run_id="t")
    node.open_source()
    try:
        # dummy streams -> fabricated source even though runtime.sim is False
        assert isinstance(node._source, FakeFlexivSource)
    finally:
        node.close_source()


def test_default_rig_is_bimanual():
    obj = OmegaConf.to_object(_compose())
    assert set(obj.arms) == {"left", "right"}


def test_composes_to_typed_objects_and_pickles():
    cfg = _compose("rig=bimanual")
    obj = OmegaConf.to_object(cfg)
    assert isinstance(obj, Config)
    assert set(obj.arms) == {"left", "right"}
    assert isinstance(obj.arms["left"], ArmCfg)
    assert isinstance(obj.arms["left"].streams["q"], StreamCfg)
    assert isinstance(obj.arms["left"].control, ControlCfg)  # control nested per arm
    pickle.loads(pickle.dumps(obj))  # must cross the spawn boundary


def test_proprio_stream_schema_matches_rdk_dims():
    from dual_flexiv_control.proprio import FULL_RATE_PROPRIO_SIGNALS

    cfg = _compose("rig=bimanual")
    s = cfg.arms.right.streams
    assert set(s) == set(FULL_RATE_PROPRIO_SIGNALS)
    assert (s.q.dim, s.dq.dim, s.tau.dim, s.tau_interact.dim) == (7, 7, 7, 7)
    assert (s.ft_sensor_raw.dim, s.wrench.dim, s.eef.dim, s.eef_vel.dim) == (6, 6, 7, 6)
    assert (s.theta.dim, s.dtheta.dim, s.tau_des.dim, s.tau_dot.dim) == (7, 7, 7, 7)
    assert (s.temperature.dim, s.flange_pose.dim, s.robot_timestamp.dim) == (7, 7, 2)
    assert (
        s.wrench_tcp.dim,
        s.wrench_world.dim,
        s.wrench_tcp_raw.dim,
        s.wrench_world_raw.dim,
    ) == (6, 6, 6, 6)
    assert cfg.arms.left.serial != cfg.arms.right.serial  # per-arm override applied


def test_all_control_schemas_present_and_shaped():
    # Each arm carries one ControlCfg, composed from the `control` group. Verified
    # against flexivrdk 1.8.0: all NRT, flat send API, brain-driven over IPC.
    def ctrl(kind: str):
        return _compose(f"control@policy.control={kind}").policy.control

    # All joint action spaces share NRT joint impedance and one command schema.
    qpos = ctrl("qpos")
    assert qpos.mode == "NRT_JOINT_IMPEDANCE"
    assert qpos.send_fn == "SendJointPosition"
    assert dict(qpos.command) == {"q_d": 7, "dq_d": 7, "dq_max": 7, "ddq_max": 7}
    assert list(qpos.streamed) == ["q_d", "dq_d"]  # setpoint dim 14

    # delta_qpos is accumulated before the same absolute controller boundary.
    delta_qpos = ctrl("delta_qpos")
    assert delta_qpos.mode == "NRT_JOINT_IMPEDANCE"
    assert delta_qpos.command.delta_q_d == 7
    assert list(delta_qpos.streamed) == ["q_d", "dq_d"]
    assert delta_qpos.joint_impedance == qpos.joint_impedance

    # qpos_overdamped -> same schema as qpos, but NRT_JOINT_IMPEDANCE
    # tracking via SetJointImpedance instead of a fixed high-gain position loop)
    qpos_imp = ctrl("qpos_overdamped")
    assert qpos_imp.mode == "NRT_JOINT_IMPEDANCE"
    assert qpos_imp.send_fn == "SendJointPosition"
    assert dict(qpos_imp.command) == dict(qpos.command)
    assert list(qpos_imp.streamed) == list(qpos.streamed)

    # end_effector -> NRT_CARTESIAN_MOTION_FORCE / SendCartesianMotionForce(pose, wrench, velocity, ...)
    eef = ctrl("end_effector")
    assert eef.mode == "NRT_CARTESIAN_MOTION_FORCE"
    assert eef.send_fn == "SendCartesianMotionForce"
    assert dict(eef.command) == {"pose_d": 7, "twist_d": 6, "wrench_d": 6}
    assert list(eef.streamed) == ["pose_d", "twist_d"]
    assert list(eef.force_control_axes) == [False] * 6  # pure motion

    # eef_vel -> twist is the only streamed quantity (arm integrates pose_d)
    assert list(ctrl("eef_vel").streamed) == ["twist_d"]

    # force -> wrench primary + structural force axes/frame (coeffs hold impedance)
    force = ctrl("force")
    assert force.command["wrench_d"] == 6
    assert list(force.streamed) == ["wrench_d", "pose_d"]
    assert len(force.force_control_axes) == 6
    assert force.force_control_frame.root_coord in ("WORLD", "TCP")
    assert len(force.force_axis_max_linear_vel) == 3


def test_default_eval_coeffs_match_collection_compliant():
    # The root config selects the compliant preset for eval so policy rollouts
    # use the same stiffness and motion limits as teleoperated collection.
    obj = OmegaConf.to_object(_compose())
    coll = obj.task.collection.coeffs
    ev = obj.task.eval.coeffs
    assert ev == coll
    assert coll.joint_stiffness_scale == pytest.approx(1.0 / 3.0)
    assert ev.max_joint_vel == pytest.approx(1.5)
    assert ev.max_joint_acc == pytest.approx(2.0)


def test_qpos_overdamped_control_owns_impedance():
    cfg = _compose("control@policy.control=qpos_overdamped")
    imp = cfg.policy.control.joint_impedance
    assert imp is not None
    assert imp.K_q_fraction == pytest.approx(0.4)
    assert not imp.K_q  # no absolute K_q hard-coded alongside the fraction


def test_control_coeffs_override_and_phase_selector():
    cfg = _compose(
        # Swap a whole preset (ConfigStore-registered; `+` appends the group entry):
        "+control_coeffs@task.collection.coeffs=stiff",
        "task.eval.coeffs.max_joint_vel=9.0",           # tune one field
        "runtime.phase=eval",
        "arms.left.control_enabled=true",
    )
    assert cfg.task.collection.coeffs.max_joint_vel == pytest.approx(2.5)  # stiff
    assert cfg.task.eval.coeffs.max_joint_vel == pytest.approx(9.0)
    assert cfg.runtime.phase == "eval"
    assert cfg.arms.left.control_enabled is True


def test_policies_select_controls_and_tasks_do_not():
    aloha = OmegaConf.to_object(
        _compose("task=tape_measure", "policy=pi05_aloha", "rig=bimanual")
    )
    assert not hasattr(aloha.task, "control")
    assert aloha.policy.control.kind == "qpos"
    assert aloha.policy.control.mode == "NRT_JOINT_IMPEDANCE"
    assert aloha.policy.control.joint_impedance.K_q_fraction == pytest.approx(1.0)
    assert all(arm.control == aloha.policy.control for arm in aloha.arms.values())

    delta_qpos = OmegaConf.to_object(
        _compose("rig=bimanual", "control@policy.control=delta_qpos")
    )
    assert delta_qpos.policy.control.kind == "delta_qpos"
    assert all(
        arm.control.kind == "delta_qpos" for arm in delta_qpos.arms.values()
    )

    # Changing only the task cannot change action/controller semantics.
    handover = OmegaConf.to_object(_compose("task=handover", "rig=bimanual"))
    assert handover.policy.control == aloha.policy.control


def test_recording_group_defaults_and_task_dataset_identity():
    obj = OmegaConf.to_object(_compose())
    # export machinery is run-wide (recording group), dataset identity is per task
    assert obj.recording.root == "datasets"
    assert obj.recording.video is True and obj.recording.resume is True
    assert obj.task.collection.repo_id == "dfc/default"
    assert obj.task.state_signals == ["q"]  # shared by collection + eval
    assert _compose("task=handover").task.collection.repo_id == "dfc/handover"


def test_cameras_compose_to_typed_objects():
    obj = OmegaConf.to_object(_compose("rig=bimanual"))
    assert set(obj.cameras) == {"wrist_left", "wrist_right", "static"}
    assert isinstance(obj.cameras["static"], CameraCfg)
    # Wrist cams: RealSense RGB-D; static cam: lower-GPU ZED 2 stereo RGB.
    assert obj.cameras["wrist_left"].backend == "realsense"
    assert obj.cameras["wrist_left"].model == "d4xx"
    # Both wrists: the two imagers feed FS-Fast; no RealSense depth (user, 2026-12-10).
    assert obj.cameras["wrist_left"].views == ["color", "ir_left", "ir_right"]
    assert obj.cameras["wrist_right"].views == ["color", "ir_left", "ir_right"]
    assert obj.cameras["wrist_left"].serial == "260322274508"
    assert obj.cameras["wrist_right"].serial == "260322275173"
    assert obj.cameras["static"].model == "zed2"
    assert obj.cameras["static"].views == ["left", "right"]
    assert obj.cameras["static"].depth_mode == "NONE"
    assert obj.cameras["wrist_left"].placement == "wrist_left"
    # RGB-D overlay extrinsics: static cam anchored to the left arm's URDF base.
    assert obj.cameras["static"].pose_frame == "mount_left"
    assert obj.cameras["wrist_left"].pose_frame == "world"  # schema default


def test_camera_stream_specs_derive_image_dims():
    obj = OmegaConf.to_object(_compose("rig=bimanual"))  # full camera set

    from dataclasses import replace

    # A RealSense publishing its own depth (no wrist on this rig does any more).
    wl = replace(obj.cameras["wrist_left"], views=["color", "depth"])
    specs = {s.name: s for s in camera_streams_to_specs("wrist_left", wl)}
    color = camera_stream_name("wrist_left", "color")
    assert color == "cam/wrist_left/color"
    assert specs[color].dim == wl.width * wl.height * 3       # derived, not hand-set
    assert specs[color].dtype == "uint8"
    assert specs[color].rate_hz == wl.fps
    depth = camera_stream_name("wrist_left", "depth")
    assert specs[depth].dim == wl.width * wl.height
    assert specs[depth].dtype == "float32"

    static = obj.cameras["static"]
    static_specs = {s.name: s for s in camera_streams_to_specs("static", static)}
    assert set(static_specs) == {"cam/static/left", "cam/static/right"}
    assert all(spec.dtype == "uint8" for spec in static_specs.values())


def test_camera_cli_overrides():
    cfg = _compose(
        "rig=bimanual",  # full camera set (wrist cams exist only on this rig)
        "cameras.static.resolution=HD1080",
        "cameras.static.width=1920",
        "cameras.static.height=1080",
        "cameras.wrist_left.serial=12345678",
    )
    assert cfg.cameras.static.width == 1920
    assert cfg.cameras.wrist_left.serial == "12345678"


def test_task_shared_and_per_phase_templates():
    cfg = _compose()
    obj = OmegaConf.to_object(cfg)
    assert isinstance(obj.task, TaskCfg)
    # shared spec lives on the task node; phase-unique counts on the sub-configs.
    assert isinstance(obj.task.language_instruction, str)
    assert obj.task.collection.num_episodes == 50
    assert set(obj.task.collection.start_qpos) == {"left", "right"}
    assert obj.task.collection.start_qpos["left"] == pytest.approx(
        [0.0, 0.0, 0.0, 1.57079632679, 0.0, 0.0, 0.0]
    )
    assert set(obj.task.collection.start_eef_pose) == {"left", "right"}
    assert obj.task.collection.start_position_tolerance_m == pytest.approx(0.5)
    assert obj.task.collection.start_rotation_tolerance_rad == pytest.approx(0.6)
    assert not hasattr(obj.task.collection, "start_leader_tolerance_rad")
    assert obj.task.collection.start_control_ramp_s == pytest.approx(2.0)
    assert obj.task.eval.num_timesteps == 400


def test_task_switch_and_field_overrides():
    cfg = _compose(
        "task=handover",
        "task.collection.num_episodes=10",
        "task.eval.num_timesteps=800",
    )
    assert "hand it to the right arm" in cfg.task.language_instruction
    assert cfg.task.collection.num_episodes == 10
    assert cfg.task.eval.num_timesteps == 800


def test_replug_home_uses_zero_right_j7_and_matching_rdk_tcp_pose():
    obj = OmegaConf.to_object(_compose("task=replug"))
    assert obj.task.reset_skill == "replug-reset"
    collection = obj.task.collection
    assert collection.start_qpos["right"] == pytest.approx(
        [
            0.5556194186,
            -0.7086071372,
            0.0268635117,
            1.8783422709,
            -0.8714709878,
            0.6721090674,
            0.0,
        ]
    )
    assert set(collection.start_eef_pose) == {"left", "right"}
    assert collection.start_eef_pose["left"] == pytest.approx(
        [
            0.584405899,
            0.0411445051,
            0.1975771189,
            0.1038551182,
            0.6566188335,
            0.7470214963,
            -0.0049777203,
        ]
    )
    assert collection.start_eef_pose["right"] == pytest.approx(
        [
            0.6176389456,
            0.0495535769,
            0.1837178469,
            0.1487000974,
            -0.5438435653,
            0.8258758429,
            0.0071789026,
        ]
    )


def test_cli_style_overrides():
    cfg = _compose(
        "rig=bimanual",
        "runtime.sim=true",
        "control@policy.control=force",
        "arms.left.serial=Rizon4-AAA",
        "brain.rate_hz=250",
        "arms.right.streams.tau.capacity=8192",
    )
    assert cfg.runtime.sim is True
    assert cfg.arms.left.control.kind == "force"
    assert cfg.arms.left.serial == "Rizon4-AAA"
    assert cfg.brain.rate_hz == 250
    assert cfg.arms.right.streams.tau.capacity == 8192


def test_schema_rejects_unknown_key():
    from hydra.errors import ConfigCompositionException

    with pytest.raises((ConfigCompositionException, Exception)):
        _compose("arms.left.bogus_field=1")
