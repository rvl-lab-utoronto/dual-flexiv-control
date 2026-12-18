"""Structured (typed) configuration schema, composed by Hydra.

These dataclasses ARE the schema: they are registered in Hydra's ConfigStore and
the YAML under ``conf/`` is validated against them at compose time. The runtime
reads back fully-typed objects via ``OmegaConf.to_object`` (see ``system.py``),
so every node receives plain, picklable dataclasses across the spawn boundary.

The hierarchy mirrors the stream paths discussed for the system:

    arms.left.streams.{q,theta,dq,dtheta,tau,...,wrench,eef,eef_vel} -> "left/<sig>"
    arms.right.streams.{...}                           -> streams "right/<sig>"
    factr.servers.{left,right}                         -> streams "factr/<side>"
    policy.control                                     -> policy action/controller semantics
                                                (qpos|delta_qpos|end_effector|force)
    arms.{left,right}.control                          -> interpolation of policy.control
    task.{language_instruction, collection, eval}      -> active task + per-phase templates

Control configs lay out the *command schema* (command field -> dim) plus the
controller setters, aligned with the flexivrdk 1.8 flat send API (verified by API
introspection). They describe the SHAPE of control the arm controller fills and
sends each tick.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Dict
from typing import List
from typing import Optional

from omegaconf import MISSING


# ---------------------------------------------------------------------------
# Stream schema
# ---------------------------------------------------------------------------


@dataclass
class StreamCfg:
    """Schema for a single shared-memory stream (one signal)."""

    dim: int = MISSING
    """Scalars per sample (e.g. 7 joint torques, 6 wrench components)."""

    dtype: str = "float64"
    """``float32`` or ``float64``."""

    capacity: int = 4096
    """Ring-buffer length (number of recent samples retained)."""

    rate_hz: float = MISSING
    """Nominal production rate, informational."""

    dummy: bool = False
    """Publish fabricated ("dummy") data for this stream instead of reading hardware.

    For a Flexiv arm the proprio streams come from one robot connection, so a real
    robot cannot selectively fabricate a subset — mark **all** of an arm's streams
    ``dummy`` (see ``arm/flexiv_dummy.yaml``) and its interface uses the simulated
    source (no ``flexivrdk`` connection). Handy for a test task that runs a real
    camera against a robot that isn't connected (e.g. bring-up on a bench)."""


# ---------------------------------------------------------------------------
# Control schemas — aligned with the flexivrdk 1.8 flat send API
# ---------------------------------------------------------------------------


@dataclass
class JointImpedanceCfg:
    """``SetJointImpedance(K_q, Z_q)`` — used by NRT_JOINT_IMPEDANCE (1.8 is NRT-only)."""

    K_q: List[float] = field(default_factory=list)   # [DoF] stiffness [Nm/rad], <= K_q_nom
    Z_q: List[float] = field(default_factory=list)   # [DoF] damping ratio, [0.3, 0.8]

    K_q_fraction: Optional[float] = None
    """Stiffness as a fraction of the connected robot's own ``K_q_nom`` (uniform
    across joints), resolved live at apply-time instead of a hand-picked absolute
    ``K_q``. Takes precedence over ``K_q`` when set — the safer way to ask for
    "a small fraction of however stiff this robot's joints nominally are" without
    guessing per-model Nm/rad numbers."""


@dataclass
class CartesianImpedanceCfg:
    """``SetCartesianImpedance(K_x, Z_x)`` — used by Cartesian motion-force modes."""

    # [6] linear (N/m) + angular (Nm/rad) stiffness: [kx,ky,kz,kRx,kRy,kRz]
    K_x: List[float] = field(default_factory=lambda: [2000.0, 2000.0, 2000.0, 200.0, 200.0, 200.0])
    # [6] damping ratio, valid [0.3, 0.8]
    Z_x: List[float] = field(default_factory=lambda: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7])


@dataclass
class ForceControlFrameCfg:
    """``SetForceControlFrame(root_coord, T_in_root)``."""

    root_coord: str = "WORLD"   # WORLD | TCP  (flexivrdk.CoordType)
    # [7] transform root->force frame: [x,y,z,qw,qx,qy,qz]; identity by default
    T_in_root: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])


@dataclass
class ControlChannelCfg:
    """Shared-memory control-channel sizing + deadman thresholds (per arm).

    The setpoint channel is a latest-wins mailbox (drop-stale, high rate); the
    command channel is a small reliable queue for discrete events. ``deadman_ms``
    is the soft-hold threshold — when no fresh setpoint has arrived within it the
    arm stops issuing new commands and the NRT motion generator parks at the last
    target; ``deadman_hard_ms`` is the hard threshold that calls ``robot.Stop()``
    and aborts the loop, bounding a crashed or hung brain.
    """

    # Also acts as the source-rate command-history buffer during collection.
    # 4096 samples gives ~20 s of headroom at the default 200 Hz command rate.
    setpoint_capacity: int = 4096
    command_capacity: int = 64       # ring depth for the reliable command queue
    command_dim: int = 8             # width of an encoded command vector [kind, *args]
    dtype: str = "float64"
    rate_hz: float = 200.0           # nominal brain post rate (informational)
    deadman_ms: float = 100.0        # soft-hold staleness threshold
    deadman_hard_ms: float = 500.0   # hard Stop() staleness threshold

    def __post_init__(self) -> None:
        # The control loop checks hard-stop before soft-hold, so an inverted or
        # non-positive pair would make the soft hold unreachable (every stale tick
        # would hard-stop) or break actuation. Fail fast at compose time.
        if not self.deadman_ms > 0:
            raise ValueError(f"deadman_ms must be > 0, got {self.deadman_ms}")
        if not self.deadman_ms < self.deadman_hard_ms:
            raise ValueError(
                f"deadman_hard_ms ({self.deadman_hard_ms}) must exceed "
                f"deadman_ms ({self.deadman_ms})"
            )


@dataclass
class ControlCoeffsCfg:
    """Per-phase motion, contact, stiffness-scale, and null-space limits.

    A separate importable config group (``control_coeffs``) so each task can give
    different coefficients to collection (training) vs eval. The arm controller
    applies, AFTER ``SwitchMode``, only the subset its mode accepts (verified
    against flexivrdk 1.8.0):

    Joint limits feed ``SendJointPosition``; Cartesian limits feed
    ``SendCartesianMotionForce``. Base impedance comes from the selected
    :class:`ControlCfg`; ``joint_stiffness_scale`` scales its joint stiffness for
    this phase after ``SwitchMode``.
    """

    max_contact_wrench: Optional[List[float]] = None            # [6] SetMaxContactWrench [N,Nm]
    null_space_posture: Optional[List[float]] = None            # [DoF] SetNullSpacePosture [rad]
    joint_stiffness_scale: float = 1.0
    """Multiplier on the selected joint-impedance controller's base ``K_q``.
    Collection uses one third; eval and non-impedance modes retain their baseline."""
    # NRT joint motion limits -> SendJointPosition(..., max_vel, max_acc):
    max_joint_vel: float = 2.0       # [rad/s]
    max_joint_acc: float = 3.0       # [rad/s^2]
    # NRT cartesian motion limits -> SendCartesianMotionForce scalar caps:
    max_linear_vel: float = 0.5      # [m/s]
    max_angular_vel: float = 1.0     # [rad/s]
    max_linear_acc: float = 2.0      # [m/s^2]
    max_angular_acc: float = 5.0     # [rad/s^2]


# -- named per-phase presets. Base impedance lives in conf/control/*.yaml; the
#    per-phase stiffness multiplier lives here.


def compliant_coeffs() -> ControlCoeffsCfg:
    """Low stiffness + gentle motion limits — safe teleoperated collection.

    Gentle motion/contact limits for ``task.collection.coeffs``.
    """
    return ControlCoeffsCfg(
        max_contact_wrench=[40.0, 40.0, 40.0, 12.0, 12.0, 12.0],
        joint_stiffness_scale=1.0 / 3.0,
        max_joint_vel=1.5,
        max_joint_acc=2.0,
        max_linear_vel=0.3,
        max_angular_vel=0.8,
        max_linear_acc=1.5,
        max_angular_acc=4.0,
    )


def stiff_coeffs() -> ControlCoeffsCfg:
    """High stiffness + faster motion limits — precise policy eval / tracking.

    The schema default for ``task.eval.coeffs``.
    """
    return ControlCoeffsCfg(
        max_contact_wrench=[60.0, 60.0, 60.0, 18.0, 18.0, 18.0],
        max_joint_vel=2.5,
        max_joint_acc=3.5,
        max_linear_vel=0.6,
        max_angular_vel=1.2,
        max_linear_acc=2.5,
        max_angular_acc=6.0,
    )


def default_coeffs() -> ControlCoeffsCfg:
    """Moderate middle ground between :func:`compliant_coeffs` and :func:`stiff_coeffs`."""
    return ControlCoeffsCfg(
        max_contact_wrench=[50.0, 50.0, 50.0, 15.0, 15.0, 15.0],
        max_joint_vel=2.0,
        max_joint_acc=3.0,
        max_linear_vel=0.5,
        max_angular_vel=1.0,
        max_linear_acc=2.0,
        max_angular_acc=5.0,
    )


def very_compliant_coeffs() -> ControlCoeffsCfg:
    """Legacy cautious limit preset; impedance is selected independently by control."""
    return ControlCoeffsCfg(
        max_joint_vel=1.0,
        max_joint_acc=1.5,
    )


@dataclass
class ControlCfg:
    """A control type: which RDK mode/method to use and the command schema.

    ``command`` maps each controller or policy-space field to its dim; ``streamed``
    lists the physical fields the brain posts per tick on the setpoint channel.
    Non-streamed fields are either policy-only inputs resolved upstream (such as
    ``delta_q_d``) or static limits drawn from the per-phase
    :class:`ControlCoeffsCfg`. The
    coefficients live in the ``control_coeffs`` group, imported per task phase —
    NOT here. Verified against flexivrdk 1.8.0 (all NRT, flat send API — the
    streamed command fields are the positional args of ``send_fn``, brain-driven
    over IPC)::

      qpos          NRT_JOINT_IMPEDANCE        SendJointPosition         (q_d primary)
      delta_qpos    NRT_JOINT_IMPEDANCE        SendJointPosition         (delta_q_d accumulated into q_d)
      end_effector  NRT_CARTESIAN_MOTION_FORCE SendCartesianMotionForce  (pose_d primary)
      eef_vel       NRT_CARTESIAN_MOTION_FORCE SendCartesianMotionForce  (twist_d primary; pose_d integrated)
      force         NRT_CARTESIAN_MOTION_FORCE SendCartesianMotionForce  (wrench_d primary)

    Every joint kind shares the qpos command schema and impedance execution path.
    """

    kind: str = MISSING          # qpos | delta_qpos | end_effector | eef_vel | force
    mode: str = MISSING          # flexivrdk.Mode name, e.g. NRT_JOINT_IMPEDANCE
    send_fn: str = MISSING       # Robot send method, e.g. SendJointPosition
    command: Dict[str, int] = MISSING   # controller/policy field -> dim
    streamed: List[str] = field(default_factory=list)   # fields posted per tick on the setpoint channel

    channel: ControlChannelCfg = field(default_factory=ControlChannelCfg)

    # Impedance belongs to the control choice (conf/control/*.yaml), not a task phase.
    joint_impedance: Optional[JointImpedanceCfg] = None
    cartesian_impedance: Optional[CartesianImpedanceCfg] = None

    # Structural force-control config (cartesian `force` kind only; NOT a tunable coeff):
    force_control_axes: Optional[List[bool]] = None        # [6] [X,Y,Z,Rx,Ry,Rz] force-controlled axes
    force_control_frame: Optional[ForceControlFrameCfg] = None
    force_axis_max_linear_vel: Optional[List[float]] = None  # [3] SetForceControlAxis vel cap [m/s]


# ---------------------------------------------------------------------------
# Task schema — a manipulation task with per-phase templates
# ---------------------------------------------------------------------------


@dataclass
class RecordingCfg:
    """Dataset-export engineering: how LeRobot episodes are written to disk.

    Deliberately separate from the task: these knobs describe the recording
    *machinery* (destination root, encoders, writer threading), not what is being
    demonstrated. One shared node for the whole run — a rig may override
    ``root`` to quarantine its output (e.g. the bench rig records under
    ``datasets/bench``). Composed from the ``recording`` group.
    """

    root: str = "datasets"
    """Directory holding the LeRobot dataset(s); resolved absolute against the launch cwd."""

    video: bool = True
    """Store camera views as encoded MP4 (LeRobot ``use_videos``); False => PNG frames."""

    streaming_encoding: bool = True
    """Encode video in real time as frames arrive (no PNG staging; no inter-episode stall)."""

    image_writer_processes: int = 0
    """Async image-writer subprocesses (0 => threads only). Keeps disk I/O off the loop."""

    image_writer_threads: int = 4
    """Async image-writer threads (per camera) so recording never blocks the loop."""

    push_to_hub: bool = False
    """Push the dataset to the Hugging Face Hub after each episode."""

    resume: bool = True
    """Append to an existing dataset at ``root/repo_id`` instead of failing if present."""

    keyboard: bool = True
    """Use tty keys to end/discard/stop episodes; auto-disabled when stdin is not a tty."""

    repository_paths: Dict[str, str] = field(default_factory=dict)
    """Additional local checkouts to identify by Git commit in each recording."""


@dataclass
class CollectionCfg:
    """Collection-phase template: teleoperated demonstration gathering.

    Demos are variable-length (the operator ends each one), so collection is
    bounded by a count of episodes, not a timestep horizon. The recording loop
    (:mod:`dual_flexiv_control.collection`) runs at :attr:`frequency_hz`: each
    tick it reads the FACTR leaders + follower proprio, samples every camera's
    latest frame (software-synchronised), and records one LeRobot frame. Follower
    setpoints are posted independently at :attr:`BrainCfg.rate_hz` so recording
    and video work cannot throttle teleoperation.
    The dataset-export machinery lives in :class:`RecordingCfg`.
    """

    num_episodes: int = MISSING
    """How many demonstration episodes to teleoperate and record."""

    repo_id: str = MISSING
    """LeRobot dataset id (``<namespace>/<name>``); the on-disk folder under the
    recording root. Required per task so tasks never silently share a dataset."""

    coeffs: ControlCoeffsCfg = field(default_factory=compliant_coeffs)
    """Motion/contact limits and stiffness scale during collection. Base impedance
    lives on the selected policy controller."""

    frequency_hz: float = 15.0
    """Collection recording cadence (also the dataset ``fps``)."""

    start_qpos: Dict[str, List[float]] = field(default_factory=dict)
    """Repeatable raw follower joint positions in radians, keyed by arm side.

    When configured, every collection episode first moves each controlled follower
    to this qpos, then waits for RDK FK of the calibrated follower command to match
    its recorded EEF pose before teleoperation or recording begins. An empty mapping
    preserves the legacy immediate-start behavior for custom tasks not yet migrated."""

    start_eef_pose: Dict[str, List[float]] = field(default_factory=dict)
    """RDK TCP pose at ``start_qpos``, keyed by side.

    Each value is the measured ``<side>/eef`` stream payload captured at home
    ``[x, y, z, qw, qx, qy, qz]`` captured with the raw qpos.  It is the
    authoritative target for the position/rotation start gate; no URDF FK is
    used.
    """

    start_position_tolerance_m: float = 0.5
    """Maximum Euclidean EEF position error from the configured home pose."""

    start_rotation_tolerance_rad: float = 0.6
    """Maximum shortest-angle EEF rotation error from the configured home pose."""

    start_timeout_s: float = 60.0
    """Maximum time for the followers and leaders to match the episode start qpos."""

    start_settle_s: float = 0.5
    """Time both followers and leaders must remain within tolerance before teleop."""

    start_control_ramp_s: float = 2.0
    """Duration of the smooth blend from start_qpos into live leader control."""

    def __post_init__(self) -> None:
        if self.start_eef_pose and set(self.start_eef_pose) != set(self.start_qpos):
            raise ValueError(
                "collection.start_eef_pose must contain exactly the same arms as "
                "collection.start_qpos; use Record home pose to capture both"
            )
        for side, pose in self.start_eef_pose.items():
            try:
                values = [float(value) for value in pose]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"collection.start_eef_pose.{side} must be numeric"
                ) from exc
            if len(values) != 7 or not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"collection.start_eef_pose.{side} must be 7 finite values "
                    "[x,y,z,qw,qx,qy,qz]"
                )
            if math.sqrt(sum(value * value for value in values[3:])) <= 1e-12:
                raise ValueError(
                    f"collection.start_eef_pose.{side} has a zero quaternion"
                )
        if self.start_position_tolerance_m <= 0.0:
            raise ValueError("start_position_tolerance_m must be positive")
        if self.start_rotation_tolerance_rad <= 0.0:
            raise ValueError("start_rotation_tolerance_rad must be positive")
        if self.start_timeout_s <= 0.0:
            raise ValueError("start_timeout_s must be positive")
        if self.start_settle_s < 0.0:
            raise ValueError("start_settle_s cannot be negative")
        if self.start_control_ramp_s < 0.0:
            raise ValueError("start_control_ramp_s cannot be negative")


@dataclass
class EvalCfg:
    """Evaluation-phase template: online policy rollouts.

    Continuous skill rollouts run under operator control. Other rollouts
    are bounded by a fixed horizon.
    The eval loop's observation schema mirrors collection by construction (same
    ``state_signals`` + cameras + instruction — see
    :mod:`dual_flexiv_control.policy.observation`), so only rollout-specific
    knobs live here.
    """

    num_timesteps: int = MISSING
    """Rollout horizon for finite evaluations. Continuous profiles ignore it."""

    repo_id: Optional[str] = None
    """LeRobot dataset id for recorded evaluations. When omitted, evals are
    stored beside the task's demonstration dataset with an ``_eval`` suffix.
    Keeping this independently overrideable lets a changed eval schema start a
    fresh dataset without moving demonstrations. Dashboard/session evals replace
    this with ``<task>_eval_<policy>`` so distinct policy schemas never mix."""

    move_to_home: bool = True
    """Before policy inference, move each controlled follower to the task's
    configured :attr:`CollectionCfg.start_qpos`. Both qpos and delta_qpos use the
    same absolute joint setpoint for this bootstrap. Continuous skill profiles
    always start at the measured pose and skip this move."""

    home_tolerance: float = 0.05
    """[rad] L-inf convergence tolerance for the configured follower home pose."""

    home_timeout_s: float = 60.0
    """Maximum time allowed for all controlled followers to reach home."""

    home_settle_s: float = 0.5
    """Time the converged home pose is continuously re-posted before inference."""

    ignore_policy_gripper: bool = False
    """Never forward the policy's gripper commands to the hand: the gripper stays
    wherever it is (the operator can still open/close it between episodes). Raw
    predictions are still recorded and the measured gripper is still observed.
    Set per run from the dashboard."""

    gripper_closed_lock_s: float = 0.0
    """Seconds after the rollout starts during which the executed gripper command
    is forced closed whatever the policy predicts (raw predictions are still
    recorded). 0 = off. For tasks whose policy starts holding an object."""

    def __post_init__(self) -> None:
        if self.home_tolerance <= 0.0:
            raise ValueError("home_tolerance must be positive")
        if self.home_timeout_s <= 0.0:
            raise ValueError("home_timeout_s must be positive")
        if self.home_settle_s < 0.0:
            raise ValueError("home_settle_s cannot be negative")
        if not math.isfinite(self.gripper_closed_lock_s) or self.gripper_closed_lock_s < 0.0:
            raise ValueError("gripper_closed_lock_s must be finite and non-negative")

    coeffs: ControlCoeffsCfg = field(default_factory=stiff_coeffs)
    """Controller coefficients during eval; baseline stiffness and faster limits.
    Swap with ``control_coeffs@task.eval.coeffs=<preset>``."""

    frequency_hz: float = 15.0
    """Eval loop rate: one policy action step per tick. Must match the fps the
    policy was trained at (normally ``collection.frequency_hz``)."""


@dataclass
class TaskCfg:
    """A manipulation task: one shared spec plus per-phase templates.

    ``language_instruction`` and ``state_signals`` are shared across both phases
    — together they define the task's observation schema (the instruction handed
    to the teleoperator / policy, and the proprio composition of
    ``observation.state``, which eval must mirror exactly for the policy to see
    what it was trained on). The ``collection`` and ``eval`` sub-configs hold
    only what differs between the two phases.
    """

    language_instruction: str = MISSING                            # shared by both phases
    state_signals: List[str] = field(default_factory=lambda: ["q"])
    """Proprio signals concatenated (per arm, side order) into ``observation.state``
    — shared by collection (recorded) and eval (observed) by construction."""

    reset_skill: Optional[str] = None
    """Optional taught skill that restores the physical scene for this task.

    This is task-level (rather than eval-level) because the same reset is useful
    between evaluation rollouts and collection demonstrations. The dashboard only
    offers the reset action once the named skill exists under ``skill.root``.
    """

    collection: CollectionCfg = field(default_factory=CollectionCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def __post_init__(self) -> None:
        name = self.reset_skill
        if name is not None and (
            not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) is None
        ):
            raise ValueError(
                "reset_skill must be a valid skill name (letters, digits, '.', "
                "'_', '-'), or null"
            )


# ---------------------------------------------------------------------------
# Component configs
# ---------------------------------------------------------------------------


@dataclass
class JointConventionCfg:
    """Raw FACTR/Dynamixel → calibrated DFC/Rizon mapping.

    This belongs to a DFC ``FactrLeaderCfg``, never an ``ArmCfg``/follower
    setting. ``offsets_deg`` is added
    per-joint after converting the leader's radians to degrees; ``sign_flip_joints``
    negates those joint indices and converts the result back to radians without
    wrapping the live sample. The follower command boundary selects the nearest
    equivalent branch to its current target and then clips it to the live limits,
    so raw encoder turns never become literal multi-revolution follower commands.
    ``drop_trailing`` discards FACTR's trailing gripper value(s) (its payload is
    ``DoF+1``).

    ``gripper_open``/``gripper_closed`` calibrate that trailing gripper value. FACTR
    serves it as an un-normalized servo angle in radians. Both endpoints are required
    by the strict ingestion contract and map open→0 and closed→1 (clipped).
    """

    offsets_deg: List[float] = field(default_factory=list)
    sign_flip_joints: List[int] = field(default_factory=list)
    drop_trailing: int = 1
    gripper_open: Optional[float] = None       # raw FACTR gripper value [rad] mapped to normalized 0.0
    gripper_closed: Optional[float] = None      # raw FACTR gripper value [rad] mapped to normalized 1.0


@dataclass
class FactrTransformCfg:
    """Canonical DFC/Rizon → FACTR model and actuator axis directions.

    DFC's :class:`JointConventionCfg` already owns the complete raw-encoder
    calibration.  This transform therefore contains axis directions only; there
    is no second home-pose-derived offset.
    """

    signs: List[float] = field(default_factory=list)


@dataclass
class FactrPDGainsCfg:
    """Proportional/derivative gains for one FACTR controller term."""

    kp: float = 0.0
    kd: float = 0.0


@dataclass
class FactrNullSpaceGainsCfg:
    """Null-space PD gains plus a per-joint posture-torque weighting."""

    kp: float = 0.0
    kd: float = 0.0
    torque_gain: List[float] = field(default_factory=lambda: [1.0] * 7)
    """J1..J7 weights applied to the PD objective before null-space projection."""

    def __post_init__(self) -> None:
        values = self.torque_gain
        if len(values) != 7 or not all(
            math.isfinite(float(value)) and float(value) >= 0.0
            for value in values
        ):
            raise ValueError(
                "null-space torque_gain must contain 7 finite non-negative values"
            )


@dataclass
class FactrScalarGainCfg:
    """One physical FACTR torque multiplier."""

    gain: float = 0.0


@dataclass
class FactrPerJointGainCfg:
    """One physical FACTR torque multiplier per arm joint (J1 through J7)."""

    gain: List[float] = field(default_factory=lambda: [0.0] * 7)


@dataclass
class FactrForceFeedbackGainsCfg:
    """Follower-torque reflection coefficients used by a FACTR leader."""

    gain: float = 0.0
    damping: float = 0.0
    motor_scalar: float = 94.5652173913
    max_torque: float = 10.0
    """Per-joint absolute clip on incoming follower ``tau_ext`` [Nm]."""


@dataclass
class FactrGripperSpringCfg:
    """Virtual torsional spring coefficients for a FACTR leader trigger."""

    stiffness_nm_per_rad: float = 0.0
    """Angular stiffness ``k`` in ``tau = -k * (theta - theta_open)``."""

    damping_nm_s_per_rad: float = 0.0
    """Optional angular damping coefficient applied while the spring is engaged."""

    max_torque_nm: float = 0.05
    """Absolute safety limit on the spring-plus-damping trigger torque."""


@dataclass
class FactrControlGainsCfg:
    """DFC-owned gain contract injected into one FACTR leader at launch.

    FACTR's local YAML keeps hardware topology and controller enable flags, but
    no longer owns torque strengths.  Keeping every physical gain here prevents
    a stale external checkout from silently overriding DFC's selected tuning.
    Runtime activation remains independent: the dashboard ramps gravity and
    follower feedback between zero and these configured strengths.
    """

    grav_comp_gain_ramp_time: float = 3.0
    force_feedback_gain_ramp_time: float = 1.0
    null_space_gain_ramp_time: float = 1.0
    gravity_comp: FactrScalarGainCfg = field(default_factory=FactrScalarGainCfg)
    torque_feedback: FactrForceFeedbackGainsCfg = field(
        default_factory=FactrForceFeedbackGainsCfg
    )
    static_friction_comp: FactrPerJointGainCfg = field(
        default_factory=FactrPerJointGainCfg
    )
    joint_limit_barrier: FactrPDGainsCfg = field(default_factory=FactrPDGainsCfg)
    null_space_regulation: FactrNullSpaceGainsCfg = field(
        default_factory=FactrNullSpaceGainsCfg
    )
    joint_position_control: FactrPDGainsCfg = field(
        default_factory=lambda: FactrPDGainsCfg(
            kp=1.03561658022, kd=0.04315069084
        )
    )
    gripper_spring: FactrGripperSpringCfg = field(
        default_factory=FactrGripperSpringCfg
    )


@dataclass
class FactrLeaderCfg:
    """All calibration, direction, and control-gain ownership for one leader."""

    dynamixel_id_start: int = 1
    """First physical Dynamixel ID for this eight-servo leader (1 or 9)."""

    leader_urdf: Optional[str] = None
    """Optional FACTR dynamics-URDF basename selected by this DFC rig profile.

    ``None`` retains the leader hardware profile's normal model. This permits a
    scoped experimental model without changing every rig that uses that leader.
    """

    connected_joint_indices: Optional[List[int]] = None
    """Zero-based arm joints physically present on a partial FACTR leader.

    ``None`` means all seven arm motors plus the gripper are connected. When a
    list is supplied, FACTR talks only to those arm-motor IDs and synthesizes
    every absent joint at its configured home position with zero effort.
    """

    joint_torque_gain: List[float] = field(
        default_factory=lambda: [1.0] * 7
    )
    """Per-arm-joint final FACTR torque gains in canonical joint order (0..2)."""

    raw_to_dfc: JointConventionCfg = field(default_factory=JointConventionCfg)
    dfc_to_factr: FactrTransformCfg = field(default_factory=FactrTransformCfg)
    """Conversion used for FACTR's runtime model state and motor torque."""

    control_gains: FactrControlGainsCfg = field(default_factory=FactrControlGainsCfg)
    """Physical torque gains passed to FACTR in the launch contract."""

    def __post_init__(self) -> None:
        values = self.joint_torque_gain
        if len(values) != 7 or not all(
            math.isfinite(float(value)) and 0.0 <= float(value) <= 2.0
            for value in values
        ):
            raise ValueError(
                "joint_torque_gain must contain 7 finite values in [0, 2]"
            )


@dataclass
class GripperCfg:
    """Follower end-effector gripper actuation (opt-in).

    Off by default (``enabled=False``): a rig with no gripper, or an arm whose
    gripper should not move, is completely unaffected — no gripper channel is
    opened and the arm never touches ``flexivrdk.Gripper``. When enabled, the
    brain posts a normalized target (0=open, 1=closed) on a dedicated latest-wins
    channel (``cmd/<side>/gripper``), and the arm maps it to a physical width and
    drives the gripper with ``Gripper.Move``. Collection gets that target from the
    calibrated FACTR trigger; policy eval gets it from the action's gripper scalar.

    ``name`` is the gripper's device name as registered in Flexiv Elements Studio
    — the argument to ``Gripper.Enable(name)``; it is deployment-specific, so it
    MUST be set to enable actuation (an empty name disables it with a warning).
    ``velocity``/``force`` are the ``Move`` limits (clamped to the gripper's own
    reported ``params()`` range). The physical open/closed widths are taken live
    from ``params()`` (``max_width``→open, ``min_width``→closed) unless overridden.
    """

    enabled: bool = False
    """Master switch for follower gripper actuation."""

    name: str = ""
    """``Gripper.Enable(name)`` device name (from Flexiv Elements Studio). Required
    to actuate — an empty name leaves the gripper untouched (logged once)."""

    velocity: float = 0.1
    """``Move`` velocity [m/s], clamped to the gripper's reported ``[min,max]_vel``."""

    force: float = 20.0
    """``Move`` force [N], clamped to the gripper's reported ``[min,max]_force``: the
    default grip force cap. A stream program can set its own per arm
    (``gripper_force`` in a target, ``robot.set_grip_force``)."""

    move_rate_hz: float = 15.0
    """Max ``Move`` command rate. The arm loop is faster (``ArmCfg.rate_hz``);
    grippers can't accept every-tick commands, so sends are throttled to this."""

    deadband: float = 0.02
    """Minimum change in the normalized target (0..1) that triggers a new ``Move``;
    smaller jitter is ignored so the gripper isn't dithered."""

    init_on_start: bool = False
    """Run ``Gripper.Init()`` (homing) when a control session first actuates the
    gripper. Disabled by default because homing is a physical motion; use the
    dashboard's explicit Home gripper control instead."""

    open_width: Optional[float] = None
    """Override the physical width [m] mapped from normalized 0 (fully open). None
    => the gripper's reported ``params().max_width``."""

    closed_width: Optional[float] = None
    """Override the physical width [m] mapped from normalized 1 (fully closed). None
    => the gripper's reported ``params().min_width``."""


@dataclass
class ArmCfg:
    """One Flexiv arm: hardware settings plus the active policy controller."""

    serial: str = MISSING
    name: str = ""                       # display name (e.g. dashboard); "" => the side
    tool_name: str = ""
    """Existing Flexiv Elements tool to make active at each control-session start.

    Selection is verified while the robot is stationary in IDLE before motion;
    an empty name leaves the Elements-selected tool unchanged. This is distinct
    from :attr:`gripper.name`, which identifies the gripper device to enable.
    """
    dof: int = 7
    wrench_frame: str = "local"          # local (TCP) | world
    require_operational: bool = False
    verbose_rdk: bool = False
    rate_hz: float = 200.0               # unified telemetry + arm-control rate
    streams: Dict[str, StreamCfg] = MISSING   # signal -> StreamCfg
    control: ControlCfg = MISSING        # this arm's control schema (composed from the `control` group)

    # -- control loop (opt-in; off => the legacy read-only telemetry node) -----
    control_enabled: bool = False        # run the merged telemetry+control loop and actuate
    control_bootstrap_safety_check: bool = True
    """Apply the joint-error gate to the initial MoveJ target. Live rigs may disable
    this to permit a deliberate long home move without disabling runtime safety."""
    control_safety_check: bool = True
    """L-inf joint tracking-error gate during the hot control loop."""
    control_tolerance: float = 0.5       # [rad] L-inf gate threshold (~28 deg)
    control_attach_timeout_s: float = 10.0   # wait for the brain's channels to appear
    control_eager_enable: bool = True    # servo-on (Enable/brake release) BEFORE waiting
                                         # for the brain's channels, overlapping it with
                                         # the consumer's spawn — cuts seconds off every
                                         # run start. Off: enable only after the channels
                                         # attach (the arm is never enabled for a consumer
                                         # that dies before publishing them).
    rt_streaming: bool = True            # real joint control: hand off to the native NRT sidecar
    gripper: GripperCfg = field(default_factory=GripperCfg)   # follower gripper (opt-in)

    eval_eef_min: Optional[List[float]] = None
    eval_eef_max: Optional[List[float]] = None
    """Eval workspace box [m]: the measured EEF position (``<side>/eef`` XYZ, robot
    base frame) must stay within ``[eval_eef_min, eval_eef_max]`` while a policy
    rollout runs. Leaving it ends the episode at once (the arm stops and holds; the
    partial episode is still saved, marked with ``rollout.stop_reason``). Set both
    or neither; None = off. Homing moves before the rollout are not checked."""

    def __post_init__(self) -> None:
        if (self.eval_eef_min is None) != (self.eval_eef_max is None):
            raise ValueError("eval_eef_min and eval_eef_max must be set together")
        if self.eval_eef_min is not None:
            lo = [float(v) for v in self.eval_eef_min]
            hi = [float(v) for v in self.eval_eef_max]
            if len(lo) != 3 or len(hi) != 3:
                raise ValueError("eval_eef_min/eval_eef_max must be [x, y, z]")
            if not all(math.isfinite(v) for v in lo + hi) or any(a >= b for a, b in zip(lo, hi)):
                raise ValueError("eval_eef_min must be finite and strictly below eval_eef_max")


@dataclass
class CameraCfg:
    """One camera publishing image streams (one process per camera).

    A camera publishes one stream per entry in ``views`` — canonical view names
    (see :mod:`dual_flexiv_control.cameras`): ZED ``left``/``right`` or
    RealSense ``color`` RGB (uint8, HxWx3), optional ``depth`` (float32,
    HxW, metres), and RealSense ``ir_left``/``ir_right`` (uint8, HxW: the
    rectified infrared pair, for stereo matching). Per-stream ``dim`` is
    *derived* from ``width``/``height`` (× channels), so image sizes are never
    hand-computed. Streams are named ``"cam/<name>/<view>"`` where ``<name>`` is
    the camera's key in :attr:`Config.cameras` (e.g. ``cam/wrist_left/left``).

    For ZED, ``resolution`` is the SDK ``sl.RESOLUTION`` enum name handed to the real
    camera; ``width``/``height`` must be what that resolution yields (the real
    source validates this at open and fails fast on mismatch). Valid enums are
    model-specific — ZED 2: HD2K/HD1080/HD720/VGA; ZED X (Nano): HD1200/HD1080/
    SVGA — confirm against your installed SDK.
    """

    backend: str = "zed"          # "zed" | "realsense"
    model: str = MISSING           # informational model name
    serial: str = ""              # device serial; "" => first available
    auto_serial: bool = False     # bind to a connected camera's serial at open
                                  # (overrides `serial`; use only when exactly one
                                  # ZED is attached, e.g. single-camera bringup)
    placement: str = MISSING      # "wrist_left" | "wrist_right" | "static"
    resolution: str = "HD720"     # ZED enum name; informational for RealSense
    width: int = MISSING          # frame width  [px]; must match `resolution`
    height: int = MISSING         # frame height [px]; must match `resolution`
    fps: float = 30.0             # capture rate -> this producer's rate_hz
    depth_mode: str = "NONE"      # sl.DEPTH_MODE name; must be != NONE if "depth" in views
    align_depth: bool = True       # RealSense: align depth pixels to the color frame
    views: List[str] = MISSING    # canonical views to publish, e.g. ["left"] or ["left","right"]
    capacity: int = 16            # ring depth (frames retained) for each of this camera's streams

    # -- extrinsics/intrinsics for the dashboard's RGB-D overlay (viz only) ----
    # Pose of the camera's *optical* frame (X right, Y down, Z forward) in the
    # robot scene, anchored to `pose_frame`: "world" (the pedestal-top origin of
    # the robot view) or an arm's URDF base — "mount_left" | "mount_right".
    # `pose_rpy` is URDF-style fixed-axis roll/pitch/yaw [rad]. `hfov_deg` is the
    # horizontal FOV used for the pinhole projection (from factory calibration:
    # hfov = 2*atan((W/2)/fx)); lens-dependent, so set it per camera.
    pose_frame: str = "world"
    pose_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    pose_rpy: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    hfov_deg: float = 101.0


@dataclass
class FactrServerCfg:
    """One FACTR leader-arm WebSocket stream.

    ``ws://{host}:{port}/{endpoint}`` pushes typed reading and telemetry frames
    for that leader. ``{side}`` in the endpoint is expanded by the client. A
    reading contains ``dof`` values: arm joints plus the trailing gripper.
    """

    host: str = "localhost"
    port: int = MISSING
    endpoint: str = "ws/{side}"
    request_timeout_s: float = 0.5
    dof: int = 7


@dataclass
class FactrLaunchCfg:
    """Launching the external FACTR-Server processes from the session daemon.

    Replaces the FACTR-Server repo's VS Code "Launch EVERYTHING" task: when
    ``enabled`` (and not ``runtime.sim``), the daemon owns one grav-comp teleop
    process per leader arm plus the WebSocket/control relay, supervised like the
    hardware
    nodes (see :class:`~dual_flexiv_control.interfaces.factr.FactrServerSupervisor`)
    and driven from the dashboard's Teleop leaders panel. The daemon injects
    each leader's DFC-owned calibration into its teleop process at launch;
    teleops never infer calibration from their startup pose.

    The processes run outside our environment on purpose: ``python_exe`` is the
    system interpreter (conda's python cannot load rclpy) and ``setup_scripts``
    are sourced first (ROS 2 + the FACTR workspace), from ``workdir`` (the
    ``FACTR_Teleop`` directory — module paths and relative setup scripts resolve
    against it).
    """

    enabled: bool = False
    """Master switch (rig-provided). Off: the daemon never touches FACTR-Server
    and the dashboard shows no launch controls (external launch still works)."""

    workdir: str = "~/FACTR-Server/FACTR_Teleop"
    """The FACTR_Teleop directory: cwd for every process; ``~`` expands."""

    python_exe: str = "/usr/bin/python3"
    """System python (3.10) — conda's 3.13 cannot load rclpy."""

    setup_scripts: List[str] = field(
        default_factory=lambda: ["/opt/ros/humble/setup.bash", "install/setup.bash"]
    )
    """Sourced (in order) before exec; relative paths resolve against ``workdir``."""

    teleop_modules: Dict[str, str] = field(default_factory=dict)
    """side -> python module of that leader's grav-comp teleop (torque ON), e.g.
    left: the single-board ``factr_rizon_teleop``, right: ``factr_rizon_dual_board``.
    Only sides present both here and in ``factr.servers`` get a process."""

    api_module: str = "src.factr_fastapi.factr_fastapi.factr_api"
    """ROS->WebSocket/control relay for every leader (left :5000, right :5001)."""

    api_ports: List[int] = field(default_factory=lambda: [5000, 5001])
    """Ports freed (``fuser -k``) before the relay spawns — a stale/orphaned
    relay holding them would kill the fresh one at bind."""

    stop_grace_s: float = 10.0
    """Cooperative window after SIGINT (the only stop that de-energizes the
    servos) before SIGTERM/SIGKILL escalation."""


@dataclass
class FactrCfg:
    """FACTR teleop: one WebSocket per leader arm, consumed by ONE producer.

    The :class:`~dual_flexiv_control.interfaces.factr.FactrInterface` node is
    the single WebSocket consumer: it reads each configured server's latest
    cached frame at ``rate_hz`` and
    publishes each leader's raw payload as ``factr/raw/<side>``, its DFC/Rizon
    conversion as ``factr/<side>``, and live FACTR control telemetry as
    per-field ``factr/telemetry/<side>/<field>`` streams. Consumers attach
    read-only to those streams — never to the servers — so control and the
    viewer see identical samples by construction.
    """

    servers: Dict[str, FactrServerCfg] = field(default_factory=dict)
    leaders: Dict[str, FactrLeaderCfg] = field(default_factory=dict)
    """side → DFC-owned leader calibration. Its keys must match ``servers``."""

    rate_hz: float = 200.0
    """The producer's shared-memory publish rate. Far above the collection
    frequency (15 Hz) and below the FACTR WebSocket's 200 Hz broadcast rate."""

    max_age_s: float = 0.5
    """Freshness gate for readers: a ``factr/<side>`` sample older than this is
    treated as a leader dropout (consumers hold their last real target; the
    dashboard shows the leader as disconnected)."""

    launch: FactrLaunchCfg = field(default_factory=FactrLaunchCfg)
    """Daemon-managed launch of the FACTR-Server processes (off by default)."""


@dataclass
class IndexCopyCfg:
    """A human-readable vector copy: ``target[...] = source[...]``."""

    name: str = ""
    source: List[int] = field(default_factory=list)
    target: List[int] = field(default_factory=list)


@dataclass
class IndexConstantCfg:
    """A constant assigned to one or more target-vector indices."""

    name: str = ""
    target: List[int] = field(default_factory=list)
    value: float = 0.0


@dataclass
class OpenPIVectorCfg:
    """One OpenPI wire vector and its projection from the canonical DFC vector.

    ``dim=0`` means pass the complete canonical vector through unchanged.
    """

    key: str = "observation/state"
    dim: int = 0
    slices: List[IndexCopyCfg] = field(default_factory=list)
    constants: List[IndexConstantCfg] = field(default_factory=list)


@dataclass
class OpenPIImageCfg:
    """One canonical DFC camera view mapped to an OpenPI request image."""

    source: str = ""
    key: str = ""
    layout: str = "hwc"


@dataclass
class OpenPIRequestCfg:
    """General OpenPI request conventions plus YAML-owned vector/image mapping."""

    state: OpenPIVectorCfg = field(default_factory=OpenPIVectorCfg)
    images_key: str = ""
    images: List[OpenPIImageCfg] = field(default_factory=list)
    prompt_key: str = "prompt"
    image_key_template: str = "observation/images/{camera}"
    image_keys: Dict[str, str] = field(default_factory=dict)
    wrench_history_stream: str = ""
    """Optional live six-axis wrench stream used by a force-memory checkpoint."""

    wrench_history_frames: int = 15
    """Number of oldest-to-newest samples sent for each inference."""

    wrench_history_hz: float = 15.0
    """Rate used to resample the hardware stream onto the VAE input window."""

    wrench_history_key: str = "observation/force_history"
    wrench_history_valid_key: str = "observation/force_history_valid"


@dataclass
class OpenPIActionsCfg:
    """OpenPI response actions projected into the canonical DFC action vector."""

    key: str = "actions"
    dim: int = 0
    slices: List[IndexCopyCfg] = field(default_factory=list)
    state_holds: List[IndexCopyCfg] = field(default_factory=list)
    constants: List[IndexConstantCfg] = field(default_factory=list)


@dataclass
class OpenPIResponseCfg:
    actions: OpenPIActionsCfg = field(default_factory=OpenPIActionsCfg)


@dataclass
class OpenPIEndpointCfg:
    """All OpenPI endpoint idiosyncrasies; embodiment copies remain in YAML."""

    request: OpenPIRequestCfg = field(default_factory=OpenPIRequestCfg)
    response: OpenPIResponseCfg = field(default_factory=OpenPIResponseCfg)


@dataclass
class CosmosEndpointCfg:
    """Cosmos Policy ``POST /act`` mapping for a native DFC observation."""

    primary_image: str = "static_left"
    left_wrist_image: str = "wrist_left"
    right_wrist_image: str = "wrist_right"
    proprio_dim: int = 14
    action_dim: int = 16


@dataclass
class RTCCfg:
    """Inference-time Real-Time Chunking for compatible flow policies."""

    enabled: bool = False
    execution_horizon: int = 10
    max_guidance_weight: float = 10.0
    prefix_attention_schedule: str = "exp"
    queue_threshold: int = 30
    latency_margin_steps: int = 2
    latency_window: int = 10

    def __post_init__(self) -> None:
        if self.execution_horizon <= 0:
            raise ValueError("rtc.execution_horizon must be positive")
        if self.max_guidance_weight <= 0.0:
            raise ValueError("rtc.max_guidance_weight must be positive")
        if self.prefix_attention_schedule not in {"exp", "linear", "ones", "zeros"}:
            raise ValueError(
                "rtc.prefix_attention_schedule must be exp, linear, ones, or zeros"
            )
        if self.queue_threshold <= 0:
            raise ValueError("rtc.queue_threshold must be positive")
        if self.latency_margin_steps < 0:
            raise ValueError("rtc.latency_margin_steps cannot be negative")
        if self.latency_window <= 0:
            raise ValueError("rtc.latency_window must be positive")


@dataclass
class StreamPolicyCfg:
    """Streaming-policy settings (``policy.kind=stream``).

    A streaming policy is a program the operator runs as its own process on the
    rig machine (``clients/dfc_policy_client``). It reads telemetry from shared
    memory and pushes absolute joint-position targets to the eval run through a
    local socket; ``host``/``port``/``adapter``/``transport`` are ignored.
    """

    ready_timeout_s: float = 60.0
    """How long a run holds the arm waiting for a program to connect before it
    fails. Programs are normally started first and wait for the run."""

    max_age_ms: float = 50.0
    """A target sent longer ago than this is rejected instead of executed late."""

    silence_timeout_s: float = 2.0
    """End the run (saving the episode) when the connected program has delivered
    no valid target for this long. ``0`` disables: the arm then simply holds."""

    jump_guard: bool = False
    """Optional host-side jump rejection; off by default (Flexiv enforces limits).
    When enabled, reject a target further from the previous one than the eval velocity cap
    (``task.eval.coeffs.max_joint_vel``) covers in the time between them."""

    jump_margin: float = 1.5
    """Slack on the jump guard, as a multiple of the velocity cap."""

    jump_window_s: float = 0.2
    """The longest gap the jump guard credits: after any silence a target may be
    at most ``max_joint_vel * jump_margin * jump_window_s`` from the previous."""

    workspace_gate: bool = True
    """Collision-check every target in the control service before it is followed:
    arm links, gripper and wrist camera against the arm itself, the mount, the
    table in the rig's calibration file
    (the ``calibration_file`` of the rig's ``depth``). The first target that fails ends the run
    with the arm holding the last clear target. Hardware streaming requires a gate."""

    workspace_clearance_m: float = 0.005
    """Base clearance for the workspace gate, except for fingertips against the table."""

    collision_lookahead_steps: int = 3
    """Maximum outstanding rows for ordered continuous skills, including the
    next dispatch. The gateway also bounds this by target freshness."""

    workspace_fingertip_table_clearance_m: float = 0.002
    """Clearance only between either gripper's fingertip hulls and the calibrated table."""

    def __post_init__(self) -> None:
        if type(self.collision_lookahead_steps) is not int or self.collision_lookahead_steps < 1:
            raise ValueError("policy.stream.collision_lookahead_steps must be a positive integer")
        if not 0 < self.workspace_clearance_m <= 0.1:
            raise ValueError("policy.stream.workspace_clearance_m must be within (0, 0.1] m")
        if not 0 < self.workspace_fingertip_table_clearance_m <= 0.1:
            raise ValueError("policy.stream.workspace_fingertip_table_clearance_m must be within (0, 0.1] m")
        if not self.ready_timeout_s > 0:
            raise ValueError("policy.stream.ready_timeout_s must be positive")
        if not self.max_age_ms > 0:
            raise ValueError("policy.stream.max_age_ms must be positive")
        if self.silence_timeout_s < 0:
            raise ValueError("policy.stream.silence_timeout_s cannot be negative")
        if self.jump_margin < 1.0:
            raise ValueError("policy.stream.jump_margin must be at least 1")
        if not self.jump_window_s > 0:
            raise ValueError("policy.stream.jump_window_s must be positive")


@dataclass
class PolicyToolsCfg:
    """Perception and planning service URLs. Optional GPU clients also accept host environment defaults."""

    sam3_url: str = ""
    foundationstereo_url: str = ""
    foundationstereo_fast_url: str = ""
    timeout_s: float = 60.0
    molmo_url: str = ""
    curobo_url: str = ""
    cutamp_url: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("tools.timeout_s must be finite and positive")


@dataclass
class PolicyStreamCfg:
    """One extra stream a policy asks for (``policy.streams.<key>``).

    The rig's own streams (proprio, camera views, FACTR) always run. A stream
    listed here is produced only while a run of *this* policy is active: the
    session daemon starts its producer with the run and stops it when the run
    ends (see :mod:`dual_flexiv_control.policy_streams`).

    ``kind: stereo_depth`` runs a stereo model on one camera's rectified pair
    and publishes metric depth, float32 ``(H, W)`` in metres with NaN where the
    model found no match, as ``cam/<camera>/<view>``. The depth is aligned to
    the ``left`` view and stamped with that frame's time.
    """

    kind: str = "stereo_depth"
    camera: str = MISSING
    """The rig camera (a key of ``cameras``) whose stereo pair is matched."""

    left: str = "left"
    right: str = "right"
    """The two camera views forming the rectified pair, e.g. ``left``/``right``
    on a ZED or ``ir_left``/``ir_right`` on a RealSense."""

    view: str = "depth_fs"
    """Published as ``cam/<camera>/<view>``. The live viewer shows ``depth_fs``."""

    model: str = "foundationstereo_fast"
    """``foundationstereo_fast`` (real time) or ``foundationstereo`` (slow, exact)."""

    url: str = ""
    """Base URL of that model's ``dfc-tool-server``. Required outside sim."""

    timeout_s: float = 5.0
    rate_hz: float = 10.0
    """Upper bound on depth frames per second; never faster than the camera."""

    capacity: int = 4
    focal_length_px: float = 0.0
    baseline_m: float = 0.0
    """Calibration of the pair at the published resolution. Leave both at 0 to
    use the camera's own ``cam/<camera>/stereo`` calibration stream (RealSense
    publishes one); set both where the camera publishes none (ZED)."""

    calibration_file: str = ""
    """Or read them from a stereo calibration JSON (``K`` and ``baseline_m``,
    relative paths under ``runtime.runtime_dir``) when the producer starts, so
    a recalibration needs no copy of the numbers anywhere else."""

    min_depth_m: float = 0.0
    max_depth_m: float = 0.0
    """Depth outside this range is published as NaN; 0 is no bound."""

    def __post_init__(self) -> None:
        if self.kind != "stereo_depth":
            raise ValueError(
                f"policy stream kind must be 'stereo_depth', got {self.kind!r}"
            )
        if self.model not in ("foundationstereo_fast", "foundationstereo"):
            raise ValueError(
                "policy stream model must be 'foundationstereo_fast' or "
                f"'foundationstereo', got {self.model!r}"
            )
        if self.left == self.right:
            raise ValueError("policy stream left and right views must differ")
        for name in ("timeout_s", "rate_hz"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"policy stream {name} must be finite and positive")
        if self.capacity <= 0:
            raise ValueError("policy stream capacity must be positive")
        calibration = (self.focal_length_px, self.baseline_m)
        if any(not math.isfinite(v) or v < 0 for v in calibration):
            raise ValueError("policy stream calibration must be finite and not negative")
        if (self.focal_length_px > 0) != (self.baseline_m > 0):
            raise ValueError(
                "set both policy stream focal_length_px and baseline_m, or neither"
            )
        if self.calibration_file and self.focal_length_px > 0:
            raise ValueError(
                "give the stream's calibration as focal_length_px and baseline_m "
                "or as calibration_file, not both"
            )
        for name in ("min_depth_m", "max_depth_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"policy stream {name} must be finite and not negative")
        if self.max_depth_m and self.min_depth_m >= self.max_depth_m:
            raise ValueError("policy stream min_depth_m must be below max_depth_m")


@dataclass
class DepthCfg:
    """How the rig makes one camera's metric depth (``depth.<camera>``).

    The one place that says it: a stereo model matches the camera's rectified
    ``left``/``right`` pair and the result is published as
    ``cam/<camera>/depth`` (float32 metres aligned to ``left``, NaN where there
    is no match, stamped with the pair's capture time). The session daemon runs
    the producer while the rig is idle; during a run it keeps it only when
    ``during_runs`` is set or the run's policy asks for ``<camera>/depth``
    (``policy.depth``), at the rate the policy asks for if it gives one. A
    producer that is already running is kept, never started twice.
    """

    left: str = "left"
    right: str = "right"
    model: str = "foundationstereo_fast"
    """``foundationstereo_fast`` (real time) or ``foundationstereo`` (slow, exact)."""

    url: str = ""
    """Base URL of that model's ``dfc-tool-server``. Required outside sim."""

    rate_hz: float = 2.0
    """Frames per second when nothing asks for more; never faster than the camera."""

    calibration_file: str = ""
    """Stereo calibration JSON (``K``, ``baseline_m``, ``image_size``; relative
    paths under ``runtime.runtime_dir``) for a camera that publishes none (ZED).
    Empty: the camera's own ``cam/<camera>/stereo`` (RealSense infrared pair).
    The file is also the rig calibration the workspace gate and the viewer's
    scene cloud are built from."""

    during_runs: bool = False
    """Keep producing through every run (the static scene depth that
    ``robot.scene_depth()`` and the viewer read), not only through runs whose
    policy asks for it."""

    timeout_s: float = 5.0
    capacity: int = 4
    min_depth_m: float = 0.0
    max_depth_m: float = 0.0
    """Depth outside this range is published as NaN; 0 is no bound."""

    def stream(self, camera: str, rate_hz: float = 0.0) -> PolicyStreamCfg:
        """The producer request for ``cam/<camera>/depth`` at ``rate_hz`` (0: ``self.rate_hz``)."""
        return PolicyStreamCfg(
            camera=camera, left=self.left, right=self.right, view="depth",
            model=self.model, url=self.url, timeout_s=self.timeout_s,
            rate_hz=float(rate_hz or self.rate_hz), capacity=self.capacity,
            calibration_file=self.calibration_file,
            min_depth_m=self.min_depth_m, max_depth_m=self.max_depth_m,
        )

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate_hz) or self.rate_hz <= 0:
            raise ValueError("depth rate_hz must be finite and positive")
        self.stream("camera")  # the same checks as any stereo depth request


@dataclass
class SkillPolicyCfg:
    """Which skill a ``policy.kind=skills`` run asks the skill server for.

    The skill server (``clients/dfc_skill_server``) serves the launchable
    behaviours of the skill repository. The control service dials it at
    ``policy.host:policy.port`` like any policy server, names the skill and its
    arguments in its run hello, and then follows the joint targets the server
    pushes, through the same gates as a ``stream`` run (``policy.stream``).
    Set per run by the session daemon from the start command.
    """

    name: str = ""
    """The checked skill or continuous profile in the server's ``/catalog``."""
    arguments: Dict[str, Any] = field(default_factory=dict)
    """Operator argument values; anything left out takes the skill's default."""
    commit: str = ""
    """The library commit the daemon's check resolved; the server refuses the run
    if its checkout has moved since. Empty: whatever the server has now."""
    connect_timeout_s: float = 5.0
    """How long to wait for the server to answer the connection and the hello."""
    continuous: bool = False
    """The checked profile streams from the measured pose until operator Stop or a fault."""


def is_continuous_skill(policy) -> bool:
    """An unchecked or older skill configuration retains its finite rollout."""
    return (getattr(policy, "kind", None) == "skills"
            and getattr(getattr(policy, "skill", None), "continuous", False) is True)


@dataclass
class PolicyCfg:
    """The eval policy: which server to query and how to shape requests/actions.

    The eval loop builds a *canonical* observation — the same LeRobot-keyed dict
    collection records (``observation.state``, ``observation.images.<cam>``,
    ``task``) — and a
    :class:`~dual_flexiv_control.policy.adapter.PolicyEndpointAdapter`
    (selected by ``adapter``) maps it onto one server's wire format and parses
    the response back into an action chunk. Supporting a new policy-server
    protocol = registering a new adapter (and, if the transport differs, a new
    client); this config stays the single switchboard.
    """

    control: ControlCfg = MISSING
    """Policy action semantics and matching physical controller. A delta-qpos
    policy selects delta_qpos here; an absolute-joint policy selects qpos.
    Collection recording remains controller-independent."""

    name: str = "unnamed"
    """Stable policy identity recorded with every evaluation episode. Policy
    YAMLs set this to their Hydra selection name; it is intentionally separate
    from transport/adapter so results can be grouped by the selected policy."""

    kind: str = "remote"
    """``remote`` — a live policy server; ``hold`` — no server: repeat the measured
    joint positions (stand still), an end-to-end smoke test of the eval path;
    ``stream`` — no server: an external policy program on this machine pushes
    joint targets (see :attr:`stream`); ``skills`` — the skill server at
    host/port runs a skill from the skill repository and pushes its joint
    targets (see :attr:`skill`), checked like ``stream``."""

    require_server_contract: bool = False
    """Require canonical policy metadata on the inference connection.

    The session daemon enables this after metadata-driven controller selection,
    preventing a restarted or replaced server from silently dropping the contract
    between the launch probe and the actual eval connection.
    """

    server_match: Dict[str, List[str]] = field(default_factory=dict)
    """Handshake facts this profile serves, for the Eval launcher's ``auto``
    policy type (see :mod:`dual_flexiv_control.policy.profiles`). Every listed
    key must equal one of its values in the server's handshake; the most
    specific matching profile wins."""

    adapter: str = "openpi"
    """Registered request/response endpoint adapter (see ``policy/adapter.py``)."""

    transport: str = "websocket"
    """Wire transport to the server, chosen independently of ``adapter``:
    ``websocket`` — openpi msgpack-numpy frames; ``http`` — the ACME
    multipart/form-data ``POST /predict`` protocol; ``cosmos_http`` — Cosmos
    Policy's JSON NumPy ``POST /act`` protocol (see ``policy/client.py``)."""

    host: str = "localhost"
    port: int = 8000
    api_key: Optional[str] = None
    connect_timeout_s: float = 60.0
    """Startup budget: how long to keep retrying the initial server connection."""

    infer_timeout_s: float = 10.0
    """Per-inference response timeout; a slow/hung server holds the arms instead."""

    max_consecutive_errors: int = 3
    """Abort an eval after this many consecutive inference failures.

    A small retry budget rides through a transient connection reset or policy
    server restart without hiding a persistent adapter/checkpoint error forever.
    Any successful inference resets the counter.
    """

    replan_steps: int = 0
    """Actions executed from each returned chunk before re-inferring (receding
    horizon); 0 executes the full chunk (open-loop within a chunk)."""

    rtc: RTCCfg = field(default_factory=RTCCfg)
    """Full test-time RTC settings. RTC and synchronous ``replan_steps`` are
    separate schedulers and cannot be enabled together."""

    def __post_init__(self) -> None:
        if self.replan_steps < 0:
            raise ValueError("policy.replan_steps cannot be negative")
        if self.rtc.enabled and self.replan_steps:
            raise ValueError("policy.rtc.enabled requires policy.replan_steps=0")

    # -- OpenPI endpoint protocol and declarative embodiment projection ----------
    openpi: OpenPIEndpointCfg = field(default_factory=OpenPIEndpointCfg)
    """OpenPI request/response rules. All index copies and held dimensions are
    declared in the selected policy YAML rather than hard-coded per embodiment."""

    cosmos: CosmosEndpointCfg = field(default_factory=CosmosEndpointCfg)
    """Cosmos request camera mapping and expected state/action dimensions."""

    stream: StreamPolicyCfg = field(default_factory=StreamPolicyCfg)
    """Streaming-policy limits and timeouts (``kind`` ``stream`` and ``skills``)."""

    skill: SkillPolicyCfg = field(default_factory=SkillPolicyCfg)
    """The skill a ``kind == "skills"`` run asks the skill server for."""

    streams: Dict[str, PolicyStreamCfg] = field(default_factory=dict)
    """Extra streams produced only while this policy runs, keyed by the name
    the policy reads them under (``robot.stream("<key>")``)."""

    depth: Dict[str, float] = field(default_factory=dict)
    """Cameras whose rig depth (``depth.<camera>``, published as
    ``cam/<camera>/depth``) this policy reads, with the rate it needs in Hz
    (0: the rig's own). The control service starts or keeps those producers
    for the run. A skill run fills it from the skill's ``<camera>/depth`` views."""

    # -- request mapping (ACME endpoint adapter) --------------------------------
    acme_image_keys: Dict[str, str] = field(
        default_factory=lambda: {
            "exterior_image_1_left": "static_left",
            "exterior_image_2_left": "static_right",
            "wrist_image_left": "wrist_left",
        }
    )
    """ACME multipart image slot -> canonical camera view (the key after
    ``observation.images.``). The ACME server validates strictly: every mapped
    slot must resolve to a present view. Map a slot to ``""`` to omit it (the
    server will 400 unless it also drops that key)."""

    qpos_slice: List[int] = field(default_factory=lambda: [0, 7])
    """``[start, stop]`` selecting the single arm's 7-dim ``qpos`` out of the
    (bimanual) ``observation.state``. Default is the left arm (first 7); use
    ``[7, 14]`` to drive from the right arm's joints."""

    obs_steps: int = 1
    """ACME ``obs_steps`` form field (the server consumes only the first
    timestep, so 1 is correct for this single-frame client)."""

    gripper_force: float = 0.0
    """Gripper input sent to the server, in ``[0, 1]`` (0=open, 1=closed). The
    ``pi05_base_qvel_acme`` checkpoint requires it even though ``/conventions``
    lists it as optional. The ``q``-only observation carries no gripper proprio,
    so this constant is sent every tick (default open); set to the current grip
    state, or wire real gripper proprio into ``state_signals``, for closed-loop
    grasping."""


@dataclass
class SkillCfg:
    """Teach-and-repeat skill replay (``runtime.phase=skill``).

    A skill is a taught joint trajectory saved under :attr:`root` (see
    :mod:`dual_flexiv_control.skills`); a skill run streams it back through the
    normal ``qpos`` control path. The trajectory files live beside the task/rig
    axes, while each replay still composes its source task so the run records to
    that task's Storage group with the task's observation schema.
    """

    root: str = "skills"
    """Directory holding saved skills; resolved absolute against the launch cwd."""

    name: Optional[str] = None
    """The skill to repeat (its file stem). Required for a skill run: set per run
    with ``skill.name=<name>`` (the dashboard's Repeat button does this)."""

    recording_repo_id: Optional[str] = None
    """Replay dataset override for rigs with a different recording schema.
    Defaults to the source task's collection repo plus the skill name."""

    coeffs: ControlCoeffsCfg = field(default_factory=compliant_coeffs)
    """Controller coefficients during a skill replay; the compliant preset by
    default, matching collection and eval so a taught trajectory is replayed
    under the same follower dynamics. Swap with
    ``+control_coeffs@skill.coeffs=<preset>``."""

    frequency_hz: Optional[float] = None
    """Replay rate override; ``None`` replays at the fps the skill was taught at."""

    start_tolerance: float = 0.02
    """[rad] L-inf gate: the replay holds the first target until every driven
    arm's measured ``q`` is within this of it (the arm-side bootstrap MoveJs
    there first)."""

    start_settle_s: float = 0.5
    """How long every driven arm must remain continuously within
    :attr:`start_tolerance` before the trajectory clock starts."""

    start_timeout_s: float = 60.0
    """Abort the run if an arm has not reached the start pose within this window
    (an E-stopped/halted arm must fail loudly, not freeze silently)."""

    settle_s: float = 0.1
    """How long the final target is held after the last frame before the run ends."""

    def __post_init__(self) -> None:
        if self.start_tolerance <= 0.0:
            raise ValueError("start_tolerance must be positive")
        if self.start_timeout_s <= 0.0:
            raise ValueError("start_timeout_s must be positive")
        if self.start_settle_s < 0.0:
            raise ValueError("start_settle_s cannot be negative")
        if self.settle_s < 0.0:
            raise ValueError("settle_s cannot be negative")


@dataclass
class BrainCfg:
    """The main processing pipeline (consumer)."""

    rate_hz: float = 200.0
    """Shared live-command cadence. Collection samples FACTR at this rate;
    qpos eval and skill replay sample their interpolated joint trajectories at
    the same rate."""

    attach_timeout_s: float = 10.0
    # Streams to subscribe to; empty => default (both arms' proprio + FACTR).
    subscribe: List[str] = field(default_factory=list)


@dataclass
class RuntimeCfg:
    """Process/runtime knobs."""

    runtime_dir: str = "runtime"   # resolved to absolute against the launch cwd
    sim: bool = False              # use simulated sources (no hardware)
    duration_s: Optional[float] = None   # auto-stop after N seconds (None = run until Ctrl-C)
    phase: str = "collection"      # collection | eval | skill | home_pose
    #: Shutdown window (s) granted to the recording node to finalize the in-progress
    #: episode's video encode before SIGKILL. Saving a long episode drains a
    #: multi-thousand-frame encode that far exceeds a hardware node's teardown, so
    #: this is generous; healthy short episodes finalize in seconds regardless.
    save_grace_s: float = 300.0


@dataclass
class Config:
    """Top-level composed configuration."""

    runtime: RuntimeCfg = field(default_factory=RuntimeCfg)
    brain: BrainCfg = field(default_factory=BrainCfg)
    recording: RecordingCfg = field(default_factory=RecordingCfg)  # dataset-export machinery
    factr: FactrCfg = MISSING     # provided by the selected rig (composed from `factr`)
    task: TaskCfg = MISSING       # the active task (composed from the `task` group)
    policy: PolicyCfg = MISSING   # eval policy-server client (composed from the `policy` group)
    skill: SkillCfg = field(default_factory=SkillCfg)  # teach-and-repeat replay (phase=skill)
    # Populated by the selected `rig` (package-directed defaults: arm@arms.left, ...).
    arms: Dict[str, ArmCfg] = field(default_factory=dict)
    # Likewise camera@cameras.<name> — set per rig.
    cameras: Dict[str, CameraCfg] = field(default_factory=dict)
    # How each camera's metric depth (cam/<camera>/depth) is made, keyed by
    # camera — set per rig. Policies and skills only name `<camera>/depth`.
    depth: Dict[str, DepthCfg] = field(default_factory=dict)


def register_configs() -> None:
    """Register schemas in Hydra's ConfigStore so YAML is type-validated.

    Group schemas are referenced as the first entry in each group file's
    ``defaults`` list (e.g. ``arm/flexiv.yaml`` -> ``- base_arm``), which makes
    the composed node at any package path validate against the dataclass.
    """
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(name="base_config", node=Config)
    cs.store(group="runtime", name="base_runtime", node=RuntimeCfg)
    cs.store(group="brain", name="base_brain", node=BrainCfg)
    cs.store(group="recording", name="base_recording", node=RecordingCfg)
    cs.store(group="factr", name="base_factr", node=FactrCfg)
    cs.store(group="task", name="base_task", node=TaskCfg)
    cs.store(group="policy", name="base_policy", node=PolicyCfg)
    cs.store(group="skill", name="base_skill", node=SkillCfg)
    cs.store(group="arm", name="base_arm", node=ArmCfg)
    cs.store(group="camera", name="base_camera", node=CameraCfg)
    cs.store(group="control", name="base_control", node=ControlCfg)
    cs.store(group="control_coeffs", name="base_control_coeffs", node=ControlCoeffsCfg)
    # Named presets (no YAML files — the values live in the factories above):
    cs.store(group="control_coeffs", name="compliant", node=compliant_coeffs())
    cs.store(group="control_coeffs", name="stiff", node=stiff_coeffs())
    cs.store(group="control_coeffs", name="default", node=default_coeffs())
    cs.store(group="control_coeffs", name="very_compliant", node=very_compliant_coeffs())
