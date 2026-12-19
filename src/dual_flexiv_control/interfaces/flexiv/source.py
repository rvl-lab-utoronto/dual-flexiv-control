"""Data sources for a single Flexiv arm.

:class:`FlexivSource` wraps a real ``flexivrdk.Robot`` connection (RDK 1.8).
:class:`FakeFlexivSource` synthesises plausible states so the entire
multiprocess + shared-memory pipeline can run with no hardware. Both expose the
same tiny interface: ``open()`` then repeated ``read()`` returning an object
with the RDK ``RobotStates`` fields we consume.
"""

from __future__ import annotations

import logging
import math
import time
from types import SimpleNamespace

import numpy as np

from ...proprio import CART_DOF
from ...proprio import POSE_SIZE

log = logging.getLogger(__name__)

#: A grip force cap differing from the last sent one by less than this [N] does
#: not by itself re-send ``Move`` (programs re-assert the cap every row).
GRIPPER_FORCE_DEADBAND_N = 0.5


def _quat_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two ``[qw, qx, qy, qz]`` quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def _integrate_pose(pose: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
    """Integrate a TCP pose ``[x,y,z,qw,qx,qy,qz]`` by a world-frame twist for ``dt``.

    Linear: ``p += v·dt``. Angular: first-order quaternion integration
    ``q += 0.5·(ω⊗q)·dt`` (ω a world-frame angular velocity), renormalised. Used to
    realise end-effector *velocity* control, for which flexivrdk 1.8 has no native
    mode — the arm integrates the commanded twist into the ``pose_d`` it sends.
    """
    pose = np.asarray(pose, dtype=np.float64)
    pos = pose[:3] + np.asarray(twist[:3], dtype=np.float64) * dt
    q = pose[3:7]
    w = np.asarray(twist[3:6], dtype=np.float64)
    qdot = 0.5 * _quat_mult(np.array([0.0, w[0], w[1], w[2]]), q)
    qn = q + qdot * dt
    n = float(np.linalg.norm(qn))
    qn = qn / n if n > 1e-9 else q
    return np.concatenate([pos, qn])


#: Synthetic operation status for the hardware-free source: ``READY`` (the value
#: of ``flexivrdk.OperationalStatus.READY`` in RDK 1.8.0) with the E-stop clear, so
#: a sim run shows the dashboard "connected · Auto (Remote)" instead of disconnected.
#: Hard-coded rather than importing flexivrdk to keep this source usable with no wheel.
#: Index 3 (mode) is the IDLE baseline — ``read_status`` replaces it with the sim
#: state machine's actual mode code so the dashboard's Mode field tracks reality.
_SIM_STATUS = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)

#: ``flexivrdk.Mode`` values (RDK 1.8.0) for the modes the sim state machine can
#: report — the same hard-coded-over-import tradeoff as :data:`_SIM_STATUS`.
_SIM_MODE_CODES = {
    "IDLE": 1.0,
    "NRT_JOINT_IMPEDANCE": 4.0,
    "NRT_CARTESIAN_MOTION_FORCE": 10.0,
}


def _rdk_mode_code(name: str) -> float:
    """``flexivrdk.Mode`` value for ``name``: SDK when present, else the 1.8.0 table.

    An unknown name maps to 0.0 (``UNKNOWN``) — the dashboard then shows the raw
    label instead of a fabricated mode.
    """
    try:
        import flexivrdk

        return float(getattr(flexivrdk.Mode, name).value)
    except Exception:  # noqa: BLE001 - no wheel / unknown future mode name
        return _SIM_MODE_CODES.get(name, 0.0)


class SafetyHalt(RuntimeError):
    """Raised by the control send path when a safety gate trips; the caller halts."""


def resolve_and_clip_joint_target(
    desired_q, reference_q, q_min, q_max
) -> np.ndarray:
    """Resolve onto the branch nearest the follower, then software-clip it.

    Leader encoders may report arbitrary multi-turn angles. Canonicalize each input
    modulo ``2*pi`` only here, at the follower boundary, then choose the equivalent
    branch nearest ``reference_q`` without searching for a different in-limit
    branch. Finally saturate that continuous branch to the live RDK limits. This is
    important at a limit: selecting some other equivalent branch merely because it
    is in range can turn a small outward motion into a nearly ``2*pi`` command jump.
    Exact positive half turns retain their sign so the tie is deterministic.
    """
    desired = np.asarray(desired_q, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference_q, dtype=np.float64).reshape(-1)
    lower = np.asarray(q_min, dtype=np.float64).reshape(-1)
    upper = np.asarray(q_max, dtype=np.float64).reshape(-1)
    if not (desired.shape == reference.shape == lower.shape == upper.shape):
        raise ValueError(
            "joint target, reference, and limit arrays must have identical shapes"
        )
    values = (desired, reference, lower, upper)
    if not all(np.all(np.isfinite(value)) for value in values):
        raise ValueError("joint target, reference, and limits must be finite")
    if np.any(lower > upper):
        raise ValueError("joint lower limits must not exceed upper limits")

    two_pi = 2.0 * np.pi
    canonical = np.remainder(desired + np.pi, two_pi) - np.pi
    positive_half_turn = np.isclose(
        canonical, -np.pi, rtol=0.0, atol=8.0 * np.finfo(np.float64).eps
    ) & (desired > 0.0)
    canonical[positive_half_turn] = np.pi
    turn_delta = (reference - canonical) / two_pi
    # Pick the strictly nearer branch, keeping the input branch on an exact tie.
    preferred_turns = np.copysign(
        np.ceil(np.abs(turn_delta) - 0.5), turn_delta
    )
    nearest_branch = canonical + preferred_turns * two_pi
    return np.clip(nearest_branch, lower, upper)


def _check_planned_target(desired_q, resolved, lower, upper):
    """Fail before sending if the follower would change a planned command."""
    desired = np.asarray(desired_q, dtype=float).reshape(-1)
    # Modulo arithmetic can introduce roundoff on the same branch.
    changed = (desired < lower) | (desired > upper) | (np.abs(resolved - desired) > 1e-12)
    if changed.any():
        i = int(np.flatnonzero(changed)[0])
        raise SafetyHalt(f"joint {i + 1} planned {desired[i]:.7f} rad, "
                         f"controller would send {resolved[i]:.7f} rad")


def _check_joint_tracking(target, reference, tolerance, kind):
    err = float(np.max(np.abs(target - np.asarray(reference, dtype=np.float64))))
    if err > tolerance:
        raise SafetyHalt(f"L-inf joint error {err:.3f} rad > tol {tolerance:.3f} ({kind})")


class FlexivSource:
    """Real ``flexivrdk`` (RDK 1.x) connection to one arm.

    One ``Robot`` connection per arm; ``read()`` returns that arm's flat
    ``RobotStates`` snapshot. Read-only until :meth:`enter_control` is called.
    """

    def __init__(
        self,
        serial: str,
        *,
        dof: int = 7,
        require_operational: bool = False,
        verbose: bool = False,
        connect_timeout_s: float = 30.0,
    ) -> None:
        self.serial = serial
        self.dof = dof
        self.require_operational = require_operational
        self.verbose = verbose
        self.connect_timeout_s = connect_timeout_s
        self._robot = None
        self._joint_q_min: np.ndarray | None = None
        self._joint_q_max: np.ndarray | None = None
        self._nominal_stiffness: list[float] | None = None
        self.applied_control: dict | None = None
        #: Integrated Cartesian target for eef_vel. Joint-delta accumulation happens
        #: once per policy step before the command reaches this source.
        self._control_target = None
        #: Gripper handle + cached mapping, set up lazily by :meth:`setup_gripper`
        #: when a control session actually carries a gripper channel.
        self._gripper = None
        #: ``init_on_start`` homing skipped by a read-only setup, still to be done.
        self._gripper_init_owed = False
        self._gripper_open_w: float = 0.0     # width [m] at normalized 0 (fully open)
        self._gripper_closed_w: float = 0.0   # width [m] at normalized 1 (fully closed)
        self._gripper_vel: float = 0.0        # Move velocity [m/s] (clamped to params)
        self._gripper_force: float = 0.0      # default Move force [N] (clamped to params)
        self._gripper_force_range = (0.0, 0.0)  # the gripper's [min_force, max_force]
        self._gripper_min_period_ns: int = 0  # throttle: 1 / move_rate_hz
        self._gripper_deadband: float = 0.0   # min normalized change to re-send
        self._gripper_last_val: float | None = None   # last commanded normalized value
        self._gripper_last_force: float | None = None  # force cap [N] of the last Move
        self._gripper_last_send_ns: int = 0

    def open(self) -> None:
        import flexivrdk  # imported in the child process only

        log.info("connecting to Flexiv %s", self.serial)
        robot = flexivrdk.Robot(self.serial, verbose=self.verbose)

        # Clear any standing fault so states stream cleanly.
        if robot.fault():
            log.warning("%s has a fault; attempting ClearFault()", self.serial)
            if not robot.ClearFault():
                raise RuntimeError(f"failed to clear fault on {self.serial}")

        deadline = time.monotonic() + self.connect_timeout_s
        while not robot.connected():
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.serial} did not connect in {self.connect_timeout_s}s")
            time.sleep(0.01)

        if self.require_operational and not robot.operational():
            # Enabling (releasing brakes) is a control action; only do it when
            # explicitly requested. (Reading states does not need it.)
            log.info("%s: Enable to reach operational state", self.serial)
            robot.Enable()
            while not robot.operational():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.serial} not operational in time")
                time.sleep(0.01)

        info = robot.info()
        q_min = np.asarray(info.q_min, dtype=np.float64).reshape(-1)
        q_max = np.asarray(info.q_max, dtype=np.float64).reshape(-1)
        if q_min.size != self.dof or q_max.size != self.dof:
            raise RuntimeError(
                f"{self.serial} reported {q_min.size}/{q_max.size} joint limits "
                f"for configured DoF {self.dof}"
            )
        if not np.all(np.isfinite(q_min)) or not np.all(np.isfinite(q_max)):
            raise RuntimeError(f"{self.serial} reported non-finite joint limits")
        if np.any(q_min > q_max):
            raise RuntimeError(f"{self.serial} reported inverted joint limits")

        self._joint_q_min = q_min
        self._joint_q_max = q_max
        self._nominal_stiffness = list(info.K_q_nom) if hasattr(info, "K_q_nom") else None
        self._robot = robot
        log.info("%s connected", self.serial)

    def _bounded_joint_target(self, desired_q, reference_q) -> np.ndarray:
        """Resolve the nearest continuous branch, then clip to this arm's limits."""
        if self._joint_q_min is None or self._joint_q_max is None:
            raise RuntimeError("joint limits are unavailable before the Flexiv source opens")
        return resolve_and_clip_joint_target(
            desired_q, reference_q, self._joint_q_min, self._joint_q_max
        )

    def joint_limits(self) -> np.ndarray:
        """Return live RDK limits as ``[q_min..., q_max...]`` for command planning."""
        if self._joint_q_min is None or self._joint_q_max is None:
            raise RuntimeError("joint limits are unavailable before the Flexiv source opens")
        return np.concatenate((self._joint_q_min, self._joint_q_max))

    def _block_outward_joint_velocity(self, q_d, dq_d) -> np.ndarray:
        """Zero feed-forward velocity that points farther past a saturated limit."""
        if self._joint_q_min is None or self._joint_q_max is None:
            raise RuntimeError("joint limits are unavailable before the Flexiv source opens")
        position = np.asarray(q_d, dtype=np.float64).reshape(-1)
        velocity = np.asarray(dq_d, dtype=np.float64).reshape(-1).copy()
        if position.shape != velocity.shape:
            raise ValueError("joint position and velocity targets must have identical shapes")
        outward = ((position <= self._joint_q_min) & (velocity < 0.0)) | (
            (position >= self._joint_q_max) & (velocity > 0.0)
        )
        velocity[outward] = 0.0
        return velocity

    def read(self):
        """Return this arm's ``RobotStates`` snapshot.

        RDK 1.x ``states()`` returns a single flat ``RobotStates`` for the connected
        arm (one ``Robot`` connection per arm), not a dict keyed by joint group.
        """
        return self._robot.states()

    def read_status(self) -> np.ndarray:
        """Operational state, E-stop, servo state, and actual RDK mode.

        Read from the ``Robot`` object (not ``RobotStates``): ``operational_status()``
        returns a ``flexivrdk.OperationalStatus`` enum whose ``.value`` the dashboard
        maps back to a friendly label, and ``estop_released()`` is the *inverse* of the
        ``estop_pressed`` flag the stream carries. Available whenever connected — the
        arm need not be enabled/operational (read-only runs report e.g. ``NOT_ENABLED``).
        """
        return np.array(
            [
                float(self._robot.operational_status().value),
                float(not self._robot.estop_released()),
                float(self._robot.operational()),
                float(self._robot.mode().value),
            ],
            dtype=np.float64,
        )

    # -- control half (write path) --------------------------------------------
    #
    # All flexivrdk calls below are the verified 1.8.0 forms (flat API; one Robot
    # per arm): Enable() enables; states()/primitive_states() are flat; the joint
    # send is SendJointPosition(q_d, dq_d, dq_max, ddq_max) and the cartesian send is
    # SendCartesianMotionForce(pose, wrench, velocity, max_lin_vel, max_ang_vel,
    # max_lin_acc, max_ang_acc); setters take no joint-group arg. Joint commands
    # use the bounded NRT impedance motion generator exclusively.

    def fault(self) -> bool:
        return bool(self._robot.fault())

    def fault_reason(self) -> str | None:
        """Name why the robot cannot be controlled, or None when nothing is wrong.

        RDK 1.8 exposes no per-fault detail, so this names the E-stop or the
        robot's operational status (e.g. ``minor fault``) while faulted.
        Never raises: it is read on the stop path.
        """
        robot = getattr(self, "_robot", None)
        if robot is None:
            return None
        try:
            if not robot.estop_released():
                return "E-stop pressed"
            if not robot.fault():
                return None
            status = robot.operational_status().name.replace("_", " ").lower()
        except Exception:  # noqa: BLE001 - diagnostics must not affect the stop
            return "robot fault"
        return f"robot fault ({status})"

    def stop(self) -> None:
        """Blocking stop → IDLE. Safe to call from teardown."""
        if self._robot is not None:
            self._robot.Stop()

    def enter_control(self) -> None:
        """Clear faults, enable the robot, and wait until operational (no mode yet)."""
        robot = self._robot
        if robot.fault():
            log.warning("%s: clearing fault before control", self.serial)
            if not robot.ClearFault():
                raise RuntimeError(f"failed to clear fault on {self.serial}")
        log.info("%s: Enable for control", self.serial)
        robot.Enable()
        deadline = time.monotonic() + self.connect_timeout_s
        while not robot.operational():
            if time.monotonic() > deadline:
                raise TimeoutError(f"{self.serial} not operational in time")
            time.sleep(0.01)

    def zero_ft_sensor(self, tool_name: str, *, abort, ready) -> tuple[float, float]:
        """Tare an unloaded wrist and return the before/after rest force in N.

        The operator must confirm no contact. A stationary load is indistinguishable
        from bias here. ``abort()`` pumps telemetry and checks cancellation. ``ready()``
        waits for the peer arm's preflight and raises if the pair cannot proceed.
        """
        import flexivrdk

        robot = self._robot
        mode = flexivrdk.Mode

        def check() -> None:
            if abort():
                raise RuntimeError("force zeroing cancelled")
            if not robot.connected():
                raise RuntimeError("robot disconnected")
            if reason := self.fault_reason():
                raise RuntimeError(reason)

        check()
        if robot.mode() != mode.IDLE:
            raise RuntimeError("force zeroing requires IDLE")
        if not robot.info().has_FT_sensor:
            raise RuntimeError("no wrist F/T sensor")
        tool = flexivrdk.Tool(robot)
        if not tool_name or tool.name() != tool_name:
            raise RuntimeError(f"configured tool {tool_name!r} must already be active")

        # Robot clocks need not agree with the host. Require advancing RDK
        # timestamps, allowing a brief duplicate while waiting for a new packet.
        previous_stamp = tuple(self.read().timestamp)
        start_width = None

        def sample(*, idle: bool = False) -> np.ndarray:
            nonlocal previous_stamp, start_width
            deadline = time.monotonic() + 0.1
            while True:
                check()
                if idle and robot.mode() != mode.IDLE:
                    raise RuntimeError("robot left IDLE before force zeroing")
                if not idle and (
                    not robot.operational() or robot.mode() != mode.NRT_PRIMITIVE_EXECUTION
                ):
                    raise RuntimeError("robot left primitive mode during force zeroing")
                rs = self.read()
                stamp = tuple(rs.timestamp)
                if stamp > previous_stamp:
                    previous_stamp = stamp
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("stale robot states during force zeroing")
                time.sleep(0.005)
            dq = np.asarray(rs.dq, dtype=float)
            wrench = np.asarray(rs.ext_wrench_in_world, dtype=float)
            raw = np.asarray(rs.ft_sensor_raw, dtype=float)
            if (
                dq.shape != (self.dof,) or wrench.shape != (6,) or raw.shape != (6,)
                or not np.isfinite(dq).all() or not np.isfinite([raw, wrench]).all()
            ):
                raise RuntimeError("invalid joint speed or F/T reading")
            # Same stationary criterion as flexiv_payload_calibrate.py.
            if np.max(np.abs(dq)) > 0.02:
                raise RuntimeError("arm is moving during force zeroing")
            # An earlier manual jaw command can outlive its queue entry. The
            # GN01 can report is_moving continuously even at a fixed width.
            gripper = self.read_gripper_state()
            if gripper is not None:
                width = float(gripper[0])
                if start_width is None:
                    start_width = width
                if not np.isfinite(width) or abs(width - start_width) > 0.001:
                    raise RuntimeError("gripper width is unstable during force zeroing")
            return wrench[:3]

        def rest_force() -> float:
            samples = []
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline or len(samples) < 5:
                samples.append(sample())
                time.sleep(0.005)
            return float(np.linalg.norm(np.median(samples, axis=0)))

        sample(idle=True)
        try:
            # enter_control() clears faults and ensure_tool() may switch tools.
            # Neither recovery action belongs to a tare.
            if not robot.operational():
                robot.Enable()
                deadline = time.monotonic() + self.connect_timeout_s
                while not robot.operational():
                    check()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("robot did not become operational")
                    time.sleep(0.01)
                sample(idle=True)
            robot.SwitchMode(mode.NRT_PRIMITIVE_EXECUTION)
            rest_force()
            ready()
            # The peer may have taken several seconds to enable. Check a full
            # stationary window again and measure the baseline after the wait.
            before = rest_force()
            if tool.name() != tool_name:
                raise RuntimeError("active tool changed during force zeroing")
            sample()  # Recheck cancellation, health and motion after the peer wait.
            robot.ExecutePrimitive("ZeroFTSensor", {})
            deadline = time.monotonic() + 10.0
            while True:
                sample()
                if int(robot.primitive_states().get("terminated", 0)) == 1:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("ZeroFTSensor did not finish in time")
                time.sleep(0.01)
            return before, rest_force()
        finally:
            self.stop()

    def ensure_tool(self, name: str) -> None:
        """Select and verify ``name`` in IDLE before a control session starts.

        The configured profile lives on the robot (managed by Flexiv Elements)
        and supplies both payload dynamics and TCP. An empty name explicitly
        opts out. Any configured-name, switch, verification, or parameter error
        propagates so the caller fails closed before issuing a motion command.
        """
        if not name:
            return

        import flexivrdk

        robot = self._robot
        tool = flexivrdk.Tool(robot)
        if robot.mode() != flexivrdk.Mode.IDLE:
            log.info("%s: entering IDLE before tool verification", self.serial)
            robot.SwitchMode(flexivrdk.Mode.IDLE)
        previous = tool.name()
        if previous != name:
            if not tool.exist(name):
                available = tool.list()
                raise RuntimeError(
                    f"{self.serial}: configured tool {name!r} does not exist; "
                    f"available tools: {available}"
                )
            log.info(
                "%s: switching active tool %r -> %r", self.serial, previous, name
            )
            tool.Switch(name)
            active = tool.name()
        else:
            # ``name()`` already proves this existing profile is active; avoid an
            # unnecessary second blocking round trip in the common startup case.
            active = previous
        if active != name:
            raise RuntimeError(
                f"{self.serial}: tool verification failed: requested {name!r}, "
                f"robot reports {active!r}"
            )

        params = tool.params()
        values = np.asarray(
            [params.mass, *params.CoM, *params.inertia, *params.tcp_location],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(values)) or float(params.mass) < 0.0:
            raise RuntimeError(
                f"{self.serial}: active tool {name!r} has invalid payload/TCP parameters"
            )
        log.info(
            "%s: active tool %r verified (%s; mass=%.6g kg, CoM=%s, inertia=%s, TCP=%s)",
            self.serial,
            active,
            "unchanged" if previous == name else "switched",
            float(params.mass),
            list(params.CoM),
            list(params.inertia),
            list(params.tcp_location),
        )

    def start_control(
        self,
        ctrl_cfg,
        coeffs,
        first_fields: dict,
        rs,
        abort=None,
    ) -> bool:
        """Switch into the control mode, bootstrap to the first target, apply coeffs.

        ``first_fields`` is the first setpoint already split into named fields (see
        :func:`~dual_flexiv_control.control.slice_streamed`); ``rs`` is the current
        ``RobotStates`` (for bootstrap/pose initialisation). ``abort`` is an optional
        predicate polled during the (possibly multi-second) MoveJ bootstrap so a STOP
        or shutdown can interrupt it; returns ``False`` if the bootstrap was aborted.
        """
        import flexivrdk

        robot, mode = self._robot, flexivrdk.Mode
        kind = ctrl_cfg.kind

        if kind in ("qpos", "delta_qpos"):
            if ctrl_cfg.mode != "NRT_JOINT_IMPEDANCE":
                raise ValueError(
                    f"joint control requires NRT_JOINT_IMPEDANCE, got {ctrl_cfg.mode!r}"
                )
            # Every joint action space reaches this boundary as an absolute q_d.
            q_d = self._bounded_joint_target(first_fields["q_d"], rs.q)
            if not self._bootstrap_movej(q_d, abort):
                return False
            robot.SwitchMode(mode.NRT_JOINT_IMPEDANCE)
        elif kind in ("end_effector", "eef_vel", "force"):
            robot.SwitchMode(mode.NRT_CARTESIAN_MOTION_FORCE)
            # eef_vel integrates pose from the measured TCP pose; pose kinds track it.
            self._control_target = np.asarray(rs.tcp_pose, dtype=np.float64).copy()
        else:
            raise ValueError(f"unknown control kind {kind!r}")

        self._apply_coeffs(ctrl_cfg, coeffs)
        return True

    def reconfigure_control(self, ctrl_cfg, coeffs, *, switch_mode: bool) -> None:
        """Change an active eval controller in place, without bootstrapping a MoveJ."""
        import flexivrdk

        robot = self._robot
        if ctrl_cfg.kind == "force":
            nominal = np.asarray(robot.info().K_x_nom)
            if (nominal.shape != (6,) or not np.isfinite(nominal).all()
                    or np.any(nominal < ctrl_cfg.cartesian_impedance.K_x)):
                raise SafetyHalt("Cartesian stiffness exceeds this arm's nominal stiffness")
            if switch_mode:
                # RDK 1.8 only allows selecting active force control while IDLE.
                robot.Stop()
                robot.SetPassiveForceControl(False)
        if switch_mode:
            robot.SwitchMode(getattr(flexivrdk.Mode, ctrl_cfg.mode))
        self._apply_coeffs(ctrl_cfg, coeffs)

    def _bootstrap_movej(self, q_d_rad: np.ndarray, abort=None) -> bool:
        """Drive smoothly to ``q_d`` (rad) via the MoveJ primitive (RDK 1.x flat form).

        Returns ``True`` on reaching the target, ``False`` if ``abort()`` fired mid-move
        (the caller then routes to a clean ``Stop()`` via teardown).
        """
        import flexivrdk

        robot, mode = self._robot, flexivrdk.Mode
        robot.SwitchMode(mode.NRT_PRIMITIVE_EXECUTION)
        robot.ExecutePrimitive(
            "MoveJ",
            {"target": flexivrdk.JPos(np.degrees(q_d_rad).tolist())},   # JPos q_m takes DEGREES
            block_until_started=True,
        )
        while True:
            if abort is not None and abort():
                log.info("%s: MoveJ bootstrap aborted", self.serial)
                return False
            # 1.x primitive_states() is a FLAT dict {str: value}; reachedTarget is int 1/0.
            if int(robot.primitive_states().get("reachedTarget", 0)) == 1:
                return True
            time.sleep(0.05)

    def _apply_coeffs(self, ctrl_cfg, coeffs) -> None:
        """Apply the coefficient setters valid for the active mode (after SwitchMode).

        RDK 1.x setters take no joint-group argument (one Robot per arm).
        """
        import flexivrdk

        self.applied_control = None
        robot = self._robot
        if ctrl_cfg.mode == "NRT_CARTESIAN_MOTION_FORCE":
            applied = {
                "max_linear_vel": coeffs.max_linear_vel,
                "max_angular_vel": coeffs.max_angular_vel,
                "max_linear_acc": coeffs.max_linear_acc,
                "max_angular_acc": coeffs.max_angular_acc,
            }
            if ctrl_cfg.cartesian_impedance is not None:
                imp = ctrl_cfg.cartesian_impedance
                robot.SetCartesianImpedance(imp.K_x, imp.Z_x)
                applied.update(K_x=list(imp.K_x), Z_x=list(imp.Z_x))
            if coeffs.max_contact_wrench is not None:
                robot.SetMaxContactWrench(coeffs.max_contact_wrench)
                applied["max_contact_wrench"] = list(coeffs.max_contact_wrench)
            if coeffs.null_space_posture is not None:
                robot.SetNullSpacePosture(coeffs.null_space_posture)
                applied["null_space_posture"] = list(coeffs.null_space_posture)
            if ctrl_cfg.force_control_axes is not None:
                mlv = ctrl_cfg.force_axis_max_linear_vel or [1.0, 1.0, 1.0]
                robot.SetForceControlAxis(ctrl_cfg.force_control_axes, mlv)
                applied.update(force_control_axes=list(ctrl_cfg.force_control_axes),
                               force_axis_max_linear_vel=list(mlv))
            if ctrl_cfg.force_control_frame is not None:
                coord = getattr(flexivrdk.CoordType, ctrl_cfg.force_control_frame.root_coord)
                robot.SetForceControlFrame(coord, ctrl_cfg.force_control_frame.T_in_root)
                applied["force_control_frame"] = {
                    "root_coord": ctrl_cfg.force_control_frame.root_coord,
                    "T_in_root": list(ctrl_cfg.force_control_frame.T_in_root),
                }
        elif ctrl_cfg.mode == "NRT_JOINT_IMPEDANCE":
            imp = ctrl_cfg.joint_impedance
            if imp is None:
                raise ValueError("NRT_JOINT_IMPEDANCE requires joint_impedance")
            scale = float(coeffs.joint_stiffness_scale)
            if not 0.0 < scale <= 1.0:
                raise ValueError(
                    f"joint_stiffness_scale must be in (0, 1], got {scale}"
                )
            if imp.K_q_fraction is not None:
                # Fraction of THIS robot's own nominal stiffness, read live —
                # avoids hard-coding an absolute Nm/rad guess per arm model.
                nom = list(robot.info().K_q_nom)
                K_q = [
                    scale * float(imp.K_q_fraction) * float(k) for k in nom
                ]
            else:
                nom = self._nominal_stiffness
                K_q = [scale * float(k) for k in imp.K_q]
            robot.SetJointImpedance(K_q, imp.Z_q)
            applied = {
                "K_q_nom": nom, "K_q": K_q, "Z_q": list(imp.Z_q),
                "max_joint_vel": coeffs.max_joint_vel,
                "max_joint_acc": coeffs.max_joint_acc,
            }
        else:
            raise ValueError(f"unsupported control mode {ctrl_cfg.mode!r}")
        self.applied_control = {
            "backend": "python", "timestamp_ns": time.monotonic_ns(), **applied,
        }

    def send_control(
        self, ctrl_cfg, coeffs, fields: dict, rs, dt: float,
        *, safety_check: bool = False, tolerance: float = 0.5, planned: bool = False,
    ) -> np.ndarray | None:
        """Build and send one command for the active kind (verified 1.8.0 flat forms).

        For joint kinds the L-inf safety gate is evaluated against the effective
        absolute ``q_d``. delta_qpos has already been accumulated and filtered at the
        policy timestep before reaching this controller boundary. Planned commands
        always enforce tracking and reject any wrap or clip of the requested sample.
        """
        robot = self._robot
        kind = ctrl_cfg.kind

        if kind in ("qpos", "delta_qpos"):
            dof = self.dof
            q_d = self._bounded_joint_target(fields["q_d"], rs.q)
            dq_d = np.asarray(fields.get("dq_d", np.zeros(dof)), dtype=np.float64)
            dq_d = self._block_outward_joint_velocity(q_d, dq_d)
            if planned:
                _check_planned_target(fields["q_d"], q_d, self._joint_q_min, self._joint_q_max)
            if safety_check or planned:
                _check_joint_tracking(q_d, rs.q, tolerance, kind)
            dq_max = [float(coeffs.max_joint_vel)] * dof
            ddq_max = [float(coeffs.max_joint_acc)] * dof
            # 1.8 flat form: SendJointPosition(positions, velocities, max_vel, max_acc).
            robot.SendJointPosition(q_d.tolist(), dq_d.tolist(), dq_max, ddq_max)
            return q_d.copy()
        else:  # cartesian kinds
            if kind == "eef_vel":
                twist = np.asarray(fields["twist_d"], dtype=np.float64)
                self._control_target = _integrate_pose(self._control_target, twist, dt)
                pose_d = self._control_target
                wrench_d = np.zeros(6)
                twist_d = twist
            elif kind == "end_effector":
                pose_d = np.asarray(fields["pose_d"], dtype=np.float64)
                twist_d = np.asarray(fields.get("twist_d", np.zeros(6)), dtype=np.float64)
                wrench_d = np.zeros(6)
            else:  # force
                pose_d = np.asarray(fields.get("pose_d", self._control_target), dtype=np.float64)
                wrench_d = np.asarray(fields["wrench_d"], dtype=np.float64)
                twist_d = np.zeros(6)
            # 1.8 flat form: SendCartesianMotionForce(pose, wrench, velocity,
            # max_linear_vel, max_angular_vel, max_linear_acc, max_angular_acc).
            robot.SendCartesianMotionForce(
                pose_d.tolist(), wrench_d.tolist(), twist_d.tolist(),
                float(coeffs.max_linear_vel), float(coeffs.max_angular_vel),
                float(coeffs.max_linear_acc), float(coeffs.max_angular_acc),
            )
            return None

    # -- gripper (optional; normalized target from teleop or policy eval) -------
    #
    # flexivrdk 1.8 Gripper (verified against the installed wheel): Gripper(robot),
    # Enable(name), Init() (homing), Move(width_m, velocity_m_s, force_N), Stop(),
    # params() -> GripperParams(min/max width|vel|force, name), states() ->
    # GripperStates(width, force, is_moving). One gripper per robot connection.

    @property
    def gripper_ready(self) -> bool:
        return self._gripper is not None

    def setup_gripper(self, cfg, *, home: bool = False, read_only: bool = False) -> bool:
        """Enable the gripper, optionally home it, and cache the width mapping.

        ``read_only=True`` is the idle node asking only to read the measured
        width: the gripper is enabled as a device and its parameters read, and
        nothing is commanded: no ``Init`` even with ``cfg.init_on_start`` (that
        homing is owed, and done by the next ordinary setup), and a failure is
        reported quietly so the caller can try again later.

        Idempotent unless ``home=True``: a second ordinary setup is a no-op, while
        an explicit home request always calls ``Init`` on the existing handle. A
        disabled gripper or an empty ``cfg.name`` leaves the gripper untouched and
        returns False (logged once) — actuation then stays off for the session.
        ``cfg`` is the arm's :class:`~dual_flexiv_control.configs.GripperCfg`.
        ``Init`` is blocking, so callers only request it outside the hot loop.
        """
        import flexivrdk

        if self._gripper is not None:
            owed = self._gripper_init_owed and not read_only
            if home or owed:
                try:
                    log.info(
                        "%s: %s initializing (homing) gripper %r",
                        self.serial,
                        "explicitly" if home else "now (init_on_start)",
                        cfg.name,
                    )
                    self._gripper.Init()
                    self._gripper_init_owed = False
                    self._gripper_last_val = None
                    self._gripper_last_send_ns = 0
                except Exception as exc:  # noqa: BLE001 - gripper failure is non-critical
                    log.error("%s: gripper %r homing failed (%s)", self.serial, cfg.name, exc)
                    return False
            return True
        if not cfg.enabled or not cfg.name:
            log.warning(
                "%s: gripper channel present but %s — not actuating the gripper",
                self.serial,
                "gripper.enabled=false" if not cfg.enabled else "gripper.name is empty",
            )
            return False
        # Enable/Init/params talk to the gripper device: a wrong `name` (or an
        # unconfigured / faulted gripper) raises here. Degrade to "gripper off" and
        # keep the arm running rather than crashing the control session over it.
        try:
            gripper = flexivrdk.Gripper(self._robot)
            log.info("%s: enabling gripper %r", self.serial, cfg.name)
            gripper.Enable(cfg.name)
            if home or (cfg.init_on_start and not read_only):
                log.info("%s: initializing (homing) gripper %r", self.serial, cfg.name)
                gripper.Init()
            params = gripper.params()
        except Exception as exc:  # noqa: BLE001 - a bad gripper must not stop the arm
            if read_only:
                log.info("%s: gripper %r cannot be read yet (%s)", self.serial, cfg.name, exc)
                return False
            log.error(
                "%s: gripper %r setup failed (%s); not actuating the gripper. Check "
                "gripper.name matches the device configured in Flexiv Elements Studio.",
                self.serial, cfg.name, exc,
            )
            return False
        # Physical widths mapped from normalized 0 (open) / 1 (closed): the gripper's
        # own reported travel by default, overridable per rig.
        self._gripper_open_w = (
            float(cfg.open_width) if cfg.open_width is not None else float(params.max_width)
        )
        self._gripper_closed_w = (
            float(cfg.closed_width) if cfg.closed_width is not None else float(params.min_width)
        )
        # Clamp the requested Move velocity/force into the gripper's valid range.
        self._gripper_vel = float(np.clip(cfg.velocity, params.min_vel, params.max_vel))
        self._gripper_force_range = (float(params.min_force), float(params.max_force))
        self._gripper_force = float(np.clip(cfg.force, *self._gripper_force_range))
        self._gripper_min_period_ns = int(1e9 / max(1e-3, cfg.move_rate_hz))
        self._gripper_deadband = float(cfg.deadband)
        self._gripper_last_val = None
        self._gripper_last_force = None
        self._gripper_last_send_ns = 0
        self._gripper_init_owed = bool(cfg.init_on_start and read_only and not home)
        self._gripper = gripper
        log.info(
            "%s: gripper ready (open=%.4f m, closed=%.4f m, vel=%.3f m/s, force=%.1f N)",
            self.serial, self._gripper_open_w, self._gripper_closed_w,
            self._gripper_vel, self._gripper_force,
        )
        return True

    def gripper_force_limit(self, force_n: float | None) -> float:
        """The ``Move`` force [N] for a requested cap: the configured force when
        ``force_n`` is None or not finite, else ``force_n`` clamped to the
        gripper's own ``[min_force, max_force]``."""
        if force_n is None or not np.isfinite(force_n):
            return self._gripper_force
        return float(np.clip(float(force_n), *self._gripper_force_range))

    def send_gripper(self, value: float, now_ns: int | None = None,
                     force_n: float | None = None) -> None:
        """Drive the gripper toward normalized ``value`` (0=open, 1=closed).

        ``force_n`` caps the grip force [N] (RDK ``Move`` force limit): the
        fingers stop pushing at it, so closing on an object squeezes it with that
        force. None (or NaN) uses ``GripperCfg.force``; any value is clamped to
        the gripper's reported range.

        No-op until :meth:`setup_gripper` has run. Throttled to ``move_rate_hz`` and
        gated by ``deadband`` (against the last *sent* value) so the loop's high tick
        rate doesn't flood the gripper with ``Move`` commands or dither it. A
        changed force cap re-sends even inside the deadband.
        """
        if self._gripper is None:
            return
        value = float(np.clip(value, 0.0, 1.0))
        force = self.gripper_force_limit(force_n)
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if self._gripper_last_val is not None:
            # After the first command: throttle to move_rate_hz and ignore sub-deadband
            # jitter. The very first command always sends, so the gripper snaps to the
            # leader's current position at session start regardless of timing.
            if now_ns - self._gripper_last_send_ns < self._gripper_min_period_ns:
                return  # never exceed move_rate_hz
            same_force = (self._gripper_last_force is not None
                          and abs(force - self._gripper_last_force) < GRIPPER_FORCE_DEADBAND_N)
            if abs(value - self._gripper_last_val) < self._gripper_deadband and same_force:
                return  # no meaningful change since the last command
        width = self._gripper_open_w + value * (self._gripper_closed_w - self._gripper_open_w)
        self._gripper.Move(float(width), self._gripper_vel, force)
        self._gripper_last_val = value
        self._gripper_last_force = force
        self._gripper_last_send_ns = now_ns

    def read_gripper_state(self) -> np.ndarray | None:
        """Measured ``[width_m, force_N, is_moving]``, or None before setup."""
        if self._gripper is None:
            return None
        state = self._gripper.states()
        return np.asarray(
            [float(state.width), float(state.force), float(bool(state.is_moving))],
            dtype=np.float64,
        )

    def stop_gripper(self) -> None:
        """Best-effort ``Stop`` of the gripper (teardown); never raises."""
        if self._gripper is None:
            return
        try:
            self._gripper.Stop()
        except Exception:  # noqa: BLE001 - teardown must not raise
            log.exception("%s: error stopping gripper", self.serial)
        self._gripper = None
        self._gripper_last_val = None

    def close(self) -> None:
        # We never took control, so there is nothing to stop. Drop the handle;
        # the RDK client shuts down its services when garbage collected.
        self.stop_gripper()
        self._robot = None
        self._control_target = None


class FakeFlexivSource:
    """Synthetic states for hardware-free runs. Same shape as ``RobotStates``."""

    def __init__(self, serial: str, *, dof: int = 7, seed: int = 0, idle_hold=None) -> None:
        self.serial = serial
        self._idle_hold = idle_hold
        self._holding = False
        self.dof = dof
        self._t0 = time.monotonic()
        self._rng = np.random.default_rng(seed)
        self._phase = self._rng.uniform(0, 2 * math.pi, size=dof)
        # Control sim state: when controlling, telemetry tracks the last command so
        # the L-inf safety gate passes and the full loop is exercised hardware-free.
        self._ctrl = False
        #: Actual mode of the sim state machine (a ``flexivrdk.Mode`` value): IDLE
        #: outside control sessions, the mode ``start_control`` switched into while
        #: one is active — mirroring what a real Rizon reports via ``robot.mode()``.
        self._mode_code = _rdk_mode_code("IDLE")
        self._tracked_q = None
        self._tracked_pose = None
        self._control_target = None
        # Simulation has no RDK ``RobotInfo``. Use one-turn generic revolute
        # limits so it still exercises the same follower-boundary branch resolver.
        self._joint_q_min = np.full(dof, -np.pi, dtype=np.float64)
        self._joint_q_max = np.full(dof, np.pi, dtype=np.float64)
        self.last_command = None   # introspection hook for tests
        self.active_tool_name = "Flange"  # selected Elements tool profile
        #: Gripper sim state (no hardware): whether setup ran + last normalized value.
        self._gripper_ready = False
        self.last_gripper: float | None = None   # introspection hook for tests
        self.last_gripper_force: float | None = None  # force cap [N] last asked for
        self._gripper_force = 0.0                # GripperCfg.force (no clamp in sim)
        self.gripper_home_count = 0              # explicit/legacy home requests
        self._gripper_open_w = 0.1
        self._gripper_closed_w = 0.0
        self._gripper_width = self._gripper_open_w
        # A simulated table (real2sim.tower_world) gives this arm its start pose
        # and, for the arm whose jaw it models, the measured jaw state.
        self._world_q = None
        self._world_state = None
        from ...real2sim import tower_world

        if tower_world.spec_path() is not None:
            spec = tower_world.load_spec()
            arm = spec.get("arms", {}).get(serial)
            if arm is not None:
                self._world_q = np.asarray(arm["q"], dtype=np.float64)
                if arm.get("jaw"):
                    self._world_state = tower_world.open_state(spec)

    def open(self) -> None:
        self._t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self._t0
        dof = self.dof
        # With a simulated table the idle arm rests at its start pose instead of
        # playing the sine wave, which would sweep the fingertips through the blocks.
        hold = self._world_q is not None or (self._idle_hold is not None and self._idle_hold.is_set())
        if hold and not self._holding:
            self._tracked_q = 0.5 * np.sin(t + self._phase) if self._world_q is None else self._world_q.copy()
        self._holding = hold
        if (self._ctrl or hold) and self._tracked_q is not None:
            # Track the last commanded joint target (+ tiny noise) and pose.
            q = np.asarray(self._tracked_q, dtype=np.float64) + 1e-4 * np.sin(t + self._phase)
            dq = np.zeros(dof)
            tau = np.zeros(dof)
            tau_ext = np.zeros(dof)
            tau_interact = np.zeros(dof)
            tcp_pose = (
                np.asarray(self._tracked_pose, dtype=np.float64)
                if self._tracked_pose is not None
                else np.array([0.5, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0])
            )
            tcp_vel = np.zeros(6)
            wrench = np.zeros(6)
            return SimpleNamespace(
                timestamp=(int(t), int((t % 1.0) * 1e9)),
                q=q, theta=q.copy(), dq=dq, dtheta=dq.copy(),
                tau=tau, tau_des=np.zeros(dof), tau_dot=np.zeros(dof),
                tau_ext=tau_ext,
                tau_interact=tau_interact,
                temperature=np.full(dof, 25.0),
                tcp_pose=tcp_pose, tcp_vel=tcp_vel, flange_pose=tcp_pose.copy(),
                ft_sensor_raw=wrench,
                ext_wrench_in_tcp=wrench, ext_wrench_in_world=wrench,
                ext_wrench_in_tcp_raw=wrench,
                ext_wrench_in_world_raw=wrench,
            )
        q = 0.5 * np.sin(t + self._phase)
        dq = 0.5 * np.cos(t + self._phase)
        tau = 2.0 * np.sin(0.5 * t + self._phase)
        tau_ext = 0.75 * np.sin(0.8 * t + self._phase)
        tau_interact = 0.5 * np.sin(0.9 * t + self._phase)
        # TCP pose: small circular motion + identity-ish quaternion.
        pos = np.array([0.5 + 0.05 * math.sin(t), 0.05 * math.cos(t), 0.4])
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        tcp_pose = np.concatenate([pos, quat])
        tcp_vel = np.array(
            [0.05 * math.cos(t), -0.05 * math.sin(t), 0.0, 0.0, 0.0, 0.0]
        )
        wrench = np.concatenate(
            [np.array([math.sin(t), math.cos(t), 0.5 * math.sin(2 * t)]), np.zeros(3)]
        )
        return SimpleNamespace(
            timestamp=(int(t), int((t % 1.0) * 1e9)),
            q=q,
            theta=np.asarray(q).copy(),
            dq=dq,
            dtheta=np.asarray(dq).copy(),
            tau=tau,
            tau_des=np.zeros(dof),
            tau_dot=np.zeros(dof),
            tau_ext=tau_ext,
            tau_interact=tau_interact,
            temperature=np.full(dof, 25.0),
            tcp_pose=tcp_pose,
            tcp_vel=tcp_vel,
            flange_pose=tcp_pose.copy(),
            ft_sensor_raw=wrench,
            ext_wrench_in_tcp=wrench,
            ext_wrench_in_world=wrench,
            ext_wrench_in_tcp_raw=wrench,
            ext_wrench_in_world_raw=wrench,
        )

    def read_status(self) -> np.ndarray:
        """Synthetic status: READY, E-stop clear, servo on, and the ACTUAL sim mode.

        The mode code follows the sim state machine exactly like a real Rizon's
        ``robot.mode()``: IDLE while idle, the mode ``start_control`` switched
        into while a control session is active — so the dashboard's Mode field
        reports reality in hardware-free runs too, not a constant IDLE.
        """
        out = _SIM_STATUS.copy()
        out[3] = self._mode_code
        return out

    # -- control half (no hardware; mirrors FlexivSource's contract) ----------

    def fault(self) -> bool:
        return False

    def stop(self) -> None:
        self._ctrl = False
        self._mode_code = _rdk_mode_code("IDLE")

    def enter_control(self) -> None:
        pass

    def ensure_tool(self, name: str) -> None:
        """Mirror successful verified tool selection for hardware-free runs."""
        if not name:
            return
        self._mode_code = _rdk_mode_code("IDLE")
        self.active_tool_name = name

    def _bounded_joint_target(self, desired_q, reference_q) -> np.ndarray:
        """Mirror the real follower's branch resolution and clipping in simulation."""
        return resolve_and_clip_joint_target(
            desired_q, reference_q, self._joint_q_min, self._joint_q_max
        )

    def joint_limits(self) -> np.ndarray:
        """Return the simulated follower limits in the real source's wire format."""
        return np.concatenate((self._joint_q_min, self._joint_q_max))

    def start_control(
        self,
        ctrl_cfg,
        coeffs,
        first_fields: dict,
        rs,
        abort=None,
    ) -> bool:
        self._ctrl = True
        kind = ctrl_cfg.kind
        if kind in ("qpos", "delta_qpos"):
            if ctrl_cfg.mode != "NRT_JOINT_IMPEDANCE":
                raise ValueError(
                    f"joint control requires NRT_JOINT_IMPEDANCE, got {ctrl_cfg.mode!r}"
                )
            self._tracked_q = self._bounded_joint_target(first_fields["q_d"], rs.q)
        else:  # cartesian kinds
            self._control_target = np.asarray(rs.tcp_pose, dtype=np.float64).copy()
            self._tracked_pose = self._control_target.copy()
            self._tracked_q = np.asarray(rs.q, dtype=np.float64).copy()
        # Mirror the real source: joint kinds use the one impedance path;
        # Cartesian kinds use NRT_CARTESIAN_MOTION_FORCE.
        self._mode_code = _rdk_mode_code(
            ctrl_cfg.mode if kind in ("qpos", "delta_qpos") else "NRT_CARTESIAN_MOTION_FORCE"
        )
        return True

    def reconfigure_control(self, ctrl_cfg, coeffs, *, switch_mode: bool) -> None:
        """Keep the measured hold during a simulated mode or coefficient change."""
        if switch_mode:
            self._mode_code = _rdk_mode_code(ctrl_cfg.mode)

    def send_control(
        self, ctrl_cfg, coeffs, fields: dict, rs, dt: float,
        *, safety_check: bool = False, tolerance: float = 0.5, planned: bool = False,
    ) -> np.ndarray | None:
        kind = ctrl_cfg.kind
        if kind in ("qpos", "delta_qpos"):
            q_d = self._bounded_joint_target(fields["q_d"], rs.q)
            if planned:
                _check_planned_target(fields["q_d"], q_d, self._joint_q_min, self._joint_q_max)
                _check_joint_tracking(q_d, rs.q, tolerance, kind)
            self._tracked_q = q_d
            effective_fields = dict(fields, q_d=self._tracked_q.copy())
        elif kind == "eef_vel":
            self._control_target = _integrate_pose(self._control_target, np.asarray(fields["twist_d"]), dt)
            self._tracked_pose = self._control_target.copy()
            effective_fields = dict(fields)
        elif kind == "end_effector":
            self._tracked_pose = np.asarray(fields["pose_d"], dtype=np.float64).copy()
            effective_fields = dict(fields)
        # force: pose tracks the motion target if present
        elif "pose_d" in fields:
            self._tracked_pose = np.asarray(fields["pose_d"], dtype=np.float64).copy()
            effective_fields = dict(fields)
        else:
            effective_fields = dict(fields)
        self.last_command = (
            ctrl_cfg.kind,
            {k: np.asarray(v) for k, v in effective_fields.items()},
        )
        if kind in ("qpos", "delta_qpos"):
            return self._tracked_q.copy()
        return None

    # -- gripper (no hardware; mirrors FlexivSource's contract) ---------------

    @property
    def gripper_ready(self) -> bool:
        return self._gripper_ready

    def setup_gripper(self, cfg, *, home: bool = False, read_only: bool = False) -> bool:
        """Mark the sim gripper ready when enabled + named (no hardware motion)."""
        if not cfg.enabled or not cfg.name:
            return False
        if self._gripper_ready:
            owed = getattr(self, "_gripper_init_owed", False) and not read_only
            if home or owed:
                self.gripper_home_count += 1
                self._gripper_init_owed = False
            if home:
                self.last_gripper = None
            return True
        self._gripper_open_w = float(cfg.open_width) if cfg.open_width is not None else 0.1
        self._gripper_closed_w = (
            float(cfg.closed_width) if cfg.closed_width is not None else 0.0
        )
        self._gripper_width = self._gripper_open_w
        self._gripper_force = float(cfg.force)
        self._gripper_ready = True
        self._gripper_init_owed = bool(cfg.init_on_start and read_only and not home)
        if home or (cfg.init_on_start and not read_only):
            self.gripper_home_count += 1
        return True

    def gripper_force_limit(self, force_n: float | None) -> float:
        """Configured force when ``force_n`` is None/NaN, else ``force_n`` (sim: no range)."""
        if force_n is None or not np.isfinite(force_n):
            return self._gripper_force
        return float(force_n)

    def send_gripper(self, value: float, now_ns: int | None = None,
                     force_n: float | None = None) -> None:
        """Record the latest normalized gripper target (clamped) and force cap."""
        if self._gripper_ready:
            self.last_gripper = float(np.clip(value, 0.0, 1.0))
            self.last_gripper_force = self.gripper_force_limit(force_n)
            self._gripper_width = self._gripper_open_w + self.last_gripper * (
                self._gripper_closed_w - self._gripper_open_w
            )
            if self._world_state is not None:
                self._world_state[0:2] = [self.last_gripper, self.last_gripper_force]

    def read_gripper_state(self) -> np.ndarray | None:
        """Synthetic measured state with the same units as the hardware source."""
        if not self._gripper_ready:
            return None
        if self._world_state is not None:
            return np.array(self._world_state[2:5], dtype=np.float64)
        return np.asarray([self._gripper_width, 0.0, 0.0], dtype=np.float64)

    def stop_gripper(self) -> None:
        self._gripper_ready = False

    def close(self) -> None:
        pass
