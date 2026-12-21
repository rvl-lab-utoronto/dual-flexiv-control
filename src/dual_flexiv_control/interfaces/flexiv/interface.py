"""The Flexiv interface node: one process per arm.

Read-only by default (``control_enabled=false``): it declares its proprio streams
and runs the base producer loop, publishing states and never touching the robot's
control. With ``control_enabled=true`` it also consumes the brain's control
channels. Simulation and non-joint control run in this process. Hardware joint
control hands the robot connection and the already-published stream segments to
the native RDK 1.8 NRT joint-impedance controller for the duration of the session.

A session-hosted arm is an **idle ↔ control state machine**:

* **IDLE** — connected read-only, publishing telemetry + status at ``arm.rate_hz``;
  the session's VIEWING mode. Explicit :class:`GripperCommand` messages may
  briefly actuate only the gripper at the operator's request.
* **CONTROL** — entered on an :class:`EnterControl` message (which carries the
  selected policy's controller plus the active phase's coefficients): attach the
  brain's channels, bootstrap to the first setpoint, then run either the Python
  controller or the native hardware-qpos controller. *Every* exit (STOP command, deadman,
  fault, safety halt, aborted bootstrap) routes through ``robot.Stop()`` back to
  IDLE. The published streams survive across control sessions; native sessions
  reconnect the Python read-only client after handing the robot back.

Two hosting modes select how sessions arrive: a **session queue** (``session_q``,
from the long-lived session daemon) delivers any number of :class:`EnterControl`
messages over the process's life; without one (the one-shot CLI), the node runs a
single control session with its spawn-time coefficients and then exits — exactly
the legacy ``runtime.phase=<p>`` behavior.
"""

from __future__ import annotations

import logging
import queue as queue_mod
import time
from dataclasses import dataclass
from dataclasses import field

import numpy as np

from ...configs import ArmCfg
from ...configs import ControlCfg
from ...configs import ControlCoeffsCfg
from ...configs import RuntimeCfg
from ...control import COMMAND
from ...control import SETPOINT
from ...control import CommandCursor
from ...control import CommandKind
from ...control import ControlCommand
from ...control import control_channel_name
from ...control import gripper_channel_name
from ...control import slice_streamed
from ...control.dynamic import APPLIED, APPLIED_DIM, REQUEST, REQUEST_DIM
from ...process import RateLimiter
from ...process import StreamProducerNode
from ...proprio import GRIPPER_STATE_DIM
from ...proprio import GRIPPER_STATE_RATE_HZ
from ...proprio import GRIPPER_STATE_SIGNAL
from ...proprio import streams_to_specs
from ...run_reports import arm_control_report
from ...run_reports import arm_fault_report
from ...run_reports import report_path
from ...run_reports import write_report
from ...streams.registry import AttachAborted
from ...streams.registry import StreamRegistry
from ...streams.ring import SharedRingBuffer
from ...streams.stream import StreamReader
from ...streams.stream import StreamWriter
from ...streams.spec import StreamSpec
from .dynamic import ControllerStopped, DynamicArm
from .force_zero import ZeroFTCommand
from .home import HomeCommand, move_home
from .model_service import ModelService
from .model_service import native_model_channel
from .models import FlexivModels
from .native_rt import controller_args
from .native_rt import find_controller
from .native_rt import require_dynamic_controller
from .native_rt import run_controller
from .source import FakeFlexivSource
from .source import FlexivSource
from .source import SafetyHalt
from .states import map_states

log = logging.getLogger(__name__)

#: Leaf name of the per-arm status stream the dashboard reads to tell "connected"
#: from "disconnected" (and to show operation mode + E-stop). Published as
#: ``"<side>/status"`` — the consumer counterpart is ``dashboard.arms.STATUS_STREAM``.
STATUS_SIGNAL = "status"
#: 5-vector ``[operational_status_code, estop_pressed, control_active,
#: servo_enabled, mode_code]``. The third
#: element is 1.0 while this arm is inside a control session (COLLECTION/EVAL) and
#: 0.0 while IDLE — the session supervisor watches it to detect an arm that dropped
#: out of control mid-run (fault/deadman/safety halt), and the dashboard shows it.
STATUS_DIM = 5
#: Refresh the (slow-changing) operation-mode/E-stop read at ~10 Hz regardless of the
#: telemetry/control loop rate: the RDK status calls are unnecessary at 200 Hz and
#: this keeps them off the hot control path's per-tick budget.
STATUS_RATE_HZ = 10.0
#: How long the idle node waits before trying again to enable a gripper it could
#: not read (the attempt blocks the telemetry tick while it is delivered).
GRIPPER_ATTACH_RETRY_S = 30.0
#: Static live-RDK limit vector ``[q_min..., q_max...]``. Collection consumes it
#: to resolve the nearest continuous branch and clip its episode-start ramp.
JOINT_LIMITS_SIGNAL = "joint_limits"

# Existing viewer contract. During collection the arm-side RDK process publishes
# the leader-commanded TCP pose here; eval owns the same phase-disjoint name for
# policy horizon visualization.
_COMMAND_EEF_STREAM = "eval/{side}/eef_horizon"
# Actual limit-resolved joint target sent at the follower boundary. Collection
# reads this phase-local stream for its action vector; raw leader telemetry stays
# on factr/<side> and factr/raw/<side>.
_COMMAND_Q_STREAM = "command/{side}/q_d"


def commanded_joint_stream_name(side: str) -> str:
    """Recording stream carrying the follower's effective joint command."""
    return _COMMAND_Q_STREAM.format(side=side)


def arm_stream_specs(side: str, arm) -> list[StreamSpec]:
    """Every stream one arm publishes: the one definition (also what the rig interface declares)."""
    # Proprio streams (from config) + the dashboard-facing status stream. The
    # latter is published like the camera streams: not part of the brain's
    # observation set, only the dashboard's connection/mode indicator reads it.
    specs = streams_to_specs(side, arm.streams)
    specs.append(
        StreamSpec(
            name=f"{side}/{STATUS_SIGNAL}",
            dim=STATUS_DIM,
            capacity=64,
            dtype="float64",
            rate_hz=STATUS_RATE_HZ,
        )
    )
    specs.append(
        StreamSpec(
            name=joint_limits_stream_name(side),
            dim=2 * arm.dof,
            capacity=4,
            dtype="float64",
            rate_hz=1.0,
        )
    )
    if arm.gripper.enabled:
        specs.append(
            StreamSpec(
                name=f"{side}/{GRIPPER_STATE_SIGNAL}",
                dim=GRIPPER_STATE_DIM,
                capacity=1024,
                dtype="float64",
                rate_hz=GRIPPER_STATE_RATE_HZ,
            )
        )
    return specs


def joint_limits_stream_name(side: str) -> str:
    """Per-arm stream carrying live follower lower then upper joint limits."""
    return f"{side}/{JOINT_LIMITS_SIGNAL}"


@dataclass(frozen=True)
class EnterControl:
    """Begin one session with the policy controller and phase coefficients.

    Sent by the session supervisor when a collection or eval run starts. ``control``
    defines the selected policy's action/controller semantics; ``coeffs`` supplies
    the active task phase's limits and stiffness scale applied after ``SwitchMode``.
    Plain dataclass of plain dataclasses, so it pickles across the
    spawn boundary. The session *ends* via the control channel (a STOP command or
    the deadman), not via a queue message.
    """

    coeffs: ControlCoeffsCfg = field(default_factory=ControlCoeffsCfg)
    control: ControlCfg | None = None
    """Controller selected by the run's policy. None preserves spawn-time control
    for backward compatibility with one-shot/stale test messages."""
    phase: str = "collection"  # collection | eval (logging/diagnostics only)


@dataclass(frozen=True)
class GripperCommand:
    """One operator-requested gripper action, delivered while the arm is idle."""

    action: str  # close | open | home

    def __post_init__(self) -> None:
        if (
            not isinstance(self.action, str)
            or self.action not in {"close", "open", "home"}
        ):
            raise ValueError(f"unknown gripper action {self.action!r}")


class FlexivInterface(StreamProducerNode):
    """Reads one Flexiv arm and publishes its proprio signals as streams.

    Stream names are ``"<side>/<signal>"`` (e.g. ``left/q``, ``right/tau``), with
    dims/dtype/capacity taken from ``arm.streams`` in the config. One
    :class:`FlexivInterface` runs per arm, so a bimanual setup spawns two. When the
    arm's ``control_enabled`` is set, :meth:`run` is overridden to additionally
    consume the brain's control channels and actuate (see :meth:`_run_control`).
    """

    #: Next idle attempt to enable the gripper for reading (see
    #: :meth:`_attach_gripper_reader`). A class default, because the session
    #: daemon builds the node and a respawned process only unpickles it: a
    #: daemon started before this field existed must still give a working node.
    _gripper_attach_next_ns: int = 0
    _model_service: ModelService | None = None
    sim_home = None

    def __init__(
        self,
        side: str,
        arm: ArmCfg,
        runtime: RuntimeCfg,
        run_id: str,
        coeffs: ControlCoeffsCfg | None = None,
        session_q=None,
    ) -> None:
        super().__init__(
            name=f"flexiv:{side}",
            runtime_dir=runtime.runtime_dir,
            run_id=run_id,
            rate_hz=arm.rate_hz,
        )
        self.side = side
        self.arm = arm
        self.sim = runtime.sim
        self.phase = runtime.phase
        #: One-shot-mode controller coefficients (used when no session queue is
        #: given); a session-hosted arm gets per-run coeffs via :class:`EnterControl`.
        self.coeffs = coeffs if coeffs is not None else ControlCoeffsCfg()
        #: Session-daemon command queue (``mp.Queue`` of :class:`EnterControl`), or
        #: None for the legacy one-shot mode (single control session, then exit).
        self._session_q = session_q
        self._source: FlexivSource | FakeFlexivSource | None = None
        #: Cached ``[op_status_code, estop_pressed]`` + next-refresh deadline; the
        #: status read is throttled to ``STATUS_RATE_HZ`` (see :meth:`_status_signal`).
        self._status_cache: np.ndarray | None = None
        self._status_next_ns: int = 0
        self._gripper_state_next_ns: int = 0
        #: True while inside a control session; published as the status stream's
        #: third element (see :data:`STATUS_DIM`).
        self._control_active = False

    def declare_streams(self) -> list[StreamSpec]:
        return arm_stream_specs(self.side, self.arm)

    def _attach_gripper_reader(self, now_ns: int) -> None:
        """While idle, enable the gripper so its measured width can be read.

        Without this the width is unknown from the moment the node starts until
        a run or an operator gripper command sets the gripper up, and the 3D
        view has nothing to draw the fingers from. Read-only: the gripper is
        enabled as a device and never commanded or homed here, and the arm is
        not made operational. ``Enable`` blocks, so a failure (gripper off,
        robot not ready) is retried only every ``GRIPPER_ATTACH_RETRY_S``.
        """
        if (self._source is None or not self.arm.gripper.enabled or not self.arm.gripper.name
                or self._source.gripper_ready or now_ns < self._gripper_attach_next_ns):
            return
        self._gripper_attach_next_ns = now_ns + int(GRIPPER_ATTACH_RETRY_S * 1e9)
        try:
            if self._source.setup_gripper(self.arm.gripper, read_only=True):
                log.info("[%s] gripper enabled for reading while idle", self.name)
        except Exception:  # noqa: BLE001 - gripper monitoring must not stop telemetry
            log.debug("[%s] idle gripper attach failed", self.name, exc_info=True)

    def _gripper_state_signal(self, now_ns: int) -> np.ndarray | None:
        """Read measured gripper state at display rate without risking arm control."""
        if not self.arm.gripper.enabled or now_ns < self._gripper_state_next_ns:
            return None
        self._gripper_state_next_ns = now_ns + int(1e9 / GRIPPER_STATE_RATE_HZ)
        try:
            return self._source.read_gripper_state()
        except Exception:  # noqa: BLE001 - gripper monitoring must not stop arm motion
            log.debug("[%s] gripper state read failed", self.name, exc_info=True)
            return None

    def _status_signal(self, now_ns: int) -> np.ndarray:
        """Operational/E-stop/control/servo/mode vector for the status stream.

        The mode/E-stop half is read from the source, cached, and refreshed at
        ~``STATUS_RATE_HZ``; ``control_active`` is this node's own live state and is
        appended fresh every call (so a session transition shows immediately). A
        transient status read failure is swallowed (reusing the last value, or
        ``UNKNOWN``/clear on the very first tick): the status stream is a monitoring
        indicator and must never take down the arm's data/control loop.
        """
        if self._status_cache is None or now_ns >= self._status_next_ns:
            try:
                self._status_cache = self._source.read_status()
            except Exception:  # noqa: BLE001 - status is cosmetic; never kill the loop
                log.debug("[%s] status read failed; reusing last", self.name, exc_info=True)
                if self._status_cache is None:
                    self._status_cache = np.zeros(4)  # UNKNOWN, clear, servo off, UNKNOWN mode
            self._status_next_ns = now_ns + int(1e9 / STATUS_RATE_HZ)
        return np.concatenate((
            self._status_cache[:2],
            [1.0 if self._control_active else 0.0],
            self._status_cache[2:4],
        ))

    def open_source(self) -> None:
        # A stream marked `dummy` means "fabricate, don't read hardware". One robot
        # connection feeds all of an arm's proprio streams, so it's all-or-nothing:
        # fabricate the whole arm (no flexivrdk connect) when every stream is dummy.
        streams = self.arm.streams.values()
        dummy = bool(streams) and all(getattr(s, "dummy", False) for s in streams)
        any_dummy = any(getattr(s, "dummy", False) for s in streams)
        if any_dummy and not dummy:
            log.warning(
                "[%s] some but not all proprio streams are dummy — a real robot can't "
                "fabricate a subset; treating the arm as REAL (connecting hardware).",
                self.name,
            )
        if self.sim or dummy:
            if dummy and not self.sim:
                log.info("[%s] publishing DUMMY (fabricated) proprio — no robot connection", self.name)
            self._source = FakeFlexivSource(self.arm.serial, dof=self.arm.dof, idle_hold=self.sim_home)
        else:
            self._source = FlexivSource(
                self.arm.serial,
                dof=self.arm.dof,
                require_operational=self.arm.require_operational,
                verbose=self.arm.verbose_rdk,
            )
        self._source.open()
        self._start_models()

    def _start_models(self) -> None:
        if isinstance(self._source, FlexivSource) and (q := self._writers.get(f"{self.side}/q")):
            self._model_service = ModelService.start(q.shm_name, FlexivModels(self._source._robot))

    def _stop_models(self) -> None:
        if self._model_service is not None:
            self._model_service.close()
            self._model_service = None

    def _ensure_tool(self) -> None:
        # The RDK model caches the tool parameters. Do not serve a stale model
        # during a change, even when a switch fails partway through.
        self._stop_models()
        try:
            self._source.ensure_tool(self.arm.tool_name)
        finally:
            self._start_models()

    def _report_fault(self, reason: str | None, *, cause: str) -> None:
        """Tell the session daemon why this arm left control.

        ``cause`` is ``"robot"`` (the robot reported a fault), ``"halt"`` (a
        safety gate here refused to continue) or ``"deadman"`` (setpoints
        stopped arriving, which is a symptom of the rollout dying, not a cause).
        Only called on a path that is already stopping, and never allowed to
        raise: the report is operator feedback, not part of the stop itself.
        """
        try:
            write_report(
                self.runtime_dir,
                self.run_id,
                arm_fault_report(self.side),
                {"side": self.side, "reason": reason, "cause": cause},
            )
        except Exception:  # noqa: BLE001 - diagnostics must not affect the stop
            log.debug("[%s] could not publish the fault report", self.name, exc_info=True)

    def _source_fault_reason(self) -> str | None:
        """The backend's own name for its fault, where it can give one."""
        describe = getattr(self._source, "fault_reason", None)
        if describe is None:
            return None
        try:
            return describe()
        except Exception:  # noqa: BLE001 - diagnostics must not affect the stop
            log.debug("[%s] fault reason unavailable", self.name, exc_info=True)
            return None

    def poll(self) -> dict[str, np.ndarray] | None:
        rs = self._source.read()
        # map_states emits float64; each writer casts to its stream's dtype.
        signals = map_states(rs, self.arm.wrench_frame)
        out = {f"{self.side}/{sig}": vec for sig, vec in signals.items()}
        now_ns = time.monotonic_ns()
        out[f"{self.side}/{STATUS_SIGNAL}"] = self._status_signal(now_ns)
        out[joint_limits_stream_name(self.side)] = self._source.joint_limits()
        self._attach_gripper_reader(now_ns)
        gripper = self._gripper_state_signal(now_ns)
        if gripper is not None:
            out[f"{self.side}/{GRIPPER_STATE_SIGNAL}"] = gripper
        return out

    def close_source(self) -> None:
        self._stop_models()
        if self._source is not None:
            self._source.close()
            self._source = None

    # -- state machine (episode control and/or manual gripper commands) --------

    def run(self, stop_event) -> None:
        """Read-only base loop, or the idle ↔ control state machine."""
        if self._session_q is None and not self.arm.control_enabled:
            super().run(stop_event)
            return
        registry = StreamRegistry(self.runtime_dir, self.run_id)
        try:
            # Publish telemetry streams + connect the robot ONCE; both survive
            # across control sessions (the dashboard's "connected" indicator is
            # exactly these streams staying alive).
            for spec in self.declare_streams():
                self._writers[spec.name] = StreamWriter.create(spec, self.run_id, registry)
            self.open_source()
            log.info("[%s] published %d streams; source open", self.name, len(self._writers))
            if self._session_q is None:
                # One-shot hosting (the CLI): a single control session with the
                # spawn-time coeffs, then exit — the legacy runtime.phase behavior.
                # An attach timeout propagates (run_node exits non-zero: a crash).
                self._control_session(
                    stop_event,
                    self.coeffs,
                    phase=self.phase,
                )
            else:
                self._run_session_loop(stop_event)
        finally:
            self._teardown(registry)

    def _run_session_loop(self, stop_event) -> None:
        """IDLE ↔ CONTROL for the session daemon's lifespan.

        IDLE publishes read-only telemetry at ``arm.rate_hz`` and polls the session
        queue. An :class:`EnterControl` message runs one control session (at
        ``arm.rate_hz``, with that run's coeffs); a :class:`GripperCommand`
        runs one operator-requested gripper action without entering an arm motion
        mode. Only ``stop_event`` ends the process. A control session that never
        starts (the consumer died before opening its channels) is logged and
        absorbed — the session supervisor records the run's outcome from the
        consumer's exit code; the arm itself just returns to IDLE.
        """
        rate = RateLimiter(self.arm.rate_hz)
        rate.reset()
        while not stop_event.is_set():
            msg = self._poll_session_q()
            if isinstance(msg, EnterControl):
                log.info("[%s] entering control session (phase=%s)", self.name, msg.phase)
                try:
                    self._control_session(
                        stop_event,
                        msg.coeffs,
                        msg.control,
                        phase=msg.phase,
                    )
                except TimeoutError as exc:
                    log.error("[%s] control session never started: %s", self.name, exc)
                except SafetyHalt as exc:
                    log.error("[%s] control session halted: %s", self.name, exc)
                    self._report_fault(str(exc), cause="halt")
                log.info("[%s] control session ended; IDLE", self.name)
                rate = RateLimiter(self.arm.rate_hz)  # re-pace after the control loop
                rate.reset()
                continue
            if isinstance(msg, GripperCommand):
                self._run_gripper_command(msg)
                rate.reset()
                continue
            if isinstance(msg, HomeCommand):
                self._run_home_command(stop_event, msg)
                rate = RateLimiter(self.arm.rate_hz)
                rate.reset()
                continue
            if isinstance(msg, ZeroFTCommand):
                self._control_active = True
                try:
                    msg.run(self._source, self.arm.tool_name, stop_event, self._write_telemetry)
                finally:
                    self._control_active = False
                    self._status_next_ns = 0
                rate.reset()
                continue
            # Idle only: a control session sets the gripper up itself, and its
            # loop must never block on a retry.
            self._attach_gripper_reader(time.monotonic_ns())
            self._write_telemetry(time.monotonic_ns())
            rate.sleep()

    def _poll_session_q(self) -> EnterControl | GripperCommand | HomeCommand | ZeroFTCommand | None:
        """Next session message, or None. Non-blocking; never raises."""
        try:
            msg = self._session_q.get_nowait()
        except queue_mod.Empty:
            return None
        except Exception:  # noqa: BLE001 - a broken queue must not kill telemetry
            log.exception("[%s] session queue read failed", self.name)
            return None
        if not isinstance(msg, (EnterControl, GripperCommand, HomeCommand, ZeroFTCommand)):
            log.error("[%s] unknown session message %r; ignoring", self.name, msg)
            return None
        return msg

    def _run_home_command(self, stop_event, command: HomeCommand) -> None:
        """Only report completion after releasing control, even on refusal."""
        def stopped():
            return stop_event.is_set() or command.channel.poll()

        def telemetry():
            return self._write_telemetry(time.monotonic_ns())

        result = "stopped"
        self._control_active = True
        try:
            if time.monotonic() - command.issued > 1.0:
                raise RuntimeError("request expired before pickup")
            if not stopped():
                if self._source.fault():
                    raise SafetyHalt("robot fault before home")
                self._source.enter_control()
                self._ensure_tool()
                if not stopped() and move_home(
                    self.side, self._source, command, StreamRegistry(self.runtime_dir, self.run_id),
                    self.arm.rate_hz, telemetry, stopped,
                ):
                    result = "reached"
        except Exception as exc:  # A failed plan or motion must not kill telemetry.
            log.exception("[%s] operator home failed", self.name)
            result = f"failed — {exc}"
        finally:
            try:
                self._source.stop()
            except Exception as exc:  # noqa: BLE001 - teardown must not raise
                log.exception("[%s] error stopping robot after home", self.name)
                result = f"failed — could not stop the arm: {exc}"
            self._control_active = False
            self._status_next_ns = 0
            with command.channel:
                try:
                    command.channel.send((True, f"{self.side} home {result}"))
                except OSError:
                    log.warning("[%s] session closed before home result", self.name)

    def _run_gripper_command(self, command: GripperCommand) -> None:
        """Run one explicit dashboard gripper command outside an episode."""
        action = command.action
        try:
            # Flexiv requires the robot to be operational before the gripper can
            # actuate. This enables the servos but leaves the arm in IDLE; no arm
            # motion mode or joint command is entered.
            self._source.enter_control()
            if not self._source.setup_gripper(
                self.arm.gripper, home=action == "home"
            ):
                log.error("[%s] requested gripper %s failed during setup", self.name, action)
                return
            if action != "home":
                self._source.send_gripper(1.0 if action == "close" else 0.0)
            log.info("[%s] operator gripper %s command sent", self.name, action)
        except Exception:  # noqa: BLE001 - a gripper failure must not kill telemetry
            log.exception("[%s] operator gripper %s command failed", self.name, action)

    def _write_telemetry(self, t_ns: int):
        """One telemetry tick: read the source, write every stream. Returns the states."""
        rs = self._source.read()
        for sig, vec in map_states(rs, self.arm.wrench_frame).items():
            self._writers[f"{self.side}/{sig}"].write(vec, t_ns)
        self._writers[f"{self.side}/{STATUS_SIGNAL}"].write(self._status_signal(t_ns), t_ns)
        self._writers[joint_limits_stream_name(self.side)].write(
            self._source.joint_limits(), t_ns
        )
        gripper = self._gripper_state_signal(t_ns)
        if gripper is not None:
            self._writers[f"{self.side}/{GRIPPER_STATE_SIGNAL}"].write(gripper, t_ns)
        return rs

    def _control_session(
        self,
        stop_event,
        coeffs: ControlCoeffsCfg,
        control: ControlCfg | None = None,
        phase: str | None = None,
    ) -> None:
        """One control session: attach channels → servo on → bootstrap → merged loop.

        EVERY exit — STOP command, deadman, robot fault, safety halt, aborted
        bootstrap, first-setpoint timeout, process shutdown — routes through the
        ``finally``: ``robot.Stop()`` then close the channel readers, so the caller
        always gets the arm back IDLE (connected, telemetry flowing, no control
        state). Raises ``TimeoutError`` only if the brain's channels never appear
        (before any servo action) — the one failure the caller may want to treat
        as a crash (one-shot mode does; the session loop absorbs it).
        """
        control_reg = StreamRegistry(self.runtime_dir, self.run_id, sub="control")
        ctrl = control if control is not None else self.arm.control
        ch = ctrl.channel
        sp_reader: StreamReader | None = None
        cmd_cursor: CommandCursor | None = None
        grip_reader: StreamReader | None = None
        grip_entry = None
        requests = applied = None
        dynamic = None
        control_halt = None
        command_eef_writer: StreamWriter | None = None
        command_q_writer: StreamWriter | None = None
        command_output_registry: StreamRegistry | None = None
        factr_shm: str | None = None
        self._control_active = True
        try:
            # 0. Eager servo-on (config-gated): Enable/brake release takes seconds
            #    and needs nothing from the brain, so start it BEFORE waiting on
            #    the channels — it overlaps the consumer's spawn + imports + attach
            #    instead of serializing after them. Every failure past this point
            #    still routes through the finally's robot.Stop() → IDLE. Tradeoff:
            #    a consumer that dies before publishing its channels leaves the
            #    arm enabled-but-idle for the attach timeout (motion-safe).
            native_rt = self._uses_native_rt(ctrl)
            if self.arm.control_eager_enable and not native_rt:
                self._source.enter_control()

            # 1. Wait for the brain's control channels and attach (consumer). The
            #    brain publishes these only after it has attached our telemetry, so
            #    telemetry being published first is what prevents a deadlock.
            entries = self._await_channels(control_reg, stop_event)
            if entries is None:
                return  # shutdown while waiting
            sp_name = control_channel_name(self.side, SETPOINT)
            cmd_name = control_channel_name(self.side, COMMAND)
            report_name = arm_control_report(self.side, entries[sp_name].pid)
            try:
                sp_reader = StreamReader.attach(entries[sp_name])
                cmd_cursor = CommandCursor(StreamReader.attach(entries[cmd_name]))
                # The brain creates both optional streams before the setpoint.
                # It owns their lifetime. Only this arm writes the applied ring.
                channels = control_reg.discover()
                request_entry = channels.get(control_channel_name(self.side, REQUEST))
                applied_entry = channels.get(control_channel_name(self.side, APPLIED))
                if request_entry or applied_entry:
                    if (phase != "eval" or ctrl.kind != "qpos" or self.arm.dof != 7
                            or ctrl.mode != "NRT_JOINT_IMPEDANCE"
                            or not request_entry or not applied_entry
                            or request_entry.pid != entries[sp_name].pid
                            or applied_entry.pid != entries[sp_name].pid
                            or request_entry.dim != REQUEST_DIM or applied_entry.dim != APPLIED_DIM
                            or request_entry.dtype != "float64" or applied_entry.dtype != "float64"):
                        raise SafetyHalt("inconsistent dynamic controller channels")
                    if not native_rt:
                        requests = StreamReader.attach(request_entry)
                        applied = SharedRingBuffer.attach(applied_entry.shm_name)
                        if (applied.dim != APPLIED_DIM or applied.dtype.name != "float64"
                                or applied.capacity != applied_entry.capacity):
                            raise SafetyHalt("invalid applied controller ring")
                # Optional gripper mailbox: attach it if this arm has a gripper AND the
                # brain published the channel for this session (teleop and policy eval
                # both do). The brain creates it *before* setpoint/command, so by now it
                # is registered if it exists at all — a single lookup suffices.
                if self.arm.gripper.enabled:
                    grip_entry = control_reg.get(gripper_channel_name(self.side))
                    if grip_entry is not None:
                        if not native_rt:
                            grip_reader = StreamReader.attach(grip_entry)
                    else:
                        log.info(
                            "[%s] gripper enabled but no gripper channel this session; "
                            "gripper not actuated", self.name,
                        )
            except FileNotFoundError as exc:
                # The consumer can fail after atomically publishing its manifests
                # but before this arm maps the segments. Its normal teardown then
                # unlinks the mailboxes, leaving a tiny discover -> attach race.
                # This is a run-start failure, not an arm/hardware failure: surface
                # it through the same non-fatal path as an attach timeout so the
                # long-lived arm process returns to IDLE.
                raise TimeoutError(
                    "control-channel producer exited during attachment"
                ) from exc

            # Record the effective follower-side q target, after nearest-branch
            # resolution and limit clipping. The leader streams remain untouched.
            if phase in {"collection", "eval"} and ctrl.kind in {"qpos", "delta_qpos"}:
                command_output_registry = StreamRegistry(
                    self.runtime_dir, self.run_id
                )
                command_q_writer = StreamWriter.create(
                    StreamSpec(
                        name=commanded_joint_stream_name(self.side),
                        dim=self.arm.dof,
                        # Match the proprio rings so the 15 Hz recorder can drain
                        # every accepted control-rate target through transient
                        # image/writer stalls without losing q_d history.
                        capacity=4096,
                        dtype="float64",
                        rate_hz=self.arm.rate_hz,
                    ),
                    self.run_id,
                    command_output_registry,
                )

            # Collection's home gate compares the already-calibrated DFC command
            # from factr/<side> in TCP space. The native process is the sole RDK
            # Robot owner during hardware qpos control, so it also owns this FK.
            # Reuse eval/<side>/eef_horizon: both viewers already consume it and
            # collection/eval are time-disjoint phases of one run.
            if native_rt and phase == "collection":
                if command_output_registry is None:
                    command_output_registry = StreamRegistry(
                        self.runtime_dir, self.run_id
                    )
                factr_name = f"factr/{self.side}"
                try:
                    factr_entries = command_output_registry.wait_for(
                        [factr_name],
                        self.arm.control_attach_timeout_s,
                        stop_event=stop_event,
                    )
                except AttachAborted:
                    return
                command_eef_writer = StreamWriter.create(
                    StreamSpec(
                        name=_COMMAND_EEF_STREAM.format(side=self.side),
                        dim=7,
                        capacity=64,
                        dtype="float64",
                        rate_hz=self.arm.rate_hz,
                    ),
                    self.run_id,
                    command_output_registry,
                )
                factr_shm = factr_entries[factr_name].shm_name

            # 2. Enable servos (unless already eagerly enabled above), wait for the
            #    first setpoint, then bootstrap + switch. A STOP on the command
            #    channel (distinct from stop_event) must abort even during the
            #    blocking bootstrap, so both the first-setpoint wait and the MoveJ
            #    poll drain commands via this predicate — which also ticks
            #    telemetry, keeping status/proprio fresh (dashboard + the session
            #    supervisor's freshness watchdog) through the multi-second MoveJ.
            if native_rt:
                first = self._await_first_setpoint(sp_reader, stop_event, cmd_cursor)
                if first is None:
                    return
                self._run_native_rt(
                    stop_event,
                    ctrl,
                    coeffs,
                    entries[sp_name].shm_name,
                    entries[cmd_name].shm_name,
                    grip_entry.shm_name if grip_entry is not None else None,
                    factr_shm,
                    command_eef_writer.shm_name if command_eef_writer is not None else None,
                    command_q_writer.shm_name if command_q_writer is not None else None,
                    report_name=report_name,
                    controller_shm=request_entry.shm_name if request_entry else None,
                    controller_applied_shm=applied_entry.shm_name if applied_entry else None,
                )
                return

            if not self.arm.control_eager_enable:
                self._source.enter_control()

            # Tool selection is a one-shot control-start preflight, never part of
            # the hot loop. It enters IDLE, validates the Elements profile, skips
            # an unnecessary switch when already active, and fails closed on any
            # mismatch. The native RT path performs the same preflight itself.
            self._ensure_tool()

            def abort() -> bool:
                self._write_telemetry(time.monotonic_ns())
                return stop_event.is_set() or self._drain_commands(cmd_cursor)
            first = self._await_first_setpoint(sp_reader, stop_event, cmd_cursor)
            if first is None:
                return
            first_fields = slice_streamed(ctrl, first)
            rs = self._source.read()
            bootstrap_target = None
            if ctrl.kind in {"qpos", "delta_qpos"}:
                bootstrap_target = first_fields["q_d"]
            if bootstrap_target is not None:
                q_target = self._source._bounded_joint_target(
                    bootstrap_target, rs.q
                )
                q_measured = np.asarray(rs.q, dtype=np.float64)
                delta = q_target - q_measured
                worst = int(np.argmax(np.abs(delta)))
                log.info(
                    "[%s] CONTROL PREFLIGHT: target_q_rad=%s measured_q_rad=%s "
                    "delta_rad=%s worst_joint=%d worst_abs_error_rad=%.6f tolerance_rad=%.6f",
                    self.name, q_target.tolist(), q_measured.tolist(), delta.tolist(),
                    worst + 1, abs(float(delta[worst])), self.arm.control_tolerance,
                )
                if (
                    self.arm.control_bootstrap_safety_check
                    and abs(float(delta[worst])) > self.arm.control_tolerance
                ):
                    raise RuntimeError(
                        f"[{self.name}] refusing MoveJ: first target joint {worst + 1} is "
                        f"{abs(float(delta[worst])):.3f} rad from measured pose "
                        f"(tolerance {self.arm.control_tolerance:.3f})"
                    )
            if not self._source.start_control(
                ctrl,
                coeffs,
                first_fields,
                rs,
                abort=abort,
            ):
                log.info("[%s] control bootstrap aborted before start", self.name)
                return
            # Only a real controller can confirm which coefficients it applied.
            if isinstance(self._source, FlexivSource) and self._source.applied_control:
                try:
                    write_report(self.runtime_dir, self.run_id, report_name,
                                 self._source.applied_control)
                except OSError:
                    log.warning("[%s] cannot publish control settings", self.name, exc_info=True)
            # Enable and map the gripper once, now. Automatic homing is disabled by
            # default; the dashboard sends an explicit idle-time request when it is
            # wanted. If setup fails/declines, drop the reader so the loop skips
            # gripper work entirely.
            if grip_reader is not None and not self._source.setup_gripper(self.arm.gripper):
                grip_reader.close()
                grip_reader = None
            if requests is not None:
                dynamic = DynamicArm(
                    self._source, ctrl, coeffs, requests, applied, sp_reader,
                    lambda: stop_event.is_set() or self._drain_commands(cmd_cursor),
                )
            log.info(
                "[%s] control loop started (kind=%s @ %.0f Hz, gripper=%s)",
                self.name, ctrl.kind, self.arm.rate_hz,
                "on" if grip_reader is not None else "off",
            )

            # 3. The merged loop: publish telemetry, watch faults/commands, track the
            #    latest setpoint with a deadman, and actuate.
            rate = RateLimiter(self.arm.rate_hz)
            rate.reset()
            period = 1.0 / self.arm.rate_hz
            deadman_ns = int(ch.deadman_ms * 1e6)
            deadman_hard_ns = int(ch.deadman_hard_ms * 1e6)
            while not stop_event.is_set():
                t_ns = time.monotonic_ns()

                # (a) telemetry out (+ the dashboard status stream, self-throttled)
                rs = self._write_telemetry(t_ns)

                # (b) fault watchdog
                if self._source.fault():
                    log.error("[%s] robot fault during control; stopping", self.name)
                    self._report_fault(self._source_fault_reason(), cause="robot")
                    break

                # (c) discrete commands (reliable, in order)
                if self._drain_commands(cmd_cursor):
                    break  # STOP requested

                # (d) latest-wins setpoint + deadman
                s = sp_reader.latest()
                if (dynamic is not None and dynamic.revision
                        and (not s.n or not 0 <= time.monotonic_ns() - s.newest_t_ns <= deadman_ns)):
                    control_halt = ("stale setpoint in dynamic control", "deadman")
                    break
                if s.n == 0:
                    # Transient torn read of the single newest slot. After bootstrap
                    # the mailbox always holds >=1 sample, so n==0 is never "no setpoint
                    # ever" — soft-hold this tick rather than hard-stopping on a race.
                    rate.sleep()
                    continue
                age_ns = t_ns - s.newest_t_ns
                if age_ns > deadman_hard_ns:
                    log.error(
                        "[%s] setpoint stale > %.0f ms (deadman); hard stop",
                        self.name, ch.deadman_hard_ms,
                    )
                    self._report_fault(
                        f"no setpoint for over {ch.deadman_hard_ms:.0f} ms (deadman)",
                        cause="deadman",
                    )
                    break
                if age_ns > deadman_ns:
                    rate.sleep()   # soft hold: NRT motion generator parks at last target
                    continue

                # (e) actuate; the joint L-inf safety gate is enforced inside
                #     send_control against the effective commanded joint target.
                fields = slice_streamed(ctrl, s.newest)
                try:
                    if dynamic is not None and requests.write_count:
                        previous = dynamic.revision
                        effective_q = dynamic.send(
                            fields, rs, period, safety_check=self.arm.control_safety_check,
                            tolerance=self.arm.control_tolerance,
                        )
                        if previous != dynamic.revision:
                            self._status_next_ns = 0
                            t_ns = time.monotonic_ns()
                    else:
                        effective_q = self._source.send_control(
                            ctrl, coeffs, fields, rs, period,
                            safety_check=self.arm.control_safety_check,
                            tolerance=self.arm.control_tolerance,
                        )
                    if command_q_writer is not None and effective_q is not None:
                        command_q_writer.write(effective_q, t_ns)
                except ControllerStopped:
                    break
                except SafetyHalt as exc:
                    log.error("[%s] %s; halting", self.name, exc)
                    control_halt = (str(exc), "halt")
                    break

                # (f) gripper: track the leader's latest normalized target (its own
                #     latest-wins mailbox). Self-throttled/deadbanded in send_gripper,
                #     so calling it every tick is cheap. Only alongside live actuation
                #     — a stale/held joint setpoint already `continue`d above. A gripper
                #     fault disables the gripper for the session but never stops the arm.
                if grip_reader is not None:
                    g = grip_reader.latest()
                    if g.n:
                        try:
                            # [value, force cap N]; NaN (or an old 1-wide mailbox)
                            # leaves the configured force.
                            grip = np.ravel(g.newest)
                            force = float(grip[1]) if grip.size > 1 else None
                            self._source.send_gripper(float(grip[0]), t_ns, force_n=force)
                        except Exception:  # noqa: BLE001 - gripper is non-critical to arm motion
                            log.exception("[%s] gripper command failed; disabling for session", self.name)
                            self._source.stop_gripper()
                            grip_reader.close()
                            grip_reader = None
                rate.sleep()
        finally:
            # Never wait on a gripper call or report I/O with an active wrench.
            stopped = False
            if dynamic is not None and dynamic.anchor is not None:
                try:
                    self._source.stop()
                    stopped = True
                except Exception:  # noqa: BLE001 - retry below during teardown
                    log.exception("[%s] error stopping force control", self.name)
            if control_halt is not None:
                self._report_fault(control_halt[0], cause=control_halt[1])
            # Whichever way the session ends, keep the robot's own fault reason:
            # a stop can reach the arm while it still waits for its first
            # setpoint, before the watchdog in the loop could trip.
            reason = self._source_fault_reason()
            if reason:
                self._report_fault(reason, cause="robot")
            self._control_active = False
            try:
                if self._source is not None:
                    self._source.stop_gripper()  # best-effort; never raises
                    if not stopped:
                        self._source.stop()  # blocking stop -> IDLE; connection retained
            except Exception:  # noqa: BLE001 - teardown must not raise
                log.exception("[%s] error stopping robot", self.name)
            for reader in (sp_reader, cmd_cursor, grip_reader, requests, applied):
                if reader is not None:
                    try:
                        reader.close()  # readers never unlink (the brain owns the segments)
                    except Exception:  # noqa: BLE001
                        log.exception("[%s] error closing control reader", self.name)
            if command_eef_writer is not None:
                try:
                    command_eef_writer.close()
                    command_eef_writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("[%s] error releasing commanded EEF stream", self.name)
                if command_output_registry is not None:
                    command_output_registry.remove(
                        _COMMAND_EEF_STREAM.format(side=self.side)
                    )
            if command_q_writer is not None:
                try:
                    command_q_writer.close()
                    command_q_writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("[%s] error releasing commanded-joint stream", self.name)
                if command_output_registry is not None:
                    command_output_registry.remove(
                        commanded_joint_stream_name(self.side)
                    )
            log.info("[%s] control stopped", self.name)

    def _uses_native_rt(self, ctrl: ControlCfg) -> bool:
        """True for hardware joint kinds handled by the native NRT sidecar."""
        return bool(
            self.arm.rt_streaming
            and not self.sim
            and isinstance(self._source, FlexivSource)
            and ctrl.kind in {"qpos", "delta_qpos"}
            and ctrl.mode == "NRT_JOINT_IMPEDANCE"
        )

    def _run_native_rt(
        self,
        stop_event,
        control: ControlCfg,
        coeffs: ControlCoeffsCfg,
        setpoint_shm: str,
        command_shm: str,
        gripper_shm: str | None,
        factr_shm: str | None,
        command_eef_shm: str | None,
        command_q_shm: str | None,
        *,
        report_name: str | None = None,
        controller_shm: str | None = None,
        controller_applied_shm: str | None = None,
    ) -> None:
        """Hand the robot connection to the configured-rate C++ controller."""
        executable = find_controller()
        if controller_shm is not None:
            try:
                require_dynamic_controller(executable)
            except RuntimeError as exc:
                raise SafetyHalt(str(exc)) from exc
        control_report = None
        if report_name is not None:
            path = report_path(self.runtime_dir, self.run_id, report_name)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                control_report = path.absolute()
            except OSError:
                log.warning("[%s] cannot prepare control report", self.name, exc_info=True)
        telemetry_shm = {
            signal: self._writers[f"{self.side}/{signal}"].shm_name
            for signal in (*self.arm.streams.keys(), STATUS_SIGNAL)
        }
        if self.arm.gripper.enabled:
            telemetry_shm[GRIPPER_STATE_SIGNAL] = self._writers[
                f"{self.side}/{GRIPPER_STATE_SIGNAL}"
            ].shm_name
        args = controller_args(
            executable,
            side=self.side,
            arm=self.arm,
            control=control,
            coeffs=coeffs,
            setpoint_shm=setpoint_shm,
            command_shm=command_shm,
            telemetry_shm=telemetry_shm,
            gripper_shm=gripper_shm,
            factr_shm=factr_shm,
            command_eef_shm=command_eef_shm,
            command_q_shm=command_q_shm,
            control_report=control_report,
            controller_shm=controller_shm,
            controller_applied_shm=controller_applied_shm,
        )
        log.info("[%s] handing robot to native RT controller", self.name)
        # Destroy the Python RDK client before the native process connects. The
        # telemetry SHM writers remain allocated; only their producer changes.
        self.close_source()
        try:
            with native_model_channel(telemetry_shm["q"]) as model_socket:
                run_controller(args, stop_event, model_socket=model_socket)
        finally:
            # Return to the long-lived IDLE state even after a native failure.
            self.open_source()
        log.info("[%s] native RT controller returned robot ownership", self.name)

    def _await_channels(self, control_reg: StreamRegistry, stop_event):
        """Wait for this arm's control channels, ticking telemetry meanwhile.

        Returns the registry entries, or None if ``stop_event`` fired. Raises
        ``TimeoutError`` past ``control_attach_timeout_s``. Telemetry keeps flowing
        during the wait (unlike a blocking ``wait_for``) so the dashboard's live
        view never stalls across a session start.
        """
        wanted = (
            control_channel_name(self.side, SETPOINT),
            control_channel_name(self.side, COMMAND),
        )
        deadline = time.monotonic() + self.arm.control_attach_timeout_s
        while not stop_event.is_set():
            found = control_reg.discover()
            if all(name in found for name in wanted):
                return {name: found[name] for name in wanted}
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"control channels not published within "
                    f"{self.arm.control_attach_timeout_s}s: {list(wanted)}"
                )
            self._write_telemetry(time.monotonic_ns())
            time.sleep(0.02)
        return None

    def _await_first_setpoint(self, sp_reader: StreamReader, stop_event, cmd_cursor):
        """Block until the brain posts the first setpoint (or stop/STOP-command/timeout).

        The arm is already servoed and operational here, so a command-channel STOP must
        abort this wait too — it is drained each iteration (stop_event covers only
        process shutdown, not an operator/brain STOP).

        Telemetry keeps streaming during the wait: a policy-driven brain (eval)
        computes its first setpoint FROM the measured state, so withholding
        telemetry until the first setpoint would deadlock the bootstrap
        (observation incomplete <-> no setpoint). Teleop brains don't need this
        but the dashboard still benefits (live state while waiting).
        """
        deadline = time.monotonic() + self.arm.control_attach_timeout_s
        while not stop_event.is_set():
            if self._drain_commands(cmd_cursor):
                log.info("[%s] STOP during first-setpoint wait; aborting", self.name)
                return None
            s = sp_reader.latest()
            if s.n > 0:
                return s.newest
            if time.monotonic() > deadline:
                log.error(
                    "[%s] no setpoint within %.1fs; aborting control",
                    self.name, self.arm.control_attach_timeout_s,
                )
                return None
            self._write_telemetry(time.monotonic_ns())
            time.sleep(0.01)
        return None

    def _drain_commands(self, cmd_cursor: CommandCursor) -> bool:
        """Apply discrete commands; return True if a STOP was requested."""
        for row in cmd_cursor.drain_new():
            cmd = ControlCommand.decode(row)
            if cmd.kind == CommandKind.STOP:
                log.info("[%s] STOP command received", self.name)
                return True
            if cmd.kind == CommandKind.NONE:
                continue
            # HOME / SWITCH_MODE / SERVO_ON: surfaced for now; richer handling later.
            log.info("[%s] control command %s (args=%s)", self.name, cmd.kind.name, cmd.args)
        return False
