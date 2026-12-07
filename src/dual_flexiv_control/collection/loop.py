"""The collection loop: teleoperate, command the arms, and record LeRobot frames.

:class:`CollectionLoop` is the reusable core (takes an already-attached
:class:`~dual_flexiv_control.brain.Brain`, a :class:`FrameBuilder`, and a
:class:`Recorder`) so it runs in-process in tests with fakes. :class:`CollectionNode`
wraps it in the standard spawned-process shape for the live system, building the
real Brain, the shared :class:`~dual_flexiv_control.recording.EpisodeRecorder`,
and the tty episode control.

Two independent clocks run during collection:

* the FACTR-to-follower command worker runs at :attr:`BrainCfg.rate_hz`
  (default 200 Hz), and
* the recording loop runs at :attr:`CollectionCfg.frequency_hz` (default 15 Hz).

Each recording tick:

1. read the FACTR leaders' fresh samples (from their ``factr/<side>`` streams —
   the same ones the dashboard renders) and the followers' limit-resolved commands,
2. snapshot every subscribed stream (proprio + all cameras) at one instant
   (software synchronisation — newest frame of each camera at this tick),
3. record one LeRobot frame (state + action + images).

The command worker independently reads the same latest FACTR streams and posts
setpoints to every control-enabled follower without waiting for camera capture or
dataset encoding.

Episodes are operator-paced (see :mod:`.keyboard`); without a tty the run
records a single episode bounded by the shared stop event.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from ..brain import Brain
from ..configs import ArmCfg
from ..configs import BrainCfg
from ..configs import CameraCfg
from ..configs import FactrCfg
from ..configs import RecordingCfg
from ..configs import RuntimeCfg
from ..configs import TaskCfg
from ..control import GRIPPER
from ..control import SETPOINT
from ..control import action_dim
from ..control import control_channel_name
from ..control import control_specs
from ..control import gripper_channel_name
from ..control import gripper_spec
from ..control import pack_streamed
from ..interfaces.factr import FactrError
from ..interfaces.factr import FactrClient
from ..interfaces.factr import factr_stream_name
from ..interfaces.factr import fresh_leader_positions
from ..interfaces.factr import leader_stream_names
from ..interfaces.factr import raw_factr_stream_name
from ..interfaces.factr import wait_leaders_fresh
from ..interfaces.flexiv import commanded_joint_stream_name
from ..interfaces.flexiv import joint_limits_stream_name
from ..interfaces.flexiv.source import resolve_and_clip_joint_target
from ..process import ProcessNode
from ..process import RateLimiter
from ..proprio import GRIPPER_STATE_SIGNAL
from ..recording import EpisodeRecorder
from ..recording import configured_visualization_stream_names
from ..streams.registry import AttachAborted
from ..streams.registry import StreamRegistry
from ..streams.spec import StreamSpec
from ..streams.stream import StreamReader
from ..streams.stream import StreamWriter
from . import keyboard
from .features import FrameBuilder
from .recorder import Recorder

log = logging.getLogger(__name__)

# Collection publishes its configured start qpos on the same joint-target stream
# already consumed by both live viewers for purple target ghosts. Only one phase
# consumer owns a run, so collection/eval/skill cannot collide on this name.
_START_QPOS_STREAM = "eval/{side}/q_horizon"


def start_qpos_stream_name(side: str) -> str:
    """Viewer stream carrying one collection arm's configured start qpos."""
    return _START_QPOS_STREAM.format(side=side)


def _collection_visualization_stream_shapes(
    arms: dict[str, ArmCfg],
    configured_start_qpos: dict,
) -> dict[str, tuple[int, ...]]:
    """Stable task-owned horizon schema for every arm recorded by this rig.

    ``control_enabled`` may change between collection runs without changing the
    bimanual policy dataset.  Keep inactive-arm fields in the recorder schema;
    :class:`LiveVisualizationSchema` writes zeros with ``valid=false`` when that
    arm has no collection-owned horizon sample.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    for side in arms:
        target = configured_start_qpos.get(side)
        if target is None:
            continue
        shapes[start_qpos_stream_name(side)] = (
            int(np.asarray(target).reshape(-1).size),
        )
        shapes[f"eval/{side}/eef_horizon"] = (7,)
    return shapes


class CollectionLoop:
    """Drives one attached Brain through 200 Hz teleop + fixed-rate recording."""

    def __init__(
        self,
        brain: Brain,
        frame_builder: FrameBuilder,
        recorder: Recorder,
        command_arms: dict[str, ArmCfg],
        conventions: dict,
        leaders,
        frequency_hz: float = 15.0,
        command_frequency_hz: float = 100.0,
        num_episodes: int = 1,
        events=None,
        commanded_eef=None,
        commanded_q=None,
        joint_limits: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        start_qpos: dict[str, list[float]] | None = None,
        start_eef_pose: dict[str, list[float]] | None = None,
        start_position_tolerance_m: float = 0.5,
        start_rotation_tolerance_rad: float = 0.6,
        start_timeout_s: float = 60.0,
        start_settle_s: float = 0.5,
        start_control_ramp_s: float = 2.0,
        null_space_targets: dict[str, list[float]] | None = None,
        set_null_space=None,
        live_values=None,
    ) -> None:
        self.brain = brain
        self.frames = frame_builder
        self.recorder = recorder
        #: arms we actuate (post setpoints to) — the control-enabled subset. The
        #: SET of sides whose action is *recorded* is ``frame_builder.action_sides``,
        #: which is independent (we log the teleop command even for arms we don't drive).
        self.command_arms = command_arms
        self.conventions = conventions
        #: zero-arg callable -> ``{side: leader joint positions}`` for every leader
        #: with FRESH data right now (a dropped-out side is absent). The live node
        #: wires :func:`~dual_flexiv_control.interfaces.factr.fresh_leader_positions`
        #: over the factr/<side> streams; tests pass any callable.
        self._leaders = leaders
        #: zero-arg callable -> fresh RDK FK poses for the calibrated follower
        #: command, ``{side: [x,y,z,qw,qx,qy,qz]}``.
        self._commanded_eef = commanded_eef
        #: zero-arg callable -> fresh joint targets actually sent by each follower
        #: after nearest-branch resolution and live-limit clipping. Optional for
        #: reusable tests; the live collection node always supplies it.
        self._commanded_q = commanded_q
        self.joint_limits = {
            side: (
                np.asarray(bounds[0], dtype=np.float64).reshape(-1).copy(),
                np.asarray(bounds[1], dtype=np.float64).reshape(-1).copy(),
            )
            for side, bounds in (joint_limits or {}).items()
        }
        self.frequency_hz = frequency_hz
        if command_frequency_hz <= 0:
            raise ValueError(
                f"command_frequency_hz must be positive, got {command_frequency_hz}"
            )
        self.command_frequency_hz = command_frequency_hz
        self.num_episodes = max(1, int(num_episodes))
        self.start_qpos = {
            side: np.asarray(q, dtype=np.float64).ravel().copy()
            for side, q in (start_qpos or {}).items()
        }
        self.start_eef_pose = {
            side: np.asarray(pose, dtype=np.float64).ravel().copy()
            for side, pose in (start_eef_pose or {}).items()
        }
        self.start_position_tolerance_m = float(start_position_tolerance_m)
        self.start_rotation_tolerance_rad = float(start_rotation_tolerance_rad)
        self.start_timeout_s = float(start_timeout_s)
        self.start_settle_s = float(start_settle_s)
        self.start_control_ramp_s = float(start_control_ramp_s)
        self.null_space_targets = {
            side: np.asarray(q, dtype=np.float64).ravel().copy()
            for side, q in (null_space_targets or {}).items()
        }
        self._set_null_space = set_null_space
        self._live_values = live_values if live_values is not None else (lambda: {})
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
        if self.start_qpos and self.start_control_ramp_s > 0.0:
            missing_limits = set(self.command_arms) - set(self.joint_limits)
            if missing_limits:
                raise ValueError(
                    "collection start ramp requires live follower joint limits for "
                    f"{sorted(missing_limits)}"
                )
        missing = set(self.command_arms) - set(self.start_qpos)
        if self.start_qpos and missing:
            raise ValueError(
                f"collection start_qpos is missing controlled arm(s) {sorted(missing)}"
            )
        if set(self.start_eef_pose) != set(self.start_qpos):
            raise ValueError(
                "collection start_eef_pose must contain the same arms as start_qpos; "
                "capture this task again with Record home pose"
            )
        if self.start_qpos and self._commanded_eef is None:
            raise ValueError(
                "collection start_qpos requires the commanded follower EEF stream"
            )
        for side, target in self.start_qpos.items():
            arm = self.command_arms.get(side)
            if arm is None:
                raise ValueError(f"collection start_qpos includes non-controlled side {side!r}")
            if arm.control.kind != "qpos":
                raise ValueError(
                    f"collection start_qpos requires qpos control, got "
                    f"{side}={arm.control.kind!r}"
                )
            expected = action_dim(arm.control)
            if target.shape != (expected,):
                raise ValueError(
                    f"collection start_qpos for {side} has shape {target.shape}; "
                    f"the qpos controller expects ({expected},)"
                )
            if not np.all(np.isfinite(target)):
                raise ValueError(f"collection start_qpos for {side} is not finite")
            pose = self.start_eef_pose[side]
            if pose.shape != (7,) or not np.all(np.isfinite(pose)):
                raise ValueError(
                    f"collection start_eef_pose for {side} must be a finite "
                    "[x,y,z,qw,qx,qy,qz] vector"
                )
            if float(np.linalg.norm(pose[3:])) <= 1e-12:
                raise ValueError(
                    f"collection start_eef_pose for {side} has a zero quaternion"
                )
        #: callable -> list[event]; defaults to no operator events (single episode).
        self._poll = events if events is not None else (lambda: [])
        #: operator-paced (keyboard) vs single-episode fallback bounded by stop.
        self._operator_paced = events is not None
        #: last-known REAL target per side, so a dropped leader read holds rather
        #: than stalling the whole recording (a fixed-width action must always be
        #: filled). Only ever populated from real leader samples.
        self._last_qd: dict = {}
        self._last_resolved_qd: dict = {}
        self._last_grip: dict = {}
        #: command-side hold state is independent from the 15 Hz recording action
        #: cache. Only the 200 Hz command worker touches these dictionaries.
        self._command_last_qd: dict = {}
        self._command_last_grip: dict = {}
        self._command_stop = threading.Event()
        self._command_error: Exception | None = None
        self._control_ramp_started_at: float | None = None
        self._control_ramp_from: dict[str, np.ndarray] = {}
        #: streams that blocked the most recent skipped tick (diagnostics).
        self._last_missing: list[str] = []
        self.episodes_done = 0

    def run(self, stop_event) -> None:
        rate = RateLimiter(self.frequency_hz)
        rate.reset()
        frames_in_ep = 0
        log.info(
            "collection: %d episode(s), recording at %.1f Hz for %s; "
            "commanding %s at %.1f Hz",
            self.num_episodes,
            self.frequency_hz,
            self.frames.action_sides,
            list(self.command_arms),
            self.command_frequency_hz,
        )
        ticks = 0
        recorded = 0
        recorded_at_last_beat = 0
        beat_every = max(1, int(self.frequency_hz * 2))  # ~2 s
        command_thread = None
        null_space_commanded = bool(self.null_space_targets)
        try:
            self._command_error = None
            if null_space_commanded:
                if self._set_null_space is None:
                    raise ValueError(
                        "null_space_targets requires a runtime FACTR control callback"
                    )
                # The task's configured vector is authoritative. Do not sample the
                # leader here: small start-pose variance is exactly what this bias
                # is intended to correct.
                self._set_null_space(self.null_space_targets, enabled=True)
            if self._prepare_episode(stop_event):
                command_thread = self._start_command_worker()

            while (
                not stop_event.is_set()
                and self.episodes_done < self.num_episodes
                and self._command_error is None
                and (not self.start_qpos or command_thread is not None)
            ):
                if self.tick():
                    frames_in_ep += 1
                    recorded += 1
                ticks += 1
                if ticks % beat_every == 0:
                    if recorded > recorded_at_last_beat:
                        log.info(
                            "collection: recording (%d frames this episode, %d total)",
                            frames_in_ep, recorded,
                        )
                    else:
                        # No frame recorded in the last interval — say why, loudly,
                        # so a stuck source (e.g. a camera that never grabs) is obvious.
                        log.warning(
                            "collection: NO frames recorded in the last ~2s — waiting "
                            "on stream(s) with no data yet: %s",
                            self._last_missing or "(unknown)",
                        )
                    recorded_at_last_beat = recorded
                reset_episode = False
                for event in self._poll():
                    if event == keyboard.END:
                        frames_in_ep = self._save(frames_in_ep)
                        reset_episode = self.episodes_done < self.num_episodes
                    elif event == keyboard.DISCARD:
                        if frames_in_ep:
                            log.info("discarding episode (%d frames)", frames_in_ep)
                        self.recorder.discard_episode()
                        frames_in_ep = 0
                        reset_episode = True
                    elif event == keyboard.STOP:
                        log.info("stop requested by operator")
                        stop_event.set()
                        reset_episode = False
                if reset_episode and not stop_event.is_set():
                    self._stop_command_worker(command_thread)
                    command_thread = None
                    if self._prepare_episode(stop_event):
                        command_thread = self._start_command_worker()
                        rate.reset()
                rate.sleep()
        finally:
            self._stop_command_worker(command_thread)
            if null_space_commanded and self._set_null_space is not None:
                try:
                    self._set_null_space(self.null_space_targets, enabled=False)
                except Exception:  # noqa: BLE001 - finish recorder teardown
                    log.exception(
                        "failed to disable FACTR null-space regulation during "
                        "shutdown; collection data will be finalized, but the "
                        "leader torque state is unknown"
                    )
            # Single-episode fallback (no keyboard): the run IS one episode, so
            # save whatever accrued when it stops (duration / Ctrl-C). Operator-
            # paced runs only save on an explicit END keypress — an in-progress
            # demo interrupted by STOP / shutdown is dropped, not half-saved.
            if not self._operator_paced:
                self._save(frames_in_ep)
            elif frames_in_ep:
                log.info("dropping %d unsaved frames (no END before stop)", frames_in_ep)
                self.recorder.discard_episode()
            self.recorder.finalize()
            log.info("collection finished: %d episode(s) recorded", self.episodes_done)

        if self._command_error is not None:
            raise RuntimeError(
                "FACTR teleop command worker failed"
            ) from self._command_error

    def _start_command_worker(self) -> threading.Thread | None:
        """Start leader-driven follower control after the episode start gate."""
        if not self.command_arms:
            return None
        self._command_stop.clear()
        # Post once synchronously so a fresh leader target is present before the
        # first recorder tick, then refresh it on the independent high-rate worker.
        self.command_tick()
        thread = threading.Thread(
            target=self._run_command_worker,
            name="collection-teleop-command",
            daemon=True,
        )
        thread.start()
        return thread

    def _stop_command_worker(self, thread: threading.Thread | None) -> None:
        self._command_stop.set()
        if thread is not None:
            thread.join()

    @staticmethod
    def _eef_errors(
        measured,
        target_pose: np.ndarray,
    ) -> tuple[float, float]:
        if measured is None:
            return float("inf"), float("inf")
        measured = np.asarray(measured, dtype=np.float64).ravel()
        target = np.asarray(target_pose, dtype=np.float64).ravel()
        if (
            measured.shape != (7,)
            or target.shape != (7,)
            or not np.all(np.isfinite(measured))
            or not np.all(np.isfinite(target))
        ):
            return float("inf"), float("inf")
        measured_quat = measured[3:]
        target_quat = target[3:]
        measured_norm = float(np.linalg.norm(measured_quat))
        target_norm = float(np.linalg.norm(target_quat))
        if measured_norm <= 1e-12 or target_norm <= 1e-12:
            return float("inf"), float("inf")
        # q and -q encode the same orientation.  RDK streams quaternions as
        # [qw,qx,qy,qz], so their shortest relative rotation is 2*acos(|dot|).
        quat_dot = abs(float(np.dot(
            measured_quat / measured_norm,
            target_quat / target_norm,
        )))
        return (
            float(np.linalg.norm(measured[:3] - target[:3])),
            float(2.0 * np.arccos(np.clip(quat_dot, 0.0, 1.0))),
        )

    def _matches_start_eef(self, side: str, measured) -> tuple[bool, float, float]:
        position_error, rotation_error = self._eef_errors(
            measured,
            self.start_eef_pose[side],
        )
        return (
            position_error <= self.start_position_tolerance_m
            and rotation_error <= self.start_rotation_tolerance_rad,
            position_error,
            rotation_error,
        )

    def _prepare_episode(self, stop_event) -> bool:
        """Move followers home and gate on the commanded follower RDK TCP pose.

        Only configured qpos is posted during this method; leader samples are
        observed but cannot command a follower until RDK FK of every calibrated
        ``factr/<side>`` command is within the configured position/rotation
        tolerances. The arm publishes FK only after its direct MoveJ to home has
        completed, so no redundant measured-follower gate is needed.
        """
        if not self.start_qpos:
            return True
        self._command_last_qd.clear()
        self._command_last_grip.clear()
        self._last_qd.clear()
        self._last_grip.clear()
        self._control_ramp_started_at = None
        self._control_ramp_from.clear()
        log.info(
            "collection episode %d: moving followers %s to configured start_qpos "
            "(EEF tol %.3fm / %.3frad, timeout %.0fs); teleop is gated",
            self.episodes_done + 1, list(self.start_qpos),
            self.start_position_tolerance_m, self.start_rotation_tolerance_rad,
            self.start_timeout_s,
        )
        rate = RateLimiter(max(self.command_frequency_hz, 20.0))
        rate.reset()
        deadline = time.monotonic() + self.start_timeout_s
        settled_since = None
        matched_leaders: dict = {}
        command_far = list(self.start_qpos)
        missing_leaders = list(self.start_qpos)
        command_errors = {
            side: (float("inf"), float("inf")) for side in self.start_qpos
        }
        while not stop_event.is_set():
            for side, target in self.start_qpos.items():
                arm = self.command_arms[side]
                self.brain.command(
                    side,
                    pack_streamed(
                        arm.control,
                        {"q_d": target, "dq_d": np.zeros_like(target)},
                    ),
                )

            matched_leaders = self._leaders()
            missing_leaders = [
                side for side in self.start_qpos if side not in matched_leaders
            ]
            commanded_poses = self._commanded_eef()
            command_far = []
            for side in self.start_qpos:
                matched, position_error, rotation_error = self._matches_start_eef(
                    side, commanded_poses.get(side)
                )
                command_errors[side] = (position_error, rotation_error)
                if not matched:
                    command_far.append(side)

            now = time.monotonic()
            if command_far or missing_leaders:
                settled_since = None
            else:
                settled_since = now if settled_since is None else settled_since
                if now - settled_since >= self.start_settle_s:
                    acts = self.frames.actions_from_leaders(matched_leaders)
                    for side in self.start_qpos:
                        # The first leader-driven tick blends from this exact home
                        # target instead of stepping directly to the leader.
                        self._command_last_qd[side] = self.start_qpos[side].copy()
                        self._command_last_grip[side] = acts["gripper"][side]
                        self._last_qd[side] = acts["q_d"][side]
                        self._last_grip[side] = acts["gripper"][side]
                    self._control_ramp_from = {
                        side: target.copy() for side, target in self.start_qpos.items()
                    }
                    self._control_ramp_started_at = now
                    log.info(
                        "collection episode %d: commanded RDK TCP poses match home; "
                        "teleop and recording enabled with a %.1fs "
                        "control ramp",
                        self.episodes_done + 1, self.start_control_ramp_s,
                    )
                    return True
            if now > deadline:
                raise RuntimeError(
                    "collection start EEF pose was not reached within "
                    f"{self.start_timeout_s:.0f}s (position tolerance "
                    f"{self.start_position_tolerance_m:.3f}m, rotation tolerance "
                    f"{self.start_rotation_tolerance_rad:.3f}rad): "
                    f"commanded errors {self._format_eef_errors(command_errors)}, "
                    f"missing fresh leaders {missing_leaders} — check for an "
                    "E-stop/fault and move each leader command onto the purple "
                    "start pose"
                )
            rate.sleep()
        log.info("collection stopped before the episode start_qpos gate completed")
        return False

    @staticmethod
    def _format_eef_errors(errors: dict[str, tuple[float, float]]) -> str:
        return ", ".join(
            f"{side}=({position:.3f}m, {rotation:.3f}rad)"
            for side, (position, rotation) in errors.items()
        )

    def _run_command_worker(self) -> None:
        """Continuously refresh follower mailboxes without blocking recording."""
        rate = RateLimiter(self.command_frequency_hz)
        rate.reset()
        try:
            while not self._command_stop.is_set():
                rate.sleep()
                if self._command_stop.is_set():
                    break
                self.command_tick()
        except Exception as exc:  # noqa: BLE001 - propagate across thread boundary
            self._command_error = exc
            self._command_stop.set()
            log.exception("collection FACTR teleop command worker failed")

    def command_tick(self) -> None:
        """Read the latest leaders and post one follower command update.

        A side is never commanded before its first real leader sample. After that,
        the most recent real target is held through a transient dropout, preserving
        the collection path's existing behavior while refreshing at the brain's
        native cadence.
        """
        leaders = self._leaders()
        acts = self.frames.actions_from_leaders(leaders)
        q_d, gripper = acts["q_d"], acts["gripper"]

        ramp_alpha = 1.0
        if self._control_ramp_started_at is not None and self.start_control_ramp_s > 0.0:
            ramp_alpha = min(
                1.0,
                max(
                    0.0,
                    (time.monotonic() - self._control_ramp_started_at)
                    / self.start_control_ramp_s,
                ),
            )

        for side in self.command_arms:
            if side in q_d:
                target = np.asarray(q_d[side], dtype=np.float64)
                ramp_from = self._control_ramp_from.get(side)
                if ramp_from is not None and ramp_alpha < 1.0:
                    lower, upper = self.joint_limits[side]
                    reference = self._command_last_qd.get(side, ramp_from)
                    resolved_target = resolve_and_clip_joint_target(
                        target, reference, lower, upper
                    )
                    # Both endpoints now inhabit the same live-limit-valid follower
                    # branch. Linear interpolation cannot traverse an encoder turn
                    # or leave the convex joint-limit interval.
                    target = ramp_from + ramp_alpha * (resolved_target - ramp_from)
                self._command_last_qd[side] = target
                self._command_last_grip[side] = gripper[side]

        if self._control_ramp_started_at is not None and ramp_alpha >= 1.0:
            log.info("collection control ramp complete; live leader control at full scale")
            self._control_ramp_started_at = None
            self._control_ramp_from.clear()

        for side, arm in self.command_arms.items():
            target = self._command_last_qd.get(side)
            if target is None:
                continue
            if arm.control.kind == "qpos":
                setpoint = pack_streamed(
                    arm.control, {"q_d": target, "dq_d": np.zeros_like(target)}
                )
                self.brain.command(side, setpoint)
            self.brain.command_gripper(side, self._command_last_grip[side])

    def tick(self) -> bool:
        """Read and record one 15 Hz frame. Returns True if a frame was recorded."""
        # Fresh leader samples only — a dropped-out side is simply absent this tick.
        leaders = self._leaders()
        acts = self.frames.actions_from_leaders(leaders)
        q_d, gripper = acts["q_d"], acts["gripper"]

        # A leader angle may be on an arbitrary multi-turn encoder branch. For an
        # actuated side, record the target returned by the follower boundary, not
        # that raw branch. The original converted/raw leader samples remain in the
        # observation.factr fields for diagnostics and calibration.
        resolved = self._commanded_q() if self._commanded_q is not None else {}
        for side in self.command_arms:
            if self._commanded_q is None:
                continue
            if side in resolved:
                value = np.asarray(resolved[side], dtype=np.float64).reshape(-1)
                self._last_resolved_qd[side] = value.copy()
                q_d[side] = value
            elif side in self._last_resolved_qd:
                q_d[side] = self._last_resolved_qd[side].copy()
            else:
                self._last_missing = [commanded_joint_stream_name(side)]
                return False

        # Fill every recorded action side: fresh reading if we got one, else hold the
        # last known (or zeros before the first). A fixed-width action must always be
        # complete, so a transiently-unreachable leader can't drop the whole frame.
        for side in self.frames.action_sides:
            if side in q_d:
                self._last_qd[side] = q_d[side]
            else:
                q_d[side] = self._last_qd.get(side, np.zeros(self.frames.action_dof(side)))
            if side in gripper:
                self._last_grip[side] = gripper[side]
            else:
                gripper[side] = self._last_grip.get(side, 0.0)

        observation = self.brain.observe()
        frame = self.frames.build(observation, q_d, gripper)
        if frame is None:
            self._last_missing = self.frames.missing_streams(observation)
            return False
        add_synchronized = getattr(
            self.recorder, "add_synchronized_frame", None
        )
        if add_synchronized is None:
            # Preserve the reusable loop's small historical fake/custom-recorder
            # contract. Live nodes always install the shared EpisodeRecorder.
            self.recorder.add_frame(frame)
        else:
            add_synchronized(
                frame,
                live_snapshot=observation,
                live_values=self._live_values(),
                tick_timestamp_ns=time.monotonic_ns(),
            )
        return True

    def _save(self, frames_in_ep: int) -> int:
        if frames_in_ep <= 0:
            return 0
        # save_episode() drains the video encoder — for a long episode that is
        # thousands of frames and can take many seconds. Announce it so a Ctrl-C /
        # dashboard-Stop save that is legitimately busy is not mistaken for a hang
        # (the shutdown path grants a generous window for exactly this — see
        # RuntimeCfg.save_grace_s).
        log.info("saving episode (%d frames) — finalizing video encode, please wait…",
                 frames_in_ep)
        self.recorder.save_episode()
        self.episodes_done += 1
        log.info(
            "saved episode %d/%d (%d frames)",
            self.episodes_done, self.num_episodes, frames_in_ep,
        )
        return 0


class CollectionNode(ProcessNode):
    """Live-system process node: attach, teleop + command, record to LeRobot.

    Takes the whole :class:`TaskCfg` (instruction + shared ``state_signals`` +
    the collection template) plus the run-wide :class:`RecordingCfg` (dataset
    export machinery — destination root, encoders, writer threading).
    """

    def __init__(
        self,
        task: TaskCfg,
        runtime: RuntimeCfg,
        factr: FactrCfg,
        brain: BrainCfg,
        recording: RecordingCfg,
        run_id: str,
        arms: dict[str, ArmCfg],
        cameras: dict[str, CameraCfg],
    ) -> None:
        self.name = "collection"
        self.task = task
        self.cfg = task.collection
        self.runtime = runtime
        self.factr_cfg = factr
        self.brain_cfg = brain
        self.recording = recording
        self.run_id = run_id
        self.arms = arms
        self.cameras = cameras
        self.live_visualization_stream_names = (
            configured_visualization_stream_names(arms, cameras, factr)
        )
        # Numeric source-rate streams are drained into a lossless Parquet
        # sidecar. Camera/policy rows remain at CollectionCfg.frequency_hz.
        self.full_rate_stream_names = list(dict.fromkeys([
            *(
                f"{side}/{signal}"
                for side, arm in arms.items()
                for signal in arm.streams
            ),
            *(
                f"{side}/{GRIPPER_STATE_SIGNAL}"
                for side, arm in arms.items()
                if arm.gripper.enabled
            ),
            *(
                name
                for side in arms
                for name in (
                    factr_stream_name(side),
                    raw_factr_stream_name(side),
                )
            ),
        ]))

    def run(self, stop_event) -> None:
        # Record the teleop action for EVERY arm (each has a FACTR leader + a
        # convention); this is independent of actuation. Only control-enabled arms
        # are commanded — the rest are recorded but not driven (a warning notes it).
        record_sides = list(self.arms)
        command_sides = [s for s, arm in self.arms.items() if arm.control_enabled]
        if not command_sides:
            log.warning(
                "collection: no arm has control_enabled=true — recording teleop "
                "state + action + images, but NOT driving the arms. Enable control "
                "to actuate, e.g. arms.left.control_enabled=true.",
            )
        start_qpos = {}
        start_eef_pose = {}
        null_space_targets = {}
        if self.cfg.start_qpos:
            null_space_targets = {
                side: list(self.cfg.start_qpos[side])
                for side in self.factr_cfg.servers
                if side in self.cfg.start_qpos
            }
        if self.cfg.start_qpos and command_sides:
            missing = set(command_sides) - set(self.cfg.start_qpos)
            if missing:
                raise ValueError(
                    "task.collection.start_qpos is missing controlled arm(s) "
                    f"{sorted(missing)}"
                )
            start_qpos = {
                side: list(self.cfg.start_qpos[side]) for side in command_sides
            }
            missing_eef = set(command_sides) - set(self.cfg.start_eef_pose)
            if missing_eef:
                raise ValueError(
                    "task.collection.start_eef_pose is missing controlled arm(s) "
                    f"{sorted(missing_eef)}; capture this task with Record home pose"
                )
            start_eef_pose = {
                side: list(self.cfg.start_eef_pose[side]) for side in command_sides
            }
        builder = FrameBuilder(
            self.arms, record_sides, self.cameras, self.task.language_instruction,
            self.task.state_signals, video=self.recording.video,
        )
        registry = StreamRegistry(self.runtime.runtime_dir, self.run_id)
        # Subscribe the factr/<side> leader streams alongside proprio + cameras:
        # the loop reads the SAME samples the dashboard renders (one source of
        # truth). The brain stays a generic stream consumer — FACTR semantics
        # (names, freshness) come from the factr helpers.
        subscribe = list(dict.fromkeys([
            *builder.stream_names,
            *leader_stream_names(self.factr_cfg),
            *(joint_limits_stream_name(side) for side in command_sides),
            *self.live_visualization_stream_names,
            *self.full_rate_stream_names,
        ]))
        brain = Brain(registry, subscribe, self.brain_cfg.attach_timeout_s)
        try:
            brain.attach(stop_event=stop_event)
        except AttachAborted:
            log.info("collection attach aborted by shutdown")
            brain.close()
            return
        # Membership/order comes from the task+rig selection, but all dimensions
        # and logical sample shapes come from the producer manifests we attached.
        builder.bind_stream_metadata(brain.stream_metadata)
        follower_joint_limits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for side in command_sides:
            name = joint_limits_stream_name(side)
            deadline = time.monotonic() + self.brain_cfg.attach_timeout_s
            sample = brain.latest(name)
            while sample.n == 0 and time.monotonic() < deadline:
                if stop_event.is_set():
                    brain.close()
                    return
                time.sleep(0.01)
                sample = brain.latest(name)
            if sample.n == 0:
                brain.close()
                raise RuntimeError(f"follower joint-limit stream {name!r} has no sample")
            limits = np.asarray(sample.newest, dtype=np.float64).reshape(-1)
            dof = self.arms[side].dof
            if limits.shape != (2 * dof,) or not np.all(np.isfinite(limits)):
                brain.close()
                raise RuntimeError(
                    f"follower joint-limit stream {name!r} must contain "
                    f"{2 * dof} finite values"
                )
            lower, upper = limits[:dof].copy(), limits[dof:].copy()
            if np.any(lower > upper):
                brain.close()
                raise RuntimeError(f"follower joint-limit stream {name!r} is inverted")
            follower_joint_limits[side] = (lower, upper)
        live_stream_metadata = {
            name: brain.stream_metadata[name]
            for name in self.live_visualization_stream_names
        }
        live_aliases = {
            name: feature
            for name, feature in builder.image_stream_features.items()
            if name in live_stream_metadata
        }
        # Launch-time teleop preflight: every configured leader must be streaming
        # fresh data before we start recording (the producer publishes its streams
        # immediately, so the attach above proves existence, not data). A missing
        # leader would otherwise be silently tolerated (the loop records zero
        # actions and commands nothing), so fail fast with a clear error — it
        # propagates as a non-zero exit and the dashboard surfaces it as an error
        # popup. Cameras + arm proprio get the same treatment via brain.attach().
        try:
            wait_leaders_fresh(
                brain, self.factr_cfg, self.brain_cfg.attach_timeout_s,
                stop_event=stop_event,
            )
        except FactrError:
            brain.close()
            raise

        control_registry = StreamRegistry(
            self.runtime.runtime_dir, self.run_id, sub="control"
        )
        specs_by_side = {}
        for side in command_sides:
            arm = self.arms[side]
            specs = control_specs(side, arm.control)
            if arm.gripper.enabled:
                specs[GRIPPER] = gripper_spec(side, arm.control.channel)
            specs_by_side[side] = specs
        brain.open_control(control_registry, specs_by_side)
        command_arms = {side: self.arms[side] for side in command_sides}
        # Leader conversion and gripper normalization already happened at FACTR ingestion.
        conventions = {}

        # Purple start-pose ghosts use the existing joint-target stream understood
        # by both viewers. Publish before the potentially long start gate so the
        # operator can use the target while matching the leaders.
        start_writers: dict[str, StreamWriter] = {}
        commanded_eef_readers: dict[str, StreamReader] = {}
        commanded_q_readers: dict[str, StreamReader] = {}
        command_setpoint_readers: dict[str, StreamReader] = {}
        latest_collection_visualization: dict[str, tuple[np.ndarray, int]] = {}
        factr_control = FactrClient.from_config(
            self.factr_cfg, sim=self.runtime.sim
        )
        try:
            for side in command_sides:
                names = [control_channel_name(side, SETPOINT)]
                if self.arms[side].gripper.enabled:
                    names.append(gripper_channel_name(side))
                for name in names:
                    entry = control_registry.get(name)
                    if entry is None:
                        raise RuntimeError(
                            f"collection control input stream {name!r} disappeared"
                        )
                    command_setpoint_readers[name] = StreamReader.attach(entry)
            for side, target in start_qpos.items():
                name = start_qpos_stream_name(side)
                writer = StreamWriter.create(
                    StreamSpec(
                        name=name, dim=len(target), capacity=16,
                        dtype="float64", rate_hz=1.0,
                    ),
                    self.run_id,
                    registry,
                )
                value = np.ascontiguousarray(target, dtype=np.float64)
                t_ns = time.monotonic_ns()
                writer.write(value, t_ns=t_ns)
                start_writers[side] = writer
                latest_collection_visualization[name] = (value.copy(), t_ns)

            def commanded_eef() -> dict[str, np.ndarray]:
                # Attach lazily while _prepare_episode is already posting home.
                # Waiting here before the loop would deadlock MoveJ: the arm needs
                # that first home setpoint before it can start control/FK output.
                for side in start_qpos:
                    if side in commanded_eef_readers:
                        continue
                    entry = registry.get(f"eval/{side}/eef_horizon")
                    if entry is not None:
                        commanded_eef_readers[side] = StreamReader.attach(entry)
                now_ns = time.monotonic_ns()
                max_age_ns = int(float(self.factr_cfg.max_age_s) * 1e9)
                poses: dict[str, np.ndarray] = {}
                for side, reader in commanded_eef_readers.items():
                    sample = reader.latest()
                    if sample.n and now_ns - sample.newest_t_ns <= max_age_ns:
                        pose = np.asarray(sample.newest, dtype=np.float64)
                        poses[side] = pose
                        latest_collection_visualization[
                            f"eval/{side}/eef_horizon"
                        ] = (pose.copy(), int(sample.newest_t_ns))
                return poses

            def commanded_q() -> dict[str, np.ndarray]:
                # Arm-side writers appear only after the control channels open,
                # so attach lazily just like the commanded-FK stream above.
                for side in command_sides:
                    if side in commanded_q_readers:
                        continue
                    entry = registry.get(commanded_joint_stream_name(side))
                    if entry is not None:
                        commanded_q_readers[side] = StreamReader.attach(entry)
                now_ns = time.monotonic_ns()
                max_age_ns = int(float(self.factr_cfg.max_age_s) * 1e9)
                targets: dict[str, np.ndarray] = {}
                for side, reader in commanded_q_readers.items():
                    sample = reader.latest()
                    if sample.n and now_ns - sample.newest_t_ns <= max_age_ns:
                        targets[side] = np.asarray(
                            sample.newest, dtype=np.float64
                        ).copy()
                return targets

            def recording_live_values() -> dict[str, tuple[np.ndarray, int]]:
                # Refresh the native commanded-FK stream at recording cadence;
                # the configured start-q target remains present from publication.
                commanded_eef()
                return dict(latest_collection_visualization)

            def full_rate_sources() -> dict[str, StreamReader]:
                """Current source-rate telemetry readers for this episode.

                Follower state and FACTR desired commands exist for the whole
                run. Effective q_d streams appear only after arm control starts,
                so include their lazily attached readers as they become available.
                """
                sources = {
                    name: brain.reader(name) for name in self.full_rate_stream_names
                }
                sources.update({
                    commanded_joint_stream_name(side): reader
                    for side, reader in commanded_q_readers.items()
                })
                sources.update(command_setpoint_readers)
                return sources

            # LeRobot recorder — raises RecorderUnavailable if lerobot is not installed
            # or an existing dataset's schema doesn't match this rig's features
            # (run_node catches, logs, and brings the system down with a clear message).
            recorder = EpisodeRecorder.create(
                self.cfg,
                self.recording,
                builder.features(),
                dataset_kind="collection",
                dataset_metadata={
                    "task": {
                        "instruction": self.task.language_instruction,
                        "collection_repo_id": self.cfg.repo_id,
                    }
                },
                run_id=self.run_id,
                live_stream_metadata=live_stream_metadata,
                live_stream_aliases=live_aliases,
                derived_stream_shapes=_collection_visualization_stream_shapes(
                    self.arms,
                    self.cfg.start_qpos,
                ),
                full_rate_sources=full_rate_sources,
            )
            with keyboard.EpisodeControl() as keys:
                events = keys.poll if (keys.active and self.recording.keyboard) else None
                loop = CollectionLoop(
                    brain, builder, recorder, command_arms, conventions,
                    leaders=lambda: fresh_leader_positions(brain, self.factr_cfg),
                    commanded_eef=commanded_eef,
                    commanded_q=commanded_q,
                    joint_limits=follower_joint_limits,
                    frequency_hz=self.cfg.frequency_hz,
                    command_frequency_hz=self.brain_cfg.rate_hz,
                    num_episodes=self.cfg.num_episodes,
                    events=events,
                    start_qpos=start_qpos,
                    start_eef_pose=start_eef_pose,
                    start_position_tolerance_m=self.cfg.start_position_tolerance_m,
                    start_rotation_tolerance_rad=self.cfg.start_rotation_tolerance_rad,
                    start_timeout_s=self.cfg.start_timeout_s,
                    start_settle_s=self.cfg.start_settle_s,
                    start_control_ramp_s=self.cfg.start_control_ramp_s,
                    null_space_targets=null_space_targets,
                    set_null_space=factr_control.set_null_space,
                    live_values=recording_live_values,
                )
                loop.run(stop_event)
        finally:
            factr_control.close()
            for reader in commanded_eef_readers.values():
                try:
                    reader.close()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error closing collection commanded-EEF reader")
            for reader in commanded_q_readers.values():
                try:
                    reader.close()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error closing collection commanded-joint reader")
            for reader in command_setpoint_readers.values():
                try:
                    reader.close()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error closing collection setpoint reader")
            for side, writer in start_writers.items():
                try:
                    writer.close()
                    writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error releasing collection start-qpos stream for %s", side)
                registry.remove(start_qpos_stream_name(side))
            # Hand control back cleanly: STOP the arms (they exit their control
            # session at once instead of riding the deadman), then unlink channels.
            self.mark_control_released()
            brain.stop_arms()
            brain.close()
