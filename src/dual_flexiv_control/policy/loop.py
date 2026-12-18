"""The eval loop: observe, query the policy, and drive the arms.

:class:`EvalLoop` is the reusable core (takes an already-attached
:class:`~dual_flexiv_control.brain.Brain`, an :class:`ObservationBuilder`, a
:class:`~.client.Policy`, and a
:class:`~dual_flexiv_control.layout.DFCStateActionLayout`) so it runs
in-process in tests with fakes. :class:`EvalNode` wraps it in the standard
spawned-process shape for the live system.

Each tick at :attr:`EvalCfg.frequency_hz` (one policy *timestep*):

1. snapshot every subscribed stream (proprio + all cameras) at one instant
   (software synchronisation, same as collection),
2. if the pending action chunk is empty, build the canonical observation and
   query the policy for a fresh chunk (keeping the first ``replan_steps``
   actions — receding horizon; 0 keeps the whole chunk),
3. preserve the 15 Hz policy/recording clock while sampling adjacent qpos
   waypoints at 200 Hz with timestamp-based joint-space linear interpolation,
4. pass each command through the shared repeat/eval executor for strict binary
   gripper thresholding, controller packing, and control-channel posting.

With ``policy.rtc.enabled``, step 2 runs in a dedicated inference worker while
the current chunk keeps executing. Each replacement is guided by the current
chunk's unexecuted continuous-action tail, delay-aligned, and swapped only at a
policy-rate boundary.

Rollouts are bounded by :attr:`EvalCfg.num_timesteps` and the shared stop event.
Continuous skill rollouts omit the timestep limit and remain under operator
and watchdog control. Incomplete observations and transient policy
failures *hold* (no setpoint posted, timestep not counted) — the arms' deadman
then parks them at the last target, exactly as during a teleop dropout.

For visualization, the node publishes each arm's complete predicted policy
path once per inference. Joint kinds retain every absolute ``qpos`` row or
accumulate every ``delta_qpos`` row from measured ``q``; their rows share a
timestamp on ``eval/<side>/q_horizon``. Cartesian kinds publish a base-frame TCP
endpoint on ``eval/<side>/eef_horizon``; ``force`` predicts no motion. The
metrics viewer poses a purple ghost at the final joint row and evaluates FK at
every row to trace the complete predicted path. Visualization does not
require actuation: with no control-enabled arm the rollout is a *dry run* — the
policy is still queried over the full action space and its predictions are
published, but no setpoints are posted.
"""

from __future__ import annotations

import logging
import math
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..action_execution import ActionExecutor
from ..action_execution import hold_stream_names
from ..action_execution import interpolate_qpos_action
from ..brain import Brain
from ..collection.full_rate import FullRateSources
from ..collection.provenance import RecordingProvenance
from ..control.dynamic import controller_specs
from ..configs import ArmCfg
from ..configs import BrainCfg
from ..configs import CameraCfg
from ..configs import FactrCfg
from ..configs import PolicyCfg
from ..configs import RecordingCfg
from ..configs import RTCCfg
from ..configs import RuntimeCfg
from ..configs import TaskCfg
from ..configs import is_continuous_skill
from ..control import DEFAULT_COMMAND_FREQUENCY_HZ
from ..control import GRIPPER
from ..control import action_dim
from ..control import action_field
from ..control import control_specs
from ..control import estimate_chunk_trajectory
from ..control import gripper_spec
from ..control import horizon_kind
from ..control import horizon_signals
from ..control import pack_action
from ..layout import DFCStateActionLayout
from ..policy_streams import depth_stream_name
from ..process import ProcessNode
from ..process import RateLimiter
from ..recording import EpisodeRecorder
from ..recording import configured_full_rate_stream_names
from ..recording import configured_visualization_stream_names
from ..run_reports import EVAL_END
from ..run_reports import SAVED_EPISODE
from ..run_reports import write_report
from ..streams.registry import AttachAborted
from ..streams.registry import StreamRegistry
from ..streams.spec import StreamSpec
from ..streams.stream import StreamWriter
from .client import Policy
from .client import PolicyError
from .client import build_policy
from .observation import ObservationBuilder
from .recording import EvalFrameBuilder
from .recording import eval_repo_id
from .recording import evaluation_metadata
from .rl import DEFAULT_RL_PROPRIO_SIGNALS
from .rl import RLStepBuilder
from .stream import StreamSession

log = logging.getLogger(__name__)

_MIN_INITIAL_POSE_POST_HZ = 20.0
#: A joint reading older than this is not evidence of where the arm is. When a
#: run takes control the arm process hands the robot to the native controller,
#: which publishes nothing for the ~1-2 s it needs to connect; the last reading
#: from before the handover must not count as "the arm has reached home".
MAX_JOINT_SAMPLE_AGE_S = 0.25


def joint_sample_is_live(samples, max_age_s: float = MAX_JOINT_SAMPLE_AGE_S) -> bool:
    """Whether the newest sample of a joint stream is recent enough to act on.

    A sample without a timestamp (0) cannot be judged and is taken as live.
    """
    if not samples.n:
        return False
    t_ns = samples.newest_t_ns
    if t_ns is None or t_ns <= 0:
        return True
    return (time.monotonic_ns() - int(t_ns)) <= max_age_s * 1e9

# Producer stream whose payload defines the width of each policy action field.
# Control config chooses the semantic field/kind; the attached arm stream owns
# its actual dimension.
_ACTION_SIGNAL = {
    "q_d": "q",
    "delta_q_d": "q",
    "dq_d": "dq",
    "pose_d": "eef",
    "twist_d": "eef_vel",
    "wrench_d": "wrench",
}


@dataclass(frozen=True)
class _RTCActionRow:
    action: np.ndarray
    raw_prediction: np.ndarray
    inference_index: int
    chunk_step: int


def _action_stream_name(side: str, ctrl_cfg) -> str:
    return f"{side}/{_ACTION_SIGNAL[action_field(ctrl_cfg)]}"


def _layout_from_stream_metadata(arms, state_signals, action_sides, metadata):
    """Build the policy layout from attached arm producer contracts."""
    state_dims = {
        (side, signal): int(metadata[f"{side}/{signal}"].dim)
        for side in arms
        for signal in state_signals
    }
    action_dims = {
        side: int(metadata[_action_stream_name(side, arms[side].control)].dim)
        for side in action_sides
    }
    return DFCStateActionLayout.from_arms(
        arms,
        state_signals,
        action_sides,
        state_dims=state_dims,
        action_dims=action_dims,
    )


def horizon_stream_name(side: str) -> str:
    """Stream carrying ``side``'s joint target at the end of the policy horizon."""
    return f"eval/{side}/q_horizon"


def eef_horizon_stream_name(side: str) -> str:
    """Stream carrying ``side``'s estimated base-frame TCP position ``[x y z]`` at
    the end of the policy horizon (cartesian control kinds, which have no joint
    target to pose a ghost from)."""
    return f"eval/{side}/eef_horizon"


def raw_prediction_stream_name(side: str) -> str:
    """Stream carrying the policy's untouched per-side horizon-end action.

    The vector is the side's primary action block followed by its gripper value,
    sliced directly from the validated policy output before horizon estimation,
    integration, controller packing, or unit-specific visualization.
    """
    return f"eval/{side}/raw_prediction"


def comm_stream_name() -> str:
    """Stream of policy-server comm events: ``[kind, seq, elapsed_s]`` per event.

    ``kind`` is a :mod:`~.client` comm constant (``COMM_SENT`` / ``COMM_RECV`` /
    ``COMM_ERROR``), ``seq`` the 1-based inference request it belongs to, and
    ``elapsed_s`` the round-trip (or time-to-failure) — 0 on the SENT event. The
    ring's own per-sample timestamps carry *when* each packet left / arrived;
    the dashboard mirror reads them to plot send/receive activity live.
    """
    return "eval/policy_comm"


# Historical private name retained for callers/tests while ownership lives in the
# shared recording module used by collection, eval, and skill replay.
_configured_visualization_stream_names = configured_visualization_stream_names


def _recording_stream_names(visualization, policy, unavailable_cameras=()):
    # Rig-generated depth isn't a raw camera view. Resolve this in the spawned
    # eval process, after the selected profile has populated policy.depth.
    depth = (depth_stream_name(c) for c in policy.depth or {} if c not in unavailable_cameras)
    return list(dict.fromkeys([*visualization, *depth]))


def _eval_visualization_stream_shapes(
    layout: DFCStateActionLayout, arms: dict[str, ArmCfg]
) -> dict[str, tuple[int, ...]]:
    """Shapes of the eval-owned streams rendered by the live visualizers."""
    shapes: dict[str, tuple[int, ...]] = {comm_stream_name(): (3,)}
    for side in layout.sides:
        shapes[raw_prediction_stream_name(side)] = (layout.action_dof(side) + 1,)
        kind = horizon_kind(arms[side].control)
        if kind == "q":
            shapes[horizon_stream_name(side)] = (layout.action_dof(side),)
        elif kind == "eef":
            shapes[eef_horizon_stream_name(side)] = (3,)
    return shapes


class EvalLoop:
    """Drives one attached Brain through a fixed-horizon policy rollout."""

    def __init__(
        self,
        brain: Brain,
        observer: ObservationBuilder,
        policy: Policy,
        layout: DFCStateActionLayout,
        control_arms: dict[str, ArmCfg],
        frequency_hz: float = 15.0,
        num_timesteps: int = 1,
        replan_steps: int = 0,
        command_frequency_hz: float = DEFAULT_COMMAND_FREQUENCY_HZ,
        initial_q: dict[str, np.ndarray] | None = None,
        initial_pose_tolerance: float = 0.05,
        initial_pose_timeout_s: float = 60.0,
        initial_pose_settle_s: float = 0.5,
        max_consecutive_errors: int = 3,
        rtc_cfg: RTCCfg | None = None,
        on_raw_prediction=None,
        on_chunk=None,
        on_trajectory=None,
        on_step=None,
        horizon_arms: dict[str, ArmCfg] | None = None,
        on_step_snapshot=None,
        on_rl_step=None,
        rl_proprio_signals=DEFAULT_RL_PROPRIO_SIGNALS,
        eef_bounds: dict | None = None,
        gripper_sides=None,
        gripper_closed_lock_steps: int = 0,
        gripper_closed_lock_s: float = 0.0,
    ) -> None:
        self.brain = brain
        self.observer = observer
        #: ``{side: (min_xyz, max_xyz)}`` workspace box for the measured EEF
        #: (``<side>/eef``); leaving it ends the rollout (see :meth:`_eef_within_bounds`).
        self.eef_bounds = {
            side: (
                np.asarray(lo, dtype=np.float64).reshape(3),
                np.asarray(hi, dtype=np.float64).reshape(3),
            )
            for side, (lo, hi) in (eef_bounds or {}).items()
        }
        #: Why the rollout ended before its horizon, when the loop itself ended it.
        self.stop_reason: str | None = None
        self.policy = policy
        self.layout = layout
        self.control_arms = control_arms
        self.frequency_hz = frequency_hz
        self.num_timesteps = max(1, int(num_timesteps))
        self.replan_steps = int(replan_steps)
        self.command_frequency_hz = float(command_frequency_hz)
        if self.command_frequency_hz <= 0.0:
            raise ValueError("command_frequency_hz must be positive")
        self.initial_q = {
            side: np.asarray(q, dtype=np.float64).ravel().copy()
            for side, q in (initial_q or {}).items()
        }
        self.initial_pose_tolerance = float(initial_pose_tolerance)
        self.initial_pose_timeout_s = float(initial_pose_timeout_s)
        self.initial_pose_settle_s = float(initial_pose_settle_s)
        if self.initial_pose_tolerance <= 0.0:
            raise ValueError("initial_pose_tolerance must be positive")
        if self.initial_pose_timeout_s <= 0.0:
            raise ValueError("initial_pose_timeout_s must be positive")
        if self.initial_pose_settle_s < 0.0:
            raise ValueError("initial_pose_settle_s cannot be negative")
        for side, target in self.initial_q.items():
            arm = self.control_arms.get(side)
            if arm is None:
                raise ValueError(f"initial pose includes non-controlled side {side!r}")
            if arm.control.kind not in {"qpos", "delta_qpos"}:
                raise ValueError(
                    f"cannot move {side} to the configured home joint pose with "
                    f"{arm.control.kind!r} control; select a qpos/delta_qpos controller "
                    "or set task.eval.move_to_home=false"
                )
            expected = action_dim(arm.control)
            if target.shape != (expected,):
                raise ValueError(
                    f"configured home pose for {side} has shape {target.shape}; "
                    f"the qpos controller expects ({expected},)"
                )
            if not np.all(np.isfinite(target)):
                raise ValueError(f"configured home pose for {side} is not finite")
        self.max_consecutive_errors = max(1, int(max_consecutive_errors))
        self.rtc_cfg = rtc_cfg
        if getattr(self.rtc_cfg, "enabled", False):
            if self.replan_steps:
                raise ValueError("RTC requires replan_steps=0")
            if not hasattr(self.policy, "infer_rtc"):
                raise ValueError("RTC requires an RTC-capable remote policy")
            incompatible = [
                side
                for side, arm in self.control_arms.items()
                if arm.control.kind != "qpos"
            ]
            if incompatible:
                raise ValueError(
                    "RTC currently supports absolute qpos control only; "
                    f"incompatible sides: {incompatible}"
                )
        #: callable ``{side: vector} -> None`` receiving the untouched final row
        #: of each inferred action chunk, split per side only (viz hook).
        self._on_raw_prediction = on_raw_prediction
        #: callable ``{side: ("q"|"eef", vector)} -> None``, invoked once per
        #: inference with each arm's estimated chunk-end state (viz hook — EvalNode
        #: publishes them on ``eval/<side>/{q,eef}_horizon``). Never fatal.
        self._on_chunk = on_chunk
        #: callable ``{side: ("q"|"eef", (steps, dim) path)} -> None``. It receives
        #: every integrated/absolute point in the policy chunk for path rendering.
        self._on_trajectory = on_trajectory
        #: fatal recording hook called once per executed policy timestep with
        #: (observation, exact source action row, packed source endpoint, raw
        #: full-chunk endpoint, inference index, chunk step). Its established
        #: six-argument contract is retained for external EvalLoop users.
        self._on_step = on_step
        #: Internal extended recording hook carrying the same six values plus
        #: the raw synchronized stream snapshot needed by the full-viz recorder.
        self._on_step_snapshot = on_step_snapshot
        #: Public RL hook called once per executed source policy waypoint with an
        #: RLStep containing synchronized q/dq, external torque, action, and the
        #: fixed zero reward. It is independent of the recording hook.
        self._on_rl_step = on_rl_step
        self._rl_step_builder = (
            RLStepBuilder(layout.state_sides, rl_proprio_signals)
            if on_rl_step is not None
            else None
        )
        #: arms the horizon estimate covers (viz): every layout side, not just the
        #: driven ones — a dry run still predicts. Defaults to ``control_arms``.
        self.horizon_arms = horizon_arms if horizon_arms is not None else control_arms
        self.timesteps_done = 0
        self.inferences = 0
        self._pending: deque[np.ndarray] = deque()
        self._holds = 0  # consecutive held ticks, for ~1 Hz hold diagnostics
        self._consecutive_policy_errors = 0
        self._raw_prediction: np.ndarray | None = None
        self._chunk_step = 0
        self._executed_steps = 0
        self._last_source_action: np.ndarray | None = None
        self._lookahead_action: np.ndarray | None = None
        self.action_executor = ActionExecutor(
            brain,
            layout,
            control_arms,
            gripper_sides=gripper_sides,
            gripper_closed_lock_steps=gripper_closed_lock_steps,
            gripper_closed_lock_s=gripper_closed_lock_s,
        )

    def _eef_within_bounds(self) -> bool:
        """False (and ``stop_reason`` set) once a bounded arm's measured EEF leaves its box.

        Reads only the newest ``<side>/eef`` sample, so it is cheap enough for every
        tick. A side with no sample yet is not judged.
        """
        if self.stop_reason is not None:
            return False
        for side, (lo, hi) in self.eef_bounds.items():
            samples = self.brain.latest(f"{side}/eef")
            if not samples.n:
                continue
            position = np.asarray(samples.newest, dtype=np.float64).reshape(-1)[:3]
            if not np.all(np.isfinite(position)):
                continue
            below, above = position < lo, position > hi
            if below.any() or above.any():
                axes = ", ".join(
                    f"{axis}={position[i]:.3f} m "
                    + (f"< {lo[i]:.3f}" if below[i] else f"> {hi[i]:.3f}")
                    for i, axis in enumerate("xyz")
                    if below[i] or above[i]
                )
                self.stop_reason = f"eef_out_of_bounds: {side} EEF left the eval workspace ({axes})"
                log.warning(
                    "stopping eval at step %d/%d: %s",
                    self.timesteps_done, self.num_timesteps, self.stop_reason,
                )
                return False
        return True

    def run(self, stop_event) -> None:
        if getattr(self.policy, "streaming", False):
            # An external program pushes targets; nothing here calls infer().
            from .stream import run_stream_rollout  # noqa: PLC0415

            run_stream_rollout(self, stop_event)
            return
        if not self._move_to_initial_pose(stop_event):
            return
        if getattr(self.rtc_cfg, "enabled", False):
            self._run_rtc(stop_event)
            return
        qpos_interpolation = bool(self.control_arms) and all(
            arm.control.kind == "qpos" for arm in self.control_arms.values()
        ) and self.command_frequency_hz > self.frequency_hz
        if qpos_interpolation:
            self._run_interpolated(stop_event)
            return
        rate = RateLimiter(self.frequency_hz)
        rate.reset()
        log.info(
            "eval rollout: %d timesteps at %.1f Hz; control sides=%s; "
            "replan_steps=%s; direct source-rate commands; gripper=continuous",
            self.num_timesteps, self.frequency_hz, list(self.control_arms),
            self.replan_steps or "full chunk",
        )
        while (
            not stop_event.is_set()
            and self.timesteps_done < self.num_timesteps
            and self._eef_within_bounds()
        ):
            if self.tick():
                self.timesteps_done += 1
            rate.sleep()
        log.info(
            "eval finished: %d/%d timesteps executed (%d inference(s))",
            self.timesteps_done, self.num_timesteps, self.inferences,
        )

    def _run_rtc(self, stop_event) -> None:
        """Run guided policy inference concurrently with source-rate execution."""
        cfg = self.rtc_cfg
        source_period = 1.0 / self.frequency_hz
        command_period = 1.0 / self.command_frequency_hz
        interpolate = (
            bool(self.control_arms)
            and self.command_frequency_hz > self.frequency_hz
        )
        active: deque[_RTCActionRow] = deque()
        latencies: deque[float] = deque(maxlen=int(cfg.latency_window))
        future = None
        request = None
        requests_started = 0

        log.info(
            "RTC eval rollout: %d timesteps at %.1f Hz; commands at %.1f Hz; "
            "execution_horizon=%d; queue_threshold=%d; schedule=%s",
            self.num_timesteps,
            self.frequency_hz,
            self.command_frequency_hz,
            cfg.execution_horizon,
            cfg.queue_threshold,
            cfg.prefix_attention_schedule,
        )

        def observation():
            snapshot = self._observation_snapshot()
            built = self.observer.build(snapshot)
            if built is None:
                self._holds += 1
                if self._holds % max(1, int(self.frequency_hz)) == 1:
                    log.warning(
                        "RTC observation incomplete; holding (missing: %s)",
                        self.observer.missing(snapshot),
                    )
                return None, snapshot
            self._holds = 0
            return built, snapshot

        def predicted_delay() -> int:
            return int(math.ceil(max(latencies, default=0.0) * self.frequency_hz))

        def submit(pool, built, snapshot) -> bool:
            nonlocal future, request, requests_started
            if future is not None:
                return False
            previous = (
                np.stack([row.action for row in active]).astype(np.float32, copy=False)
                if active
                else np.empty((0, self.layout.dim), dtype=np.float32)
            )
            delay = min(predicted_delay(), len(previous))
            requests_started += 1
            request = {
                "index": requests_started,
                "started": time.perf_counter(),
                "snapshot": snapshot,
                "had_prefix": bool(len(previous)),
                "delay": delay,
            }

            def infer():
                chunk = self.policy.infer_rtc(
                    built,
                    previous_actions=previous,
                    inference_delay=delay,
                    execution_horizon=int(cfg.execution_horizon),
                    max_guidance_weight=float(cfg.max_guidance_weight),
                    prefix_attention_schedule=str(cfg.prefix_attention_schedule),
                )
                return chunk, time.perf_counter()

            future = pool.submit(infer)
            return True

        def receive() -> bool:
            nonlocal future, request, active
            if future is None or not future.done():
                return False
            completed = future
            current_request = request
            future = None
            request = None
            try:
                raw_chunk, finished = completed.result()
                inference_elapsed = finished - current_request["started"]
                latencies.append(inference_elapsed)
                chunk = self._validate_chunk(raw_chunk)
            except Exception as exc:
                self._consecutive_policy_errors += 1
                if self._consecutive_policy_errors >= self.max_consecutive_errors:
                    raise PolicyError(
                        "RTC policy inference failed "
                        f"{self._consecutive_policy_errors} consecutive times; "
                        f"aborting eval. Last error:\n{exc}"
                    ) from exc
                log.warning(
                    "RTC policy inference failed (%d/%d); continuing queued actions: %s",
                    self._consecutive_policy_errors,
                    self.max_consecutive_errors,
                    exc,
                )
                return False
            self._consecutive_policy_errors = 0
            self.inferences += 1
            # The initial request primes a stationary robot, so none of its rows
            # are stale. Later chunks are aligned to request time and must skip
            # the policy-rate slots that elapsed while the server was working.
            acceptance_elapsed = time.perf_counter() - current_request["started"]
            real_delay = (
                int(
                    math.ceil(
                        max(0.0, acceptance_elapsed - 1e-9)
                        * self.frequency_hz
                    )
                )
                if current_request["had_prefix"]
                else 0
            )
            if real_delay >= len(chunk):
                log.warning(
                    "RTC response %d is entirely stale (%d delay steps for %d rows)",
                    current_request["index"], real_delay, len(chunk),
                )
                return False
            endpoint = chunk[-1].copy()
            active = deque(
                _RTCActionRow(
                    action=row.copy(),
                    raw_prediction=endpoint,
                    inference_index=self.inferences,
                    chunk_step=step,
                )
                for step, row in enumerate(chunk[real_delay:], start=real_delay)
            )
            self._raw_prediction = endpoint
            self._announce_raw_prediction(chunk)
            self._announce_horizon(chunk, current_request["snapshot"])
            log.debug(
                "accepted RTC chunk %d: %.3fs inference, predicted delay %d, "
                "actual delay %d, %d rows ready",
                current_request["index"], inference_elapsed, current_request["delay"],
                real_delay, len(active),
            )
            return True

        def maybe_submit(pool, built=None, snapshot=None) -> None:
            if future is not None:
                return
            delay = predicted_delay()
            threshold = max(
                int(cfg.queue_threshold),
                delay + int(cfg.execution_horizon) + int(cfg.latency_margin_steps),
            )
            if active and len(active) > threshold:
                return
            if built is None:
                built, snapshot = observation()
            if built is not None:
                submit(pool, built, snapshot)

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dfc-rtc")
        try:
            # Prime the queue before starting the rollout clock. The home target
            # remains in the latest-wins mailbox during this one unavoidable wait.
            while not stop_event.is_set() and not active:
                receive()
                if future is None and not active:
                    built, snapshot = observation()
                    if built is not None:
                        submit(executor, built, snapshot)
                if not active:
                    time.sleep(min(command_period, 0.01))
            if not active or stop_event.is_set():
                return

            first = active.popleft()
            built, snapshot = observation()
            if built is None:
                return
            self._execute_source_action(
                first.action, snapshot, built,
                first.raw_prediction, first.inference_index, first.chunk_step,
            )
            self.timesteps_done = 1
            maybe_submit(executor, built, snapshot)

            segment_start = time.perf_counter()
            source_deadline = segment_start + source_period
            next_command = segment_start + command_period
            while (
                not stop_event.is_set()
                and self.timesteps_done < self.num_timesteps
                and self._eef_within_bounds()
            ):
                start = self._last_source_action
                end = active[0].action if active else None
                while not stop_event.is_set():
                    now = time.perf_counter()
                    if now >= source_deadline:
                        break
                    if now < next_command:
                        time.sleep(min(next_command, source_deadline) - now)
                        continue
                    if next_command < now - command_period:
                        next_command += int((now - next_command) // command_period) * command_period
                    if not interpolate or start is None or end is None:
                        self.action_executor.repost()
                    else:
                        alpha = min(1.0, (next_command - segment_start) / source_period)
                        self.action_executor.step(
                            interpolate_qpos_action(
                                start, end, alpha, self.layout, self.control_arms
                            )
                        )
                    next_command += command_period

                if stop_event.is_set():
                    break
                receive()  # chunk replacement is atomic at a source boundary
                built, snapshot = observation()
                if built is not None and active:
                    row = active.popleft()
                    final = self.timesteps_done + 1 >= self.num_timesteps
                    self._execute_source_action(
                        row.action, snapshot, built,
                        row.raw_prediction, row.inference_index, row.chunk_step,
                        post=final,
                    )
                    self.timesteps_done += 1
                else:
                    self.action_executor.repost()
                    if not active:
                        log.warning("RTC action queue starved; holding the last target")
                maybe_submit(executor, built, snapshot)

                segment_start = source_deadline
                source_deadline += source_period
                now = time.perf_counter()
                if source_deadline < now:
                    segment_start = now
                    source_deadline = now + source_period
                if next_command < now:
                    next_command += (
                        int((now - next_command) // command_period) + 1
                    ) * command_period
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        log.info(
            "RTC eval finished: %d/%d timesteps executed (%d inference(s))",
            self.timesteps_done, self.num_timesteps, self.inferences,
        )

    def _run_interpolated(self, stop_event) -> None:
        """Execute policy waypoints at source rate and qpos commands at 200 Hz."""
        log.info(
            "eval rollout: %d timesteps at %.1f Hz; q-space commands at %.1f Hz; "
            "control sides=%s; replan_steps=%s; gripper=continuous",
            self.num_timesteps,
            self.frequency_hz,
            self.command_frequency_hz,
            list(self.control_arms),
            self.replan_steps or "full chunk",
        )
        source_period = 1.0 / self.frequency_hz
        command_period = 1.0 / self.command_frequency_hz

        # The first policy waypoint defines the interpolation origin and is sent
        # unchanged. Every later live command lies on the segment to the upcoming
        # waypoint already present in the policy chunk.
        while not stop_event.is_set() and self.timesteps_done == 0:
            if self.tick():
                self.timesteps_done = 1
                break
            time.sleep(min(source_period, command_period))
        if self.timesteps_done == 0:
            return

        segment_start = time.perf_counter()
        source_deadline = segment_start + source_period
        next_command = segment_start + command_period
        while (
            not stop_event.is_set()
            and self.timesteps_done < self.num_timesteps
            and self._eef_within_bounds()
        ):
            start = self._last_source_action
            if start is None:
                raise RuntimeError("interpolation origin is unavailable")
            # A receding-horizon chunk may retain one unexecuted row solely as a
            # causal interpolation preview. The policy is still re-queried at the
            # next source deadline; it is never queried twice at the same tick.
            end = self._pending[0] if self._pending else self._lookahead_action

            while not stop_event.is_set():
                now = time.perf_counter()
                if now >= source_deadline:
                    break
                if now < next_command:
                    time.sleep(min(next_command, source_deadline) - now)
                    continue
                # Skip stale high-rate samples instead of issuing a catch-up burst.
                if next_command < now - command_period:
                    skipped = int((now - next_command) // command_period)
                    next_command += skipped * command_period
                if end is None:
                    self.action_executor.repost()
                else:
                    alpha = min(
                        1.0, (next_command - segment_start) / source_period
                    )
                    self.action_executor.step(
                        interpolate_qpos_action(
                            start, end, alpha, self.layout, self.control_arms
                        )
                    )
                next_command += command_period

            if stop_event.is_set():
                break
            # Source-rate callbacks retain the exact policy waypoint. Intermediate
            # 200 Hz samples are transport commands, not additional dataset rows.
            final = self.timesteps_done + 1 >= self.num_timesteps
            if self.tick(post=final):
                self.timesteps_done += 1
            segment_start = source_deadline
            source_deadline += source_period
            now = time.perf_counter()
            if source_deadline < now:
                segment_start = now
                source_deadline = now + source_period
            if next_command < now:
                next_command += (int((now - next_command) // command_period) + 1) * command_period

        log.info(
            "eval finished: %d/%d timesteps executed (%d inference(s))",
            self.timesteps_done, self.num_timesteps, self.inferences,
        )

    def _move_to_initial_pose(self, stop_event) -> bool:
        """Post and hold the task's configured follower home joint pose.

        Both qpos and delta-qpos arms consume the same absolute q_d first setpoint.
        delta_qpos keeps zero velocity feedforward; delta accumulation starts
        only after this home transition completes.
        A short continuous settle prevents a policy action from replacing the
        mailbox value before every arm has attached and reached home.
        """
        if not self.initial_q:
            return True
        log.info(
            "eval initialization: moving %s to configured task home "
            "(tol %.3f rad, timeout %.0fs, settle %.2fs)",
            list(self.initial_q), self.initial_pose_tolerance,
            self.initial_pose_timeout_s, self.initial_pose_settle_s,
        )
        rate = RateLimiter(max(self.frequency_hz, _MIN_INITIAL_POSE_POST_HZ))
        rate.reset()
        deadline = time.monotonic() + self.initial_pose_timeout_s
        settled_since = None
        while not stop_event.is_set():
            for side, target in self.initial_q.items():
                control = self.control_arms[side].control
                primary = target if control.kind == "qpos" else np.zeros_like(target)
                held = {"q_d": target} if control.kind == "delta_qpos" else None
                self.brain.command(
                    side, pack_action(control, primary, held)
                )

            far = []
            stale = []
            for side, target in self.initial_q.items():
                samples = self.brain.latest(f"{side}/q")
                measured = samples.newest if samples.n else None
                if measured is None or not joint_sample_is_live(samples):
                    # No reading, or one from before the controller handover.
                    far.append(side)
                    stale.append(side)
                    continue
                measured = np.asarray(measured, dtype=np.float64).ravel()
                if measured.size < target.size or float(
                    np.max(np.abs(measured[: target.size] - target))
                ) > self.initial_pose_tolerance:
                    far.append(side)

            now = time.monotonic()
            if far:
                settled_since = None
            else:
                settled_since = now if settled_since is None else settled_since
                if now - settled_since >= self.initial_pose_settle_s:
                    log.info(
                        "eval initialization: configured task home reached on %s",
                        list(self.initial_q),
                    )
                    return True
            if now > deadline:
                if stale:
                    raise RuntimeError(
                        f"arm(s) {stale} published no live joint positions within "
                        f"{self.initial_pose_timeout_s:.0f}s of taking control — the "
                        "arm controller did not come up (check for an E-stop, "
                        "fault, or safety halt)"
                    )
                raise RuntimeError(
                    f"arm(s) {far or list(self.initial_q)} did not settle at the "
                    "configured task home within "
                    f"{self.initial_pose_timeout_s:.0f}s (tolerance "
                    f"{self.initial_pose_tolerance:.3f} rad) — check for an E-stop, "
                    "fault, or safety halt"
                )
            rate.sleep()
        log.info("eval initialization stopped before the start pose was reached")
        return False

    def _infer_chunk(self):
        """Populate the executable chunk queue; return readiness and its input."""
        snapshot = self._observation_snapshot()
        observation = self.observer.build(snapshot)
        if observation is None:
            self._holds += 1
            if self._holds % max(1, int(self.frequency_hz)) == 1:
                log.warning(
                    "observation incomplete; holding (missing: %s)",
                    self.observer.missing(snapshot),
                )
            return False, snapshot, None
        self.action_executor.capture_holds(snapshot)
        try:
            chunk = self.policy.infer(observation)
        except PolicyError as exc:
            self._consecutive_policy_errors += 1
            if self._consecutive_policy_errors >= self.max_consecutive_errors:
                raise PolicyError(
                    "policy inference failed "
                    f"{self._consecutive_policy_errors} consecutive times; "
                    f"aborting eval. Last error:\n{exc}"
                ) from exc
            log.warning(
                "policy inference failed (%d/%d); holding this tick: %s",
                self._consecutive_policy_errors,
                self.max_consecutive_errors,
                exc,
            )
            return False, snapshot, observation
        self._consecutive_policy_errors = 0
        self.inferences += 1
        chunk = self._validate_chunk(chunk)
        self._raw_prediction = chunk[-1].copy()
        self._chunk_step = 0
        self._announce_raw_prediction(chunk)
        self._announce_horizon(chunk, snapshot)
        # Receding horizon: execute only the chunk prefix before re-inferring
        # (0 = the whole chunk, open-loop within it).
        executable = self.replan_steps if self.replan_steps > 0 else len(chunk)
        executable = min(executable, len(chunk))
        self._pending.extend(chunk[:executable])
        self._lookahead_action = (
            chunk[executable].copy() if executable < len(chunk) else None
        )
        return True, snapshot, observation

    def _observation_snapshot(self):
        """Take a regular snapshot plus the optional fixed-rate force window."""
        snapshot = self.brain.observe()
        stream = getattr(self.observer, "wrench_history_stream", "")
        if stream:
            snapshot[stream] = self.brain.resample_history(
                stream,
                self.observer.wrench_history_frames,
                self.observer.wrench_history_hz,
            )
        return snapshot

    def tick(self, *, post: bool = True) -> bool:
        """One timestep: (re)infer if needed, execute one action. False = held."""
        snapshot = None
        observation = None
        if not self._pending:
            ready, snapshot, observation = self._infer_chunk()
            if not ready:
                return False
        elif (
            self._on_step is not None
            or self._on_step_snapshot is not None
            or self._on_rl_step is not None
        ):
            # Recording is one synchronized frame per executed action, not merely
            # one frame per policy request. Re-snapshot while consuming a chunk.
            snapshot = self._observation_snapshot()
            observation = self.observer.build(snapshot)
            if observation is None:
                self._holds += 1
                if self._holds % max(1, int(self.frequency_hz)) == 1:
                    log.warning(
                        "recording observation incomplete; holding (missing: %s)",
                        self.observer.missing(snapshot),
                    )
                return False
        self._holds = 0
        source_action = self._pending.popleft()
        self._execute_source_action(
            source_action,
            snapshot,
            observation,
            self._raw_prediction,
            self.inferences,
            self._chunk_step,
            post=post,
        )
        self._chunk_step += 1
        return True

    def _execute_source_action(
        self,
        source_action,
        snapshot,
        observation,
        raw_prediction,
        inference_index: int,
        chunk_step: int,
        *,
        post: bool = True,
    ) -> None:
        """Execute and record one exact policy-rate waypoint."""
        action, commands = self.action_executor.step(source_action, post=post)
        self._last_source_action = np.asarray(source_action).copy()
        if self._on_step is not None:
            # A recording failure is fatal: silently continuing would produce an
            # eval outcome with missing evidence.
            self._on_step(
                observation,
                action,
                commands,
                raw_prediction,
                inference_index,
                chunk_step,
            )
        if self._on_step_snapshot is not None:
            self._on_step_snapshot(
                observation,
                action,
                commands,
                raw_prediction,
                inference_index,
                chunk_step,
                snapshot,
            )
        if self._on_rl_step is not None:
            self._on_rl_step(
                self._rl_step_builder.build(
                    snapshot,
                    action,
                    inference_index=inference_index,
                    chunk_step=chunk_step,
                    step_index=self._executed_steps,
                    truncated=(not getattr(self.policy, "continuous", False)
                               and self._executed_steps + 1 >= self.num_timesteps),
                )
            )
        self._executed_steps += 1

    def _validate_chunk(self, chunk) -> np.ndarray:
        """Coerce a returned chunk to ``(horizon, action_dim)``.

        A wrong ``action_dim`` is a config/checkpoint mismatch, not a transient
        fault — raise (bringing the run down) instead of holding forever.
        """
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != self.layout.dim:
            raise ValueError(
                f"policy returned actions of shape {arr.shape}; expected "
                f"(horizon, {self.layout.dim}) for layout {self.layout.names}"
            )
        return arr

    def _announce_raw_prediction(self, chunk: np.ndarray) -> None:
        """Surface the horizon-end action before any semantic conversion."""
        if self._on_raw_prediction is None:
            return
        try:
            endpoint = chunk[-1]
            predictions = {}
            for side in self.layout.sides:
                gripper = self.layout.gripper_index(side)
                predictions[side] = np.concatenate((
                    endpoint[self.layout.primary_slice(side)],
                    endpoint[gripper:gripper + 1],
                ))
            if predictions:
                self._on_raw_prediction(predictions)
        except Exception:  # noqa: BLE001 - viz hook only
            log.exception("raw prediction viz hook failed (rollout unaffected)")

    def _announce_horizon(self, chunk: np.ndarray, snapshot: dict) -> None:
        """Hand each arm's full chunk trajectory and endpoint to viz hooks.

        The estimate covers the FULL chunk (the policy's intent, even when
        ``replan_steps`` re-infers earlier). Delta joint actions are accumulated
        from measured ``q`` one step at a time; absolute joint actions retain every
        row. Endpoint hooks remain available for compatibility. Purely observational:
        a failure must never disturb the rollout.
        """
        if self._on_chunk is None and self._on_trajectory is None:
            return
        try:
            dt = 1.0 / self.frequency_hz
            targets: dict[str, tuple[str, np.ndarray]] = {}
            trajectories: dict[str, tuple[str, np.ndarray]] = {}
            for side in self.layout.sides:
                arm = self.horizon_arms.get(side)
                if arm is None:
                    continue
                measured = {}
                for sig in horizon_signals(arm.control):
                    samples = snapshot.get(f"{side}/{sig}")
                    newest = samples.newest if samples is not None else None
                    if newest is not None:
                        measured[sig] = np.asarray(newest, dtype=np.float64)
                estimate = estimate_chunk_trajectory(
                    arm.control, chunk[:, self.layout.primary_slice(side)], dt, measured
                )
                if estimate is not None:
                    kind, path = estimate
                    trajectories[side] = (kind, path)
                    targets[side] = (kind, path[-1])
            if targets and self._on_chunk is not None:
                self._on_chunk(targets)
            if trajectories and self._on_trajectory is not None:
                self._on_trajectory(trajectories)
        except Exception:  # noqa: BLE001 - viz hook only
            log.exception("horizon viz hook failed (rollout unaffected)")


class EvalNode(ProcessNode):
    """Live-system process node for ``runtime.phase=eval``: policy-driven rollout.

    Takes the whole :class:`TaskCfg` because the eval observation reuses the
    task's shared schema (``state_signals`` + instruction): what the policy sees
    online must match what it was trained on.
    """

    # An already-running daemon can spawn a consumer from an older config snapshot.
    unavailable_cameras: frozenset[str] = frozenset()

    def __init__(
        self,
        task: TaskCfg,
        runtime: RuntimeCfg,
        policy: PolicyCfg,
        brain: BrainCfg,
        recording: RecordingCfg,
        run_id: str,
        arms: dict[str, ArmCfg],
        cameras: dict[str, CameraCfg],
        factr: FactrCfg | None = None,
        workspace_file: str | None = None,
        task_name: str | None = None,
        unavailable_cameras: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        #: The rig's calibration file, for a stream run's workspace gate.
        self.workspace_file = workspace_file
        #: The task's config name (``task=<name>``), told to a stream program.
        self.task_name = task_name
        self.name = "eval"
        self.task = task
        self.runtime = runtime
        self.policy_cfg = policy
        self.brain_cfg = brain
        self.recording = recording
        self.run_id = run_id
        self.arms = arms
        # A silent camera is still physically mounted for workspace checks.
        self.cameras = cameras
        self.unavailable_cameras = frozenset(unavailable_cameras)
        self.factr = factr
        self.live_visualization_stream_names = _configured_visualization_stream_names(
            arms, self.observation_cameras, factr
        )
        self.initial_q: dict[str, np.ndarray] = {}
        self._eval_result = None
        control_sides = [side for side, arm in arms.items() if arm.control_enabled]
        if self.task.eval.move_to_home and control_sides and not is_continuous_skill(policy):
            incompatible = [
                side
                for side in control_sides
                if arms[side].control.kind not in {"qpos", "delta_qpos"}
            ]
            if incompatible:
                kinds = ", ".join(
                    f"{side}={arms[side].control.kind}" for side in incompatible
                )
                raise ValueError(
                    "follower home initialization requires qpos or delta_qpos control "
                    f"({kinds}); select a joint policy controller or set "
                    "task.eval.move_to_home=false"
                )
            configured = self.task.collection.start_qpos
            missing = [side for side in control_sides if side not in configured]
            if missing:
                raise ValueError(
                    "task.collection.start_qpos has no configured follower home "
                    f"for controlled arm(s) {missing}; use Record home pose or set "
                    "task.eval.move_to_home=false"
                )
            for side in control_sides:
                expected = action_dim(arms[side].control)
                target = np.asarray(configured[side], dtype=np.float64).ravel()
                if target.shape != (expected,):
                    raise ValueError(
                        f"task.collection.start_qpos.{side} has {target.size} joints; "
                        "the qpos "
                        f"controller expects {expected}"
                    )
                if not np.all(np.isfinite(target)):
                    raise ValueError(
                        f"task.collection.start_qpos.{side} must contain only "
                        "finite joint values"
                    )
            self.initial_q = {
                side: np.asarray(configured[side], dtype=np.float64).ravel().copy()
                for side in control_sides
            }

    @property
    def observation_cameras(self) -> dict[str, CameraCfg]:
        if not self.unavailable_cameras:
            return self.cameras
        return {
            name: cam for name, cam in self.cameras.items()
            if name not in self.unavailable_cameras
        }

    def bind_eval_result(self, result) -> None:
        """Bind the session-owned tri-state result shared with the dashboard."""
        self._eval_result = result

    def _report_saved_episode(self, recorder) -> None:
        """Tell the session which episode this rollout became.

        The session relabels that episode when the operator picks the outcome
        after the rollout has already been saved (e.g. by foot pedal).
        """
        saved = getattr(recorder, "last_saved_episode", None)
        if not saved:
            return
        try:
            write_report(self.runtime.runtime_dir, self.run_id, SAVED_EPISODE, saved)
        except Exception:  # noqa: BLE001 - the episode itself is already safe
            log.exception("could not report the saved eval episode to the session")

    def _report_rollout_end(self, policy, loop) -> None:
        """Tell the session how the rollout ended (it reads this once we exit).

        A rollout that failed without raising, e.g. a skill that ended with an
        error, exits cleanly, so the session would report it as finished.
        """
        skill = getattr(policy, "skill_name", None) if policy is not None else None
        stop_reason = getattr(loop, "stop_reason", None) if loop is not None else None
        payload = {
            "failure": self._rollout_failure(policy),
            "skill": skill if isinstance(skill, str) and skill else None,
            "stop_reason": stop_reason if isinstance(stop_reason, str) else None,
        }
        if (
            payload["skill"] and not payload["failure"]
            and getattr(policy, "reported_success", None) is False
        ):
            # Match the skill catalogue's verdict (first section with a status).
            # Keep this a valid, unsuccessful trial for the episode recorder.
            results = getattr(getattr(policy, "gateway", None), "progress", None)
            sections = results.values() if isinstance(results, dict) else ()
            section = next((s for s in sections if isinstance(s, dict) and "status" in s), {})
            status, reason = section.get("status"), section.get("reason")
            detail = " — ".join(s.strip() for s in (status, reason) if isinstance(s, str) and s.strip())
            payload["unsuccessful_reason"] = detail[:500] or "no result status reported"
        try:
            write_report(self.runtime.runtime_dir, self.run_id, EVAL_END, payload)
        except Exception:  # noqa: BLE001 - the episode must still be saved
            log.exception("could not report how the eval rollout ended to the session")

    @staticmethod
    def _rollout_failure(policy) -> str | None:
        """Why the rollout failed (see :attr:`.stream.StreamPolicy.failure`), else None."""
        failure = getattr(policy, "failure", None) if policy is not None else None
        return failure if isinstance(failure, str) and failure else None

    def _episode_success(self, policy) -> bool | None:
        """Return the episode verdict for callers that only need the value."""
        return EvalNode._episode_outcome(self, policy)[0]

    def _episode_outcome(self, policy) -> tuple[bool | None, str | None]:
        """Read the shared selection once so the label and its origin stay paired.

        Only an operator can label a failed rollout.
        """
        selected = self._selected_success()
        if selected is not None:
            return selected, "operator"
        if self._rollout_failure(policy) is not None:
            return None, None
        reported = getattr(policy, "reported_success", None)
        return (reported, "policy") if reported is not None else (None, None)

    def _selected_success(self) -> bool | None:
        # Streamlit keeps imported classes alive across source reruns.  A node
        # created by the pre-result-selection class can therefore be pickled
        # into a freshly spawned eval process whose method set includes this
        # helper but whose instance has no ``_eval_result`` attribute yet.
        # Treat that mixed-version instance exactly like an unselected result.
        result = getattr(self, "_eval_result", None)
        if result is None:
            return None
        value = int(result.value)
        return None if value < 0 else bool(value)

    def run(self, stop_event) -> None:
        control_sides = [s for s, arm in self.arms.items() if arm.control_enabled]
        control_arms = {side: self.arms[side] for side in control_sides}
        provenance = RecordingProvenance(
            self.runtime, self.run_id, self.recording, control_arms, self.task.eval.coeffs,
            self.factr,
        )
        # The action layout (what the policy emits) is decoupled from actuation:
        # with no control-enabled arm the rollout is a dry run over ALL arms —
        # the policy is queried and its horizon predictions visualized, but no
        # setpoint is posted.
        action_sides = control_sides or list(self.arms)
        if not control_sides:
            log.warning(
                "eval: no arm has control_enabled=true — dry run: the policy is "
                "queried over all arms' action space (%s) and its predictions are "
                "visualized, but no arm is driven. Enable control, e.g. "
                "arms.left.control_enabled=true.",
                sorted(self.arms),
            )
        observer = ObservationBuilder(
            self.arms, self.observation_cameras,
            self.task.language_instruction, self.task.state_signals,
            video=self.recording.video,
            wrench_history_stream=self.policy_cfg.openpi.request.wrench_history_stream,
            wrench_history_frames=self.policy_cfg.openpi.request.wrench_history_frames,
            wrench_history_hz=self.policy_cfg.openpi.request.wrench_history_hz,
        )
        layout = DFCStateActionLayout.from_arms(
            self.arms, self.task.state_signals, action_sides
        )
        horizon_arms = {side: self.arms[side] for side in layout.sides}

        # Some control kinds hold an absolute field at the measured value (force ->
        # pose_d from the arm's eef). Subscribe those proprio streams too, so the
        # loop can latch them; the observation vector itself is unchanged (the
        # observer only reads its own state_signals). Likewise the measured
        # baselines the horizon estimate integrates velocity kinds from (viz).
        hold_streams = [
            name for side in control_sides
            for name in hold_stream_names(side, self.arms[side].control)
        ]
        viz_streams = [
            f"{side}/{sig}" for side in layout.sides
            for sig in horizon_signals(self.arms[side].control)
        ]
        action_streams = [
            _action_stream_name(side, self.arms[side].control)
            for side in layout.sides
        ]
        eef_bounds = {
            side: (self.arms[side].eval_eef_min, self.arms[side].eval_eef_max)
            for side in control_sides
            if getattr(self.arms[side], "eval_eef_min", None) is not None
        }
        eef_bound_streams = [f"{side}/eef" for side in eef_bounds]
        limit_streams = []
        controller_status = []
        if self.policy_cfg.kind in ("stream", "skills") and not self.runtime.sim:
            from ..interfaces.flexiv import joint_limits_stream_name

            limit_streams = [joint_limits_stream_name(side) for side in control_sides]
            if is_continuous_skill(self.policy_cfg):
                controller_status = [f"{side}/status" for side in control_sides]
        # Source-rate telemetry is stored separately from the policy features.
        full_rate_names = configured_full_rate_stream_names(self.arms, self.factr)
        recording_names = _recording_stream_names(
            self.live_visualization_stream_names, self.policy_cfg, self.unavailable_cameras,
        )
        subscribe = list(dict.fromkeys([
            *observer.stream_names, *hold_streams, *viz_streams, *action_streams,
            *eef_bound_streams, *limit_streams, *controller_status, *recording_names,
            *full_rate_names,
        ]))

        registry = StreamRegistry(self.runtime.runtime_dir, self.run_id)
        brain = Brain(registry, subscribe, self.brain_cfg.attach_timeout_s)
        try:
            brain.attach(stop_event=stop_event)
        except AttachAborted:
            log.info("eval attach aborted by shutdown")
            brain.close()
            return
        metadata = brain.stream_metadata
        observer.bind_stream_metadata(metadata)
        layout = _layout_from_stream_metadata(
            self.arms, self.task.state_signals, action_sides, metadata
        )
        for side in control_sides:
            configured = action_dim(self.arms[side].control)
            actual = layout.action_dof(side)
            if actual != configured:
                raise RuntimeError(
                    f"{side} action stream publishes dimension {actual}, "
                    f"but its {self.arms[side].control.kind} control contract "
                    f"expects {configured}"
                )

        control_registry = StreamRegistry(
            self.runtime.runtime_dir, self.run_id, sub="control"
        )
        specs_by_side = {}
        dynamic_control = (
            self.policy_cfg.kind in {"stream", "skills"} and bool(control_arms)
            and all(arm.dof == 7 and arm.control.kind == "qpos"
                    and arm.control.mode == "NRT_JOINT_IMPEDANCE" for arm in control_arms.values())
        )
        for side in control_sides:
            arm = self.arms[side]
            specs = control_specs(side, arm.control)
            if dynamic_control:
                specs.update(controller_specs(side, self.brain_cfg.rate_hz, arm_rate_hz=arm.rate_hz))
            if arm.gripper.enabled:
                specs[GRIPPER] = gripper_spec(side, arm.control.channel)
            specs_by_side[side] = specs
        brain.open_control(control_registry, specs_by_side)
        all_live_stream_metadata = {name: metadata[name] for name in recording_names}
        live_aliases = {
            name: feature
            for name, feature in observer.image_stream_features.items()
            if name in all_live_stream_metadata
        }
        # Keep the policy layout's controller columns during a dry run. Missing
        # commands are recorded as zeros with commanded=0. Only control_arms
        # below can receive setpoints.
        frame_builder = EvalFrameBuilder(observer, layout, horizon_arms)
        latest_eval_visualization: dict[str, tuple[np.ndarray, int]] = {}

        # Raw policy predictions (viz): one untouched horizon-end action vector
        # per side, before integration, kinematic projection, or controller packing.
        raw_prediction_writers: dict[str, tuple[StreamWriter, str]] = {}
        for side in layout.sides:
            name = raw_prediction_stream_name(side)
            writer = StreamWriter.create(
                StreamSpec(
                    name=name,
                    dim=layout.action_dof(side) + 1,  # primary action + gripper
                    capacity=64,
                    dtype="float64",
                    rate_hz=self.task.eval.frequency_hz,
                ),
                self.run_id,
                registry,
            )
            raw_prediction_writers[side] = (writer, name)

        def publish_raw_prediction(predictions: dict[str, np.ndarray]) -> None:
            for side, vector in predictions.items():
                entry = raw_prediction_writers.get(side)
                if entry is not None:
                    value = np.ascontiguousarray(vector, dtype=np.float64)
                    t_ns = time.monotonic_ns()
                    entry[0].write(value, t_ns=t_ns)
                    latest_eval_visualization[entry[1]] = (value.copy(), t_ns)

        # Horizon streams (viz): joint kinds publish every per-step q trajectory
        # row with one shared timestamp; the newest row remains the chunk endpoint
        # for backward-compatible readers. Cartesian kinds publish their endpoint.
        # ``force`` predicts nothing. Owned here and read by the dashboard scene.
        horizon_writers: dict[str, tuple[str, StreamWriter, str]] = {}
        for side in layout.sides:
            hk = horizon_kind(self.arms[side].control)
            if hk is None:
                continue
            name = horizon_stream_name(side) if hk == "q" else eef_horizon_stream_name(side)
            writer = StreamWriter.create(
                StreamSpec(
                    name=name,
                    dim=layout.action_dof(side) if hk == "q" else 3,
                    capacity=4096 if hk == "q" else 64,
                    dtype="float64",
                    rate_hz=self.task.eval.frequency_hz,
                ),
                self.run_id,
                registry,
            )
            horizon_writers[side] = (hk, writer, name)

        def publish_horizon(targets: dict[str, tuple[str, np.ndarray]]) -> None:
            # Publish the endpoint first as a compatibility/fallback sample. Joint
            # paths immediately follow and end at the same vector.
            for side, (hk, vec) in targets.items():
                entry = horizon_writers.get(side)
                if entry is not None and entry[0] == hk:
                    value = np.ascontiguousarray(vec, dtype=np.float64)
                    t_ns = time.monotonic_ns()
                    entry[1].write(value, t_ns=t_ns)
                    latest_eval_visualization[entry[2]] = (value.copy(), t_ns)

        def publish_trajectory(paths: dict[str, tuple[str, np.ndarray]]) -> None:
            for side, (hk, path) in paths.items():
                entry = horizon_writers.get(side)
                if entry is None or entry[0] != hk or hk != "q":
                    continue
                rows = np.asarray(path, dtype=np.float64)
                if rows.ndim != 2 or rows.shape[1] != entry[1].spec.dim:
                    raise ValueError(
                        f"{side} horizon path shape {rows.shape} does not match "
                        f"joint dimension {entry[1].spec.dim}"
                    )
                if rows.shape[0] > entry[1].spec.capacity:
                    raise ValueError(
                        f"{side} horizon has {rows.shape[0]} steps, exceeding "
                        f"stream capacity {entry[1].spec.capacity}"
                    )
                # One timestamp groups the chunk for dashboard readers.
                t_ns = time.monotonic_ns()
                for row in rows:
                    entry[1].write(np.ascontiguousarray(row), t_ns=t_ns)
                latest_eval_visualization[entry[2]] = (rows[-1].copy(), t_ns)

        # Policy-server comm events (viz): one sample per packet sent / received /
        # failed, written by RemotePolicy's on_comm hook. Owned by this node like
        # the horizon streams; the dashboard mirror plots them below the robot
        # metrics. Capacity is generous — events come at most a few per second.
        comm_writer = StreamWriter.create(
            StreamSpec(
                name=comm_stream_name(), dim=3, capacity=512, dtype="float64",
                rate_hz=self.task.eval.frequency_hz,
            ),
            self.run_id,
            registry,
        )

        def publish_comm(kind: float, seq: int, elapsed_s: float) -> None:
            value = np.array([kind, float(seq), elapsed_s], dtype=np.float64)
            t_ns = time.monotonic_ns()
            comm_writer.write(value, t_ns=t_ns)
            latest_eval_visualization[comm_stream_name()] = (value.copy(), t_ns)

        policy = None
        recorder = None
        video_index = None
        loop = None
        recorded_frames = 0
        full_rate_sources = FullRateSources(brain, full_rate_names, registry, control_arms)
        try:
            full_rate_sources.attach_inputs(control_registry, specs_by_side)
            # May block up to policy.connect_timeout_s waiting for the server;
            # raises PolicyUnavailable (bringing the system down with a clear
            # message) if it never appears.
            policy = build_policy(
                self.policy_cfg, layout, observer, stop_event=stop_event,
                on_comm=publish_comm,
                # Stream policies only: every configured home (a dry run covers
                # all arms, not just the controlled ones in initial_q), and which
                # run the external program serves.
                home_q={
                    side: np.asarray(q, dtype=np.float64)
                    for side, q in self.task.collection.start_qpos.items()
                },
                frequency_hz=self.task.eval.frequency_hz,
                stream_session=StreamSession(
                    dynamic_control=dynamic_control,
                    runtime_dir=str(self.runtime.runtime_dir),
                    run_id=self.run_id,
                    task=str(self.task.collection.repo_id or ""),
                    task_name=str(getattr(self, "task_name", None) or ""),  # a daemon started before this field existed
                    instruction=str(self.task.language_instruction or ""),
                    max_joint_vel=float(self.task.eval.coeffs.max_joint_vel),
                    workspace_file=self.workspace_file,
                    simulated=self.runtime.sim,
                    mounted_tool_sides=tuple(
                        side for side in control_sides if self.arms[side].tool_name
                        or self.arms[side].gripper.enabled
                        or any(cam.placement == f"wrist_{side}" for cam in self.cameras.values())
                    ),
                ),
            )
            eval_cfg = replace(self.task.eval, repo_id=eval_repo_id(self.task))
            recorder = EpisodeRecorder.create(
                eval_cfg,
                self.recording,
                frame_builder.features(),
                dataset_kind="eval",
                dataset_metadata={
                    "task": {
                        "instruction": self.task.language_instruction,
                        "collection_repo_id": self.task.collection.repo_id,
                    },
                    "metrics": {
                        "description": "Per-episode result annotations such as success/reward",
                    },
                },
                run_id=self.run_id,
                provenance=provenance,
                live_stream_metadata=all_live_stream_metadata,
                live_stream_aliases=live_aliases,
                full_rate_sources=full_rate_sources,
                derived_stream_shapes=_eval_visualization_stream_shapes(
                    layout, self.arms
                ),
            )

            if is_continuous_skill(self.policy_cfg) and self.policy_cfg.host in {
                "localhost", "127.0.0.1", "::1",
            }:
                from ..collection.live_mp4 import enable_live_mp4
                from ..collection.video_index import LiveVideoIndex

                encoder = enable_live_mp4(recorder.dataset)
                if encoder is not None:
                    video_index = LiveVideoIndex(
                        Path(self.runtime.runtime_dir) / "agent", encoder,
                        observer.image_stream_features, int(round(self.task.eval.frequency_hz)),
                    )

            # Resolve existing follower outputs before the first command tick.
            # Later publishers will still be attached during capture.
            full_rate_sources.commanded_joints()

            def record_step(
                observation,
                action,
                commands,
                raw_prediction,
                inference_index,
                chunk_step,
                live_snapshot,
            ) -> None:
                nonlocal recorded_frames
                tick_ns = time.monotonic_ns()
                frame = frame_builder.build(
                    observation,
                    action,
                    commands,
                    raw_prediction,
                    inference_index,
                    chunk_step,
                )
                recorder.add_frame(
                    frame,
                    live_snapshot=live_snapshot,
                    live_values=latest_eval_visualization,
                    tick_timestamp_ns=tick_ns,
                )
                recorded_frames += 1
                if video_index is not None:
                    launch = policy.gateway.accepted_run or {}
                    video_index.record(launch.get("launch_id"), live_snapshot, tick_ns)

            loop = EvalLoop(
                brain, observer, policy, layout, control_arms,
                frequency_hz=self.task.eval.frequency_hz,
                num_timesteps=self.task.eval.num_timesteps,
                replan_steps=self.policy_cfg.replan_steps,
                command_frequency_hz=self.brain_cfg.rate_hz,
                initial_q=self.initial_q,
                initial_pose_tolerance=self.task.eval.home_tolerance,
                initial_pose_timeout_s=self.task.eval.home_timeout_s,
                initial_pose_settle_s=self.task.eval.home_settle_s,
                max_consecutive_errors=self.policy_cfg.max_consecutive_errors,
                rtc_cfg=self.policy_cfg.rtc,
                on_raw_prediction=publish_raw_prediction,
                on_chunk=publish_horizon if horizon_writers else None,
                on_trajectory=publish_trajectory if horizon_writers else None,
                horizon_arms=horizon_arms,
                on_step_snapshot=record_step,
                eef_bounds=eef_bounds,
                # Operator toggle: the policy's gripper commands never reach the hand.
                gripper_sides=(
                    set() if self.task.eval.ignore_policy_gripper else None
                ),
                # In seconds, not steps: the interpolating loops step the
                # executor at the command rate, the direct one at the policy rate.
                gripper_closed_lock_s=(
                    0.0 if self.task.eval.ignore_policy_gripper
                    else float(self.task.eval.gripper_closed_lock_s)
                ),
            )
            if self.task.eval.ignore_policy_gripper:
                log.info("eval: ignoring policy gripper commands (operator toggle)")
            loop.run(stop_event)
        finally:
            error = sys.exc_info()[1]
            # Release physical control before the potentially long video drain.
            self.mark_control_released()
            brain.stop_arms()
            if policy is not None:
                try:
                    policy.close()
                except Exception:  # noqa: BLE001 - teardown must reach the recorder
                    log.exception("error closing the policy client")
            self._report_rollout_end(policy, loop)
            if video_index is not None:
                video_index.close()
            recording_error = None
            if recorder is not None:
                try:
                    if recorded_frames:
                        success, success_source = self._episode_outcome(policy)
                        episode_metadata = evaluation_metadata(
                            task=self.task,
                            policy_cfg=self.policy_cfg,
                            policy=policy,
                            run_id=self.run_id,
                            control_sides=control_sides,
                            timesteps=recorded_frames,
                            inferences=loop.inferences if loop is not None else 0,
                            completed=(
                                loop is not None
                                and not is_continuous_skill(self.policy_cfg)
                                and loop.timesteps_done >= loop.num_timesteps
                                and error is None
                            ),
                            error=error,
                            success=success,
                            success_source=success_source,
                            moved_to_home=bool(self.initial_q),
                            command_frequency_hz=self.brain_cfg.rate_hz,
                            stop_reason=(
                                loop.stop_reason if loop is not None else None
                            ),
                            failure=self._rollout_failure(policy),
                        )
                        recorder.save_episode(episode_metadata)
                        self._report_saved_episode(recorder)
                    else:
                        recorder.discard_episode()
                except Exception as exc:  # noqa: BLE001 - clean up all IPC before raising
                    recording_error = exc
                finally:
                    try:
                        recorder.finalize()
                    except Exception as exc:  # noqa: BLE001 - still release IPC
                        if recording_error is None:
                            recording_error = exc
                        else:
                            log.exception("error finalizing the evaluation recorder")
            full_rate_sources.close()
            try:
                comm_writer.close()
                comm_writer.unlink()
            except Exception:  # noqa: BLE001 - teardown must not raise
                log.exception("error releasing the policy comm stream")
            registry.remove(comm_stream_name())
            for side, (writer, name) in raw_prediction_writers.items():
                try:
                    writer.close()
                    writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error releasing raw prediction stream for %s", side)
                registry.remove(name)
            for side, (_hk, writer, name) in horizon_writers.items():
                try:
                    writer.close()
                    writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error releasing horizon stream for %s", side)
                registry.remove(name)
            # Arms were stopped before video finalization; now release subscribed
            # streams and unlink this node's control channels.
            brain.close()
            if recording_error is not None:
                raise recording_error
