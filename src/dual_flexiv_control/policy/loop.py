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
3. pass one action through the shared repeat/eval executor: rollout-scoped EMA,
   strict binary gripper thresholding, per-side splitting, controller packing,
   and posting to the control channels. Repeat is the behavioral ground truth.

A rollout has no operator, so it is bounded by :attr:`EvalCfg.num_timesteps`
(plus the shared stop event). Incomplete observations and transient policy
failures *hold* (no setpoint posted, timestep not counted) — the arms' deadman
then parks them at the last target, exactly as during a teleop dropout.

For visualization, the node publishes each arm's complete predicted policy
path once per inference. Joint kinds retain every absolute ``qpos`` row or
Euler-integrate every ``qvel`` row from measured ``q``; their rows share a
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
import sys
import time
from collections import deque
from dataclasses import replace

import numpy as np

from ..action_execution import ActionExecutor
from ..action_execution import hold_stream_names
from ..brain import Brain
from ..configs import ArmCfg
from ..configs import BrainCfg
from ..configs import CameraCfg
from ..configs import FactrCfg
from ..configs import PolicyCfg
from ..configs import RecordingCfg
from ..configs import RuntimeCfg
from ..configs import TaskCfg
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
from ..process import ProcessNode
from ..process import RateLimiter
from ..recording import EpisodeRecorder
from ..recording import configured_visualization_stream_names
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

log = logging.getLogger(__name__)

_MIN_INITIAL_POSE_POST_HZ = 20.0

# Producer stream whose payload defines the width of each policy action field.
# Control config chooses the semantic field/kind; the attached arm stream owns
# its actual dimension.
_ACTION_SIGNAL = {
    "q_d": "q",
    "dq_d": "dq",
    "pose_d": "eef",
    "twist_d": "eef_vel",
    "wrench_d": "wrench",
}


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
        action_ema_beta: float = 0.97,
        gripper_closed_threshold: float = 0.65,
        initial_q: dict[str, np.ndarray] | None = None,
        initial_pose_tolerance: float = 0.05,
        initial_pose_timeout_s: float = 60.0,
        initial_pose_settle_s: float = 0.5,
        max_consecutive_errors: int = 3,
        on_raw_prediction=None,
        on_chunk=None,
        on_trajectory=None,
        on_step=None,
        horizon_arms: dict[str, ArmCfg] | None = None,
        on_step_snapshot=None,
    ) -> None:
        self.brain = brain
        self.observer = observer
        self.policy = policy
        self.layout = layout
        self.control_arms = control_arms
        self.frequency_hz = frequency_hz
        self.num_timesteps = max(1, int(num_timesteps))
        self.replan_steps = int(replan_steps)
        self.action_ema_beta = float(action_ema_beta)
        self.gripper_closed_threshold = float(gripper_closed_threshold)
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
            if arm.control.kind != "qpos":
                raise ValueError(
                    f"cannot move {side} to the configured home joint pose with "
                    f"{arm.control.kind!r} control; select a qpos policy controller "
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
        #: (observation, smoothed action row, posted controller commands, raw
        #: full-chunk endpoint, inference index, chunk step). Its established
        #: six-argument contract is retained for external EvalLoop users.
        self._on_step = on_step
        #: Internal extended recording hook carrying the same six values plus
        #: the raw synchronized stream snapshot needed by the full-viz recorder.
        self._on_step_snapshot = on_step_snapshot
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
        self.action_executor = ActionExecutor(
            brain,
            layout,
            control_arms,
            action_ema_beta=self.action_ema_beta,
            gripper_closed_threshold=self.gripper_closed_threshold,
        )

    def run(self, stop_event) -> None:
        if not self._move_to_initial_pose(stop_event):
            return
        rate = RateLimiter(self.frequency_hz)
        rate.reset()
        log.info(
            "eval rollout: %d timesteps at %.1f Hz; control sides=%s; "
            "replan_steps=%s; action_ema_beta=%.3f; gripper_threshold=%.3f",
            self.num_timesteps, self.frequency_hz, list(self.control_arms),
            self.replan_steps or "full chunk", self.action_ema_beta,
            self.gripper_closed_threshold,
        )
        while not stop_event.is_set() and self.timesteps_done < self.num_timesteps:
            if self.tick():
                self.timesteps_done += 1
            rate.sleep()
        log.info(
            "eval finished: %d/%d timesteps executed (%d inference(s))",
            self.timesteps_done, self.num_timesteps, self.inferences,
        )

    def _move_to_initial_pose(self, stop_event) -> bool:
        """Post and hold the task's configured follower home joint pose.

        The arm process consumes this as its first qpos setpoint, so its existing
        guarded MoveJ bootstrap performs the actual motion. A short continuous
        settle prevents a policy action from replacing the mailbox value before
        an arm that was already near the target has attached to it.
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
                self.brain.command(
                    side, pack_action(self.control_arms[side].control, target)
                )

            far = []
            for side, target in self.initial_q.items():
                samples = self.brain.latest(f"{side}/q")
                measured = samples.newest if samples.n else None
                if measured is None:
                    far.append(side)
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

    def tick(self) -> bool:
        """One timestep: (re)infer if needed, execute one action. False = held."""
        snapshot = None
        observation = None
        if not self._pending:
            snapshot = self.brain.observe()
            observation = self.observer.build(snapshot)
            if observation is None:
                # A stream is not warm yet (or a camera stalled): hold. Say which
                # streams are dry roughly once a second so a stall is diagnosable.
                self._holds += 1
                if self._holds % max(1, int(self.frequency_hz)) == 1:
                    log.warning(
                        "observation incomplete; holding (missing: %s)",
                        self.observer.missing(snapshot),
                    )
                return False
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
                return False
            self._consecutive_policy_errors = 0
            self.inferences += 1
            chunk = self._validate_chunk(chunk)
            self._raw_prediction = chunk[-1].copy()
            self._chunk_step = 0
            self._announce_raw_prediction(chunk)
            self._announce_horizon(chunk, snapshot)
            # Receding horizon: execute only the chunk prefix before re-inferring
            # (0 = the whole chunk, open-loop within it).
            self._pending.extend(chunk[: self.replan_steps] if self.replan_steps > 0 else chunk)
        elif self._on_step is not None or self._on_step_snapshot is not None:
            # Recording is one synchronized frame per executed action, not merely
            # one frame per policy request. Re-snapshot while consuming a chunk.
            snapshot = self.brain.observe()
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
        action, commands = self.action_executor.step(self._pending.popleft())
        if self._on_step is not None:
            # A recording failure is fatal: silently continuing would produce an
            # eval outcome with missing evidence.
            self._on_step(
                observation,
                action,
                commands,
                self._raw_prediction,
                self.inferences,
                self._chunk_step,
            )
        if self._on_step_snapshot is not None:
            self._on_step_snapshot(
                observation,
                action,
                commands,
                self._raw_prediction,
                self.inferences,
                self._chunk_step,
                snapshot,
            )
        self._chunk_step += 1
        return True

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
        ``replan_steps`` re-infers earlier). Joint velocity actions are integrated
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
        gripper_closed_threshold: float = 0.65,
        factr: FactrCfg | None = None,
    ) -> None:
        self.name = "eval"
        self.task = task
        self.runtime = runtime
        self.policy_cfg = policy
        self.brain_cfg = brain
        self.recording = recording
        self.run_id = run_id
        self.arms = arms
        self.cameras = cameras
        self.factr = factr
        self.live_visualization_stream_names = _configured_visualization_stream_names(
            arms, cameras, factr
        )
        self.gripper_closed_threshold = float(gripper_closed_threshold)
        self.initial_q: dict[str, np.ndarray] = {}
        control_sides = [side for side, arm in arms.items() if arm.control_enabled]
        if self.task.eval.move_to_home and control_sides:
            incompatible = [
                side for side in control_sides if arms[side].control.kind != "qpos"
            ]
            if incompatible:
                kinds = ", ".join(
                    f"{side}={arms[side].control.kind}" for side in incompatible
                )
                raise ValueError(
                    "follower home initialization requires qpos control "
                    f"({kinds}); select a qpos policy controller or set "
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

    def run(self, stop_event) -> None:
        control_sides = [s for s, arm in self.arms.items() if arm.control_enabled]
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
            self.arms, self.cameras,
            self.task.language_instruction, self.task.state_signals,
            video=self.recording.video,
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
        subscribe = list(dict.fromkeys([
            *observer.stream_names, *hold_streams, *viz_streams, *action_streams,
            *self.live_visualization_stream_names,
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
        for side in control_sides:
            arm = self.arms[side]
            specs = control_specs(side, arm.control)
            if arm.gripper.enabled:
                specs[GRIPPER] = gripper_spec(side, arm.control.channel)
            specs_by_side[side] = specs
        brain.open_control(control_registry, specs_by_side)
        control_arms = {side: self.arms[side] for side in control_sides}
        all_live_stream_metadata = {
            name: metadata[name] for name in self.live_visualization_stream_names
        }
        live_aliases = {
            name: feature
            for name, feature in observer.image_stream_features.items()
            if name in all_live_stream_metadata
        }
        frame_builder = EvalFrameBuilder(observer, layout, control_arms)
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
        loop = None
        recorded_frames = 0
        try:
            # May block up to policy.connect_timeout_s waiting for the server;
            # raises PolicyUnavailable (bringing the system down with a clear
            # message) if it never appears.
            policy = build_policy(
                self.policy_cfg, layout, observer, stop_event=stop_event,
                on_comm=publish_comm,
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
                live_stream_metadata=all_live_stream_metadata,
                live_stream_aliases=live_aliases,
                derived_stream_shapes=_eval_visualization_stream_shapes(
                    layout, self.arms
                ),
            )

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

            loop = EvalLoop(
                brain, observer, policy, layout, control_arms,
                frequency_hz=self.task.eval.frequency_hz,
                num_timesteps=self.task.eval.num_timesteps,
                replan_steps=self.policy_cfg.replan_steps,
                action_ema_beta=self.policy_cfg.action_ema_beta,
                gripper_closed_threshold=getattr(
                    self, "gripper_closed_threshold", 0.65
                ),
                initial_q=self.initial_q,
                initial_pose_tolerance=self.task.eval.home_tolerance,
                initial_pose_timeout_s=self.task.eval.home_timeout_s,
                initial_pose_settle_s=self.task.eval.home_settle_s,
                max_consecutive_errors=self.policy_cfg.max_consecutive_errors,
                on_raw_prediction=publish_raw_prediction,
                on_chunk=publish_horizon if horizon_writers else None,
                on_trajectory=publish_trajectory if horizon_writers else None,
                horizon_arms=horizon_arms,
                on_step_snapshot=record_step,
            )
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
            recording_error = None
            if recorder is not None:
                try:
                    if recorded_frames:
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
                                and loop.timesteps_done >= loop.num_timesteps
                                and error is None
                            ),
                            error=error,
                            moved_to_home=bool(self.initial_q),
                            gripper_closed_threshold=(
                                getattr(self, "gripper_closed_threshold", 0.65)
                            ),
                        )
                        recorder.save_episode(episode_metadata)
                    else:
                        recorder.discard_episode()
                except Exception as exc:  # noqa: BLE001 - clean up all IPC before raising
                    recording_error = exc
                finally:
                    recorder.finalize()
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
