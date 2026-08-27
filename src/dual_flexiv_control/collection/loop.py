"""The collection loop: teleoperate, command the arms, and record LeRobot frames.

:class:`CollectionLoop` is the reusable core (takes an already-attached
:class:`~dual_flexiv_control.brain.Brain`, a :class:`FrameBuilder`, and a
:class:`Recorder`) so it runs in-process in tests with fakes. :class:`CollectionNode`
wraps it in the standard spawned-process shape for the live system, building the
real Brain, the real :class:`LeRobotRecorder`, and the tty episode control.

Two independent clocks run during collection:

* the FACTR-to-follower command worker runs at :attr:`BrainCfg.rate_hz`
  (default 100 Hz), and
* the recording loop runs at :attr:`CollectionCfg.frequency_hz` (default 15 Hz).

Each recording tick:

1. read the FACTR leaders' fresh samples (from their ``factr/<side>`` streams —
   the same ones the dashboard renders) + convert to Rizon joint targets,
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
from ..control import control_specs
from ..control import gripper_spec
from ..control import pack_streamed
from ..interfaces.factr import FactrError
from ..interfaces.factr import fresh_leader_positions
from ..interfaces.factr import leader_stream_names
from ..interfaces.factr import wait_leaders_fresh
from ..process import ProcessNode
from ..process import RateLimiter
from ..streams.registry import AttachAborted
from ..streams.registry import StreamRegistry
from . import keyboard
from .features import FrameBuilder
from .recorder import LeRobotRecorder
from .recorder import Recorder

log = logging.getLogger(__name__)


class CollectionLoop:
    """Drives one attached Brain through 100 Hz teleop + fixed-rate recording."""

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
        self.frequency_hz = frequency_hz
        if command_frequency_hz <= 0:
            raise ValueError(
                f"command_frequency_hz must be positive, got {command_frequency_hz}"
            )
        self.command_frequency_hz = command_frequency_hz
        self.num_episodes = max(1, int(num_episodes))
        #: callable -> list[event]; defaults to no operator events (single episode).
        self._poll = events if events is not None else (lambda: [])
        #: operator-paced (keyboard) vs single-episode fallback bounded by stop.
        self._operator_paced = events is not None
        #: last-known REAL target per side, so a dropped leader read holds rather
        #: than stalling the whole recording (a fixed-width action must always be
        #: filled). Only ever populated from real leader samples.
        self._last_qd: dict = {}
        self._last_grip: dict = {}
        #: command-side hold state is independent from the 15 Hz recording action
        #: cache. Only the 100 Hz command worker touches these dictionaries.
        self._command_last_qd: dict = {}
        self._command_last_grip: dict = {}
        self._command_stop = threading.Event()
        self._command_error: Exception | None = None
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
        try:
            self._command_stop.clear()
            self._command_error = None
            if self.command_arms:
                # Post once synchronously so the followers have a real target before
                # the first camera/recorder tick, then keep that mailbox fresh on the
                # independent high-rate worker.
                self.command_tick()
                command_thread = threading.Thread(
                    target=self._run_command_worker,
                    name="collection-teleop-command",
                    daemon=True,
                )
                command_thread.start()

            while (
                not stop_event.is_set()
                and self.episodes_done < self.num_episodes
                and self._command_error is None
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
                for event in self._poll():
                    if event == keyboard.END:
                        frames_in_ep = self._save(frames_in_ep)
                    elif event == keyboard.DISCARD:
                        if frames_in_ep:
                            log.info("discarding episode (%d frames)", frames_in_ep)
                        self.recorder.discard_episode()
                        frames_in_ep = 0
                    elif event == keyboard.STOP:
                        log.info("stop requested by operator")
                        stop_event.set()
                rate.sleep()
        finally:
            self._command_stop.set()
            if command_thread is not None:
                command_thread.join()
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

        for side in self.command_arms:
            if side in q_d:
                self._command_last_qd[side] = q_d[side]
                self._command_last_grip[side] = gripper[side]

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

        # Fill every recorded action side: fresh reading if we got one, else hold the
        # last known (or zeros before the first). A fixed-width action must always be
        # complete, so a transiently-unreachable leader can't drop the whole frame.
        for side in self.frames.action_sides:
            if side in q_d:
                self._last_qd[side] = q_d[side]
                self._last_grip[side] = gripper[side]
            else:
                q_d[side] = self._last_qd.get(side, np.zeros(self.frames.action_dof(side)))
                gripper[side] = self._last_grip.get(side, 0.0)

        observation = self.brain.observe()
        frame = self.frames.build(observation, q_d, gripper)
        if frame is None:
            self._last_missing = self.frames.missing_streams(observation)
            return False
        self.recorder.add_frame(frame)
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
        builder = FrameBuilder(
            self.arms, record_sides, self.cameras, self.task.language_instruction,
            self.task.state_signals, video=self.recording.video,
        )
        registry = StreamRegistry(self.runtime.runtime_dir, self.run_id)
        # Subscribe the factr/<side> leader streams alongside proprio + cameras:
        # the loop reads the SAME samples the dashboard renders (one source of
        # truth). The brain stays a generic stream consumer — FACTR semantics
        # (names, freshness) come from the factr helpers.
        subscribe = builder.stream_names + [
            n for n in leader_stream_names(self.factr_cfg)
            if n not in builder.stream_names
        ]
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

        # LeRobot recorder — raises RecorderUnavailable if lerobot is not installed
        # or an existing dataset's schema doesn't match this rig's features
        # (run_node catches, logs, and brings the system down with a clear message).
        recorder = LeRobotRecorder(self.cfg, self.recording, builder.features())

        try:
            with keyboard.EpisodeControl() as keys:
                events = keys.poll if (keys.active and self.recording.keyboard) else None
                loop = CollectionLoop(
                    brain, builder, recorder, command_arms, conventions,
                    leaders=lambda: fresh_leader_positions(brain, self.factr_cfg),
                    frequency_hz=self.cfg.frequency_hz,
                    command_frequency_hz=self.brain_cfg.rate_hz,
                    num_episodes=self.cfg.num_episodes,
                    events=events,
                )
                loop.run(stop_event)
        finally:
            # Hand control back cleanly: STOP the arms (they exit their control
            # session at once instead of riding the deadman), then unlink channels.
            brain.stop_arms()
            brain.close()
