"""Teach-and-repeat skills: save a demonstrated joint trajectory, replay it later.

A **skill** is a joint-position trajectory (per side, at a fixed fps) saved as a
single JSON file under the skills root (``skill.root``, default ``skills/`` in
the launch cwd — beside ``datasets/``). Teaching **from a replayed episode** is
the first (implemented) teach type: the dashboard's 🎓 Teach button extracts the
commanded joint trajectory (the ``<side>.q_d.*`` columns of ``action``), the
matching measured ``q`` reference, and the recorded gripper command from a
LeRobot episode. The format is teach-source-agnostic, so a future live/freedrive
teach writes the same files.

Repeating a skill is a run phase (``runtime.phase=skill``) hosted exactly like
collection/eval: the session daemon hands each driven arm an ``EnterControl``
with the ``skill.coeffs`` and spawns :class:`SkillNode` — the run's consumer —
which streams the trajectory as joint-position setpoints on the normal control
channel. Every existing guardrail applies unchanged: the arm-side MoveJ
bootstrap to the first target, the L-inf safety gate, the deadman, the dropout
watchdog, E-stop. The loop holds the trajectory's first target until the arm has
actually converged onto it (the bootstrap MoveJ can take seconds), then steps
through the frames on the wall clock at the skill's fps.

Why not the RDK's own teach tools: flexivrdk 1.8 is NRT-only and offers plan /
primitive execution (plans are authored in Flexiv Elements), but no
record-and-replay API. Streaming the recorded trajectory through the existing
``qpos`` control path reuses all of the guardrails above, so it is both simpler
and safer than a parallel RDK-side implementation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
from pathlib import Path

import numpy as np

from .action_execution import ActionExecutor
from .action_execution import interpolate_qpos_action
from .brain import Brain
from .configs import ArmCfg
from .configs import BrainCfg
from .configs import FactrCfg
from .configs import RecordingCfg
from .configs import RuntimeCfg
from .configs import SkillCfg
from .configs import TaskCfg
from .control import DEFAULT_COMMAND_FREQUENCY_HZ
from .control import GRIPPER
from .control import control_specs
from .control import gripper_spec
from .datasets import EpisodeRef
from .layout import DFCStateActionLayout
from .policy.observation import ObservationBuilder
from .process import ProcessNode
from .process import RateLimiter
from .recording import EpisodeRecorder
from .recording import configured_visualization_stream_names
from .streams.registry import AttachAborted
from .streams.registry import StreamRegistry
from .streams.spec import StreamSpec
from .streams.stream import StreamWriter

log = logging.getLogger(__name__)

#: On-disk format version (bump on breaking changes; load refuses newer files).
FORMAT_VERSION = 1

#: Skill names double as file stems and Hydra override values (``skill.name=…``),
#: so they are restricted to the same safe charset the daemon validates.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

#: Setpoints are re-posted at least this fast regardless of the skill's fps, so a
#: low-fps skill never trips the arm's staleness deadman (default soft 100 ms)
#: between frames — the same target is simply posted again until the next frame.
_MIN_POST_HZ = 20.0

# A frame this late no longer represents the taught timing. Replay fails closed
# instead of skipping it or posting multiple waypoints in a catch-up burst.
_MAX_FRAME_LATENESS_S = 0.020

#: The dashboard's 3D scene poses a purple target ghost from this stream (see
#: ``dashboard.arms.HORIZON_STREAM``). The eval node publishes its chunk-end
#: prediction here; a skill replay publishes the skill's END configuration, so
#: the viewer shows where the arm is headed. Kept in sync with
#: ``policy.loop.horizon_stream_name`` (not imported: the spawned skill process
#: should not drag the policy client stack in).
_HORIZON_STREAM = "eval/{side}/q_horizon"


@contextlib.contextmanager
def _hub_offline():
    """Force lerobot/HF fully local for the block (same rationale as
    :func:`dashboard.storage._hub_offline`: local repo_ids must never fall back
    to a Hub download that 401s and hides the real, local error)."""
    saved = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# --------------------------------------------------------------------------- #
# The skill file
# --------------------------------------------------------------------------- #


@dataclass
class Skill:
    """One taught qpos command trajectory (+ measured reference) at ``fps``."""

    name: str
    fps: float
    #: ``{side: (frames, dof) float64}`` — absolute ``q_d`` to command.
    q: dict[str, np.ndarray]
    #: ``{side: (frames,) float64}`` — recorded normalized gripper command,
    #: replayed alongside the joint trajectory when that arm enables a gripper.
    gripper: dict[str, np.ndarray] = field(default_factory=dict)
    #: ``{side: (frames, dof) float64}`` — measured ``q`` from the demonstration,
    #: retained as a diagnostic reference and never used to compute replay commands.
    measured_q: dict[str, np.ndarray] = field(default_factory=dict)
    #: Where this skill came from (teach provenance, e.g. dataset + episode).
    source: dict = field(default_factory=dict)
    created: str = ""

    @property
    def sides(self) -> list[str]:
        return list(self.q)

    @property
    def frames(self) -> int:
        return min((arr.shape[0] for arr in self.q.values()), default=0)

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps if self.fps > 0 else 0.0

    def validate(self) -> None:
        if not _NAME_RE.match(self.name or ""):
            raise ValueError(
                f"invalid skill name {self.name!r} (use letters, digits, '.', '_', '-')"
            )
        if not self.q:
            raise ValueError("skill has no joint trajectory for any side")
        if self.fps <= 0:
            raise ValueError(f"skill fps must be positive, got {self.fps}")
        for side, arr in self.q.items():
            if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError(
                    f"skill {self.name!r}: side {side!r} trajectory must be "
                    f"(frames, dof), got shape {arr.shape}"
                )
        for side, arr in self.measured_q.items():
            if side not in self.q:
                raise ValueError(
                    f"skill {self.name!r}: measured reference side {side!r} has no "
                    "command trajectory"
                )
            if arr.shape != self.q[side].shape:
                raise ValueError(
                    f"skill {self.name!r}: side {side!r} measured reference shape "
                    f"{arr.shape} does not match command shape {self.q[side].shape}"
                )


@dataclass(frozen=True)
class SkillInfo:
    """One saved skill, as listed in the dashboard's skill bar."""

    name: str
    path: str
    sides: tuple[str, ...]
    frames: int
    fps: float
    duration_s: float
    created: str
    source: dict


def resolve_root(root: str | os.PathLike[str]) -> Path:
    """The skills directory as an absolute path (resolved against the cwd)."""
    return Path(root).absolute()


def skill_file(root: str | os.PathLike[str], name: str) -> Path:
    if not _NAME_RE.match(name or ""):
        raise ValueError(
            f"invalid skill name {name!r} (use letters, digits, '.', '_', '-')"
        )
    return resolve_root(root) / f"{name}.json"


def save_skill(skill: Skill, root: str | os.PathLike[str]) -> Path:
    """Write ``skill`` under ``root`` (atomically); returns the file path.

    Saving an existing name overwrites it — teaching a skill again replaces the
    old trajectory.
    """
    skill.validate()
    path = skill_file(root, skill.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": FORMAT_VERSION,
        "name": skill.name,
        "created": skill.created or time.strftime("%Y-%m-%d %H:%M:%S"),
        "fps": float(skill.fps),
        "sides": skill.sides,
        "frames": skill.frames,
        "source": skill.source,
        "q": {s: np.asarray(a, dtype=np.float64).tolist() for s, a in skill.q.items()},
        "measured_q": {
            s: np.asarray(a, dtype=np.float64).tolist()
            for s, a in skill.measured_q.items()
        },
        "gripper": {
            s: np.asarray(a, dtype=np.float64).ravel().tolist()
            for s, a in skill.gripper.items()
        },
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)
    log.info(
        "saved skill %r: %d frames at %.1f fps, sides=%s -> %s",
        skill.name, skill.frames, skill.fps, skill.sides, path,
    )
    return path


def load_skill(root: str | os.PathLike[str], name: str | None) -> Skill:
    """Load one skill by name; raises ``ValueError`` with a clear cause."""
    if not name:
        raise ValueError("no skill selected (skill.name is unset)")
    path = skill_file(root, name)
    if not path.is_file():
        raise ValueError(f"skill {name!r} not found under {resolve_root(root)}")
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"skill file {path} is unreadable: {exc}") from exc
    version = int(payload.get("version") or 0)
    if version > FORMAT_VERSION:
        raise ValueError(
            f"skill {name!r} has format version {version}; this build reads up to "
            f"{FORMAT_VERSION}"
        )
    skill = Skill(
        name=str(payload.get("name") or name),
        fps=float(payload.get("fps") or 0.0),
        q={s: np.asarray(a, dtype=np.float64) for s, a in (payload.get("q") or {}).items()},
        gripper={
            s: np.asarray(a, dtype=np.float64).ravel()
            for s, a in (payload.get("gripper") or {}).items()
        },
        measured_q={
            s: np.asarray(a, dtype=np.float64)
            for s, a in (payload.get("measured_q") or {}).items()
        },
        source=dict(payload.get("source") or {}),
        created=str(payload.get("created") or ""),
    )
    skill.validate()
    return skill


def discover_skills(root: str | os.PathLike[str]) -> list[SkillInfo]:
    """Every readable skill under ``root``, sorted by name. Corrupt files are
    skipped (logged) — one bad file must not hide the rest."""
    directory = resolve_root(root)
    if not directory.is_dir():
        return []
    out: list[SkillInfo] = []
    for path in sorted(directory.glob("*.json")):
        try:
            skill = load_skill(directory, path.stem)
        except ValueError:
            log.exception("skipping unreadable skill at %s", path)
            continue
        out.append(
            SkillInfo(
                name=skill.name,
                path=str(path),
                sides=tuple(skill.sides),
                frames=skill.frames,
                fps=skill.fps,
                duration_s=skill.duration_s,
                created=skill.created,
                source=skill.source,
            )
        )
    return out


def delete_skill(root: str | os.PathLike[str], name: str) -> None:
    skill_file(root, name).unlink(missing_ok=True)
    log.info("deleted skill %r under %s", name, resolve_root(root))


def rename_skill(root: str | os.PathLike[str], old: str, new: str) -> Path:
    """Rename a saved skill — the file and its embedded name; returns the new path.

    Refuses to clobber an existing skill of the target name (unlike teach, which
    deliberately overwrites its own). Provenance (source/created) is preserved.
    """
    src = skill_file(root, old)
    dst = skill_file(root, new)      # validates the new name
    skill = load_skill(root, old)    # raises if missing/corrupt
    if dst == src:
        return src
    if dst.exists():
        raise ValueError(f"a skill named {new!r} already exists")
    skill.name = new
    path = save_skill(skill, root)
    src.unlink(missing_ok=True)
    log.info("renamed skill %r -> %r under %s", old, new, resolve_root(root))
    return path


# --------------------------------------------------------------------------- #
# Teach type 1: from a recorded LeRobot episode (the Storage tab's replay)
# --------------------------------------------------------------------------- #


def _state_q_index(state_names: list[str]) -> dict[str, list[int]]:
    """``{side: [indices of that side's q]}`` from ``observation.state`` names
    (same stored-column parsing as ``dashboard.replay``)."""
    q_index: dict[str, list[int]] = {}
    for i, name in enumerate(state_names):
        parts = str(name).split(".")
        if len(parts) >= 3 and parts[1] == "q":     # e.g. "left.q.3"
            q_index.setdefault(parts[0], []).append(i)
    return q_index


def _action_qd_index(action_names: list[str]) -> dict[str, list[int]]:
    """``{side: [indices of that side's q_d]}`` from stored action names."""
    qd_index: dict[str, list[int]] = {}
    for i, name in enumerate(action_names):
        parts = str(name).split(".")
        if len(parts) >= 3 and parts[1] == "q_d":  # e.g. "left.q_d.3"
            qd_index.setdefault(parts[0], []).append(i)
    return qd_index


def _gripper_index(action_names: list[str]) -> dict[str, int]:
    """``{side: index of "<side>.gripper"}`` from the action column names."""
    out: dict[str, int] = {}
    for i, name in enumerate(action_names):
        parts = str(name).split(".")
        if len(parts) == 2 and parts[1] == "gripper":
            out[parts[0]] = i
    return out


def _read_episode_ref_arrays(ref: EpisodeRef):
    """One episode's non-video columns: ``(state_names, action_names, states,
    actions, fps, tasks)``. Reads the underlying parquet directly (never decodes
    video — teaching needs only the proprio columns). Purely local."""
    with _hub_offline():
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(ref.repo_id, root=ref.dataset_path)
        row = ds.meta.episodes[ref.episode_index]
        lo, hi = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        feats = ds.meta.features
        state_names = [str(n) for n in (feats.get("observation.state") or {}).get("names") or []]
        action_names = [str(n) for n in (feats.get("action") or {}).get("names") or []]
        sel = ds.hf_dataset.select(range(lo, hi))
        states = np.stack([np.asarray(x, dtype=np.float64).ravel() for x in sel["observation.state"]])
        actions = np.stack([np.asarray(x, dtype=np.float64).ravel() for x in sel["action"]])
        tasks = [str(t) for t in (row.get("tasks") or [])]
        return state_names, action_names, states, actions, float(ds.meta.fps), tasks


def _read_episode_arrays(ds_root: str, repo_id: str, episode_index: int):
    """Compatibility wrapper around the canonical :class:`EpisodeRef` reader."""
    return _read_episode_ref_arrays(EpisodeRef(ds_root, repo_id, episode_index))


def skill_from_episode_ref(ref: EpisodeRef, name: str) -> Skill:
    """Teach type 1: a skill from one recorded episode's commanded trajectory.

    Replay commands the ``<side>.q_d.*`` slice of ``action`` through the same qpos
    controller used during collection. The corresponding measured ``q`` is retained
    in :attr:`Skill.measured_q` for diagnostics, but never drives replay. The gripper
    channel is the recorded ``<side>.gripper`` action. Which sides exist comes from
    the stored action names, so a single-arm episode teaches a single-arm skill.
    """
    state_names, action_names, states, actions, fps, tasks = _read_episode_ref_arrays(ref)
    qd_index = _action_qd_index(action_names)
    if not qd_index:
        raise ValueError(
            f"episode {ref.episode_index} of {ref.repo_id!r} has no per-side q_d "
            "columns in action — qpos replay has nothing to teach from"
        )
    state_q_index = _state_q_index(state_names)
    grip_index = _gripper_index(action_names)
    q = {side: actions[:, idx].astype(np.float64) for side, idx in qd_index.items()}
    measured_q = {
        side: states[:, state_q_index[side]].astype(np.float64)
        for side in q
        if side in state_q_index
        and len(state_q_index[side]) == q[side].shape[1]
    }
    gripper = {
        side: actions[:, i].astype(np.float64)
        for side, i in grip_index.items()
        if side in q and i < actions.shape[1]
    }
    skill = Skill(
        name=name,
        fps=fps,
        q=q,
        gripper=gripper,
        measured_q=measured_q,
        source={
            "type": "episode",
            "repo_id": ref.repo_id,
            "episode_index": ref.episode_index,
            "task": tasks[0] if tasks else "",
            "joint_command_source": "action.q_d",
            "measured_reference_source": "observation.state.q",
        },
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    skill.validate()
    return skill


def skill_from_episode(
    ds_root: str, repo_id: str, episode_index: int, name: str
) -> Skill:
    """Compatibility entry point accepting the historical three-part reference."""
    return skill_from_episode_ref(EpisodeRef(ds_root, repo_id, episode_index), name)


# --------------------------------------------------------------------------- #
# Recorded replay schema + provenance
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _SkillRecordingCfg:
    """Dataset identity consumed by the shared :class:`EpisodeRecorder`."""

    repo_id: str
    frequency_hz: float


def skill_replay_repo_id(task: TaskCfg, skill: Skill) -> str:
    """One append-safe replay dataset per task and taught trajectory.

    Different skills can drive different arm subsets, which changes the action
    schema. Keeping the skill name in the repo id prevents those schemas from
    ever being mixed while the DFC sidecar still groups every replay under the
    task's single Skill view.
    """
    return f"{task.collection.repo_id}_skill_{skill.name}"


class SkillFrameBuilder:
    """Synchronized task observation plus the canonical action actually applied."""

    def __init__(self, observer: ObservationBuilder, layout: DFCStateActionLayout):
        self.observer = observer
        self.layout = layout

    def features(self) -> dict:
        features = self.observer.recording_features()
        features["action"] = {
            "dtype": "float32",
            "shape": (self.layout.dim,),
            "names": self.layout.action_names,
        }
        features["skill.source_index"] = {
            "dtype": "int64",
            "shape": (1,),
            "names": ["source_frame_index"],
        }
        return features

    def build(self, observation: dict, action, source_index: int = 0) -> dict:
        frame = dict(observation)
        frame["action"] = np.asarray(action, dtype=np.float32).ravel()
        frame["skill.source_index"] = np.array([source_index], dtype=np.int64)
        return frame


def skill_replay_metadata(
    *,
    task: TaskCfg,
    task_name: str | None,
    skill: Skill,
    run_id: str,
    control_sides: list[str],
    frequency_hz: float,
    command_frequency_hz: float,
    recorded_frames: int,
    completed: bool,
    error: BaseException | None,
    gripper_closed_threshold: float | None = None,
) -> dict:
    """One skill-replay episode annotation stored in the DFC sidecar."""
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "task": {
            "name": task_name,
            "instruction": task.language_instruction,
            "collection_repo_id": task.collection.repo_id,
        },
        "skill": {
            "name": skill.name,
            "source": dict(skill.source),
        },
        "replay": {
            "frequency_hz": float(frequency_hz),
            "command_frequency_hz": float(command_frequency_hz),
            "joint_interpolation": "linear",
            "gripper_mode": "recorded" if gripper_closed_threshold is None else "binary",
            "gripper_closed_threshold": gripper_closed_threshold,
            "gripper_interpolation": "zero_order_hold",
            "source_frames": int(skill.frames),
            "recorded_frames": int(recorded_frames),
            "control_sides": list(control_sides),
            "completed": bool(completed),
            "error": None if error is None else f"{type(error).__name__}: {error}",
        },
    }


# --------------------------------------------------------------------------- #
# Repeat: the skill-replay loop + its process node
# --------------------------------------------------------------------------- #


class SkillLoop:
    """Streams one skill's trajectory as qpos setpoints through a Brain.

    The reusable core (takes an already-attached :class:`Brain`), so it runs
    in-process in tests with fakes; :class:`SkillNode` wraps it in the standard
    spawned-process shape. Two stages:

    1. **Converge** — post the trajectory's FIRST target repeatedly (keeping the
       deadman fed) until every driven side's measured ``q`` remains within
       ``start_tolerance`` for ``start_settle_s`` continuously. The arm-side
       bootstrap MoveJs to that first setpoint, so this stage simply outlasts the
       (multi-second) approach; ``start_timeout_s`` bounds it.
    2. **Replay** — retain every source frame at its absolute taught-time deadline
       while posting linearly interpolated qpos commands at 200 Hz between those
       frames. A missed source deadline aborts rather than skipping or compressing
       frames. After the last frame the final target is held for ``settle_s``.
    """

    def __init__(
        self,
        brain: Brain,
        skill: Skill,
        control_arms: dict[str, ArmCfg],
        frequency_hz: float | None = None,
        command_frequency_hz: float = DEFAULT_COMMAND_FREQUENCY_HZ,
        gripper_closed_threshold: float | None = None,
        start_tolerance: float = 0.02,
        start_timeout_s: float = 60.0,
        start_settle_s: float = 0.5,
        settle_s: float = 0.1,
        on_start_settle=None,
        on_step=None,
    ) -> None:
        self.brain = brain
        self.skill = skill
        self.control_arms = {s: a for s, a in control_arms.items() if s in skill.q}
        if not self.control_arms:
            raise ValueError(
                f"skill {skill.name!r} (sides {skill.sides}) matches no driveable arm"
            )
        self.fps = float(frequency_hz or skill.fps)
        if self.fps <= 0:
            raise ValueError(f"replay rate must be positive, got {self.fps}")
        self.command_frequency_hz = float(command_frequency_hz)
        if self.command_frequency_hz <= 0.0:
            raise ValueError("command_frequency_hz must be positive")
        self.gripper_closed_threshold = (
            None if gripper_closed_threshold is None else float(gripper_closed_threshold)
        )
        self.start_tolerance = float(start_tolerance)
        self.start_timeout_s = float(start_timeout_s)
        self.start_settle_s = float(start_settle_s)
        self.settle_s = float(settle_s)
        self.on_start_settle = on_start_settle
        self.on_step = on_step
        self.frames_posted = 0

        # Preserve the recorded gripper targets by default. The shared executor
        # can still apply a threshold when binary replay is explicitly requested.
        self.layout = DFCStateActionLayout.from_arms(
            self.control_arms, [], list(self.control_arms)
        )
        self._gripper_sides = {
            side for side, values in self.skill.gripper.items()
            if side in self.control_arms and np.asarray(values).size
        }
        self.action_executor = ActionExecutor(
            brain,
            self.layout,
            self.control_arms,
            gripper_closed_threshold=self.gripper_closed_threshold,
            gripper_sides=self._gripper_sides,
        )
        self._last_processed_index = -1
        self._last_executed_action: np.ndarray | None = None

        if self.start_tolerance <= 0.0:
            raise ValueError("start_tolerance must be positive")
        if self.start_timeout_s <= 0.0:
            raise ValueError("start_timeout_s must be positive")
        if self.start_settle_s < 0.0:
            raise ValueError("start_settle_s cannot be negative")
        if self.settle_s < 0.0:
            raise ValueError("settle_s cannot be negative")

    def _action(self, index: int) -> np.ndarray:
        return self.layout.pack_action(
            {side: self.skill.q[side][index] for side in self.control_arms},
            {
                side: float(self.skill.gripper[side][index])
                for side in self._gripper_sides
            },
            dtype=np.float64,
        )

    def _post(self, index: int, *, post: bool = True) -> np.ndarray:
        index = min(int(index), self.skill.frames - 1)
        if index < self._last_processed_index:
            raise ValueError(
                f"skill action index moved backward from "
                f"{self._last_processed_index} to {index}"
            )
        if index == self._last_processed_index:
            if post:
                self.action_executor.repost()
            if self._last_executed_action is None:
                raise RuntimeError("skill action state is unavailable for repost")
            return self._last_executed_action.copy()

        executed, _commands = self.action_executor.step(
            self._action(index), post=post
        )
        self._last_executed_action = executed
        self._last_processed_index = index
        return self._last_executed_action.copy()

    def _far_sides(self, index: int) -> list[str]:
        """Driven sides whose measured ``q`` is missing or > tolerance from frame
        ``index``'s target (L-inf, over the target's dof)."""
        far = []
        for side in self.control_arms:
            target = self.skill.q[side][index]
            s = self.brain.latest(f"{side}/q")
            if s.n == 0:
                far.append(side)
                continue
            measured = np.asarray(s.newest, dtype=np.float64)[: target.shape[0]]
            if float(np.max(np.abs(measured - target))) > self.start_tolerance:
                far.append(side)
        return far

    def run(self, stop_event) -> bool:
        """Replay the skill; True if it ran to completion, False if stopped."""
        post_hz = max(self.command_frequency_hz, self.fps, _MIN_POST_HZ)
        n = self.skill.frames
        log.info(
            "skill %r: driving %s to the start pose "
            "(tol %.3f rad, settle %.2fs, timeout %.0fs)…",
            self.skill.name, list(self.control_arms), self.start_tolerance,
            self.start_settle_s, self.start_timeout_s,
        )
        rate = RateLimiter(post_hz)
        rate.reset()
        deadline = time.monotonic() + self.start_timeout_s
        settled_since = None
        start_settle_notified = False
        while not stop_event.is_set():
            self._post(0)
            far = self._far_sides(0)
            now = time.monotonic()
            if far:
                settled_since = None
            else:
                if settled_since is None:
                    settled_since = now
                    if (
                        not start_settle_notified
                        and self.on_start_settle is not None
                    ):
                        if self._last_executed_action is None:
                            raise RuntimeError("skill start action is unavailable")
                        # This is a notification only: its return value cannot gate
                        # replay. The production callback performs one queue put.
                        self.on_start_settle(self._last_executed_action.copy())
                        start_settle_notified = True
                if now - settled_since >= self.start_settle_s:
                    break
            if now > deadline:
                raise RuntimeError(
                    f"arm(s) {far} did not reach the skill's start pose within "
                    f"{self.start_timeout_s:.0f}s (within {self.start_tolerance} rad "
                    f"for {self.start_settle_s:.2f}s) "
                    "— check for an E-stop / fault / safety halt"
                )
            rate.sleep()
        if stop_event.is_set():
            log.info("skill %r: stopped before the start pose was reached", self.skill.name)
            return False

        log.info(
            "skill %r: start pose reached; replaying %d frames at %.1f fps "
            "(%.1fs, q-space commands at %.1f Hz, gripper=%s, "
            "gripper_threshold=%s)",
            self.skill.name, n, self.fps, n / self.fps, self.command_frequency_hz,
            sorted(self._gripper_sides) or "none", self.gripper_closed_threshold,
        )
        frame_period = 1.0 / self.fps
        post_period = 1.0 / post_hz
        allowed_lateness = min(_MAX_FRAME_LATENESS_S, 0.5 * frame_period)
        t0 = time.monotonic()
        next_keepalive = t0 + post_period
        max_lateness = 0.0
        for index in range(n):
            frame_deadline = t0 + index * frame_period
            segment_start = frame_deadline - frame_period
            previous_action = self._action(max(0, index - 1))
            target_action = self._action(index)
            while not stop_event.is_set():
                wake_at = min(frame_deadline, next_keepalive)
                remaining = wake_at - time.monotonic()
                if remaining > 0.0:
                    stop_event.wait(remaining)
                    continue
                now = time.monotonic()
                if now >= frame_deadline:
                    break
                if next_keepalive < now - post_period:
                    next_keepalive += (
                        int((now - next_keepalive) // post_period) * post_period
                    )
                alpha = min(
                    1.0,
                    max(0.0, (next_keepalive - segment_start) / frame_period),
                )
                self.action_executor.step(
                    interpolate_qpos_action(
                        previous_action,
                        target_action,
                        alpha,
                        self.layout,
                        self.control_arms,
                    )
                )
                next_keepalive += post_period
            if stop_event.is_set():
                break

            now = time.monotonic()
            lateness = max(0.0, now - frame_deadline)
            max_lateness = max(max_lateness, lateness)
            if lateness > allowed_lateness:
                raise RuntimeError(
                    f"skill {self.skill.name!r}: frame {index}/{n - 1} missed its "
                    f"deadline by {lateness * 1e3:.1f} ms (limit "
                    f"{allowed_lateness * 1e3:.1f} ms); aborting instead of "
                    "skipping or catch-up posting"
                )
            executed = self._post(index, post=index == 0 or index == n - 1)
            self.frames_posted += 1
            if self.on_step is not None:
                self.on_step(index, executed)

        if stop_event.is_set():
            log.info(
                "skill %r: stopped at frame %d/%d",
                self.skill.name, max(self.frames_posted - 1, 0), n,
            )
            return False

        end_deadline = t0 + (n - 1) * frame_period + self.settle_s
        while not stop_event.is_set():
            now = time.monotonic()
            if now >= end_deadline:
                log.info(
                    "skill %r: replay finished "
                    "(%d frames, max timing lateness %.1f ms)",
                    self.skill.name, n, max_lateness * 1e3,
                )
                return True
            remaining = min(end_deadline, next_keepalive) - now
            if remaining > 0.0:
                stop_event.wait(remaining)
                continue
            self.action_executor.repost()
            next_keepalive = time.monotonic() + post_period
        log.info(
            "skill %r: stopped after the final frame during settle", self.skill.name
        )
        return False


class _SkillRecordingWorker:
    """Capture and serialize replay frames outside the actuation loop.

    Replay only hands this worker an index, the already-commanded action, and a
    timestamp. Camera/state observation and dataset encoding happen on worker
    threads, never gate trajectory start, and only report failures after physical
    control has been released.
    """

    _STOP = object()

    def __init__(
        self,
        recorder,
        brain,
        observer,
        frame_builder,
        live_values,
    ) -> None:
        self.recorder = recorder
        self.brain = brain
        self.observer = observer
        self.frame_builder = frame_builder
        self.live_values = live_values
        self.recorded_frames = 0
        self._error: BaseException | None = None
        self._error_lock = threading.Lock()
        # These queues deliberately do not apply backpressure to the command loop.
        # Capture requests contain only a small action vector; snapshots may be
        # larger, but the writer normally drains them at the configured replay FPS.
        self._capture_queue: queue.Queue = queue.Queue()
        self._write_queue: queue.Queue = queue.Queue()
        self._closed = False
        self._writer_thread = threading.Thread(
            target=self._write,
            name="skill-recorder-writer",
            daemon=True,
        )
        self._capture_thread = threading.Thread(
            target=self._capture,
            name="skill-recorder-capture",
            daemon=True,
        )
        self._writer_thread.start()
        self._capture_thread.start()

    def check(self) -> None:
        with self._error_lock:
            error = self._error
        if error is not None:
            raise RuntimeError(
                "asynchronous skill replay recording failed"
            ) from error

    def _set_error(self, error: BaseException) -> None:
        with self._error_lock:
            if self._error is None:
                self._error = error

    def submit(
        self,
        index: int,
        action: np.ndarray,
        tick_timestamp_ns: int,
    ) -> None:
        # An unbounded Queue.put_nowait is a short in-memory handoff. In
        # particular, it neither reads cameras nor waits for video encoding.
        self._capture_queue.put_nowait(
            (int(index), np.asarray(action).copy(), int(tick_timestamp_ns))
        )

    def _capture(self) -> None:
        while True:
            item = self._capture_queue.get()
            try:
                if item is self._STOP:
                    self._write_queue.put(self._STOP)
                    return
                index, action, tick_ns = item
                with self._error_lock:
                    failed = self._error is not None
                if failed:
                    continue
                snapshot = self.brain.observe()
                self._write_queue.put((index, action, snapshot, tick_ns))
            except BaseException as exc:  # noqa: BLE001 - owner thread re-raises it
                self._set_error(exc)
            finally:
                self._capture_queue.task_done()

    def _write(self) -> None:
        while True:
            item = self._write_queue.get()
            try:
                if item is self._STOP:
                    return
                index, action, snapshot, tick_ns = item
                with self._error_lock:
                    failed = self._error is not None
                if failed:
                    continue
                observation = self.observer.build(snapshot)
                if observation is None:
                    raise RuntimeError(
                        "skill replay observation is incomplete; missing "
                        f"{self.observer.missing(snapshot)}"
                    )
                self.recorder.add_frame(
                    self.frame_builder.build(
                        observation, action, source_index=index
                    ),
                    live_snapshot=snapshot,
                    live_values=self.live_values,
                    tick_timestamp_ns=tick_ns,
                )
                self.recorded_frames += 1
            except BaseException as exc:  # noqa: BLE001 - owner thread re-raises it
                self._set_error(exc)
            finally:
                self._write_queue.task_done()

    def close(self) -> None:
        if self._closed:
            self.check()
            return
        self._closed = True
        self._capture_queue.put(self._STOP)
        self._capture_thread.join()
        self._writer_thread.join()
        self.check()


class SkillNode(ProcessNode):
    """Live-system consumer for ``runtime.phase=skill``: teach-and-repeat replay.

    Drives the intersection of the skill's sides and the rig's control-enabled
    ``qpos``-kind arms (exposed as :attr:`drive_sides` so the session daemon can
    hand ``EnterControl`` only to arms this node will actually feed). Also
    publishes each driven side's END configuration on the horizon stream, so the
    dashboard's 3D scene shows a purple ghost at the skill's destination for the
    whole run.
    """

    def __init__(
        self,
        skill_cfg: SkillCfg,
        runtime: RuntimeCfg,
        brain_cfg: BrainCfg,
        run_id: str,
        arms: dict[str, ArmCfg],
        cameras: dict,
        task: TaskCfg,
        recording: RecordingCfg,
        task_name: str | None,
        skill: Skill,
        gripper_closed_threshold: float | None = None,
        factr: FactrCfg | None = None,
    ) -> None:
        self.name = "skill"
        self.skill_cfg = skill_cfg
        self.runtime = runtime
        self.brain_cfg = brain_cfg
        self.run_id = run_id
        self.arms = arms
        self.cameras = cameras
        self.task = task
        self.recording = recording
        self.task_name = task_name
        self.skill = skill
        self.recording_repo_id = (
            skill_cfg.recording_repo_id or skill_replay_repo_id(task, skill)
        )
        self.factr = factr
        self.live_visualization_stream_names = (
            configured_visualization_stream_names(arms, cameras, factr)
        )
        self.command_frequency_hz = float(brain_cfg.rate_hz)
        self.gripper_closed_threshold = (
            None if gripper_closed_threshold is None else float(gripper_closed_threshold)
        )
        self.drive_sides = [
            side for side in skill.sides
            if side in arms and arms[side].control_enabled
            and arms[side].control.kind == "qpos"
        ]

    def run(self, stop_event) -> None:
        live_visualization_stream_names = getattr(
            self,
            "live_visualization_stream_names",
            configured_visualization_stream_names(
                self.arms, self.cameras, getattr(self, "factr", None)
            ),
        )
        skipped = [s for s in self.skill.sides if s not in self.drive_sides]
        if skipped:
            log.warning(
                "skill %r: side(s) %s not driven (need a control-enabled arm with a "
                "qpos control kind on this rig)", self.skill.name, skipped,
            )
        if not self.drive_sides:
            # One-shot CLI path; the session daemon refuses such a start up front.
            raise ValueError(
                f"skill {self.skill.name!r} has no driveable side on this rig"
            )

        observer = ObservationBuilder(
            self.arms,
            self.cameras,
            self.task.language_instruction,
            self.task.state_signals,
            video=self.recording.video,
        )
        registry = StreamRegistry(self.runtime.runtime_dir, self.run_id)
        brain = Brain(
            registry,
            list(dict.fromkeys([
                *observer.stream_names,
                *(f"{side}/q" for side in self.drive_sides),
                *live_visualization_stream_names,
            ])),
            self.brain_cfg.attach_timeout_s,
        )
        try:
            brain.attach(stop_event=stop_event)
        except AttachAborted:
            log.info("skill attach aborted by shutdown")
            brain.close()
            return
        observer.bind_stream_metadata(brain.stream_metadata)
        live_stream_metadata = {
            name: brain.stream_metadata[name]
            for name in live_visualization_stream_names
        }
        live_aliases = {
            name: feature
            for name, feature in observer.image_stream_features.items()
            if name in live_stream_metadata
        }

        control_registry = StreamRegistry(self.runtime.runtime_dir, self.run_id, sub="control")
        specs_by_side = {}
        for side in self.drive_sides:
            arm = self.arms[side]
            specs = control_specs(side, arm.control)
            if arm.gripper.enabled and side in self.skill.gripper:
                specs[GRIPPER] = gripper_spec(side, arm.control.channel)
            specs_by_side[side] = specs
        brain.open_control(control_registry, specs_by_side)

        # Destination ghost: the skill's end configuration per driven side, on the
        # same stream the eval horizon uses (the dashboard mirror already poses a
        # purple ghost from it in every mode).
        horizon_writers: dict[str, StreamWriter] = {}
        latest_skill_visualization: dict[str, tuple[np.ndarray, int]] = {}
        for side in self.drive_sides:
            name = _HORIZON_STREAM.format(side=side)
            writer = StreamWriter.create(
                StreamSpec(
                    name=name, dim=int(self.skill.q[side].shape[1]),
                    capacity=16, dtype="float64", rate_hz=1.0,
                ),
                self.run_id,
                registry,
            )
            value = np.ascontiguousarray(
                self.skill.q[side][-1], dtype=np.float64
            )
            t_ns = time.monotonic_ns()
            writer.write(value, t_ns=t_ns)
            horizon_writers[side] = writer
            latest_skill_visualization[name] = (value.copy(), t_ns)

        recorder = None
        recording_worker = None
        loop = None
        recorded_frames = 0
        completed = False
        replay_hz = float(self.skill_cfg.frequency_hz or self.skill.fps)
        try:
            loop = SkillLoop(
                brain,
                self.skill,
                {side: self.arms[side] for side in self.drive_sides},
                frequency_hz=self.skill_cfg.frequency_hz,
                command_frequency_hz=getattr(
                    self,
                    "command_frequency_hz",
                    getattr(self.brain_cfg, "rate_hz", DEFAULT_COMMAND_FREQUENCY_HZ),
                ),
                gripper_closed_threshold=getattr(
                    self,
                    "gripper_closed_threshold",
                    None,
                ),
                start_tolerance=self.skill_cfg.start_tolerance,
                start_timeout_s=self.skill_cfg.start_timeout_s,
                start_settle_s=getattr(self.skill_cfg, "start_settle_s", 0.5),
                settle_s=self.skill_cfg.settle_s,
            )
            frame_builder = SkillFrameBuilder(observer, loop.layout)
            recorder = EpisodeRecorder.create(
                _SkillRecordingCfg(
                    repo_id=self.recording_repo_id,
                    frequency_hz=replay_hz,
                ),
                self.recording,
                frame_builder.features(),
                dataset_kind="skill",
                dataset_metadata={
                    "task": {
                        "name": self.task_name,
                        "instruction": self.task.language_instruction,
                        "collection_repo_id": self.task.collection.repo_id,
                    },
                    "skill": {
                        "name": self.skill.name,
                        "source": dict(self.skill.source),
                    },
                },
                run_id=self.run_id,
                live_stream_metadata=live_stream_metadata,
                live_stream_aliases=live_aliases,
                derived_stream_shapes={
                    _HORIZON_STREAM.format(side=side): (
                        int(self.skill.q[side].shape[1]),
                    )
                    for side in self.drive_sides
                },
            )
            recording_worker = _SkillRecordingWorker(
                recorder,
                brain,
                observer,
                frame_builder,
                latest_skill_visualization,
            )

            def record_start(action: np.ndarray) -> None:
                # Start camera/video work as soon as the joints enter tolerance so
                # encoder warm-up is absorbed by the fixed 0.5 s joint settle. This
                # queue handoff cannot delay or gate trajectory t0.
                recording_worker.submit(0, action, time.monotonic_ns())

            def record_step(index: int, action: np.ndarray) -> None:
                if index == 0:
                    return  # captured while frame 0 was held during joint settle
                recording_worker.submit(
                    index,
                    action,
                    time.monotonic_ns(),
                )

            loop.on_start_settle = record_start
            loop.on_step = record_step
            completed = loop.run(stop_event)
        finally:
            error = sys.exc_info()[1]
            # Release physical control before the potentially long video drain.
            self.mark_control_released()
            brain.stop_arms()
            recording_error = None
            if recording_worker is not None:
                try:
                    recording_worker.close()
                except Exception as exc:  # noqa: BLE001 - finish all IPC teardown
                    recording_error = exc
                recorded_frames = recording_worker.recorded_frames
            if recorder is not None:
                try:
                    if recorded_frames:
                        recorder.save_episode(
                            skill_replay_metadata(
                                task=self.task,
                                task_name=self.task_name,
                                skill=self.skill,
                                run_id=self.run_id,
                                control_sides=self.drive_sides,
                                frequency_hz=replay_hz,
                                command_frequency_hz=loop.command_frequency_hz,
                                recorded_frames=recorded_frames,
                                completed=(
                                    completed
                                    and error is None
                                    and recording_error is None
                                ),
                                error=error or recording_error,
                                gripper_closed_threshold=loop.gripper_closed_threshold,
                            )
                        )
                    else:
                        recorder.discard_episode()
                except Exception as exc:  # noqa: BLE001 - finish IPC teardown first
                    if recording_error is None:
                        recording_error = exc
                    else:
                        log.exception(
                            "error saving skill replay after recorder worker failed"
                        )
                finally:
                    recorder.finalize()
            for side, writer in horizon_writers.items():
                try:
                    writer.close()
                    writer.unlink()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("error releasing horizon stream for %s", side)
                registry.remove(_HORIZON_STREAM.format(side=side))
            brain.close()
            if recording_error is not None:
                raise recording_error
