r"""The session daemon: persistent hardware + task/control run state machine.

One long-lived process owns the rig for the dashboard's lifespan::

    dfc-session rig=bimanual runtime.sim=false

At startup it spawns the persistent hardware nodes (one process per arm, one per
camera) exactly once. Arms idle **read-only** (VIEWING: telemetry + status streams
flow, no control of any kind). A ``start`` command composes the selected task's
config, hands each control-enabled arm that phase's coefficients (an
:class:`~.interfaces.flexiv.EnterControl` on its session queue), and spawns the
phase's consumer (collection, eval, skill replay, or the control-only home-pose
recorder) — the same node the one-shot CLI runs. When the
consumer exits (user stop, self-finish, or crash) its outcome is recorded and the
session drops back to VIEWING with the hardware untouched.

**Protocol** (dashboard ↔ daemon):

* commands — JSON lines on **stdin**: ``{"cmd": "start", "phase": "collection",
  "task": "<name>"}`` (eval may add ``"policy": <conf/policy name>``,
  ``"host": <str>``, and/or ``"port": <int>`` to point at a different policy
  server; a ``"skill"`` phase takes ``"skill": <saved skill name>`` instead of a
  task), ``{"cmd": "switch", …same fields…}`` (atomic mode switch: stops any
  active run, then starts this one the moment the session is idle — see
  ``state.pending``). A start may carry one validated ``"on_success"`` start;
  the daemon queues it only while the first run is healthy, which powers the
  reset-skill → collection workflow. ``{"cmd": "stop"}`` also cancels a pending
  switch or success continuation. ``cancel_eval`` takes the active ``run_id``,
  ``run_seq`` and local skill server ``launch_id`` and excludes that launch
  from review before stopping. ``{"cmd": "restart"}`` stops and queues an
  exact replay of the active run command,
  ``{"cmd": "reconnect_arm", "side": "<side>"}`` / ``{"cmd": "respawn_camera",
  "name": "zed:<name>"}`` (replace that hardware node now, when no run needs
  it), ``{"cmd": "stop_factr"}`` / ``{"cmd": "restart_factr"}`` (stop, or
  gracefully replace, only the external FACTR-Server processes — grav-comp
  leaders + API relay — when ``factr.launch.enabled``; they start with the
  daemon, and a restart from stopped starts them again),
  ``{"cmd": "enable_leader_torque"}`` / ``{"cmd": "disable_leader_torque"}``
  (POST every leader relay to energize it, or ramp every torque term to zero
  and disable Dynamixel torque mode over ~3s),
  ``{"cmd": "enable_force_feedback"}`` /
  ``{"cmd": "disable_force_feedback"}`` (ramp follower-force feedback on every
  leader independently of gravity compensation),
  ``{"cmd": "enable_leaders", "task": "<name>"}`` (set the selected task's
  saved home pose as every leader's null-space target, enable force feedback,
  then ramp gravity/static-friction and the master torque gate on) /
  ``{"cmd": "disable_leaders"}`` (reuse the master three-second ramp-down path,
  then clear the force-feedback and null-space targets),
  ``{"cmd": "gripper",
  "side": "<side>", "action": "close|open|home"}`` (an explicit idle-time
  follower-gripper action),
  ``{"cmd": "move_home", "side": "<side>", "task": "<name>"}`` (plan and follow
  one idle arm's path to its recorded home, cancellable with ``stop``),
  ``{"cmd": "zero_ft_sensors", "unloaded": true}`` (operator-confirmed stationary
  tare on both arms, with per-arm outcomes in ``force_zero``),
  ``{"cmd": "shutdown"}``. stdin EOF == shutdown, so a dead dashboard can
  never leave an orphaned daemon holding robots.
* state — ``<runtime_dir>/session.json``, atomically replaced (same pattern as the
  stream-manifest registry): current mode, active run, a heartbeat timestamp, and
  the last run's outcome. The dashboard polls it.

**Supervision invariants**: a consumer exit returns the session to VIEWING (its
crashed control channels are swept so the next run can't attach a dead segment).
An **arm** node exit is NOT fatal: the arm is reported down (``arms_down`` in the
state file), a run it was commanding is stopped (with its save grace), its
leaked streams are swept and its session queue drained (a stale ``EnterControl``
must never fire on respawn), and the node is respawned periodically while no run
is active — a fresh process makes a fresh RDK connection (flexivrdk cannot
re-init in-process) and comes back **IDLE, read-only**; entering control is
always user-initiated. An alive-but-stale arm is only *reported* (never
auto-killed: a wedged RDK handle is indistinguishable from a long Enable/MoveJ);
the ``reconnect_arm`` command replaces it on demand.
A **camera** node exit or stall is likewise NOT fatal: the camera is reported
down (``cameras_down``), new runs omit its views from recording, and the
node is respawned periodically. A stalled node is killed first because a ZED
handle never recovers after its device drops. A replugged camera rejoins
recording on the next launch.
The **FACTR-Server processes** (when ``factr.launch.enabled``) are supervised
by :class:`~dual_flexiv_control.interfaces.factr.FactrServerSupervisor` in the
same spirit: a dead API relay is respawned (paced), a dead grav-comp teleop is
only reported (respawning would re-energize a leader without operator action),
and daemon shutdown SIGINTs the group so the leader servos always de-energize.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import logging
import math
import multiprocessing as mp
import os
import queue as queue_mod
import re
import signal
import sys
import threading
import time
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from multiprocessing.connection import Connection

import numpy as np

from .configs import Config
from .configs import register_configs
from . import last_seen
from .interfaces.factr.launch import FactrServerSupervisor
from .orphans import sweep as orphan_sweep
from .orphans import tag_supervisor
from .policy_streams import build_policy_stream_nodes
from .policy_streams import build_depth_node
from .policy_streams import depth_stream_name
from .policy_streams import idle_depth_rates
from .policy_streams import run_depth_rates
from .process import run_node
from .run_reports import arm_fault_report
from .run_reports import EVAL_END
from .review_status import skip_review
from .run_reports import SAVED_EPISODE
from .run_reports import read_report
from .session_socket import DEFAULT_LEASE_TIMEOUT_S
from .session_socket import ControlSocket
from .session_socket import socket_path
from .streams.registry import StreamRegistry
from .streams.registry import cleanup_run
from .streams.registry import cleanup_sub
from .streams.stream import StreamReader
from .system import _HARDWARE_GRACE_S
from .system import _escalate
from .system import _shutdown
from .system import active_coeffs
from .system import build_consumer
from .system import build_hardware_nodes
from .system import make_run_id
from .system import workspace_file
from .interfaces.flexiv.home import MAX_SAMPLE_AGE_S, HomeCommand
from .interfaces.flexiv.interface import EnterControl
from .interfaces.flexiv.interface import GripperCommand
from .interfaces.flexiv.interface import joint_limits_stream_name
from .interfaces.flexiv.force_zero import ForceZero
from .interfaces.flexiv.force_zero import SIDES as FORCE_ZERO_SIDES

log = logging.getLogger(__name__)

#: Session states surfaced in ``session.json``.
VIEWING = "viewing"
ZEROING_FORCE = "zeroing_force"
MOVING_HOME = "moving_home"
COLLECTION = "collection"
EVAL = "eval"
SKILL = "skill"
HOME_POSE = "home_pose"
SAVING = "saving"

PHASES = (COLLECTION, EVAL, SKILL, HOME_POSE)

#: Main supervise-loop cadence.
_TICK_S = 0.05
#: Heartbeat / state-file refresh cadence (also written immediately on any change).
_HEARTBEAT_S = 1.0
#: Arm-status poll cadence during a run (watches ``control_active`` for dropouts).
_STATUS_POLL_S = 0.5
#: How often a dead camera node is respawned (a recovered camera — e.g. after a
#: USB replug — comes back automatically without restarting the session).
_CAMERA_RESPAWN_S = 30.0
#: A live camera process gets this long after spawn to start producing frames
#: before it reads as down (a real ZED open takes several seconds).
_CAMERA_BOOT_GRACE_S = 20.0
#: A camera whose newest published frame is older than this reads as down.
_CAMERA_FRESH_S = 5.0
#: Cooperative grace when killing a stalled-but-alive camera node before its
#: respawn (a wedged ZED grab may not unwind; SIGTERM/SIGKILL follow promptly).
_CAMERA_KILL_GRACE_S = 2.0
#: How often a dead arm node is respawned while no run is active (a fresh
#: process makes a fresh RDK connection; the arm comes back IDLE, read-only).
_ARM_RESPAWN_S = 20.0
#: A live arm process gets this long after spawn to connect + start publishing
#: before it reads as down (a real RDK open retries for ~30 s).
_ARM_BOOT_GRACE_S = 45.0
#: An arm whose newest published status sample is older than this reads as down.
#: Generous: ``enter_control()`` (Enable/brake release) blocks without ticking
#: telemetry for several seconds.
_ARM_FRESH_S = 20.0
_LAST_SEEN_PERIOD_S = 2.0  # how often a live arm's joint positions are saved for the dashboards
#: numpy and scipy each load an OpenBLAS that starts one busy thread per core
#: at import: on the 48-core rig machine about 6 CPU-seconds within 0.3 s, for
#: every spawned process. An arm or camera node does no large linear algebra,
#: and a dead one is respawned for as long as it stays dead, so each respawn
#: took every core and made a running control loop miss its deadline. A value
#: the operator set in the daemon's environment wins.
_NODE_SPAWN_ENV = {"OPENBLAS_NUM_THREADS": "1"}
#: A spawned child inherits ``os.environ`` as it is during ``start()``.
_SPAWN_LOCK = threading.Lock()


def _start(proc, env: Mapping[str, str] | None = None) -> None:
    """Start a spawned process, with ``env`` added to what it inherits."""
    added = {key: value for key, value in (env or {}).items() if key not in os.environ}
    with _SPAWN_LOCK:
        os.environ.update(added)
        try:
            proc.start()
        finally:
            for key in added:
                del os.environ[key]
#: Cooperative grace when replacing a live arm node on ``reconnect_arm``.
_ARM_KILL_GRACE_S = 2.0
#: How long a queued (pending) start waits for the arms to finish winding down
#: out of their previous control session before it is abandoned. Counts from
#: the moment the session is otherwise idle (a stopping run's save does not
#: eat into it — an episode save may legitimately take minutes).
_PENDING_WINDDOWN_S = 20.0
#: Periodic orphan-sweep cadence (see :mod:`dual_flexiv_control.orphans`).
_ORPHAN_SWEEP_S = 300.0

#: session.json filename under the runtime dir (one session per runtime dir).
STATE_BASENAME = "session.json"


def state_path(runtime_dir: str | os.PathLike[str]) -> str:
    return os.path.join(str(runtime_dir), STATE_BASENAME)


# ---------------------------------------------------------------------------
# Protocol helpers (pure, testable)
# ---------------------------------------------------------------------------


def parse_command(line: str) -> dict | None:
    """One stdin line -> a command dict, or None if malformed (logged by caller)."""
    line = line.strip()
    if not line:
        return None
    try:
        cmd = json.loads(line)
    except json.JSONDecodeError:
        return None
    return cmd if isinstance(cmd, dict) and isinstance(cmd.get("cmd"), str) else None


def classify_outcome(
    phase: str, exitcode: int | None, stopping: bool, failure: str | None = None,
    *, skill: str | None = None, saved: bool = True,
) -> tuple[str, str]:
    """(outcome, human detail) for a consumer that exited with ``exitcode``.

    A clean exit after a user stop means the collection or partial eval episode
    saved; a clean self-exit means the run hit its target; anything non-zero is
    a crash. ``failure`` is why an eval rollout failed although it exited
    cleanly (e.g. the error ``skill`` ended with): that run is ``failed``.
    ``saved`` says whether that rollout's episode was saved.
    """
    if exitcode == 0 and failure and phase == EVAL:
        what = (
            f"skill run failed — {skill}" if skill
            else "eval failed — the policy program reported an error"
        )
        kept = (
            "The episode recorded up to then was saved to the dataset, marked as a "
            "failed run." if saved else "No episode was saved."
        )
        return "failed", f"{what}: {failure.rstrip('. ')}. {kept}"
    if exitcode == 0:
        if stopping:
            if phase == COLLECTION:
                return "saved", "collection stopped — episode saved to the dataset."
            if phase == SKILL:
                return "stopped", "skill replay stopped — partial episode saved."
            if phase == HOME_POSE:
                return "stopped", "home-pose control stopped."
            return "stopped", "eval stopped — partial episode saved to the dataset."
        if phase == COLLECTION:
            return "finished", "collection finished (target episodes reached)."
        if phase == SKILL:
            return "finished", "skill replay finished — episode saved to the dataset."
        if phase == HOME_POSE:
            return "finished", "home-pose control finished."
        return "finished", "eval finished — rollout episode saved to the dataset."
    if stopping:
        return (
            "stopped-error",
            f"run stopped but exited abnormally (code {exitcode}); "
            "a recording episode may not have saved.",
        )
    if phase == SKILL:
        return (
            "crashed",
            f"skill replay failed (exit code {exitcode}) — e.g. the arm never "
            "reached the skill's start pose (E-stop/fault/safety halt), or a "
            "source failed.",
        )
    return (
        "crashed",
        f"run stopped on its own (exit code {exitcode}) — a source likely failed "
        "(e.g. a camera, the FACTR server, or the policy server).",
    )


@dataclass
class SessionState:
    """What ``session.json`` carries; the dashboard's whole view of the daemon."""

    pid: int
    run_id: str
    rig: str
    sim: bool
    state: str = VIEWING
    task: str | None = None
    phase: str | None = None
    run_seq: int = 0
    run_started_ts: float | None = None
    #: Operator-selected outcome for the active eval: None, success, or failure.
    eval_success: bool | None = None
    #: The episode the last finished eval saved (``dataset_dir``, ``episode_index``,
    #: ``recorded_at``, ``run_seq``), so its outcome can still be set afterwards.
    eval_saved_episode: dict | None = None
    #: The last finished run was an eval that ``next_episode`` can start again.
    eval_next: bool = False
    heartbeat_ts: float = 0.0
    #: Transient operator feedback (e.g. a refused start); cleared on the next start.
    message: str | None = None
    #: Progress or most recent operator-requested force zero, independent of episodes.
    force_zero: dict | None = None
    #: The most recently finished run: {phase, task, outcome, exitcode, detail}.
    last_outcome: dict | None = None
    #: Camera nodes currently down (crashed / not producing). Non-fatal: VIEWING
    #: and launch continue with the available views.
    cameras_down: list = field(default_factory=list)
    #: Arm nodes currently down (crashed / not publishing). Non-fatal: a dead arm
    #: is respawned to IDLE telemetry automatically; runs it would feed are
    #: refused until it is back. Never auto-enters control.
    arms_down: list = field(default_factory=list)
    #: Streams the active run's policy asked for (registry names): the rig depth
    #: it reads (``policy.depth``) and the producers it starts itself
    #: (``policy.streams``). Empty while VIEWING and for policies that ask for none.
    policy_streams: list = field(default_factory=list)
    #: Those of them whose producer has died. The run continues; its policy sees
    #: the stream go stale.
    policy_streams_down: list = field(default_factory=list)
    #: The rig's depth being made now (``cam/<camera>/depth``): every camera under
    #: ``depth`` while idle; during a run the ``during_runs`` ones and those the
    #: run reads.
    depth_streams: list = field(default_factory=list)
    #: A queued start waiting for the session to go idle (an atomic switch's tail
    #: or a successful-run continuation): ``{phase, task, skill, ...}``, or None.
    #: The UI keys its transition affordance on this; there is no separate state.
    pending: dict | None = None
    #: Daemon-managed FACTR-Server processes (grav-comp leaders + API relay):
    #: the supervisor's status dict (state/units/down), or None when
    #: launch is not managed here (``factr.launch.enabled`` false, or sim).
    factr_servers: dict | None = None
    #: True for a ``--detached`` daemon (lifetime governed by the control
    #: socket's owner lease instead of stdin EOF).
    detached: bool = False
    # The persistent rig owns the workspace used for both streaming and display.
    workspace_file: str | None = None

    def __setattr__(self, name: str, value) -> None:
        # Count every assignment of ``message`` (not a dataclass field, so it
        # never reaches session.json): lets a control-socket reply carry the
        # feedback produced by exactly its own command.
        if name == "message":
            object.__setattr__(self, "_message_seq", getattr(self, "_message_seq", 0) + 1)
        object.__setattr__(self, name, value)


class StateFile:
    """Atomically-replaced JSON state file (same pattern as the stream registry)."""

    def __init__(self, path: str) -> None:
        self.path = path

    def write(self, state: SessionState) -> None:
        state.heartbeat_ts = time.time()
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as f:
            json.dump(asdict(state), f)
        os.replace(tmp, self.path)

    def remove(self) -> None:
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


def read_state(runtime_dir: str | os.PathLike[str]) -> dict | None:
    """Parse ``session.json`` under ``runtime_dir``, or None (absent/torn)."""
    try:
        with open(state_path(runtime_dir)) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Config composition (per session at startup; per run for the task's coeffs)
# ---------------------------------------------------------------------------


def compose_config(overrides: list[str]) -> Config:
    """Compose + validate the full config for ``overrides`` (plain dataclasses).

    Same result as the ``@hydra.main`` path in :mod:`.system` (schema-validated,
    ``runtime_dir`` resolved absolute against the cwd), via the compose API so the
    daemon can re-compose per run (``task=<name> runtime.phase=<phase>``).
    """
    from hydra import compose
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base=None, config_module="dual_flexiv_control.conf"):
        cfg = compose(config_name="config", overrides=overrides)
    config: Config = OmegaConf.to_object(cfg)
    if not os.path.isabs(config.runtime.runtime_dir):
        config.runtime.runtime_dir = os.path.abspath(config.runtime.runtime_dir)
    return config


def run_overrides(
    session_overrides: list[str], task: str, phase: str, extra: list[str] = (),
) -> list[str]:
    """The compose overrides for one run: the session's, re-pinned to task + phase.

    ``extra`` overrides (e.g. a per-run ``policy.port``) are appended last and
    likewise re-pinned: a session override of the same key is dropped so the
    per-run value wins.
    """
    pinned = {"task", "runtime.phase", *(e.split("=", 1)[0].lstrip("+~") for e in extra)}
    keep = [
        o for o in session_overrides
        if o.split("=", 1)[0].lstrip("+~") not in pinned
    ]
    return [*keep, f"task={task}", f"runtime.phase={phase}", *extra]


def _override_value(overrides: list[str], key: str) -> str | None:
    for o in overrides:
        k, _, v = o.partition("=")
        if k.lstrip("+~") == key:
            return v
    return None


#: Policy metadata probe budget for a remote eval server.
_PREFLIGHT_TCP_TIMEOUT_S = 3.0


def _policy_recording_name(metadata: object, fallback: str) -> str:
    """Resolve the operator-facing policy name advertised by a server."""
    candidates: list[object] = []
    if isinstance(metadata, Mapping):
        artifact = metadata.get("policy_artifact")
        if isinstance(artifact, Mapping):
            training = artifact.get("training_config")
            if isinstance(training, Mapping):
                candidates.append(training.get("job_name"))
            candidates.extend(
                (artifact.get("policy_name"), artifact.get("artifact_id"))
            )
        candidates.extend(
            (metadata.get("policy_name"), metadata.get("model_name"))
        )
    candidates.append(fallback)
    for candidate in candidates:
        name = str(candidate or "").strip()
        if name:
            return name
    return "policy"


def _repo_component(value: object, fallback: str) -> str:
    """Make one readable, filesystem-safe dataset path component."""
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip(".-")
    return component or fallback


def policy_eval_repo_id(
    *, task_name: str, collection_repo_id: str, policy_name: str
) -> str:
    """Return ``<namespace>/<task>_eval_<policy>`` for one dashboard eval."""
    namespace, separator, _leaf = str(collection_repo_id).rpartition("/")
    leaf = (
        f"{_repo_component(task_name, 'task')}_eval_"
        f"{_repo_component(policy_name, 'policy')}"
    )
    return f"{namespace}/{leaf}" if separator else leaf


def advertised_policy_profile(run_config: Config) -> tuple[str | None, str]:
    """Inspect an eval server and return ``(control kind, policy name)``.

    Servers without DFC's canonical metadata keep the explicitly composed
    controller for compatibility.  Once a server advertises ``policy_contract``,
    however, that contract is authoritative and malformed metadata is fatal. The
    artifact's training job name identifies its evaluation dataset; legacy and
    serverless policies fall back to the selected policy config's stable name.
    """
    policy = run_config.policy
    fallback_name = str(getattr(policy, "name", None) or policy.kind or "policy")
    if getattr(policy, "kind", None) != "remote":
        return None, fallback_name

    from .policy import policy_contract_from_metadata
    from .policy import probe_policy_metadata
    from .policy import validate_rtc_server_metadata

    metadata = probe_policy_metadata(
        policy,
        connect_timeout_s=_PREFLIGHT_TCP_TIMEOUT_S,
        infer_timeout_s=_PREFLIGHT_TCP_TIMEOUT_S,
    )
    validate_rtc_server_metadata(policy, metadata)
    contract = policy_contract_from_metadata(metadata)
    control_kind = None if contract is None else contract.control_kind
    return control_kind, _policy_recording_name(metadata, fallback_name)


def advertised_policy_control_kind(run_config: Config) -> str | None:
    """Compatibility shorthand for the server-advertised control kind."""
    return advertised_policy_profile(run_config)[0]


# ---------------------------------------------------------------------------
# Run preflight (fail fast BEFORE the arms are told to enter control)
# ---------------------------------------------------------------------------

def preflight_run(run_config: Config, phase: str) -> str | None:
    """Why this run would die on its external dependencies, or None to proceed.

    Historically an unreachable FACTR leader / policy server was discovered
    *inside* the consumer, after the arms had already been handed a control
    session — the consumer crashed, the arms waited out their channel timeout,
    and the next start was refused mid-wind-down. Checking here (cost ≤ ~1 s,
    touches no robot hardware) turns that into an instant, actionable refusal
    with the arms never leaving IDLE.

    * collection — nothing here: leader liveness is judged on the
      ``factr/<side>`` streams the run will actually read (the daemon's
      :meth:`SessionDaemon._factr_stale_sides` gate in ``_handle_start``), not
      on a separate HTTP probe that could disagree with them.
    * eval — metadata-driven launches already completed a protocol handshake.
      Legacy servers without a canonical contract get a bare TCP connect to
      ``host:port``: protocol-agnostic (OpenPI websocket + ACME HTTP alike) and
      enough to catch connection refusal. The consumer's own connection remains
      the backstop. Non-remote kinds (e.g. ``hold``) need no server.
    * skill — nothing external (arm proprio only).
    * home_pose — the same live FACTR stream/grav-comp checks as collection,
      applied by the daemon immediately before control starts.
    """
    if phase == EVAL:
        policy = run_config.policy
        if getattr(policy, "kind", None) != "remote":
            return None
        # Metadata-driven launch already completed a stronger protocol-level
        # handshake. Avoid following it with a bare TCP connection that an
        # OpenPI websocket server would quite reasonably log as a bad handshake.
        if getattr(policy, "require_server_contract", False):
            return None
        import socket

        host, port = policy.host, int(policy.port)
        try:
            socket.create_connection((host, port), timeout=_PREFLIGHT_TCP_TIMEOUT_S).close()
        except OSError as exc:
            return (
                f"start refused — policy server {host}:{port} is not reachable "
                f"({exc}). Start the policy server (or fix the host/port "
                "overrides), then retry."
            )
        return None
    return None  # SKILL: no external dependency


def follower_control_blocker(status: np.ndarray | None) -> str | None:
    """Why a follower must not be commanded, or ``None`` when control may start.

    ``NOT_ENABLED`` is intentionally commandable: the arm process performs the
    explicit Enable/brake-release transition when it receives ``EnterControl``.
    Every other non-READY state (manual/reduced/recovery/fault/booting/unknown)
    is treated conservatively as observation-only.  The E-stop bit is checked
    independently because it is the clearest operator-facing reason and remains
    authoritative even if an SDK version reports a surprising status code.
    """
    if status is None:
        return "status unavailable"
    try:
        vec = np.asarray(status, dtype=float).ravel()
    except (TypeError, ValueError):
        return "invalid status telemetry"
    if vec.size < 2:
        return "status unavailable"
    if not np.all(np.isfinite(vec[:2])):
        return "invalid status telemetry"
    if float(vec[1]) >= 0.5:
        return "E-stop pressed"

    code = int(vec[0])
    try:
        import flexivrdk

        name = flexivrdk.OperationalStatus(code).name
    except Exception:  # noqa: BLE001 - unknown/future SDK status is fail-safe
        return f"unrecognized operational status {code}"
    if name in ("READY", "NOT_ENABLED"):
        return None
    return name.replace("_", " ").lower()


# ---------------------------------------------------------------------------
# The daemon
# ---------------------------------------------------------------------------


@dataclass
class _ActiveRun:
    """The consumer process of the run in flight, plus its stop bookkeeping."""

    phase: str
    task: str
    proc: mp.process.BaseProcess
    stop_event: object                      # the consumer's own mp Event
    command_sides: list[str]
    #: Validated start payload retained so an operator reset can replay the exact
    #: policy/skill/control selection after the ordinary stop/save path finishes.
    start_cmd: dict = field(default_factory=dict)
    #: Signed-byte shared value for eval outcome (-1 unset, 0 failure, 1 success).
    eval_result: object | None = None
    control_released_event: object | None = None
    stopping: bool = False
    #: Dropout watchdog arms once every commanded side has reported control_active=1.
    watchdog_armed: bool = False
    active_sides: set = field(default_factory=set)
    #: The side the dropout watchdog stopped the run for, if it did.
    fault_side: str | None = None
    #: Producers of the streams this run's policy asked for; they end with it.
    streams: list = field(default_factory=list)


#: ``policy`` value of a start command that asks the daemon to pick the profile
#: from the server's handshake (see :mod:`.policy.profiles`).
AUTO_POLICY = "auto"
#: The policy profile of the skill server (``conf/policy/skills.yaml``).
SKILLS_PROFILE = "skills"


def _apply_skill(run_config: Config, probe: "_PolicyProbe | None", task: str) -> str:
    """Set a ``skills`` run up from the skill server's ``resolved`` answer.

    The skill, its filled-in arguments and the library commit go into
    ``policy.skill`` (the control service sends them in its run hello, and the
    server refuses if its commit moved since). The depth the skill
    reads (the ``<camera>/depth`` among its views) becomes ``policy.depth``,
    so the rig's producers for those cameras run for it at the rate it asks for;
    how the depth is made is the rig's (``depth.<camera>``). Returns the name
    the eval dataset is filed under: the skill's. Raises ValueError when the
    skill is for another task.
    """
    resolved = (probe.skill if probe is not None else None) or {}
    if not resolved:
        raise ValueError("no skill was checked with the skill server; choose a skill and retry")
    launch = getattr(probe, "launch", {}) or {}
    continuous = resolved.get("agent_mode") == "continuous"
    if (launch.get("continuous") or run_config.policy.skill.continuous) and not continuous:
        raise ValueError("the skill server did not confirm a continuous rollout")
    if continuous and (not resolved.get("profile") or resolved["profile"] != resolved["skill"]
                       or (launch.get("skill") and resolved["profile"] != launch["skill"])):
        raise ValueError("the skill server resolved a different continuous profile")
    needs = resolved.get("needs") or {}
    wanted = needs.get("task")
    if wanted and wanted != task:
        raise ValueError(f"skill {resolved.get('skill')} is for task {wanted!r}, not {task!r}; "
                         "pick that task in the Run row")
    if needs.get("streams"):
        raise ValueError(f"skill {resolved.get('skill')} declares its own perception streams; "
                         "this control service makes depth from the rig config only. Restart "
                         "the skill server so it sends the skill's camera views")
    # A skill drives only the arms it declares. Every other arm of the rig stays
    # out of control for this run (observed and recorded, never commanded), so a
    # one-arm skill runs on a two-arm rig under a one-arm workspace gate and
    # needs a task home for its own arms only.
    sides = [str(side) for side in needs.get("sides") or []]
    if sides:
        idle = [side for side in sides
                if side not in run_config.arms or not run_config.arms[side].control_enabled]
        if idle:
            raise ValueError(f"skill {resolved.get('skill')} drives {sides}, but arm(s) {idle} "
                             "are not control-enabled on this rig")
        for side, arm in run_config.arms.items():
            if side not in sides:
                arm.control_enabled = False
    policy = run_config.policy
    policy.skill.name = str(resolved["skill"])
    policy.skill.arguments = dict(resolved.get("arguments") or {})
    policy.skill.commit = str(resolved.get("commit") or "")
    policy.skill.continuous = continuous
    if continuous:
        # EvalNode plans its initial move before the gateway connects. A continuous
        # run must start at the measured pose, even with a task that declares a home.
        run_config.task.eval.move_to_home = False
    rates = needs.get("rate_hz") or {}
    depth = {}
    for view in needs.get("cameras") or []:
        camera, _, kind = str(view).rpartition("/")
        if kind == "depth" and camera:
            depth[camera] = float(rates.get(view) or 0.0)
    policy.depth = depth
    policy.streams = {}
    log.info("skill run: %s at %s, arguments %s, depth %s", policy.skill.name,
             policy.skill.commit, policy.skill.arguments, policy.depth)
    return policy.skill.name


class _PolicyProbe:
    """One eval start's policy-server handshake, run off the daemon's loop.

    The handshake waits on the network (seconds, when the server is slow or
    unreachable). Run inline it froze the whole daemon for that long: no
    heartbeat, no replies, a Stop queued behind it. Here a worker thread does
    the waiting and the start resumes on the loop once it has an answer.
    """

    def __init__(self, run_config: Config, *, auto: bool = False,
                 launch: dict | None = None) -> None:
        policy = run_config.policy
        self.endpoint = f"{policy.host}:{policy.port}"
        #: ``{"skill", "arguments"}`` from the start command: what a skill server
        #: is asked to resolve (``check``) once the profile is known to be ``skills``.
        self.launch = dict(launch or {})
        #: The skill server's ``resolved`` answer, for a ``skills`` run.
        self.skill: dict | None = None
        #: ``policy=auto``: the server is asked what it is, whatever it speaks,
        #: and the profile whose ``server_match`` it satisfies is picked.
        self.auto = auto
        self.profile: str | None = None
        self.metadata: dict = {}
        self.done = threading.Event()
        self._result: tuple[str | None, str] | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(run_config,), name="dfc-policy-probe", daemon=True
        )
        self._thread.start()

    def _run(self, run_config: Config) -> None:
        try:
            if self.auto:
                self._result = self._pick_profile(run_config)
            else:
                # Looked up at call time so the daemon and this thread agree on it.
                self._result = advertised_policy_profile(run_config)
            if self.profile == SKILLS_PROFILE or (
                not self.auto and getattr(run_config.policy, "kind", None) == "skills"
            ):
                from .policy.skill_server import check_skill

                policy = run_config.policy
                self.metadata, self.skill = check_skill(
                    str(policy.host), int(policy.port), str(self.launch.get("skill") or ""),
                    self.launch.get("arguments") or {}, timeout_s=_PREFLIGHT_TCP_TIMEOUT_S,
                )
        except BaseException as exc:  # noqa: BLE001 - re-raised on the loop by take()
            self._error = exc
        finally:
            self.done.set()

    def _pick_profile(self, run_config: Config) -> tuple[str | None, str]:
        from .policy import policy_contract_from_metadata
        from .policy.profiles import infer_policy_profile
        from .policy.profiles import probe_server

        policy = run_config.policy
        try:
            self.metadata, _transport = probe_server(
                str(policy.host), int(policy.port), _PREFLIGHT_TCP_TIMEOUT_S
            )
        except Exception as exc:  # noqa: BLE001 - one operator-facing reason
            raise ValueError(
                f"policy=auto: the policy server at {self.endpoint} is not reachable "
                f"({exc}). Start it, or choose a policy type by hand."
            ) from exc
        choice = infer_policy_profile(self.metadata)
        if choice.profile is None:
            raise ValueError(
                f"policy=auto: no policy profile could be picked for {self.endpoint}: "
                f"{choice.reason}. Choose a policy type by hand."
            )
        self.profile = choice.profile
        contract = policy_contract_from_metadata(self.metadata)
        return (None if contract is None else contract.control_kind), choice.profile

    def take(self) -> tuple[str | None, str]:
        """The server's advertised profile, or the handshake's failure re-raised."""
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


@dataclass
class _PendingStart:
    """A validated start waiting for the session to go idle."""

    cmd: dict
    #: Eval starts against a remote policy: the handshake in flight (or done).
    #: The start does not fire, and nothing counts down, until it has answered.
    probe: _PolicyProbe | None = None
    #: Monotonic deadline for the arm wind-down wait; None while a run is still
    #: stopping/saving (the countdown arms once the consumer is reaped).
    deadline: float | None = None
    #: Nonzero when this continuation may fire only if that exact run exits
    #: naturally and successfully. Ordinary atomic switches use None.
    after_success_run_seq: int | None = None


@dataclass
class _PolicyStreamUnit:
    """One stream producer: the rig's depth for a camera, or a stream a run's
    policy started itself.

    A policy's own is started with the run and stopped with it, never
    respawned; the rig's depth is kept across runs and respawned (paced). Its
    own stop event keeps a crash from reaching anything else.
    """

    node: object
    proc: mp.process.BaseProcess
    stop_event: object
    announced_down: bool = False
    spawned_at: float = field(default_factory=time.monotonic)


@dataclass
class _CameraUnit:
    """One camera node + its live process; respawned (paced) when it dies or stalls.

    Each camera gets its OWN stop event: ``run_node`` sets its stop event on a
    crash ("bring the system down with us" — the right call for a one-shot run),
    so sharing the session-wide event would let one dying camera cooperatively
    stop the arms and every other camera. Isolated events contain the blast
    radius to the camera itself.
    """

    node: object                            # ZedInterface (picklable, re-spawnable)
    proc: mp.process.BaseProcess
    stop_event: object                      # this camera's own mp Event
    spawned_at: float
    announced_down: bool = False
    stalled_since: float | None = None      # alive but not producing since (monotonic)


@dataclass
class _ArmUnit:
    """One arm node + its live process; respawned (paced) when it dies.

    Per-arm stop events for the same blast-radius reason as cameras. Unlike a
    camera, an alive-but-stale arm is never auto-killed (a wedged RDK handle is
    indistinguishable from a long Enable/MoveJ) — only a *dead* process is
    respawned, and the respawn comes back IDLE (read-only telemetry): entering
    control stays user-initiated, always.
    """

    node: object                            # FlexivInterface (picklable, re-spawnable)
    side: str
    proc: mp.process.BaseProcess
    stop_event: object                      # this arm's own mp Event
    spawned_at: float
    announced_down: bool = False
    #: Death already handled (joined + streams swept + session queue drained)?
    #: Reset on respawn. Keeps the one-shot cleanup from re-running every tend.
    reaped: bool = False


@dataclass
class _FactrUnit:
    """The FACTR producer node + its live process; respawned (paced) if it dies.

    Its own stop event for the same blast-radius reason as cameras. Like an arm
    (and unlike a camera), an alive-but-stale producer is never killed: stale
    ``factr/<side>`` streams mean the FACTR *server* is unreachable — the node
    reconnects per request and recovers on its own, while killing it would
    unlink the stream segments under every attached reader for no gain.
    """

    node: object                            # FactrInterface (picklable, re-spawnable)
    proc: mp.process.BaseProcess
    stop_event: object                      # the producer's own mp Event
    spawned_at: float
    announced_down: bool = False


@dataclass
class _SocketCommand:
    """A command that arrived on the control socket (stdin ones are bare dicts)."""

    cmd: dict
    conn: object
    request_id: object


#: What a detached daemon does once no owner holds the session any more.
ORPHAN_IDLE = "idle"          # stop the run, de-energize the leaders, keep viewing
ORPHAN_SHUTDOWN = "shutdown"  # full shutdown, exactly like stdin EOF
#: How long a detached daemon tolerates having no owner before reacting (a UI
#: restart or reconnect must fit inside it).
DEFAULT_ORPHAN_GRACE_S = 10.0


class SessionDaemon:
    """Owns the hardware processes and the mode state machine; see the module doc."""

    _force_zero: ForceZero | None = None
    _home: Connection | None = None
    _sim_home = None

    def __init__(
        self,
        config: Config,
        overrides: list[str],
        *,
        detached: bool = False,
        on_orphan: str = ORPHAN_IDLE,
        orphan_grace_s: float = DEFAULT_ORPHAN_GRACE_S,
        lease_timeout_s: float = DEFAULT_LEASE_TIMEOUT_S,
    ) -> None:
        if on_orphan not in (ORPHAN_IDLE, ORPHAN_SHUTDOWN):
            raise ValueError(f"on_orphan must be 'idle' or 'shutdown', got {on_orphan!r}")
        self.config = config
        self.overrides = overrides
        self.detached = bool(detached)
        self.on_orphan = on_orphan
        self.orphan_grace_s = float(orphan_grace_s)
        self.lease_timeout_s = float(lease_timeout_s)
        #: The control socket; created in serve() (unit tests build daemons
        #: without serving).
        self.socket: ControlSocket | None = None
        #: Owner-lease bookkeeping (detached only): has any owner ever attached,
        #: since when there has been none, and whether we already reacted.
        self._had_owner = False
        self._orphan_since: float | None = None
        self._orphan_handled = False
        #: Leaders still to de-energize once an orphaned run has wound down.
        self._orphan_leaders_pending = False
        self.run_id = make_run_id()
        self.ctx = mp.get_context("spawn")  # never fork: flexivrdk has live threads
        #: Session-wide stop for _shutdown's escalation; every hardware unit ALSO
        #: has its own event (set first in _teardown) so its crash stays contained.
        self.hw_stop = self.ctx.Event()
        #: side -> session queue, for every arm that accepts episode-control or
        #: explicit gripper commands.
        self.session_qs = {
            side: self.ctx.Queue()
            for side, arm in config.arms.items()
            if arm.control_enabled or arm.gripper.enabled
        }
        self.arms: list[_ArmUnit] = []
        self.cameras: list[_CameraUnit] = []
        self.factr: _FactrUnit | None = None
        #: The rig's depth producers by camera (``depth.<camera>``), built once.
        #: Never part of session health: runs that do not read them start
        #: without them.
        self.depth_nodes: dict = {}
        #: Why a camera under ``depth`` has no producer (a missing calibration…).
        self.depth_problems: dict[str, str] = {}
        #: The ones running now, by camera.
        self.depth: dict[str, _PolicyStreamUnit] = {}
        #: Cameras whose depth the active run reads.
        self._run_depth: tuple[str, ...] = ()
        self.factr_servers = self._make_factr_server_supervisor(config)
        self.run: _ActiveRun | None = None
        self.pending: _PendingStart | None = None
        self.cmd_q: queue_mod.Queue = queue_mod.Queue()
        self.state = SessionState(
            pid=os.getpid(),
            run_id=self.run_id,
            rig=_override_value(overrides, "rig") or "default",
            sim=bool(config.runtime.sim),
            workspace_file=workspace_file(config),
            detached=self.detached,
        )
        if self.factr_servers is not None:
            self.state.factr_servers = self.factr_servers.status()
        self.state_file = StateFile(state_path(config.runtime.runtime_dir))
        self._registry = StreamRegistry(config.runtime.runtime_dir, self.run_id)
        self._fatal: str | None = None

    @staticmethod
    def _make_factr_server_supervisor(config: Config) -> FactrServerSupervisor | None:
        """The FACTR-Server process supervisor, or None when launch is not ours.

        Not ours when: the rig doesn't enable it, the runtime is sim (the
        producer fabricates leader data — no real servers to run), or no
        configured leader side has a teleop module to launch.
        """
        launch = config.factr.launch
        if not launch.enabled or config.runtime.sim:
            return None
        sides = [s for s in config.factr.servers if s in launch.teleop_modules]
        missing = [s for s in config.factr.servers if s not in launch.teleop_modules]
        if missing:
            log.warning(
                "factr.launch enabled but side(s) %s have no teleop_modules entry — "
                "their leaders must be launched externally", missing,
            )
        if not sides:
            return None
        return FactrServerSupervisor(launch, sides, config.factr.leaders)

    # -- lifecycle -------------------------------------------------------------

    def start_hardware(self) -> None:
        nodes = build_hardware_nodes(self.config, self.run_id, self.session_qs)
        # Arms, cameras and the FACTR producer are all supervised individually
        # (down + respawn), never session-fatal.
        cam_nodes = [n for n in nodes if hasattr(n, "cam_name")]
        arm_nodes = [
            n for n in nodes
            if not hasattr(n, "cam_name") and n.name != "factr"
        ]
        factr_node = next((n for n in nodes if n.name == "factr"), None)
        if self.config.runtime.sim:
            # A fake idle arm ordinarily plays a sine wave. Hold both simulated
            # arms still for planning, subject to the same drift checks as hardware.
            self._sim_home = self.ctx.Event()
            for node in arm_nodes:
                node.sim_home = self._sim_home
        self.arms = [self._make_arm_unit(node) for node in arm_nodes]
        self.cameras = [self._make_camera_unit(node) for node in cam_nodes]
        self.factr = None if factr_node is None else self._make_factr_unit(factr_node)
        for camera in self.config.depth or {}:
            try:
                self.depth_nodes[camera] = build_depth_node(self.config, camera, self.run_id)
            except Exception as exc:  # noqa: BLE001 - a bad entry must not stop the rig
                self.depth_problems[camera] = str(exc)
                log.error("no depth for camera %s: %s", camera, exc)
        self._set_depth(idle_depth_rates(self.config))
        log.info(
            "session %s: %d arm node(s) + %d camera node(s) + %s up "
            "(rig=%s sim=%s); VIEWING",
            self.run_id, len(self.arms), len(self.cameras),
            "the factr node" if self.factr is not None else "no factr node",
            self.state.rig, self.state.sim,
        )

    def _make_arm_unit(self, node) -> _ArmUnit:
        stop_event = self.ctx.Event()  # per-arm: its crash must not stop the rest
        proc = self.ctx.Process(target=run_node, args=(node, stop_event), name=node.name)
        _start(proc, _NODE_SPAWN_ENV)
        return _ArmUnit(
            node=node, side=node.side, proc=proc, stop_event=stop_event,
            spawned_at=time.monotonic(),
        )

    def _make_camera_unit(self, node) -> _CameraUnit:
        stop_event = self.ctx.Event()  # per-camera: its crash must not stop the rest
        proc = self.ctx.Process(target=run_node, args=(node, stop_event), name=node.name)
        _start(proc, _NODE_SPAWN_ENV)
        return _CameraUnit(
            node=node, proc=proc, stop_event=stop_event, spawned_at=time.monotonic()
        )

    def _make_factr_unit(self, node) -> _FactrUnit:
        stop_event = self.ctx.Event()  # its own: a factr crash must not stop the rest
        proc = self.ctx.Process(target=run_node, args=(node, stop_event), name=node.name)
        _start(proc)
        return _FactrUnit(
            node=node, proc=proc, stop_event=stop_event, spawned_at=time.monotonic()
        )

    def _sweep_node_streams(self, node) -> None:
        """Reclaim a killed node's leaked segments so its respawn can re-create them.

        A node that died cleanly unlinked its own streams (no-op here); one that
        was SIGKILLed mid-life leaks them, and ``StreamWriter.create`` on the same
        names would then fail every respawn. For a dead arm this also drops its
        frozen ``<side>/status`` manifest — a stale ``control_active=1`` in it
        would otherwise wedge :meth:`_arms_still_in_control` into refusing every
        future start.
        """
        from multiprocessing import shared_memory

        from .streams.registry import shm_name_for

        for spec in node.declare_streams():
            try:
                shm = shared_memory.SharedMemory(
                    name=shm_name_for(self.run_id, spec.name), create=False
                )
                shm.close()
                shm.unlink()
                log.info("swept leaked segment of %s", spec.name)
            except FileNotFoundError:
                pass
            self._registry.remove(spec.name)

    def serve(self) -> int:
        """The supervise loop; returns the process exit code."""
        if not self.detached:
            # Attached: our lifetime is the spawner's stdin pipe (EOF = shutdown).
            self._start_stdin_listener()
        self._start_control_socket()
        self.start_hardware()
        if self.factr_servers is not None:
            # Auto-start the FACTR-Server processes with the daemon: the leaders
            # boot with gravity and feedback activation at 0; the dashboard
            # enables each independently, so there is nothing to wait out. Safe
            # at fresh boot — self.run is None, no arms in control.
            # Never let a spawn failure take the whole daemon down before it comes
            # up: the arms/cameras must still serve even if the FACTR leaders don't.
            try:
                _, detail = self.factr_servers.start_now()
                log.info("FACTR auto-start: %s", detail)
            except Exception:
                log.exception("FACTR auto-start failed; continuing without the FACTR leaders")
            self.state.factr_servers = self.factr_servers.status()
        self._publish_state()
        last_beat = time.monotonic()
        last_status_poll = 0.0
        last_hw_tend = 0.0
        last_orphan_sweep = time.monotonic()
        try:
            while True:
                changed = self._drain_commands()
                if self._fatal == "shutdown":
                    break
                changed |= self._reap_consumer()
                changed |= self._tend_force_zero()
                changed |= self._tend_home()
                changed |= self._tend_pending()
                changed |= self._tend_owner_lease()
                now = time.monotonic()
                if self.run is not None and now - last_status_poll >= _STATUS_POLL_S:
                    last_status_poll = now
                    self._watch_arm_dropout()
                if now - last_hw_tend >= 1.0:
                    last_hw_tend = now
                    changed |= self._tend_cameras()
                    changed |= self._tend_arms()
                    changed |= self._tend_policy_streams()
                    changed |= self._tend_depth()
                    self._tend_factr()
                    changed |= self._tend_factr_servers()
                if now - last_orphan_sweep >= _ORPHAN_SWEEP_S:
                    last_orphan_sweep = now
                    # Keeps other dead supervisors' debris from wedging OUR
                    # devices mid-session.
                    orphan_sweep(
                        self.config.runtime.runtime_dir,
                        keep_run_ids=(self.run_id,),
                    )
                if changed or now - last_beat >= _HEARTBEAT_S:
                    last_beat = now
                    self._publish_state()
                time.sleep(_TICK_S)
        finally:
            self._teardown()
        if self._fatal and self._fatal != "shutdown":
            log.error("session fatal: %s", self._fatal)
            return 1
        return 0

    def _teardown(self) -> None:
        if self._force_zero is not None:
            self._force_zero.close()
        if self._home is not None:
            self._home.close()
        # Stop the run first (the episode gets its save grace), then the hardware
        # (short grace; a wedged RDK handle is force-killed promptly), then sweep shm.
        if self.run is not None:
            log.info("shutdown: stopping active %s run (save grace %.0fs)…",
                     self.run.phase, self.config.runtime.save_grace_s)
            self.run.stop_event.set()
            _escalate([self.run.proc], cooperative_s=self.config.runtime.save_grace_s)
            self._stop_policy_streams(self.run)
            self.run = None
        self._set_depth({})
        if self.factr_servers is not None:
            # SIGINT now so the leaders de-energize while the hardware nodes
            # unwind in parallel; the blocking wait comes after.
            self.factr_servers.request_stop()
        factr_units = [unit for unit in (self.factr,) if unit is not None]
        for unit in (*self.arms, *self.cameras, *factr_units):  # each via its own event
            unit.stop_event.set()
        hw_procs = [unit.proc for unit in (*self.arms, *self.cameras, *factr_units)]
        _shutdown(hw_procs, self.hw_stop, save_grace_s=0.0)
        if self.factr_servers is not None:
            self.factr_servers.shutdown()  # wait out the de-energize; escalate if wedged
        n = cleanup_run(self.config.runtime.runtime_dir, self.run_id)
        self.state_file.remove()
        if self.socket is not None:
            self.socket.close()
        log.info("session shutdown complete; unlinked %d shm segment(s)", n)

    # -- command intake ----------------------------------------------------------

    def _start_stdin_listener(self) -> None:
        def _listen() -> None:
            for line in sys.stdin:
                cmd = parse_command(line)
                if cmd is None:
                    log.warning("ignoring malformed command line: %r", line.strip())
                    continue
                self.cmd_q.put(cmd)
            self.cmd_q.put({"cmd": "shutdown"})  # EOF: the dashboard is gone

        threading.Thread(target=_listen, name="dfc-session-stdin", daemon=True).start()

    def install_signal_handlers(self) -> None:
        def _handle(signum, _frame):  # noqa: ANN001
            log.info("session received signal %s -> shutdown", signum)
            self.cmd_q.put({"cmd": "shutdown"})

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def _start_control_socket(self) -> None:
        """Serve the control socket (acknowledged commands + pushed state).

        A socket that cannot be bound is fatal only for a detached daemon (it
        would be unreachable); an attached one still has stdin.
        """
        path = socket_path(self.config.runtime.runtime_dir)
        sock = ControlSocket(
            path,
            lambda cmd, conn, request_id: self.cmd_q.put(
                _SocketCommand(cmd, conn, request_id)
            ),
            lease_timeout_s=self.lease_timeout_s,
        )
        try:
            sock.start()
        except OSError:
            if self.detached:
                raise
            log.exception("control socket unavailable at %s; stdin commands only", path)
            return
        self.socket = sock

    def _publish_state(self) -> None:
        """Write ``session.json`` and push the same snapshot to socket subscribers."""
        self.state_file.write(self.state)
        if self.socket is not None:
            self.socket.publish(asdict(self.state))

    def _drain_commands(self) -> bool:
        changed = False
        while True:
            try:
                item = self.cmd_q.get_nowait()
            except queue_mod.Empty:
                return changed
            changed = True
            if isinstance(item, _SocketCommand):
                cmd, conn, request_id = item.cmd, item.conn, item.request_id
            else:
                cmd, conn, request_id = item, None, None
            kind = cmd.get("cmd")
            seq_before = getattr(self.state, "_message_seq", 0)
            if kind == "shutdown":
                self._fatal = "shutdown"
                self.state.message = "session shutting down"
            else:
                self._dispatch_command(kind, cmd)
            if conn is not None and request_id is not None and self.socket is not None:
                produced = getattr(self.state, "_message_seq", 0) != seq_before
                self.state.heartbeat_ts = time.time()
                self.socket.reply(conn, request_id, {
                    "cmd": kind,
                    "message": self.state.message if produced else None,
                    "state": asdict(self.state),
                })
            if self._fatal == "shutdown":
                return changed

    def _dispatch_command(self, kind: str | None, cmd: dict) -> None:
        if (self._force_zero is not None or self._home is not None) and kind in (
            "start", "switch", "restart", "next_episode", "gripper", "move_home",
            "zero_ft_sensors", "reconnect_arm",
        ):
            self.state.message = ("Wait for the home move to finish" if self._home is not None
                                  else "Wait for force zeroing to finish")
        elif kind == "zero_ft_sensors":
            self._handle_force_zero(cmd)
        elif kind == "start":
            self._handle_start(cmd)
        elif kind == "switch":
            self._handle_switch(cmd)
        elif kind == "stop":
            self._handle_stop()
        elif kind == "cancel_eval":
            self._handle_cancel_eval(cmd)
        elif kind == "restart":
            self._handle_restart()
        elif kind == "set_eval_success":
            self._handle_eval_success(cmd)
        elif kind == "next_episode":
            self._handle_next_episode(cmd)
        elif kind == "reconnect_arm":
            self._handle_reconnect_arm(cmd)
        elif kind == "respawn_camera":
            self._handle_respawn_camera(cmd)
        elif kind == "stop_factr":
            self._handle_stop_factr()
        elif kind == "restart_factr":
            self._handle_restart_factr()
        elif kind == "enable_leader_torque":
            self._handle_leader_torque(enable=True, side=cmd.get("side"))
        elif kind == "disable_leader_torque":
            self._handle_leader_torque(enable=False, side=cmd.get("side"))
        elif kind == "enable_force_feedback":
            self._handle_force_feedback(enable=True, side=cmd.get("side"))
        elif kind == "disable_force_feedback":
            self._handle_force_feedback(enable=False, side=cmd.get("side"))
        elif kind == "enable_leaders":
            self._handle_leaders(enable=True, task=cmd.get("task"))
        elif kind == "disable_leaders":
            self._handle_leaders(enable=False)
        elif kind == "gripper":
            self._handle_gripper(cmd)
        elif kind == "move_home":
            self._handle_move_home(cmd)
        else:
            self.state.message = f"unknown command {kind!r}"
            log.warning("unknown command: %r", cmd)

    # -- owner lease (detached daemons) ---------------------------------------------

    def _tend_owner_lease(self) -> bool:
        """React once nobody holds a detached session any more.

        The attached daemon's guarantee is "stdin EOF = shutdown": a dead
        dashboard can never leave robots held. A detached daemon keeps that
        guarantee through the control socket's owner lease instead. Once an
        owner has attached and then every owner lease has lapsed for
        ``orphan_grace_s`` (long enough for a UI restart to reattach):

        * ``on_orphan="idle"`` (default) — stop the active run (the episode
          still gets its save grace) and cancel any queued start; once the run
          has wound down, de-energize the leaders. The hardware nodes stay up
          **read-only** (VIEWING), ready for the next owner.
        * ``on_orphan="shutdown"`` — full shutdown, exactly like stdin EOF.

        Nothing happens before the first owner attaches: a freshly booted
        session is VIEWING with nothing commanding the arms.
        """
        if not self.detached or self.socket is None:
            return False
        changed = False
        if self._orphan_leaders_pending and self.run is None:
            # The orphaned run is down; only now is it safe to let the leaders
            # go limp (teleop no longer follows them).
            self._orphan_leaders_pending = False
            self._handle_leaders(enable=False)
            changed = True
        if self.socket.owner_count() > 0:
            self._had_owner = True
            self._orphan_since = None
            self._orphan_handled = False
            self._orphan_leaders_pending = False
            return changed
        if not self._had_owner or self._orphan_handled:
            return changed
        now = time.monotonic()
        if self._orphan_since is None:
            self._orphan_since = now
            return changed
        if now - self._orphan_since < self.orphan_grace_s:
            return changed
        self._orphan_handled = True
        if self.on_orphan == ORPHAN_SHUTDOWN:
            log.warning("no session owner for %.0fs — shutting down", self.orphan_grace_s)
            self.cmd_q.put({"cmd": "shutdown"})
            return True
        log.warning(
            "no session owner for %.0fs — stopping any run and de-energizing the "
            "leaders (hardware stays up, read-only)", self.orphan_grace_s,
        )
        if self.run is not None or self.pending is not None or self._force_zero is not None or self._home is not None:
            self._handle_stop()
        self._orphan_leaders_pending = True
        self.state.message = (
            "the controlling UI disconnected — run stopped and leaders "
            "de-energized; hardware is idle"
        )
        return True

    # -- run lifecycle -----------------------------------------------------------

    @staticmethod
    def _validate_start(cmd: dict) -> str | None:
        """Why this start/switch command is malformed, or None if well-formed.

        Purely structural: live-state gates (active run, wind-down, arms
        down, preflight) stay in :meth:`_handle_start`, where they apply at
        execution time — a queued switch re-passes them when it actually fires.
        """
        phase, task = cmd.get("phase"), cmd.get("task")
        if phase not in PHASES or not task:
            return f"bad start command (phase={phase!r}, task={task!r})"
        skill_name = cmd.get("skill")
        if skill_name is not None and not (
            isinstance(skill_name, str) and skill_name
            and all(c.isalnum() or c in "._-" for c in skill_name)
        ):
            return f"bad start command (skill={skill_name!r})"
        if phase == SKILL and not skill_name:
            return "bad start command (a skill run needs a skill name)"
        port = cmd.get("port")
        if port is not None and not (isinstance(port, int) and 0 < port < 65536):
            return f"bad start command (port={port!r})"
        host = cmd.get("host")
        if host is not None and not (
            isinstance(host, str) and host
            and all(c.isalnum() or c in "._-" for c in host)
        ):
            return f"bad start command (host={host!r})"
        policy = cmd.get("policy")
        if policy is not None and not (
            isinstance(policy, str) and policy
            and all(c.isalnum() or c in "._-" for c in policy)
        ):
            return f"bad start command (policy={policy!r})"
        control_enabled = cmd.get("control_enabled")
        if control_enabled is not None and not (
            isinstance(control_enabled, dict)
            and all(
                isinstance(side, str)
                and side
                and all(c.isalnum() or c == "_" for c in side)
                and isinstance(enabled, bool)
                for side, enabled in control_enabled.items()
            )
        ):
            return f"bad start command (control_enabled={control_enabled!r})"
        launch = cmd.get("launch")
        if launch is not None:
            skill = launch.get("skill") if isinstance(launch, dict) else None
            arguments = launch.get("arguments", {}) if isinstance(launch, dict) else None
            if not (
                isinstance(skill, str) and skill
                and all(c.isalnum() or c == "_" for c in skill)
                and isinstance(launch.get("continuous", False), bool)
                and (not launch.get("continuous") or phase == EVAL)
                and isinstance(arguments, dict)
                and all(isinstance(k, str) and isinstance(v, (bool, int, float, str))
                        for k, v in arguments.items())
            ):
                return f"bad start command (launch={launch!r})"
        ignore_gripper = cmd.get("ignore_policy_gripper")
        if ignore_gripper is not None and not (
            phase == EVAL and isinstance(ignore_gripper, bool)
        ):
            return f"bad start command (ignore_policy_gripper={ignore_gripper!r})"
        on_success = cmd.get("on_success")
        if on_success is not None:
            if not isinstance(on_success, dict) or on_success.get("cmd") != "start":
                return "bad start command (on_success must be one start command)"
            if on_success.get("on_success") is not None:
                return "bad start command (on_success cannot be nested)"
            error = SessionDaemon._validate_start(on_success)
            if error is not None:
                return f"bad start command (invalid on_success: {error})"
        return None

    def _handle_start(self, cmd: dict, probe: _PolicyProbe | None = None) -> None:
        """Start a run. ``probe`` is the finished policy-server handshake when
        this is the second pass of an eval start (see :class:`_PolicyProbe`)."""
        error = self._validate_start(cmd)
        if error is not None:
            self.state.message = error
            return
        if self.run is not None:
            self.state.message = (
                "a run is already active — stop it first (or switch, which does both)"
            )
            return
        phase, task = cmd.get("phase"), cmd.get("task")
        skill_name = cmd.get("skill")
        port = cmd.get("port")
        host = cmd.get("host")
        policy = cmd.get("policy")
        control_enabled = cmd.get("control_enabled")
        busy = self._arms_still_in_control()
        if busy:
            # The arms exit control on their own within seconds of a run ending;
            # queue the start instead of bouncing "retry shortly" at the operator.
            self._set_pending(cmd, deadline=time.monotonic() + _PENDING_WINDDOWN_S)
            self.state.message = (
                f"arm(s) still winding down a control session: {sorted(busy)} — "
                f"start queued (fires when idle, waits ≤{_PENDING_WINDDOWN_S:.0f}s)"
            )
            return
        if self.state.arms_down:
            # Every recording observes every rig arm's task-level proprio, so a
            # missing arm would stall the consumer at attach. Skill drive sides
            # are narrowed separately below, after composition.
            names = ", ".join(self.state.arms_down)
            booting_only = all(
                not unit.announced_down
                for unit in self.arms
                if unit.node.name in self.state.arms_down
            )
            if booting_only:
                self.state.message = (
                    f"arm(s) still starting: {names} — retry in a few seconds."
                )
            else:
                self.state.message = (
                    f"arm(s) down: {names} — reconnecting automatically; retry "
                    "when the arm is back."
                )
            return
        extra = []
        # "auto" is not a profile: the task's policy config says where the
        # server is, and the server's handshake says which profile serves it.
        auto_policy = phase == EVAL and policy == AUTO_POLICY
        if phase == EVAL and cmd.get("launch") is not None and policy in (None, "stream"):
            # Code as policy with a skill chosen: the skill server runs it. The
            # same stream gates apply; only who opens the connection differs.
            policy = SKILLS_PROFILE
        if policy is not None and not auto_policy:
            # The group selection first: policy.host/port refine the chosen type.
            extra.append(f"policy={policy}")
        if host is not None:
            extra.append(f"policy.host={host}")
        if port is not None:
            extra.append(f"policy.port={port}")
        if control_enabled is not None:
            extra.extend(
                f"arms.{side}.control_enabled={'true' if enabled else 'false'}"
                for side, enabled in control_enabled.items()
            )
        if phase == SKILL:
            extra.append(f"skill.name={skill_name}")
        if phase == EVAL and cmd.get("ignore_policy_gripper"):
            extra.append("task.eval.ignore_policy_gripper=true")
        dry_run_note = None
        try:
            overrides = run_overrides(self.overrides, task, phase, extra)
            run_config = compose_config(overrides)
            if phase == EVAL:
                if probe is None and (
                    auto_policy
                    or getattr(run_config.policy, "kind", None) in ("remote", "skills")
                ):
                    # First pass: hand the handshake to a worker and return to the
                    # loop. _tend_pending calls back with the answer, re-passing
                    # every gate above (things may have changed meanwhile).
                    probe = _PolicyProbe(run_config, auto=auto_policy, launch=cmd.get("launch"))
                    self._set_pending(cmd, deadline=None)
                    self.pending.probe = probe
                    self.state.message = (
                        f"checking the policy server at {probe.endpoint}…"
                    )
                    log.info("eval start: probing policy server %s", probe.endpoint)
                    return
                advertised_kind, advertised_name = (
                    probe.take() if probe is not None
                    else advertised_policy_profile(run_config)
                )
                if probe is not None and probe.auto:
                    from .policy import validate_rtc_server_metadata

                    # Launch exactly as if the operator had picked this profile.
                    extra = [f"policy={probe.profile}", *extra]
                    overrides = run_overrides(self.overrides, task, phase, extra)
                    run_config = compose_config(overrides)
                    validate_rtc_server_metadata(run_config.policy, probe.metadata)
                    advertised_name = _policy_recording_name(
                        probe.metadata,
                        str(getattr(run_config.policy, "name", None) or probe.profile),
                    )
                    log.info(
                        "eval policy=auto picked profile %s for %s",
                        probe.profile, probe.endpoint,
                    )
                if (
                    advertised_kind is not None
                    and advertised_kind != run_config.policy.control.kind
                ):
                    previous_kind = run_config.policy.control.kind
                    control_override = (
                        f"control@policy.control={advertised_kind}"
                    )
                    overrides = run_overrides(
                        self.overrides, task, phase, [*extra, control_override]
                    )
                    run_config = compose_config(overrides)
                    log.info(
                        "eval policy metadata selected %s control "
                        "(replacing configured %s)",
                        advertised_kind,
                        previous_kind,
                    )
                if advertised_kind is not None:
                    run_config.policy.require_server_contract = True
                if run_config.policy.kind == "skills":
                    advertised_name = _apply_skill(run_config, probe, task)
                elif (cmd.get("launch") or {}).get("continuous"):
                    raise ValueError("a continuous rollout requires a compatible skill server")
                # Evaluation recordings are policy artifacts, not just task
                # artifacts. Keeping each selected policy in its own dataset
                # prevents incompatible action spaces (for example qpos and
                # delta_qpos) from ever competing for the same LeRobot schema.
                run_config.policy.name = advertised_name
                run_config.task.eval.repo_id = policy_eval_repo_id(
                    task_name=task,
                    collection_repo_id=run_config.task.collection.repo_id,
                    policy_name=advertised_name,
                )
                log.info(
                    "eval recording selected %s for policy %s",
                    run_config.task.eval.repo_id,
                    advertised_name,
                )
            if phase == EVAL:
                blockers = {}
                for side, arm in run_config.arms.items():
                    if not arm.control_enabled:
                        continue
                    reason = follower_control_blocker(self._arm_status(side))
                    if reason is not None:
                        blockers[side] = reason
                if blockers:
                    # One unsafe follower makes the entire rollout observation-only;
                    # never partially execute a bimanual policy.  This config belongs
                    # only to the consumer being built below.  Persistent hardware
                    # keeps publishing telemetry from the session's original config.
                    for arm in run_config.arms.values():
                        arm.control_enabled = False
                    detail = ", ".join(
                        f"{side}: {reason}" for side, reason in sorted(blockers.items())
                    )
                    dry_run_note = (
                        f"Eval dry run — follower control inhibited ({detail}). "
                        "Policy requests and prediction visualization remain active; "
                        "no arm will receive setpoints."
                    )
                    log.warning("%s", dry_run_note)
            if phase == EVAL and run_config.policy.kind in ("stream", "skills"):
                # Task composition may select the program. The host rig owns these settings.
                run_config.runtime.sim = self.config.runtime.sim
                run_config.depth = self.config.depth
                run_config.policy.stream = self.config.policy.stream
            coeffs = active_coeffs(run_config)
            # For a skill run this also loads the skill file, so a missing/corrupt
            # skill surfaces here as a refused start, not a crashed run.
            # Freeze the recording views after the handshake, at actual start.
            # Keep the full rig for geometry, policy validation and supervision.
            unavailable = {
                unit.node.cam_name for unit in self.cameras
                if unit.node.name in self.state.cameras_down
                or not unit.proc.is_alive() or not self._camera_producing(unit)
            }
            consumer = build_consumer(
                run_config, self.run_id, task_name=task, unavailable_cameras=unavailable,
            )
            # The streams this policy asked for; a request the rig cannot serve
            # refuses the start here, before any arm is touched.
            stream_nodes = build_policy_stream_nodes(run_config, self.run_id)
            depth_rates = self._depth_for_run(run_config, phase)
        except Exception as exc:  # noqa: BLE001 - bad task/config must not kill the session
            log.exception("start %s task=%s failed to compose", phase, task)
            self.state.message = f"start failed: {exc}"
            return
        # Fail fast on unreachable external dependencies (FACTR leaders, remote
        # policy server) BEFORE any arm is told to enter control: a refusal here
        # leaves the arms IDLE and the session instantly ready for the next try.
        refusal = preflight_run(run_config, phase)
        if refusal is None and phase in (COLLECTION, HOME_POSE):
            # Teleop needs live leader data, judged on the SAME factr/<side>
            # streams the run will read (not a separate HTTP probe that can
            # disagree with them). Stale = server down OR serving without its
            # ROS producer — either way the leaders aren't feeding teleop.
            stale = self._factr_stale_sides()
            if stale:
                refusal = (
                    f"start refused — FACTR leader stream(s) not fresh: "
                    f"{', '.join(stale)}. Start/check the FACTR server(s) "
                    "(and their leader publishers), then retry."
                )
                if self.factr_servers is not None and self.factr_servers.state == "off":
                    refusal += (
                        " The servers are not launched — use ▶ Launch leaders "
                        "in the dashboard's Teleop leaders panel."
                    )
            else:
                # Fresh streams only prove the producer is publishing — not that
                # the leaders are energized. Grav comp OFF (or ramping) means the
                # leaders are limp/sagging; a recording started against them would
                # drag the followers. Require every server to report the leader
                # actually holding full grav comp before allowing leader control.
                limp = self._factr_grav_comp_disabled_sides()
                if limp:
                    refusal = (
                        "start refused — grav comp not enabled on FACTR "
                        f"leader(s): {', '.join(limp)}. Enable grav comp (the "
                        "dashboard's Teleop leaders panel) and wait for the "
                        "leader(s) to energize, then retry."
                    )
        if refusal is not None:
            log.error("start %s task=%s refused by preflight: %s", phase, task, refusal)
            self.state.message = refusal
            return
        command_sides = [
            s for s, arm in run_config.arms.items()
            if arm.control_enabled and s in self.session_qs
        ]
        # A consumer that declares which sides it will feed (a skill drives only
        # the taught sides) narrows the EnterControl fan-out: an arm handed a
        # control session nobody feeds would just time out waiting for setpoints.
        drive_sides = getattr(consumer, "drive_sides", None)
        if drive_sides is not None:
            command_sides = [s for s in command_sides if s in drive_sides]
            if not command_sides:
                self.state.message = (
                    f"skill {skill_name!r} has no driveable side on this rig — it "
                    "needs a control-enabled arm (qpos control) matching the "
                    "skill's taught side(s)"
                )
                return
        down_commanded = sorted(self._down_sides() & set(command_sides))
        if down_commanded:
            self.state.message = (
                f"arm(s) down: {', '.join(down_commanded)} — reconnecting "
                "automatically; retry when the arm is back."
            )
            return
        # From here the run starts. The rig's depth becomes what the run needs:
        # the producers it reads are kept or started (at its rate), the others
        # stop for as long as it runs.
        self._run_depth = tuple(
            camera for camera in (run_config.policy.depth or {}) if phase == EVAL)
        self._set_depth(depth_rates)
        for side in command_sides:
            self.session_qs[side].put(
                EnterControl(
                    coeffs=coeffs,
                    control=run_config.policy.control,
                    phase=phase,
                )
            )
        stop_event = self.ctx.Event()
        control_released_event = self.ctx.Event()
        consumer.bind_control_released_event(control_released_event)
        eval_result = None
        if phase == EVAL:
            eval_result = self.ctx.Value("b", -1)
            consumer.bind_eval_result(eval_result)
        stream_units = [self._make_policy_stream_unit(node) for node in stream_nodes]
        proc = self.ctx.Process(target=run_node, args=(consumer, stop_event), name=consumer.name)
        _start(proc)
        self.run = _ActiveRun(
            phase=phase, task=task, proc=proc,
            stop_event=stop_event, command_sides=command_sides,
            start_cmd={**cmd, "cmd": "start"},
            eval_result=eval_result,
            control_released_event=control_released_event,
            streams=stream_units,
        )
        self.state.policy_streams = [
            *(depth_stream_name(camera) for camera in self._run_depth),
            *(unit.node.stream_name for unit in stream_units),
        ]
        self.state.policy_streams_down = []
        self.state.state = phase
        self.state.task = task
        self.state.phase = phase
        self.state.run_seq += 1
        self.state.run_started_ts = time.time()
        self.state.eval_success = None
        self.state.eval_saved_episode = None
        self.state.eval_next = False
        self.state.message = dry_run_note
        self._clear_pending()  # discard the pending command that just fired
        on_success = cmd.get("on_success")
        if on_success is not None:
            self._set_pending(
                on_success,
                deadline=None,
                after_success_run_seq=self.state.run_seq,
            )
        log.info("run %d: %s task=%s%s (consumer pid %s; commanding %s)",
                 self.state.run_seq, phase, task,
                 f" skill={skill_name}" if skill_name else "",
                 proc.pid, command_sides)
        if stream_units:
            log.info("run %d: policy streams %s",
                     self.state.run_seq, self.state.policy_streams)

    # -- streams a policy asked for ----------------------------------------------

    def _make_policy_stream_unit(self, node) -> _PolicyStreamUnit:
        # A previous producer killed mid-life would leave its segment behind and
        # make this one's create fail.
        self._sweep_node_streams(node)
        stop_event = self.ctx.Event()
        proc = self.ctx.Process(target=run_node, args=(node, stop_event), name=node.name)
        _start(proc)
        return _PolicyStreamUnit(node=node, proc=proc, stop_event=stop_event)

    def _stop_policy_streams(self, run: _ActiveRun) -> None:
        """End the run's requested streams: they exist only while it does."""
        if not run.streams:
            self.state.policy_streams = []
            self.state.policy_streams_down = []
            return
        for unit in run.streams:
            unit.stop_event.set()
        _escalate([unit.proc for unit in run.streams], cooperative_s=_HARDWARE_GRACE_S)
        for unit in run.streams:
            self._sweep_node_streams(unit.node)
        log.info("stopped %d policy stream(s)", len(run.streams))
        run.streams = []
        self.state.policy_streams = []
        self.state.policy_streams_down = []

    # -- the rig's depth -------------------------------------------------------

    def _depth_for_run(self, run_config: Config, phase: str) -> dict[str, float]:
        """``camera -> Hz`` of the depth a run keeps; raises if it reads depth the rig
        cannot make now."""
        rates = run_depth_rates(run_config)
        reads = (run_config.policy.depth or {}) if phase == EVAL else {}
        for camera in reads:
            if camera not in getattr(self, "depth_nodes", {}):
                why = getattr(self, "depth_problems", {}).get(camera, "no producer")
                raise ValueError(f"the policy reads {camera}/depth, which this rig "
                                 f"cannot make now: {why}")
        return rates

    def _set_depth(self, rates: dict[str, float]) -> None:
        """Run exactly the rig depth producers in ``rates`` (camera -> Hz).

        One that is running and still wanted is kept, its rate changed in place;
        the others stop and the missing ones start.
        """
        running = getattr(self, "depth", None)
        if running is None:
            return
        nodes = getattr(self, "depth_nodes", {})
        stopping = [running.pop(camera) for camera in list(running) if camera not in rates]
        if stopping:
            for unit in stopping:
                unit.stop_event.set()
            _escalate([unit.proc for unit in stopping], cooperative_s=_HARDWARE_GRACE_S)
            for unit in stopping:
                self._sweep_node_streams(unit.node)
            log.info("depth stopped: %s", [unit.node.stream_name for unit in stopping])
        started = []
        for camera, rate in rates.items():
            node = nodes.get(camera)
            if node is None:
                continue
            if node.live_rate is None:
                node.live_rate = self.ctx.Value("d", float(rate))
            elif node.live_rate.value != float(rate):
                log.info("depth %s: %.1f Hz -> %.1f Hz", node.stream_name,
                         node.live_rate.value, float(rate))
                node.live_rate.value = float(rate)
            if camera not in running:
                running[camera] = self._make_policy_stream_unit(node)
                started.append(f"{node.stream_name} at {float(rate):.1f} Hz")
        if started:
            log.info("depth started: %s", started)
        self.state.depth_streams = [unit.node.stream_name for unit in running.values()]

    def _tend_depth(self) -> bool:
        """Respawn (paced) a rig depth producer that died; say so once per outage.

        A run that reads it lists it under ``policy_streams_down`` until it is back.
        """
        changed = False
        for camera, unit in list(getattr(self, "depth", {}).items()):
            name = unit.node.stream_name
            if unit.proc.is_alive():
                if name in self.state.policy_streams_down and \
                        time.monotonic() - unit.spawned_at > _CAMERA_RESPAWN_S:
                    self.state.policy_streams_down = [
                        down for down in self.state.policy_streams_down if down != name]
                    changed = True
                continue
            if not unit.announced_down:
                unit.announced_down = True
                log.warning("%s is down (exit code %s); respawning it every %.0fs",
                            unit.node.name, unit.proc.exitcode, _CAMERA_RESPAWN_S)
                if self.run is not None and camera in self._run_depth \
                        and name not in self.state.policy_streams_down:
                    self.state.policy_streams_down = [*self.state.policy_streams_down, name]
                    self.state.message = (f"depth stream {name} stopped (exit code "
                                          f"{unit.proc.exitcode}); respawning it")
                    changed = True
            if time.monotonic() - unit.spawned_at < _CAMERA_RESPAWN_S:
                continue
            fresh = self._make_policy_stream_unit(unit.node)
            # A producer that dies right after each start is announced only once.
            fresh.announced_down = time.monotonic() - unit.spawned_at < 3 * _CAMERA_RESPAWN_S
            self.depth[camera] = fresh
        return changed

    def _tend_policy_streams(self) -> bool:
        """Report a requested stream whose producer died; the run goes on."""
        run = self.run
        if run is None:
            return False
        changed = False
        for unit in run.streams:
            if unit.announced_down or unit.proc.is_alive():
                continue
            unit.announced_down = True
            name = unit.node.stream_name
            self.state.policy_streams_down = [*self.state.policy_streams_down, name]
            self.state.message = (
                f"policy stream {name} stopped (exit code {unit.proc.exitcode}); "
                "the policy will see it go stale"
            )
            log.error("%s", self.state.message)
            changed = True
        return changed

    def _handle_eval_success(self, cmd: dict) -> None:
        """Set the outcome that the active eval commits with its DFC sidecar.

        Between episodes, the outcome relabels the episode the last eval saved,
        provided ``run_seq`` (when given) still names that eval.
        """
        run = self.run
        success = cmd.get("success")
        if not isinstance(success, bool):
            self.state.message = f"bad eval outcome {success!r}"
            return
        run_seq = cmd.get("run_seq")
        if run_seq is not None and run_seq != self.state.run_seq:
            self.state.message = "that eval has ended — no outcome was recorded"
            return
        if run is None and self.state.eval_saved_episode is not None:
            self._relabel_saved_eval_episode(success)
            return
        if run is None or run.phase != EVAL or run.eval_result is None:
            self.state.message = "no eval is active — no outcome was recorded"
            return
        run.eval_result.value = 1 if success else 0
        self.state.eval_success = success
        self.state.message = (
            "eval marked success" if success else "eval marked failure"
        )

    def _relabel_saved_eval_episode(self, success: bool) -> None:
        """Write ``metrics.success`` onto the episode the last eval saved."""
        from .collection.dataset_metadata import set_episode_metric

        saved = self.state.eval_saved_episode or {}
        try:
            set_episode_metric(
                saved["dataset_dir"],
                int(saved["episode_index"]),
                "success",
                success,
                expected_recorded_at=saved.get("recorded_at"),
                source="operator",
            )
        except Exception as exc:  # noqa: BLE001 - a stale/removed episode is operator feedback
            log.warning("could not relabel the saved eval episode: %s", exc)
            self.state.message = f"could not relabel the saved eval episode: {exc}"
            return
        self.state.eval_success = success
        self.state.message = (
            f"saved eval episode {saved['episode_index']} marked "
            f"{'success' if success else 'failure'}"
        )
        log.info("%s", self.state.message)

    def _handle_next_episode(self, cmd: dict) -> None:
        """Start the next eval episode with the same settings.

        While an eval runs, it is stopped and saved first (``restart``); between
        episodes, the last finished eval's start command is replayed.
        """
        run_seq = cmd.get("run_seq")
        if run_seq is not None and run_seq != self.state.run_seq:
            self.state.message = "that eval has ended — next episode not started"
            return
        if self.pending is not None:
            self.state.message = "the next episode is already queued"
            return
        if self.run is not None:
            if self.run.phase != EVAL:
                self.state.message = "next episode is only for eval runs"
                return
            self._handle_restart()
            return
        start = getattr(self, "_last_eval_start", None)
        if not self.state.eval_next or not start:
            self.state.message = "no finished eval to continue"
            return
        self._handle_start(dict(start))

    def _handle_switch(self, cmd: dict) -> None:
        """Atomic mode switch: stop the active run (if any), then start ``cmd``.

        One command replaces the stop → poll → retry-start dance: the start is
        queued (:class:`_PendingStart`) and fires from :meth:`_tend_pending` the
        moment the session is idle, re-passing every normal start gate. A second
        ``switch`` replaces the queued one; ``stop`` cancels it. No new state
        value: the observable sequence stays e.g. ``collection → saving →
        viewing → eval``, with ``state.pending`` carrying the "switching…" hint.
        """
        error = self._validate_start(cmd)
        if error is not None:
            self.state.message = error
            return
        if self.run is None and not self._arms_still_in_control():
            self._handle_start(cmd)  # already idle: a switch is just a start
            return
        phase = cmd.get("phase")
        if self.run is not None:
            log.info("switch to %s requested: stopping the active %s run",
                     phase, self.run.phase)
            self._handle_stop()  # before _set_pending: stop cancels any older pending
            self._set_pending(cmd, deadline=None)  # countdown arms once reaped
            self.state.message = (
                f"switching to {phase} — stopping the current run "
                "(the episode saves first)…"
            )
        else:  # no run, but arms still winding down out of the previous session
            self._set_pending(cmd, deadline=time.monotonic() + _PENDING_WINDDOWN_S)
            self.state.message = (
                f"switching to {phase} — waiting for the arm(s) to go idle…"
            )

    def _set_pending(
        self,
        cmd: dict,
        deadline: float | None,
        after_success_run_seq: int | None = None,
    ) -> None:
        self.pending = _PendingStart(
            cmd=dict(cmd),
            deadline=deadline,
            after_success_run_seq=after_success_run_seq,
        )
        self.state.pending = {
            "phase": cmd.get("phase"),
            "task": cmd.get("task"),
            "skill": cmd.get("skill"),
        }
        if after_success_run_seq is not None:
            self.state.pending["after_success_run_seq"] = after_success_run_seq

    def _clear_pending(self) -> None:
        self.pending = None
        self.state.pending = None

    def _tend_pending(self) -> bool:
        """Fire the queued start once the session is idle; abandon it if stale.

        While a run is still stopping/saving nothing counts down (a save may
        legitimately take minutes); once the consumer is reaped the wind-down
        deadline arms, covering the seconds the arms take to exit control.
        Returns True when the pending start fired or was abandoned.
        """
        p = self.pending
        if p is None or self.run is not None:
            return False
        if p.probe is not None and not p.probe.done.is_set():
            return False  # the policy server has not answered yet
        now = time.monotonic()
        if p.deadline is None:
            p.deadline = now + _PENDING_WINDDOWN_S
        if self._arms_still_in_control():
            if now < p.deadline:
                return False
            self._clear_pending()
            self.state.message = (
                f"queued {p.cmd.get('phase')} start abandoned — arm(s) still in "
                f"a control session after {_PENDING_WINDDOWN_S:.0f}s"
            )
            log.error("%s", self.state.message)
            return True
        self._clear_pending()
        log.info("session idle — firing the queued %s start", p.cmd.get("phase"))
        if p.probe is not None:
            self._handle_start(p.cmd, probe=p.probe)  # second pass: the answer is in
        else:
            self._handle_start(p.cmd)
        return True

    def _handle_cancel_eval(self, cmd: dict) -> None:
        """Reserve the skip before Stop can cause the skill server to publish its report."""
        if (self.run is None or self.run.phase != EVAL or self.run.stopping
                or self.state.state != EVAL or cmd.get("run_id") != self.run_id
                or cmd.get("run_seq") != self.state.run_seq):
            self.state.message = "That episode is no longer active. Nothing was cancelled."
            return
        try:
            skip_review(self.config.runtime.runtime_dir, cmd.get("launch_id"))
        except (OSError, ValueError):
            log.exception("Could not exclude the active episode from review")
            self.state.message = "Cancel failed. Review exclusion was unavailable. Use Stop to end the episode."
            return
        self._handle_stop()
        self.state.message = "Episode cancelled. Saving the recording and skipping review."

    def _handle_stop(self) -> None:
        if self._home is not None:
            try:
                self._home.send("stop")
            except OSError:
                pass  # _tend_home will collect the result or report the disconnect.
            self.state.message = "Stopping home move"
            return
        if self._force_zero is not None:
            self._force_zero.cancel()
            self.state.message = "Stopping force zeroing"
            return
        cancelled = self.pending is not None
        if cancelled:
            log.info("queued %s start cancelled", self.pending.cmd.get("phase"))
            self._clear_pending()
        if self.run is None:
            self.state.message = (
                "queued start cancelled" if cancelled else "no active run to stop"
            )
            return
        if not self.run.stopping:
            self.run.stopping = True
            self.run.stop_event.set()
            self.state.state = SAVING
            log.info("stop requested: %s run winding down (episode saving)…", self.run.phase)

    def _handle_restart(self) -> None:
        """Stop/save the active run, then replay its exact validated start."""
        if self.run is None:
            self.state.message = "no active run to reset"
            return
        phase = self.run.phase
        restart = dict(self.run.start_cmd)
        if not restart:
            # Compatibility for an in-memory run created before ``start_cmd``
            # existed; production starts always retain the complete payload.
            restart = {
                "cmd": "start",
                "phase": self.run.phase,
                "task": self.run.task,
            }
        self._handle_switch(restart)
        if self.pending is not None:
            self.state.message = (
                f"resetting {phase} — stopping/saving the current run, then "
                "starting it again…"
            )
            log.info("reset requested: %s run will restart after cleanup", phase)

    def _handle_reconnect_arm(self, cmd: dict) -> None:
        """Replace an arm node NOW (fresh process → fresh RDK connection, IDLE).

        The operator's escape hatch for a wedged-alive arm (which the watchdog
        deliberately never auto-kills) — and an immediate retry for a dead one,
        bypassing the respawn pacing. Refused mid-run / mid-control: killing a
        controlling arm's node would drop the robot mid-motion.
        """
        side = cmd.get("side")
        unit = next((u for u in self.arms if u.side == side), None)
        if unit is None:
            self.state.message = f"unknown arm side {side!r}"
            return
        if self.run is not None or self.pending is not None:
            self.state.message = "cannot reconnect an arm during a run — stop it first"
            return
        if side in self._arms_still_in_control():
            self.state.message = (
                f"arm {side} is still winding down a control session — retry shortly"
            )
            return
        if unit.proc.is_alive():
            log.warning("reconnect_arm %s: replacing the live node "
                        "(fresh RDK connection)", side)
            unit.stop_event.set()
            _escalate([unit.proc], cooperative_s=_ARM_KILL_GRACE_S)
        else:
            unit.proc.join()
        self._sweep_node_streams(unit.node)
        self._drain_session_q(unit.side)
        fresh_unit = self._make_arm_unit(unit.node)
        unit.proc, unit.stop_event = fresh_unit.proc, fresh_unit.stop_event
        unit.spawned_at = fresh_unit.spawned_at
        unit.reaped = False
        self.state.message = (
            f"arm {side}: reconnecting (fresh RDK connection; back to IDLE telemetry)…"
        )
        log.info("reconnect_arm %s: node respawned (IDLE, read-only)", side)

    def _force_zero_blocker(self, cmd: dict) -> str | None:
        if cmd.get("unloaded") is not True:
            return "Confirm both tools are empty and free of contact"
        if self.run is not None or self.pending is not None or self.state.state != VIEWING:
            return "Force zeroing requires an idle session with no queued run"
        if self.state.sim or set(self.config.arms) != set(FORCE_ZERO_SIDES):
            return "Force zeroing requires two real arms"
        if self.state.arms_down:
            return "Wait for both arms to reconnect"
        for side in FORCE_ZERO_SIDES:
            arm = self.config.arms[side]
            if (not arm.control_enabled or side not in self.session_qs or not arm.tool_name
                    or all(stream.dummy for stream in arm.streams.values())):
                return f"Check the {side} arm, control and tool configuration"
            status = self._arm_status(side, max_age_s=0.5)
            reason = follower_control_blocker(status)
            if reason:
                return f"{side.title()} arm — {reason}"
            if len(status) < 3 or status[2] != 0:
                return f"Wait for the {side} arm to return to idle"
        return None

    def _handle_force_zero(self, cmd: dict) -> None:
        reason = self._force_zero_blocker(cmd)
        if reason is None:
            try:
                self._force_zero = ForceZero(self.session_qs)
            except (OSError, ValueError) as exc:
                reason = f"Could not reach both arms — {exc}"
        if reason:
            self.state.force_zero = {"status": "failed", "message": reason}
        else:
            self.state.state = ZEROING_FORCE
            self.state.force_zero = {
                "status": "running", "message": "Keep both arms still and free of contact",
            }
        self.state.message = self.state.force_zero["message"]
        log.info("Force zero request — %s", self.state.message)

    def _tend_force_zero(self) -> bool:
        if self._force_zero is None:
            return False
        if self.state.arms_down:
            self._force_zero.cancel()
        result = self._force_zero.poll()
        if result is None:
            return False
        self._force_zero = None
        self.state.state = VIEWING
        self.state.force_zero = result
        self.state.message = result["message"]
        log.info("Force zero %s — %s", result["status"], result["message"])
        return True

    def _handle_gripper(self, cmd: dict) -> None:
        """Queue one explicit gripper action for an idle follower arm."""
        side, action = cmd.get("side"), cmd.get("action")
        if not isinstance(action, str) or action not in {"close", "open", "home"}:
            self.state.message = f"unknown gripper action {action!r}"
            return
        if not isinstance(side, str):
            self.state.message = f"unknown arm side {side!r}"
            return
        arm = self.config.arms.get(side)
        if arm is None:
            self.state.message = f"unknown arm side {side!r}"
            return
        if not arm.gripper.enabled or not arm.gripper.name:
            self.state.message = f"arm {side} has no configured gripper"
            return
        if self.run is not None or self.pending is not None:
            self.state.message = (
                "cannot command a gripper during a run or queued switch — stop it first"
            )
            return
        if side in self._arms_still_in_control():
            self.state.message = (
                f"arm {side} is still winding down a control session — retry shortly"
            )
            return
        if side in self._down_sides():
            self.state.message = f"arm {side} is down — wait for it to reconnect"
            return
        command_q = self.session_qs.get(side)
        if command_q is None:
            self.state.message = f"arm {side} cannot accept gripper commands"
            return
        command_q.put(GripperCommand(action=action))
        name = str(getattr(arm, "name", "") or side)
        self.state.message = f"{action} gripper requested for {name} ({side})"
        log.info("operator requested gripper %s for %s (%s)", action, name, side)

    def _handle_move_home(self, cmd: dict) -> None:
        """Queue one idle-arm move to ``task``'s home (``task.collection.start_qpos``)."""
        side, task = cmd.get("side"), cmd.get("task")
        if not isinstance(side, str):
            self.state.message = f"unknown arm side {side!r}"
            return
        if not isinstance(task, str) or not task:
            self.state.message = "select a task before moving to its home"
            return
        arm = self.config.arms.get(side)
        if arm is None:
            self.state.message = f"unknown arm side {side!r}"
            return
        if self.run is not None or self.pending is not None:
            self.state.message = (
                "cannot move to a task home during a run or queued switch — stop it first"
            )
            return
        # The other arm is a stationary obstacle for the entire move.
        if busy := self._arms_still_in_control():
            self.state.message = f"arm {busy[0]} is still winding down a control session — retry shortly"
            return
        if down := self._down_sides():
            self.state.message = f"arm {sorted(down)[0]} is down — wait for it to reconnect"
            return
        command_q = self.session_qs.get(side)
        if command_q is None or not arm.control_enabled:
            self.state.message = f"arm {side} cannot accept home commands"
            return
        try:
            run_config = compose_config(run_overrides(
                self.overrides, task, EVAL, ["control@policy.control=qpos"],
            ))
        except Exception as exc:  # noqa: BLE001 - surface config errors to the operator
            self.state.message = f"could not compose task {task!r}: {exc}"
            return
        homes = run_config.task.collection.start_qpos or {}
        if side not in homes:
            self.state.message = (
                f"task {task!r} has no collection.start_qpos.{side}; use Record home pose"
            )
            return
        try:
            q = tuple(float(v) for v in homes[side])
        except (TypeError, ValueError):
            q = ()
        if len(q) != int(arm.dof) or not all(math.isfinite(v) for v in q):
            self.state.message = (
                f"task {task!r} collection.start_qpos.{side} must be {arm.dof} finite joints"
            )
            return
        # Fail fast for the operator. The worker uses fresh measurements and
        # its own controller limits when building the actual plan.
        measured = self._arm_sample(f"{side}/q", max_age_s=MAX_SAMPLE_AGE_S)
        limits = self._arm_sample(joint_limits_stream_name(side), max_age_s=MAX_SAMPLE_AGE_S)
        others = tuple(s for s in self.config.arms if s != side)
        try:
            if measured is None or limits is None:
                raise ValueError("joint positions or limits unavailable")
            from .tools.planning import controller_goal_bounds
            controller_goal_bounds(q, measured, limits)
            if not self.state.workspace_file:
                raise ValueError("the rig has no workspace calibration")
            for other in others:
                peer = self._arm_sample(f"{other}/q", max_age_s=MAX_SAMPLE_AGE_S)
                if peer is None or peer.shape != measured.shape or not np.isfinite(peer).all():
                    raise ValueError(f"{other} arm joint positions unavailable")
            reason = follower_control_blocker(self._arm_status(side, max_age_s=MAX_SAMPLE_AGE_S))
            if reason:
                raise ValueError(reason)
            parent, worker = mp.Pipe()
            if self._sim_home is not None:
                self._sim_home.set()
            command_q.put(HomeCommand(
                q=q, task=task, workspace_file=self.state.workspace_file, other_sides=others,
                control=run_config.arms[side].control, coeffs=run_config.task.eval.coeffs,
                channel=worker, issued=time.monotonic(),
            ))
        except (OSError, ValueError) as exc:
            if self._sim_home is not None:
                self._sim_home.clear()
            self.state.message = f"{side} home refused — {exc}"
            log.warning("%s", self.state.message)
            return
        # Reserve both arms from queueing through Stop(), including the gap
        # before the worker publishes control_active.
        self._home = parent
        self.state.state = MOVING_HOME
        self.state.message = f"Planning {side} arm motion to the {task} home"
        log.info("%s", self.state.message)

    def _tend_home(self) -> bool:
        if self._home is None:
            return False
        try:
            if not self._home.poll():
                return False
            done, message = self._home.recv()
        except (OSError, EOFError):
            done, message = True, "Home move failed — lost connection to the arm"
        if done:
            self._home.close()
            self._home = None
            if self._sim_home is not None:
                self._sim_home.clear()
            self.state.state = VIEWING
        self.state.message = message
        log.info("%s", message)
        return True

    def _handle_respawn_camera(self, cmd: dict) -> None:
        """Replace a camera node NOW (the "I replugged it" button).

        Skips the ``_CAMERA_RESPAWN_S`` pacing of the automatic watchdog.
        Refused during collection/eval/skill recording (avoid detaching active readers);
        home-pose control alone does not block this.
        """
        name = cmd.get("name")
        unit = next((u for u in self.cameras if u.node.name == name), None)
        if unit is None:
            self.state.message = f"unknown camera {name!r}"
            return
        if self.run is not None and self.run.phase != HOME_POSE:
            self.state.message = (
                "cannot respawn a camera during a recording/eval run — stop it first"
            )
            return
        if unit.proc.is_alive():
            unit.stop_event.set()
            _escalate([unit.proc], cooperative_s=_CAMERA_KILL_GRACE_S)
        else:
            unit.proc.join()
        self._sweep_node_streams(unit.node)
        fresh_unit = self._make_camera_unit(unit.node)
        unit.proc, unit.stop_event = fresh_unit.proc, fresh_unit.stop_event
        unit.spawned_at = fresh_unit.spawned_at
        unit.stalled_since = None
        self.state.message = f"camera {name}: respawning now…"
        log.info("respawn_camera %s: node respawned", name)

    def _handle_stop_factr(self) -> None:
        """Stop the FACTR-Server processes (SIGINT: the leaders de-energize).

        Refused during leader control — teleop is being fed by these very leaders, so
        stopping them would freeze the followers on their last target while the
        recording keeps rolling. Eval/skill only record the leader streams for
        diagnostics, so they tolerate those streams becoming stale.
        """
        if self.factr_servers is None:
            self.state.message = "FACTR launch is not managed by this session"
            return
        if self.run is not None and self.run.phase in (COLLECTION, HOME_POSE):
            self.state.message = (
                "cannot stop the FACTR servers during leader control — teleop "
                "is fed by the leaders; stop the run first"
            )
            return
        ok, detail = self.factr_servers.request_stop()
        self.state.message = detail
        self.state.factr_servers = self.factr_servers.status()

    def _handle_restart_factr(self) -> None:
        """Gracefully replace the managed leader processes and nothing else."""
        if self.factr_servers is None:
            self.state.message = "FACTR launch is not managed by this session"
            return
        if self.run is not None or self.pending is not None:
            self.state.message = (
                "cannot restart the FACTR servers during a run because the old "
                "leaders must de-energize before replacements start"
            )
            return
        _ok, detail = self.factr_servers.request_restart()
        self.state.message = detail
        self.state.factr_servers = self.factr_servers.status()

    @staticmethod
    def _post_factr_control(srv, route: str, payload: dict | None = None) -> None:
        """POST one FACTR control route and fully drain/close the response."""
        import http.client

        conn = http.client.HTTPConnection(
            srv.host, srv.port, timeout=srv.request_timeout_s
        )
        try:
            if payload is None:
                conn.request("POST", route)
            else:
                body = json.dumps(payload, separators=(",", ":"))
                conn.request(
                    "POST",
                    route,
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
            resp = conn.getresponse()
            resp.read()
            if resp.status != 200:
                raise http.client.HTTPException(f"HTTP {resp.status}")
        finally:
            conn.close()

    def _handle_leaders(
        self, enable: bool, task: str | None = None
    ) -> None:
        """Enable every task torque term, or safely disable every torque target.

        Enabling is deliberately task-aware: null-space regulation receives the
        selected task's canonical follower home pose before any leader's master
        torque gate is raised. Every side must be prepared successfully before
        master enable begins; a partial failure sends all sides back through the
        ordinary master ramp-down route.
        """
        import http.client

        if not enable:
            self._handle_leader_torque(enable=False)
            master_message = self.state.message
            if self.config.runtime.sim:
                return
            servers = self._factr_control_servers(None, "leaders disable")
            if not servers:
                return
            cleared, failures = self._disable_factr_term_targets(servers)
            if failures:
                self.state.message = (
                    f"{master_message}; force-feedback/null-space disable: "
                    f"{', '.join(cleared) or 'none'} ok; "
                    f"{'; '.join(failures)}"
                )
            else:
                self.state.message = (
                    f"{master_message}; force feedback and null space disabled "
                    f"— leader(s) {', '.join(cleared)}"
                )
            return
        if not isinstance(task, str) or re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*", task
        ) is None:
            self.state.message = f"leaders enable: invalid task {task!r}"
            return
        if self.run is not None or self.pending is not None:
            self.state.message = (
                "cannot change task leader null-space torque during a run or "
                "queued transition — stop it first"
            )
            return
        if self.config.runtime.sim:
            self.state.message = (
                f"leaders enable for task {task}: sim runtime — no FACTR servers "
                "to signal"
            )
            log.info("leaders enable requested for task %s in sim — no-op", task)
            return
        servers = self._factr_control_servers(None, "leaders enable")
        if not servers:
            return

        try:
            overrides = run_overrides(self.overrides, task, COLLECTION)
            task_config = compose_config(overrides)
            configured_targets = task_config.task.collection.start_qpos
        except Exception as exc:  # noqa: BLE001 - reject bad task without daemon exit
            log.exception("leaders enable task=%s failed to compose", task)
            self.state.message = f"leaders enable failed for task {task}: {exc}"
            return

        targets: dict[str, list[float]] = {}
        invalid: list[str] = []
        for side, srv in servers.items():
            raw = configured_targets.get(side)
            try:
                target = [float(value) for value in raw]
            except (TypeError, ValueError):
                invalid.append(f"{side} (missing or non-numeric)")
                continue
            try:
                expected = int(srv.dof) - 1
            except (AttributeError, TypeError, ValueError):
                invalid.append(f"{side} (invalid configured leader DoF)")
                continue
            if len(target) != expected or not all(
                math.isfinite(value) for value in target
            ):
                invalid.append(f"{side} (expected {expected} finite joints)")
                continue
            targets[side] = target
        if invalid:
            self.state.message = (
                f"leaders enable refused for task {task}: invalid "
                f"collection.start_qpos for {', '.join(invalid)}"
            )
            return

        failures: list[str] = []
        # Prepare task-specific and feedback targets before requesting any
        # master-gate raise. Every side must reach this point first.
        for side, srv in servers.items():
            steps = (
                (
                    f"/null_space_{side}",
                    {
                        "enabled": True,
                        "target_dfc_rad": targets[side],
                    },
                    "null space",
                ),
                (f"/enable_force_feedback_{side}", None, "force feedback"),
            )
            for route, payload, label in steps:
                try:
                    self._post_factr_control(srv, route, payload)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    failures.append(f"{side} {label}: {exc}")
                    log.error(
                        "leaders enable %s: POST http://%s:%s%s failed: %s",
                        label, srv.host, srv.port, route, exc,
                    )
                    break

        if not failures:
            for side, srv in servers.items():
                route = f"/enable_grav_comp_{side}"
                try:
                    self._post_factr_control(srv, route)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    failures.append(f"{side} master torque: {exc}")
                    log.error(
                        "leaders enable master: POST http://%s:%s%s failed: %s",
                        srv.host, srv.port, route, exc,
                    )

        if failures:
            # Avoid asymmetric physical output. Even sides that enabled cleanly
            # return through FACTR's existing three-second master ramp.
            for side, srv in servers.items():
                try:
                    self._post_factr_control(srv, f"/disable_grav_comp_{side}")
                except (OSError, http.client.HTTPException, ValueError):
                    log.exception(
                        "leaders enable rollback could not disable %s master torque",
                        side,
                    )
            _cleared, cleanup_failures = self._disable_factr_term_targets(servers)
            failures.extend(
                f"rollback {failure}" for failure in cleanup_failures
            )
            self.state.message = (
                f"leaders enable failed for task {task}; all leaders sent to "
                f"ramp-down — {'; '.join(failures)}"
            )
            return

        sides = ", ".join(servers)
        self.state.message = (
            f"leaders enabling for task {task} ({sides}) — null space and force "
            "feedback enabled; gravity/static friction and master torque ramping"
        )
        log.info("leaders enabling for task %s: %s", task, sides)

    def _disable_factr_term_targets(
        self, servers: dict
    ) -> tuple[list[str], list[str]]:
        """Clear feedback/null-space targets after starting the master ramp."""
        import http.client

        cleared: list[str] = []
        failures: list[str] = []
        for side, srv in servers.items():
            side_failed = False
            for route, payload, label in (
                (f"/disable_force_feedback_{side}", None, "force feedback"),
                (f"/null_space_{side}", {"enabled": False}, "null space"),
            ):
                try:
                    self._post_factr_control(srv, route, payload)
                except (OSError, http.client.HTTPException, ValueError) as exc:
                    side_failed = True
                    failures.append(f"{side} {label}: {exc}")
                    log.error(
                        "leaders disable %s: POST http://%s:%s%s failed: %s",
                        label, srv.host, srv.port, route, exc,
                    )
            if not side_failed:
                cleared.append(side)
        return cleared, failures

    def _handle_leader_torque(self, enable: bool, side: str | None = None) -> None:
        """Trigger one or every leader's master torque transition over HTTP.

        The teleops ramp a final gate around every torque component themselves,
        then clear hardware torque enable at zero. The daemon just
        fans a bodyless POST out to every configured server's per-side route
        (``/{enable,disable}_grav_comp_{side}``). Best-effort: a per-server
        failure is logged and folded into the operator message, never raised
        (this runs on the command loop and must not crash it). No-op under
        ``runtime.sim`` — the producer fabricates leader data, there are no
        real servers to signal.
        """
        import http.client

        verb = "enable" if enable else "disable"
        if self.config.runtime.sim:
            self.state.message = f"grav comp {verb}: sim runtime — no FACTR servers to signal"
            log.info("grav comp %s requested but runtime is sim — no-op", verb)
            return
        servers = self._factr_control_servers(side, "leader torque")
        if not servers:
            return
        ok: list[str] = []
        failed: list[str] = []
        for side, srv in servers.items():
            route = f"/{verb}_grav_comp_{side}"
            try:
                conn = http.client.HTTPConnection(srv.host, srv.port, timeout=srv.request_timeout_s)
                try:
                    conn.request("POST", route)
                    resp = conn.getresponse()
                    resp.read()  # drain the body so the socket closes cleanly
                    if resp.status != 200:
                        raise http.client.HTTPException(f"HTTP {resp.status}")
                finally:
                    conn.close()
            except (OSError, http.client.HTTPException) as exc:
                failed.append(side)
                log.error("grav comp %s: POST http://%s:%s%s failed: %s",
                          verb, srv.host, srv.port, route, exc)
                continue
            ok.append(side)
            log.info("grav comp %s: signalled %s leader (%s:%s)",
                     verb, side, srv.host, srv.port)
        # FACTR carries live telemetry on the existing WebSocket stream; nothing
        # extra is fetched here.
        # On disable the master torque gate ramps to 0 and the leader can SAG while
        # still streaming its (sagging) joint positions. A live collection run's
        # consumer would keep feeding that sag to the followers as fresh
        # setpoints → uncommanded real-robot motion. The daemon never commands
        # the arms directly during a run (the consumer does), so its one lever
        # over follower motion is the run itself: stopping it cuts the setpoint
        # stream and each follower deadman-holds its last target, then Stop()s
        # back to IDLE. Collection and home-pose capture track the leader;
        # eval/skill runs don't, so they are left alone. Best-effort — a halt
        # failure must never crash the command loop.
        halted = False
        if (not enable and self.run is not None
                and self.run.phase in (COLLECTION, HOME_POSE) and not self.run.stopping):
            try:
                self._handle_stop()
                halted = True
            except Exception:  # noqa: BLE001 - halt is best-effort on the command loop
                log.exception("grav comp disable: follower halt failed")
        halt_note = " — leader control halted (followers holding)" if halted else ""
        if failed:
            self.state.message = (
                f"grav comp {verb}: {', '.join(ok) or 'none'} ok; "
                f"{', '.join(failed)} unreachable{halt_note}"
            )
        else:
            gerund = "energizing" if enable else "de-energizing"
            self.state.message = (
                f"leader torque {verb}d — leader(s) {gerund} ({', '.join(ok)}){halt_note}"
            )

    def _handle_force_feedback(
        self, enable: bool, side: str | None = None
    ) -> None:
        """Ramp the follower-force term on one or every configured leader.

        The FACTR relay owns the independent gain target and reports it from ``GET
        /status_<side>``. This daemon only fans out bodyless POST triggers so the
        dashboard never needs a second control connection to the hardware.
        """
        import http.client

        verb = "enable" if enable else "disable"
        if self.config.runtime.sim:
            self.state.message = (
                f"force feedback {verb}: sim runtime — no FACTR servers to signal"
            )
            log.info("force feedback %s requested but runtime is sim — no-op", verb)
            return
        servers = self._factr_control_servers(side, "force feedback")
        if not servers:
            return
        ok: list[str] = []
        failed: list[str] = []
        for side, srv in servers.items():
            route = f"/{verb}_force_feedback_{side}"
            try:
                conn = http.client.HTTPConnection(
                    srv.host, srv.port, timeout=srv.request_timeout_s
                )
                try:
                    conn.request("POST", route)
                    resp = conn.getresponse()
                    resp.read()
                    if resp.status != 200:
                        raise http.client.HTTPException(f"HTTP {resp.status}")
                finally:
                    conn.close()
            except (OSError, http.client.HTTPException) as exc:
                failed.append(side)
                log.error(
                    "force feedback %s: POST http://%s:%s%s failed: %s",
                    verb, srv.host, srv.port, route, exc,
                )
                continue
            ok.append(side)
            log.info(
                "force feedback %s: signalled %s leader (%s:%s)",
                verb, side, srv.host, srv.port,
            )
        if failed:
            self.state.message = (
                f"force feedback {verb}: {', '.join(ok) or 'none'} ok; "
                f"{', '.join(failed)} unreachable"
            )
        else:
            self.state.message = (
                f"force feedback {verb}d — leader(s) {', '.join(ok)}"
            )

    def _factr_control_servers(self, side: str | None, label: str) -> dict:
        """Configured FACTR servers narrowed to one requested side."""
        servers = self.config.factr.servers
        if not servers:
            self.state.message = f"{label}: no FACTR servers configured"
            return {}
        if side is None:
            return servers
        if not isinstance(side, str) or side not in servers:
            self.state.message = f"{label}: unknown leader side {side!r}"
            return {}
        return {side: servers[side]}

    def _tend_factr_servers(self) -> bool:
        """One supervisor beat + state sync; alerts on a teleop dying mid-teleop.

        Returns True when ``state.factr_servers`` changed (the caller then
        rewrites the state file — same contract as the other tenders).
        """
        sup = self.factr_servers
        if sup is None:
            return False
        sup.tend()
        status = sup.status()
        prev = self.state.factr_servers
        if status == prev:
            return False
        if (self.run is not None
                and self.run.phase in (COLLECTION, HOME_POSE)
                and not self.run.stopping):
            newly_down = set(status.get("down", ())) - set((prev or {}).get("down", ()))
            teleops = sorted(n for n in newly_down if n.startswith("teleop:"))
            if teleops:
                # The followers hold their last real target on stale streams; the
                # operator decides whether the episode is still worth keeping.
                self.state.message = (
                    f"FACTR {', '.join(teleops)} died during leader control — the "
                    "follower(s) hold their last target; stop the run, then "
                    "relaunch the leaders"
                )
        self.state.factr_servers = status
        return True

    def _arm_fault(self, run: _ActiveRun, run_started_ts: float | None) -> dict | None:
        """Why an arm ended ``run`` by leaving control, as that arm reported it.

        The dropout watchdog names the side when it stops the run. A rollout
        that exits on its own (e.g. it read the arm's faulted status) before the
        watchdog trips is still attributed to a commanded arm that reported a
        robot fault or safety halt of its own. A deadman report never counts
        there: setpoints stop whenever the rollout dies.
        """
        if run_started_ts is None:
            return None
        side = run.fault_side
        report = None
        for candidate in [side] if side is not None else list(run.command_sides):
            found = read_report(
                self.config.runtime.runtime_dir,
                self.run_id,
                arm_fault_report(candidate),
                since_ts=run_started_ts,
            )
            if side is not None:
                report = found
            elif (
                found is not None
                and found.get("reason")
                and found.get("cause") in ("robot", "halt")
            ):
                side, report = candidate, found
                break
        if side is None:
            return None
        reason = None if report is None else report.get("reason")
        return {
            "side": side,
            "label": f"Flexiv {side} arm",
            "reason": str(reason) if reason else None,
        }

    def _reap_consumer(self) -> bool:
        """Harvest a finished consumer: outcome -> state, sweep channels, VIEWING."""
        run = self.run
        if run is None or run.proc.is_alive():
            return False
        run.proc.join()
        ended = None
        if run.phase == EVAL:
            saved = (
                None if self.state.run_started_ts is None else read_report(
                    self.config.runtime.runtime_dir, self.run_id, SAVED_EPISODE,
                    since_ts=self.state.run_started_ts,
                )
            )
            ended = (
                None if self.state.run_started_ts is None else read_report(
                    self.config.runtime.runtime_dir, self.run_id, EVAL_END,
                    since_ts=self.state.run_started_ts,
                )
            )
            self.state.eval_saved_episode = (
                None if saved is None else {**saved, "run_seq": self.state.run_seq}
            )
            self._last_eval_start = dict(run.start_cmd) or {
                "cmd": "start", "phase": EVAL, "task": run.task,
            }
            self.state.eval_next = True
        failure = (ended or {}).get("failure") or None
        skill = (ended or {}).get("skill") or None
        outcome, detail = classify_outcome(
            run.phase, run.proc.exitcode, run.stopping,
            None if failure is None else str(failure),
            skill=None if skill is None else str(skill),
            saved=run.phase == EVAL and self.state.eval_saved_episode is not None,
        )
        reason = (ended or {}).get("unsuccessful_reason")
        if outcome == "finished" and skill and reason:
            outcome = "unsuccessful"
            detail = f"{skill} did not reach its goal — {reason}."
            if self.state.eval_saved_episode is not None:
                detail += " Episode saved."
        fault = self._arm_fault(run, self.state.run_started_ts)
        if fault is not None and fault["reason"]:
            detail = f"{fault['label']} stopped: {fault['reason']}."
            self.state.message = detail
        self.state.last_outcome = {
            "run_seq": self.state.run_seq,  # lets the dashboard alert exactly once
            "phase": run.phase, "task": run.task,
            "outcome": outcome, "exitcode": run.proc.exitcode, "detail": detail,
        }
        if fault is not None:
            # An arm that left control is an expected rollout ending (a limit,
            # reflex or E-stop), surfaced as a notice rather than a crash log.
            self.state.last_outcome["arm_fault"] = fault
        if failure is not None:
            # Why the rollout failed, in its own words (a skill's exception),
            # whatever the outcome: a crash afterwards does not hide it.
            self.state.last_outcome["error"] = str(failure)
            if skill is not None:
                self.state.last_outcome["skill"] = str(skill)
        if outcome == "unsuccessful":
            self.state.last_outcome.update(skill=str(skill), reason=str(reason))
        continuation = self.pending
        if (
            continuation is not None
            and continuation.after_success_run_seq == self.state.run_seq
        ):
            if outcome == "finished":
                log.info(
                    "run %d finished successfully — queued %s continuation retained",
                    self.state.run_seq,
                    continuation.cmd.get("phase"),
                )
            else:
                next_phase = continuation.cmd.get("phase")
                self._clear_pending()
                self.state.message = (
                    f"{run.phase} did not finish successfully — queued "
                    f"{next_phase} start cancelled"
                )
                log.warning("%s", self.state.message)
        # If the consumer died without brain.close() (crash/SIGKILL), its control
        # channel segments + manifests leak — sweep them so the next run's arms
        # can never attach a dead channel.
        swept = cleanup_sub(self.config.runtime.runtime_dir, self.run_id, sub="control")
        if swept:
            log.info("swept %d leaked control channel segment(s)", swept)
        self._stop_policy_streams(run)
        self._run_depth = ()
        self._set_depth(idle_depth_rates(self.config))
        self.state.state = VIEWING
        self.state.task = None
        self.state.phase = None
        self.state.run_started_ts = None
        self.state.eval_success = None
        self.run = None
        log.info("run ended: %s (%s)", outcome, detail)
        return True

    # -- watchdogs ---------------------------------------------------------------

    def _arm_status(self, side: str, *, max_age_s: float | None = None) -> np.ndarray | None:
        """Newest ``<side>/status`` vector, or None (not yet published / torn)."""
        return self._arm_sample(f"{side}/status", max_age_s=max_age_s)

    def _arm_sample(self, name: str, *, max_age_s: float | None = None) -> np.ndarray | None:
        """Read one arm stream without retaining a handle across producer restarts."""
        entry = self._registry.get(name)
        if entry is None:
            return None
        try:
            reader = StreamReader.attach(entry)
            try:
                s = reader.latest()
                if not s.n or (max_age_s is not None and
                               time.monotonic_ns() - s.newest_t_ns > max_age_s * 1e9):
                    return None
                return np.asarray(s.newest)
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - racing a producer teardown
            return None

    def _arms_still_in_control(self) -> list[str]:
        """Sides whose status stream still reports an active control session."""
        busy = []
        for side in self.session_qs:
            vec = self._arm_status(side)
            if vec is not None and len(vec) >= 3 and vec[2] >= 0.5:
                busy.append(side)
        return busy

    def _watch_arm_dropout(self) -> None:
        """Auto-stop the run when a commanded arm falls out of control mid-run.

        The watchdog arms only after EVERY commanded side has reported
        ``control_active=1`` (session startup is not a dropout), and stands down
        while the run is already stopping (arms exiting control is then expected).
        A dropout means the arm hit its deadman / a fault / a safety halt — the
        consumer would otherwise keep recording a frozen arm.
        """
        run = self.run
        if run is None or run.stopping or not run.command_sides:
            return
        if (run.control_released_event is not None
                and run.control_released_event.is_set()):
            return
        for side in run.command_sides:
            vec = self._arm_status(side)
            active = vec is not None and len(vec) >= 3 and vec[2] >= 0.5
            if active:
                run.active_sides.add(side)
            elif run.watchdog_armed and side in run.active_sides:
                log.error(
                    "arm %s dropped out of control mid-run (deadman/fault/safety halt); "
                    "stopping the run", side,
                )
                self.state.message = f"arm {side} dropped out of control; run stopped"
                run.fault_side = side
                self._handle_stop()
                return
        if not run.watchdog_armed and run.active_sides >= set(run.command_sides):
            run.watchdog_armed = True

    def _arms_alive(self) -> bool:
        return all(unit.proc.is_alive() for unit in self.arms)

    # -- arm supervision (non-fatal) ------------------------------------------------

    def _down_sides(self) -> set:
        """Sides of the arms currently reported down."""
        return {
            unit.side for unit in self.arms
            if unit.node.name in self.state.arms_down
        }

    def _arm_fresh(self, unit: _ArmUnit) -> bool:
        """Is this arm publishing fresh status samples?

        Same rationale as :meth:`_camera_producing`: process liveness lies during
        a doomed RDK connect. The ``<side>/status`` stream ticks with telemetry
        (and throughout control sessions), so its newest sample's age is the
        truthful signal.
        """
        entry = self._registry.get(f"{unit.side}/status")
        if entry is None:
            return False
        try:
            reader = StreamReader.attach(entry)
            try:
                s = reader.latest()
                if s.n == 0:
                    return False
                return (time.monotonic_ns() - s.newest_t_ns) < _ARM_FRESH_S * 1e9
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - racing the producer's teardown
            return False

    def _record_last_seen(self, unit: _ArmUnit, now: float) -> None:
        """Save this arm's newest joint positions for the dashboards (paced, best effort)."""
        stamps = self.__dict__.setdefault("_last_seen_at", {})
        if now - stamps.get(unit.side, -1e9) < _LAST_SEEN_PERIOD_S:
            return
        stamps[unit.side] = now
        entry = self._registry.get(f"{unit.side}/q")
        if entry is None:
            return
        try:
            reader = StreamReader.attach(entry)
            try:
                s = reader.latest()
                if s.n == 0 or (time.monotonic_ns() - s.newest_t_ns) > _ARM_FRESH_S * 1e9:
                    return
                q = np.asarray(s.data[-1], dtype=float).reshape(-1)[:7]
            finally:
                reader.close()
            if q.size == 7 and np.isfinite(q).all():
                last_seen.write(self.config.runtime.runtime_dir, unit.side, q)
        except Exception:  # noqa: BLE001 - never let bookkeeping disturb supervision
            log.debug("could not record last-seen pose for %s", unit.side, exc_info=True)

    def _drain_session_q(self, side: str) -> None:
        """Discard queued session messages for ``side``.

        Called when the side's arm node died: a stale ``EnterControl`` or manual
        gripper command left in the queue would otherwise fire the moment the
        respawned arm reaches its session loop — it must come back IDLE with no
        deferred operator action.
        """
        q = self.session_qs.get(side)
        if q is None:
            return
        drained = 0
        while True:
            try:
                q.get_nowait()
                drained += 1
            except queue_mod.Empty:
                break
            except Exception:  # noqa: BLE001 - a broken queue: nothing left to drain
                break
        if drained:
            log.warning("drained %d stale session message(s) for arm %s", drained, side)

    def _reap_dead_arm(self, unit: _ArmUnit) -> None:
        """One-shot cleanup for a dead arm node: join, sweep streams, drain queue,
        and stop a run it was feeding (the dropout watchdog reads the now-frozen
        status stream, so it cannot see a process death)."""
        unit.reaped = True
        unit.proc.join()
        log.error(
            "arm node %s exited (code %s) — session continues; respawning to "
            "IDLE telemetry every %.0fs while no run is active",
            unit.node.name, unit.proc.exitcode, _ARM_RESPAWN_S,
        )
        self._sweep_node_streams(unit.node)
        self._drain_session_q(unit.side)
        run = self.run
        if run is None or run.stopping:
            return
        # Commanded sides lose their controller outright; collection/eval also
        # observe every arm's proprio, so a dead read-only arm would freeze the
        # recording. Either way the run cannot continue meaningfully.
        if unit.side in run.command_sides or run.phase != HOME_POSE:
            self.state.message = f"arm {unit.side} node died mid-run; run stopped"
            log.error("arm %s node died mid-run; stopping the %s run",
                      unit.side, run.phase)
            self._handle_stop()

    def _tend_arms(self) -> bool:
        """Per-arm supervision: report down arms, respawn dead ones (paced).

        A *dead* arm process is cleaned up immediately (:meth:`_reap_dead_arm`)
        and respawned — only while no run is active — at most every
        ``_ARM_RESPAWN_S``; the fresh process reconnects RDK from scratch and
        idles read-only. An *alive* arm that stopped publishing past its boot
        grace is only reported: unlike a ZED, a live RDK handle mid-Enable/MoveJ
        looks identical to a wedged one, so replacing it is the operator's call
        (``reconnect_arm``). Returns True when ``state.arms_down`` changed.
        """
        now = time.monotonic()
        down: list[str] = []
        for unit in self.arms:
            alive = unit.proc.is_alive()
            if alive:
                fresh = self._arm_fresh(unit)
                in_grace = (now - unit.spawned_at) < _ARM_BOOT_GRACE_S
                if fresh or in_grace:
                    if fresh and unit.announced_down:
                        unit.announced_down = False
                        log.info("arm node %s recovered — telemetry flowing (IDLE)",
                                 unit.node.name)
                    if not fresh:
                        down.append(unit.node.name)  # still connecting: gate, no alarm
                    else:
                        self._record_last_seen(unit, now)
                    continue
                down.append(unit.node.name)
                if not unit.announced_down:
                    unit.announced_down = True
                    log.error(
                        "arm node %s is alive but not publishing — NOT auto-killed "
                        "(may be mid-Enable/MoveJ); use reconnect_arm to replace it",
                        unit.node.name,
                    )
                continue
            down.append(unit.node.name)
            if not unit.reaped:
                unit.announced_down = True
                self._reap_dead_arm(unit)
            if self.run is not None or now - unit.spawned_at < _ARM_RESPAWN_S:
                continue
            fresh_unit = self._make_arm_unit(unit.node)
            unit.proc, unit.stop_event = fresh_unit.proc, fresh_unit.stop_event
            unit.spawned_at = fresh_unit.spawned_at
            unit.reaped = False
            log.info("respawned arm node %s (IDLE, read-only)", unit.node.name)
        down.sort()
        if down != self.state.arms_down:
            self.state.arms_down = down
            return True
        return False

    # -- camera supervision (non-fatal) -------------------------------------------

    def _camera_producing(self, unit: _CameraUnit) -> bool:
        """Is this camera actually publishing fresh frames?

        Liveness of the process is not enough: a wedged ZED takes seconds to fail
        *after* its streams are declared, so "manifest exists" and "process alive"
        both lie during the doomed-open window. The newest sample's age on the
        camera's first view is the truthful signal (samples only flow once the
        camera opened).
        """
        from .cameras import camera_stream_name

        node = unit.node
        views = list(node.cam.views)
        if not views:
            return True  # nothing to produce; don't hold runs hostage
        entry = self._registry.get(camera_stream_name(node.cam_name, views[0]))
        if entry is None:
            return False
        try:
            reader = StreamReader.attach(entry)
            try:
                s = reader.latest()
                if s.n == 0:
                    return False
                return (time.monotonic_ns() - s.newest_t_ns) < _CAMERA_FRESH_S * 1e9
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - racing the producer's teardown
            return False

    def _tend_cameras(self) -> bool:
        """Per-camera supervision: report down cameras, respawn them (paced).

        A camera is *down* when its process died, or when it stopped producing
        fresh frames past its boot grace. Both are respawned at most every
        ``_CAMERA_RESPAWN_S``: a dead process directly; a stalled-but-alive one
        is killed first — the ZED SDK never revives a handle whose device
        dropped, so after an unplug the old process keeps failing ``grab()``
        forever even once the camera is back on the bus, and only a fresh
        ``open()`` picks it up. Returns True when ``state.cameras_down``
        changed (the caller then rewrites the state file).
        """
        now = time.monotonic()
        down: list[str] = []
        for unit in self.cameras:
            alive = unit.proc.is_alive()
            producing = alive and self._camera_producing(unit)
            in_grace = alive and (now - unit.spawned_at) < _CAMERA_BOOT_GRACE_S
            if producing or in_grace:
                if producing:
                    unit.stalled_since = None
                if producing and unit.announced_down:
                    unit.announced_down = False
                    log.info("camera node %s recovered — producing again", unit.node.name)
                if not producing:
                    down.append(unit.node.name)  # still booting: omit from recording, no alarm
                continue
            down.append(unit.node.name)
            if not unit.announced_down:
                unit.announced_down = True
                log.error(
                    "camera node %s is down (%s) — session continues on the arms; "
                    "respawning it every %.0fs",
                    unit.node.name,
                    f"exited code {unit.proc.exitcode}" if not alive else "not producing",
                    _CAMERA_RESPAWN_S,
                )
            if alive:
                if unit.stalled_since is None:
                    unit.stalled_since = now
                if now - unit.stalled_since < _CAMERA_RESPAWN_S:
                    continue
                log.warning("killing stalled camera node %s for respawn", unit.node.name)
                unit.stop_event.set()
                _escalate([unit.proc], cooperative_s=_CAMERA_KILL_GRACE_S)
            elif now - unit.spawned_at < _CAMERA_RESPAWN_S:
                continue
            self._sweep_node_streams(unit.node)
            fresh = self._make_camera_unit(unit.node)
            unit.proc, unit.stop_event = fresh.proc, fresh.stop_event
            unit.spawned_at = fresh.spawned_at
            unit.stalled_since = None
            log.info("respawned camera node %s", unit.node.name)
        down.sort()
        if down != self.state.cameras_down:
            self.state.cameras_down = down
            return True
        return False

    def _tend_factr(self) -> None:
        """Supervise the FACTR producer: respawn it (paced) only when it DIES.

        Staleness is deliberately not a kill signal (see :class:`_FactrUnit`):
        the producer logs and rides out server outages on the same stream
        segments, so attached readers resume seamlessly. Data-level freshness is
        enforced where it matters — the collection start gate
        (:meth:`_factr_stale_sides`) and every reader's ``max_age_s`` check.
        """
        unit = self.factr
        if unit is None:
            return
        if unit.proc.is_alive():
            if unit.announced_down:
                unit.announced_down = False
                log.info("factr node recovered — process back up")
            return
        if not unit.announced_down:
            unit.announced_down = True
            log.error(
                "factr node is down (exited code %s) — leader streams frozen; "
                "respawning it every %.0fs", unit.proc.exitcode, _CAMERA_RESPAWN_S,
            )
        if time.monotonic() - unit.spawned_at < _CAMERA_RESPAWN_S:
            return
        self._sweep_node_streams(unit.node)
        fresh = self._make_factr_unit(unit.node)
        unit.proc, unit.stop_event = fresh.proc, fresh.stop_event
        unit.spawned_at = fresh.spawned_at
        log.info("respawned factr node")

    def _factr_stale_sides(self) -> list[str]:
        """Configured leader sides whose ``factr/<side>`` stream is not fresh.

        The collection start gate: a side is *stale* when its stream is absent,
        empty, or its newest sample is older than ``factr.max_age_s`` — i.e. the
        leader is not actually feeding teleop right now, however reachable its
        server looks. Empty when the rig configures no leaders (nothing to gate).
        """
        from .interfaces.factr import factr_stream_name

        if self.factr is None:
            return []
        max_age_ns = float(self.config.factr.max_age_s) * 1e9
        stale: list[str] = []
        for side in self.config.factr.servers:
            fresh = False
            entry = self._registry.get(factr_stream_name(side))
            if entry is not None:
                try:
                    reader = StreamReader.attach(entry)
                    try:
                        s = reader.latest()
                        fresh = s.n > 0 and (
                            time.monotonic_ns() - s.newest_t_ns
                        ) < max_age_ns
                    finally:
                        reader.close()
                except Exception:  # noqa: BLE001 - racing the producer's teardown
                    fresh = False
            if not fresh:
                stale.append(side)
        return stale

    def _factr_grav_comp_disabled_sides(self) -> list[str]:
        """Configured FACTR sides not reporting fully enabled leader torque.

        The collection start gate's energize check — fresh ``factr/<side>``
        streams (:meth:`_factr_stale_sides`) prove only that the producer is
        publishing, not that the leaders hold torque. Each server's
        ``GET /status_<side>`` must report the master state ``enabled`` and the
        hardware torque bit true, not limp or mid-ramp. Older FACTR servers fall
        back to ``grav_comp_enabled``. A side is returned when unreachable, errors, or
        reports the leader not fully energized — fail safe, never start a
        recording against an un-energized or unknown leader. Empty under
        ``runtime.sim`` (no real leaders; the producer fabricates data) or when
        no servers are configured. Mirrors :meth:`_handle_leader_torque`'s HTTP
        style; per-server errors are folded in, never raised (this runs on the
        command loop's start path).
        """
        import http.client

        if self.config.runtime.sim:
            return []
        disabled: list[str] = []
        for side, srv in self.config.factr.servers.items():
            route = f"/status_{side}"
            enabled = False
            try:
                conn = http.client.HTTPConnection(srv.host, srv.port, timeout=srv.request_timeout_s)
                try:
                    conn.request("GET", route)
                    resp = conn.getresponse()
                    body = resp.read()  # drain the body so the socket closes cleanly
                    if resp.status != 200:
                        raise http.client.HTTPException(f"HTTP {resp.status}")
                    payload = json.loads(body)
                    if "leader_torque_state" in payload:
                        enabled = (
                            payload.get("leader_torque_state") == "enabled"
                            and payload.get("leader_torque_enabled") is True
                            and float(payload.get("leader_torque_gain", 0.0)) >= 0.99
                        )
                    else:
                        enabled = bool(payload.get("grav_comp_enabled"))
                finally:
                    conn.close()
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # ValueError covers json.JSONDecodeError (malformed status body).
                log.error("grav comp gate: GET http://%s:%s%s failed: %s",
                          srv.host, srv.port, route, exc)
                disabled.append(side)
                continue
            if not enabled:
                disabled.append(side)
        return disabled


def split_daemon_args(argv: list[str]) -> tuple[dict, list[str]]:
    """Separate the daemon's own ``--flags`` from the Hydra overrides.

    Returns ``(SessionDaemon keyword options, overrides)``. Unknown ``--flags``
    are an error rather than being handed to Hydra, so a typo in a safety option
    can never be silently ignored.
    """
    options: dict = {}
    overrides: list[str] = []
    for arg in argv:
        if not arg.startswith("--"):
            overrides.append(arg)
            continue
        name, _, value = arg[2:].partition("=")
        try:
            if name == "detached" and not value:
                options["detached"] = True
            elif name == "on-orphan" and value in (ORPHAN_IDLE, ORPHAN_SHUTDOWN):
                options["on_orphan"] = value
            elif name == "orphan-grace-s":
                options["orphan_grace_s"] = float(value)
            elif name == "lease-timeout-s":
                options["lease_timeout_s"] = float(value)
            else:
                raise ValueError
        except ValueError:
            raise SystemExit(f"dfc-session: unrecognized or malformed option {arg!r}") from None
    return options, overrides


def main() -> None:
    """Console entry point: ``dfc-session [--detached …] [hydra overrides…]``.

    ``--detached`` runs the daemon independently of whoever launched it: stdin
    is ignored (EOF no longer shuts it down) and clients attach over the control
    socket (:mod:`dual_flexiv_control.session_socket`). ``--on-orphan=idle``
    (default) or ``shutdown`` and ``--orphan-grace-s=<seconds>`` choose what
    happens once no owning client is left; ``--lease-timeout-s=<seconds>`` is
    how long an owner may stay silent. Without ``--detached`` nothing changes:
    stdin EOF is shutdown, and the socket is served as an additional transport.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s",
    )
    options, overrides = split_daemon_args(sys.argv[1:])
    config = compose_config(overrides)

    # One session per runtime dir: a live daemon already owning it is an error
    # (two sessions would fight over the arms); a stale file from a dead one is
    # overwritten.
    existing = read_state(config.runtime.runtime_dir)
    if existing and _pid_alive(existing.get("pid")):
        raise SystemExit(
            f"another session (pid {existing['pid']}) already owns "
            f"{config.runtime.runtime_dir!r}"
        )

    # Make this daemon's future children provably ours, then reclaim any dead
    # supervisor's debris (orphaned nodes holding ZED/RDK handles, leaked shm,
    # stale run dirs) — boot is exactly when the devices must be reclaimable.
    tag_supervisor()
    orphan_sweep(config.runtime.runtime_dir)

    daemon = SessionDaemon(config, overrides, **options)
    daemon.install_signal_handlers()
    raise SystemExit(daemon.serve())


def _pid_alive(pid) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    return True


if __name__ == "__main__":
    main()
