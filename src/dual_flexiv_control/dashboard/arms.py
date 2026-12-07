"""Per-arm identity + read-only operation status for the dashboard.

Display **names** come from the composed Hydra config (`arms.<side>.name` in
`conf/config.yaml`, customizable per arm; falls back to the side).

The operational state (Auto / Manual / fault), actual RDK control mode, servo
state, and E-stop are read-only telemetry from ``Robot``. They are published on
the per-arm ``<side>/status`` stream; otherwise the arm reads as disconnected.

This is a **monitoring view, not a safety interlock.**
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIDES = ("left", "right")

#: Per-arm status stream: ``[operational_status_code, estop_pressed, control_active,
#: servo_enabled, mode_code]``.
#: ``operational_status_code`` is ``flexivrdk.OperationalStatus(...).value``;
#: ``control_active`` is 1.0 while the arm is inside a control session (a
#: collection/eval run) and 0.0 while idle (viewing). Older 2-wide streams (no
#: ``control_active``) are tolerated.
STATUS_STREAM = "{side}/status"

#: Freshness gate for :data:`STATUS_STREAM`: the newest sample must be at most this
#: old to count as live. The arm node writes status every telemetry tick (at least
#: ``arm.rate_hz``), so anything older means the producer is gone — a dead run's
#: frozen last sample must read as disconnected, not as a live mode/E-stop state.
STATUS_MAX_AGE_S = 2.0

#: Per-arm measured joint-position stream (published by ``FlexivInterface`` as
#: ``<side>/q``, link-side joint positions in rad). Read by the 3D robot scene to
#: pose the solid arms at the real configuration.
JOINT_POS_STREAM = "{side}/q"

#: Per-arm policy joint trajectory. Every row in one inference's chunk shares a
#: producer timestamp; the newest row remains the horizon endpoint for legacy
#: readers. The 3D scene poses its purple ghost at that endpoint and traces FK
#: through every row.
HORIZON_STREAM = "eval/{side}/q_horizon"

#: Cartesian sibling of :data:`HORIZON_STREAM` (control kinds with no joint target
#: — ``end_effector``/``eef_vel``): the estimated base-frame TCP position
#: ``[x y z]`` at the END of the chunk — see ``policy.loop.eef_horizon_stream_name``.
#: Read by the 3D robot scene to draw the current→predicted EEF trace (no ghost).
EEF_HORIZON_STREAM = "eval/{side}/eef_horizon"

#: Policy-server comm events published by a running eval (one ``[kind, seq,
#: elapsed_s]`` sample per packet sent / received / failed — see
#: ``policy.loop.comm_stream_name``). Read by the mirror to plot send/receive
#: activity and round-trip latency below the robot metrics.
POLICY_COMM_STREAM = "eval/policy_comm"

#: Friendly labels for flexivrdk OperationalStatus names (RDK 1.8.0).
_MODE_LABELS = {
    "READY": "Auto (Remote)",
    "IN_AUTO_MODE": "Auto (local)",
    "IN_MANUAL_MODE": "Manual",
    "IN_REDUCED_STATE": "Reduced",
    "NOT_ENABLED": "Not enabled",
    "ESTOP_NOT_RELEASED": "E-stop",
    "BOOTING": "Booting",
    "RELEASING_BRAKE": "Releasing brake",
    "IN_RECOVERY_STATE": "Recovery",
    "MINOR_FAULT": "Minor fault",
    "CRITICAL_FAULT": "Critical fault",
    "UNKNOWN": "Unknown",
}


@dataclass(frozen=True)
class ArmInfo:
    side: str  # "left" | "right"
    name: str  # display name from config
    serial: str = ""  # robot serial (used by the read-only eval dq probe)
    dof: int = 7
    control_enabled: bool = False  # configured default for the next run
    gripper_enabled: bool = False  # exposes explicit dashboard gripper controls


@dataclass(frozen=True)
class ArmStatus:
    info: ArmInfo
    mode: str  # friendly operation-mode label
    estop_pressed: bool | None  # None = unknown
    source: str  # "live" | "disconnected"
    control_active: bool | None = None  # in a control session? None = unknown/old stream
    servo_enabled: bool | None = None
    operational_status: str = "unknown"


@dataclass(frozen=True)
class LeaderStatus:
    """Reachability of one FACTR teleop leader (the arm the operator moves)."""

    side: str  # "left" | "right"
    name: str  # display name (side, capitalized)
    reachable: bool  # did the leader's server answer?
    dof: int  # arm joints (trailing gripper dropped), when reachable
    gripper: float | None  # raw trailing gripper reading, when reachable
    sim: bool  # runtime.sim -> the reading is synthetic, not real hardware
    leader_torque_state: str | None = None
    leader_torque_enabled: bool | None = None
    leader_torque_gain: float | None = None
    leader_torque_gain_target: float | None = None
    grav_comp_enabled: bool | None = None  # None = status endpoint unavailable
    grav_comp_gain: float | None = None
    grav_comp_gain_target: float | None = None
    force_feedback_enabled: bool | None = None  # None = old/unavailable status endpoint
    force_feedback_gain: float | None = None
    force_feedback_gain_target: float | None = None


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

_LOCK = threading.Lock()
#: Cached single compose of the bits the dashboard needs: arms, sim flag, FACTR cfg,
#: per-side leader→Rizon joint conventions.
_SNAPSHOT: tuple[tuple[ArmInfo, ...], bool, object, dict] | None = None
_LEADER_STATUS_LOCK = threading.Lock()
_LEADER_STATUS_CLIENT = None
_LEADER_CONVENTION_LOCK = threading.Lock()
_LEADER_CONVENTIONS: dict = {}
_LEADER_CONVENTION_STATUS: dict[str, dict] = {}
#: The rig the dashboard composes against (``rig=<name>`` override); None = the
#: config default. Owned here so every dashboard compose (arms, cameras, storage)
#: follows the same selection.
_ACTIVE_RIG: str | None = None



def set_active_rig(rig: str | None) -> None:
    """Select the rig every dashboard compose uses; drops the cached snapshot.

    The dashboard pins this once at startup from its launch option
    (``dfc-dashboard --rig <name>``); ``cameras.reset()`` / ``storage.reset()``
    must be called alongside so their composes follow too.
    """
    global _ACTIVE_RIG, _SNAPSHOT
    with _LOCK:
        _ACTIVE_RIG = rig
        _SNAPSHOT = None


def active_rig() -> str | None:
    """The rig name dashboard composes are pinned to, or None for the default.

    Lock-free read (atomic in CPython) — called from inside :func:`_compose`,
    which already holds the non-reentrant ``_LOCK``.
    """
    return _ACTIVE_RIG


#: Extra Hydra overrides for every dashboard compose AND the daemon it spawns,
#: whitespace-separated (e.g. ``runtime.sim=true recording.root=/tmp/ds``). The
#: rig stays a launch option (``DFC_DASHBOARD_RIG``); a ``rig=`` here is ignored.
EXTRA_OVERRIDES_ENV_VAR = "DFC_DASHBOARD_OVERRIDES"


def extra_overrides() -> list[str]:
    """Launch-time Hydra overrides from :data:`EXTRA_OVERRIDES_ENV_VAR`."""
    import os

    return [
        item
        for item in os.environ.get(EXTRA_OVERRIDES_ENV_VAR, "").split()
        if "=" in item and not item.startswith("rig=")
    ]


def compose_overrides() -> list[str]:
    """The Hydra overrides every dashboard compose should apply (the rig pin)."""
    rig = active_rig()
    return ([f"rig={rig}"] if rig else []) + extra_overrides()


def discover_arms() -> list[ArmInfo]:
    """The configured arms with display names + serials (computed once, then cached)."""
    return list(_compose()[0])


def runtime_is_sim() -> bool:
    """Whether ``runtime.sim`` selects simulated sources (no hardware)."""
    return _compose()[1]


def discover_factr() -> object:
    """Composed FACTR config (``cfg.factr``): one WebSocket per leader side.

    Returned as-is (an OmegaConf node) for :meth:`FactrClient.from_config`; the
    dashboard emitter uses it to stream live leader joint positions.
    """
    return _compose()[2]


def discover_conventions() -> dict:
    """Return DFC-owned raw→canonical conventions from the active factr config."""
    _arms_info, _sim, factr, _legacy = _compose()
    discovered = {
        side: leader.raw_to_dfc
        for side, leader in factr.leaders.items()
        if side in factr.servers
    }
    now = time.time()
    with _LEADER_CONVENTION_LOCK:
        _LEADER_CONVENTIONS.clear()
        _LEADER_CONVENTIONS.update(discovered)
        for side in factr.servers:
            present = side in discovered
            _LEADER_CONVENTION_STATUS[side] = {
                "state": "configured" if present else "missing",
                "attempted_at": now,
                "succeeded_at": now if present else None,
                "message": (
                    "loaded from DFC leader config"
                    if present else "missing DFC leader calibration"
                ),
            }
        return dict(_LEADER_CONVENTIONS)


def convention_poll_status(side: str) -> dict:
    """Latest non-blocking dashboard calibration-poll state for one leader."""
    with _LEADER_CONVENTION_LOCK:
        return dict(_LEADER_CONVENTION_STATUS.get(side, {
            "state": "waiting", "message": "waiting for first calibration poll",
        }))


def reset() -> None:
    """Drop the cached config snapshot so the next call re-composes.

    Called by the dashboard's *Reset services* action: forces a fresh Hydra
    compose on the next :func:`discover_arms` / :func:`runtime_is_sim` / … call,
    so edits to ``conf`` (or a changed ``runtime.sim``) take effect without a
    process restart.
    """
    global _SNAPSHOT, _LEADER_STATUS_CLIENT
    with _LOCK:
        _SNAPSHOT = None
    with _LEADER_STATUS_LOCK:
        if _LEADER_STATUS_CLIENT is not None:
            _LEADER_STATUS_CLIENT.close()
            _LEADER_STATUS_CLIENT = None
    with _LEADER_CONVENTION_LOCK:
        _LEADER_CONVENTIONS.clear()
        _LEADER_CONVENTION_STATUS.clear()
        now = time.time()
        for side in configured_leader_sides():
            _LEADER_CONVENTION_STATUS[side] = {
                "state": "reset", "attempted_at": now,
                "message": "calibration cache reset; waiting for next 2 s poll",
            }


def _compose() -> tuple[tuple[ArmInfo, ...], bool, object, dict]:
    """Compose the config once (lock-guarded) and cache the arms + sim flag.

    Sharing one compose behind one lock keeps the (global, non-reentrant) Hydra
    init off the concurrent path that two callers — the status fragment and the
    eval probe thread — would otherwise take.
    """
    global _SNAPSHOT
    with _LOCK:
        if _SNAPSHOT is None:
            _SNAPSHOT = _compose_uncached()
        return _SNAPSHOT


def _compose_uncached() -> tuple[tuple[ArmInfo, ...], bool, object, dict]:
    from hydra import compose
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    from dual_flexiv_control.configs import register_configs

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base=None, config_module="dual_flexiv_control.conf"):
        cfg = compose(config_name="config", overrides=compose_overrides())

    arms: list[ArmInfo] = []
    for side, arm in cfg.arms.items():
        name = (str(getattr(arm, "name", "") or "")).strip() or str(side).capitalize()
        arms.append(
            ArmInfo(
                side=str(side),
                name=name,
                serial=str(getattr(arm, "serial", "") or ""),
                dof=int(getattr(arm, "dof", 7)),
                control_enabled=bool(getattr(arm, "control_enabled", False)),
                gripper_enabled=bool(getattr(arm.gripper, "enabled", False)),
            )
        )
    sim = bool(getattr(cfg.runtime, "sim", False))
    return tuple(arms), sim, cfg.factr, {}


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def read_arm_status(arm: ArmInfo, runtime_dir: str | None = None) -> ArmStatus:
    """Live operation mode + E-stop for ``arm``, or **disconnected** if none is published.

    "Connected" means a running ``FlexivInterface`` is publishing this arm's
    ``<side>/status`` stream with a FRESH sample (:data:`STATUS_MAX_AGE_S`); until
    then (or if its run ends / its producer dies) the arm reads as disconnected
    with unknown E-stop — never as the frozen last state of a dead run.
    """
    live = _read_live_status(arm, runtime_dir)
    if live is not None:
        code, estop, control, servo, actual_mode = live
        return ArmStatus(
            arm, _mode_label(actual_mode), bool(estop), "live",
            control_active=None if control is None else bool(control),
            servo_enabled=None if servo is None else bool(servo),
            operational_status=_label_for_code(code),
        )
    return ArmStatus(
        arm, mode="unknown", estop_pressed=None, source="disconnected",
        operational_status="disconnected",
    )


def configured_leader_sides() -> list[str]:
    """The teleop-leader sides the active rig serves (keys of ``cfg.factr.servers``)."""
    servers = getattr(discover_factr(), "servers", None)
    return list(servers) if servers else []


def factr_max_age_s() -> float:
    """The composed freshness gate for leader streams (``factr.max_age_s``)."""
    return float(getattr(discover_factr(), "max_age_s", 0.5))


def read_live_leader(side: str, runtime_dir: str | None = None) -> np.ndarray | None:
    """Newest FRESH sample of one leader's ``factr/<side>`` stream, or None.

    The single source of truth for leader data: the same stream the control loop
    converts into setpoints (published by the ``FactrInterface`` producer). None
    when no system publishes the stream, or its newest sample is older than
    ``factr.max_age_s`` — a stale leader must read as disconnected, not as its
    frozen last pose.
    """
    from ..interfaces.factr import factr_stream_name

    sample = _read_live_stream_sample(factr_stream_name(side), runtime_dir)
    if sample is None:
        return None
    vec, t_ns = sample
    import time as _time

    if (_time.monotonic_ns() - t_ns) > factr_max_age_s() * 1e9:
        return None
    return vec


def read_leader_status(side: str) -> LeaderStatus:
    """Read-only status of one FACTR teleop leader, from its ``factr/<side>`` stream.

    **Reachable** iff the stream carries a fresh ``DoF+1`` sample — exactly the
    condition under which teleop is being fed, judged on the same samples control
    reads (no separate HTTP probe that could disagree). Disconnected covers: no
    running session, the producer down, or the leader server stale/unreachable.
    In ``runtime.sim`` the producer fabricates the readings (``sim=True``) — the
    leader always reads reachable, so the row flags it rather than implying live
    hardware.
    """
    name = side.capitalize()
    sim = runtime_is_sim()
    if side not in configured_leader_sides():
        return LeaderStatus(side, name, reachable=False, dof=0, gripper=None, sim=sim)
    jp = read_live_leader(side)
    if jp is None or jp.size == 0:
        return LeaderStatus(side, name, reachable=False, dof=0, gripper=None, sim=sim)
    jp = np.asarray(jp, dtype=float).ravel()
    grip = float(jp[-1]) if jp.size else None
    enabled = None
    leader_torque_state = None
    leader_torque_enabled = None
    leader_torque_gain = None
    leader_torque_gain_target = None
    grav_gain = None
    grav_gain_target = None
    feedback_enabled = None
    feedback_gain = None
    feedback_gain_target = None
    if sim:
        leader_torque_state = "disabled"
        leader_torque_enabled = False
        leader_torque_gain = 0.0
        leader_torque_gain_target = 0.0
        enabled = False
        grav_gain = 0.0
        grav_gain_target = 0.0
        feedback_enabled = False
        feedback_gain = 0.0
        feedback_gain_target = 0.0
    else:
        payload = read_leader_grav_comp_status(side)
        if payload is not None:
            if payload.get("leader_torque_state") in {
                "disabled", "disabling", "enabling", "enabled",
            }:
                leader_torque_state = payload["leader_torque_state"]
            if isinstance(payload.get("leader_torque_enabled"), bool):
                leader_torque_enabled = payload["leader_torque_enabled"]
            try:
                leader_torque_gain = float(payload["leader_torque_gain"])
                leader_torque_gain_target = float(
                    payload.get("leader_torque_gain_target", leader_torque_gain)
                )
            except (KeyError, TypeError, ValueError):
                leader_torque_gain = None
                leader_torque_gain_target = None
            try:
                enabled = bool(payload["grav_comp_enabled"])
                grav_gain = float(payload["grav_comp_gain"])
                grav_gain_target = float(
                    payload.get("grav_comp_gain_target", grav_gain)
                )
            except (KeyError, TypeError, ValueError):
                enabled = None
                grav_gain = None
                grav_gain_target = None
            if isinstance(payload.get("force_feedback_enabled"), bool):
                feedback_enabled = payload["force_feedback_enabled"]
            try:
                feedback_gain = float(payload["force_feedback_gain"])
                feedback_gain_target = float(
                    payload.get("force_feedback_gain_target", feedback_gain)
                )
            except (KeyError, TypeError, ValueError):
                feedback_gain = None
                feedback_gain_target = None
    return LeaderStatus(
        side, name, reachable=True, dof=max(0, jp.size - 1), gripper=grip, sim=sim,
        leader_torque_state=leader_torque_state,
        leader_torque_enabled=leader_torque_enabled,
        leader_torque_gain=leader_torque_gain,
        leader_torque_gain_target=leader_torque_gain_target,
        grav_comp_enabled=enabled,
        grav_comp_gain=grav_gain,
        grav_comp_gain_target=grav_gain_target,
        force_feedback_enabled=feedback_enabled,
        force_feedback_gain=feedback_gain,
        force_feedback_gain_target=feedback_gain_target,
    )


def read_leader_grav_comp_status(side: str) -> dict | None:
    """Read the authoritative per-leader FACTR state without changing it."""
    from ..interfaces.factr.client import FactrClient

    global _LEADER_STATUS_CLIENT
    with _LEADER_STATUS_LOCK:
        try:
            if _LEADER_STATUS_CLIENT is None:
                _LEADER_STATUS_CLIENT = FactrClient.from_config(discover_factr(), sim=False)
            if side not in _LEADER_STATUS_CLIENT.sides:
                return None
            return _LEADER_STATUS_CLIENT.get_status_for(side)
        except Exception:  # noqa: BLE001 - status is optional; stream still proves reachability
            return None


def grav_comp_state(status: dict | None) -> str:
    """Classify the master leader-torque state, with legacy grav-gain fallback.

    Shared by the status label and the dashboard's G-hotkey action so the two
    cannot drift apart.
    """
    if status is None:
        return "unknown"
    leader_state = status.get("leader_torque_state")
    if leader_state in {"enabled", "enabling", "disabling", "disabled"}:
        return leader_state
    try:
        gain = float(status["grav_comp_gain"])
        target = float(status["grav_comp_gain_target"])
        enabled = status["grav_comp_enabled"] is True
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if enabled:
        return "enabled"
    if target >= 0.99 and gain < 0.99:
        return "enabling"
    if target <= 0.01 and gain > 0.01:
        return "disabling"
    return "disabled"


def grav_comp_display(status: dict | None) -> tuple[str, str]:
    """Return the dashboard icon and label for the leader's master torque gate."""
    state = grav_comp_state(status)
    if state == "unknown":
        return "🟡", ":gray[leader torque unknown]"
    gain_value = status.get("leader_torque_gain")
    if gain_value is None:
        gain_value = status["grav_comp_gain"]
    gain = float(gain_value)
    if state == "enabled":
        return "🟢", f":green[leader torque enabled] · gain `{gain:.2f}`"
    if state == "enabling":
        return "🟡", f":orange[enabling leader torque] · gain `{gain:.2f}`"
    if state == "disabling":
        return "🟡", f":orange[disabling leader torque] · gain `{gain:.2f}`"
    return "⚫", f"torque off · gain `{gain:.2f}`"


def force_feedback_state(status: dict | None) -> str:
    """Classify the independent follower-force activation ramp."""
    if status is None:
        return "unknown"
    try:
        gain = float(status["force_feedback_gain"])
        target = float(status["force_feedback_gain_target"])
        enabled = status["force_feedback_enabled"] is True
    except (KeyError, TypeError, ValueError):
        return "unknown"
    if enabled:
        return "enabled"
    if target >= 0.99 and gain < 0.99:
        return "enabling"
    if target <= 0.01 and gain > 0.01:
        return "disabling"
    return "disabled"


def force_feedback_display(status: dict | None) -> str:
    """Return the follower-force ramp state without conflating it with gravity."""
    state = force_feedback_state(status)
    if state == "unknown":
        return ":gray[force feedback unknown]"
    gain = float(status["force_feedback_gain"])
    if state == "enabled":
        return f":green[force feedback enabled] · gain `{gain:.2f}`"
    if state == "enabling":
        return f":orange[enabling force feedback] · gain `{gain:.2f}`"
    if state == "disabling":
        return f":orange[disabling force feedback] · gain `{gain:.2f}`"
    return f":gray[force feedback disabled] · gain `{gain:.2f}`"


def _runtime_root(runtime_dir: str | None) -> Path:
    rd = runtime_dir or os.environ.get("DFC_RUNTIME_DIR", "runtime")
    return Path(rd if os.path.isabs(rd) else os.path.join(os.getcwd(), rd))


def _read_live_stream_sample(
    stream: str, runtime_dir: str | None, max_age_s: float | None = None
) -> tuple[np.ndarray, int] | None:
    """Newest ``(vector, t_ns)`` of a shared-memory ``stream`` across the latest runs.

    Scans the runtime run dirs newest-first, attaches the stream if present, and
    returns its most recent vector with its producer timestamp (monotonic ns —
    comparable across processes, for freshness gating). With ``max_age_s`` set, a
    candidate whose newest sample is older is skipped like an absent stream (the
    scan continues into older run dirs), so a dead run's frozen leftover cannot
    shadow a live producer. None means the streams stack is unavailable, no run
    publishes the stream (fresh enough), or its buffer is empty — i.e. nothing is
    currently producing it. Read-only shared-memory access: never opens a robot
    connection, so it cannot conflict with the system that owns the arm.
    """
    root = _runtime_root(runtime_dir)
    if not root.is_dir():
        return None
    try:
        from dual_flexiv_control.streams import StreamReader
        from dual_flexiv_control.streams import StreamRegistry
    except Exception:  # noqa: BLE001 - streams stack unavailable -> no live data
        return None

    run_dirs = sorted(
        (p for p in root.iterdir() if (p / "streams").is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        try:
            entry = StreamRegistry(str(root), run_dir.name).get(stream)
            if entry is None:
                continue
            reader = StreamReader.attach(entry)
            try:
                samples = reader.latest()
                if samples.n > 0:
                    t_ns = int(samples.newest_t_ns)
                    if (
                        max_age_s is not None
                        and (time.monotonic_ns() - t_ns) > max_age_s * 1e9
                    ):
                        continue  # frozen leftover of a dead producer
                    return np.asarray(samples.newest), t_ns
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - dead run / lapped buffer -> try next
            continue
    return None


def _read_live_stream_newest(stream: str, runtime_dir: str | None) -> np.ndarray | None:
    """Newest sample vector of a live ``stream``, or None (see `_read_live_stream_sample`)."""
    sample = _read_live_stream_sample(stream, runtime_dir)
    return None if sample is None else sample[0]


def _read_live_status(
    arm: ArmInfo, runtime_dir: str | None
) -> tuple[float, float, float | None, float | None, float | None] | None:
    sample = _read_live_stream_sample(
        STATUS_STREAM.format(side=arm.side), runtime_dir, max_age_s=STATUS_MAX_AGE_S
    )
    vec = None if sample is None else sample[0]
    if vec is None or len(vec) < 2:
        return None
    control = float(vec[2]) if len(vec) >= 3 else None  # 2-wide: pre-session stream
    servo = float(vec[3]) if len(vec) >= 4 else None
    actual_mode = float(vec[4]) if len(vec) >= 5 else None
    return float(vec[0]), float(vec[1]), control, servo, actual_mode


def read_live_joint_positions(side: str, runtime_dir: str | None = None) -> np.ndarray | None:
    """Latest measured joint positions ``<side>/q`` from the running system, or None.

    The real ``FlexivInterface`` publishes ``<side>/q`` (link-side joint positions,
    rad). Returns the newest vector when a system is running and producing it, else
    None — nothing connected (e.g. control boxes off) → the caller shows no motion
    for that arm rather than fabricating it.
    """
    return _read_live_stream_newest(JOINT_POS_STREAM.format(side=side), runtime_dir)


def read_live_stream(name: str, runtime_dir: str | None = None) -> np.ndarray | None:
    """Newest sample of any live shared-memory stream by full name, or None.

    Generic read-only sibling of :func:`read_live_joint_positions` for the other
    proprio streams a running system publishes (``<side>/dq``, ``<side>/tau``,
    ``<side>/wrench``, ``<side>/eef``, ``<side>/eef_vel``, …). Never opens a robot
    connection; None simply means nothing is producing that stream right now.
    """
    return _read_live_stream_newest(name, runtime_dir)


def read_live_horizon_q(side: str, runtime_dir: str | None = None) -> np.ndarray | None:
    """Latest policy horizon-end joint target ``eval/<side>/q_horizon``, or None.

    Only a running **eval** system publishes this. Each inference writes its full
    path in order, so the newest row is always its endpoint; None outside eval
    runs causes the caller to hide the horizon-target ghost.
    """
    return _read_live_stream_newest(HORIZON_STREAM.format(side=side), runtime_dir)


def read_live_horizon_q_trajectory(
    side: str, runtime_dir: str | None = None
) -> np.ndarray | None:
    """Newest complete policy joint path ``(steps, dof)``, or None.

    The eval producer stamps every row from one inference with the same monotonic
    timestamp. Reading all newest rows with that stamp reconstructs the chunk
    without mixing points from the previous replan. A legacy endpoint-only stream
    naturally appears as a one-row path.
    """
    root = _runtime_root(runtime_dir)
    if not root.is_dir():
        return None
    try:
        from dual_flexiv_control.streams import StreamReader
        from dual_flexiv_control.streams import StreamRegistry
    except Exception:  # noqa: BLE001 - streams stack unavailable -> no live data
        return None

    stream = HORIZON_STREAM.format(side=side)
    run_dirs = sorted(
        (p for p in root.iterdir() if (p / "streams").is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        try:
            entry = StreamRegistry(str(root), run_dir.name).get(stream)
            if entry is None:
                continue
            reader = StreamReader.attach(entry)
            try:
                samples = reader.last(reader.capacity)
                if samples.n:
                    newest_t_ns = samples.t_ns[-1]
                    rows = samples.data[samples.t_ns == newest_t_ns]
                    if rows.size:
                        return np.asarray(rows)
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - dead run / lapped buffer -> try next
            continue
    return None


def read_live_horizon_eef(side: str, runtime_dir: str | None = None) -> np.ndarray | None:
    """Latest estimated horizon-end TCP position ``eval/<side>/eef_horizon``, or None.

    Base-frame ``[x y z]``, published (once per inference) by an eval run whose
    arm is under a cartesian control kind; None otherwise → the caller hides the
    predicted-EEF trace.
    """
    return _read_live_stream_newest(EEF_HORIZON_STREAM.format(side=side), runtime_dir)


def read_live_policy_comm(runtime_dir: str | None = None):
    """All buffered policy-server comm events, or None outside eval runs.

    Returns the stream's :class:`~dual_flexiv_control.streams.ring.Samples`
    (``[kind, seq, elapsed_s]`` rows with per-sample monotonic timestamps and
    gap-free ring sequence numbers) so the caller can pick out the events it
    has not surfaced yet. None means no running eval publishes the stream.
    """
    root = _runtime_root(runtime_dir)
    if not root.is_dir():
        return None
    try:
        from dual_flexiv_control.streams import StreamReader
        from dual_flexiv_control.streams import StreamRegistry
    except Exception:  # noqa: BLE001 - streams stack unavailable -> no live data
        return None
    run_dirs = sorted(
        (p for p in root.iterdir() if (p / "streams").is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        try:
            entry = StreamRegistry(str(root), run_dir.name).get(POLICY_COMM_STREAM)
            if entry is None:
                continue
            reader = StreamReader.attach(entry)
            try:
                samples = reader.last(reader.capacity)
                if samples.n > 0:
                    return samples
            finally:
                reader.close()
        except Exception:  # noqa: BLE001 - dead run / lapped buffer -> try next
            continue
    return None


def _label_for_code(code: float) -> str:
    """Map an OperationalStatus code to a friendly label (via the SDK enum)."""
    try:
        import flexivrdk

        name = flexivrdk.OperationalStatus(int(code)).name
    except Exception:  # noqa: BLE001 - flexivrdk absent / unknown code
        return f"status {int(code)}"
    return _MODE_LABELS.get(name, name.replace("_", " ").title())


def _mode_label(code: float | None) -> str:
    if code is None:
        return "unknown"
    try:
        import flexivrdk

        name = flexivrdk.Mode(int(code)).name
    except Exception:  # noqa: BLE001 - SDK absent / unknown future mode
        return f"mode {int(code)}"
    return name.replace("NRT_", "NRT ").replace("_", " ").title()
