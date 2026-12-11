"""Naming, spec builders, and the reliable-command cursor for control channels.

The transport is the existing :class:`~dual_flexiv_control.streams.stream.StreamWriter`
/ :class:`StreamReader` pair — they already have exactly the ownership semantics a
control channel needs (the writer owns and unlinks the segment, the reader attaches
and never unlinks). This module adds only what is *new* relative to telemetry:

* the ``cmd/<side>/<leaf>`` naming,
* turning a :class:`ControlCfg` into the per-channel :class:`StreamSpec`s, and
* :class:`CommandCursor`, the gap-free in-order consumer for discrete commands.

The high-rate *setpoint* channel needs no new consumer logic: the arm just calls
``reader.latest()`` (already latest-wins / drop-stale).
"""

from __future__ import annotations

import logging

import numpy as np

from ..streams.spec import StreamSpec
from ..streams.stream import StreamReader

log = logging.getLogger(__name__)

#: Shared live joint-command cadence for policy eval and skill replay. Source
#: waypoints retain their policy/skill FPS; qpos commands are linearly sampled at
#: this rate between adjacent waypoints.
DEFAULT_COMMAND_FREQUENCY_HZ = 200.0

#: Logical leaf names for an arm's control channels. ``setpoint`` (high-rate,
#: latest-wins joint/cartesian targets) and ``command`` (reliable discrete events)
#: are always present for a control-enabled arm; ``gripper`` is an optional
#: latest-wins mailbox carrying ``[target, force_cap_n]``: the normalized (0..1)
#: gripper target and the grip force cap [N] (NaN: the arm's configured
#: ``GripperCfg.force``), opened only
#: when the arm has ``gripper.enabled`` (kept off the joint setpoint vector so the
#: per-kind control schema stays orthogonal to whether a gripper is attached).
SETPOINT = "setpoint"
COMMAND = "command"
GRIPPER = "gripper"
#: Width of the gripper mailbox: ``[normalized target, force cap N]``.
GRIPPER_COMMAND_DIM = 2


def control_channel_name(side: str, leaf: str) -> str:
    """The logical name of a control channel, e.g. ``cmd/left/setpoint``."""
    return f"cmd/{side}/{leaf}"


def gripper_channel_name(side: str) -> str:
    """The logical name of an arm's gripper mailbox, e.g. ``cmd/left/gripper``."""
    return control_channel_name(side, GRIPPER)


def gripper_spec(side: str, ch_cfg) -> StreamSpec:
    """The ``StreamSpec`` for one arm's gripper mailbox (a latest-wins scalar).

    Sized off the same :class:`ControlChannelCfg` as the setpoint channel — a
    shallow latest-wins ring at the setpoint rate — since the gripper target is
    posted alongside the setpoints and read the same drop-stale way.
    """
    return StreamSpec(
        name=gripper_channel_name(side),
        dim=GRIPPER_COMMAND_DIM,
        capacity=ch_cfg.setpoint_capacity,
        dtype=ch_cfg.dtype,
        rate_hz=ch_cfg.rate_hz,
    )


def setpoint_dim(ctrl_cfg) -> int:
    """Width of the setpoint vector: the sum of the *streamed* command fields.

    ``ControlCfg.command`` maps controller and policy-space fields to dimensions;
    only fields in ``ControlCfg.streamed`` are sent per tick. Other entries are
    relative policy fields resolved upstream or static coefficient-backed limits.
    """
    return int(sum(ctrl_cfg.command[f] for f in ctrl_cfg.streamed))


def streamed_layout(ctrl_cfg) -> list[tuple[str, int, int]]:
    """``[(field, start, end)]`` slices of the setpoint vector, in ``streamed`` order."""
    out: list[tuple[str, int, int]] = []
    off = 0
    for f in ctrl_cfg.streamed:
        d = int(ctrl_cfg.command[f])
        out.append((f, off, off + d))
        off += d
    return out


def pack_streamed(ctrl_cfg, fields: dict[str, np.ndarray]) -> np.ndarray:
    """Concatenate the ``streamed`` fields into one setpoint vector (brain side)."""
    parts = [np.asarray(fields[f], dtype=np.float64).ravel() for f in ctrl_cfg.streamed]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def slice_streamed(ctrl_cfg, vec: np.ndarray) -> dict[str, np.ndarray]:
    """Split a received setpoint vector back into its named fields (arm side)."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    return {f: v[s:e].copy() for f, s, e in streamed_layout(ctrl_cfg)}


#: The command-space field a learned policy's action fills, per control kind —
#: its *action space*. Relative fields may be resolved before streaming; the arm's
#: RDK mode (set from ``ControlCfg.mode``) defines how it's realised. Everything
#: else the kind streams is filled by :func:`pack_action` (feedforward → zeros;
#: absolute non-primary targets → held at the measured value).
_ACTION_PRIMARY = {
    "qpos": "q_d",          # joint positions
    "delta_qpos": "delta_q_d",  # per-step joint deltas (policy executor integrates)
    "end_effector": "pose_d",   # TCP pose
    "eef_vel": "twist_d",   # TCP twist (arm integrates to pose_d)
    "force": "wrench_d",    # TCP wrench on force-controlled axes
}

#: Streamed fields that are *absolute* targets (not feedforward): when such a
#: field is streamed but is NOT the primary, it must be held at the measured value
#: rather than zeroed (e.g. ``pose_d`` on the motion axes under ``force`` control).
_ABSOLUTE_FIELDS = frozenset({"q_d", "pose_d"})


def action_field(ctrl_cfg) -> str:
    """The field a policy action fills for this control kind (its action space)."""
    try:
        return _ACTION_PRIMARY[ctrl_cfg.kind]
    except KeyError:
        raise ValueError(
            f"control kind {ctrl_cfg.kind!r} has no policy action mapping "
            f"(known: {sorted(_ACTION_PRIMARY)})"
        ) from None


def action_dim(ctrl_cfg) -> int:
    """Width of one side's policy action for this kind (the primary field's dim)."""
    return int(ctrl_cfg.command[action_field(ctrl_cfg)])


def action_hold_fields(ctrl_cfg) -> list[str]:
    """Streamed fields that must be *held at measured* (absolute, non-primary).

    These need a measured value supplied to :func:`pack_action` (via ``held``).
    delta_qpos uses measured q as its integration baseline and streams the
    resulting q_d; force holds pose_d on its motion axes.
    """
    primary = action_field(ctrl_cfg)
    return [f for f in ctrl_cfg.streamed if f != primary and f in _ABSOLUTE_FIELDS]


def pack_action(ctrl_cfg, primary_value, held: dict | None = None) -> np.ndarray:
    """One setpoint vector from a policy action for *any* control kind.

    ``primary_value`` is the policy's per-side output (the :func:`action_field`);
    it fills the primary streamed field. Remaining streamed fields are filled as:
    feedforward fields (``dq_d``/``twist_d``) → zeros; absolute non-primary fields
    (see :func:`action_hold_fields`) → the corresponding entry in ``held`` (the
    measured value), which must be supplied. The result matches the width the arm's
    :func:`slice_streamed` expects, so the same setpoint channel serves every kind.
    """
    primary = action_field(ctrl_cfg)
    held = held or {}
    fields: dict[str, np.ndarray] = {}
    for f in ctrl_cfg.streamed:
        if f == primary:
            fields[f] = np.asarray(primary_value, dtype=np.float64).ravel()
        elif f in _ABSOLUTE_FIELDS:
            if f not in held:
                raise ValueError(
                    f"control kind {ctrl_cfg.kind!r} streams absolute field {f!r} "
                    f"that the policy does not emit; a measured value to hold is required"
                )
            fields[f] = np.asarray(held[f], dtype=np.float64).ravel()
        else:
            fields[f] = np.zeros(int(ctrl_cfg.command[f]), dtype=np.float64)
    return pack_streamed(ctrl_cfg, fields)


#: What a chunk-end horizon estimate yields per control kind (viz): ``"q"`` — a
#: joint config (poseable ghost); ``"eef"`` — a TCP position only (trace, no ghost
#: without IK). ``force`` is absent: a wrench implies no kinematic displacement.
_HORIZON_KIND = {
    "qpos": "q",
    "delta_qpos": "q",
    "end_effector": "eef",
    "eef_vel": "eef",
}

#: Measured proprio signal each kind's estimate integrates from (chunk sums are
#: relative): ``delta_qpos`` needs current ``q``, ``eef_vel`` current ``eef``
#: pose. Absolute kinds (``qpos``/``end_effector``) need no baseline.
_HORIZON_BASE = {"delta_qpos": "q", "eef_vel": "eef"}


def horizon_kind(ctrl_cfg) -> str | None:
    """What :func:`estimate_chunk_end` yields for this kind: ``"q"`` (a joint
    config), ``"eef"`` (a TCP position), or None (no kinematic prediction)."""
    return _HORIZON_KIND.get(ctrl_cfg.kind)


def horizon_signals(ctrl_cfg) -> list[str]:
    """Proprio signals :func:`estimate_chunk_end` needs measured for this kind."""
    sig = _HORIZON_BASE.get(ctrl_cfg.kind)
    return [sig] if sig is not None else []


def estimate_chunk_trajectory(
    ctrl_cfg, primary_chunk, dt: float, measured: dict | None = None
):
    """Estimate every state reached by an action chunk, for visualization.

    Returns ``(horizon_kind, path)`` where ``path`` retains one row per policy
    step. Absolute kinds already contain their path. Delta joint positions are
    cumulatively summed from measured q; Cartesian velocity remains Euler
    integrated from measured pose. ``force`` and relative chunks without a
    baseline return None.
    """
    kind = _HORIZON_KIND.get(ctrl_cfg.kind)
    if kind is None:
        return None
    chunk = np.asarray(primary_chunk, dtype=np.float64)
    if chunk.ndim == 1:
        chunk = chunk[None, :]
    if chunk.ndim != 2 or chunk.shape[0] == 0:
        raise ValueError(f"expected a non-empty action chunk, got {chunk.shape}")

    measured = measured or {}
    if ctrl_cfg.kind == "qpos":
        return ("q", chunk.copy())
    if ctrl_cfg.kind == "delta_qpos":
        q = measured.get("q")
        if q is None:
            return None
        q0 = np.asarray(q, dtype=np.float64)
        return ("q", q0[None, :] + np.cumsum(chunk, axis=0))
    if ctrl_cfg.kind == "end_effector":
        return ("eef", chunk[:, :3].copy())  # pose_d = [x y z qw qx qy qz]

    # eef_vel: integrate every twist's linear part from the measured TCP position.
    pose = measured.get("eef")
    if pose is None:
        return None
    p0 = np.asarray(pose, dtype=np.float64)[:3]  # eef = [x y z qw qx qy qz]
    return ("eef", p0[None, :] + np.cumsum(chunk[:, :3], axis=0) * dt)


def estimate_chunk_end(ctrl_cfg, primary_chunk, dt: float, measured: dict | None = None):
    """Estimate where an action chunk lands the arm, for visualization.

    This is the endpoint compatibility view of :func:`estimate_chunk_trajectory`.
    Velocity kinds are integrated step-by-step and the final integrated row is
    returned; absolute kinds return the final policy row.
    """
    estimate = estimate_chunk_trajectory(ctrl_cfg, primary_chunk, dt, measured)
    if estimate is None:
        return None
    kind, path = estimate
    return kind, path[-1].copy()


def control_specs(side: str, ctrl_cfg) -> dict[str, StreamSpec]:
    """Build the ``{SETPOINT, COMMAND}`` channel specs for one arm's control."""
    ch = ctrl_cfg.channel
    return {
        SETPOINT: StreamSpec(
            name=control_channel_name(side, SETPOINT),
            dim=setpoint_dim(ctrl_cfg),
            capacity=ch.setpoint_capacity,
            dtype=ch.dtype,
            rate_hz=ch.rate_hz,
        ),
        COMMAND: StreamSpec(
            name=control_channel_name(side, COMMAND),
            dim=ch.command_dim,
            capacity=ch.command_capacity,
            dtype=ch.dtype,
            rate_hz=ch.rate_hz,
        ),
    }


class CommandCursor:
    """Reliable, in-order consumer of one arm's discrete command channel.

    Wraps a :class:`StreamReader` and yields only command rows published *after*
    this cursor was created. Baselining at the current head on attach is the fix
    for the startup race: discrete commands the brain may have posted before the
    arm began consuming (e.g. a STOP from a prior aborted attempt) are **not**
    replayed. ``drain_new`` also detects (and loudly logs) lost commands when the
    arm has fallen so far behind that the ring lapped it — for a low-rate command
    channel that is a real fault signal, not something to absorb silently.
    """

    def __init__(self, reader: StreamReader) -> None:
        self._reader = reader
        head = reader.latest()
        self._last_seq = int(head.seq[-1]) if head.n else -1

    @property
    def name(self) -> str:
        return self._reader.name

    def drain_new(self) -> list[np.ndarray]:
        """Return every command row with ``seq > cursor``, oldest → newest."""
        batch = self._reader.last(self._reader.capacity)
        if batch.n == 0:
            return []
        first = int(batch.seq[0])
        last = int(batch.seq[-1])
        if self._last_seq >= 0 and first > self._last_seq + 1:
            log.error(
                "control command channel %s: %d command(s) lost (cursor at %d, "
                "oldest still available %d) — consumer fell behind ring capacity",
                self._reader.name,
                first - self._last_seq - 1,
                self._last_seq,
                first,
            )
        rows = [
            np.array(batch.data[i], copy=True)
            for i in range(batch.n)
            if int(batch.seq[i]) > self._last_seq
        ]
        self._last_seq = last
        return rows

    def close(self) -> None:
        self._reader.close()
