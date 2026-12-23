"""The streaming-policy wire protocol (version 1).

A policy program and the control service exchange MessagePack maps as binary
WebSocket frames over a UNIX socket on the rig machine. Telemetry does NOT
travel over this socket — the program reads it straight from shared memory
(:mod:`.streams`); the socket carries only the program's joint targets up and
run status down.

The control service listens only while an eval run with the ``stream`` policy
is active, and accepts one commanding client at a time.

Service -> program
------------------
``hello`` — sent once, in reply to the program's hello::

    {"type": "hello", "protocol": 1,
     "run_id": str,            # the session's run id
     "streams_dir": str,       # where the stream manifests live
     "task": str,              # the task's dataset repo id (collection.repo_id)
     "task_name": str,         # the task's config name (task=<name>); newer services
     "instruction": str,       # the task's language instruction
     "dry_run": bool,          # true: targets are validated but never actuated
     "max_duration_s": float | None,
     "sides": [str, ...],      # arms this program commands, in order
     "dynamic_control": 1,     # optional, allows per-arm controller profiles
     "policy": str,            # optional: the eval's policy config name
     "arms": {side: {"dof": int, "home": [float]*dof | None, "gripper": bool}},
     "limits": {"command_rate_hz": float,   # the rate targets are consumed at
                "max_age_ms": float,        # targets older than this are dropped
                "max_joint_vel": float}}    # [rad/s] cap applied by the arm

``status`` — periodically and whenever a target is rejected::

    {"type": "status", "t_ns": int, "accepted": int, "rejected": int,
     "late": int, "max_late_ms": float, "last_reject": str | None, "controllers": {side: profile},
     "late_events": [{"where": str, "age_ms": float, "transit_ms": float, "waited_ms": float, ...}]}

``end`` — the run is over (or the connection is refused); the socket closes::

    {"type": "end", "reason": str, "detail": str}

Program -> service
------------------
``hello`` — first message::

    {"type": "hello", "protocol": 1, "name": str, "pid": int,
     "program": {...}}         # optional: what it runs (entry, source_sha,
                               # arguments); recorded with the episode

``target`` — one absolute joint target per commanded arm::

    {"type": "target", "t_ns": int,           # CLOCK_MONOTONIC at send time
     "q": {side: [float]*dof},                # joint positions [rad]
     "gripper": {side: float},                # optional, 0 = open .. 1 = closed
     "gripper_force": {side: float | None},   # optional, grip force cap [N]
     "controllers": {side: profile}}          # optional, needs dynamic_control=1

  ``gripper_force`` caps how hard that arm's gripper squeezes, from this target
  until changed; ``None`` goes back to the arm's configured force. The arm
  clamps it to the gripper's own force range. A service older than this field
  ignores it (the configured force applies).

  Each controller profile requires a companion q target for that arm.
  ``joint_impedance`` takes ``stiffness_scale`` relative to startup (0, 1].
  ``cartesian_force`` takes a six-vector ``stiffness``, six boolean ``axes``
  (WORLD translations only, Z by default) and ``wrench=[Fx,Fy,Fz,0,0,0]``
  up to 10 N total. Both modes accept ``damping_ratio`` in [0.3, 0.8].
  For example, send ``{"left": {"mode": "cartesian_force"}}`` for entry.
  On hardware, switching modes stops that arm before the new mode takes
  effect. A moving arm may stop short of its last target. Changing gains
  in the current mode does not request a stop.
  The first target after each settings change always commands zero wrench.
  Keep sending holds until status includes that side in ``controllers`` with
  the requested settings (defaults expanded, scalar gains broadcast, wrench
  excluded). Only then send a fresh force target with the same settings.
  Keep the q companion fixed through force mode and joint re-entry. Sending
  q without that arm's profile clears its wrench and retains mode and gains.
  A wrench expires after the shorter of max_age_ms and 100 ms.

``done`` — the program has finished the episode; the service ends the run and
saves the recording::

    {"type": "done", "success": bool | None, "note": str,
     "error": str}             # optional: the program failed (an exception, a
                               # refusal); the service reports the run as
                               # failed with this reason, and success as false

Semantics
---------
* Targets are *latest wins*: the service follows the newest fresh target at its
  command rate. Sending slower than that rate simply holds each target longer.
* A target is rejected (never actuated) when it is malformed, names an arm the
  program does not command, or jumps further from the previous target than the
  velocity cap allows in the time between them.
* A valid target that is older than ``max_age_ms`` when the service looks at it
  is dropped and counted as ``late`` rather than rejected: either side may have
  stalled, and the next target supersedes it anyway.
* When targets stop arriving the arm holds its last target, and the arm-side
  deadman stops it if the silence persists.
* The program disconnecting ends the run; the episode recorded so far is saved.

The continuous skill server negotiates an optional ordered mode separately
on its own connection. With ``lookahead_steps`` in START, targets carry
``order=[epoch, ticket]`` and STATUS returns the epoch and last ticket posted
to the controller. See clients/dfc_skill_server/README.md. Ordinary streaming
clients retain the latest-target semantics above.
"""

from __future__ import annotations

import hashlib
import os

import msgpack

PROTOCOL_VERSION = 1

# message types
HELLO = "hello"
STATUS = "status"
END = "end"
TARGET = "target"
DONE = "done"

# ``end`` reasons
END_FINISHED = "finished"          # the run reached its time limit
END_STOPPED = "stopped"            # the operator (or the session) stopped the run
END_DONE = "done"                  # the program sent ``done``
END_AGENT_EXIT = "agent_exit"      # continuous agent explicitly ended this episode
END_BUSY = "busy"                  # another program is already commanding
END_PROTOCOL = "protocol"          # incompatible or malformed hello
END_ERROR = "error"                # the run failed
END_DISCONNECTED = "disconnected"  # client-side only: the connection dropped

#: Largest frame either side accepts. Messages are small; this is a guard.
MAX_MESSAGE_BYTES = 1 << 16


class ProtocolError(RuntimeError):
    """The peer speaks a different protocol version or sent a malformed message."""


def socket_path(runtime_dir: str | os.PathLike) -> str:
    """The streaming-policy socket for the session owning ``runtime_dir``.

    Not inside the runtime dir: ``sun_path`` is limited to ~107 bytes. The name
    is a digest of the absolute runtime dir, so service and program derive the
    same short path independently.
    """
    absolute = os.path.abspath(os.path.expanduser(str(runtime_dir)))
    digest = hashlib.sha1(absolute.encode()).hexdigest()[:16]
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base or not os.path.isdir(base):
        base = os.path.join("/tmp", f"dfc-{os.getuid()}")
    return os.path.join(base, f"dfc-policy-{digest}.sock")


def encode(message: dict) -> bytes:
    return msgpack.packb(message, use_bin_type=True)


def decode(frame) -> dict:
    """One received frame -> a message map; raises :class:`ProtocolError`."""
    if isinstance(frame, str):
        raise ProtocolError("expected a binary MessagePack frame, got text")
    try:
        message = msgpack.unpackb(frame, raw=False, strict_map_key=False)
    except Exception as exc:  # noqa: BLE001 - msgpack raises several unrelated types
        raise ProtocolError(f"undecodable frame: {exc}") from exc
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise ProtocolError("message is not a map with a string 'type'")
    return message


def check_server_hello(message: dict) -> dict:
    """Validate the service's hello and return it; raises :class:`ProtocolError`."""
    if message.get("type") != HELLO:
        raise ProtocolError(f"expected hello, got {message.get('type')!r}")
    version = message.get("protocol")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            f"control service speaks streaming-policy protocol {version!r}, this "
            f"client speaks {PROTOCOL_VERSION} — update dfc-policy-client"
        )
    try:
        sides = [str(s) for s in message["sides"]]
        arms = message["arms"]
        for side in sides:
            arm = arms[side]
            dof = int(arm["dof"])
            home = arm.get("home")
            if dof <= 0 or (home is not None and len(home) != dof):
                raise ValueError(f"arm {side!r} is malformed")
        float(message["limits"]["command_rate_hz"])
        float(message["limits"]["max_age_ms"])
        str(message["streams_dir"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ProtocolError(f"malformed hello from the control service: {exc}") from exc
    if not sides:
        raise ProtocolError("the control service offered no arm to command")
    return message
