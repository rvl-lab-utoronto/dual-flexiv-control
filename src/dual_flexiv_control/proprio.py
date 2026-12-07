"""Canonical proprioception signal definitions for a Flexiv arm.

``PROPRIO_SIGNALS`` is the compact live-visualization set retained for UI
compatibility. ``FULL_RATE_PROPRIO_SIGNALS`` covers every Flexiv RDK 1.8
``RobotStates`` value (with stable aliases for TCP pose/velocity and the selected
wrench frame) and is the collection sidecar contract.

Stream *dimensions* are no longer hard-coded here — they come from the Hydra
config (``arm.streams.<signal>.dim``). :func:`streams_to_specs` turns a config
``streams`` mapping into :class:`StreamSpec` objects.
"""

from __future__ import annotations

from enum import Enum

from .streams.spec import StreamSpec

#: Serial-arm joint-space DoF for a single Flexiv arm (``kSerialJointDoF``).
DEFAULT_DOF = 7

#: Cartesian DoF (force/moment, linear/angular velocity).
CART_DOF = 6

#: Pose size: 3 position + 4 quaternion (``kPoseSize``).
POSE_SIZE = 7

#: Optional measured follower-gripper telemetry.  Unlike ``PROPRIO_SIGNALS``,
#: this is not a ``RobotStates`` field and is not part of the policy observation.
#: The stream payload is ``[width_m, force_N, is_moving]``.
GRIPPER_STATE_SIGNAL = "gripper"
GRIPPER_STATE_DIM = 3
GRIPPER_STATE_RATE_HZ = 20.0


class Side(str, Enum):
    """Which arm of the bimanual setup a stream belongs to."""

    LEFT = "left"
    RIGHT = "right"


#: Stable ordering / canonical set of the proprio signals.
PROPRIO_SIGNALS: tuple[str, ...] = (
    "q", "dq", "tau", "tau_ext", "tau_interact", "ft_sensor_raw", "wrench",
    "eef", "eef_vel",
)

#: Complete source-rate collection set. The explicit wrench streams retain both
#: frames and both filter states; ``wrench`` remains the configured-frame alias.
FULL_RATE_PROPRIO_SIGNALS: tuple[str, ...] = (
    "robot_timestamp",
    "q", "theta", "dq", "dtheta",
    "tau", "tau_des", "tau_dot", "tau_ext", "tau_interact", "temperature",
    "eef", "eef_vel", "flange_pose", "ft_sensor_raw",
    "wrench_tcp", "wrench_world", "wrench_tcp_raw", "wrench_world_raw", "wrench",
)


def stream_name(side: "Side | str", signal: str) -> str:
    s = side.value if isinstance(side, Side) else side
    return f"{s}/{signal}"


def proprio_stream_names(side: "Side | str") -> list[str]:
    return [stream_name(side, sig) for sig in PROPRIO_SIGNALS]


def streams_to_specs(prefix: str, streams_cfg) -> list[StreamSpec]:
    """Build :class:`StreamSpec` objects from a config ``streams`` mapping.

    ``streams_cfg`` maps a leaf name (a proprio signal like ``q``, or a FACTR side
    like ``left``) to an object with ``dim``/``dtype``/``capacity``/``rate_hz``
    (i.e. a ``StreamCfg``). Each becomes a stream named ``"<prefix>/<leaf>"``.
    Insertion order is preserved.
    """
    return [
        StreamSpec(
            name=f"{prefix}/{leaf}",
            dim=cfg.dim,
            capacity=cfg.capacity,
            dtype=cfg.dtype,
            rate_hz=cfg.rate_hz,
        )
        for leaf, cfg in streams_cfg.items()
    ]
