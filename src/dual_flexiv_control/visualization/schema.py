"""Typed stream contract shared by live visualization backends.

Visualization is deliberately downstream of the shared-memory registry.  This
module is the small, backend-free mapping from producer-owned stream names to
viewer semantics; neither Viser nor the deprecated Rerun adapter gets to invent
another data path.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..interfaces.factr.interface import TELEMETRY_SCALAR_FIELDS
from ..interfaces.factr.interface import TELEMETRY_VECTOR_FIELDS
from ..proprio import GRIPPER_STATE_DIM
from ..proprio import GRIPPER_STATE_SIGNAL
from ..proprio import PROPRIO_SIGNALS

SIDES = ("left", "right")

#: Camera depth signals the scene can draw, best first: stereo-model depth a
#: policy asked for (present only while that policy runs), then the camera's own.
DEPTH_SIGNALS = ("depth_fs", "depth")

PROPRIO_TITLES = {
    "q": "Joint position q (rad)",
    "dq": "Joint velocity dq (rad/s)",
    "tau": "Measured joint torque τ (Nm)",
    "tau_ext": "External joint torque τ_ext (Nm)",
    "tau_interact": "Interaction joint torque τ_interact (Nm)",
    "ft_sensor_raw": "Raw flange FT sensor (N, Nm)",
    "wrench": "Estimated TCP wrench (N, Nm)",
    "eef": "TCP position (m)",
    "eef_vel": "TCP twist (m/s, rad/s)",
    "gripper": "Gripper state",
    "gripper_width": "Gripper width (m)",
    "gripper_force": "Gripper force (N)",
    "gripper_moving": "Gripper moving (0/1)",
}
FACTR_TITLES = {
    "q": "Leader joint q — DFC/Rizon convention (rad)",
    "grip": "Leader gripper",
    "raw": "Raw leader position",
    **{field: field.replace("_", " ") for field in TELEMETRY_VECTOR_FIELDS},
    **{field: field.replace("_", " ") for field in TELEMETRY_SCALAR_FIELDS},
    "calculated_torque_nm": "Calculated torque before actuator limits (Nm)",
    "commanded_torque_nm": "Commanded torque after actuator limits (Nm)",
    "present_current_raw": "Measured Present Current (raw register units)",
    "current_estimated_torque_nm": "Current-derived torque estimate (Nm)",
    "applied_torque_nm": "Legacy calculated torque alias (Nm)",
}
EEF_COLORS = {"left": (80, 160, 255), "right": (255, 140, 80)}


@dataclass(frozen=True, slots=True)
class StreamRoute:
    """A validated input stream route understood by live visualizers."""

    kind: str
    side: str | None
    signal: str


def parse_stream_name(name: str) -> StreamRoute:
    """Classify a supported stream name, rejecting untyped flattened data."""
    parts = name.split("/")
    if (
        len(parts) == 2
        and parts[0] in SIDES
        # wrench_world: read by the 3D view only, for its TCP force and torque arrows.
        and parts[1] in (*PROPRIO_SIGNALS, GRIPPER_STATE_SIGNAL, "wrench_world")
    ):
        return StreamRoute("proprio", parts[0], parts[1])
    if len(parts) == 2 and parts[0] == "factr" and parts[1] in SIDES:
        return StreamRoute("factr", parts[1], "leader")
    if len(parts) == 3 and parts[:2] == ["factr", "raw"] and parts[2] in SIDES:
        return StreamRoute("factr", parts[2], "raw")
    if (
        len(parts) == 4
        and parts[:2] == ["factr", "telemetry"]
        and parts[2] in SIDES
        and parts[3] in TELEMETRY_VECTOR_FIELDS + TELEMETRY_SCALAR_FIELDS
    ):
        return StreamRoute("factr", parts[2], parts[3])
    if len(parts) == 3 and parts[0] == "eval" and parts[1] in SIDES:
        if parts[2] in ("raw_prediction", "q_horizon", "eef_horizon"):
            return StreamRoute("horizon", parts[1], parts[2])
    if name == "eval/policy_comm":
        return StreamRoute("policy", None, "comm")
    if len(parts) == 3 and parts[0] == "cam":
        return StreamRoute("camera", parts[1], parts[2])
    raise ValueError(f"no visualization adapter for stream {name!r}")


def entry_matches(route: StreamRoute, entry) -> bool:
    """Whether registry metadata satisfies the routed visualization contract."""
    if route.kind == "camera":
        shape = tuple(int(x) for x in entry.sample_shape)
        if not shape or any(x <= 0 for x in shape):
            return False
        size = 1
        for extent in shape:
            size *= extent
        if size != entry.dim:
            return False
        if route.signal in DEPTH_SIGNALS:
            return entry.dtype == "float32" and len(shape) == 2
        if route.signal in ("ir_left", "ir_right"):
            return entry.dtype == "uint8" and len(shape) == 2
        return entry.dtype == "uint8" and len(shape) == 3 and shape[-1] == 3
    if entry.dtype not in ("float32", "float64") or entry.dim <= 0:
        return False
    if route.kind == "proprio" and route.signal == "eef":
        return entry.dim >= 3
    if route.kind == "proprio" and route.signal == GRIPPER_STATE_SIGNAL:
        return entry.dim == GRIPPER_STATE_DIM
    if route.kind == "policy":
        return entry.dim == 3
    return True


def scene_stream_names(
    sides: tuple[str, ...] = SIDES,
    camera_names: tuple[str, ...] = (),
) -> list[str]:
    """Typed streams needed to pose the live Viser scene.

    Viser deliberately does not attach plot-only telemetry.  Joint positions,
    TCP position, measured gripper width, leader/model position, policy
    horizons, and RGB-D are the minimal inputs required by the 3D scene.
    """
    names = []
    for side in sides:
        names.extend((f"{side}/q", f"{side}/eef", f"{side}/gripper", f"factr/{side}"))
        names.append(f"factr/telemetry/{side}/model_q_rad")
        names.extend((f"eval/{side}/q_horizon", f"eval/{side}/eef_horizon"))
    for camera in camera_names:
        names.append(f"cam/{camera}/left")
        names.extend(f"cam/{camera}/{signal}" for signal in DEPTH_SIGNALS)
    return names


def plot_stream_names(sides: tuple[str, ...] = SIDES) -> list[str]:
    """Typed streams consumed by the Plotly Dash live-plot service."""
    names = [f"{side}/{signal}" for side in sides for signal in PROPRIO_SIGNALS]
    names.extend(f"{side}/{GRIPPER_STATE_SIGNAL}" for side in sides)
    for side in sides:
        names.extend((f"factr/{side}", f"factr/raw/{side}"))
        names.extend(
            f"factr/telemetry/{side}/{field}"
            for field in TELEMETRY_VECTOR_FIELDS + TELEMETRY_SCALAR_FIELDS
        )
        names.extend((
            f"eval/{side}/raw_prediction",
            f"eval/{side}/q_horizon",
            f"eval/{side}/eef_horizon",
        ))
    names.append("eval/policy_comm")
    return names


def default_stream_names(
    sides: tuple[str, ...] = SIDES,
    camera_names: tuple[str, ...] = (),
) -> list[str]:
    """Every typed stream used by either live visualization consumer.

    This includes all follower proprioception and all FACTR telemetry, not only
    the fields used to pose the Viser scene. Camera RGB/depth names are added
    from composed rig metadata. The stable union is retained for callers that
    need the complete visualization contract.
    """
    return list(dict.fromkeys((
        *plot_stream_names(sides),
        *scene_stream_names(sides, camera_names),
    )))


def plot_title(route: StreamRoute) -> str:
    if route.kind == "proprio":
        return PROPRIO_TITLES[route.signal]
    if route.kind == "factr":
        return FACTR_TITLES.get(route.signal, route.signal.replace("_", " "))
    return route.signal.replace("_", " ")
