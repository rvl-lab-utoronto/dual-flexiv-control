"""The things the 3D view draws, as layers a person can switch on and off.

Kept free of Viser imports so the dashboard can list the layers without
loading the viewer.
"""

from __future__ import annotations

# name -> label, in the order the dashboard lists them.
LAYERS: dict[str, str] = {
    "right_arm": "Right arm",
    "left_arm": "Left arm",
    "leaders": "Leader arms",
    "targets": "Targets and paths",
    "tcp_force": "TCP force",
    "tcp_torque": "TCP torque",
    "point_cloud": "Point clouds",
    "cameras": "Cameras",
    "camera_models": "Camera bodies and wrist mount",
    "table": "Table",
    "keep_out": "Keep-out volumes",
    "gripper_boxes": "Gripper boxes",
    "pedestal": "Pedestal",
    "mount_boxes": "Mount collision boxes",
    "grid": "Floor grid",
}

# The arm stream the TCP force and torque arrows are drawn from.
WRENCH_STREAM = "wrench_world"

# Layers that start switched off; everything else starts on.
OFF_BY_DEFAULT = frozenset({"leaders", "keep_out", "gripper_boxes", "mount_boxes"})


def defaults() -> dict[str, bool]:
    """Every layer's starting state."""
    return {name: name not in OFF_BY_DEFAULT for name in LAYERS}


# Layers drawn by the planner-geometry overlay, and its name for each.
GEOMETRY_LAYERS = {"table": "table", "keep_out": "obstacles", "gripper_boxes": "tool_boxes"}

# Layers drawn by the rig-bodies overlay (the name is the same on both sides).
RIG_BODY_LAYERS = ("camera_models", "mount_boxes")
