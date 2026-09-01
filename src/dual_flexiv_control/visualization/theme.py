"""Colors shared by the dashboard shell and embedded live viewers."""

from __future__ import annotations

DASHBOARD_BACKGROUND = "#0e1117"
ARM_COLORS = {
    "left": (80, 160, 255),
    "right": (255, 140, 80),
}
ARM_COLOR_HEX = {
    side: "#" + "".join(f"{channel:02x}" for channel in color)
    for side, color in ARM_COLORS.items()
}
MODE_BACKGROUNDS = {
    "collection": "#181d27",
    "eval": "#211627",
    "skill": "#16271d",
    "home_pose": "#181d27",
}


def session_background(state: str | None, phase: str | None = None) -> str:
    """Return the dashboard background for one session snapshot."""
    mode = phase if state == "saving" else state
    return MODE_BACKGROUNDS.get(mode or "", DASHBOARD_BACKGROUND)
