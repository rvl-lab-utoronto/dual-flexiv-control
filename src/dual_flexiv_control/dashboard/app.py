"""Streamlit page: swappable controls on the left, selectable content on the right.

Run via the ``dfc-dashboard`` console script (which wraps ``streamlit run`` — see
:mod:`~.launch`), not ``python app.py``.

The left column switches between Run and Calibrate controls. The right column
independently switches between Viewer, Cameras, Storage, Policy Learning, and
Logs. Both control modes keep the same experiment viewer visible.

Streamlit reruns this module top-to-bottom on every interaction, so the Viser,
Plotly Dash, and run-registry services are created once behind
``st.cache_resource``. The embedded viewers are isolated consumer processes:
Viser samples at 3 Hz and Plotly Dash at 20 Hz directly from shared-memory
streams.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

# Absolute imports: Streamlit executes this file as a top-level script (no package
# context), so relative imports would fail here. The package itself is installed,
# so its submodules resolve normally.
from dual_flexiv_control.dashboard import arms as _arms
from dual_flexiv_control.dashboard import calibration as _calibration
from dual_flexiv_control.dashboard import cameras as _cameras
from dual_flexiv_control.dashboard import cluster as _cluster
from dual_flexiv_control.dashboard import downloads as _downloads
from dual_flexiv_control.dashboard import factr_servers as _factr_srv
from dual_flexiv_control.dashboard import logs as _logs
from dual_flexiv_control.dashboard import runner as _runner
from dual_flexiv_control.dashboard import skills as _skills
from dual_flexiv_control.dashboard import storage as _storage
from dual_flexiv_control.dashboard import training as _training
from dual_flexiv_control.dashboard.arms import ArmStatus
from dual_flexiv_control.dashboard.arms import LeaderStatus
from dual_flexiv_control.dashboard.arms import configured_leader_sides
from dual_flexiv_control.dashboard.arms import discover_arms
from dual_flexiv_control.dashboard.arms import read_arm_status
from dual_flexiv_control.dashboard.arms import read_leader_status
from dual_flexiv_control.dashboard.cameras import CameraStatus
from dual_flexiv_control.dashboard.cameras import CameraView
from dual_flexiv_control.dashboard.cameras import discover_camera_views
from dual_flexiv_control.dashboard.cameras import get_frame
from dual_flexiv_control.dashboard.cameras import read_camera_statuses
from dual_flexiv_control.dashboard.editor import open_in_vscode
from dual_flexiv_control.dashboard.policy_servers import PolicyServerInfo
from dual_flexiv_control.dashboard.policy_servers import inspect_policy_server
from dual_flexiv_control.dashboard.policy_servers import policy_server_help
from dual_flexiv_control.dashboard.ssh_hosts import policy_server_hosts
from dual_flexiv_control.dashboard.tasks import RigInfo
from dual_flexiv_control.dashboard.tasks import TaskInfo
from dual_flexiv_control.dashboard.tasks import discover_policies
from dual_flexiv_control.dashboard.tasks import discover_rigs
from dual_flexiv_control.dashboard.tasks import discover_tasks
from dual_flexiv_control.plotly_dash.service import PlotlyDashService
from dual_flexiv_control.plotly_dash.service import start_service as start_plot_service
from dual_flexiv_control.plotly_dash.service import stop_service as stop_plot_service
from dual_flexiv_control.viser.service import ViserService
from dual_flexiv_control.viser.service import start_service
from dual_flexiv_control.viser.service import stop_service
from dual_flexiv_control.visualization import geometry as _geometry
from dual_flexiv_control.visualization import theme as _theme
from dual_flexiv_control.visualization.theme import MODE_BACKGROUNDS as _MODE_BG

# Streamlit source-reruns this script without reloading modules imported earlier
# in the process. During a live upgrade, the cached theme module may predate the
# shared arm palette; retain the established viewer colours as a compatibility
# fallback so the dashboard can hot-reload instead of crashing on import.
_ARM_COLORS = getattr(
    _theme,
    "ARM_COLORS",
    {"left": (80, 160, 255), "right": (255, 140, 80)},
)
_ARM_COLOR_HEX = {
    side: "#" + "".join(f"{channel:02x}" for channel in color)
    for side, color in _ARM_COLORS.items()
}

VIEWER_HEIGHT_PX = 1400
CONTROL_MODES = ("Run", "Calibrate")
CONTENT_VIEWS = ("Viewer", "Cameras", "Storage", "Policy Learning", "Logs")
#: Shared sidebar grid: label, selector, launch action, edit, trailing action.
CONTROL_ROW_COLUMNS = (0.55, 2.45, 1.1, 0.55, 0.55)
#: Eval uses the same label share, followed by policy, host, port, and launch.
EVAL_ROW_COLUMNS = (0.55, 1.4, 1.4, 0.75, 1.1)
#: Camera-view refresh cadence (live shm reads pace themselves; missing → error tile).
CAMERA_REFRESH = "0.15s"
#: Logs-view tail cadence while "Follow" is on (a running system logs a beat every ~2s).
LOG_REFRESH = "2s"
#: Full platform restart target used by the GNOME Desktop launcher.
_PLATFORM_RESTART_SCRIPT = Path.home() / "bin" / "launch-dfc-platform.sh"


class _ViewerOverlays:
    """Low-rate UI commands; live geometry/data remain owned by the consumer."""

    @staticmethod
    def show_calibration_target(side: str, q) -> None:
        _servers().show_calibration_target(side, q)

    @staticmethod
    def clear_calibration_targets() -> None:
        _servers().clear_calibration_targets()

    # Compatibility for callers/tests that use the established pose helper.
    camera_world_pose = staticmethod(_geometry.camera_world_pose)


_robot = _ViewerOverlays()

#: Trim the default top padding and enlarge per-episode action icons in Storage
#: (scoped via the ``st-key-stor_rows`` container class).
_PAGE_CSS = """
<style>
[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 1.5rem !important;
    min-height: 100vh;
    min-height: 100dvh;
}
/* Keep the dashboard's three outer work surfaces on one viewport-height row.
   Streamlit's stretch-height containers carry this constraint through the
   left pane, Viewer row, Viser, Plotly, and finally their iframes. */
.st-key-dashboard_outer_columns {
    box-sizing: border-box;
    height: calc(100vh - 3rem) !important;
    height: calc(100dvh - 3rem) !important;
    min-height: calc(100vh - 3rem) !important;
    min-height: calc(100dvh - 3rem) !important;
}
.st-key-dashboard_left_column,
.st-key-dashboard_right_column {
    height: calc(100vh - 3rem) !important;
    height: calc(100dvh - 3rem) !important;
    min-height: calc(100vh - 3rem) !important;
    min-height: calc(100dvh - 3rem) !important;
}
/* A stretch iframe has a very small intrinsic fallback when any intermediate
   Streamlit flex wrapper cannot resolve 100%. Give the Viewer row the concrete
   remainder after page padding (3rem), the workspace selector (3.5rem), and
   their gap (1rem), then propagate that floor through both viewer columns. */
.st-key-viewer_outer_columns,
.st-key-viser_outer_column,
.st-key-plotly_outer_column {
    height: calc(100vh - 7.5rem) !important;
    height: calc(100dvh - 7.5rem) !important;
    min-height: calc(100vh - 7.5rem) !important;
    min-height: calc(100dvh - 7.5rem) !important;
}
.st-key-viser_outer_column iframe,
.st-key-plotly_outer_column iframe {
    display: block;
    height: calc(100vh - 7.5rem) !important;
    height: calc(100dvh - 7.5rem) !important;
    min-height: calc(100vh - 7.5rem) !important;
    min-height: calc(100dvh - 7.5rem) !important;
}
/* Make the two workspace selectors prominent and easy to hit. Streamlit adds
   each widget key as a stable st-key-* wrapper, so this stays scoped to the
   control/content navigation rather than enlarging every dashboard button. */
.st-key-control_workspace button,
.st-key-content_workspace button {
    min-height: 3.5rem !important;
    padding: 0.85rem 1.25rem !important;
    font-size: 1.35rem !important;
    font-weight: 650 !important;
}
.st-key-control_workspace {
    margin-bottom: 2.4rem;
}
.st-key-next_run_control_section {
    margin-bottom: 2.4rem;
}
.st-key-control_workspace button div,
.st-key-content_workspace button div,
.st-key-control_workspace button p,
.st-key-content_workspace button p,
.st-key-control_workspace button span,
.st-key-content_workspace button span {
    font-size: inherit !important;
    font-weight: inherit !important;
}
.st-key-rig_status_card,
.st-key-platform_restart_card,
.st-key-cluster_status_bar {
    border: 1px solid rgba(148, 163, 184, 0.35);
    border-radius: 0.6rem;
    background: rgba(15, 23, 42, 0.45);
    padding: 0.8rem 1rem;
    margin-bottom: 0.75rem;
}
.st-key-rig_status_card [data-testid="stHorizontalBlock"],
.st-key-platform_restart_card [data-testid="stHorizontalBlock"],
.st-key-cluster_status_bar [data-testid="stHorizontalBlock"] {
    align-items: center;
}
.st-key-cluster_status_bar {
    width: 100% !important;
    max-width: none !important;
}
.st-key-cluster_status_bar [data-testid="stMarkdownContainer"],
.st-key-cluster_status_bar [data-testid="stMarkdownContainer"] p {
    white-space: nowrap !important;
}
.st-key-sidebar_platform_controls,
.st-key-sidebar_platform_controls [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important;
}
.st-key-platform_restart_card button {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    font-size: 4rem !important;
    line-height: 1 !important;
}
.st-key-platform_restart_card button p,
.st-key-platform_restart_card button span {
    font-size: inherit !important;
    line-height: inherit !important;
}
.dfc-inline-control-label {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 2.5rem;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
    transform: translateY(-9px);
}
.st-key-eval_control_row {
    padding-block: 0.35rem;
}
.st-key-factr_leader_control_section {
    margin-top: 0.75rem;
}
.st-key-collection_launch button {
    background-color: #16a34a !important;
    border-color: #16a34a !important;
    color: white !important;
}
.st-key-collection_launch button:hover {
    background-color: #15803d !important;
    border-color: #15803d !important;
}
.st-key-eval_launch button,
.st-key-repeat_launch button {
    background-color: #16a34a !important;
    border-color: #16a34a !important;
    color: white !important;
}
.st-key-eval_launch button:hover,
.st-key-repeat_launch button:hover {
    background-color: #15803d !important;
    border-color: #15803d !important;
}
.st-key-collection_stop button:not(:disabled),
.st-key-run_stop button:not(:disabled) {
    background-color: #dc2626 !important;
    border-color: #dc2626 !important;
    color: white !important;
}
.st-key-collection_stop button:not(:disabled):hover,
.st-key-run_stop button:not(:disabled):hover {
    background-color: #b91c1c !important;
    border-color: #b91c1c !important;
}
.st-key-stor_rows .stButton button p { font-size: 1.35rem; }
/* Browser-rendered status dots: deliberately flat, with no platform emoji
   shading, gradients, highlights, or shadows. */
.dfc-status-dot {
    display: inline-block;
    width: 0.72rem;
    height: 0.72rem;
    margin-right: 0.18rem;
    border-radius: 50%;
    vertical-align: 0.01rem;
    background: #6b7280;
}
.dfc-status-dot-green { background: #22c55e; }
.dfc-status-dot-orange { background: #f59e0b; }
.dfc-status-dot-red { background: #ef4444; }
.dfc-status-dot-gray { background: #6b7280; }
.dfc-status-label-green { color: #22c55e; }
.dfc-status-label-orange { color: #f59e0b; }
.dfc-status-label-red { color: #ef4444; }
.dfc-status-label-gray { color: #9ca3af; }
/* Give the dense detail hovers a compact circled-i trigger. */
.st-key-policy_server_details [data-testid="stTooltipIcon"] svg,
[class*="st-key-factr_torque_details_"] [data-testid="stTooltipIcon"] svg {
    display: none;
}
.st-key-policy_server_details [data-testid="stTooltipIcon"] button::before,
[class*="st-key-factr_torque_details_"] [data-testid="stTooltipIcon"] button::before {
    content: "i";
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 1rem;
    height: 1rem;
    border: 1px solid currentColor;
    border-radius: 50%;
    font-family: serif;
    font-size: 0.72rem;
    font-weight: 700;
    line-height: 1;
}
/* Streamlit mounts help popovers in a document-level portal. :has() ties the
   portal back to this trigger so other dashboard help remains compact. */
body:has(.st-key-policy_server_details [data-testid="stTooltipHoverTarget"]:hover)
    [data-testid="stTooltipContent"],
body:has(.st-key-policy_server_details [data-testid="stTooltipHoverTarget"]:focus-within)
    [data-testid="stTooltipContent"],
body:has(.st-key-policy_server_details [aria-describedby])
    [data-testid="stTooltipContent"],
body:has([class*="st-key-factr_torque_details_"] [data-testid="stTooltipHoverTarget"]:hover)
    [data-testid="stTooltipContent"],
body:has([class*="st-key-factr_torque_details_"] [data-testid="stTooltipHoverTarget"]:focus-within)
    [data-testid="stTooltipContent"],
body:has([class*="st-key-factr_torque_details_"] [aria-describedby])
    [data-testid="stTooltipContent"] {
    box-sizing: border-box;
    width: min(640px, calc(100vw - 3rem)) !important;
    max-width: min(640px, calc(100vw - 3rem)) !important;
    height: min(450px, 70vh) !important;
    max-height: min(450px, 70vh) !important;
    padding: 0.75rem 1.5rem !important;
}
</style>
"""

# Give each arm control its own persistent, side-coloured surface.
_PAGE_CSS += """
<style>
.st-key-next_run_control_card_left { --dfc-arm-control-color: %s; }
.st-key-next_run_control_card_right { --dfc-arm-control-color: %s; }
.st-key-factr_leader_control_card_left { --dfc-arm-control-color: %s; }
.st-key-factr_leader_control_card_right { --dfc-arm-control-color: %s; }
.st-key-factr_leader_control_card_left,
.st-key-factr_leader_control_card_right {
    border: 2px solid var(--dfc-arm-control-color);
    border-radius: 0.75rem;
    padding: 0.8rem 1rem 0.7rem;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 8%%, transparent
    );
}
.st-key-factr_leader_control_card_left,
.st-key-factr_leader_control_card_right {
    border-color: color-mix(
        in srgb, var(--dfc-arm-control-color) 60%%, transparent
    );
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 7%%, transparent
    );
}
.st-key-next_run_control_card_left,
.st-key-next_run_control_card_right {
    padding: 0;
    background: transparent;
}
.st-key-next_run_control_card_left button,
.st-key-next_run_control_card_right button {
    min-height: 4.6rem;
    border: 2px solid;
    border-radius: 0.75rem;
    font-size: 1.2rem !important;
    font-weight: 650 !important;
    line-height: 1.35 !important;
    transition: border-color 140ms ease, background-color 140ms ease,
        color 140ms ease, box-shadow 140ms ease;
}
.st-key-next_run_control_card_left button p,
.st-key-next_run_control_card_right button p {
    color: inherit !important;
    font-size: inherit !important;
    font-weight: inherit !important;
}
.st-key-next_run_control_button_left_enabled button,
.st-key-next_run_control_button_right_enabled button {
    border-color: var(--dfc-arm-control-color) !important;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 24%%, transparent
    ) !important;
    color: var(--dfc-arm-control-color) !important;
    box-shadow: inset 0 0 0 1px color-mix(
        in srgb, var(--dfc-arm-control-color) 18%%, transparent
    );
}
.st-key-next_run_control_button_left_disabled button,
.st-key-next_run_control_button_right_disabled button {
    border-color: color-mix(
        in srgb, var(--dfc-arm-control-color) 32%%, #020617
    ) !important;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 4%%, #0b1120
    ) !important;
    color: color-mix(
        in srgb, var(--dfc-arm-control-color) 48%%, #64748b
    ) !important;
}
.st-key-next_run_control_button_left_enabled button:hover,
.st-key-next_run_control_button_right_enabled button:hover {
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 32%%, transparent
    ) !important;
}
.st-key-next_run_control_button_left_disabled button:hover,
.st-key-next_run_control_button_right_disabled button:hover {
    border-color: color-mix(
        in srgb, var(--dfc-arm-control-color) 55%%, #020617
    ) !important;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 9%%, #0b1120
    ) !important;
}
</style>
""" % (
    _ARM_COLOR_HEX["left"],
    _ARM_COLOR_HEX["right"],
    _ARM_COLOR_HEX["left"],
    _ARM_COLOR_HEX["right"],
)


def _status_dot(color: str, label: str | None = None) -> str:
    """A flat CSS status dot, avoiding OS-dependent shaded circle emoji."""
    color = color if color in {"green", "orange", "red", "gray"} else "gray"
    label = label or {
        "green": "working",
        "orange": "booting",
        "red": "error",
        "gray": "not accessible",
    }[color]
    return (
        f'<span class="dfc-status-dot dfc-status-dot-{color}" role="img" '
        f'aria-label="{label}" title="{label}"></span>'
    )


def _status_label(color: str, text: str) -> str:
    """Flat status text using the same palette as :func:`_status_dot`."""
    color = color if color in {"green", "orange", "red", "gray"} else "gray"
    return f'<span class="dfc-status-label-{color}">{text}</span>'

#: Page background per session mode. VIEWING keeps the theme default (#0e1117,
#: hsv 220° 39% 9%); COLLECTION is the same hue one value step up (~15%); EVAL is
#: collection's value/saturation with the hue shifted purple (~280°); SKILL
#: (teach-and-repeat replay) shifts it green (~150°) instead.
def _apply_mode_background(view) -> None:
    """Tint the whole page by session mode so the active mode reads at a glance.

    ``saving`` keeps its run's tint (``view.phase`` stays set) so the color does
    not snap back to viewing while the episode finalizes. The header is made
    transparent so the tint runs edge to edge.

    ALWAYS emits exactly one markdown element (empty ``<style>`` when there is
    no tint): Streamlit identifies elements by their position in the tree, so a
    conditionally-present element here would shift everything below it on every
    viewing ↔ run transition — remounting the tabs and the embedded Viser
    viewer iframe, i.e. a full viewer reload on every mode change.
    """
    color = _MODE_BG.get(view.phase if view.state == "saving" else view.state)
    css = (
        f".stApp {{ background-color: {color}; }} "
        '[data-testid="stHeader"] { background: transparent; }'
        if color
        else ""
    )
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _browser_url(url: str) -> str:
    """Rewrite loopback viewer URLs to the host the browser used for this page.

    Viewer handles report ``127.0.0.1`` (their own bind view), but the iframe
    is resolved by the *user's* browser — over Tailscale/LAN that loopback points
    at the user's machine and the viewers come up blank. All viewer ports bind
    ``0.0.0.0``, so the host serving Streamlit also serves them: reuse it.
    """
    host = (st.context.headers.get("host") or "").split(":")[0]
    if host and host not in ("127.0.0.1", "localhost"):
        return url.replace("127.0.0.1", host)
    return url


@st.cache_resource
def _servers() -> ViserService:
    """Reuse the isolated Viser 3D stream consumer."""
    service = start_service()
    # Roll only the display-only Viser child when its web-client layout is
    # stale.  The robot session and Plotly consumer are independent and stay up.
    # Keep this literal so a Streamlit source rerun can roll an already-imported
    # Viser service whose client module still carries the previous revision.
    expected_revision = 5
    if getattr(service, "view_revision", 0) < expected_revision:
        stop_service()
        service = start_service()
        service.view_revision = expected_revision
    return service


@st.cache_resource
def _plot_server() -> PlotlyDashService:
    """Reuse the isolated Plotly Dash plot stream consumer."""
    service = start_plot_service()
    # A running Streamlit process may outlive code/assets in the Dash child.
    # Roll only that non-authoritative consumer when its component layout
    # revision is stale; the robot session and Viser remain untouched.
    # Keep this literal in the Streamlit script: source reruns reload this file
    # while already-imported service modules remain cached in the parent.
    expected_revision = 20
    if getattr(service, "view_revision", 0) < expected_revision:
        stop_plot_service()
        service = start_plot_service()
        # Old in-memory service modules predate the dataclass field, but are not
        # reloaded by a Streamlit script rerun.  They still accept dynamic attrs.
        service.view_revision = expected_revision
    return service


@st.cache_resource
def _replay_viewer():
    """Start the dedicated Rerun episode viewer on first replay."""
    return _rerun_replay().start_replay_viewer()


def _rerun_replay():
    """Import the replay backend only when an episode is actually opened."""
    from dual_flexiv_control.dashboard import replay

    return replay


def _reset_replay_if_loaded() -> None:
    """Reset replay without turning an unused dashboard session into a Rerun user."""
    import sys

    replay = sys.modules.get("dual_flexiv_control.dashboard.replay")
    if replay is not None:
        replay.reset()


@st.cache_resource
def _download_server() -> _downloads.DownloadServer:
    """Stream finalized episode MP4s without copying them into Streamlit RAM."""
    return _downloads.start_server()


@st.cache_resource
def _registry() -> _runner.RunRegistry:
    return _runner.RunRegistry()


@st.cache_resource
def _cluster_connection() -> _cluster.ClusterSocketManager:
    """One SSH control-socket manager shared by every Streamlit rerun."""
    return _cluster.ClusterSocketManager()


def _render_rig_status_card(rig: RigInfo | None) -> None:
    """Always-visible identity for the hardware profile pinned at launch."""
    with st.container(
        key="rig_status_card",
        width="content",
        horizontal=True,
        horizontal_alignment="right",
        vertical_alignment="center",
    ):
        if rig is None:
            st.markdown(
                f"{_status_dot('red', 'rig unavailable')} **Rig unavailable**",
                unsafe_allow_html=True,
            )
            return

        st.markdown(
            f"🤖 **Rig** · `{rig.name}`",
            help=(
                "Hardware setup from conf/rig — arms, cameras, FACTR leaders, "
                "and serials. Fixed for this dashboard's lifetime; relaunch with "
                "`dfc-dashboard --rig <name>` (or a VSCode dashboard task) to switch."
            ),
        )
        if st.button(
            "✏️",
            key="edit_rig_yaml",
            width="content",
            help=f"Open conf/rig/{rig.path.name} in VSCode on this machine.",
        ):
            result = open_in_vscode(rig.path)
            st.toast(result.message, icon="📝") if result.ok else st.warning(result.message)


@st.fragment(run_every="5s")
def _render_cluster_status_bar() -> None:
    """Always-visible cluster connectivity plus explicit connect/disconnect."""
    manager = _cluster_connection()
    status = manager.status()
    dot = {
        "connected": _status_dot("green", "connected"),
        "connecting": _status_dot("orange", "connecting"),
        "disconnected": _status_dot("gray", "disconnected"),
        "error": _status_dot("red", "connection error"),
    }.get(status.state, _status_dot("red", "connection error"))
    with st.container(
        key="cluster_status_bar",
        width="stretch",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.markdown(
            f"{dot} **Cluster** · `{status.target}`",
            unsafe_allow_html=True,
        )
        if status.connected:
            clicked = st.button(
                "Disconnect",
                key="cluster_disconnect",
                width="content",
            )
            operation = manager.disconnect if clicked else None
        elif status.state == "connecting":
            st.button(
                "Waiting for 2FA…",
                key="cluster_connecting",
                width="content",
                disabled=True,
            )
            operation = None
        else:
            clicked = st.button(
                "Connect",
                key="cluster_connect",
                width="content",
                help="Open a local SSH login window and keep its authenticated socket.",
            )
            operation = manager.connect if clicked else None

    if operation is not None:
        try:
            result = operation()
        except Exception as exc:  # noqa: BLE001 - keep auth failures visible
            st.error(f"Cluster connection action failed: {exc}", icon="🛑")
        else:
            if result.ok:
                st.toast(result.message, icon="🔐")
                st.rerun(scope="fragment")
            else:
                st.error(result.message, icon="🛑")


def _restart_platform_from_desktop() -> None:
    """Hand the Desktop launcher's full restart script to the user service manager.

    The script terminates the current dashboard process tree. Running it as a
    direct child of Streamlit would make it terminate itself with that tree, so
    a transient user unit owns it before the restart begins.
    """
    script = _PLATFORM_RESTART_SCRIPT
    if not script.is_file() or not os.access(script, os.X_OK):
        raise RuntimeError(f"Desktop restart script is not executable: {script}")
    unit = f"dfc-platform-restart-{os.getpid()}-{time.time_ns()}"
    result = subprocess.run(
        [
            "/usr/bin/systemd-run",
            "--user",
            "--collect",
            f"--unit={unit}",
            str(script),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RuntimeError(f"Could not launch Desktop restart script: {detail}")


def _render_platform_restart_card() -> None:
    """Hard restart control for the complete Desktop platform."""
    with st.container(
        key="platform_restart_card",
        width="content",
        horizontal=True,
        horizontal_alignment="right",
        vertical_alignment="center",
    ):
        clicked = st.button(
            "⏻",
            key="restart_platform_from_desktop",
            width="content",
            help=(
                "Restart the complete Dual Flexiv Platform using the Desktop "
                "launcher script. This terminates the current dashboard and "
                "any active run."
            ),
        )
    if clicked:
        try:
            _restart_platform_from_desktop()
        except Exception as exc:  # noqa: BLE001 - surface launch failures in the UI
            st.error(str(exc), icon="🛑")
        else:
            st.toast("Restarting the complete platform…", icon="⏻")


def _render_sidebar_platform_controls(rig: RigInfo | None) -> None:
    """Full-width Rig/Cluster/Power row above the hardware statuses."""
    with st.container(
        key="sidebar_platform_controls",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        gap="small",
    ):
        _render_rig_status_card(rig)
        _render_cluster_status_bar()
        _render_platform_restart_card()


def _reset_services(registry: _runner.RunRegistry) -> bool:
    """Restart the dashboard's live services: session daemon + viewers, from scratch.

    The dashboard equivalent of restarting the stack without killing the process:

    1. Refuse while a run is active — resetting would kill the in-flight episode;
       the operator stops the run first (returns False, surfaced as a warning).
    2. Shut the session daemon down gracefully (arms + cameras released) and stop
       both live visualization consumers.
    3. Drop the cached Hydra composes so arms + cameras re-read ``conf`` (and any
       changed ``runtime.sim``) on next use.
    4. Stop Viser, Plotly Dash, and the Rerun replay stream; clear their
       cached handles.
    5. Re-spawn both visualization consumers and the session daemon. Replay
       remains lazy.
    """
    if registry.session_view().run_active:
        return False
    registry.reset()
    registry.manager.shutdown()  # release the arms/cameras; respawned below
    _arms.reset()
    _cameras.reset()
    _storage.reset()
    _skills.reset()
    stop_service()
    stop_plot_service()
    _reset_replay_if_loaded()
    _calibration.reset()         # close the cached leader client
    _servers.clear()             # st.cache_resource: re-run start_servers on next call
    _plot_server.clear()
    _replay_viewer.clear()
    _servers()
    _plot_server()
    _runner.reset_viewer()
    # Fresh daemon on the (possibly re-read) rig/sim; the viewer discovers it.
    registry.ensure_session(_arms.active_rig(), _arms.runtime_is_sim())
    return True


def _eval_launchable(view) -> bool:
    """Whether Eval can start from the dashboard's current session view.

    Eval needs follower observations and task cameras, but it gets actions from
    the policy server rather than the FACTR leaders.  In particular, leader
    health must never become a launch gate.  A connected follower reporting an
    E-stop/fault is still launchable: the daemon forces that eval into a dry run
    (policy + visualization, no arm commands).  Missing follower telemetry still
    gates launch because the policy observation cannot be formed.
    """
    return view.state == "viewing" and not view.cameras_down and not view.arms_down


def _toggle_next_run_arm_control(state_key: str) -> None:
    """Flip one persisted next-run arm selection before its fragment reruns."""
    st.session_state[state_key] = not bool(st.session_state[state_key])


@st.fragment
def _render_next_run_arm_controls() -> dict[str, bool]:
    """Render side-by-side arm toggle buttons and return their current values."""
    arms = discover_arms()
    if not arms:
        return {}
    columns = st.columns(len(arms))
    selected: dict[str, bool] = {}
    for column, arm in zip(columns, arms, strict=True):
        state_key = f"next_run_control_selected_{arm.side}"
        if state_key not in st.session_state:
            st.session_state[state_key] = bool(arm.control_enabled)
        enabled = bool(st.session_state[state_key])
        state = "enabled" if enabled else "disabled"
        card = column.container(key=f"next_run_control_card_{arm.side}")
        card.button(
            f"Control {arm.name} ({arm.side})",
            key=f"next_run_control_button_{arm.side}_{state}",
            use_container_width=True,
            on_click=_toggle_next_run_arm_control,
            args=(state_key,),
            help=(
                f"{arm.side.title()} arm control is {state} for the coming run. "
                f"Click to {'disable' if enabled else 'enable'} it."
            ),
        )
        selected[arm.side] = enabled
    return selected


@st.cache_data(ttl=15, show_spinner=False)
def _inspect_policy_server(policy: str, host: str, port: int) -> PolicyServerInfo:
    """Briefly inspect one explicit Eval endpoint; cache across dashboard reruns."""
    return inspect_policy_server(policy, host, port)


def _render_policy_server_info(info: PolicyServerInfo) -> None:
    """Compact server/checkpoint summary with full metadata on hover."""
    dot = _status_dot(
        "green" if info.reachable else "red",
        "reachable" if info.reachable else "unavailable",
    )
    transport = "WebSocket" if info.transport == "websocket" else info.transport.upper()
    checkpoint = f" · checkpoint `{info.checkpoint}`" if info.checkpoint else ""
    state = "" if info.reachable else " · unavailable"
    with st.container(key="policy_server_details"):
        st.caption(
            f"{dot} **{info.display_type} · {transport}** · `{info.endpoint}`"
            f"{checkpoint}{state}",
            help=policy_server_help(info),
            unsafe_allow_html=True,
        )


def _render_controls(
    tasks: list[TaskInfo], rig: RigInfo | None, registry: _runner.RunRegistry
) -> None:

    if not tasks:
        st.error(
            "No tasks found in `conf/task/`. Add one (copy `task/default.yaml`) "
            "and reload."
        )
        return
    if rig is None:
        st.error("No rigs found in `conf/rig/`. Add one (copy `rig/bimanual.yaml`).")
        return

    view = registry.session_view()

    # Arm command intent applies to every launch choice, so keep it above the
    # Task and Skill rows it governs.
    with st.container(key="next_run_control_section"):
        control_enabled = _render_next_run_arm_controls()

    # Collection is launchable only from VIEWING with every rig camera streaming
    # and every follower arm publishing (the daemon additionally checks its
    # Collection-only FACTR leader requirements).
    collection_launchable = (
        view.state == "viewing" and not view.cameras_down and not view.arms_down
    )
    # During a run the same button becomes an atomic ⇄ switch: one click stops
    # the current run (its episode saves) and starts collection once idle.
    switching = view.run_active

    # The rig (what hardware exists) is pinned at launch and displayed in the
    # platform controls below this workspace. The task controls what is
    # demonstrated/evaluated here.
    by_name = {t.name: t for t in tasks}
    task_cols = st.columns(
        CONTROL_ROW_COLUMNS, gap="small", vertical_alignment="center"
    )
    task_cols[0].markdown(
        '<h4 class="dfc-inline-control-label">Task</h4>',
        unsafe_allow_html=True,
    )
    selected = task_cols[1].selectbox(
        "Task", list(by_name), key="task_sel_optional", index=None,
        placeholder="Select a task…",
        label_visibility="collapsed",
        help="Manipulation task from conf/task — instruction, dataset, episode counts.",
    )
    task = by_name.get(selected)
    collect_clicked = task_cols[2].button(
        "⇄ Collect" if switching else "▶ Collect",
        key="collection_launch",
        use_container_width=True,
        disabled=task is None or not (collection_launchable or switching),
        help=(
            "Teleoperated demonstration gathering (keyboard shortcut: C). While "
            "a run is active this switches to it: the current run stops (its "
            "episode saves), then collection starts — no manual retries."
        ),
    )
    if task is not None:
        if task_cols[3].button(
            "✏️", use_container_width=True,
            help=f"Open conf/task/{task.path.name} in VSCode on this machine.",
        ):
            result = open_in_vscode(task.path)
            st.toast(result.message, icon="📝") if result.ok else st.warning(result.message)
        if collect_clicked:
            _launch(
                registry, task, "collection", rig.name,
                control_enabled=control_enabled, switch=switching,
            )
    _collection_keybinds()

    # Skills are another launch choice, not a separate section. Keep their
    # selector adjacent to Task and reveal actions/details only after selection.
    _render_skill_bar(registry)

    # One compact row: labels collapsed (the column is narrow), meaning carried
    # by tooltips + the resolution caption underneath.
    with st.container(key="eval_control_row"):
        eval_cols = st.columns(
            EVAL_ROW_COLUMNS, gap="small", vertical_alignment="center"
        )
    eval_cols[0].markdown(
        '<h4 class="dfc-inline-control-label">Eval</h4>',
        unsafe_allow_html=True,
    )
    policy_choice = eval_cols[1].selectbox(
        "Policy type", ["default", *discover_policies()], key="eval_policy_type",
        label_visibility="collapsed",
        help=(
            "Policy endpoint adapter for this eval run (overrides the policy "
            "group, e.g. acme's multipart HTTP vs openpi's websocket). "
            "'default' uses the task's policy config."
        ),
    )
    policy = None if policy_choice == "default" else policy_choice
    by_alias = {h.alias: h.address for h in policy_server_hosts()}
    host_choice = eval_cols[2].selectbox(
        "Policy host", ["default", *by_alias], key="eval_policy_host",
        label_visibility="collapsed",
        help=(
            "Policy server for this eval run (overrides policy.host with the "
            "Host's real address). Localhost is always available; remote "
            "options come from ~/.ssh/config. "
            "'default' uses the task's policy config."
        ),
    )
    host = by_alias.get(host_choice)
    port_raw = eval_cols[3].text_input(
        "Policy port", key="eval_policy_port", placeholder="port",
        label_visibility="collapsed",
        help=(
            "Policy server port for this eval run (overrides policy.port). "
            "Blank uses the task's policy config."
        ),
    )
    port, port_error = _parse_port(port_raw)
    if eval_cols[4].button(
        "⇄ Eval" if switching else "▶ Eval",
        key="eval_launch",
        type="primary", use_container_width=True,
        disabled=(
            task is None
            or not (_eval_launchable(view) or switching)
            or port_error is not None
        ),
        help=(
            "Online policy rollout (needs the policy server reachable; FACTR "
            "leaders may be offline). If a follower has its E-stop pressed or "
            "reports another unsafe operational state, Eval automatically runs "
            "dry: policy predictions are visualized but no arm is commanded. "
            "While a run is active this switches to it after the current run stops."
        ),
    ) and task is not None:
        _launch(
            registry, task, "eval", rig.name,
            policy=policy, host=host, port=port,
            control_enabled=control_enabled, switch=switching,
        )
    if port_error:
        st.caption(f":red[{port_error}]")
    elif policy is not None and host is not None and port is not None:
        _render_policy_server_info(_inspect_policy_server(policy, host, port))
    elif policy is not None or host is not None or port is not None:
        st.caption(
            f":gray[policy → {policy or 'config type'} @ "
            f"{host or 'config host'}:{port or 'config port'}]"
        )

    _render_active_run_stop(registry)

    if view.run_active:
        st.caption(
            "A run is active — ⇄ switches straight to a new run (the current "
            "episode saves first), or ■ Stop just ends it."
        )
    elif view.state == "starting":
        st.caption("Session starting — arms and cameras coming up…")
    elif view.state == "down":
        st.caption("Session daemon is not running — see the Logs tab.")

    with st.container(key="factr_leader_control_section"):
        _render_factr_section(registry)


def _render_arm_row(s: ArmStatus) -> None:
    connected = s.source == "live"
    dot = _status_dot(
        "green" if connected else "gray",
        "connected" if connected else "disconnected",
    )
    operation = s.operational_status if connected else f":gray[{s.operational_status}]"
    if s.control_active:
        operation += " · :orange[controlling]"
    if s.estop_pressed:
        estop = ":red[🛑 **PRESSED**]"
    elif s.estop_pressed is False:
        estop = ":green[clear]"
    else:
        estop = ":gray[—]"
    if s.servo_enabled is True:
        servo = ":green[on]"
    elif s.servo_enabled is False:
        servo = ":gray[off]"
    else:
        servo = ":gray[—]"
    mode = f"`{s.mode}`" if connected else ":gray[—]"
    st.markdown(
        f"{dot} **{s.info.name}** · {operation}  \n"
        f"E-stop: {estop} · Servo: {servo} · Mode: {mode}",
        unsafe_allow_html=True,
    )


@st.fragment(run_every="2s")
def _arm_status_rows(registry: _runner.RunRegistry) -> None:
    """Per-arm rows (operation mode + E-stop) with a ↻ reconnect button each."""
    try:
        arms = discover_arms()
    except Exception as exc:  # noqa: BLE001 - broken rig conf -> compact, visible note
        st.warning(f"Arm config failed to compose: {exc}", icon="🛠️")
        return
    run_active = registry.session_view().run_active
    for arm in arms:
        cols = st.columns([5, 1], vertical_alignment="center")
        with cols[0]:
            _render_arm_row(read_arm_status(arm))
        if cols[1].button(
            "↻", key=f"arm_reconnect::{arm.side}", disabled=run_active,
            help=f"Reconnect the {arm.side} arm now: replace its node for a "
                 "fresh RDK connection — back to IDLE telemetry, never "
                 "auto-controlled. Disabled while a run is active.",
        ):
            if registry.reconnect_arm(arm.side):
                st.toast(f"Reconnecting arm {arm.side}…", icon="🔁")
            else:
                st.warning("Session daemon not reachable.", icon="⚠️")


def _render_leader_row(
    s: LeaderStatus,
    poll: dict,
    service_state: str | None,
    unit_state: str | None = None,
    api_state: str | None = None,
) -> None:
    """Render one leader as a name plus a simple four-state health label.

    Explicit managed-process failures outrank the API relay's joint stream: the
    relay can keep broadcasting cached/default frames after a teleop dies. A
    healthy stream is therefore green only after neither the teleop nor API unit
    reports failure. Torque and gain details remain in Run controls.
    """
    poll_state = str(poll.get("state") or "")
    if (
        unit_state == "down"
        or api_state == "down"
        or service_state in ("error", "failed")
        or poll_state in ("missing", "error", "failed")
    ):
        color = "red"
    elif service_state == "countdown":
        color = "orange"
    elif (
        service_state in ("off", "stopping")
        or unit_state in ("off", "stopping")
        or api_state in ("off", "stopping")
    ):
        color = "gray"
    elif s.reachable:
        color = "green"
    elif unit_state == "running" or api_state == "running":
        color = "orange"
    else:
        color = "gray"
    text = {
        "green": "Working",
        "orange": "Booting",
        "red": "Error",
        "gray": "Not accessible",
    }[color]
    dot = _status_dot(color)
    st.markdown(
        f"{dot} **{s.name}** · {_status_label(color, text)}",
        unsafe_allow_html=True,
    )


@st.fragment(run_every="2s")
def _leader_status_rows(registry: _runner.RunRegistry) -> None:
    """Per-leader four-state health with a full-width scrollable log popover."""
    try:
        sides = configured_leader_sides()
    except Exception as exc:  # noqa: BLE001 - broken factr conf -> compact, visible note
        st.warning(f"Leader config failed to compose: {exc}", icon="🛠️")
        return
    if not sides:
        st.caption(":gray[No teleop leaders configured.]")
        return
    info = registry.session_view().factr_servers or {}
    logs = info.get("logs") or {}
    units = info.get("units") or {}
    # This fragment runs every 2 s. Convention discovery is a local config read.
    _arms.discover_conventions()
    for side in sides:
        with st.container(
            horizontal=True, vertical_alignment="center", gap="small"
        ):
            _render_leader_row(
                read_leader_status(side),
                _arms.convention_poll_status(side),
                info.get("state"),
                units.get(f"teleop:{side}"),
                units.get("api"),
            )
            with st.popover("Logs", width="content"):
                path = logs.get(f"teleop:{side}")
                tail = _factr_srv.tail_lines(path)[-100:] if path else []
                with st.container(height=320):
                    if tail:
                        st.code("\n".join(tail), language="text")
                    else:
                        st.caption(":gray[No log output available.]")


def _format_factr_gain(
    sides: list[str],
    statuses: list[dict[str, object] | None],
    gain_key: str,
) -> str:
    """Format one live FACTR gain, retaining per-arm values for bimanual rigs."""
    values: list[str] = []
    for index, side in enumerate(sides):
        status = statuses[index] if index < len(statuses) else None
        try:
            gain = float(status[gain_key]) if status is not None else math.nan
        except (KeyError, TypeError, ValueError):
            gain = math.nan
        value = f"{gain:.2f}" if math.isfinite(gain) else "—"
        values.append(value if len(sides) == 1 else f"{side[:1].upper()} {value}")
    return " · ".join(values) if values else "—"


def _factr_gain_markup(value: str) -> str:
    """Compact centered readout sized to sit beside one toggle button."""
    return (
        '<div style="text-align:center; line-height:1.1; padding-top:0.15rem; '
        'white-space:nowrap;">'
        '<span style="font-size:0.7rem; opacity:0.7;">GAIN</span><br>'
        f'<span style="font-size:1rem; font-weight:650;">{value}</span>'
        "</div>"
    )


def _factr_toggle_action(states: list[str]) -> str | None:
    """Choose the safe action for one or more FACTR states.

    If any leader is on or ramping up, one click turns every leader off. If all
    known leaders are off or ramping down, one click turns every leader on.
    With no authoritative state the button stays disabled.
    """
    if any(state in ("enabled", "enabling") for state in states):
        return "disable"
    if any(state in ("disabling", "disabled") for state in states):
        return "enable"
    return None


def _factr_config_value(config: object, *path: str) -> object | None:
    """Read a nested FACTR config value from OmegaConf or a test double."""
    value = config
    try:
        for key in path:
            value = value[key] if isinstance(value, dict) else getattr(value, key)
        return value
    except (AttributeError, KeyError, TypeError):
        return None


def _factr_nonzero(value: object | None) -> bool | None:
    """Classify one scalar/vector gain; ``None`` means it was unavailable."""
    if value is None:
        return None
    try:
        return abs(float(value)) > 1e-9
    except (TypeError, ValueError):
        try:
            items = iter(value)
        except (TypeError, ValueError):
            return None
        try:
            return any(abs(float(item)) > 1e-9 for item in items)
        except (TypeError, ValueError):
            return None


def _factr_configured(
    config: object, side: str, *gain_paths: tuple[str, ...]
) -> bool | None:
    """Whether any DFC-owned gain for a fixed FACTR term is nonzero."""
    states = [
        _factr_nonzero(
            _factr_config_value(
                config, "leaders", side, "control_gains", *gain_path
            )
        )
        for gain_path in gain_paths
    ]
    known = [state for state in states if state is not None]
    return any(known) if known else None


def _factr_gain_state(
    status: dict[str, object] | None,
    gain_key: str,
    target_key: str,
) -> str:
    """Classify one live 0→1 FACTR activation ramp."""
    if status is None:
        return "unavailable"
    try:
        gain = float(status[gain_key])
        target = float(status[target_key])
    except (KeyError, TypeError, ValueError):
        return "unavailable"
    if not math.isfinite(gain) or not math.isfinite(target):
        return "unavailable"
    if target > 0.01:
        return "enabled" if gain >= 0.99 else "enabling"
    return "disabled" if gain <= 0.01 else "disabling"


def _factr_term_state(configured: bool | None, runtime: str | None = None) -> str:
    """Combine a configured physical gain with its optional runtime gate."""
    if configured is False:
        return "disabled"
    if configured is None:
        return "unavailable"
    return runtime or "enabled"


def _factr_state_label(state: str) -> str:
    return {
        "enabled": ":green[●] enabled",
        "disabled": ":gray[●] disabled",
        "enabling": ":orange[●] enabling",
        "disabling": ":orange[●] disabling",
        "unavailable": ":gray[●] unavailable",
    }.get(state, ":gray[●] unavailable")


def _factr_torque_help(
    sides: list[str],
    statuses: list[dict[str, object] | None],
    config: object,
) -> str:
    """Build the Leader-controls hover for every FACTR torque contributor."""
    lines = ["**FACTR torque state**"]
    if not sides:
        lines.append("No FACTR leaders are configured.")
    for index, side in enumerate(sides):
        status = statuses[index] if index < len(statuses) else None
        master = (
            str(status.get("leader_torque_state"))
            if status is not None
            else "unavailable"
        )
        if master not in {"enabled", "disabled", "enabling", "disabling"}:
            master = "unavailable"

        gravity_runtime = _factr_gain_state(
            status, "grav_comp_gain", "grav_comp_gain_target"
        )
        feedback_runtime = _factr_gain_state(
            status, "force_feedback_gain", "force_feedback_gain_target"
        )
        gravity = _factr_configured(config, side, ("gravity_comp", "gain"))
        friction = _factr_configured(
            config, side, ("static_friction_comp", "gain")
        )
        joint_limit = _factr_configured(
            config,
            side,
            ("joint_limit_barrier", "kp"),
            ("joint_limit_barrier", "kd"),
        )
        null_space = _factr_configured(
            config,
            side,
            ("null_space_regulation", "kp"),
            ("null_space_regulation", "kd"),
        )
        feedback = _factr_configured(config, side, ("torque_feedback", "gain"))
        gripper = _factr_configured(
            config, side, ("gripper_feedback", "gain_nm_per_n")
        )

        lines.extend(
            [
                f"\n**{side.title()} leader**",
                f"- Leader torque output — {_factr_state_label(master)}",
                "- Joint-limit barrier — "
                f"{_factr_state_label(_factr_term_state(joint_limit))}",
                "- Null-space regulation — "
                f"{_factr_state_label(_factr_term_state(null_space))}",
                "- Gravity compensation — "
                f"{_factr_state_label(_factr_term_state(gravity, gravity_runtime))}",
                "- Static-friction compensation — "
                f"{_factr_state_label(_factr_term_state(friction, gravity_runtime))}",
                "- Follower torque feedback — "
                f"{_factr_state_label(_factr_term_state(feedback, feedback_runtime))}",
                "- Gripper force feedback — "
                f"{_factr_state_label(_factr_term_state(gripper, feedback_runtime))}",
            ]
        )
    lines.append(
        "\nThe leader torque output is the final hardware gate. Gravity and "
        "friction share one live ramp; follower and gripper feedback share the "
        "other. Fixed terms use their configured gains."
    )
    return "\n".join(lines)


@st.fragment(run_every="2s")
def _render_factr_section(registry: _runner.RunRegistry) -> None:
    """Per-arm FACTR torque and force-feedback controls."""
    view = registry.session_view()
    info = view.factr_servers
    sides = configured_leader_sides()
    statuses = (
        [_arms.read_leader_grav_comp_status(side) for side in sides]
        if info is not None
        else [None] * len(sides)
    )
    try:
        factr_config = _arms.discover_factr()
    except Exception:  # noqa: BLE001 - details hover must never break controls
        factr_config = None
    if info is None:
        st.caption(
            ":gray[FACTR servers are not managed by this session (sim rig, or "
            "`factr.launch` disabled) — launch them externally if needed.]"
        )
        return
    state = info.get("state")

    if state in ("off", "countdown"):
        # The service auto-starts with the daemon; this is only seen briefly at
        # boot (or if it was stopped via the legacy start_factr/stop_factr path).
        st.caption(":gray[FACTR service starting…]")
    elif state == "stopping":
        st.caption(":gray[FACTR service stopping — the leaders are de-energizing…]")

    if not sides:
        st.caption(":gray[No FACTR leaders configured.]")
        return

    leader_columns = st.columns(len(sides))
    for index, (side, column) in enumerate(zip(sides, leader_columns, strict=True)):
        status = statuses[index] if index < len(statuses) else None
        card = column.container(key=f"factr_leader_control_card_{side}")
        _render_factr_leader_controls(
            card, registry, side, status, factr_config
        )


def _render_factr_leader_controls(
    card, registry, side: str, status, factr_config
) -> None:
    """Torque + feedback toggles for one leader inside its coloured card."""
    color = _ARM_COLOR_HEX.get(side, "#f97316")
    heading = card.container(key=f"factr_torque_details_{side}")
    heading.markdown(
        f'<div style="color:{color}; font-size:1.2rem; font-weight:650; '
        f'margin-bottom:0.45rem;">{side.title()} leader</div>',
        unsafe_allow_html=True,
        help=_factr_torque_help([side], [status], factr_config),
        width="content",
    )

    grav_action = _factr_toggle_action([_arms.grav_comp_state(status)])
    grav_key = f"factr_grav_toggle_{side}"
    card.markdown(
        _factr_toggle_button_css(
            grav_key, solid=grav_action == "enable", color=color
        ),
        unsafe_allow_html=True,
    )
    grav_cols = card.columns([1, 0.34])
    grav_label = {
        "enable": "▶ Enable leader torque",
        "disable": "■ Disable leader torque",
        None: "Leader torque unavailable",
    }[grav_action]
    if grav_cols[0].button(
        grav_label,
        key=grav_key,
        use_container_width=True,
        disabled=grav_action is None,
        help=(
            f"Toggle all physical torque on the {side} FACTR leader. Disable "
            "ramps every torque contribution to zero, then clears Dynamixel "
            "torque enable."
        ),
    ):
        if grav_action == "disable":
            ok = registry.disable_grav_comp(side)
            message, icon = f"De-energizing {side} FACTR leader…", "🔻"
        else:
            ok = registry.enable_grav_comp(side)
            message, icon = f"Energizing {side} FACTR leader…", "🤖"
        st.toast(message, icon=icon) if ok else st.warning(
            "Session daemon not reachable.", icon="⚠️"
        )
        st.rerun(scope="fragment")
    grav_cols[1].markdown(
        _factr_gain_markup(
            _format_factr_gain([side], [status], "leader_torque_gain")
        ),
        unsafe_allow_html=True,
    )

    feedback_action = _factr_toggle_action([_arms.force_feedback_state(status)])
    feedback_key = f"factr_feedback_toggle_{side}"
    card.markdown(
        _factr_toggle_button_css(
            feedback_key, solid=feedback_action == "enable", color=color
        ),
        unsafe_allow_html=True,
    )
    feedback_cols = card.columns([1, 0.34])
    feedback_label = {
        "enable": "▶ Enable force feedback",
        "disable": "■ Disable force feedback",
        None: "Force feedback unavailable",
    }[feedback_action]
    if feedback_cols[0].button(
        feedback_label,
        key=feedback_key,
        use_container_width=True,
        disabled=feedback_action is None,
        help=(
            f"Toggle the follower external-torque term on the {side} FACTR "
            "leader. It cannot produce physical output until leader torque is on."
        ),
    ):
        if feedback_action == "disable":
            ok = registry.disable_force_feedback(side)
            message, icon = f"Disabling {side} force feedback…", "🔻"
        else:
            ok = registry.enable_force_feedback(side)
            message, icon = f"Enabling {side} force feedback…", "🤖"
        st.toast(message, icon=icon) if ok else st.warning(
            "Session daemon not reachable.", icon="⚠️"
        )
        st.rerun(scope="fragment")
    feedback_cols[1].markdown(
        _factr_gain_markup(
            _format_factr_gain([side], [status], "force_feedback_gain")
        ),
        unsafe_allow_html=True,
    )


def _factr_toggle_button_css(
    key: str, *, solid: bool, color: str = "#f97316"
) -> str:
    """Render arm-coloured controls with translucent fills and borders."""
    if solid:
        normal = f"""
        background-color: color-mix(in srgb, {color} 35%, transparent) !important;
        border-color: color-mix(in srgb, {color} 65%, transparent) !important;
        color: white !important;
        """
        hover = f"""
        background-color: color-mix(in srgb, {color} 50%, transparent) !important;
        border-color: color-mix(in srgb, {color} 82%, transparent) !important;
        """
    else:
        normal = f"""
        background-color: transparent !important;
        border-color: color-mix(in srgb, {color} 65%, transparent) !important;
        color: {color} !important;
        """
        hover = f"""
        background-color: color-mix(in srgb, {color} 18%, transparent) !important;
        border-color: color-mix(in srgb, {color} 82%, transparent) !important;
        color: {color} !important;
        """
    return f"""
    <style>
    .st-key-{key} button:not(:disabled) {{
        {normal}
    }}
    .st-key-{key} button:not(:disabled):hover {{
        {hover}
    }}
    </style>
    """


def _render_camera_row(s: CameraStatus) -> None:
    dot = _status_dot(
        "green" if s.detected else "gray",
        "detected" if s.detected else "no signal",
    )
    if s.detected:
        detail = f":green[detected] · {', '.join(s.live_views)}"
    else:
        detail = ":gray[no signal]"
    st.markdown(
        f"{dot} **{s.camera}**  \n{detail}", unsafe_allow_html=True
    )


@st.fragment(run_every="2s")
def _camera_status_rows() -> None:
    """Per-camera detection rows (live shm streams), refreshed periodically."""
    try:
        statuses = read_camera_statuses()
    except Exception as exc:  # noqa: BLE001 - broken camera conf -> compact, visible note
        st.warning(f"Camera config failed to compose: {exc}", icon="🛠️")
        return
    if not statuses:
        st.caption(":gray[No cameras configured.]")
        return
    for s in statuses:
        _render_camera_row(s)


def _parse_port(raw: str) -> tuple[int | None, str | None]:
    """Parse the eval port box into ``(port, error)``.

    Blank means "use the task's policy config" — ``(None, None)``. A non-blank
    value must be a valid TCP port or the launch is blocked with the error.
    """
    raw = (raw or "").strip()
    if not raw:
        return None, None
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        return None, f"port must be a number in 1–65535, got {raw!r}"
    return int(raw), None


def _launch(
    registry: _runner.RunRegistry, task: TaskInfo, phase: str, rig: str,
    policy: str | None = None, host: str | None = None, port: int | None = None,
    control_enabled: dict[str, bool] | None = None,
    switch: bool = False,
) -> None:
    """Launch (or ⇄ switch to) a run, surfacing a refusal inline."""
    try:
        registry.launch(
            task, phase, rig, policy=policy, host=host, port=port,
            control_enabled=control_enabled, switch=switch,
        )
    except RuntimeError as exc:
        st.error(str(exc), icon="⚠️")
        return
    st.rerun()


@st.fragment(run_every="2s")
def _render_active_run_stop(registry: _runner.RunRegistry) -> None:
    """Bottom-of-launch-controls Stop action for the current run.

    This fragment keeps the control responsive without refreshing the task,
    skill, and Eval selectors. A run transition triggers one full rerun so the
    launch buttons switch cleanly between launch and switch modes.
    """
    alert = registry.take_alert()
    if alert is not None:
        st.session_state["run_alert"] = alert
        st.rerun(scope="app")

    active = registry.active()
    marker = None if active is None else (active.run_id, active.status)
    marker_key = "_controls_active_run_seen"
    if marker_key in st.session_state and st.session_state[marker_key] != marker:
        st.session_state[marker_key] = marker
        st.rerun(scope="app")
    st.session_state[marker_key] = marker
    if active is None:
        return

    stopping = active.status == "stopping"
    if stopping:
        label = (
            "💾 Saving episode…"
            if active.phase in ("collection", "eval")
            else "Stopping…"
        )
    else:
        label = "■ Stop [S]" if active.phase == "collection" else "■ Stop"
    if st.button(
        label,
        key="collection_stop" if active.phase == "collection" else "run_stop",
        use_container_width=True,
        disabled=stopping,
        help=(
            "Stop the active run. An in-progress collection or eval episode is saved; "
            "video finalization can take a while."
        ),
    ):
        registry.stop_active()
        st.rerun(scope="app")


def _show_run_alert() -> None:
    """Surface a finished run once: a large log dialog or a success toast.

    The status fragment stashes the registry's one-shot alert in session state and
    triggers a full rerun; this (main flow) pops and renders it. Popping at render
    time means the next interaction dismisses it naturally — and a dialog closed
    via ✕ does not reopen. ``factr_control_alert`` is also consumed here as a
    migration path for an alert stashed by an older dashboard process.
    """
    alert = st.session_state.pop("run_alert", None)
    if alert is None:
        alert = st.session_state.pop("factr_control_alert", None)
    if not alert:
        return
    if alert.get("kind") == "info":
        st.toast(alert["detail"], icon="✅")
        return

    phase = str(alert.get("phase") or "run").replace("_", " ").title()

    @st.dialog(f"{phase} failed", width="large", icon="🚨")
    def _popup() -> None:
        st.error(alert["detail"], icon="⚠️")
        tail = alert.get("tail")
        if tail:
            st.caption("Recording-system log (newest lines at the bottom)")
            st.code(
                tail,
                language="text",
                wrap_lines=True,
                height=520,
            )
        if st.button("Close", use_container_width=True):
            st.rerun()

    _popup()


@st.fragment(run_every="2s")
def _run_status_panel(registry: _runner.RunRegistry) -> None:
    """Live view of the active run state and recording heartbeat.

    A fragment so the heartbeat / saving-state refresh without user interaction.
    When the registry reports a run ended (its one-shot alert), stash it and
    rerun the whole app — that re-enables the launch buttons and pops the alert.
    """
    alert = registry.take_alert()
    if alert is not None:
        # Run failures belong to a wide, scrollable modal. Routing every
        # collection failure into the narrow Leaders card hid long tracebacks
        # off-screen and incorrectly labelled recorder/schema errors as FACTR.
        st.session_state["run_alert"] = alert
        st.rerun(scope="app")
    view = registry.session_view()
    # The launch buttons/rig lock live OUTSIDE this fragment; when the session's
    # mode changes (starting→viewing, viewing→collection, …) rerun the whole app
    # so they follow without a user interaction.
    prev = st.session_state.get("_session_state_seen")
    if prev != view.state:
        st.session_state["_session_state_seen"] = view.state
        if prev is not None:
            st.rerun(scope="app")
    if view.message and _service_message_section(view.message) is None:
        st.warning(view.message, icon="⚠️")
    if view.pending:
        st.info(
            f"⇄ Switching to **{view.pending.get('phase') or '?'}** — the "
            "current run is stopping / the arms are winding down; the new run "
            "starts automatically.",
            icon="⏳",
        )
    active = registry.active()
    if active is None:
        if view.state == "viewing":
            st.info("👁 **Viewing** — arms live, read-only. Pick a task and launch.")
            if view.cameras_down:
                st.warning(
                    "Waiting on camera(s): **" + ", ".join(view.cameras_down) + "** — "
                    "retried automatically; launches are disabled until every rig "
                    "camera streams (replug/fix, or pick a rig without it).",
                    icon="📷",
                )
                for name in view.cameras_down:
                    if st.button(
                        f"↻ Retry {name} now", key=f"cam_retry::{name}",
                        help="Kill + respawn this camera node immediately (e.g. "
                             "right after a replug), instead of waiting out the "
                             "automatic retry pacing.",
                    ):
                        if registry.respawn_camera(name):
                            st.toast(f"Respawning {name}…", icon="🔁")
                        else:
                            st.warning("Session daemon not reachable.", icon="⚠️")
            if view.arms_down:
                st.warning(
                    "Waiting on arm(s): **" + ", ".join(view.arms_down) + "** — "
                    "reconnected automatically (back to read-only telemetry; "
                    "never auto-controlled); launches are disabled until the "
                    "arm publishes again.",
                    icon="🦾",
                )
        elif view.state == "starting":
            st.info("⏳ Session starting — arms and cameras coming up…")
        else:  # down (view.message above says why / whether it is retrying)
            st.error("Session daemon is not running.", icon="🛑")
            tail = registry.manager.log_tail()
            if tail:
                with st.expander("Session daemon log (tail)"):
                    st.code(tail, language="text")
        return
    st.success(f"**{active.phase.upper()}** · {active.task} · rig `{active.rig}`")
    st.caption(f"run `{active.run_id}` · started {active.started_wall}")
    cs = registry.collection_status()
    if cs is not None:
        if cs.state == "running":
            st.caption(
                f"{_status_dot('red', 'recording')} {cs.detail}",
                unsafe_allow_html=True,
            )
        elif cs.state == "saving":
            st.warning(cs.detail, icon="💾")
        elif cs.state == "exited-ok":
            st.caption(f"✅ {cs.detail}")
        else:  # exited-error (transient — the popup carries the details)
            st.error(cs.detail, icon="⚠️")
            if cs.error_tail:
                with st.expander("Recording log (tail)"):
                    st.code(cs.error_tail, language="text")


def _collection_keybinds() -> None:
    """Bind C/S for collection start/stop."""
    components.html(
        """
        <script>
        (() => {
          const host = window.parent;
          if (host.__dfcCollectionKeyHandler) {
            host.document.removeEventListener('keydown', host.__dfcCollectionKeyHandler);
          }
          const handler = (event) => {
            if (event.defaultPrevented || event.repeat || event.ctrlKey ||
                event.metaKey || event.altKey) return;
            const target = event.target;
            const tag = (target && target.tagName || '').toUpperCase();
            if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' ||
                (target && target.isContentEditable)) return;

            const key = event.key.toLowerCase();
            let button = null;
            if (key === 'c') {
              // Start-only: never turn C into an implicit run switch.
              const stop = host.document.querySelector(
                '.st-key-collection_stop button, .st-key-run_stop button'
              );
              if (stop) return;
              button = host.document.querySelector('.st-key-collection_launch button');
            } else if (key === 's') {
              button = host.document.querySelector('.st-key-collection_stop button');
            }
            if (!button || button.disabled) return;
            event.preventDefault();
            button.click();
          };
          host.__dfcCollectionKeyHandler = handler;
          host.document.addEventListener('keydown', handler);
        })();
        </script>
        """,
        height=0,
        width=0,
    )


def _render_status(registry: _runner.RunRegistry) -> None:
    """Compact follower, leader, and camera status cards."""
    view = registry.session_view()
    follower_status, leader_status, camera_status = st.columns(
        3, gap="small", vertical_alignment="top"
    )
    with follower_status:
        with st.container(border=True):
            with st.container(
                horizontal=True, horizontal_alignment="left",
                vertical_alignment="center", gap="small",
            ):
                st.markdown("#### Followers", width="content")
                _restart_service_button(
                    registry, service="followers", key="restart_follower_services"
                )
            if view.message and _service_message_section(view.message) == "arms":
                st.info(view.message)
            _arm_status_rows(registry)
    with leader_status:
        with st.container(border=True, key="factr_status_section"):
            with st.container(
                horizontal=True, horizontal_alignment="left",
                vertical_alignment="center", gap="small",
            ):
                st.markdown("#### Leaders", width="content")
                _restart_service_button(
                    registry, service="leaders", key="restart_factr_services"
                )
            if view.message and _service_message_section(view.message) == "factr":
                st.info(view.message)
            _leader_status_rows(registry)
    with camera_status:
        with st.container(border=True):
            with st.container(
                horizontal=True, horizontal_alignment="left",
                vertical_alignment="center", gap="small",
            ):
                st.markdown("#### Cameras", width="content")
                _restart_service_button(
                    registry, service="cameras", key="restart_camera_services"
                )
            if view.message and _service_message_section(view.message) == "cameras":
                st.info(view.message)
            _camera_status_rows()


def _render_mode_status(registry: _runner.RunRegistry) -> None:
    """Current session mode and run history, below the platform controls."""
    _run_status_panel(registry)

    history = registry.history()
    if history:
        with st.expander(f"History ({len(history)})"):
            for record in reversed(history):
                st.text(
                    f"{record.started_wall}  {record.phase:<10} "
                    f"{record.task:<14} {record.status}"
                )


def _service_message_section(message: str) -> str | None:
    """Route hardware-service messages to their owning status card."""
    text = message.lower()
    if "control error" in text or "dropped out of control" in text:
        return "factr"
    if "factr" in text or "grav comp" in text or "leader" in text:
        return "factr"
    if "camera" in text:
        return "cameras"
    if "arm" in text:
        return "arms"
    return None


def _restart_service_group(
    registry: _runner.RunRegistry, service: str
) -> tuple[bool, str]:
    """Restart one hardware group without tearing down the session daemon."""
    if registry.session_view().run_active:
        return False, "A run is active — stop it before restarting services."

    if service == "followers":
        sides = [arm.side for arm in discover_arms()]
        if not sides:
            return True, "No follower arms are configured."
        results = [registry.reconnect_arm(side) for side in sides]
        ok = all(results)
        return (
            ok,
            "Follower arm services are reconnecting."
            if ok else "The session daemon could not restart every follower arm.",
        )

    if service == "cameras":
        names = sorted({f"zed:{view.camera}" for view in discover_camera_views()})
        if not names:
            return True, "No cameras are configured."
        results = [registry.respawn_camera(name) for name in names]
        ok = all(results)
        return (
            ok,
            "Camera services are respawning."
            if ok else "The session daemon could not restart every camera.",
        )

    if service == "leaders":
        if registry.session_view().factr_servers is None:
            return False, "FACTR services are not managed by this session."
        ok = registry.restart_factr_servers()
        return (
            ok,
            "Leader services are restarting; they will de-energize first."
            if ok else "The session daemon could not restart the leader services.",
        )

    raise ValueError(f"unknown service group {service!r}")


def _restart_service_button(
    registry: _runner.RunRegistry, *, service: str, key: str
) -> None:
    """Render one section-local restart button with a contained blast radius."""
    descriptions = {
        "followers": "Reconnect only the configured follower arm nodes.",
        "leaders": (
            "Gracefully de-energize and restart only the managed FACTR leader "
            "services."
        ),
        "cameras": "Kill and respawn only the configured camera nodes.",
    }
    if st.button(
        "↻",
        key=key,
        type="secondary",
        disabled=registry.session_view().run_active,
        help=descriptions[service] + " Disabled while a run is active.",
    ):
        try:
            ok, message = _restart_service_group(registry, service)
        except Exception as exc:  # noqa: BLE001 - surface config/daemon failures
            st.error(f"Could not restart {service}: {exc}", icon="🛑")
        else:
            if ok:
                st.toast(message, icon="🔄")
            else:
                st.warning(message, icon="⚠️")
        st.rerun()


def _render_logs_tab(registry: _runner.RunRegistry) -> None:
    """Swap among the live daemon, managed FACTR, and historical run logs.

    Dashboard-launched runs all share one log for the daemon's lifetime (it never
    runs a fresh Hydra job — see :func:`~.logs.live_daemon_log`); that entry is
    listed first (and selected by default) since it is the one still growing. Past
    runs launched straight from the CLI each wrote their own ``system.log`` under
    Hydra's ``outputs/<timestamp>/`` and are listed newest-first after it.
    Managed FACTR leader/API logs are sourced from the live session state and
    appear in the same picker. Follow tails the selected file live; only
    :func:`_log_tail_view` reruns on the follow tick.
    """
    view = registry.session_view()
    live = _logs.live_daemon_log(view.log_path)
    factr = _logs.factr_logs(view.factr_servers)
    # The live daemon's session.log now lives under the outputs root, so
    # discover_logs() also finds it — drop that copy so it appears once.
    past = [f for f in _logs.discover_logs() if live is None or f.path != live.path]
    files = ([live] if live is not None else []) + factr + past
    top = st.columns([3, 1])
    if top[1].button(
        "🔄 Refresh",
        use_container_width=True,
        help="Re-scan for the live daemon, managed FACTR, and past run logs.",
    ):
        st.rerun()
    if not files:
        st.info(
            f"No logs yet. Launch the dashboard services or a run, or run "
            f"`dual-flexiv-control` from the CLI (writes under `{_logs.outputs_root()}`)."
        )
        return

    def _label(f: _logs.LogFile) -> str:
        prefix = {"daemon": "LIVE · ", "factr": "FACTR · ", "run": ""}.get(
            f.source, ""
        )
        return f"{prefix}{f.name}  ·  {_logs.human_size(f.size_bytes)}"

    by_name = {_label(f): f for f in files}
    label = top[0].selectbox(
        "Log source", list(by_name), key="log_sel",
        help="LIVE = live session daemon; FACTR = managed leader/API service; "
             "unmarked entries are past CLI runs.",
    )
    selected = by_name[label]
    st.caption(f"`{selected.path}`")
    follow = st.checkbox(
        "Follow (auto-refresh tail)", value=True, key="log_follow",
        help="Re-read the tail every 2s so a running system's log streams live.",
    )
    _log_tail_view(selected.path, follow)


def _render_log_code(path) -> None:
    # Fixed-height container -> the full tail scrolls inside a capped box.
    with st.container(height=600):
        st.code(_logs.read_tail(path), language="text")


@st.fragment(run_every=LOG_REFRESH)
def _log_tail_view_following(path) -> None:
    _render_log_code(path)


def _log_tail_view(path, follow: bool) -> None:
    """Render the log tail, auto-refreshing only when ``follow`` is on."""
    if follow:
        _log_tail_view_following(path)
    else:
        _render_log_code(path)


def _render_camera_tab(views: list[CameraView]) -> None:
    if not views:
        st.info("No cameras configured (none found in `conf/camera`).")
        return
    by_key = {v.key: v for v in views}
    st.selectbox(
        "Camera", list(by_key), key="camera_key",
        help="Live view from the selected camera stream (cam/<camera>/<view>).",
    )
    _camera_feed(by_key)


@st.fragment(run_every=CAMERA_REFRESH)
def _camera_feed(by_key: dict[str, CameraView]) -> None:
    """Auto-refreshing image for the selected camera (only this fragment reruns).

    A camera that is not producing reads as **missing** (nothing is fabricated), so
    it is surfaced as an error rather than an animated placeholder.
    """
    key = st.session_state.get("camera_key") or next(iter(by_key))
    view = by_key.get(key)
    if view is None:
        return
    frame, source = get_frame(view)
    if source != "live" or frame is None:
        st.error(
            f"No live frame for `{view.key}` — this camera is not producing. "
            "The session streams cameras continuously; check the camera / ZED "
            "connection (or whether the session is up).",
            icon="⚠️",
        )
        st.caption(
            f"`{view.key}` · {view.width}×{view.height} · "
            f"{_status_dot('gray', 'no signal')} no signal",
            unsafe_allow_html=True,
        )
        return
    st.image(frame, width="stretch")
    st.caption(
        f"`{view.key}` · {view.width}×{view.height} · "
        f"{_status_dot('green', 'live')} live",
        unsafe_allow_html=True,
    )


@st.fragment(run_every="0.5s")
def _depth_overlay_feed(camera: str) -> None:
    """Deprecated no-op: RGB-D is consumed inside the Viser stream process."""
    del camera


def _render_skill_bar(registry: _runner.RunRegistry) -> None:
    """Compact sidebar controls for taught-skill management and replay.

    Repeat launches a ``skill`` run through the session daemon — the same
    lifecycle as Collection/Eval (arms get the skill coefficients, the skill
    consumer streams the trajectory, Stop lives in the status panel), so all the
    usual guardrails apply. A skill run needs no cameras, so the only gate is an
    idle (viewing) session. Skills are taught from the **Storage** tab: each
    episode row has a 🎓 Teach button beside ▶ replay.
    """
    view = registry.session_view()
    infos = _skills.discover()
    if not infos:
        empty = st.columns(
            CONTROL_ROW_COLUMNS, gap="small", vertical_alignment="center"
        )
        empty[0].markdown(
            '<h4 class="dfc-inline-control-label">Skill</h4>',
            unsafe_allow_html=True,
        )
        empty[1].selectbox(
            "Skill", [], key="skill_sel_empty", index=None,
            placeholder="No skills available",
            label_visibility="collapsed",
            disabled=True,
            help="Use 🎓 Teach on an episode in Storage to create a skill.",
        )
        return
    by_name = {s.name: s for s in infos}
    # A completed rename re-selects the new name; the widget's state can only be
    # written BEFORE the selectbox is instantiated, so it is staged on rerun.
    staged = st.session_state.pop("_skill_sel_next", None)
    if staged in by_name:
        st.session_state["skill_sel_optional"] = staged
    actions = st.columns(
        CONTROL_ROW_COLUMNS, gap="small", vertical_alignment="center"
    )
    actions[0].markdown(
        '<h4 class="dfc-inline-control-label">Skill</h4>',
        unsafe_allow_html=True,
    )
    selected = actions[1].selectbox(
        "Skill", list(by_name), key="skill_sel_optional", index=None,
        placeholder="Select a skill…", label_visibility="collapsed",
        help="Taught skills (files under the skills root, `skill.root`). Teach "
             "new ones from a replayed episode in the Storage tab.",
    )
    info = by_name.get(selected)
    if info is None:
        st.session_state.pop("skill_rename_pending", None)
        st.session_state.pop("skill_delete_pending", None)
        return
    launchable = view.state == "viewing"
    if actions[2].button(
        "▶ Repeat", key="repeat_launch", type="primary",
        use_container_width=True, disabled=not launchable,
        help="Retrace this skill on the live arm(s): move to its start pose, then "
             "replay the taught joint trajectory. Stop from the status panel.",
    ):
        try:
            registry.launch_skill(info.name, _arms.active_rig() or "")
        except RuntimeError as exc:
            st.error(str(exc), icon="⚠️")
        else:
            st.rerun()
    if actions[3].button(
        "✏️", key="skill_ren", use_container_width=True, help="Rename this skill."
    ):
        st.session_state["skill_rename_pending"] = info.name
        st.session_state.pop("skill_delete_pending", None)
    if actions[4].button(
        "🗑️", key="skill_del", use_container_width=True, help="Delete this skill."
    ):
        st.session_state["skill_delete_pending"] = info.name
        st.session_state.pop("skill_rename_pending", None)

    src = info.source or {}
    origin = ""
    if src.get("repo_id") and src.get("episode_index") is not None:
        origin = f" · from `{src['repo_id']}` #{src['episode_index']}"
    st.caption(
        f"🎓 `{info.name}` · {info.frames} frames · {info.duration_s:.1f}s @ "
        f"{info.fps:g} fps · arms: {', '.join(info.sides)}{origin}"
        + (f" · taught {info.created}" if info.created else "")
    )

    renaming = st.session_state.get("skill_rename_pending")
    if renaming and renaming in by_name:
        # Per-skill widget key: reopening the row for a different skill never
        # inherits a previous rename's half-typed text.
        st.markdown(f"Rename `{renaming}` to:")
        new_name = st.text_input(
            "New skill name", value=renaming, key=f"skill_rename_to::{renaming}",
            label_visibility="collapsed",
            help="New file stem (letters, digits, '.', '_', '-'). Refuses a name "
                 "that already exists.",
        )
        rename_actions = st.columns(2)
        if rename_actions[0].button(
            "✓ Rename", type="primary", use_container_width=True
        ):
            try:
                _skills.rename(renaming, (new_name or "").strip())
            except Exception as exc:  # noqa: BLE001 - report, don't crash the page
                st.error(f"Rename failed: {exc}")
            else:
                st.session_state.pop("skill_rename_pending", None)
                st.session_state["_skill_sel_next"] = (new_name or "").strip()
                st.toast(f"Renamed `{renaming}` → `{(new_name or '').strip()}`.", icon="✏️")
                st.rerun()
        if rename_actions[1].button(
            "Cancel", use_container_width=True, key="skill_ren_cancel"
        ):
            st.session_state.pop("skill_rename_pending", None)
            st.rerun()
    elif renaming:  # the pending skill vanished (renamed/deleted elsewhere)
        st.session_state.pop("skill_rename_pending", None)

    pending = st.session_state.get("skill_delete_pending")
    if pending and pending in by_name:
        st.error(f"Delete skill `{pending}`? This cannot be undone.")
        delete_actions = st.columns(2)
        if delete_actions[0].button(
            "✓ Confirm", type="primary", use_container_width=True
        ):
            _skills.delete(pending)
            st.session_state.pop("skill_delete_pending", None)
            st.toast(f"Deleted skill `{pending}`.", icon="🗑️")
            st.rerun()
        if delete_actions[1].button("Cancel", use_container_width=True):
            st.session_state.pop("skill_delete_pending", None)
            st.rerun()
    elif pending:  # the pending skill vanished (deleted elsewhere) — drop the gate
        st.session_state.pop("skill_delete_pending", None)


@st.fragment(run_every="2s")
def _robot_data_status() -> None:
    """Metrics-tab banner: warn about arms with no live measured ``q``.

    Such arms are drawn red and held still in the 3D robot scene (see
    :func:`~.robot_view.update_poses`); this is the accompanying text message.
    """
    from dual_flexiv_control.dashboard.arms import read_live_joint_positions

    missing = [a.name for a in discover_arms() if read_live_joint_positions(a.side) is None]
    if missing:
        st.warning(
            "No live joint data for **" + ", ".join(missing) + "** — shown in red and "
            "held still (control boxes off, or the system isn't publishing `<side>/q`).",
            icon="⚠️",
        )
    else:
        st.caption(
            f"{_status_dot('green', 'live')} Live joint data streaming for all arms.",
            unsafe_allow_html=True,
        )


def _sel_key(repo_id: str, index: int) -> str:
    return f"stor_sel::{repo_id}::{index}"


def _clear_selection(repo_id: str) -> None:
    prefix = f"stor_sel::{repo_id}::"
    for key in [k for k in st.session_state if k.startswith(prefix)]:
        del st.session_state[key]


def _selected_indices(repo_id: str, episodes) -> list[int]:
    return [e.index for e in episodes if st.session_state.get(_sel_key(repo_id, e.index))]


def _do_delete(ds, indices: list[int] | None) -> None:
    """Delete episodes (or the whole dataset if ``indices`` is None), then rerun."""
    try:
        if indices is None:
            _storage.delete_dataset(ds)
            msg = f"Removed dataset `{ds.repo_id}`."
        else:
            result = _storage.delete_episodes(ds, indices)
            msg = (
                f"Removed dataset `{ds.repo_id}`."
                if result == "dataset-removed"
                else f"Deleted {len(indices)} episode(s) from `{ds.repo_id}`; re-indexed."
            )
    except Exception as exc:  # noqa: BLE001 - report, don't crash the page
        st.error(f"Delete failed: {exc}")
        return
    _clear_selection(ds.repo_id)
    st.session_state.pop("stor_pending", None)
    # Deleting from THIS dataset re-indexes its episodes, so an open replay of it now
    # points at a different (or missing) episode — drop it so it reloads on the next ▶.
    # A replay of a *different* dataset is unaffected, so leave it alone.
    open_replay = st.session_state.get("replay_target")
    if open_replay and open_replay[0] == ds.repo_id:
        st.session_state.pop("replay_target", None)
        st.session_state.pop("replay_logged", None)
    st.toast(msg, icon="🗑️")
    st.rerun()


def _render_delete_dataset_button(ds) -> None:
    """A 'delete entire dataset' control (used for empty/corrupt datasets)."""
    if st.button(
        "🗑️ Delete entire dataset", type="primary", use_container_width=True,
        key=f"stor_delds::{ds.repo_id}",
    ):
        st.session_state["stor_pending"] = {"repo_id": ds.repo_id, "whole": True}
        st.rerun()


def _calib_offsets(side: str) -> list[float]:
    """The in-progress offsets for ``side``, seeded from config on first use."""
    key = f"calib_offsets::{side}"
    if key not in st.session_state:
        st.session_state[key] = _calibration.initial_offsets(side)
    return st.session_state[key]


def _calib_flips(side: str) -> set[int]:
    """The in-progress sign-flip joint set for ``side``, seeded from config on first use."""
    key = f"calib_flips::{side}"
    if key not in st.session_state:
        st.session_state[key] = set(_calibration.current_convention(side).sign_flip_joints)
    return st.session_state[key]


def _calib_gripper(side: str):
    """(open, closed) raw gripper endpoints for ``side``, seeded from config; None until set."""
    conv = _calibration.current_convention(side)
    ok, ck = f"calib_grip_open::{side}", f"calib_grip_closed::{side}"
    if ok not in st.session_state:
        st.session_state[ok] = conv.gripper_open
    if ck not in st.session_state:
        st.session_state[ck] = conv.gripper_closed
    return st.session_state[ok], st.session_state[ck]


def _render_calibration_controls() -> None:
    """Measure a leader convention from the swappable calibration control pane.

    Primary flow: move the leader into each reference pose, capture a sample there,
    and solve the convention by circular least squares. A per-joint fine-tune
    (straighten one link, capture it; ``offset =
    wrap(-degrees(leader_joint))``) remains available in an expander.
    """
    sides = _calibration.configured_leader_sides()
    if not sides:
        _robot.clear_calibration_targets()
        st.info("No FACTR leader is configured for the active rig — nothing to calibrate.")
        return
    if _arms.runtime_is_sim():
        st.warning(
            "`runtime.sim` is on — leader positions are a synthetic sinusoid, so "
            "captured offsets are meaningless. Calibrate against real hardware.",
            icon="⚠️",
        )

    side = sides[0] if len(sides) == 1 else st.selectbox(
        "Leader to calibrate", sides, format_func=str.capitalize, key="calib_side"
    )
    offsets = _calib_offsets(side)
    flips = _calib_flips(side)
    grip_open, grip_closed = _calib_gripper(side)
    done = st.session_state.setdefault(f"calib_done::{side}", {})  # joint -> captured_deg
    poses = _calibration.reference_poses(side)
    samples = st.session_state.setdefault(f"calib_samples::{side}", {})  # pose name -> deg
    model_home_raw = st.session_state.get(f"calib_model_home_raw::{side}")
    model_home_fit = None
    model_home_error = None
    if model_home_raw is not None:
        try:
            model_home_fit = _calibration.solve_model_home(
                model_home_raw,
                offsets,
                sorted(flips),
                _calibration.current_model_signs(side),
                _calibration.factr_model_home(side),
            )
        except Exception as exc:  # noqa: BLE001 - show stale/malformed capture in UI
            model_home_error = str(exc)

    with st.container():
        st.caption(
            "Move the leader into each reference pose described below, "
            f"**Capture** it, then **Solve** for offsets + sign flips. "
            f"**{len(samples)}/{len(poses)}** poses captured."
        )
        names = [p.name for p in poses]
        sel = st.radio(
            "Reference pose", names, key=f"calib_pose::{side}",
            format_func=lambda n: ("✅ " if n in samples else "⬜ ") + n,
            label_visibility="collapsed",
        )
        pose = poses[names.index(sel)]
        st.caption(pose.hint)
        st.caption("targets: " + " · ".join(f"J{i}`{v:+.0f}°`" for i, v in enumerate(pose.q_deg)))
        _robot.show_calibration_target(
            side, [math.radians(v) for v in pose.q_deg]
        )
        b0, b1, b2 = st.columns([1, 1, 1])
        if b0.button("📸 Capture", key=f"calib_pcap::{side}", use_container_width=True,
                     help=f"Record the leader while it holds “{pose.name}”."):
            try:
                samples[pose.name] = _calibration.read_leader_arm_deg(side)
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                st.error(f"Could not read the {side} leader: {exc}", icon="🛑")
        if b1.button("🧮 Solve", key=f"calib_solve::{side}", use_container_width=True,
                     disabled=len(samples) < 2,
                     help="Fit offsets AND sign flips to the captured samples (needs 2+ "
                     "poses; capturing all of them gives every joint sign coverage)."):
            try:
                fit = _calibration.solve_pose_samples(side, samples)
                st.session_state[f"calib_offsets::{side}"] = [round(v, 2) for v in fit.offsets_deg]
                st.session_state[f"calib_flips::{side}"] = set(fit.sign_flip_joints)
                st.session_state[f"calib_fit::{side}"] = fit
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                st.error(f"Solve failed: {exc}", icon="🛑")
        if b2.button("🗑 Clear", key=f"calib_pclear::{side}", use_container_width=True,
                     help="Drop the captured pose samples (keeps the current offsets/flips)."):
            st.session_state[f"calib_samples::{side}"] = {}
            st.session_state.pop(f"calib_fit::{side}", None)
            st.session_state.pop(f"calib_model_home_raw::{side}", None)
            st.rerun()

        fit = st.session_state.get(f"calib_fit::{side}")
        if fit is not None:
            rows = [f"Solved from **{fit.n_samples}** poses:", ""]
            for j, (off, res) in enumerate(zip(fit.offsets_deg, fit.residuals_deg)):
                warn = res > _calibration.RESIDUAL_WARN_DEG
                rows.append(
                    ("⚠️" if warn else "✅") + f" **J{j}** offset `{off:+.2f}°`"
                    + (" · ↔" if j in fit.sign_flip_joints else "")
                    + f" · rms `{res:.2f}°`"
                    + (" · sign kept from config" if j in fit.ambiguous_joints else "")
                )
            st.markdown("  \n".join(rows))
            if any(r > _calibration.RESIDUAL_WARN_DEG for r in fit.residuals_deg):
                st.warning(
                    "High residual on a flagged joint — one of its poses was likely "
                    "mis-struck. Re-capture that pose and solve again.",
                    icon="⚠️",
                )

        with st.expander("Per-joint fine-tune (straighten one link at a time)"):
            st.caption(
                f"Straighten one link at a time: **Capture** its offset, **Flip** its sign "
                f"if its mapped direction is inverted. "
                f"**{len(done)}/{len(offsets)}** joints captured."
            )
            for j in range(len(offsets)):
                c0, c1, c2 = st.columns([3, 1, 1])
                captured = j in done
                mark = "✅" if captured else "⬜"
                flipped = j in flips
                c0.markdown(
                    f"{mark} **J{j}** · offset `{offsets[j]:+.2f}°`"
                    + (" · ↔" if flipped else "")
                    + (f" · straight@`{done[j]:+.2f}°`" if captured else "")
                )
                if c1.button("📸", key=f"calib_cap::{side}::{j}", help=f"Capture J{j} offset",
                             use_container_width=True):
                    try:
                        cap = _calibration.capture_joint(side, j)
                        offsets[j] = cap.offset_deg
                        done[j] = cap.captured_deg
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                        st.error(f"Could not read the {side} leader: {exc}", icon="🛑")
                if c2.button("↔", key=f"calib_flip::{side}::{j}",
                             type="primary" if flipped else "secondary",
                             help=f"Toggle sign flip for J{j}", use_container_width=True):
                    flips.discard(j) if flipped else flips.add(j)
                    st.rerun()

        st.divider()
        st.markdown("**FACTR gravity-model home**")
        target_home = _calibration.factr_model_home(side)
        st.caption(
            "Physically place the leader at FACTR's model home (J4 ≈ +90°, every "
            "other joint at zero), then capture. The capture uses the current "
            "offsets/signs; if you solve later, the model-home result is recomputed. "
            "This measures `home_q_rad`; FACTR derives the zero offset from its "
            "authoritative model-home target at launch."
        )
        st.caption(
            "model target: "
            + " · ".join(f"J{i}`{math.degrees(v):+.1f}°`" for i, v in enumerate(target_home))
        )
        if st.button(
            "📐 Capture FACTR model home",
            key=f"calib_model_home::{side}",
            use_container_width=True,
            help="Hold the physical leader at the FACTR URDF/gravity-model home and "
                 "capture it using the current calibration values.",
        ):
            try:
                raw, _model_fit = _calibration.capture_model_home(
                    side, offsets, sorted(flips)
                )
                st.session_state[f"calib_model_home_raw::{side}"] = raw
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                st.error(f"Could not capture the {side} model home: {exc}", icon="🛑")
        if model_home_fit is not None:
            st.success("FACTR model home captured; its transform will be saved with this leader.")
            st.caption(
                "measured DFC home: "
                + " · ".join(
                    f"J{i}`{math.degrees(v):+.2f}°`"
                    for i, v in enumerate(model_home_fit.home_q_rad)
                )
            )
            st.caption(
                "derived model offsets (audit only; not saved): "
                + " · ".join(
                    f"J{i}`{math.degrees(v):+.2f}°`"
                    for i, v in enumerate(model_home_fit.derived_offset_rad)
                )
            )
        elif model_home_error:
            st.error(f"Stored FACTR model-home capture is invalid: {model_home_error}", icon="🛑")
        else:
            st.info("Capture the FACTR model home using the current values; solve the pose set before Save.")

        st.divider()
        st.markdown("**Gripper** — record the raw trigger reading at each extreme:")
        g0, g1 = st.columns(2)
        if g0.button("📗 Record open", key=f"calib_gopen::{side}", use_container_width=True,
                     help="Capture the raw gripper value at the FULLY OPEN trigger (maps to 0.0)."):
            try:
                st.session_state[f"calib_grip_open::{side}"] = _calibration.read_gripper(side)
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                st.error(f"Could not read the {side} gripper: {exc}", icon="🛑")
        if g1.button("📕 Record closed", key=f"calib_gclosed::{side}", use_container_width=True,
                     help="Capture the raw gripper value at the FULLY CLOSED trigger (maps to 1.0)."):
            try:
                st.session_state[f"calib_grip_closed::{side}"] = _calibration.read_gripper(side)
                st.rerun()
            except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
                st.error(f"Could not read the {side} gripper: {exc}", icon="🛑")
        o_txt = f"`{grip_open:+.4f}`" if grip_open is not None else "—"
        c_txt = f"`{grip_closed:+.4f}`" if grip_closed is not None else "—"
        st.caption(f"open {o_txt} · closed {c_txt} rad (raw servo)")
        preview = _calibration.gripper_preview(grip_open, grip_closed)
        if preview:
            st.caption("normalizes: " + " · ".join(f"{lab}→{frac:.2f}" for lab, _raw, frac in preview))
        elif grip_open is not None and grip_closed is not None:
            st.caption("⚠️ open and closed are equal — move the trigger between captures.")

        st.divider()
        if st.button("↺ Reset to config", key=f"calib_reset::{side}"):
            conv = _calibration.current_convention(side)
            st.session_state[f"calib_offsets::{side}"] = _calibration.initial_offsets(side)
            st.session_state[f"calib_flips::{side}"] = set(conv.sign_flip_joints)
            st.session_state[f"calib_grip_open::{side}"] = conv.gripper_open
            st.session_state[f"calib_grip_closed::{side}"] = conv.gripper_closed
            st.session_state[f"calib_done::{side}"] = {}
            st.session_state[f"calib_samples::{side}"] = {}
            st.session_state.pop(f"calib_fit::{side}", None)
            st.session_state.pop(f"calib_model_home_raw::{side}", None)
            st.rerun()

        flips_sorted = sorted(flips)
        st.info(
            "Calibration is DFC leader-owned. Save writes directly to the active "
            "`conf/factr/*.yaml`; reset services afterward to relaunch FACTR with it."
        )
        if st.button(
            "💾 Save complete leader calibration",
            key=f"calib_save::{side}",
            type="primary",
            disabled=fit is None or model_home_fit is None,
        ):
            try:
                path = _calibration.apply_to_leader(
                    side,
                    offsets,
                    flips_sorted,
                    gripper_open=grip_open,
                    gripper_closed=grip_closed,
                    model_home=model_home_fit,
                )
                _arms.reset()
                _calibration.reset()
                st.success(
                    f"Saved the complete `leaders.{side}` calibration to `{path}`."
                )
            except Exception as exc:  # noqa: BLE001 - surface write/validation errors
                st.error(f"Could not save calibration: {exc}", icon="🛑")
        with st.expander("Preview / copy the config"):
            st.code(
                _calibration.format_yaml(
                    side,
                    offsets,
                    flips_sorted,
                    grip_open,
                    grip_closed,
                    model_home_fit,
                ),
                language="yaml",
            )

def _render_storage_tab(registry: _runner.RunRegistry) -> None:
    root = _storage.collection_root()
    if st.button("🔄 Refresh", help="Re-scan the recording root for datasets."):
        _storage.reset()
        st.rerun()

    datasets = _storage.discover_datasets(root)
    if not datasets:
        st.info(f"No datasets recorded yet under `{root}`.")
        return

    # Reading a dataset being appended would race its writer.
    active = registry.active()
    recording_locked = active is not None and active.phase in ("collection", "eval")
    ds = _render_storage_dataset_selector(datasets)
    dataset_label = "evaluation" if ds.kind == "eval" else "demonstration"
    st.caption(
        f"{dataset_label.title()} dataset · `{ds.path}` · {ds.num_episodes} episodes · "
        f"{ds.num_frames} frames · "
        f"{_storage.human_size(ds.size_bytes)}"
    )
    training_job = _training.status(ds.repo_id)
    training_locked = training_job is not None and training_job.running
    locked = recording_locked or training_locked
    # A run may be appending to a dataset right now; editing it then
    # would corrupt the in-flight write. Block deletion while a run is active.
    if recording_locked:
        st.warning(
            "A recording run is active — stop it before deleting episodes "
            "(deleting mid-write would corrupt the dataset).",
            icon="⚠️",
        )
    elif training_locked:
        st.warning(
            "Policy training is reading this dataset — deletion is disabled until "
            "the training process exits.",
            icon="⚠️",
        )

    # -- confirmation gate (destructive) --------------------------------------
    pending = st.session_state.get("stor_pending")
    if pending and pending.get("repo_id") == ds.repo_id:
        whole = pending.get("whole", False)
        idxs = pending.get("indices")
        if whole or (idxs is not None and len(idxs) >= ds.num_episodes):
            target = "the **entire dataset**"
        else:
            target = f"**{len(idxs)} episode(s)**: {idxs}"
        st.error(f"Delete {target}? This cannot be undone.")
        cc = st.columns(2)
        if cc[0].button("✓ Confirm delete", type="primary", use_container_width=True):
            _do_delete(ds, None if whole else idxs)
        if cc[1].button("Cancel", use_container_width=True):
            st.session_state.pop("stor_pending", None)
            st.rerun()

    # An empty (nothing committed) or unreadable (corrupt) dataset can't be listed
    # per-episode — offer a whole-dataset delete so it can be cleaned up.
    if ds.num_episodes <= 0:
        st.info("This dataset has no committed episodes (an empty or interrupted run).")
        if not locked:
            _render_delete_dataset_button(ds)
        return
    try:
        episodes = _storage.list_episodes(ds)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read episodes: {exc}")
        if not locked:
            _render_delete_dataset_button(ds)
        return

    download_server = None
    if any(e.videos for e in episodes):
        try:
            download_server = _download_server()
        except Exception as exc:  # noqa: BLE001 - downloads should not hide Storage
            st.warning(f"Video downloads are unavailable: {exc}", icon="⚠️")

    selected = _selected_indices(ds.repo_id, episodes)

    # -- bulk action bar ------------------------------------------------------
    bar = st.columns([1, 1, 2])
    if bar[0].button("Select all", use_container_width=True, disabled=locked):
        for e in episodes:
            st.session_state[_sel_key(ds.repo_id, e.index)] = True
        st.rerun()
    if bar[1].button("Clear", use_container_width=True, disabled=locked or not selected):
        _clear_selection(ds.repo_id)
        st.rerun()
    if bar[2].button(
        f"🗑️ Delete selected ({len(selected)})",
        type="primary",
        use_container_width=True,
        disabled=locked or not selected,
    ):
        st.session_state["stor_pending"] = {"repo_id": ds.repo_id, "indices": selected}
        st.rerun()

    st.divider()

    # -- per-episode rows: checkbox · info · replay · delete ------------------
    header = st.columns([0.6, 5, 0.8, 0.8, 0.8])
    header[0].caption("Sel")
    header[1].caption("Episode")
    header[2].caption("Replay")
    header[3].caption("Teach")
    header[4].caption("Delete")
    # key -> a stable `st-key-stor_rows` class, the hook _PAGE_CSS uses to
    # enlarge these rows' icon buttons without touching buttons elsewhere.
    with st.container(height=420, key="stor_rows"):
        for e in episodes:
            row = st.columns([0.6, 5, 0.8, 0.8, 0.8])
            row[0].checkbox(
                "select",
                key=_sel_key(ds.repo_id, e.index),
                label_visibility="collapsed",
                disabled=locked,
            )
            task = (e.tasks[0] if e.tasks else "—")
            details = (
                f"**#{e.index}** · {e.length} frames · {e.duration_s:.1f}s  \n"
                f":gray[{task}]"
            )
            if ds.kind == "eval" and e.metadata:
                policy_meta = e.metadata.get("policy", {})
                rollout = e.metadata.get("rollout", {})
                metrics = e.metadata.get("metrics", {})
                policy_name = policy_meta.get("name", "unknown policy")
                control_kind = policy_meta.get("control_kind", "unknown control")
                status = "complete" if rollout.get("completed") else "partial"
                metric_text = ""
                if "success" in metrics:
                    metric_text = f" · success {metrics['success']}"
                details += (
                    f"  \n:gray[Eval · {policy_name} · {control_kind} · {status}"
                    f"{metric_text}]"
                )
            if download_server is not None and e.videos:
                links = []
                for video in e.videos:
                    url = _browser_url(
                        download_server.register(
                            video.path,
                            video.filename,
                            content_type="video/mp4",
                        )
                    )
                    label = video.label.replace("_", " ")
                    links.append(
                        f"[⬇ {label} MP4 · {_storage.human_size(video.size_bytes)}]({url})"
                    )
                details += "  \n" + " · ".join(links)
            row[1].markdown(details)
            if row[2].button("▶", key=f"stor_play::{ds.repo_id}::{e.index}",
                             help="Replay this episode (3D arms + cameras + plots)."):
                _select_replay_episode(ds.repo_id, e.index)
                st.rerun()
            if row[3].button("🎓", key=f"stor_teach::{ds.repo_id}::{e.index}",
                             disabled=locked or ds.kind == "eval",
                             help="Teach: save this episode's measured trajectory as "
                                  "a skill — available for demonstration datasets."):
                _teach_episode(ds, e.index)
            if row[4].button("🗑️", key=f"stor_del::{ds.repo_id}::{e.index}", disabled=locked):
                st.session_state["stor_pending"] = {
                    "repo_id": ds.repo_id, "indices": [e.index]
                }
                st.rerun()

    _render_replay_panel(ds)


def _render_storage_dataset_selector(datasets):
    """Select the dataset whose episodes Storage displays."""
    by_id = {dataset.repo_id: dataset for dataset in datasets}
    selected = st.selectbox(
        "Dataset",
        list(by_id),
        key="storage_ds",
        format_func=lambda repo_id: (
            f"Eval · {repo_id}" if by_id[repo_id].kind == "eval"
            else f"Demos · {repo_id}"
        ),
    )
    return by_id[selected]


def _render_policy_learning_panel(ds, registry: _runner.RunRegistry) -> None:
    """Configure and launch a job for the selected training dataset."""
    policy_by_label = {policy.label: policy for policy in _training.BASE_POLICIES}
    selected_policy = st.selectbox(
        "Base policy",
        list(policy_by_label),
        key="learning_base_policy",
    )
    policy = policy_by_label[selected_policy]
    defaults = _training.default_config(policy.key)
    st.caption(
        f"Training dataset: `{ds.repo_id}` · {ds.num_episodes} episodes · "
        f"{ds.num_frames} frames"
    )

    mode_by_label = {
        label: mode for mode, label in _training.FINETUNE_MODE_LABELS.items()
    }
    training_shape = st.columns(2)
    selected_mode_label = training_shape[0].selectbox(
        "Fine-tuning method",
        list(mode_by_label),
        index=list(mode_by_label).index(
            _training.FINETUNE_MODE_LABELS.get(
                defaults.finetune_mode,
                _training.FINETUNE_MODE_LABELS[_training.DEFAULT_FINETUNE_MODE],
            )
        ),
        key="learning_finetune_mode",
        help=(
            "LoRA freezes the base weights and trains adapters; full fine-tuning "
            "updates all parameters."
        ),
    )
    finetune_mode = mode_by_label[selected_mode_label]
    gpu_devices = int(
        training_shape[1].number_input(
            "GPU request",
            min_value=1,
            value=defaults.gpu_devices,
            step=1,
            key="learning_gpu_devices",
            help="Number of L40S GPUs requested from Slurm and used by OpenPI's FSDP mesh.",
        )
    )

    knobs = st.columns(2)
    num_train_steps = int(
        knobs[0].number_input(
            "Training steps",
            min_value=1,
            value=defaults.num_train_steps,
            step=1_000,
            key="learning_train_steps",
        )
    )
    batch_size = int(
        knobs[1].number_input(
            "Batch size",
            min_value=1,
            value=defaults.batch_size,
            step=1,
            key="learning_batch_size",
        )
    )
    base_checkpoint = st.text_input(
        "Base checkpoint",
        value=defaults.base_checkpoint,
        key=f"learning_checkpoint::{policy.key}",
        help="A local path or gs:// checkpoint directory compatible with the base policy.",
    )
    st.markdown("**Camera masking**")
    st.caption(
        "Checked cameras are omitted before video decode. OpenPI uses static-left "
        "as its base view plus optional wrist views; static-right is not a model input."
    )
    available_cameras = {
        key.removeprefix("observation.images.") for key in ds.video_keys
    }
    camera_labels = {
        "static_left": "Mask static left",
        "wrist_left": "Mask left wrist",
        "wrist_right": "Mask right wrist",
    }
    mask_columns = st.columns(3)
    camera_masks = {}
    for column, camera in zip(
        mask_columns,
        _training.TRAINING_CAMERAS,
        strict=True,
    ):
        available = camera in available_cameras
        camera_masks[camera] = column.checkbox(
            camera_labels[camera],
            value=(camera in defaults.masked_cameras or not available),
            disabled=not available,
            key=f"learning_mask::{ds.repo_id}::{camera}",
            help=(
                "Exclude this camera from training."
                if available
                else "This camera is not present in the selected dataset."
            ),
        )
    masked_cameras = tuple(
        camera for camera in _training.TRAINING_CAMERAS if camera_masks[camera]
    )
    all_cameras_masked = len(masked_cameras) == len(_training.TRAINING_CAMERAS)
    invalid_gpu_batch = batch_size % gpu_devices != 0
    if all_cameras_masked:
        st.warning("Leave at least one available training camera unmasked.")
    if invalid_gpu_batch:
        st.warning("Batch size must be divisible by the GPU request.")
    job_name = st.text_input(
        "Job name (optional)",
        key="learning_job_name",
        help="Appended to the timestamped output directory name.",
    )
    wandb_enabled = st.checkbox(
        "Log this run to Weights & Biases",
        value=True,
        # New key deliberately migrates existing Streamlit sessions whose old
        # widget state was initialized to the previous false default.
        key="learning_wandb_default_on",
    )

    active = registry.active()
    collection_locked = active is not None and active.phase == "collection"
    current = _training.status(ds.repo_id)
    running = current is not None and current.running
    if collection_locked:
        st.warning(
            "A collection run is active. Stop it before training from a dataset.",
            icon="⚠️",
        )
    if current is not None:
        if current.running:
            mode = _training.FINETUNE_MODE_LABELS.get(
                current.config.finetune_mode,
                current.config.finetune_mode,
            )
            st.caption(
                f"{current.policy_label} is training on `{current.repo_id}` · "
                f"{mode} · {current.config.gpu_devices} GPU(s) · "
                + (
                    f"Slurm {current.cluster_job_id} · remote log "
                    f"`{current.remote_log_path}`"
                    if current.backend == "cluster"
                    else f"PID {current.pid} · log `{current.log_path}`"
                )
            )
        else:
            icon = "✅" if current.returncode == 0 else "🛑"
            st.caption(
                f"{icon} {current.policy_label} job exited with code "
                f"{current.returncode} · log `{current.log_path}`"
            )

    if st.button(
        "Launch policy-learning job",
        type="primary",
        use_container_width=True,
        key="learning_launch",
        disabled=(
            collection_locked
            or ds.num_episodes <= 0
            or running
            or all_cameras_masked
            or invalid_gpu_batch
        ),
        help=(
            "Fine-tune the selected base policy on every committed episode in "
            "this dataset on the connected cluster. The Slurm job keeps running "
            "if the dashboard reruns or disconnects."
        ),
    ):
        config = _training.PolicyTrainingConfig(
            base_policy=policy.key,
            base_checkpoint=base_checkpoint,
            num_train_steps=num_train_steps,
            batch_size=batch_size,
            finetune_mode=finetune_mode,
            gpu_devices=gpu_devices,
            masked_cameras=masked_cameras,
            job_name=job_name,
            wandb_enabled=wandb_enabled,
        )
        try:
            job = _training.launch(ds, config)
        except Exception as exc:  # noqa: BLE001 - surface launch failures in the UI
            st.error(f"Could not start policy training: {exc}")
        else:
            identity = (
                f"Slurm {job.cluster_job_id}"
                if job.backend == "cluster"
                else f"PID {job.pid}"
            )
            st.toast(
                f"Launched {job.policy_label} on `{ds.repo_id}` ({identity})."
            )
            st.rerun()


def _policy_job_state(job: _training.PolicyTrainingJob) -> str:
    return {
        "queued": "🟠 queued",
        "running": "🟢 running",
        "succeeded": "✅ succeeded",
        "failed": "🛑 failed",
        "interrupted": "⚪ interrupted",
    }.get(job.state, f"⚪ {job.state}")


@st.fragment(run_every="5s")
def _render_policy_learning_history() -> None:
    """Persistent policy-learning history, refreshed while its tab is open."""
    st.subheader("Job history")
    jobs = _training.history()
    if not jobs:
        st.info("No policy-learning jobs have been launched yet.")
        return

    for job in jobs:
        with st.container(border=True):
            heading = st.columns([2.4, 2, 1.2], vertical_alignment="center")
            heading[0].markdown(
                f"**`{job.repo_id}`** · {_policy_job_state(job)}"
            )
            heading[1].markdown(f"**{job.policy_label}**")
            heading[2].caption(job.started_at or "time unavailable")
            mode = _training.FINETUNE_MODE_LABELS.get(
                job.config.finetune_mode, job.config.finetune_mode
            )
            enabled_cameras = [
                camera
                for camera in _training.TRAINING_CAMERAS
                if camera not in job.config.masked_cameras
            ]
            result = (
                f" · exit `{job.returncode}`"
                if job.returncode is not None
                else ""
            )
            identity = (
                f"Slurm {job.cluster_job_id or 'submitting'}"
                if job.backend == "cluster"
                else f"PID {job.pid or '—'}"
            )
            st.caption(
                f"{mode} · {job.config.gpu_devices} GPU(s) · "
                f"batch {job.config.batch_size} · {job.config.num_train_steps} steps · "
                f"cameras {', '.join(enabled_cameras) or 'none'} · {identity}"
                f"{result}"
            )
            if job.detail:
                st.caption(job.detail)
            with st.expander("Artifacts and log"):
                artifact_paths = (
                    f"Output: `{job.output_dir}`  \n"
                    f"Log: `{job.log_path}`  \n"
                )
                if job.backend == "cluster":
                    artifact_paths += (
                        f"Remote output: `{job.remote_output_dir}`  \n"
                        f"Remote log: `{job.remote_log_path}`  \n"
                    )
                artifact_paths += f"Record: `{job.record_path}`"
                st.markdown(
                    artifact_paths
                )
                if job.command:
                    st.code(" ".join(job.command), language="bash")


def _render_policy_learning_workspace(registry: _runner.RunRegistry) -> None:
    """Dataset-scoped policy configuration above persistent job history."""
    root = _storage.collection_root()
    datasets = [
        dataset for dataset in _storage.discover_datasets(root)
        if dataset.kind == "collection"
    ]
    st.caption(
        "Stage a complete local dataset and fine-tune an OpenPI base policy on "
        "the connected L40S cluster. Slurm state is recorded under "
        "`outputs/train/history`."
    )
    if datasets:
        by_id = {dataset.repo_id: dataset for dataset in datasets}
        selected = st.selectbox(
            "Training dataset",
            list(by_id),
            key="learning_dataset",
        )
        ds = by_id[selected]
        st.caption(
            f"`{ds.path}` · {ds.num_episodes} episodes · {ds.num_frames} frames · "
            f"{_storage.human_size(ds.size_bytes)}"
        )
        _render_policy_learning_panel(ds, registry)
    else:
        st.info(f"No demonstration datasets recorded yet under `{root}`.")
    st.divider()
    _render_policy_learning_history()


def _select_replay_episode(repo_id: str, index: int) -> None:
    """Select one episode and invalidate the recording loaded in Rerun."""
    st.session_state["replay_target"] = (repo_id, int(index))
    st.session_state.pop("replay_logged", None)


def _render_replay_panel(ds) -> None:
    """Embedded replay viewer for the episode picked via a row's ▶ button.

    Logs the episode into a fresh, dedicated Rerun recording only when the
    target changes (Streamlit reruns this on every interaction), then embeds it.
    """
    target = st.session_state.get("replay_target")
    if not target or target[0] != ds.repo_id:
        return
    repo_id, index = target
    # Dataset shrank/reindexed after deletion, leaving a stale target.
    if index < 0 or index >= ds.num_episodes:
        st.session_state.pop("replay_target", None)
        st.session_state.pop("replay_logged", None)
        return

    st.divider()
    head = st.columns([5, 1.25, 1.25, 1])
    head[0].markdown(f"### ▶ Replaying episode **#{index}** of `{repo_id}`")
    if head[1].button(
        "← Previous",
        key=f"replay_prev::{repo_id}::{index}",
        use_container_width=True,
        disabled=index <= 0,
        help="Load the previous episode in this dataset.",
    ):
        _select_replay_episode(repo_id, index - 1)
        st.rerun()
        return
    if head[2].button(
        "Next →",
        key=f"replay_next::{repo_id}::{index}",
        use_container_width=True,
        disabled=index >= ds.num_episodes - 1,
        help="Load the next episode in this dataset.",
    ):
        _select_replay_episode(repo_id, index + 1)
        st.rerun()
        return
    if head[3].button("✕ Close", use_container_width=True):
        st.session_state.pop("replay_target", None)
        st.session_state.pop("replay_logged", None)
        st.rerun()
        return

    viewer = _replay_viewer()
    if st.session_state.get("replay_logged") != target:
        with st.spinner(f"Loading episode #{index} (decoding video + posing arms)…"):
            try:
                n = _rerun_replay().log_episode(ds, index)
            except Exception as exc:  # noqa: BLE001 - report, don't crash the page
                st.error(f"Replay failed: {exc}")
                return
        st.session_state["replay_logged"] = target
        st.toast(f"Loaded {n} frames — press play or scrub the timeline.", icon="▶")

    st.caption(
        "Solid arms = recorded joint state · translucent ghost = action target · "
        "press play (▶) or scrub the synchronized Rerun timeline."
    )
    st.iframe(_browser_url(viewer.web_url), height=VIEWER_HEIGHT_PX)


def _teach_episode(ds, index: int) -> None:
    """🎓 Teach: save one episode's measured trajectory as a skill, one click.

    Named ``<dataset>-ep<index>`` (re-teaching the same episode overwrites its
    own skill); the skill lands under the skills root (``skill.root``) and shows
    up in the Viewer tab's teach-and-repeat bar, where ▶ Repeat retraces it on
    the live arms. Reads only the episode's proprio columns (no video decode),
    so this is quick even for long episodes.
    """
    name = _skills.default_name(ds.repo_id, index)
    with st.spinner(f"Teaching `{name}` from episode #{index}…"):
        try:
            info = _skills.teach_from_episode(ds, index, name)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            st.error(f"Teach failed: {exc}")
            return
    st.toast(
        f"Taught skill `{info.name}` — {info.frames} frames · "
        f"{info.duration_s:.1f}s · {', '.join(info.sides)}. "
        "Repeat it from the Viewer tab.",
        icon="🎓",
    )


def _resolve_rig(rigs: list[RigInfo]) -> RigInfo | None:
    """Pin every dashboard compose (arms/cameras/storage) to the launch rig.

    The rig is a launch option (``dfc-dashboard --rig <name>``, carried in the
    ``DFC_DASHBOARD_RIG`` env var) — it never changes while the dashboard runs,
    so switching rigs means relaunching (rig changes restart the session daemon,
    which is too destructive for a live control). With no option set, prefers
    ``bimanual``, else the first rig. An unknown name (the launcher validates,
    but the env can be set directly) surfaces a banner and falls back.
    """
    if not rigs:
        return None
    names = [r.name for r in rigs]
    wanted = os.environ.get("DFC_DASHBOARD_RIG", "").strip()
    if wanted and wanted not in names:
        st.error(
            f"Unknown rig `{wanted}` (from `DFC_DASHBOARD_RIG` / `--rig`) — "
            f"expected one of: {', '.join(names)}. Falling back to the default.",
            icon="🛠️",
        )
        wanted = ""
    name = wanted or ("bimanual" if "bimanual" in names else names[0])
    # set_active_rig drops the compose cache, so only pin when it actually changes
    # (this runs on every Streamlit rerun).
    if name != _arms.active_rig():
        _arms.set_active_rig(name)
        _cameras.reset()
        _storage.reset()
    return next(r for r in rigs if r.name == name)


def _render_control_workspace(
    tasks: list[TaskInfo],
    rig: RigInfo | None,
    registry: _runner.RunRegistry,
) -> None:
    """Render exactly one swappable control surface in the narrow left pane."""
    mode = st.segmented_control(
        "Controls",
        CONTROL_MODES,
        default="Run",
        key="control_workspace",
        selection_mode="single",
        required=True,
        width="stretch",
        label_visibility="collapsed",
    )
    previous = st.session_state.get("_control_workspace_seen")
    changed = mode != previous
    st.session_state["_control_workspace_seen"] = mode

    if mode == "Calibrate":
        _render_calibration_controls()
    else:
        _robot.clear_calibration_targets()
        if changed:
            _runner.activate_metrics_view(registry.session_view())
        _render_controls(tasks, rig, registry)


def _render_viewer_workspace(
    servers: ViserService,
    plots: PlotlyDashService,
    registry: _runner.RunRegistry,
) -> None:
    """Viser 3D beside the independent Plotly Dash live plots."""
    # Viser previously occupied 60% of this row.  Reduce that share by 15%
    # (60% * 0.85 = 51%) and give the recovered space to the plot viewer.
    with st.container(key="viewer_outer_columns", height="stretch"):
        scene, telemetry = st.columns(
            [51, 49], gap="small", vertical_alignment="top"
        )
        with scene:
            with st.container(key="viser_outer_column", height="stretch"):
                scene_url = _browser_url(servers.web_url)
                separator = "&" if "?" in scene_url else "?"
                scene_url = f"{scene_url}{separator}dfc_view=4"
                st.iframe(scene_url, height="stretch")
        with telemetry:
            with st.container(key="plotly_outer_column", height="stretch"):
                plot_url = _browser_url(plots.web_url)
                separator = "&" if "?" in plot_url else "?"
                plot_url = f"{plot_url}{separator}dfc_plot=19"
                st.iframe(plot_url, height="stretch")


def _render_content_workspace(
    servers: ViserService,
    plots: PlotlyDashService,
    cameras: list[CameraView],
    registry: _runner.RunRegistry,
) -> None:
    """Render one independently selected content surface in the wide pane."""
    view = st.segmented_control(
        "Workspace",
        CONTENT_VIEWS,
        default="Viewer",
        key="content_workspace",
        selection_mode="single",
        required=True,
        width="stretch",
        label_visibility="collapsed",
    )
    if view == "Cameras":
        _render_camera_tab(cameras)
    elif view == "Storage":
        st.caption(
            "Recorded demonstration and evaluation episodes — inspect policy "
            "metadata, replay, or delete individually or in bulk."
        )
        _render_storage_tab(registry)
    elif view == "Policy Learning":
        _render_policy_learning_workspace(registry)
    elif view == "Logs":
        st.caption(
            "The live session daemon log (all dashboard runs) plus any past "
            "`dual-flexiv-control` CLI runs — pick one, follow the tail live, "
            "or read a past run's output."
        )
        _render_logs_tab(registry)
    else:
        _render_viewer_workspace(servers, plots, registry)


def main() -> None:
    st.set_page_config(
        page_title="dual-flexiv experiments", page_icon="🤖", layout="wide"
    )
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)
    tasks = discover_tasks()
    # Resolve the launch rig before rendering either control workspace.
    rig = _resolve_rig(discover_rigs())
    servers = _servers()
    plots = _plot_server()
    registry = _registry()
    _show_run_alert()
    # The session daemon runs for the dashboard's lifespan: spawn it now (no-op when
    # already matching), restart it when the rig or runtime.sim changed.
    try:
        registry.ensure_session(_arms.active_rig(), _arms.runtime_is_sim())
    except Exception as exc:  # noqa: BLE001 - a broken conf must not kill the page
        st.error(f"Session daemon failed to start: {exc}", icon="🛑")
    _apply_mode_background(registry.session_view())
    # A rig YAML edit can break composition (e.g. a camera left in `defaults` but
    # removed from the inline block -> MISSING placement). That must surface as a
    # banner the operator can act on — never a dead page with the error in a log.
    try:
        cameras = discover_camera_views()
        compose_error = None
    except Exception as exc:  # noqa: BLE001 - broken conf must stay visible + recoverable
        cameras = []
        rig_label = _arms.active_rig() or "(default)"
        compose_error = (
            f"Config for rig `{rig_label}` failed to compose — fix its YAML in "
            f"`conf/rig/` (or relaunch with another rig) and reload.\n\n```\n{exc}\n```"
        )
    if compose_error:
        st.error(compose_error, icon="🛠️")

    with st.container(key="dashboard_outer_columns", height="stretch"):
        controls, panel = st.columns([1, 3], gap="large")
        with controls:
            with st.container(key="dashboard_left_column", height="stretch"):
                _render_control_workspace(tasks, rig, registry)
                st.divider()
                _render_sidebar_platform_controls(rig)
                _render_status(registry)
                _render_mode_status(registry)
        with panel:
            with st.container(key="dashboard_right_column", height="stretch"):
                _render_content_workspace(servers, plots, cameras, registry)


if __name__ == "__main__":
    main()
