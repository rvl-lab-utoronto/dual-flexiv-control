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

from collections.abc import Mapping
import datetime as dt
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
import html
import importlib
import itertools
import json
import logging
import math
import os
import re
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
from dual_flexiv_control.dashboard import foot_pedal as _foot_pedal
from dual_flexiv_control.dashboard import logs as _logs
from dual_flexiv_control.dashboard import oopsie_annotator as _oopsie_annotator
from dual_flexiv_control.dashboard import policy_pulls as _policy_pulls
from dual_flexiv_control.dashboard import runner as _runner
from dual_flexiv_control.dashboard import skills as _skills
from dual_flexiv_control.dashboard import storage as _storage
from dual_flexiv_control.dashboard import training as _training
from dual_flexiv_control.dashboard import training_dataset as _training_dataset
from dual_flexiv_control.dashboard import training_hosts as _training_hosts
from dual_flexiv_control.dashboard.evaluation import _PolicyEvalDatasetSummary
from dual_flexiv_control.dashboard.evaluation import _eval_dataset_task_label  # noqa: F401
from dual_flexiv_control.dashboard.evaluation import _eval_episode_outcome_bucket  # noqa: F401
from dual_flexiv_control.dashboard.evaluation import _eval_episode_policy_id
from dual_flexiv_control.dashboard.evaluation import _mapping
from dual_flexiv_control.dashboard.evaluation import _policy_eval_figure
from dual_flexiv_control.dashboard.evaluation import _policy_eval_summary_index
from dual_flexiv_control.dashboard.arms import ArmStatus
from dual_flexiv_control.dashboard.arms import LeaderStatus
from dual_flexiv_control.dashboard.arms import configured_leader_sides
from dual_flexiv_control.dashboard.arms import discover_arms
from dual_flexiv_control.dashboard.arms import read_arm_status
from dual_flexiv_control.dashboard.arms import read_leader_status
from dual_flexiv_control.dashboard.arms import read_live_joint_positions
from dual_flexiv_control.dashboard.arms import read_live_stream
from dual_flexiv_control.dashboard.cameras import CameraStatus
from dual_flexiv_control.dashboard.cameras import CameraView
from dual_flexiv_control.dashboard.cameras import discover_camera_views
from dual_flexiv_control.dashboard.cameras import get_frame
from dual_flexiv_control.dashboard.cameras import read_camera_statuses
from dual_flexiv_control.dashboard.editor import open_in_vscode
from dual_flexiv_control.dashboard.policy_servers import PolicyServerInfo
from dual_flexiv_control.dashboard.policy_servers import auto_policy_type
from dual_flexiv_control.dashboard.policy_servers import inspect_policy_server
from dual_flexiv_control.dashboard.policy_servers import auto_policy_problem
from dual_flexiv_control.dashboard.policy_servers import eval_policy_endpoint
from dual_flexiv_control.dashboard.policy_servers import camera_requirement
from dual_flexiv_control.dashboard.policy_servers import camera_requirement_label
from dual_flexiv_control.dashboard.policy_servers import policy_server_help
from dual_flexiv_control.dashboard.policy_servers import policy_is_local
from dual_flexiv_control.dashboard.policy_servers import policy_local_note
from dual_flexiv_control.dashboard.ssh_hosts import policy_server_hosts
from dual_flexiv_control.dashboard.tasks import RigInfo
from dual_flexiv_control.dashboard.tasks import TaskInfo
from dual_flexiv_control.dashboard.tasks import discover_policies
from dual_flexiv_control.dashboard.tasks import discover_rigs
from dual_flexiv_control.dashboard.tasks import discover_tasks
from dual_flexiv_control.dashboard.tasks import save_start_qpos
from dual_flexiv_control.datasets import OOPSIE_OUTCOME_LABELS
from dual_flexiv_control.plotly_dash.service import PlotlyDashService
from dual_flexiv_control.plotly_dash.service import start_service as start_plot_service
from dual_flexiv_control.plotly_dash.service import stop_service as stop_plot_service
from dual_flexiv_control.viser.service import ViserService
from dual_flexiv_control.viser.service import start_service
from dual_flexiv_control.viser.service import stop_service
from dual_flexiv_control.visualization import geometry as _geometry
from dual_flexiv_control.visualization import theme as _theme
from dual_flexiv_control.visualization.theme import MODE_BACKGROUNDS as _MODE_BG

log = logging.getLogger(__name__)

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
#: Page split: run controls, then the content workspace (jeju's proportions).
DASHBOARD_COLUMNS = (30.25, 69.75)
#: Storage's fast, single-selection episode filters, in display order.
STORAGE_KINDS = ("Demo", "Skill", "Eval")
#: Skill row uses the same six-column/6.3-unit grid as Task and Eval. Its final
#: cell is an alignment spacer so the label-to-first-control edge is identical.
CONTROL_ROW_COLUMNS = (0.55, 2.9, 1.3, 0.55, 0.55, 0.45)
#: Task row: label, task, collect, reset+collect, home pose, edit.
TASK_ROW_COLUMNS = (0.55, 1.55, 1.0, 1.35, 1.4, 0.45)
#: Task-aware leader row: wider label, toggle, then Task-grid alignment spacers.
#: Keeping six columns preserves the exact inter-column gap and toggle width of
#: the Task row; the extra 0.25 units fit "Leaders" without text overflow.
LEADER_ROW_COLUMNS = (0.8, 1.55, 1.0, 1.1, 1.4, 0.45)
#: Keep the task leader toggle responsive while the daemon processes its HTTP
#: fan-out; live FACTR state replaces this optimistic label as soon as it agrees.
_TASK_LEADER_ACTION_KEY = "_task_leader_next_action"
_TASK_LEADER_ACTION_TTL_S = 5.0
#: Eval uses the same label share, followed by policy, host, port, launch, reset.
EVAL_ROW_COLUMNS = (0.55, 1.4, 1.4, 0.75, 1.1, 1.1)
# Eval "Policy type": ``auto`` asks the server (see policy/profiles.py).
AUTO_POLICY = "auto"
EVAL_POLICY_TYPE_HELP = (
    "Policy profile for this eval run. 'auto' asks the policy server at the "
    "chosen host and port what it is (robot, RTC, force conditioning, backend) "
    "and uses the profile whose server_match fits; with no host and port, or "
    "when nothing matches, it uses the task's policy config. Choose a type by "
    "hand for servers that advertise nothing (e.g. acme's multipart HTTP) or "
    "for policies that run locally. 'default' always uses the task's policy config."
)
#: Camera-view refresh cadence (live shm reads pace themselves; missing → error tile).
CAMERA_REFRESH = "0.15s"
#: Logs-view tail cadence while "Follow" is on (a running system logs a beat every ~2s).
LOG_REFRESH = "2s"
# Keep each policy-learning log compact. Passing an integer height to st.code
# gives it an independent scrollbar when its content exceeds this bound.
POLICY_JOB_LOG_MAX_HEIGHT_PX = 420
POLICY_JOB_LOG_MIN_HEIGHT_PX = 96
POLICY_JOB_LOG_LINE_HEIGHT_PX = 20
#: Full platform restart target used by the GNOME Desktop launcher.
_PLATFORM_RESTART_SCRIPT = Path.home() / "bin" / "launch-dfc-platform.sh"


@dataclass(frozen=True)
class _StorageTaskGroup:
    """One task's recorded demonstration, evaluation, and skill-replay assets."""

    key: str
    label: str
    demonstrations: tuple[_storage.DatasetInfo, ...] = ()
    evaluations: tuple[_storage.DatasetInfo, ...] = ()
    skill_recordings: tuple[_storage.DatasetInfo, ...] = ()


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
    margin-bottom: 0.75rem;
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
/* Keep the run-control labels readable; selectors absorb narrower pane widths
   (from the jeju dashboard). The label column is as wide as its text, never
   wraps and is never overlapped; a row's dropdowns shrink first. */
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) {
    column-gap: 0.35rem !important;
    margin-block: 0 !important;
    flex-wrap: nowrap !important;
}
.st-key-dashboard_left_column [data-testid="stMarkdownContainer"]:has(.dfc-inline-control-label),
.st-key-dashboard_left_column [data-testid="stMarkdownContainer"]:has(.dfc-inline-control-label) > * {
    margin: 0 !important;
    padding: 0 !important;
}
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:has(.dfc-inline-control-label) {
    flex: 0 0 max-content !important;
    width: auto !important;
    min-width: max-content !important;
}
.st-key-dashboard_left_column [data-testid="stSelectbox"],
.st-key-dashboard_left_column [data-baseweb="select"] {
    min-width: 0;
}
/* Buttons in a labelled row take the room their text needs and the row's
   dropdown takes what is left, but never less than 6.5rem: when a row runs out
   of room its buttons give way (their text wraps) before the dropdown becomes
   unreadable. Cells that hold nothing take no room. */
/* Row buttons are compact and never wrap; the selectors absorb the slack. */
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:has([data-testid="stButton"]) {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
}
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:has([data-testid="stButton"]) button {
    padding-inline: 0.4rem !important;
    white-space: nowrap !important;
}
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:has([data-testid="stButton"]) button * {
    white-space: nowrap !important;
    font-size: 0.8rem !important;
}
/* The task selector shares its row with four buttons: trim its padding so
   the chosen task name stays readable. */
.st-key-task_sel_optional [data-baseweb="select"] > div {
    padding-left: 0.5rem !important;
    padding-right: 0.25rem !important;
}
.st-key-task_sel_optional [data-baseweb="select"] > div > div:first-child {
    padding-left: 0 !important;
    padding-right: 0 !important;
}
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:has([data-testid="stSelectbox"]) {
    flex: 1 1 0 !important;
    min-width: 4.5rem !important;
}
.st-key-dashboard_left_column [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .dfc-inline-control-label) > [data-testid="stColumn"]:not(:has([data-testid="stElementContainer"])) {
    display: none !important;
}
.dfc-inline-control-label {
    white-space: nowrap !important;
    display: flex;
    align-items: center;
    justify-content: flex-start;
    height: auto;
    font-size: 0.85rem !important;
    margin: 0 !important;
    padding: 0 !important;
    line-height: 1 !important;
    transform: none;
}
.st-key-storage_selector_section {
    box-sizing: border-box;
    margin-bottom: 0.8rem;
    padding: 1.35rem 1rem 0.7rem;
    border-radius: 0.55rem;
    background: #090d14;
}
.dfc-storage-task-label {
    margin: 0 !important;
    padding: 0 !important;
    color: #e9eef6;
    font-size: 1.15rem;
    font-weight: 650;
    line-height: 1 !important;
}
.st-key-storage_selector_section [data-testid="stMarkdownContainer"]:has(.dfc-storage-task-label),
.st-key-storage_selector_section [data-testid="stMarkdownContainer"]:has(.dfc-storage-task-label) > * {
    margin: 0 !important;
    padding: 0 !important;
}
/* Match Plotly's Leader/Follower/Policy strip: flat tabs with one blue active
   underline instead of a second pill-shaped workspace selector. */
.st-key-storage_kind {
    margin-top: 0.35rem;
}
.st-key-storage_selector_section [data-testid="stButtonGroup"] button {
    min-height: 2.55rem !important;
    padding: 0.6rem 1.5rem !important;
    border: 0 !important;
    border-bottom: 2px solid transparent !important;
    border-radius: 0 !important;
    background: transparent !important;
    color: #aab5c4 !important;
    box-shadow: none !important;
}
.st-key-storage_selector_section [data-baseweb="button-group"] > button:nth-of-type(1) {
    --dfc-storage-kind-accent: #4ea1ff;
    --dfc-storage-kind-bg: rgba(78, 161, 255, 0.14);
    --dfc-storage-kind-hover: rgba(78, 161, 255, 0.2);
}
.st-key-storage_selector_section [data-baseweb="button-group"] > button:nth-of-type(2) {
    --dfc-storage-kind-accent: #22c55e;
    --dfc-storage-kind-bg: rgba(34, 197, 94, 0.14);
    --dfc-storage-kind-hover: rgba(34, 197, 94, 0.2);
}
.st-key-storage_selector_section [data-baseweb="button-group"] > button:nth-of-type(3) {
    --dfc-storage-kind-accent: #a78bfa;
    --dfc-storage-kind-bg: rgba(167, 139, 250, 0.14);
    --dfc-storage-kind-hover: rgba(167, 139, 250, 0.2);
}
.st-key-storage_selector_section [data-testid="stButtonGroup"] button[aria-checked="true"],
.st-key-storage_selector_section [data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"] {
    border-bottom-color: var(--dfc-storage-kind-accent) !important;
    background: var(--dfc-storage-kind-bg) !important;
    color: #ffffff !important;
    font-weight: 650 !important;
}
.st-key-storage_selector_section [data-testid="stButtonGroup"] button:hover {
    color: #e9eef6 !important;
    background: rgba(78, 161, 255, 0.06) !important;
}
.st-key-storage_selector_section [data-testid="stButtonGroup"] button[aria-checked="true"]:hover,
.st-key-storage_selector_section [data-testid="stButtonGroup"] button[data-testid="stBaseButton-segmented_controlActive"]:hover {
    background: var(--dfc-storage-kind-hover) !important;
}
.st-key-task_control_row,
.st-key-task_leader_control_row,
.st-key-skill_control_row,
.st-key-eval_control_row {
    padding-block: 0.35rem;
}
.st-key-factr_leader_control_section {
    margin-top: 0;
    margin-bottom: 2.4rem;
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
.st-key-reset_collect button:not(:disabled) {
    background-color: #d97706 !important;
    border-color: #d97706 !important;
    color: white !important;
}
.st-key-reset_collect button:not(:disabled):hover {
    background-color: #b45309 !important;
    border-color: #b45309 !important;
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
.st-key-task_reset button:not(:disabled) {
    background-color: #d97706 !important;
    border-color: #d97706 !important;
    color: white !important;
}
.st-key-task_reset button:not(:disabled):hover {
    background-color: #b45309 !important;
    border-color: #b45309 !important;
}
.st-key-learning_launch button:not(:disabled) {
    background-color: #2563eb !important;
    border-color: #2563eb !important;
    color: white !important;
}
.st-key-learning_launch button:not(:disabled):hover {
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}
/* Policy-learning sweep fields keep Streamlit's native above-widget label so
   the Cartesian multiplier cannot be reordered below the input. A multi-valued
   field advertises itself with the same blue on its label and input outline. */
[class*="st-key-learning_sweep_field_"] {
    gap: 0.2rem !important;
}
[class*="st-key-learning_sweep_field_"][class*="_active"] label,
[class*="st-key-learning_sweep_field_"][class*="_active"] label p,
[class*="st-key-learning_sweep_field_"][class*="_active"] label code {
    color: #3b82f6;
}
[class*="st-key-learning_sweep_field_"][class*="_active"] label code {
    margin-left: 0.15rem;
    padding: 0;
    background: transparent;
    font-size: 0.75rem;
    font-weight: 750;
    line-height: 1;
}
[class*="st-key-learning_sweep_field_"] [data-baseweb="tag"],
.st-key-learning_datasets [data-baseweb="tag"] {
    border: 1px solid #315b91 !important;
    background: #17345f !important;
    color: #e6f0ff !important;
}
[class*="st-key-learning_sweep_field_"] [data-baseweb="tag"] span,
[class*="st-key-learning_sweep_field_"] [data-baseweb="tag"] svg,
.st-key-learning_datasets [data-baseweb="tag"] span,
.st-key-learning_datasets [data-baseweb="tag"] svg {
    color: #e6f0ff !important;
    fill: #e6f0ff !important;
}
[class*="st-key-learning_sweep_field_"][class*="_active"]
    [data-baseweb="select"] > div,
[class*="st-key-learning_sweep_field_"][class*="_active"]
    [data-baseweb="input"],
[class*="st-key-learning_sweep_field_"][class*="_active"]
    [data-baseweb="base-input"] {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 1px #3b82f6 !important;
    outline: 1px solid #3b82f6 !important;
    outline-offset: -1px !important;
}
[class*="st-key-policy_server_launch"] button:not(:disabled) {
    background-color: #7c3aed !important;
    border-color: #7c3aed !important;
    color: white !important;
}
[class*="st-key-policy_server_launch"] button:not(:disabled):hover {
    background-color: #6d28d9 !important;
    border-color: #6d28d9 !important;
}
[class*="st-key-policy_delete"] button,
[class*="st-key-policy_delete"] button p {
    color: #ef4444 !important;
}
[class*="st-key-policy_delete"] button:hover,
[class*="st-key-policy_delete"] button:hover p {
    color: #f87171 !important;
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
.st-key-stor_rows [data-testid="stCheckbox"] {
    min-height: 2.5rem;
    display: flex;
    align-items: center;
    justify-content: center;
}
.st-key-stor_rows [data-testid="stButton"] {
    display: flex;
    justify-content: center;
}
.st-key-stor_rows [data-testid="stCheckbox"] label {
    min-width: 2.5rem !important;
    min-height: 2.5rem !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}
.st-key-stor_rows [data-testid="stCheckbox"] label > span:first-child {
    width: 2rem !important;
    height: 2rem !important;
    min-width: 2rem !important;
}
.st-key-stor_rows [data-testid="stCheckbox"] svg {
    width: 1.4rem !important;
    height: 1.4rem !important;
}
.dfc-storage-column-header {
    margin: 0 !important;
    padding: 0 !important;
    color: #ffffff !important;
    font-size: 1rem !important;
    font-weight: 400 !important;
    line-height: 1.5 !important;
    text-align: center !important;
}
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
.st-key-next_run_control_card_left [class*="st-key-gripper_control_button_"] button,
.st-key-next_run_control_card_right [class*="st-key-gripper_control_button_"] button {
    min-height: 2.8rem !important;
    padding: 0.35rem 0.45rem !important;
    border-color: color-mix(
        in srgb, var(--dfc-arm-control-color) 55%%, #020617
    ) !important;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 10%%, #0b1120
    ) !important;
    color: color-mix(
        in srgb, var(--dfc-arm-control-color) 78%%, white
    ) !important;
    font-size: 0.82rem !important;
}
.st-key-next_run_control_card_left [class*="st-key-gripper_control_button_"] button:hover,
.st-key-next_run_control_card_right [class*="st-key-gripper_control_button_"] button:hover {
    border-color: var(--dfc-arm-control-color) !important;
    background: color-mix(
        in srgb, var(--dfc-arm-control-color) 20%%, transparent
    ) !important;
}
.dfc-policy-progress {
    padding: 0.1rem 0 1.15rem;
}
.dfc-policy-progress-header {
    display: flex;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 0.3rem;
    color: var(--text-color);
    font-size: 0.875rem;
}
.dfc-policy-progress-track {
    position: relative;
    height: 0.7rem;
    border-radius: 999px;
    background: color-mix(in srgb, var(--text-color) 18%%, transparent);
}
.dfc-policy-progress-fill {
    height: 100%%;
    border-radius: inherit;
    background: var(--primary-color);
}
.dfc-policy-checkpoint {
    position: absolute;
    top: -0.22rem;
    width: 2px;
    height: 1.15rem;
    transform: translateX(-50%%);
    border-radius: 2px;
    background: var(--text-color);
    box-shadow: 0 0 0 2px var(--secondary-background-color);
}
.dfc-policy-checkpoint::before {
    content: "";
    position: absolute;
    top: -0.13rem;
    left: 50%%;
    width: 0.42rem;
    height: 0.42rem;
    transform: translateX(-50%%) rotate(45deg);
    border-radius: 1px;
    background: var(--text-color);
}
.dfc-policy-checkpoint-label {
    position: absolute;
    top: 1.15rem;
    left: 50%%;
    transform: translateX(-50%%);
    color: var(--text-color);
    font-size: 0.68rem;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    opacity: 0.82;
}
.dfc-policy-job-name {
    color: #22c55e;
    font-weight: 700;
}
.dfc-policy-job-dataset {
    color: #75aeea;
    font-weight: 550;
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
    expected_revision = 23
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
    """Stream complete episode archives without copying them into Streamlit RAM."""
    return _downloads.start_server()


@st.cache_resource
def _registry() -> _runner.RunRegistry:
    return _runner.RunRegistry()


def _configure_pedal_collection(
    registry: _runner.RunRegistry,
    task: TaskInfo | None,
    rig: str,
    control_enabled: dict[str, bool] | None = None,
) -> None:
    """Configure pedal intent, including on a cached pre-pedal registry."""
    configure = getattr(registry, "configure_pedal_collection", None)
    if configure is not None:
        configure(task, rig, control_enabled)
        return
    controls = (
        None
        if control_enabled is None
        else {str(side): bool(value) for side, value in control_enabled.items()}
    )
    registry._pedal_collection_compat = (task, rig, controls) if task else None


def _handle_pedal_tap() -> str:
    """Dispatch one tap, tolerating a cached pre-pedal ``RunRegistry``."""
    registry = _registry()
    handle = getattr(registry, "handle_pedal_tap", None)
    if handle is not None:
        return handle()

    view = registry.manager.view()
    if view.run_active or getattr(view, "pending", None) is not None:
        registry.stop_active()
        return "stop"
    target = getattr(registry, "_pedal_collection_compat", None)
    if target is None or view.state != "viewing":
        return "ignored"
    task, rig, control_enabled = target
    try:
        registry.launch(
            task,
            "collection",
            rig,
            control_enabled=control_enabled,
        )
    except RuntimeError as exc:
        log.warning("foot pedal collection start refused: %s", exc)
        return "ignored"
    return "collection"


def _handle_pedal_short_press() -> str:
    """Eval: Success + next episode. Otherwise start/stop the selected collection."""
    registry = _registry()
    handle = getattr(registry, "handle_pedal_short_press", None)
    if handle is not None:
        return handle()
    return _handle_pedal_tap()


def _handle_pedal_long_press() -> str:
    """Eval: Failure + next episode. Otherwise restart the active run."""
    registry = _registry()
    handle = getattr(registry, "handle_pedal_long_press", None)
    if handle is not None:
        return handle()
    restart = getattr(registry.manager, "restart_run", None)
    if restart is None or not restart():
        return "ignored"
    return "restart"


@st.cache_resource
def _pedal_monitor() -> _foot_pedal.FootPedalMonitor:
    """Keep one hardware reader across Streamlit's top-to-bottom reruns.

    The handlers look the registry up on every press, so the pedal stays bound
    to the live dispatcher across source reloads.
    """
    return _foot_pedal.FootPedalMonitor(
        _handle_pedal_short_press,
        on_long_press=_handle_pedal_long_press,
    )


_CLUSTER_USER_STATE_KEY = "cluster_user"
_TRAINING_HOST_STATE_KEY = "training_host"
_LEARNING_HOST_STATE_KEY = "learning_training_host"


def _active_training_host() -> _training_hosts.TrainingHostProfile:
    hosts = _training_hosts.configured_training_hosts()
    by_key = {host.key: host for host in hosts}
    selected = str(
        st.session_state.get(
            _TRAINING_HOST_STATE_KEY,
            os.environ.get("DFC_TRAIN_HOST", "killarney"),
        )
    )
    host = by_key.get(selected, hosts[0])
    if selected != host.key:
        st.session_state[_TRAINING_HOST_STATE_KEY] = host.key
    return host


def _active_cluster_username() -> str:
    """Return the selected training host's active SSH account."""
    options = _active_training_host().users
    selected = st.session_state.get(_CLUSTER_USER_STATE_KEY, options[0])
    if selected not in options:
        selected = options[0]
        st.session_state[_CLUSTER_USER_STATE_KEY] = selected
    return _cluster.validate_cluster_username(selected)


def _select_learning_training_host() -> None:
    """Apply the Policy Learning selector before Streamlit reruns the page."""
    host = _training_hosts.training_host(
        str(st.session_state[_LEARNING_HOST_STATE_KEY])
    )
    st.session_state[_TRAINING_HOST_STATE_KEY] = host.key
    if st.session_state.get(_CLUSTER_USER_STATE_KEY) not in host.users:
        st.session_state[_CLUSTER_USER_STATE_KEY] = host.users[0]


def _render_learning_training_host_selector(
) -> _training_hosts.TrainingHostProfile:
    """Render the Policy Learning host choice and sync the connection card."""
    hosts = _training_hosts.configured_training_hosts()
    active = _active_training_host()
    st.session_state[_LEARNING_HOST_STATE_KEY] = active.key
    selected = st.selectbox(
        "Training host",
        tuple(host.key for host in hosts),
        key=_LEARNING_HOST_STATE_KEY,
        format_func=lambda value: next(
            host.label for host in hosts if host.key == value
        ),
        on_change=_select_learning_training_host,
        help=(
            "Select where the dataset snapshot is staged and training runs. "
            "This also switches the host shown in the top connection card."
        ),
    )
    return _training_hosts.training_host(str(selected))


@st.cache_resource
def _cluster_connection(
    username: str,
    training_host: str = "killarney",
) -> _cluster.ClusterSocketManager:
    """One SSH control socket per training-host/account pair."""
    host = _training_hosts.training_host(training_host)
    if host.key == "killarney":
        return _cluster.ClusterSocketManager(user=username, host=host.ssh_host)
    return _cluster.ClusterSocketManager(
        user=username,
        host=host.ssh_host,
        socket_scope=host.key,
    )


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
    """Always-visible training-host connectivity and account selection."""
    hosts = _training_hosts.configured_training_hosts()
    host = _active_training_host()
    usernames = host.users
    username = _active_cluster_username()
    manager = _cluster_connection(username, host.key)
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
        st.markdown(f"{dot} **User**", unsafe_allow_html=True)
        st.selectbox(
            "Training host",
            tuple(item.key for item in hosts),
            index=tuple(item.key for item in hosts).index(host.key),
            key=_TRAINING_HOST_STATE_KEY,
            format_func=lambda value: next(
                item.label for item in hosts if item.key == value
            ),
            label_visibility="collapsed",
            width=180,
            help="Choose where datasets are staged and policy training executes.",
        )
        st.selectbox(
            "Training host user",
            usernames,
            index=usernames.index(username),
            key=_CLUSTER_USER_STATE_KEY,
            format_func=lambda value: f"{value}@{manager.host}",
            label_visibility="collapsed",
            width=300,
            help="Choose the SSH account used for training and annotations.",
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
            st.error(f"Training-host connection action failed: {exc}", icon="🛑")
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
            f"--setenv=DFC_DASHBOARD_RIG={_arms.active_rig() or 'bimanual'}",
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
            st.toast("Restarting the complete platform…", icon="🔄")


def _render_sidebar_platform_controls(rig: RigInfo | None) -> None:
    """Rig/power row followed by a full-width User connection row."""
    with st.container(key="sidebar_platform_controls"):
        with st.container(
            key="sidebar_platform_primary_row",
            horizontal=True,
            horizontal_alignment="distribute",
            vertical_alignment="center",
            gap="small",
        ):
            _render_rig_status_card(rig)
            _render_platform_restart_card()
        _render_cluster_status_bar()


def _restart_session_services(registry: _runner.RunRegistry) -> bool:
    """Reload the full hardware session and its cached dashboard configuration."""
    view = registry.session_view()
    if view.run_active or view.pending is not None:
        return False
    _arms.reset()
    _cameras.reset()
    _storage.reset()
    _skills.reset()
    _calibration.reset()
    return registry.restart_session(_arms.active_rig(), _arms.runtime_is_sim())


def _render_session_service_controls(registry: _runner.RunRegistry) -> None:
    """Visible controls for a persistent stop or a full configuration reload."""
    view = registry.session_view()
    busy = view.run_active or view.pending is not None
    # Streamlit can retain a registry created before these methods were added.
    # Do not replace its manager: it still owns live hardware subprocesses.
    available = all(
        callable(getattr(registry, name, None))
        for name in ("stop_session", "restart_session")
    )
    with st.container(border=True, key="session_service_controls"):
        st.markdown("**Session services**")
        st.caption(
            "Support the teacher before stopping or restarting: torque turns off. "
            "Restart reloads calibration; recording stays off."
        )
        stop, restart = st.columns(2)
        stop_clicked = stop.button(
            "■ Stop session", key="stop_session_services",
            use_container_width=True, disabled=not available or busy or view.state == "down",
            help="Stop arm, camera, and teacher services. They stay stopped until restarted.",
        )
        restart_clicked = restart.button(
            "↻ Restart session", key="restart_session_services",
            use_container_width=True, disabled=not available or busy,
            help="Reload all configuration and reconnect the current rig in viewing mode.",
        )
        if not available:
            st.info("Restart the dashboard once to load these new session controls.")
        elif busy:
            st.caption("Stop the run and wait for saving to finish before changing services.")
        elif view.state == "down":
            st.caption(view.message or "Session services are stopped.")
        if stop_clicked or restart_clicked:
            try:
                ok = (
                    _restart_session_services(registry)
                    if restart_clicked else registry.stop_session()
                )
            except Exception as exc:  # noqa: BLE001 - keep lifecycle errors visible
                st.error(f"Could not change session services: {exc}", icon="🛑")
            else:
                if ok:
                    st.session_state.pop(_TASK_LEADER_ACTION_KEY, None)
                    st.toast(
                        "Session restarted with current configuration."
                        if restart_clicked else "Session services stopped."
                    )
                    st.rerun()
                else:
                    st.warning("A run is active or queued. Stop it before changing services.")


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
    view = registry.session_view()
    if view.run_active or view.pending is not None:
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
    return registry.restart_session(_arms.active_rig(), _arms.runtime_is_sim())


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
def _render_next_run_arm_controls(
    registry: _runner.RunRegistry, *, gripper_disabled: bool = False
) -> dict[str, bool]:
    """Render each arm toggle with its shorter manual gripper controls below."""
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
        gripper_available = bool(getattr(arm, "gripper_enabled", False))
        gripper_columns = card.columns(4, gap="small")
        for gripper_column, (action, label) in zip(
            gripper_columns[:3],
            (
                ("close", "Close gripper"),
                ("open", "Open gripper"),
                ("home", "Home gripper"),
            ),
            strict=True,
        ):
            if gripper_column.button(
                label,
                key=f"gripper_control_button_{arm.side}_{action}",
                use_container_width=True,
                disabled=gripper_disabled or not gripper_available,
                help=(
                    f"{label} on {arm.name} ({arm.side}). Available only while no "
                    "episode is running."
                    if gripper_available
                    else f"No gripper is configured for {arm.name} ({arm.side})."
                ),
            ):
                if registry.command_gripper(arm.side, action):
                    st.toast(f"{label} requested for {arm.name}", icon="🤖")
                else:
                    st.error("Could not reach the session daemon — see the Logs tab.")
        home_task = st.session_state.get("task_sel_optional")
        if gripper_columns[3].button(
            "Go home",
            key=f"arm_go_home_button_{arm.side}",
            use_container_width=True,
            disabled=gripper_disabled or not home_task or not enabled,
            help=(
                f"Move {arm.name} ({arm.side}) to the selected task's home pose "
                "(collection.start_qpos) with Flexiv's MoveJ, then release it. "
                "Needs a selected task and this arm's control enabled; only while "
                "no episode is running."
            ),
        ):
            if registry.move_home(arm.side, home_task):
                st.toast(f"Moving {arm.name} to the {home_task} home", icon="🏠")
            else:
                st.error("Could not reach the session daemon — see the Logs tab.")
        selected[arm.side] = enabled
    return selected


@st.cache_data(ttl=15, show_spinner=False)
def _inspect_policy_server(policy: str, host: str, port: int) -> PolicyServerInfo:
    """Briefly inspect one explicit Eval endpoint; cache across dashboard reruns."""
    return inspect_policy_server(policy, host, port)


def _render_policy_server_info(info: PolicyServerInfo) -> None:
    """Compact server/checkpoint summary with full metadata on hover."""
    dot = _status_dot(
        "green" if info.reachable and info.compatible else "red",
        (
            "compatible"
            if info.reachable and info.compatible
            else "incompatible"
            if info.reachable
            else "unavailable"
        ),
    )
    transport = "WebSocket" if info.transport == "websocket" else info.transport.upper()
    checkpoint = f" · checkpoint `{info.checkpoint}`" if info.checkpoint else ""
    state = (
        ""
        if info.reachable and info.compatible
        else " · incompatible"
        if info.reachable
        else " · unavailable"
    )
    with st.container(key="policy_server_details"):
        st.caption(
            f"{dot} **{info.display_type} · {transport}** · `{info.endpoint}`"
            f"{checkpoint}{camera_requirement_label(info)}{state}"
            f"{' · picked automatically' if info.picked_from else ''}",
            help=policy_server_help(info),
            unsafe_allow_html=True,
        )


def _record_task_home_pose(task: TaskInfo, sides: tuple[str, ...]) -> dict[str, list[float]]:
    """Persist raw qpos and the matching measured RDK TCP pose on ``task``."""
    arms = {arm.side: arm for arm in discover_arms()}
    if not sides:
        raise RuntimeError("select at least one arm to record a home pose")
    poses: dict[str, list[float]] = {}
    eef_poses: dict[str, list[float]] = {}
    for side in sides:
        arm = arms.get(side)
        if arm is None:
            raise RuntimeError(f"arm {side!r} is no longer configured")
        q = read_live_joint_positions(side)
        if q is None:
            raise RuntimeError(f"no live raw joint positions are available for {arm.name}")
        values = [float(value) for value in q]
        if len(values) != int(arm.dof):
            raise RuntimeError(
                f"{arm.name} published {len(values)} joints; expected {arm.dof}"
            )
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f"{arm.name} published a non-finite joint position")
        eef = read_live_stream(f"{side}/eef")
        if eef is None:
            raise RuntimeError(f"no live RDK TCP pose is available for {arm.name}")
        eef_values = [float(value) for value in eef]
        if len(eef_values) != 7 or not all(
            math.isfinite(value) for value in eef_values
        ):
            raise RuntimeError(
                f"{arm.name} published an invalid RDK TCP pose; expected "
                "[x,y,z,qw,qx,qy,qz]"
            )
        poses[side] = values
        eef_poses[side] = eef_values
    save_start_qpos(task.path, poses, eef_poses)
    return poses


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
        control_enabled = _render_next_run_arm_controls(
            registry,
            gripper_disabled=view.state != "viewing" or view.pending is not None,
        )

    with st.container(key="factr_leader_control_section"):
        _render_factr_section(registry)

    # Collection is launchable only from VIEWING with every rig camera streaming
    # and every follower arm publishing (the daemon additionally checks its
    # leader-stream requirements for collection/home-pose control).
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
    with st.container(key="task_control_row"):
        task_cols = st.columns(
            TASK_ROW_COLUMNS, gap="small", vertical_alignment="center"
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
    _configure_pedal_collection(registry, task, rig.name, control_enabled)
    skill_infos = _skills.discover()
    reset_info = _reset_skill_for_task(task, skill_infos)
    reset_skill_name = None if task is None else getattr(task, "reset_skill", None)
    reset_sides_selected = bool(
        reset_info is not None
        and all(control_enabled.get(side, False) for side in reset_info.sides)
    )
    home_pose_for_task = bool(
        task is not None
        and view.phase == "home_pose"
        and view.task == task.name
    )
    home_pose_launchable = bool(
        task is not None
        and view.state == "viewing"
        and view.pending is None
        and not view.arms_down
        and any(control_enabled.values())
    )
    collect_clicked = task_cols[2].button(
        "⇄ Collect" if switching else "▶ Collect",
        key="collection_launch",
        use_container_width=True,
        disabled=task is None or not (collection_launchable or switching),
        help=(
            "Teleoperated demonstration gathering (keyboard shortcut: C; the "
            "foot pedal toggles collection and a double tap resets the active "
            "run). While "
            "a run is active this switches to it: the current run stops (its "
            "episode saves), then collection starts — no manual retries."
        ),
    )
    if task is None:
        reset_collect_help = "Select a task first."
    elif not reset_skill_name:
        reset_collect_help = (
            f"Task `{task.name}` has no reset_skill. Add one to its task YAML."
        )
    elif reset_info is None:
        reset_collect_help = (
            f"Task `{task.name}` names reset skill `{reset_skill_name}`, but that "
            "skill is not available under skill.root."
        )
    elif not reset_sides_selected:
        reset_collect_help = (
            "Enable every arm taught in the reset skill before resetting and "
            f"collecting: {', '.join(reset_info.sides)}."
        )
    else:
        reset_collect_help = (
            f"Run `{reset_info.name}` first, then automatically start Collection "
            "only if reset finishes successfully. Stop or failure cancels Collection."
        )
    reset_collect_clicked = task_cols[3].button(
        "↺ Reset + Collect",
        key="reset_collect",
        use_container_width=True,
        disabled=(
            task is None
            or reset_info is None
            or not reset_sides_selected
            or not collection_launchable
            or view.pending is not None
        ),
        help=reset_collect_help,
    )
    home_pose_clicked = task_cols[4].button(
        "Save home pose" if home_pose_for_task else "Record home pose",
        key="home_pose_record",
        use_container_width=True,
        disabled=(
            task is None
            or view.state == "saving"
            or (not home_pose_for_task and not home_pose_launchable)
        ),
        help=(
            "Save the followers' current raw qpos to this task YAML and stop control."
            if home_pose_for_task
            else "First click enables leader control for the selected arms. Position "
                 "the followers, then click again to save their raw qpos as this "
                 "task's collection home pose. No episode is recorded."
        ),
    )
    if task is not None:
        if task_cols[5].button(
            "✏️", key="task_edit", use_container_width=True,
            help=f"Open conf/task/{task.path.name} in VSCode on this machine.",
        ):
            result = open_in_vscode(task.path)
            st.toast(result.message, icon="📝") if result.ok else st.warning(result.message)
        if collect_clicked:
            _launch(
                registry, task, "collection", rig.name,
                control_enabled=control_enabled, switch=switching,
            )
        if reset_collect_clicked and reset_info is not None:
            try:
                registry.reset_and_collect(
                    task,
                    reset_info.name,
                    rig.name,
                    control_enabled=control_enabled,
                )
            except RuntimeError as exc:
                st.error(str(exc), icon="⚠️")
            else:
                st.rerun()
        if home_pose_clicked:
            capture_key = "_home_pose_capture"
            if home_pose_for_task:
                capture = st.session_state.get(capture_key) or {}
                saved_sides = capture.get("sides") if capture.get("task") == task.name else None
                sides = tuple(saved_sides or (
                    side for side, enabled in control_enabled.items() if enabled
                ))
                try:
                    poses = _record_task_home_pose(task, sides)
                except Exception as exc:  # noqa: BLE001 - keep control active on save failure
                    st.error(f"Could not record home pose: {exc}", icon="⚠️")
                else:
                    summary = ", ".join(
                        f"{side} ({len(q)} joints)" for side, q in poses.items()
                    )
                    if registry.stop_active():
                        st.session_state.pop(capture_key, None)
                        st.toast(
                            f"Saved home pose to {task.path.name}: {summary}", icon="🏠"
                        )
                        st.rerun()
                    else:
                        st.error(
                            f"Saved home pose to {task.path.name}, but could not "
                            "stop control. Use the Stop button before continuing.",
                            icon="⚠️",
                        )
            else:
                sides = tuple(
                    side for side, enabled in control_enabled.items() if enabled
                )
                st.session_state[capture_key] = {
                    "task": task.name,
                    "sides": sides,
                }
                try:
                    registry.launch(
                        task,
                        "home_pose",
                        rig.name,
                        control_enabled=control_enabled,
                    )
                except RuntimeError as exc:
                    st.session_state.pop(capture_key, None)
                    st.error(str(exc), icon="⚠️")
                else:
                    st.rerun()
    _render_task_leader_controls(registry, task)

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
        "Policy type", [AUTO_POLICY, "default", *discover_policies()],
        key="eval_policy_type",
        label_visibility="collapsed",
        help=EVAL_POLICY_TYPE_HELP,
    )
    policy = None if policy_choice in (AUTO_POLICY, "default") else policy_choice
    # Local policy types (e.g. a streaming policy program) have no policy
    # server, so no host/port override and no server probe.
    local_policy = policy is not None and policy_is_local(policy)
    local_help = f"Unused: the '{policy}' policy runs locally, without a server."
    by_alias = {h.alias: h.address for h in policy_server_hosts()}
    host_choice = eval_cols[2].selectbox(
        "Policy host", ["default", *by_alias], key="eval_policy_host",
        label_visibility="collapsed", disabled=local_policy,
        help=local_help if local_policy else (
            "Policy server for this eval run (overrides policy.host with the "
            "Host's real address). Localhost is always available; remote "
            "options come from ~/.ssh/config. "
            "'default' uses the task's policy config."
        ),
    )
    host = None if local_policy else by_alias.get(host_choice)
    port_raw = eval_cols[3].text_input(
        "Policy port", key="eval_policy_port", placeholder="port",
        label_visibility="collapsed", disabled=local_policy,
        help=local_help if local_policy else (
            "Policy server port for this eval run (overrides policy.port). "
            "Blank uses the task's policy config."
        ),
    )
    port, port_error = (None, None) if local_policy else _parse_port(port_raw)
    # "auto": ask the server what it is and use the profile that serves it.
    # Blank host/port come from the task's policy config, so nothing has to be
    # typed. A task whose configured policy runs locally has no server to ask
    # and launches from its config, as with "default".
    auto_info = None
    auto_local = None
    auto_error = None
    if policy_choice == AUTO_POLICY and port_error is None:
        try:
            configured, auto_host, auto_port = eval_policy_endpoint(
                _arms.compose_overrides(), None if task is None else task.name, host, port,
            )
        except Exception as exc:  # noqa: BLE001 - informational; keep the controls usable
            auto_error = f"Could not resolve the task's policy endpoint: {exc}"
        else:
            if policy_is_local(configured):
                auto_local = configured
            else:
                auto_info = _inspect_policy_server(AUTO_POLICY, auto_host, auto_port)
                policy = auto_policy_type(auto_info)
                auto_error = auto_policy_problem(auto_info)
    # The server may name the cameras it needs. This rig's cameras are fixed by
    # its config (nothing to assign), so the list is only checked against them.
    server_info = auto_info
    if server_info is None and policy is not None and host is not None and port is not None:
        server_info = _inspect_policy_server(policy, host, port)
    _required_cameras, camera_error = camera_requirement(
        server_info, _cameras.rig_camera_ids()
    )
    if eval_cols[4].button(
        "⇄ Eval" if switching else "▶ Eval",
        key="eval_launch",
        type="primary", use_container_width=True,
        disabled=(
            task is None
            or not (_eval_launchable(view) or switching)
            or port_error is not None
            or auto_error is not None
            or camera_error is not None
        ),
        help=(
            "Online policy rollout (needs the policy server reachable, unless "
            "the policy type runs locally; FACTR leaders may be offline). If a follower has its E-stop pressed or "
            "reports another unsafe operational state, Eval automatically runs "
            "dry: policy predictions are visualized but no arm is commanded. "
            "While a run is active this switches to it after the current run stops."
        ),
    ) and task is not None:
        _launch(
            registry, task, "eval", rig.name,
            policy=policy, host=host, port=port,
            control_enabled=control_enabled, switch=switching,
            ignore_policy_gripper=_eval_ignores_policy_gripper(),
        )
    st.checkbox(
        "Ignore policy gripper",
        key=EVAL_IGNORE_GRIPPER_KEY,
        help=(
            "Per run: the policy's gripper commands never reach the hand, so the "
            "gripper stays wherever it is. Raw predictions are still recorded."
        ),
    )
    reset_configured = bool(reset_skill_name)
    if reset_configured:
        if reset_info is None:
            reset_help = (
                f"Task `{task.name}` names reset skill `{reset_skill_name}`, but "
                "that skill is not available under skill.root. Teach or rename "
                "the reset demonstration first."
            )
        elif not reset_sides_selected:
            reset_help = (
                "Enable every arm taught in the reset skill before running it: "
                f"{', '.join(reset_info.sides)}."
            )
        else:
            reset_help = (
                f"Run `{reset_info.name}` to restore the physical scene for this "
                "task. During an active run, the current episode is stopped and "
                "saved before reset starts."
            )
        if eval_cols[5].button(
            "⇄ Reset task" if switching else "↺ Reset task",
            key="task_reset",
            use_container_width=True,
            disabled=(
                reset_info is None
                or not reset_sides_selected
                or not (_eval_launchable(view) or switching)
            ),
            help=reset_help,
        ) and task is not None and reset_info is not None:
            try:
                registry.launch_skill(
                    reset_info.name,
                    rig.name,
                    task=task.name,
                    control_enabled=control_enabled,
                    switch=switching,
                )
            except RuntimeError as exc:
                st.error(str(exc), icon="⚠️")
            else:
                st.rerun()
    if port_error:
        st.caption(f":red[{port_error}]")
    elif local_policy:
        st.caption(f":gray[policy → {policy} ({policy_local_note(policy)})]")
    elif auto_local is not None:
        st.caption(f":gray[policy → {auto_local} ({policy_local_note(auto_local)} · task config)]")
    elif auto_error is not None:
        st.caption(f":red[{auto_error}]")
    elif server_info is not None:
        if camera_error is not None:
            st.caption(f":red[{camera_error}]")
        _render_policy_server_info(server_info)
    elif policy is not None or host is not None or port is not None:
        st.caption(
            f":gray[policy → {policy or 'config type'} @ "
            f"{host or 'config host'}:{port or 'config port'}]"
        )

    _render_eval_outcome_controls(registry, view)
    _render_active_run_stop(registry)

    if view.run_active:
        st.caption(
            "A run is active — ⇄ switches straight to a new run (the current "
            "episode saves first), ■ Stop / one pedal tap ends it, and a pedal "
            "double tap resets it."
        )
    elif view.state == "starting":
        st.caption("Session starting — arms and cameras coming up…")
    elif view.state == "down":
        st.caption("Session daemon is not running — see the Logs tab.")

    # The zero-height keyboard bridge still owns a Streamlit layout node. Keep
    # it after all control rows so it cannot alter Task↔Skill spacing.
    _collection_keybinds()


def _render_task_leader_controls(
    registry: _runner.RunRegistry,
    task: TaskInfo | None,
) -> None:
    """One task-aware, live-state leader toggle between Task and Skill."""
    view = registry.session_view()
    with st.container(key="task_leader_control_row"):
        columns = st.columns(
            LEADER_ROW_COLUMNS, gap="small", vertical_alignment="center"
        )
    columns[0].markdown(
        '<h4 class="dfc-inline-control-label">Leaders</h4>',
        unsafe_allow_html=True,
    )
    sides = configured_leader_sides()
    statuses = [_arms.read_leader_grav_comp_status(side) for side in sides]
    live_action = _factr_toggle_action(
        [_arms.grav_comp_state(status) for status in statuses]
    )
    action = live_action
    optimistic = st.session_state.get(_TASK_LEADER_ACTION_KEY)
    if isinstance(optimistic, dict):
        expected = optimistic.get("action")
        expires_at = optimistic.get("expires_at")
        if expected not in {"enable", "disable"} or not isinstance(
            expires_at, (int, float)
        ):
            st.session_state.pop(_TASK_LEADER_ACTION_KEY, None)
        elif live_action == expected or time.monotonic() >= expires_at:
            st.session_state.pop(_TASK_LEADER_ACTION_KEY, None)
        else:
            action = expected
    toggle_key = "task_leaders_toggle"
    columns[5].markdown(
        _factr_toggle_button_css(
            toggle_key, solid=action == "enable", color="#16a34a"
        ),
        unsafe_allow_html=True,
    )
    label = {
        "enable": "▶ Enable leaders",
        "disable": "■ Disable leaders",
        None: "Leaders unavailable",
    }[action]
    enable_blocked = bool(
        action == "enable"
        and (
            task is None
            or view.state != "viewing"
            or view.pending is not None
        )
    )
    if action == "enable" and task is not None:
        help_text = (
            "Enable every configured FACTR leader for the selected task. This "
            "sets the task's saved home pose as the null-space target, enables "
            "null-space regulation and follower force feedback, then starts "
            "the gravity/static-friction/master torque ramp."
        )
    elif action == "enable":
        help_text = (
            "Select a task first so its saved home pose can be used for "
            "null-space regulation."
        )
    elif action == "disable":
        help_text = (
            "De-energize every FACTR leader through the existing three-second "
            "master torque ramp, then explicitly disable force feedback and "
            "null-space regulation. During leader control this also stops the "
            "run so the followers hold safely."
        )
    else:
        help_text = "Wait for live leader status before changing leader torque."
    clicked = columns[1].button(
        label,
        key=toggle_key,
        use_container_width=True,
        disabled=(
            not sides
            or action is None
            or view.state in {"down", "starting"}
            or enable_blocked
        ),
        help=help_text,
    )
    if clicked and action == "enable" and task is not None:
        ok = registry.enable_leaders(task.name)
        if ok:
            st.session_state[_TASK_LEADER_ACTION_KEY] = {
                "action": "disable",
                "expires_at": time.monotonic() + _TASK_LEADER_ACTION_TTL_S,
            }
            st.toast(
                f"Enabling leaders for task `{task.name}`…", icon="🤖"
            )
            st.rerun()
        else:
            st.warning("Session daemon not reachable.", icon="⚠️")
    elif clicked and action == "disable":
        ok = registry.disable_leaders()
        if ok:
            st.session_state[_TASK_LEADER_ACTION_KEY] = {
                "action": "enable",
                "expires_at": time.monotonic() + _TASK_LEADER_ACTION_TTL_S,
            }
            st.toast("Disabling leaders over three seconds…", icon="🔻")
            st.rerun()
        else:
            st.warning("Session daemon not reachable.", icon="⚠️")


def _render_eval_outcome_controls(registry: _runner.RunRegistry, view) -> None:
    """Finish the current eval with one success/failure click."""
    if view.state != "eval":
        return
    # Streamlit can re-execute this page while an imported SessionView class and
    # cached RunRegistry instance still predate this feature. Keep that live
    # upgrade usable until Reset services replaces the daemon and its facade.
    cache_key = (
        f"eval_outcome:{getattr(view, 'run_id', '')}:"
        f"{getattr(view, 'run_seq', 0)}"
    )
    reported_success = getattr(view, "eval_success", None)
    if reported_success is not None:
        st.session_state[cache_key] = reported_success
    selected_success = st.session_state.get(cache_key)
    with st.container(key="eval_outcome_row"):
        st.caption("Episode outcome · one click labels, stops, and saves this eval")
        success_col, failure_col = st.columns(2, gap="small")
        success = success_col.button(
            "✓ Success" + (" · selected" if selected_success is True else ""),
            key="eval_success",
            type="primary" if selected_success is True else "secondary",
            use_container_width=True,
            help="Record metrics.success=true, stop the eval, and save its episode.",
        )
        failure = failure_col.button(
            "✕ Failure" + (" · selected" if selected_success is False else ""),
            key="eval_failure",
            type="primary" if selected_success is False else "secondary",
            use_container_width=True,
            help="Record metrics.success=false, stop the eval, and save its episode.",
        )
    if success or failure:
        selected = bool(success)
        setter = getattr(registry, "set_eval_success", None)
        if setter is None:
            manager = registry.manager
            setter = getattr(manager, "set_eval_success", None)
            if setter is None:
                setter = lambda value: manager.send(  # noqa: E731
                    {"cmd": "set_eval_success", "success": value}
                )
        if setter(selected):
            st.session_state[cache_key] = selected
            if registry.stop_active():
                st.toast(
                    f"Eval marked {'success' if selected else 'failure'} · saving episode"
                )
                st.rerun(scope="app")
            else:
                st.error(
                    "Outcome was recorded, but the session daemon did not accept the "
                    "stop request. Use Stop to save the episode."
                )
        else:
            st.error("Could not reach the session daemon; outcome was not recorded.")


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
            config, side, ("gripper_spring", "stiffness_nm_per_rad")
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
                "- Gripper torsional spring — "
                f"{_factr_state_label(_factr_term_state(gripper, master))}",
            ]
        )
    lines.append(
        "\nThe leader torque output is the final hardware gate. Gravity and "
        "friction share one live ramp; follower feedback uses the other. The "
        "gripper spring follows the leader's master torque ramp."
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


#: Session-state key of the Eval row's "Ignore policy gripper" toggle.
EVAL_IGNORE_GRIPPER_KEY = "eval_ignore_policy_gripper"


def _eval_ignores_policy_gripper() -> bool:
    return bool(st.session_state.get(EVAL_IGNORE_GRIPPER_KEY, False))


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
    ignore_policy_gripper: bool = False,
) -> None:
    """Launch (or ⇄ switch to) a run, surfacing a refusal inline."""
    try:
        registry.launch(
            task, phase, rig, policy=policy, host=host, port=port,
            control_enabled=control_enabled, switch=switch,
            ignore_policy_gripper=ignore_policy_gripper,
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
        label = "■ Stop [Space / Pedal]"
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
    if alert.get("kind") == "warning":
        # An arm left control (limit, reflex, E-stop): name the cause, no log.
        st.toast(alert["detail"], icon="⚠️", duration="long")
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
        pending_phase = view.pending.get("phase") or "?"
        if view.pending.get("after_success_run_seq") is not None:
            st.info(
                f"↺ Reset in progress — **{pending_phase}** starts automatically "
                "after a successful reset. Stop or failure cancels it.",
                icon="⏳",
            )
        else:
            st.info(
                f"⇄ Switching to **{pending_phase}** — the current run is "
                "stopping / the arms are winding down; the new run starts "
                "automatically.",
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
    """Bind C for collection start and Space for any active-run stop.

    The pedal is deliberately handled through its dedicated Linux event device,
    not as its programmable keyboard character, so typing cannot trigger it.
    """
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
            } else if (event.code === 'Space' || key === ' ') {
              button = host.document.querySelector(
                '.st-key-collection_stop button, .st-key-run_stop button'
              );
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


def _task_for_skill(
    info: _skills.SkillInfo, tasks: list[TaskInfo]
) -> TaskInfo | None:
    """Resolve a taught skill's stable provenance to its task config.

    Newly taught skills carry ``source.task_name``. The repo/instruction checks
    keep older skill files launchable and migrate them naturally the next time
    they are taught.
    """
    source = info.source or {}
    task_name = str(source.get("task_name") or "")
    repo_id = str(source.get("repo_id") or "")
    instruction = str(source.get("task") or "")
    for task in tasks:
        if task_name and task.name == task_name:
            return task
    for task in tasks:
        if repo_id and repo_id in {task.collection_repo_id, task.eval_repo_id}:
            return task
    for task in tasks:
        if instruction and instruction == task.language_instruction:
            return task
    return None


def _reset_skill_for_task(
    task: TaskInfo | None,
    infos: list[_skills.SkillInfo],
) -> _skills.SkillInfo | None:
    """Resolve a task's configured reset only when its skill file is available."""
    reset_skill = None if task is None else getattr(task, "reset_skill", None)
    if not reset_skill:
        return None
    return next((info for info in infos if info.name == reset_skill), None)


def _render_skill_bar(registry: _runner.RunRegistry) -> None:
    """Compact sidebar controls for taught-skill management and replay.

    Repeat launches a ``skill`` run through the session daemon — the same
    lifecycle as Collection/Eval (arms get the skill coefficients, the skill
    consumer streams the trajectory, Stop lives in the status panel), so all the
    usual guardrails apply. Replays are recorded with the skill's source task,
    including that task's observation and camera schema. Skills are taught from
    the **Storage** tab: each episode row has a 🎓 Teach button beside ▶ replay.
    """
    view = registry.session_view()
    infos = _skills.discover()
    if not infos:
        with st.container(key="skill_control_row"):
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
    with st.container(key="skill_control_row"):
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
    task = _task_for_skill(info, discover_tasks())
    launchable = view.state == "viewing" and task is not None
    if actions[2].button(
        "▶ Repeat", key="repeat_launch", type="primary",
        use_container_width=True, disabled=not launchable,
        help="Retrace this skill on the live arm(s): move to its start pose, then "
             "replay and record the taught joint trajectory under its source "
             "task. Stop from the status panel.",
    ):
        try:
            registry.launch_skill(
                info.name, _arms.active_rig() or "", task=task.name
            )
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
        + (f" · task `{task.name}`" if task is not None else "")
        + (f" · taught {info.created}" if info.created else "")
    )
    if task is None:
        st.warning(
            "This skill's source does not match a configured task, so it cannot "
            "be replayed or recorded. Teach it again from that task's Demo view "
            "to attach the task identity.",
            icon="⚠️",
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


def _clear_rollout_selection(refs) -> None:
    """Clear exactly the visible rollout checkboxes from a button callback."""
    for repo_id, index in refs:
        st.session_state.pop(_sel_key(repo_id, int(index)), None)


def _select_all_rollouts(refs) -> None:
    """Select visible rollout checkboxes from a pre-render button callback."""
    for repo_id, index in refs:
        st.session_state[_sel_key(repo_id, int(index))] = True


_OOPSIE_ANNOTATOR_SERVICE_KEY = "oopsie_annotator_service"


def _close_oopsie_annotator() -> None:
    """Persist final attrs and stop only the disposable annotation helper."""
    service = st.session_state.pop(_OOPSIE_ANNOTATOR_SERVICE_KEY, None)
    if service is not None:
        service.stop()


def _refresh_oopsie_conversion_runtime() -> None:
    """Load the current sink implementation into a hot-reloaded dashboard."""
    # Streamlit re-executes app.py but retains imported package modules. This is
    # especially visible when a newly recorded feature gains an OopsieData
    # conversion path: the page and button update while prepare_task_workspace
    # remains bound to the old sink class. Reload the leaf module and update the
    # two globals used by the already-imported annotation bridge.
    from dual_flexiv_control.datasets.sinks import oopsie as oopsie_sink

    refreshed = importlib.reload(oopsie_sink)
    # The bridge itself owns the projected reader used during workspace
    # preparation, so refresh it as well before rebinding the mutually
    # type-checked sink and identity classes.
    importlib.reload(_oopsie_annotator)
    _oopsie_annotator.OopsieIdentity = refreshed.OopsieIdentity
    _oopsie_annotator.OopsieSink = refreshed.OopsieSink


@st.dialog(
    "Annotate rollouts",
    width="large",
    icon="📝",
    on_dismiss=_close_oopsie_annotator,
)
def _render_oopsie_annotation_dialog(service, scope_label: str) -> None:
    """Embed the installed OopsieData annotator without recreating its form."""
    workspace = service.workspace
    st.caption(
        f"Official OopsieData annotator · `{scope_label}` · "
        f"{len(workspace.targets)} rollout(s) "
        f"· annotator `{workspace.annotator}`"
    )
    components.iframe(
        _browser_url(service.url),
        height=860,
        scrolling=False,
    )
    if service.error:
        st.warning(service.error, icon="⚠️")
    st.caption(
        "The official Save annotation action writes native HDF5 attrs; DFC mirrors "
        "those attrs into the dataset sidecar automatically. Source rollout files stay "
        "read-only."
    )
    if st.button("Close annotator", use_container_width=True):
        _close_oopsie_annotator()
        st.rerun(scope="app")


def _render_task_annotation(
    group: _StorageTaskGroup,
    registry: _runner.RunRegistry,
) -> None:
    """Launch one OopsieData workspace containing every rollout in the task."""
    datasets = _storage_datasets_for_kind(group, None)
    rollout_count = sum(dataset.num_episodes for dataset in datasets)
    annotator = _active_cluster_username()
    active = registry.active()
    recording_locked = active is not None and active.phase in (
        "collection",
        "eval",
        "skill",
    )

    columns = st.columns([3, 1.25], vertical_alignment="center")
    columns[0].caption(
        "Task annotation always includes every Demo, Skill, and Eval rollout in "
        f"`{group.label}`, regardless of the rollout filter."
    )
    if columns[1].button(
        f"📝 Annotate task ({rollout_count})",
        key=f"stor_annotate_task::{group.key}",
        use_container_width=True,
        disabled=(
            rollout_count <= 0
            or not annotator
            or recording_locked
        ),
        help=(
            "Convert every rollout belonging to this Storage task to complete "
            "OopsieData episodes, then review and save per-user annotations in the "
            "official tool. Episode checkbox selection and the rollout filter do not "
            "change this task-wide scope."
        ),
    ):
        _close_oopsie_annotator()
        _refresh_oopsie_conversion_runtime()
        try:
            with st.spinner(
                "Converting the complete task and opening the official OopsieData "
                "annotator…"
            ):
                sources = tuple(
                    (dataset, tuple(_storage.list_episodes(dataset)))
                    for dataset in datasets
                    if dataset.num_episodes > 0
                )
                service = _oopsie_annotator.start_task_service(
                    sources,
                    annotator,
                )
        except Exception as exc:  # noqa: BLE001 - leave Storage usable
            st.error(f"Could not open OopsieData annotator: {exc}", icon="⚠️")
        else:
            st.session_state[_OOPSIE_ANNOTATOR_SERVICE_KEY] = service
            _render_oopsie_annotation_dialog(service, group.label)


def _render_selected_episode_download(
    ds,
    episodes,
    selected: list[int],
    *,
    locked: bool,
    download_server,
) -> None:
    """Build and publish one archive for the currently selected episodes."""
    labels = tuple(_storage.DOWNLOAD_FORMATS.values())
    by_label = {label: key for key, label in _storage.DOWNLOAD_FORMATS.items()}
    controls = st.columns([1, 3])
    selected_label = controls[0].selectbox(
        "Download format",
        labels,
        key=f"stor_download_format::{ds.repo_id}",
        help="LeRobot creates a reindexed dataset; HDF5 uses OopsieData format v1.",
    )
    format_key = by_label[selected_label]
    cluster_username = ""
    if format_key == "oopsie":
        cluster_username = _active_cluster_username()
        controls[0].caption(
            f"Operator: `{cluster_username or 'unavailable'}` · cluster username",
            help=(
                "The OopsieData operator name is the username configured for cluster "
                "authentication. The lab ID comes from contributor_config.yaml."
            ),
        )

    signature = (ds.repo_id, tuple(selected), format_key, cluster_username)
    ready_key = f"stor_download_ready::{ds.repo_id}"
    ready = st.session_state.get(ready_key)
    if ready is not None and ready.get("signature") != signature:
        st.session_state.pop(ready_key, None)
        ready = None

    disabled = (
        locked
        or not selected
        or download_server is None
        or (format_key == "oopsie" and not cluster_username)
    )
    chosen = [episode for episode in episodes if episode.index in set(selected)]
    if controls[1].button(
        f"Build selected download ({len(selected)})",
        key=f"stor_download_build::{ds.repo_id}",
        use_container_width=True,
        disabled=disabled,
    ):
        try:
            with st.spinner(f"Building {_storage.DOWNLOAD_FORMATS[format_key]} archive…"):
                bundle = _storage.selected_episode_download(
                    ds,
                    chosen,
                    format_key,
                    cluster_username=cluster_username,
                )
                url = _browser_url(
                    download_server.register_archive(
                        bundle.filename,
                        files={item.archive_path: item.path for item in bundle.files},
                    )
                )
        except Exception as exc:  # noqa: BLE001 - report conversion failure in the tab
            st.session_state.pop(ready_key, None)
            st.error(f"Could not build selected download: {exc}", icon="⚠️")
        else:
            ready = {
                "signature": signature,
                "url": url,
                "filename": bundle.filename,
                "size_bytes": bundle.size_bytes,
            }
            st.session_state[ready_key] = ready

    if ready is not None:
        controls[1].link_button(
            f"⬇ Download {ready['filename']} · "
            f"{_storage.human_size(ready['size_bytes'])}",
            ready["url"],
            use_container_width=True,
        )
    elif format_key == "oopsie":
        st.caption(
            "OopsieData export requires a configured contributor lab ID and measured "
            "gripper opening width in every selected episode."
        )


def _do_delete(ds, indices: list[int] | None) -> None:
    """Delete episodes (or the whole dataset if ``indices`` is None), then rerun."""
    try:
        if indices is None:
            _storage.delete_dataset(ds)
            msg = f"Removed task recording `{ds.repo_id}`."
        else:
            result = _storage.delete_episodes(ds, indices)
            msg = (
                f"Removed task recording `{ds.repo_id}`."
                if result == "dataset-removed"
                else f"Deleted {len(indices)} episode(s) from `{ds.repo_id}`; re-indexed."
            )
    except Exception as exc:  # noqa: BLE001 - report, don't crash the page
        st.error(f"Delete failed: {exc}")
        return
    # Checkbox keys were instantiated earlier in this Streamlit run. Mutating
    # them here raises StreamlitAPIException, so clear them at the start of the
    # next Storage fragment render instead.
    st.session_state["_stor_clear_repos"] = (ds.repo_id,)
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


def _do_delete_rollouts(dataset_by_repo, selections: dict[str, list[int]]) -> None:
    """Delete selected rollouts across the unified table, then refresh it."""
    deleted = 0
    touched: list[str] = []
    try:
        for repo_id, indices in selections.items():
            ds = dataset_by_repo[repo_id]
            _storage.delete_episodes(ds, indices)
            deleted += len(indices)
            touched.append(repo_id)
    except Exception as exc:  # noqa: BLE001 - report, don't crash the page
        st.error(f"Delete failed after removing {deleted} rollout(s): {exc}")
        if touched:
            st.session_state["_stor_clear_repos"] = tuple(touched)
        return

    st.session_state["_stor_clear_repos"] = tuple(touched)
    st.session_state.pop("stor_pending", None)
    open_replay = st.session_state.get("replay_target")
    if open_replay and open_replay[0] in touched:
        st.session_state.pop("replay_target", None)
        st.session_state.pop("replay_logged", None)
    st.toast(f"Deleted {deleted} rollout(s).", icon="🗑️")
    st.rerun()


@st.dialog("Move selected rollouts", width="small", icon="↪️")
def _render_move_rollouts_dialog(
    dataset_by_repo,
    selections: dict[str, list[int]],
    registry: _runner.RunRegistry,
) -> None:
    """Confirm a selected-rollout move into a new or existing Storage task."""
    sources = [dataset_by_repo[repo_id] for repo_id in selections]
    count = sum(len(indices) for indices in selections.values())
    st.write(
        f"Move **{count} rollout(s)** from {len(sources)} recording(s). Source "
        "recordings are reindexed after the move."
    )
    destination_mode = st.segmented_control(
        "Destination type",
        ("Existing storage path", "New storage path"),
        default="Existing storage path",
        key="stor_move_destination_mode",
        selection_mode="single",
        required=True,
        width="stretch",
    )

    destinations = None
    existing_destinations = None
    task_name = None
    name_error = ""
    if destination_mode == "New storage path":
        task_name = st.text_input(
            "New task name",
            key="stor_move_task_name",
            placeholder="example_task",
            help=(
                "Used as the Storage task and dataset name. The original rollout "
                "language instruction is retained; this does not create a runnable task YAML."
            ),
        )
        if task_name.strip():
            try:
                destinations = _storage.storage_task_destinations(sources, task_name)
            except (TypeError, ValueError) as exc:
                name_error = str(exc)
                st.error(name_error, icon="⚠️")
            else:
                st.caption(
                    "New recording(s): "
                    + ", ".join(f"`{repo_id}`" for repo_id in destinations.values())
                )
    else:
        all_datasets = _storage.discover_datasets(_storage.collection_root())
        source_repos = {source.repo_id for source in sources}
        existing_destinations = {}
        for kind in sorted({source.kind for source in sources}):
            candidates = [
                dataset
                for dataset in all_datasets
                if dataset.kind == kind and dataset.repo_id not in source_repos
            ]
            selected_destination = st.selectbox(
                f"Existing {kind} storage path",
                candidates,
                key=f"stor_move_existing_{kind}",
                index=None,
                placeholder=(
                    f"Select an existing {kind} recording…"
                    if candidates
                    else f"No other {kind} recordings available"
                ),
                disabled=not candidates,
                format_func=lambda dataset: dataset.repo_id.removeprefix("dfc/"),
            )
            if selected_destination is not None:
                existing_destinations[kind] = selected_destination
        if len(existing_destinations) == len({source.kind for source in sources}):
            destinations = {
                kind: dataset.repo_id
                for kind, dataset in existing_destinations.items()
            }
            st.caption(
                "Append to: "
                + ", ".join(f"`{repo_id}`" for repo_id in destinations.values())
            )

    active = registry.active()
    recording_locked = active is not None and active.phase in (
        "collection",
        "eval",
        "skill",
    )
    if recording_locked:
        st.warning("A rollout started while this dialog was open; stop it first.")

    if st.button(
        f"↪️ Move {count} rollout(s)",
        type="primary",
        use_container_width=True,
        disabled=(
            destinations is None
            or bool(name_error)
            or recording_locked
        ),
    ):
        try:
            with st.spinner("Building and validating the moved recordings…"):
                result = _storage.move_episodes_to_task(
                    _storage.collection_root(),
                    [
                        (dataset_by_repo[repo_id], indices)
                        for repo_id, indices in selections.items()
                    ],
                    task_name,
                    existing_destinations=existing_destinations,
                )
        except Exception as exc:  # noqa: BLE001 - keep the dialog open with context
            st.error(f"Could not move selected rollouts: {exc}", icon="⚠️")
            return

        touched = tuple(selections)
        st.session_state["_stor_clear_repos"] = touched
        replay_target = st.session_state.get("replay_target")
        if replay_target and replay_target[0] in selections:
            st.session_state.pop("replay_target", None)
            st.session_state.pop("replay_logged", None)
        st.session_state["_stor_clear_move_destination"] = True
        _storage.reset()
        st.toast(
            f"Moved {result.moved_episodes} rollout(s) to `{result.task_name}`.",
            icon="↪️",
        )
        st.rerun()


def _apply_staged_storage_state() -> None:
    """Apply widget-state cleanup before the unified table is instantiated."""
    if st.session_state.pop("_stor_clear_move_destination", False):
        st.session_state.pop("stor_move_task_name", None)
        st.session_state.pop("stor_move_destination_mode", None)
        for key in tuple(st.session_state):
            if key.startswith("stor_move_existing_"):
                st.session_state.pop(key, None)
    for repo_id in st.session_state.pop("_stor_clear_repos", ()):
        _clear_selection(repo_id)


def _render_delete_dataset_button(ds) -> None:
    """A 'delete entire dataset' control (used for empty/corrupt datasets)."""
    if st.button(
        "🗑️ Delete task recording", type="primary", use_container_width=True,
        key=f"stor_delds::{ds.repo_id}",
    ):
        st.session_state["stor_pending"] = {"repo_id": ds.repo_id, "whole": True}
        st.rerun(scope="fragment")


def _render_storage_delete_confirmation(ds) -> bool:
    """Render this recording's pending destructive-action gate, if any."""
    pending = st.session_state.get("stor_pending")
    if not pending or pending.get("repo_id") != ds.repo_id:
        return False
    whole = pending.get("whole", False)
    idxs = pending.get("indices")
    if whole or (idxs is not None and len(idxs) >= ds.num_episodes):
        target = "the **entire task recording**"
    else:
        target = f"**{len(idxs)} episode(s)**: {idxs}"
    st.error(f"Delete {target}? This cannot be undone.")
    actions = st.columns(2)
    if actions[0].button(
        "✓ Confirm delete", type="primary", use_container_width=True,
    ):
        _do_delete(ds, None if whole else idxs)
    if actions[1].button("Cancel", use_container_width=True):
        st.session_state.pop("stor_pending", None)
        st.rerun(scope="fragment")
    return True


def _render_rollout_delete_confirmation(dataset_by_repo) -> bool:
    """Render one confirmation gate for the unified table's selection."""
    pending = st.session_state.get("stor_pending")
    selections = pending.get("rollouts") if pending else None
    if not selections:
        return False
    valid = {
        repo_id: [int(index) for index in indices]
        for repo_id, indices in selections.items()
        if repo_id in dataset_by_repo and indices
    }
    if not valid:
        st.session_state.pop("stor_pending", None)
        return False
    count = sum(len(indices) for indices in valid.values())
    recordings = len(valid)
    scope = f" across {recordings} recordings" if recordings > 1 else ""
    st.error(f"Delete **{count} rollout(s)**{scope}? This cannot be undone.")
    actions = st.columns(2)
    if actions[0].button(
        "✓ Confirm delete",
        type="primary",
        use_container_width=True,
        key="stor_confirm_rollouts",
    ):
        _do_delete_rollouts(dataset_by_repo, valid)
    if actions[1].button(
        "Cancel", use_container_width=True, key="stor_cancel_rollouts"
    ):
        st.session_state.pop("stor_pending", None)
        st.rerun(scope="fragment")
    return True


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
            disabled=fit is None,
        ):
            try:
                path = _calibration.apply_to_leader(
                    side,
                    offsets,
                    flips_sorted,
                    gripper_open=grip_open,
                    gripper_closed=grip_closed,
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
                ),
                language="yaml",
            )


def _storage_task_groups(
    tasks: list[TaskInfo],
    datasets,
) -> list[_StorageTaskGroup]:
    """Join recorded demos, evals, and skill replays under one task identity.

    Current assets resolve through task-config repo IDs first. Recording sidecars
    provide a second, stable link. Taught skill definitions are deliberately not
    storage assets and never create task groups here; only their recorded replays
    do. Anything older or configured elsewhere becomes a repo-named fallback
    group so Storage never hides data merely because its task YAML has moved on.
    """
    collection_tasks: dict[str, TaskInfo] = {}
    eval_tasks: dict[str, TaskInfo] = {}
    instruction_tasks: dict[str, TaskInfo] = {}
    named_tasks: dict[str, TaskInfo] = {}
    for task in tasks:
        if task.collection_repo_id:
            collection_tasks.setdefault(task.collection_repo_id, task)
        if task.eval_repo_id:
            eval_tasks.setdefault(task.eval_repo_id, task)
        instruction_tasks.setdefault(task.language_instruction, task)
        named_tasks.setdefault(task.name, task)

    grouped: dict[str, dict] = {}

    def task_group(task: TaskInfo) -> dict:
        return grouped.setdefault(
            f"task:{task.name}",
            {
                "key": f"task:{task.name}",
                "label": task.name,
                "demonstrations": [],
                "evaluations": [],
                "skill_recordings": [],
            },
        )

    def repo_group(repo_id: str, *, label_hint: str = "") -> dict:
        clean = repo_id.rstrip("/") or "recording"
        label = label_hint or clean.rsplit("/", 1)[-1]
        return grouped.setdefault(
            f"repo:{clean}",
            {
                "key": f"repo:{clean}",
                "label": label,
                "demonstrations": [],
                "evaluations": [],
                "skill_recordings": [],
            },
        )

    for dataset in datasets:
        metadata = dataset.metadata or {}
        task_metadata = (metadata.get("dataset") or {}).get("task") or {}
        collection_repo_id = str(task_metadata.get("collection_repo_id") or "")
        instruction = str(task_metadata.get("instruction") or "")
        metadata_task_name = str(task_metadata.get("name") or "")
        repo_leaf = dataset.repo_id.rstrip("/").rsplit("/", 1)[-1]
        if "_skill_" in repo_leaf:
            task_name_hint = repo_leaf.split("_skill_", 1)[0]
        else:
            task_name_hint = repo_leaf[:-5] if repo_leaf.endswith("_eval") else repo_leaf
        if dataset.kind == "eval":
            task = named_tasks.get(metadata_task_name)
            if not metadata_task_name:
                task = (
                    eval_tasks.get(dataset.repo_id)
                    or collection_tasks.get(collection_repo_id)
                    or instruction_tasks.get(instruction)
                    or named_tasks.get(task_name_hint)
                )
            fallback_repo = collection_repo_id or (
                dataset.repo_id[:-5]
                if dataset.repo_id.endswith("_eval")
                else dataset.repo_id
            )
            slot = "evaluations"
        elif dataset.kind == "skill":
            task = named_tasks.get(metadata_task_name)
            if not metadata_task_name:
                task = (
                    collection_tasks.get(collection_repo_id)
                    or instruction_tasks.get(instruction)
                    or named_tasks.get(task_name_hint)
                )
            fallback_repo = collection_repo_id or dataset.repo_id.split(
                "_skill_", 1
            )[0]
            slot = "skill_recordings"
        else:
            task = named_tasks.get(metadata_task_name)
            if not metadata_task_name:
                task = (
                    collection_tasks.get(dataset.repo_id)
                    or instruction_tasks.get(instruction)
                    or named_tasks.get(task_name_hint)
                )
            fallback_repo = dataset.repo_id
            slot = "demonstrations"
        group = (
            task_group(task)
            if task is not None
            else repo_group(fallback_repo, label_hint=metadata_task_name)
        )
        group[slot].append(dataset)

    return [
        _StorageTaskGroup(
            key=value["key"],
            label=value["label"],
            demonstrations=tuple(
                sorted(value["demonstrations"], key=lambda dataset: dataset.repo_id)
            ),
            evaluations=tuple(
                sorted(value["evaluations"], key=lambda dataset: dataset.repo_id)
            ),
            skill_recordings=tuple(
                sorted(value["skill_recordings"], key=lambda dataset: dataset.repo_id)
            ),
        )
        for value in sorted(grouped.values(), key=lambda value: value["label"])
    ]


def _render_storage_task_selector(groups: list[_StorageTaskGroup]):
    """Render Task plus an optional Demo/Skill/Eval rollout filter."""
    by_key = {group.key: group for group in groups}
    task_cols = st.columns((0.42, 2.58, 0.8), gap="small", vertical_alignment="center")
    task_cols[0].markdown(
        '<div class="dfc-storage-task-label">Task</div>',
        unsafe_allow_html=True,
    )
    selected = task_cols[1].selectbox(
        "Task",
        list(by_key),
        key="storage_task",
        index=0 if by_key else None,
        placeholder="Select a recorded task…" if by_key else "No recorded tasks",
        label_visibility="collapsed",
        disabled=not by_key,
        format_func=lambda key: by_key[key].label,
    )
    if task_cols[2].button(
        "↻ Refresh",
        key="storage_refresh",
        use_container_width=True,
        help="Re-scan the recording and skill roots.",
    ):
        _storage.reset()
        _skills.reset()
        st.rerun()

    group = by_key.get(selected)
    kind = st.segmented_control(
        "Asset type",
        STORAGE_KINDS,
        default=None,
        key="storage_kind",
        selection_mode="single",
        required=False,
        width="stretch",
        label_visibility="collapsed",
        disabled=group is None,
    )
    return group, kind


@st.fragment
def _render_storage_browser(
    root: str,
    groups: list[_StorageTaskGroup],
    registry: _runner.RunRegistry,
) -> None:
    """Redraw only Storage's selected task/type and episode table.

    ``groups`` is captured by the full tab render. Ordinary widget interactions
    therefore avoid re-running the rest of the dashboard and avoid walking the
    recording roots again. Refreshes and mutations use a full rerun to rebuild
    the snapshot.
    """
    _apply_staged_storage_state()
    with st.container(key="storage_selector_section"):
        group, kind = _render_storage_task_selector(groups)
        _render_storage_task_contents(root, group, kind, registry)


def _render_storage_tab(registry: _runner.RunRegistry) -> None:
    root = _storage.collection_root()
    groups = _storage_task_groups(
        discover_tasks(),
        _storage.discover_datasets(root),
    )
    _render_storage_browser(root, groups, registry)


def _render_storage_task_contents(
    root: str,
    group: _StorageTaskGroup | None,
    kind: str | None,
    registry: _runner.RunRegistry,
) -> None:
    """Filter one task's rollouts by kind, then render one shared table."""
    if group is None:
        st.info(f"No recorded tasks yet under `{root}`.")
        return
    _render_task_annotation(group, registry)
    datasets = _storage_datasets_for_kind(group, kind)
    if not datasets:
        if kind is None:
            noun = "rollouts"
        else:
            noun = "skill replays" if kind == "Skill" else f"{kind.lower()} rollouts"
        st.info(f"No {noun} have been recorded for `{group.label}`.")
        return
    _render_storage_rollouts(
        datasets,
        registry,
        kind=kind,
        task_name=(
            group.key.removeprefix("task:")
            if group.key.startswith("task:")
            else None
        ),
    )


def _storage_datasets_for_kind(
    group: _StorageTaskGroup, kind: str | None
) -> tuple[_storage.DatasetInfo, ...]:
    """Return the datasets behind a rollout filter without changing renderer."""
    if kind is None:
        return group.demonstrations + group.skill_recordings + group.evaluations
    return {
        "Demo": group.demonstrations,
        "Skill": group.skill_recordings,
        "Eval": group.evaluations,
    }.get(kind, ())


def _render_storage_rollouts(
    datasets: tuple[_storage.DatasetInfo, ...],
    registry: _runner.RunRegistry,
    *,
    kind: str | None,
    task_name: str | None,
) -> None:
    """Render every matching recording through one task-level rollout table."""
    active = registry.active()
    recording_locked = active is not None and active.phase in (
        "collection",
        "eval",
        "skill",
    )
    dataset_by_repo = {ds.repo_id: ds for ds in datasets}

    rows = []
    empty = []
    unreadable = []
    for ds in datasets:
        if ds.num_episodes <= 0:
            empty.append(ds)
            continue
        try:
            rows.extend((ds, episode) for episode in _storage.list_episodes(ds))
        except Exception as exc:  # noqa: BLE001 - one recording must not hide its peers
            unreadable.append((ds, str(exc)))

    st.caption(
        f"{kind or 'All'} · {len(rows)} rollouts · "
        f"{sum(episode.length for _ds, episode in rows)} frames · "
        f"{_storage.human_size(sum(ds.size_bytes for ds in datasets))}"
    )
    if recording_locked:
        st.warning(
            "A rollout is being recorded — stop it before changing stored rollouts.",
            icon="⚠️",
        )

    # Empty or corrupt recordings remain manageable without splitting the
    # healthy rollouts into separate tables.
    for ds in empty:
        st.info(f"`{ds.repo_id}` has no committed rollouts (empty or interrupted).")
        pending = _render_storage_delete_confirmation(ds)
        if not recording_locked and not pending:
            _render_delete_dataset_button(ds)
    for ds, error in unreadable:
        st.error(f"Could not read `{ds.repo_id}`: {error}")
        pending = _render_storage_delete_confirmation(ds)
        if not recording_locked and not pending:
            _render_delete_dataset_button(ds)
    if not rows:
        return

    active_annotator = _active_cluster_username()

    download_server = None
    if any(episode.data_path is not None for _ds, episode in rows):
        try:
            download_server = _download_server()
        except Exception as exc:  # noqa: BLE001 - downloads should not hide Storage
            st.warning(f"Episode downloads are unavailable: {exc}", icon="⚠️")

    # A single header and scroll surface now serve every rollout in the filter.
    with st.container(height=1050, key="stor_rows"):
        header = st.columns([0.6, 5, 0.8, 0.8, 0.8])
        for column, label in zip(
            header,
            ("Select", "Episode", "Replay", "Teach", "Delete"),
            strict=True,
        ):
            column.markdown(
                f'<div class="dfc-storage-column-header">{label}</div>',
                unsafe_allow_html=True,
            )
        for ds, episode in rows:
            locked = recording_locked
            row = st.columns([0.6, 5, 0.8, 0.8, 0.8])
            row[0].checkbox(
                "select",
                key=_sel_key(ds.repo_id, episode.index),
                label_visibility="collapsed",
                disabled=locked,
            )
            task = episode.tasks[0] if episode.tasks else "—"
            collected_date = _storage.episode_collected_date(episode)
            details = (
                f"**#{episode.index}** · :gray[Collected {collected_date}] · "
                f"{episode.length} frames · {episode.duration_s:.1f}s  \n"
                f":gray[{task} · {ds.repo_id}]"
            )
            if ds.kind == "eval":
                metadata = episode.metadata or {}
                policy_meta = metadata.get("policy", {})
                rollout = metadata.get("rollout", {})
                metrics = metadata.get("metrics", {})
                policy_name = policy_meta.get("name", "unknown policy")
                control_kind = policy_meta.get("control_kind", "unknown control")
                status = "complete" if rollout.get("completed") else "partial"
                metric_text = (
                    f" · success {metrics['success']}" if "success" in metrics else ""
                )
                details += (
                    f"  \n:violet[Eval · {policy_name} · {control_kind} · {status}"
                    f"{metric_text}]"
                )
            elif ds.kind == "skill":
                metadata = episode.metadata or {}
                skill_meta = metadata.get("skill", {})
                replay_meta = metadata.get("replay", {})
                source_episode = replay_meta.get("source_episode")
                source_text = (
                    f" · source #{source_episode}" if source_episode is not None else ""
                )
                details += (
                    f"  \n:green[Skill rollout · "
                    f"{skill_meta.get('name', 'unknown skill')}"
                    f"{source_text}]"
                )
            else:
                details += "  \n:blue[Demo]"
            annotation = _storage.oopsie_annotation_from_metadata(
                episode.metadata,
                active_annotator,
            )
            if isinstance(annotation, dict):
                outcome = str(annotation.get("outcome") or "")
                if outcome in OOPSIE_OUTCOME_LABELS:
                    details += (
                        "  \n:green[Annotated · "
                        f"{OOPSIE_OUTCOME_LABELS[outcome]} · {active_annotator}]"
                    )
            if download_server is not None and episode.data_path is not None:
                try:
                    bundle = _storage.episode_download(ds, episode)
                    url = _browser_url(
                        download_server.register_archive(
                            bundle.filename,
                            files={item.archive_path: item.path for item in bundle.files},
                            generated_files={bundle.manifest_path: bundle.manifest},
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - keep the row usable
                    log.warning(
                        "could not publish %s episode %d: %s",
                        ds.repo_id,
                        episode.index,
                        exc,
                    )
                    details += "  \n:orange[Episode download unavailable]"
                else:
                    details += (
                        f"  \n[⬇ Episode data · "
                        f"{_storage.human_size(bundle.size_bytes)} source]({url})"
                    )
            row[1].markdown(details)
            if row[2].button(
                "▶",
                key=f"stor_play::{ds.repo_id}::{episode.index}",
                help="Replay this rollout (3D arms + cameras + plots).",
            ):
                _select_replay_episode(ds.repo_id, episode.index)
                st.rerun(scope="fragment")
            if row[3].button(
                "🎓",
                key=f"stor_teach::{ds.repo_id}::{episode.index}",
                disabled=locked or ds.kind != "collection",
                help="Teach this demonstration's measured trajectory as a skill.",
            ):
                _teach_episode(ds, episode.index, task_name=task_name)
            if row[4].button(
                "🗑️",
                key=f"stor_del::{ds.repo_id}::{episode.index}",
                disabled=locked,
            ):
                st.session_state["stor_pending"] = {
                    "rollouts": {ds.repo_id: [episode.index]}
                }
                st.rerun(scope="fragment")

    selected_rows = [
        (ds, episode)
        for ds, episode in rows
        if st.session_state.get(_sel_key(ds.repo_id, episode.index))
    ]
    selected_refs = tuple(
        (ds.repo_id, episode.index) for ds, episode in selected_rows
    )
    selectable_refs = tuple(
        (ds.repo_id, episode.index)
        for ds, episode in rows
        if not recording_locked
    )
    selected_locked = recording_locked and bool(selected_rows)

    st.divider()
    bar = st.columns([1, 1, 2, 2])
    bar[0].button(
        "Select all",
        use_container_width=True,
        disabled=not selectable_refs,
        on_click=_select_all_rollouts,
        args=(selectable_refs,),
    )
    bar[1].button(
        "Clear",
        use_container_width=True,
        disabled=not selected_refs,
        on_click=_clear_rollout_selection,
        args=(selected_refs,),
    )
    if bar[2].button(
        f"↪️ Move selected ({len(selected_rows)})",
        use_container_width=True,
        disabled=selected_locked or not selected_rows,
    ):
        move_selections: dict[str, list[int]] = {}
        for selected_ds, episode in selected_rows:
            move_selections.setdefault(selected_ds.repo_id, []).append(episode.index)
        _render_move_rollouts_dialog(
            dataset_by_repo,
            move_selections,
            registry,
        )
    if bar[3].button(
        f"🗑️ Delete selected ({len(selected_rows)})",
        type="primary",
        use_container_width=True,
        disabled=selected_locked or not selected_rows,
    ):
        selections: dict[str, list[int]] = {}
        for selected_ds, episode in selected_rows:
            selections.setdefault(selected_ds.repo_id, []).append(episode.index)
        st.session_state["stor_pending"] = {"rollouts": selections}
        st.rerun(scope="fragment")

    selected_repos = {ds.repo_id for ds, _episode in selected_rows}
    if len(selected_repos) == 1:
        selected_repo = next(iter(selected_repos))
        selected_ds = dataset_by_repo[selected_repo]
        selected_episodes = [
            episode for ds, episode in rows if ds.repo_id == selected_repo
        ]
        _render_selected_episode_download(
            selected_ds,
            selected_episodes,
            [
                episode.index
                for ds, episode in selected_rows
                if ds.repo_id == selected_repo
            ],
            locked=selected_locked,
            download_server=download_server,
        )
    elif len(selected_repos) > 1:
        st.info(
            "Individual rollout downloads are available in each row. To build one "
            "multi-rollout archive, select rollouts from a single recording."
        )

    _render_rollout_delete_confirmation(dataset_by_repo)
    replay_target = st.session_state.get("replay_target")
    if replay_target and replay_target[0] in dataset_by_repo:
        _render_replay_panel(dataset_by_repo[replay_target[0]])


def _comma_sweep_tokens(raw: object, label: str) -> tuple[tuple[str, ...], str]:
    """Parse one comma-delimited sweep field, preserving order and uniqueness."""
    text = str(raw)
    parts = text.split(",")
    if not text.strip():
        return (), f"{label} requires at least one value."
    if any(not part.strip() for part in parts):
        return (), f"{label} contains an empty comma-separated value."
    return tuple(dict.fromkeys(part.strip() for part in parts)), ""


def _positive_int_sweep(raw: object, label: str) -> tuple[tuple[int, ...], str]:
    """Parse unique positive integers from a comma-delimited sweep field."""
    tokens, error = _comma_sweep_tokens(raw, label)
    if error:
        return (), error
    values: list[int] = []
    for token in tokens:
        try:
            value = int(token.replace("_", ""))
        except ValueError:
            return (), f"{label} values must be whole numbers; got {token!r}."
        if value < 1:
            return (), f"{label} values must be positive; got {value}."
        if value not in values:
            values.append(value)
    return tuple(values), ""


def _sweep_state_count(widget_key: str, default: object) -> int:
    """Return the number displayed beside a sweep field before it is rendered."""
    value = st.session_state.get(widget_key, default)
    if isinstance(value, str):
        return len(
            dict.fromkeys(part.strip() for part in value.split(",") if part.strip())
        )
    try:
        return len(value)
    except TypeError:
        return 1


def _sweep_field_container(
    target,
    *,
    field_key: str,
    widget_key: str,
    label: str,
    default: object,
    help_text: str = "",
):
    """Return a keyed field container and its native above-widget label."""
    count = _sweep_state_count(widget_key, default)
    active = count > 1
    safe_key = re.sub(r"[^A-Za-z0-9_-]+", "_", field_key)
    state = "active" if active else "single"
    field = target.container(
        key=f"learning_sweep_field_{safe_key}_{state}"
    )
    display_label = f"{label} `×{count}`" if active else label
    return field, display_label


def _sweep_multiselect(
    target,
    label: str,
    options,
    *,
    default,
    key: str,
    field_key: str,
    format_func=None,
    help_text: str = "",
) -> tuple:
    """Render one checkbox-style multiselect with sweep-aware decoration."""
    field, display_label = _sweep_field_container(
        target,
        field_key=field_key,
        widget_key=key,
        label=label,
        default=default,
        help_text=help_text,
    )
    kwargs = {}
    if format_func is not None:
        kwargs["format_func"] = format_func
    return tuple(
        field.multiselect(
            display_label,
            options,
            default=default,
            key=key,
            help=help_text or None,
            **kwargs,
        )
    )


def _sweep_text_input(
    target,
    label: str,
    *,
    default: str,
    key: str,
    field_key: str,
    help_text: str = "",
    placeholder: str | None = None,
) -> str:
    """Render one comma-delimited text/numeric sweep input."""
    field, display_label = _sweep_field_container(
        target,
        field_key=field_key,
        widget_key=key,
        label=label,
        default=default,
        help_text=help_text,
    )
    return field.text_input(
        display_label,
        value=default,
        key=key,
        placeholder=placeholder,
        help=help_text or None,
    )


def _training_sweep_configs(
    *,
    base_policies: tuple[str, ...],
    output_spaces: tuple[str, ...],
    finetune_modes: tuple[str, ...],
    train_steps: tuple[int, ...],
    batch_sizes: tuple[int, ...],
    gpu_types: tuple[str, ...],
    gpu_devices: tuple[int, ...],
    walltimes: tuple[str, ...],
    job_name_prefix: str,
    training_host: str,
    masked_cameras: tuple[str, ...],
    masked_proprio: tuple[str, ...],
    freeze_paligemma_backbone: bool,
    wandb_enabled: bool,
) -> tuple[_training.PolicyTrainingConfig, ...]:
    """Expand launcher selections into a deterministic Cartesian sweep."""
    normalized_prefix = _training.job_name_suffix(job_name_prefix)
    if not normalized_prefix:
        return ()
    dimensions = (
        ("model", base_policies),
        ("output", output_spaces),
        ("ft", finetune_modes),
        ("steps", train_steps),
        ("batch", batch_sizes),
        ("gpu", gpu_types),
        ("gpus", gpu_devices),
        ("time", walltimes),
    )
    varying_dimension_names = tuple(
        name for name, values in dimensions if len(values) > 1
    )
    configs = []
    for (
        base_policy,
        output_space,
        finetune_mode,
        num_train_steps,
        batch_size,
        gpu_type,
        requested_gpus,
        walltime,
    ) in itertools.product(
        base_policies,
        output_spaces,
        finetune_modes,
        train_steps,
        batch_sizes,
        gpu_types,
        gpu_devices,
        walltimes,
    ):
        selected_values = {
            "model": base_policy,
            "output": output_space,
            "ft": finetune_mode,
            "steps": num_train_steps,
            "batch": batch_size,
            "gpu": gpu_type,
            "gpus": requested_gpus,
            "time": walltime,
        }
        generated_suffix = "__".join(
            f"{name}-{_training.job_name_suffix(selected_values[name])}"
            for name in varying_dimension_names
        )
        job_name = (
            f"{normalized_prefix}__{generated_suffix}"
            if generated_suffix
            else normalized_prefix
        )
        policy_defaults = _training.default_config(base_policy, training_host)
        configs.append(
            _training.PolicyTrainingConfig(
                base_policy=base_policy,
                output_space=output_space,
                base_checkpoint=policy_defaults.base_checkpoint,
                num_train_steps=num_train_steps,
                batch_size=batch_size,
                finetune_mode=finetune_mode,
                gpu_devices=requested_gpus,
                gpu_type=gpu_type,
                walltime=walltime,
                masked_cameras=masked_cameras,
                masked_proprio=masked_proprio,
                freeze_paligemma_backbone=freeze_paligemma_backbone,
                job_name=job_name,
                wandb_enabled=wandb_enabled,
            )
        )
    return tuple(configs)


def _render_policy_learning_panel(
    datasets: tuple[_storage.DatasetInfo, ...],
    registry: _runner.RunRegistry,
) -> None:
    """Configure and launch a policy sweep over selected training datasets."""
    training_host = _active_training_host()
    policy_by_label = {policy.label: policy for policy in _training.BASE_POLICIES}
    default_policy = next(
        policy
        for policy in _training.BASE_POLICIES
        if policy.key == _training.DEFAULT_BASE_POLICY
    )
    model_row = st.columns(2)
    selected_policy_labels = _sweep_multiselect(
        model_row[0],
        "Base model",
        tuple(policy_by_label),
        default=(default_policy.label,),
        key="learning_base_policy_sweep",
        field_key="base_policy",
    )
    selected_policy_keys = tuple(
        policy_by_label[label].key for label in selected_policy_labels
    )
    primary_policy_key = (
        selected_policy_keys[0] if selected_policy_keys else default_policy.key
    )
    defaults = _training.default_config(primary_policy_key, training_host.key)
    output_by_label = {
        label: output_space
        for output_space, label in _training.OUTPUT_SPACE_LABELS.items()
    }
    selected_output_labels = _sweep_multiselect(
        model_row[1],
        "Output space",
        tuple(output_by_label),
        default=(_training.OUTPUT_SPACE_LABELS[defaults.output_space],),
        key="learning_output_space_sweep",
        field_key="output_space",
        help_text=(
            "The action representation learned by OpenPI and emitted by the "
            "policy server. It must match the selected datasets and eval control mode."
        ),
    )
    selected_output_spaces = tuple(
        output_by_label[label] for label in selected_output_labels
    )
    st.caption(
        f"Training datasets: {len(datasets)} selected · "
        f"{sum(ds.num_episodes for ds in datasets)} episodes · "
        f"{sum(ds.num_frames for ds in datasets)} frames"
    )
    if len(datasets) > 1:
        st.caption(
            "The selected datasets will be compiled into one immutable LeRobot "
            "snapshot and submitted to every job in the sweep. Per-episode task "
            "instructions and DFC annotations are preserved."
        )

    mode_by_label = {
        label: mode for mode, label in _training.FINETUNE_MODE_LABELS.items()
    }
    training_shape = st.columns(3)
    selected_mode_labels = _sweep_multiselect(
        training_shape[0],
        "Fine-tuning method",
        tuple(mode_by_label),
        default=(
            _training.FINETUNE_MODE_LABELS.get(
                defaults.finetune_mode,
                _training.FINETUNE_MODE_LABELS[_training.DEFAULT_FINETUNE_MODE],
            ),
        ),
        key="learning_finetune_mode_sweep",
        field_key="finetune_mode",
        help_text=(
            "LoRA freezes the base weights and trains adapters; full fine-tuning "
            "updates all parameters."
        ),
    )
    selected_finetune_modes = tuple(
        mode_by_label[label] for label in selected_mode_labels
    )
    train_steps_raw = _sweep_text_input(
        training_shape[1],
        "Training steps",
        default=str(defaults.num_train_steps),
        key="learning_train_steps_sweep",
        field_key="train_steps",
        help_text="Enter one or more positive integers separated by commas.",
    )
    batch_sizes_raw = _sweep_text_input(
        training_shape[2],
        "Batch size",
        default=str(defaults.batch_size),
        key="learning_batch_size_sweep",
        field_key="batch_size",
        help_text="Enter one or more positive integers separated by commas.",
    )

    resources = st.columns(3)
    selected_gpu_types = _sweep_multiselect(
        resources[0],
        "GPU partition",
        training_host.gpu_types,
        default=(defaults.gpu_type,),
        format_func=training_host.gpu_label_map.__getitem__,
        key=f"learning_gpu_type_sweep::{training_host.key}",
        field_key=f"gpu_type_{training_host.key}",
        help_text=(
            "GPU model requested from Slurm."
            if training_host.executor == "slurm"
            else "GPU model installed on the direct training host."
        ),
    )
    gpu_devices_raw = _sweep_text_input(
        resources[1],
        "GPU request",
        default=str(defaults.gpu_devices),
        key=f"learning_gpu_devices_sweep::{training_host.key}",
        field_key=f"gpu_devices_{training_host.key}",
        help_text=(
            "Comma-separated GPU counts requested from Slurm and used by OpenPI's "
            "FSDP mesh."
            if training_host.executor == "slurm"
            else "Comma-separated GPU counts locked on the host and used by OpenPI FSDP."
        ),
    )
    selected_walltimes = _sweep_multiselect(
        resources[2],
        "Walltime",
        training_host.walltimes,
        default=(defaults.walltime,),
        format_func=training_host.walltime_label_map.__getitem__,
        key=f"learning_walltime_sweep::{training_host.key}",
        field_key=f"walltime_{training_host.key}",
        help_text=(
            "Requests the maximum Slurm walltime."
            if training_host.executor == "slurm"
            else "Direct-host jobs run until they finish or the host is stopped."
        ),
    )
    train_steps, train_steps_error = _positive_int_sweep(
        train_steps_raw, "Training steps"
    )
    batch_sizes, batch_sizes_error = _positive_int_sweep(
        batch_sizes_raw, "Batch size"
    )
    gpu_devices, gpu_devices_error = _positive_int_sweep(
        gpu_devices_raw, "GPU request"
    )
    camera_sets = [
        {
            key.removeprefix("observation.images.")
            for key in ds.video_keys
        }
        for ds in datasets
    ]
    available_cameras = set.intersection(*camera_sets) if camera_sets else set()
    camera_labels = {
        "static_left": "Mask static left",
        "wrist_left": "Mask left wrist",
        "wrist_right": "Mask right wrist",
    }
    mask_columns = st.columns([1.1, 1.3, 1.3, 1.3, 1.1, 1.1, 1.1])
    mask_columns[0].markdown("**Camera masking**")
    camera_masks = {}
    for column, camera in zip(
        mask_columns[1:4],
        _training.TRAINING_CAMERAS,
        strict=True,
    ):
        available = camera in available_cameras
        camera_masks[camera] = column.checkbox(
            camera_labels[camera],
            value=False,
            disabled=not available,
            key=f"learning_camera_mask_default_off::{camera}",
            help=(
                "Exclude this camera from the combined training job."
                if available
                else "This camera is not present in every selected dataset."
            ),
        )
    masked_cameras = tuple(
        camera
        for camera in _training.TRAINING_CAMERAS
        if camera_masks[camera] or camera not in available_cameras
    )
    mask_columns[4].markdown("**Proprio masking**")
    proprio_masks = {
        arm: column.checkbox(
            f"Mask {arm} arm",
            value=False,
            key=f"learning_mask_proprio::{arm}",
        )
        for column, arm in zip(
            mask_columns[5:7],
            _training.PROPRIO_ARMS,
            strict=True,
        )
    }
    masked_proprio = tuple(
        arm for arm in _training.PROPRIO_ARMS if proprio_masks[arm]
    )
    all_cameras_masked = len(masked_cameras) == len(_training.TRAINING_CAMERAS)
    invalid_gpu_batches = tuple(
        (batch_size, requested_gpus)
        for batch_size, requested_gpus in itertools.product(
            batch_sizes, gpu_devices
        )
        if batch_size % requested_gpus
    )
    incompatible_output_datasets: dict[str, list[str]] = {}
    for output_space in selected_output_spaces:
        for dataset in datasets:
            features = getattr(dataset, "features", None)
            if not isinstance(features, dict):
                continue
            try:
                _training.policy_action_source(features, output_space)
            except ValueError:
                incompatible_output_datasets.setdefault(output_space, []).append(
                    dataset.repo_id
                )
    if all_cameras_masked:
        st.warning("Leave at least one available training camera unmasked.")
    parse_errors = tuple(
        error
        for error in (
            train_steps_error,
            batch_sizes_error,
            gpu_devices_error,
        )
        if error
    )
    for error in parse_errors:
        st.warning(error)
    missing_selections = tuple(
        label
        for label, values in (
            ("base model", selected_policy_keys),
            ("output space", selected_output_spaces),
            ("fine-tuning method", selected_finetune_modes),
            ("GPU partition", selected_gpu_types),
            ("walltime", selected_walltimes),
        )
        if not values
    )
    if missing_selections:
        st.warning(f"Choose at least one {', '.join(missing_selections)} option.")
    if invalid_gpu_batches:
        pairs = ", ".join(
            f"batch {batch} / {gpus} GPU{'s' if gpus != 1 else ''}"
            for batch, gpus in invalid_gpu_batches
        )
        st.warning(f"Batch size must be divisible by GPU request: {pairs}.")
    if incompatible_output_datasets:
        details = "; ".join(
            f"{_training.policy_output_space(output_space).label}: "
            f"{', '.join(repo_ids)}"
            for output_space, repo_ids in incompatible_output_datasets.items()
        )
        st.warning(
            f"Selected output spaces do not match these datasets: {details}."
        )
    job_name_prefix = st.text_input(
        "Job name",
        key="learning_job_name_prefix",
        placeholder="Required prefix, for example: replug",
        help=(
            "Required. Sweep member names are generated automatically by appending "
            "the parameters that vary to this prefix."
        ),
    )
    normalized_job_name_prefix = _training.job_name_suffix(job_name_prefix)
    job_name_missing = not normalized_job_name_prefix
    if job_name_missing:
        st.caption(":red[Enter a job name prefix before launching training.]")
    training_options = st.columns(2)
    freeze_paligemma_backbone = training_options[0].checkbox(
        "Freeze PaliGemma backbone",
        value=False,
        key="learning_freeze_paligemma_backbone",
        help=(
            "Freeze PaliGemma's vision and language backbone. The action "
            "expert and policy heads remain trainable."
        ),
    )
    wandb_enabled = training_options[1].checkbox(
        "Log this run to Weights & Biases",
        value=True,
        # New key deliberately migrates existing Streamlit sessions whose old
        # widget state was initialized to the previous false default.
        key="learning_wandb_default_on",
    )

    configs = _training_sweep_configs(
        base_policies=selected_policy_keys,
        output_spaces=selected_output_spaces,
        finetune_modes=selected_finetune_modes,
        train_steps=train_steps,
        batch_sizes=batch_sizes,
        gpu_types=selected_gpu_types,
        gpu_devices=gpu_devices,
        walltimes=selected_walltimes,
        job_name_prefix=normalized_job_name_prefix,
        training_host=training_host.key,
        masked_cameras=masked_cameras,
        masked_proprio=masked_proprio,
        freeze_paligemma_backbone=freeze_paligemma_backbone,
        wandb_enabled=wandb_enabled,
    )
    sweep_job_count = len(configs)
    if configs:
        preview_limit = 6
        preview = ", ".join(
            f"`{config.job_name}`" for config in configs[:preview_limit]
        )
        remaining = len(configs) - preview_limit
        if remaining > 0:
            preview = f"{preview}, … (+{remaining})"
        st.caption(
            f"Generated job name{'s' if sweep_job_count != 1 else ''}: {preview}"
        )
    launch_label = (
        f"Launch {sweep_job_count} policy learning "
        f"job{'s' if sweep_job_count != 1 else ''}"
    )
    launch_disabled = (
        any(ds.num_episodes <= 0 for ds in datasets)
        or all_cameras_masked
        or bool(parse_errors)
        or bool(missing_selections)
        or bool(invalid_gpu_batches)
        or job_name_missing
        or bool(incompatible_output_datasets)
        or not configs
    )

    if st.button(
        launch_label,
        type="primary",
        use_container_width=True,
        key="learning_launch",
        disabled=launch_disabled,
        help=(
            "Resolve the highlighted sweep fields before launching."
            if launch_disabled
            else f"Compile all selected datasets once and launch "
            f"{sweep_job_count} jobs on {training_host.label} over the combined "
            "episodes. Remote executors keep running if the dashboard disconnects."
            if len(datasets) > 1
            else f"Launch {sweep_job_count} jobs on {training_host.label} over "
            "this dataset. Remote executors keep running if the dashboard disconnects."
        ),
    ):
        training_dataset = datasets[0]
        if len(datasets) > 1:
            try:
                with st.spinner(
                    f"Compiling {len(datasets)} datasets into one training snapshot…"
                ):
                    training_dataset = _training_dataset.compile_training_datasets(
                        datasets
                    )
            except Exception as exc:  # noqa: BLE001 - surface local merge failures
                log.exception("Could not compile the selected training datasets")
                st.error(f"Could not compile the selected datasets: {exc}")
                return

        cluster_user = _active_cluster_username()
        launch_kwargs = {"cluster_user": cluster_user}
        if training_host.key != "killarney":
            launch_kwargs["training_host"] = training_host.key
        launched = []
        failures = []
        with st.spinner(f"Launching {sweep_job_count} policy learning jobs…"):
            for config in configs:
                try:
                    launched.append(
                        _training.launch(
                            training_dataset,
                            config,
                            **launch_kwargs,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - report partial sweeps
                    log.exception(
                        "Could not launch policy sweep member %s", config.job_name
                    )
                    failures.append(f"{config.job_name}: {exc}")
        if failures:
            st.error(
                f"Launched {len(launched)} of {sweep_job_count} policy learning "
                f"jobs. Failed: {'; '.join(failures)}"
            )
            return
        dataset_detail = (
            f" on the compiled {training_dataset.num_episodes}-episode dataset"
            if len(datasets) > 1
            else ""
        )
        st.toast(
            f"Launched {sweep_job_count} policy learning "
            f"job{'s' if sweep_job_count != 1 else ''}{dataset_detail}."
        )
        st.rerun()


def _policy_job_state(job: _training.PolicyTrainingJob) -> str:
    return {
        "queued": "🟠 queued",
        "running": "🟢 running",
        "succeeded": "✅ succeeded",
        "failed": "🛑 failed",
        "interrupted": "⚪ unknown",
        "unknown": "⚪ unknown",
    }.get(job.state, f"⚪ {job.state}")


def _policy_job_dataset_summary(job: _training.PolicyTrainingJob) -> str:
    """Compact training mode and launch-time dataset size for a job card."""
    mode = _training.FINETUNE_MODE_LABELS.get(
        job.config.finetune_mode, job.config.finetune_mode
    )
    mode_summary = (
        f"{mode} · PaliGemma frozen"
        if getattr(job.config, "freeze_paligemma_backbone", False)
        else mode
    )
    force_mode = getattr(job.config, "force_conditioning", "none")
    if force_mode != "none":
        force_label = _training.FORCE_CONDITIONING_LABELS.get(
            force_mode, force_mode
        )
        mode_summary = f"{mode_summary} · {force_label}"
    demos = (
        f"{job.dataset_num_episodes:,} "
        f"{'demo' if job.dataset_num_episodes == 1 else 'demos'}"
        if job.dataset_num_episodes > 0
        else "demos unavailable"
    )
    if job.dataset_duration_s > 0:
        if job.dataset_duration_s < 3600:
            minutes = job.dataset_duration_s / 60
            duration = "<1 min" if minutes < 1 else f"{minutes:.1f} min"
        else:
            duration = f"{job.dataset_duration_s / 3600:.2f} h"
    else:
        duration = "hours unavailable"
    return f"{mode_summary} · {demos} · {duration}"


@dataclass(frozen=True)
class _CompatibleTrainingProgress:
    current_step: int
    total_steps: int
    approximate: bool = False
    remaining_seconds: int | None = None
    steps_per_second: float | None = None
    loss: float | None = None


_COMPAT_OPENPI_PROGRESS = re.compile(
    rb"Progress on:\s*"
    rb"(?P<current>-|[0-9]+(?:\.[0-9]+)?)(?P<current_unit>[kKmMgG]?)"
    rb"(?:it)?/"
    rb"(?P<total>[0-9]+(?:\.[0-9]+)?)(?P<total_unit>[kKmMgG]?)"
    rb"(?:it)?"
)
_COMPAT_OPENPI_REMAINING = re.compile(
    rb"\bremaining:(?P<remaining>\?|[0-9]+(?::[0-9]{2}){1,2})"
)
_COMPAT_OPENPI_RATE = re.compile(
    rb"\brate:(?P<rate>-|[0-9]+(?:\.[0-9]+)?)(?P<unit>s/it|it/s)"
)
_OPENPI_CHECKPOINT_EVENT = re.compile(
    rb"Saving checkpoint at step\s+(?P<saved>[0-9]+)"
    rb"|(?:Deleting Checkpoint\[step=|Deleted step\s+)(?P<deleted>[0-9]+)"
)
_COSMOS_CHECKPOINT_EVENT = re.compile(
    rb"Saved checkpoint to\s+\S*/iter_0*(?P<saved>[0-9]+)"
)


def _compatible_progress_value(value: bytes, unit: bytes) -> int:
    if value == b"-":
        return 0
    multiplier = {
        b"": 1,
        b"k": 1_000,
        b"m": 1_000_000,
        b"g": 1_000_000_000,
    }[unit.lower()]
    return round(float(value) * multiplier)


def _compatible_remaining_seconds(line: bytes) -> int | None:
    match = _COMPAT_OPENPI_REMAINING.search(line)
    if match is None or match.group("remaining") == b"?":
        return None
    parts = [int(part) for part in match.group("remaining").split(b":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    hours, minutes, seconds = parts
    return hours * 3600 + minutes * 60 + seconds


def _compatible_steps_per_second(line: bytes) -> float | None:
    match = _COMPAT_OPENPI_RATE.search(line)
    if match is None or match.group("rate") == b"-":
        return None
    rate = float(match.group("rate"))
    if rate <= 0:
        return None
    return 1.0 / rate if match.group("unit") == b"s/it" else rate


def _policy_training_progress(job: _training.PolicyTrainingJob):
    """Use the shared parser, with support for a live pre-upgrade module."""
    reader = getattr(_training, "training_progress", None)
    if reader is not None:
        return reader(job)

    configured_total = max(1, int(job.config.num_train_steps))
    if job.state == "succeeded" and job.returncode in (None, 0):
        return _CompatibleTrainingProgress(configured_total, configured_total)
    path = Path(job.log_path)
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            handle.seek(max(0, size - 512 * 1024))
            tail = handle.read(512 * 1024)
    except OSError:
        return None
    matches = list(_COMPAT_OPENPI_PROGRESS.finditer(tail))
    if not matches:
        return None
    match = matches[-1]
    line_end = tail.find(b"\n", match.end())
    line = tail[match.start() : line_end if line_end >= 0 else len(tail)]
    current_unit = match.group("current_unit")
    current_step = _compatible_progress_value(
        match.group("current"), current_unit
    )
    total_steps = _compatible_progress_value(
        match.group("total"), match.group("total_unit")
    )
    total_steps = max(total_steps, current_step, 1)
    return _CompatibleTrainingProgress(
        min(max(current_step, 0), total_steps),
        total_steps,
        bool(current_unit),
        _compatible_remaining_seconds(line),
        _compatible_steps_per_second(line),
    )


def _policy_average_steps_per_second(
    job: _training.PolicyTrainingJob,
    progress,
    *,
    now: dt.datetime,
) -> float | None:
    """Return lifetime-average throughput from the job start and current step."""
    try:
        started_at = dt.datetime.fromisoformat(str(job.started_at))
    except (AttributeError, TypeError, ValueError):
        return None
    if started_at.tzinfo is None:
        started_at = started_at.astimezone()
    if now.tzinfo is None:
        now = now.astimezone()
    elapsed_seconds = (now - started_at).total_seconds()
    current_step = getattr(progress, "current_step", 0)
    if elapsed_seconds <= 0 or current_step <= 0:
        return None
    rate = current_step / elapsed_seconds
    return rate if math.isfinite(rate) and rate > 0 else None


def _policy_steps_per_second(
    job: _training.PolicyTrainingJob,
    progress,
    *,
    now: dt.datetime,
) -> float | None:
    """Use the native live rate for external trainers and lifetime OpenPI rate."""
    if getattr(job, "model_family", "openpi") != "openpi":
        live_rate = getattr(progress, "steps_per_second", None)
        if live_rate is not None and math.isfinite(live_rate) and live_rate > 0:
            return float(live_rate)
    return _policy_average_steps_per_second(job, progress, now=now)


def _gradient_step_rate_text(
    job: _training.PolicyTrainingJob,
    progress,
    *,
    now: dt.datetime,
) -> str:
    rate = _policy_steps_per_second(job, progress, now=now)
    if rate is None:
        return ""
    return f"{rate:.3g} gradient steps/s"


def _policy_eta_text(
    job: _training.PolicyTrainingJob,
    progress,
    *,
    now: dt.datetime | None = None,
) -> str:
    if job.state == "succeeded":
        return "completed"
    if not _policy_job_progress_is_live(job, progress):
        return "no ETA"
    current_time = now or dt.datetime.now().astimezone()
    average_rate = _policy_steps_per_second(
        job, progress, now=current_time
    )
    rate = _gradient_step_rate_text(job, progress, now=current_time)
    if average_rate is None:
        return "ETA calculating…"
    remaining_steps = max(
        0,
        int(getattr(progress, "total_steps", 0))
        - int(getattr(progress, "current_step", 0)),
    )
    remaining_seconds = remaining_steps / average_rate
    completion = current_time + dt.timedelta(seconds=remaining_seconds)
    eta = (
        f"ETA {completion.strftime('%b')} {completion.day}, "
        f"{completion.strftime('%H:%M %Z')}"
    )
    return f"{eta} · {rate}" if rate else eta


def _policy_job_progress_is_live(
    job: _training.PolicyTrainingJob,
    progress=None,
) -> bool:
    """Accept fresh OpenPI progress even if a stale registry says interrupted."""
    if job.running:
        return True
    if progress is None:
        progress = _policy_training_progress(job)
    if progress is None or getattr(progress, "remaining_seconds", None) is None:
        return False
    try:
        age_seconds = time.time() - Path(job.log_path).stat().st_mtime
    except OSError:
        return False
    return 0 <= age_seconds <= 90


@lru_cache(maxsize=256)
def _retained_policy_checkpoints(
    log_path: str, size: int, mtime_ns: int
) -> tuple[int, ...]:
    """Reconstruct retained checkpoints from ordered OpenPI save/delete events."""
    del size, mtime_ns  # Cache-key inputs invalidate this result as the log grows.
    try:
        log = Path(log_path).read_bytes()
    except OSError:
        return ()
    retained: set[int] = set()
    for event in _OPENPI_CHECKPOINT_EVENT.finditer(log):
        saved = event.group("saved")
        if saved is not None:
            retained.add(int(saved))
        else:
            retained.discard(int(event.group("deleted")))
    retained.update(
        int(event.group("saved"))
        for event in _COSMOS_CHECKPOINT_EVENT.finditer(log)
    )
    return tuple(sorted(retained))


def _policy_checkpoint_steps(job: _training.PolicyTrainingJob) -> tuple[int, ...]:
    try:
        stat = Path(job.log_path).stat()
    except OSError:
        return ()
    return _retained_policy_checkpoints(
        job.log_path, stat.st_size, stat.st_mtime_ns
    )


def _compact_step(step: int) -> str:
    if step >= 1_000 and step % 1_000 == 0:
        return f"{step // 1_000}k"
    return f"{step:,}"


def _job_with_cluster_launch_metadata(
    job: _training.PolicyTrainingJob,
) -> _training.PolicyTrainingJob:
    """Recover enough launch metadata to pull from a stale live history record."""
    if _training.is_remote_job(job):
        return job
    try:
        manifest = json.loads(
            (Path(job.output_dir) / "manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError):
        return job
    if not isinstance(manifest, dict):
        return job
    if str(manifest.get("job_id") or "") != job.job_id:
        return job
    cluster_target = str(manifest.get("cluster_target") or "")
    remote_root = str(manifest.get("remote_job_root") or "").rstrip("/")
    if "@" not in cluster_target or not remote_root.startswith("/"):
        return job
    return replace(
        job,
        repo_id=str(manifest.get("dataset") or job.repo_id),
        backend="remote" if manifest.get("training_host") else "cluster",
        training_host=str(manifest.get("training_host") or ""),
        host_executor=str(manifest.get("host_executor") or ""),
        host_agent_python=str(manifest.get("host_agent_python") or ""),
        cluster_target=cluster_target,
        remote_output_dir=f"{remote_root}/output",
        remote_log_path=f"{remote_root}/train.log",
    )


def _pull_policy_checkpoint(
    job: _training.PolicyTrainingJob,
    *,
    progress=None,
) -> _training.PulledPolicy:
    """Pull a retained checkpoint without requiring the active job to finish."""
    pull_job = _job_with_cluster_launch_metadata(job)
    checkpoints = _policy_checkpoint_steps(job)
    checkpoint_step = max(checkpoints, default=None)

    # A committed checkpoint is immutable even while the job is active. Present
    # a terminal snapshot to the pull path without altering the persisted job.
    compatible_job = replace(pull_job, state="succeeded", returncode=0)
    if progress is None:
        return _training.pull_policy(
            compatible_job,
            checkpoint_step=checkpoint_step,
        )
    return _training.pull_policy(
        compatible_job,
        checkpoint_step=checkpoint_step,
        progress=progress,
    )


def _render_policy_resume_control(
    job: _training.PolicyTrainingJob,
    *,
    checkpoint_steps: tuple[int, ...],
) -> None:
    """Resume a terminal job in place from its newest retained checkpoint."""
    if job.running or job.state == "succeeded":
        return
    live_despite_stale_record = bool(
        job.state == "interrupted" and _policy_job_progress_is_live(job)
    )
    resumable = bool(
        job.state in {"failed", "interrupted"}
        and job.command
        and checkpoint_steps
        and not live_despite_stale_record
    )
    if not checkpoint_steps:
        help_text = "No retained checkpoint is available to resume from."
    elif not job.command:
        help_text = "This imported job does not have a recorded training command."
    elif live_despite_stale_record:
        help_text = "Training still appears active from its fresh log output."
    elif job.state not in {"failed", "interrupted"}:
        help_text = "Refresh the job status before resuming it."
    else:
        help_text = (
            "Continue this job from its newest checkpoint, preserving optimizer "
            "state and its existing Weights & Biases run."
        )
    if not st.button(
        "▶ Resume",
        key=f"policy_resume::{job.job_id}",
        disabled=not resumable,
        help=help_text,
        use_container_width=True,
    ):
        return
    resume_job = _job_with_cluster_launch_metadata(job)
    resumer = getattr(_training, "resume", None)
    if resumer is None:
        st.error(
            "The live dashboard backend predates resume support; reload the "
            "dashboard process and try again."
        )
        return
    try:
        with st.spinner("Resubmitting from the newest checkpoint…"):
            resumed = resumer(resume_job)
    except Exception as exc:  # noqa: BLE001 - surface submission failures in UI
        st.error(f"Could not resume policy-learning job: {exc}")
        return
    remote_id = f" ({resumed.cluster_job_id})" if resumed.cluster_job_id else ""
    st.toast(f"Resumed policy-learning job `{job.job_id}`{remote_id}.", icon="▶")
    st.rerun()


@st.fragment(run_every="1s")
def _render_policy_pull_control(
    job: _training.PolicyTrainingJob,
    *,
    pullable: bool,
    pulled_is_current: bool,
) -> None:
    """Start and monitor one independent background checkpoint transfer."""
    cosmos = getattr(job, "model_family", "openpi") == "cosmos"
    pull_status = _policy_pulls.status(job.job_id)
    pulling = pull_status is not None and pull_status.running
    failed = pull_status is not None and pull_status.state == "failed"
    pull_label = (
        "Pulling checkpoint…"
        if pulling
        else "✓ Checkpoint pulled"
        if pulled_is_current
        else "Retry pull"
        if failed
        else "Pull checkpoint"
    )
    if st.button(
        pull_label,
        key=f"policy_pull::{job.job_id}",
        disabled=not pullable or pulled_is_current or pulling,
        help=(
            "Download only the newest retained checkpoint's serving artifacts "
            + (
                "(Cosmos model state and run config) "
                if cosmos
                else "(parameters and normalization stats) "
            )
            + "and add it to Policies. Optimizer/training state and older "
            "checkpoints stay remote. "
            "Other checkpoint pulls can run at the same time."
        ),
        use_container_width=True,
    ):
        st.session_state.pop(f"policy_pull_ack::{job.job_id}", None)
        pull_job = _job_with_cluster_launch_metadata(job)
        _policy_pulls.start(
            job.job_id,
            lambda progress: _pull_policy_checkpoint(
                pull_job,
                progress=progress,
            ),
        )
        st.rerun()

    if pull_status is None:
        return
    if pulling:
        return
    if failed:
        st.error(f"Checkpoint pull failed: {pull_status.detail}")
        return
    if pull_status.state != "succeeded":
        return
    acknowledgement = f"policy_pull_ack::{job.job_id}"
    marker = pull_status.finished_at or pull_status.checkpoint
    if st.session_state.get(acknowledgement) != marker:
        st.session_state[acknowledgement] = marker
        checkpoint = Path(pull_status.checkpoint).name or "checkpoint"
        st.toast(f"Pulled checkpoint {checkpoint} into Policies.")
        st.rerun()


def _render_policy_job_progress(
    job: _training.PolicyTrainingJob,
    *,
    downloaded_policy: bool = False,
    downloaded_checkpoint_step: int | None = None,
    download_target_checkpoint_step: int | None = None,
) -> None:
    """Display training and checkpoint-download progress on one layered bar."""
    pull_status = _policy_pulls.status(getattr(job, "job_id", ""))
    pulling = pull_status is not None and pull_status.running
    progress = _policy_training_progress(job)
    if progress is None:
        if not pulling and not downloaded_policy:
            st.caption(
                f"Step unavailable / {job.config.num_train_steps:,} · waiting for "
                "training progress in the local log"
            )
            return
        current_step = 0
        total_steps = max(1, int(job.config.num_train_steps))
        marker = ""
        eta = "Training log unavailable"
        finished = job.state == "succeeded"
        training_fraction = 1.0 if finished else 0.0
    else:
        current_step = progress.current_step
        total_steps = progress.total_steps
        marker = "≈" if progress.approximate else ""
        eta = _policy_eta_text(job, progress)
        finished = (
            job.state == "succeeded"
            or progress.current_step >= progress.total_steps
        )
        training_fraction = (
            1.0 if finished else progress.current_step / progress.total_steps
        )
    fill_gradient = (
        "linear-gradient(90deg,#16a34a,#22c55e)"
        if finished
        else "linear-gradient(90deg,#2563eb,#3b82f6)"
    )
    retained_checkpoints = {
        step
        for step in _policy_checkpoint_steps(job)
        if 0 < step <= total_steps
    }
    downloaded_step = downloaded_checkpoint_step
    if downloaded_step is not None and not 0 < downloaded_step <= total_steps:
        downloaded_step = None
    if downloaded_policy and downloaded_step is None:
        downloaded_step = (
            max(retained_checkpoints)
            if retained_checkpoints
            else total_steps if finished else None
        )
    if downloaded_step is not None:
        retained_checkpoints.add(downloaded_step)

    explicit_target_step = download_target_checkpoint_step
    if (
        explicit_target_step is not None
        and not 0 < explicit_target_step <= total_steps
    ):
        explicit_target_step = None
    download_target_step = (
        explicit_target_step
        if explicit_target_step is not None
        else max(retained_checkpoints)
        if retained_checkpoints
        else total_steps if finished else current_step
    )
    completed_gold_fraction = (
        downloaded_step / total_steps if downloaded_step is not None else 0.0
    )
    transfer_fraction = (
        min(1.0, max(0.0, pull_status.fraction))
        if pulling and pull_status is not None
        else 0.0
    )
    target_gold_fraction = download_target_step / total_steps
    active_gold_fraction = (
        completed_gold_fraction
        + max(0.0, target_gold_fraction - completed_gold_fraction)
        * transfer_fraction
        if pulling
        else 0.0
    )
    gold_fraction = max(completed_gold_fraction, active_gold_fraction)
    training_is_live = _policy_job_progress_is_live(job, progress)

    if pulling and pull_status is not None:
        percent = round(transfer_fraction * 100)
        header_left = (
            f"Downloading checkpoint {download_target_step:,} · {percent}%"
        )
        header_right = _storage.human_size(pull_status.transferred_bytes)
        if pull_status.rate:
            header_right += f" · {pull_status.rate}"
        if pull_status.elapsed:
            header_right += f" · {pull_status.elapsed} elapsed"
    elif downloaded_step is not None and not training_is_live:
        header_left = f"Checkpoint {downloaded_step:,} downloaded"
        header_right = "Policy available locally"
    else:
        header_left = f"Step {marker}{current_step:,} / {total_steps:,}"
        loss = getattr(progress, "loss", None)
        header_right = (
            f"{eta} · batch loss {loss:.4g}" if loss is not None else eta
        )

    download_fill = (
        '<div class="dfc-policy-download-fill" '
        'style="position:absolute;inset:0 auto 0 0;'
        f'width:{100 * gold_fraction:.3f}%;height:100%;border-radius:inherit;'
        'background:linear-gradient(90deg,#ca8a04,#facc15);z-index:1;'
        'transition:width 180ms linear;" title="Checkpoint download"></div>'
        if gold_fraction > 0
        else ""
    )
    checkpoint_markers = "".join(
        (
            '<span class="dfc-policy-checkpoint" '
            'style="position:absolute;top:-0.3rem;width:3px;height:1.3rem;'
            'transform:translateX(-50%);border-radius:2px;'
            f'background:{"#facc15" if step == downloaded_step else "#22c55e"};'
            'box-shadow:0 0 0 2px var(--secondary-background-color,#0e1117);'
            f'z-index:2;left:{100 * step / total_steps:.3f}%;" '
            f'title="Checkpoint {step:,}'
            f'{" · downloaded" if step == downloaded_step else ""}">'
            '<span class="dfc-policy-checkpoint-label" '
            'style="position:absolute;top:1.25rem;left:50%;'
            'transform:translateX(-50%);font-size:0.68rem;white-space:nowrap;'
            'font-variant-numeric:tabular-nums;color:inherit;opacity:0.9;">'
            f"{_compact_step(step)}</span>"
            "</span>"
        )
        for step in sorted(retained_checkpoints)
    )
    st.markdown(
        (
            '<div class="dfc-policy-progress" role="progressbar" '
            'style="padding:0.1rem 0 1.15rem;" '
            f'aria-valuemin="0" aria-valuemax="{total_steps}" '
            f'aria-valuenow="{current_step}">'
            '<div class="dfc-policy-progress-header" '
            'style="display:flex;justify-content:space-between;gap:1rem;'
            'margin-bottom:0.3rem;font-size:0.875rem;">'
            f'<span>{header_left}</span><span>{header_right}</span></div>'
            '<div class="dfc-policy-progress-track" '
            'style="position:relative;height:0.8rem;border-radius:999px;'
            'overflow:visible;background:rgba(148,163,184,0.35);'
            'box-shadow:inset 0 0 0 1px rgba(148,163,184,0.28);">'
            '<div class="dfc-policy-progress-fill" '
            f'style="width:{100 * training_fraction:.3f}%;height:100%;'
            f'border-radius:999px;background:{fill_gradient};"></div>'
            f"{download_fill}{checkpoint_markers}</div></div>"
        ),
        unsafe_allow_html=True,
    )


@st.fragment(run_every="1s")
def _render_live_policy_job_progress(
    job: _training.PolicyTrainingJob,
    *,
    downloaded_policy: bool = False,
    downloaded_checkpoint_step: int | None = None,
    download_target_checkpoint_step: int | None = None,
) -> None:
    """Refresh the shared training/download bar while either stage is active."""
    _render_policy_job_progress(
        job,
        downloaded_policy=downloaded_policy,
        downloaded_checkpoint_step=downloaded_checkpoint_step,
        download_target_checkpoint_step=download_target_checkpoint_step,
    )


def _render_policy_job_log(job: _training.PolicyTrainingJob) -> None:
    """Show and offer the real local log artifact for one training job."""
    path = Path(job.log_path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        st.caption(f"Local log is not available yet: {exc}")
        return
    if _training.is_remote_job(job) and not job.log_synced_at:
        st.caption(
            "The local file currently contains submission details; connect to "
            "the cluster to mirror the Slurm run log."
        )
    st.download_button(
        "Download run log",
        data=path.read_bytes,
        file_name=path.name,
        mime="text/plain",
        key=f"policy_log_download::{job.job_id}",
    )
    st.caption(f"Run log preview · {_storage.human_size(size)}")
    preview = _logs.read_tail(path)
    line_count = max(1, preview.count("\n") + 1)
    height = min(
        POLICY_JOB_LOG_MAX_HEIGHT_PX,
        max(
            POLICY_JOB_LOG_MIN_HEIGHT_PX,
            POLICY_JOB_LOG_MIN_HEIGHT_PX
            + (line_count - 1) * POLICY_JOB_LOG_LINE_HEIGHT_PX,
        ),
    )
    st.code(preview, language="text", height=height)


def _render_policy_job_wandb_link(job: _training.PolicyTrainingJob) -> None:
    """Keep the W&B action visible on the job card, outside its log expander."""
    wandb_url = _training.wandb_run_url(job)
    wandb_enabled = bool(getattr(job.config, "wandb_enabled", False))
    st.link_button(
        "Open in W&B",
        wandb_url or "https://wandb.ai/",
        key=f"policy_wandb::{job.job_id}",
        icon=":material/open_in_new:",
        disabled=not bool(wandb_url),
        help=(
            None
            if wandb_url
            else "Waiting for the W&B run URL to appear in the mirrored log."
            if wandb_enabled
            else "Weights & Biases logging was disabled for this job."
        ),
        use_container_width=True,
    )


@st.fragment(run_every="30s")
def _render_live_policy_job_wandb_link(
    job: _training.PolicyTrainingJob,
) -> None:
    """Refresh an active job's outer W&B action as its log becomes available."""
    _render_policy_job_wandb_link(job)


@st.fragment(run_every="30s")
def _render_live_policy_job_log(job: _training.PolicyTrainingJob) -> None:
    """Refresh only an active job's expanded log controls and preview."""
    _render_policy_job_log(job)


def _render_policy_server_log(server: _training.LocalPolicyServer) -> None:
    """Show and offer the real local log artifact for an exited policy server."""
    path = Path(server.log_path)
    try:
        size = path.stat().st_size
    except OSError as exc:
        st.caption(f"Local server log is not available: {exc}")
        return
    st.download_button(
        "Download server log",
        data=path.read_bytes,
        file_name=path.name,
        mime="text/plain",
        key=f"policy_server_log_download::{server.job_id}",
    )
    st.caption(f"Server log preview · {_storage.human_size(size)}")
    preview = _logs.read_tail(path)
    line_count = max(1, preview.count("\n") + 1)
    height = min(
        POLICY_JOB_LOG_MAX_HEIGHT_PX,
        max(
            POLICY_JOB_LOG_MIN_HEIGHT_PX,
            POLICY_JOB_LOG_MIN_HEIGHT_PX
            + (line_count - 1) * POLICY_JOB_LOG_LINE_HEIGHT_PX,
        ),
    )
    st.code(preview, language="text", height=height)


@st.fragment(run_every="2s")
def _render_pulled_policy_server_controls(
    policy: _training.PulledPolicy,
) -> None:
    """Launch or stop one checkpoint from the persistent Policies shelf."""
    model_family = (
        policy.metadata.model.family
        if policy.metadata is not None
        else ("cosmos" if policy.policy_type == "cosmos" else "openpi")
    )
    if model_family == "cosmos":
        st.caption(
            "Cosmos model bundle stored locally. Serving still runs through a "
            "Cosmos `/act` server; the OpenPI local launcher is not compatible."
        )
        return
    server = _training.local_policy_server_status(policy.policy_id)
    running = server is not None and server.running
    available = _training.pulled_policy_available(policy)
    controls = st.columns([1.1, 1, 2], vertical_alignment="bottom")
    selected_server_type = (
        server.server_type
        if server is not None
        and server.server_type in _training.POLICY_SERVER_TYPES
        else "openpi"
    )
    server_type = controls[0].selectbox(
        "Server version",
        _training.POLICY_SERVER_TYPES,
        index=_training.POLICY_SERVER_TYPES.index(selected_server_type),
        format_func=_training.POLICY_SERVER_LABELS.__getitem__,
        key=f"policy_server_type::{policy.policy_id}",
        disabled=running,
        help=(
            "OpenPI RTC adds asynchronous test-time Real-Time Chunking with "
            "committed-prefix guidance. It currently requires a JAX qpos policy."
        ),
    )
    port = int(
        controls[1].number_input(
            "Local server port",
            min_value=1024,
            max_value=65535,
            value=server.port if running else 8000,
            step=1,
            key=f"policy_server_port::{policy.policy_id}",
            disabled=running,
        )
    )
    if running:
        controls[2].caption(
            f"🟢 Local {_training.POLICY_SERVER_LABELS[server.server_type]} "
            f"process `{server.pid}` · "
            f"`ws://localhost:{server.port}`"
        )
        if controls[2].button(
            "■ Stop local server",
            key=f"policy_server_stop::{policy.policy_id}",
            use_container_width=True,
        ):
            if _training.stop_local_policy_server(policy.policy_id):
                st.toast(f"Stopped local policy server on port {server.port}.")
            else:
                st.warning("The local policy server had already exited.")
            st.rerun()
        with st.expander("Server log", expanded=False):
            _render_policy_server_log(server)
        return

    if controls[2].button(
        "▶ Launch local server",
        key=f"policy_server_launch::{policy.policy_id}",
        type="primary",
        use_container_width=True,
        disabled=not available,
        help=(
            "Run this pulled checkpoint on the dashboard machine. The server is "
            "never submitted to Slurm."
        ),
    ):
        try:
            with st.spinner("Launching the local policy server…"):
                launched = _training.launch_pulled_policy_server(
                    policy, port=port, server_type=server_type
                )
        except Exception as exc:  # noqa: BLE001 - surface local launch failures
            st.error(f"Could not launch the local policy server: {exc}")
        else:
            st.toast(
                f"{_training.POLICY_SERVER_LABELS[launched.server_type]} process "
                f"{launched.pid} is warmed up and ready on port {launched.port}."
            )
            st.rerun()
    if server is not None and not server.running:
        st.caption(
            f":red[Local server exited with code {server.returncode}] · "
            f"log `{server.log_path}`"
        )
        with st.expander("Server log", expanded=False):
            _render_policy_server_log(server)
    if not available:
        st.caption(
            ":red[Checkpoint files are unavailable] · pull this job again from "
            "Job history."
        )


def _pulled_policy_checkpoint_step(
    policy: _training.PulledPolicy,
) -> int | None:
    """Return the saved artifact's exact gradient step, including legacy records."""
    metadata = getattr(policy, "metadata", None)
    metadata_checkpoint = getattr(metadata, "checkpoint", None)
    candidates = (
        getattr(metadata_checkpoint, "step", None),
        Path(policy.checkpoint).name,
    )
    for value in candidates:
        try:
            step = int(value)
        except (TypeError, ValueError):
            continue
        if step >= 0:
            return step
    match = re.fullmatch(r"iter_0*([0-9]+)", Path(policy.checkpoint).name)
    if match is not None:
        return int(match.group(1))
    return None


def _policy_eval_totals_label(
    summaries: tuple[_PolicyEvalDatasetSummary, ...],
) -> str:
    """One-line outcome totals shown beside a policy's chart toggle."""
    success = sum(summary.success for summary in summaries)
    failure = sum(summary.failure for summary in summaries)
    unannotated = sum(summary.unannotated for summary in summaries)
    total = success + failure + unannotated
    annotated = success + failure
    parts = [
        f"Show chart · {total} eval{'s' if total != 1 else ''}",
        f"{success} success · {failure} failure",
    ]
    if unannotated:
        parts.append(f"{unannotated} unannotated")
    if annotated:
        parts.append(f"SR {success / annotated:.0%}")
    return " · ".join(parts)


def _render_policy_eval_chart(
    policy_id: str,
    summaries: tuple[_PolicyEvalDatasetSummary, ...],
    registry: _runner.RunRegistry,
) -> None:
    """Render exact task rates plus the policy's per-dataset stacked bars."""
    rollout_count = sum(summary.total for summary in summaries)
    active = registry.active()
    recording_locked = active is not None and active.phase in (
        "collection",
        "eval",
        "skill",
    )
    annotator = _active_cluster_username()
    heading = st.columns([2, 1.25], vertical_alignment="center")
    heading[0].markdown("**Evaluation outcomes**")
    annotate = heading[1].button(
        f"📝 Annotate ({rollout_count})",
        key=f"policy_eval_annotate::{policy_id}",
        use_container_width=True,
        disabled=rollout_count <= 0 or not annotator or recording_locked,
        help=(
            "Open every eval rollout recorded for this exact policy artifact in "
            "the official OopsieData annotator. Stop the active recording first."
            if recording_locked
            else "Open every eval rollout recorded for this exact policy artifact "
            "across all eval datasets in the official OopsieData annotator."
        ),
    )
    if annotate:
        _close_oopsie_annotator()
        _refresh_oopsie_conversion_runtime()
        try:
            with st.spinner(
                "Converting this policy's eval rollouts and opening the official "
                "OopsieData annotator…"
            ):
                sources = _policy_eval_annotation_sources(policy_id)
                service = _oopsie_annotator.start_task_service(
                    sources,
                    annotator,
                )
        except Exception as exc:  # noqa: BLE001 - leave policy cards usable
            st.error(f"Could not open OopsieData annotator: {exc}", icon="⚠️")
        else:
            st.session_state[_OOPSIE_ANNOTATOR_SERVICE_KEY] = service
            _render_oopsie_annotation_dialog(service, f"policy {policy_id}")

    # Charts are drawn on request: a shelf can hold dozens of policies, and
    # building and mounting every Plotly chart made the section slow.
    if not st.toggle(
        _policy_eval_totals_label(summaries),
        key=f"policy_eval_chart_open::{policy_id}",
        help="Show the per-dataset, per-condition outcome chart for this policy.",
    ):
        return
    rate_parts = []
    for summary in summaries:
        rate = summary.success_rate
        rate_text = "—" if rate is None else f"{rate:.0%}"
        qualifiers = " · ".join(
            part for part in (
                summary.condition_label if summary.condition_names != ("nominal",) else "",
                summary.engine_label,
            ) if part
        )
        rate_parts.append(
            f"**{summary.task_label}** · `{summary.dataset_repo_id}`"
            + (f" · {qualifiers}" if qualifiers else "")
            + f" · SR {rate_text} ({summary.success}/{summary.annotated} annotated) · "
            f"{summary.unannotated} unannotated"
        )
    st.caption("  \n".join(rate_parts))
    st.plotly_chart(
        _policy_eval_figure(summaries),
        key=f"policy_eval_chart::{policy_id}",
        use_container_width=True,
        config={"displayModeBar": False},
    )


def _policy_eval_annotation_sources(policy_id: str) -> tuple[tuple[object, tuple], ...]:
    """Load all committed eval rollouts belonging to one exact policy artifact."""
    sources = []
    for dataset in _storage.discover_datasets(_storage.collection_root()):
        if dataset.kind != "eval" or dataset.num_episodes <= 0:
            continue
        episodes = tuple(
            episode
            for episode in _storage.list_episodes(dataset)
            if _eval_episode_policy_id(_mapping(episode.metadata)) == policy_id
        )
        if episodes:
            sources.append((dataset, episodes))
    if not sources:
        raise ValueError("policy has no committed eval rollouts to annotate")
    return tuple(sources)


def _render_policies_section(
    policies: list[_training.PulledPolicy],
    registry: _runner.RunRegistry,
    eval_summaries: Mapping[str, tuple[_PolicyEvalDatasetSummary, ...]] | None = None,
) -> None:
    """Persistent local checkpoint shelf and its server controls."""
    st.subheader("Policies")
    if not policies:
        st.session_state.pop("policy_delete_pending", None)
        st.info("No checkpoints have been pulled from Job history yet.")
        return

    policy_ids = {policy.policy_id for policy in policies}
    if st.session_state.get("policy_delete_pending") not in policy_ids:
        st.session_state.pop("policy_delete_pending", None)

    eval_summaries = eval_summaries or {}
    for policy in policies:
        available = _training.pulled_policy_available(policy)
        server = _training.local_policy_server_status(policy.policy_id)
        server_running = server is not None and server.running
        pull_status = _policy_pulls.status(policy.source_job_id)
        pull_running = pull_status is not None and pull_status.running
        mode = _training.FINETUNE_MODE_LABELS.get(
            policy.config.finetune_mode, policy.config.finetune_mode
        )
        model_label = policy.policy_label.removeprefix("OpenPI ").removesuffix(
            " Base"
        )
        job_name = _training.job_name_suffix(policy.config.job_name)
        job_name_label = job_name or "Unnamed job"
        checkpoint_step = _pulled_policy_checkpoint_step(policy)
        checkpoint_step_label = (
            f"{checkpoint_step:,} grad steps"
            if checkpoint_step is not None
            else "grad steps unknown"
        )
        with st.container(border=True):
            card = st.columns((1, 1), gap="large", vertical_alignment="top")
            with card[0]:
                heading = st.columns(
                    [3, 1.2, 0.8], vertical_alignment="center"
                )
                heading[0].markdown(
                    f"**{model_label}: {mode}** · {checkpoint_step_label}  \n"
                    f"**`{job_name_label}`**"
                )
                with heading[1].popover(
                    "View config",
                    key=f"policy_config::{policy.policy_id}",
                    use_container_width=True,
                ):
                    checkpoint_name = Path(policy.checkpoint).name or "unknown"
                    state = "🟢 available" if available else "🔴 missing"
                    st.caption(
                        f"{mode} · checkpoint `{checkpoint_name}` · {state} · "
                        f"source job `{policy.source_job_id}`"
                    )
                    st.caption(f"`{policy.checkpoint}`")
                    st.json(asdict(policy.config), expanded=True)
                if heading[2].button(
                    "Delete",
                    key=f"policy_delete::{policy.policy_id}",
                    disabled=server_running or pull_running,
                    help=(
                        "Stop the local server before deleting this policy."
                        if server_running
                        else "Wait for the checkpoint pull to finish before deleting."
                        if pull_running
                        else "Delete this stored policy and its downloaded artifacts."
                    ),
                ):
                    st.session_state["policy_delete_pending"] = policy.policy_id
                _render_pulled_policy_server_controls(policy)
                if st.session_state.get("policy_delete_pending") == policy.policy_id:
                    consequence = (
                        "The locally downloaded checkpoint files will also be removed."
                        if policy.source_backend in {"cluster", "remote"}
                        else "The source training job and its checkpoint files will remain."
                    )
                    st.error(
                        f"Delete stored policy `{policy.policy_id}`? {consequence} "
                        "This cannot be undone."
                    )
                    delete_actions = st.columns(2)
                    if delete_actions[0].button(
                        "✓ Confirm delete",
                        key=f"policy_delete_confirm::{policy.policy_id}",
                        type="primary",
                        use_container_width=True,
                        disabled=server_running or pull_running,
                    ):
                        try:
                            _training.delete_pulled_policy(
                                policy,
                                background_artifacts=True,
                            )
                        except Exception as exc:  # noqa: BLE001 - keep the shelf usable
                            st.error(f"Could not delete stored policy: {exc}")
                        else:
                            st.session_state.pop("policy_delete_pending", None)
                            cleanup_detail = (
                                " Disk cleanup is continuing in the background."
                                if policy.source_backend in {"cluster", "remote"}
                                else ""
                            )
                            st.toast(
                                f"Deleted stored policy `{policy.policy_id}`."
                                f"{cleanup_detail}",
                                icon="🗑️",
                            )
                            st.rerun()
                    if delete_actions[1].button(
                        "Cancel",
                        key=f"policy_delete_cancel::{policy.policy_id}",
                        use_container_width=True,
                    ):
                        st.session_state.pop("policy_delete_pending", None)
                        st.rerun()
            summaries = eval_summaries.get(policy.policy_id, ())
            with card[1]:
                if summaries:
                    _render_policy_eval_chart(policy.policy_id, summaries, registry)


def _policy_learning_view_signature(
    jobs: list[_training.PolicyTrainingJob],
    policies: list[_training.PulledPolicy],
    eval_revision: tuple = (),
) -> tuple:
    """Small snapshot of fields whose changes require redrawing the shelf."""
    job_states = tuple(
        (
            job.job_id,
            job.state,
            job.returncode,
            job.detail,
            job.cluster_job_id,
        )
        for job in jobs
    )
    policy_states = []
    for policy in policies:
        server = _training.local_policy_server_status(policy.policy_id)
        policy_states.append(
            (
                policy.policy_id,
                _training.pulled_policy_available(policy),
                None if server is None else server.pid,
                None if server is None else server.port,
                None if server is None else server.returncode,
            )
        )
    return job_states, tuple(policy_states), eval_revision


def _policy_eval_metadata_revision(root: str | None = None) -> tuple:
    """Cheap fingerprint that changes whenever committed eval metadata changes."""
    root_path = Path(root or _storage.collection_root())
    if not root_path.is_dir():
        return ()
    revision = []
    for metadata_path in root_path.rglob("meta/dfc.json"):
        try:
            stat = metadata_path.stat()
            relative_path = metadata_path.relative_to(root_path).as_posix()
        except OSError:
            continue
        revision.append((relative_path, stat.st_mtime_ns, stat.st_size))
    return tuple(sorted(revision))


@st.fragment(run_every="30s")
def _poll_policy_learning_history(rendered_signature: tuple) -> None:
    """Poll remote state without rerendering the complete history on each tick."""
    # The OopsieData sync thread updates meta/dfc.json after every saved
    # annotation. Treating that expected write as a reason to rerun the whole
    # Streamlit app dismisses the dialog; its on_dismiss callback then tears down
    # the converted workspace. Keep the modal and its iframe stable until the
    # operator explicitly closes it. That close already performs an app rerun.
    if st.session_state.get(_OOPSIE_ANNOTATOR_SERVICE_KEY) is not None:
        return
    jobs = _training.history()
    policies = _training.pulled_policies()
    eval_revision = _policy_eval_metadata_revision()
    if (
        _policy_learning_view_signature(jobs, policies, eval_revision)
        != rendered_signature
    ):
        # State transitions are infrequent; redraw the app only when visible
        # metadata actually changed, rather than on every five-second poll.
        st.rerun()


def _render_policy_learning_history(
    registry: _runner.RunRegistry,
    eval_summaries: Mapping[str, tuple[_PolicyEvalDatasetSummary, ...]] | None = None,
    eval_revision: tuple | None = None,
) -> None:
    """Render stable policy and job cards, with polling isolated below them."""
    policies = _training.pulled_policies()
    jobs = _training.history(refresh_cluster=False)
    if eval_summaries is None:
        root = _storage.collection_root()
        eval_summaries = _policy_eval_summary_index(
            _storage.discover_datasets(root),
            annotator=_active_cluster_username(),
        )
    if eval_revision is None:
        eval_revision = _policy_eval_metadata_revision()
    _render_policies_section(policies, registry, eval_summaries)
    st.divider()
    st.subheader("Job history")
    if not jobs:
        st.info("No policy-learning jobs have been launched yet.")
        _poll_policy_learning_history(
            _policy_learning_view_signature(jobs, policies, eval_revision)
        )
        return

    policies_by_job = {policy.source_job_id: policy for policy in policies}
    for job in jobs:
        with st.container(border=True):
            heading = st.columns([3.2, 1.6, 1.2], vertical_alignment="center")
            job_name = _training.job_name_suffix(job.config.job_name)
            job_name_label = job_name or "Unnamed job"
            heading[0].markdown(
                '<span class="dfc-policy-job-name">'
                f"{html.escape(job_name_label)}</span> · "
                '<span class="dfc-policy-job-dataset">'
                f"{html.escape(str(job.repo_id))}</span> · "
                f"{html.escape(_policy_job_state(job))}",
                unsafe_allow_html=True,
            )
            heading[1].markdown(f"**{job.policy_label}**")
            heading[2].caption(job.started_at or "time unavailable")
            st.caption(_policy_job_dataset_summary(job))
            pulled = policies_by_job.get(job.job_id)
            pulled_available = bool(
                pulled is not None
                and _training.pulled_policy_available(pulled)
            )
            checkpoint_steps = _policy_checkpoint_steps(job)
            latest_checkpoint_step = max(checkpoint_steps, default=None)
            pulled_checkpoint_step = (
                _pulled_policy_checkpoint_step(pulled)
                if pulled_available and pulled is not None
                else None
            )
            pulled_is_current = bool(
                pulled_available
                and (
                    latest_checkpoint_step is None
                    or (
                        pulled_checkpoint_step is not None
                        and pulled_checkpoint_step >= latest_checkpoint_step
                    )
                )
            )
            pullable = bool(
                getattr(job, "model_family", "openpi") in {"openpi", "cosmos"}
                and (
                    bool(checkpoint_steps)
                    or (
                        job.state == "succeeded"
                        and job.returncode in (None, 0)
                    )
                )
            )
            download_target_checkpoint_step = latest_checkpoint_step or (
                job.config.num_train_steps
                if job.state == "succeeded" and job.returncode in (None, 0)
                else None
            )
            pull_status = _policy_pulls.status(job.job_id)
            progress_is_live = _policy_job_progress_is_live(job) or bool(
                pull_status is not None and pull_status.running
            )
            progress_row = st.columns(
                [4, 1.25], vertical_alignment="center"
            )
            with progress_row[0]:
                if progress_is_live:
                    _render_live_policy_job_progress(
                        job,
                        downloaded_policy=pulled_available,
                        downloaded_checkpoint_step=pulled_checkpoint_step,
                        download_target_checkpoint_step=(
                            download_target_checkpoint_step
                        ),
                    )
                else:
                    _render_policy_job_progress(
                        job,
                        downloaded_policy=pulled_available,
                        downloaded_checkpoint_step=pulled_checkpoint_step,
                        download_target_checkpoint_step=(
                            download_target_checkpoint_step
                        ),
                    )
            with progress_row[1]:
                _render_policy_resume_control(
                    job,
                    checkpoint_steps=checkpoint_steps,
                )
                _render_policy_pull_control(
                    job,
                    pullable=pullable,
                    pulled_is_current=pulled_is_current,
                )
            if job.detail:
                st.caption(job.detail)
            artifact_row = st.columns([4, 1.25], vertical_alignment="top")
            with artifact_row[0]:
                with st.expander("Artifacts and logs"):
                    artifact_paths = (
                        f"Output: `{job.output_dir}`  \n"
                        f"Log: `{job.log_path}`  \n"
                    )
                    if _training.is_remote_job(job):
                        try:
                            host_label = _training.job_training_host(job).label
                        except ValueError:
                            host_label = job.training_host or "remote host"
                        artifact_paths += (
                            f"Host: `{host_label}` · `{job.cluster_target}`  \n"
                            f"Remote output: `{job.remote_output_dir}`  \n"
                            f"Remote log: `{job.remote_log_path}`  \n"
                        )
                    artifact_paths += f"Record: `{job.record_path}`"
                    st.markdown(artifact_paths)
                    if job.running:
                        _render_live_policy_job_log(job)
                    else:
                        _render_policy_job_log(job)
                    if job.command:
                        st.code(" ".join(job.command), language="bash")
            with artifact_row[1]:
                if job.running:
                    _render_live_policy_job_wandb_link(job)
                else:
                    _render_policy_job_wandb_link(job)
    _poll_policy_learning_history(
        _policy_learning_view_signature(jobs, policies, eval_revision)
    )


def _render_remote_policy_registration(
    datasets: tuple[_storage.DatasetInfo, ...],
    training_host: _training_hosts.TrainingHostProfile,
) -> None:
    """Attach an existing systemd-managed learner to the policy job shelf."""
    with st.expander("Register remote policy training", expanded=False):
        st.caption(
            "Adopt an existing user service on a direct GPU host. DFC mirrors "
            "its log, tracks steps/checkpoints, polls systemd, and uses the same "
            "service for Resume; the service remains the owner of its command "
            "and environment."
        )
        if not datasets:
            st.info("Record a demonstration dataset before registering its learner.")
            return
        by_id = {dataset.repo_id: dataset for dataset in datasets}
        default_repo = "dfc/replug" if "dfc/replug" in by_id else next(iter(by_id))
        selected_repo = st.selectbox(
            "Source dataset",
            tuple(by_id),
            index=tuple(by_id).index(default_repo),
            key="learning_register_dataset",
        )
        dataset = by_id[selected_repo]
        identity = st.columns(3)
        model_family = identity[0].text_input(
            "Model family", value="cosmos", key="learning_register_family"
        )
        policy_type = identity[1].text_input(
            "Policy type", value="cosmos", key="learning_register_type"
        )
        policy_label = identity[2].text_input(
            "Policy label",
            value="Cosmos Policy/Predict2",
            key="learning_register_label",
        )
        job = st.columns(3)
        job_name = job[0].text_input(
            "Job name",
            value="cosmos-policy-replug",
            key="learning_register_job_name",
        )
        service = job[1].text_input(
            "systemd user service",
            value="cosmos-policy-replug.service",
            key="learning_register_service",
        )
        total_steps = int(
            job[2].number_input(
                "Training steps",
                min_value=1,
                value=50_000,
                step=1_000,
                key="learning_register_steps",
            )
        )
        output_space = st.selectbox(
            "Policy output space",
            tuple(_training.OUTPUT_SPACE_LABELS),
            index=tuple(_training.OUTPUT_SPACE_LABELS).index("qpos"),
            format_func=_training.OUTPUT_SPACE_LABELS.__getitem__,
            key="learning_register_output_space",
        )
        default_root = (
            "/data/james/cosmos-policy-output/cosmos_policy/"
            "cosmos_v2_finetune/cosmos_policy_replug_flexiv_single_blackwell"
            if training_host.key == "borabora"
            else ""
        )
        remote_output = st.text_input(
            "Remote output directory",
            value=default_root,
            key=f"learning_register_output::{training_host.key}",
        )
        remote_log = st.text_input(
            "Remote training log",
            value=(
                "/data/james/cosmos-policy-output/cosmos-policy-replug.log"
                if training_host.key == "borabora"
                else ""
            ),
            key=f"learning_register_log::{training_host.key}",
        )
        if training_host.executor != "direct":
            st.info(
                "Select a direct training host such as Borabora to register a "
                "systemd-managed learner."
            )
        if not st.button(
            "Register training job",
            key="learning_register_remote",
            disabled=(
                training_host.executor != "direct"
                or not remote_output.strip()
                or not remote_log.strip()
            ),
            use_container_width=True,
        ):
            return
        duration_s = (
            float(dataset.num_frames) / float(dataset.fps)
            if getattr(dataset, "fps", 0)
            else 0.0
        )
        try:
            registered = _training.register_remote_service_job(
                repo_id=dataset.repo_id,
                job_name=job_name,
                policy_type=policy_type,
                policy_label=policy_label,
                model_family=model_family,
                output_space=str(output_space),
                num_train_steps=total_steps,
                training_host=training_host.key,
                cluster_user=_active_cluster_username(),
                remote_service=service,
                remote_output_dir=remote_output,
                remote_log_path=remote_log,
                dataset_num_episodes=dataset.num_episodes,
                dataset_duration_s=duration_s,
            )
        except Exception as exc:  # noqa: BLE001 - surface remote attach failures
            st.error(f"Could not register remote policy training: {exc}")
            return
        st.toast(
            f"Registered `{registered.config.job_name}`: "
            f"{_policy_job_state(registered)}.",
            icon="🔗",
        )
        st.rerun()


def _render_policy_learning_workspace(registry: _runner.RunRegistry) -> None:
    """Multi-dataset policy configuration above persistent job history."""
    training_host = _render_learning_training_host_selector()
    root = _storage.collection_root()
    all_datasets = _storage.discover_datasets(root)
    datasets = [
        dataset for dataset in all_datasets
        if dataset.kind == "collection"
    ]
    eval_summaries = _policy_eval_summary_index(
        all_datasets,
        annotator=_active_cluster_username(),
    )
    eval_revision = _policy_eval_metadata_revision(root)
    st.caption(
        "Stage a complete local dataset and fine-tune an OpenPI base policy on "
        f"{training_host.label}. Remote state and mirrored logs are recorded under "
        "`outputs/train/history`."
    )
    _render_remote_policy_registration(tuple(datasets), training_host)
    if datasets:
        by_id = {dataset.repo_id: dataset for dataset in datasets}
        selected = st.multiselect(
            "Training datasets",
            list(by_id),
            key="learning_datasets",
            placeholder="Select one or more demonstration datasets…",
        )
        selected_datasets = tuple(by_id[repo_id] for repo_id in selected)
        if selected_datasets:
            for ds in selected_datasets:
                st.caption(
                    f"`{ds.repo_id}` · `{ds.path}` · {ds.num_episodes} episodes · "
                    f"{ds.num_frames} frames · {_storage.human_size(ds.size_bytes)}"
                )
            _render_policy_learning_panel(selected_datasets, registry)
        else:
            st.info("Select at least one demonstration dataset to configure training.")
    else:
        st.info(f"No demonstration datasets recorded yet under `{root}`.")
    st.divider()
    _render_policy_learning_history(registry, eval_summaries, eval_revision)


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
        st.rerun(scope="fragment")
        return
    if head[2].button(
        "Next →",
        key=f"replay_next::{repo_id}::{index}",
        use_container_width=True,
        disabled=index >= ds.num_episodes - 1,
        help="Load the next episode in this dataset.",
    ):
        _select_replay_episode(repo_id, index + 1)
        st.rerun(scope="fragment")
        return
    if head[3].button("✕ Close", use_container_width=True):
        st.session_state.pop("replay_target", None)
        st.session_state.pop("replay_logged", None)
        st.rerun(scope="fragment")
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
        "Solid arms = measured follower joint state · translucent ghost = "
        "commanded follower joint target (`action`) · "
        "press play (▶) or scrub the synchronized Rerun timeline."
    )
    st.iframe(_browser_url(viewer.web_url), height=VIEWER_HEIGHT_PX)


def _teach_episode(ds, index: int, *, task_name: str | None = None) -> None:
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
            info = _skills.teach_from_episode(
                ds, index, name, task_name=task_name
            )
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            st.error(f"Teach failed: {exc}")
            return
    st.toast(
        f"Taught skill `{info.name}` — {info.frames} frames · "
        f"{info.duration_s:.1f}s · {', '.join(info.sides)}. "
        "Repeat it from the Viewer tab.",
        icon="🎓",
    )
    # The fragment intentionally holds a stable discovery snapshot. Rebuild it
    # after teaching so the new skill is immediately available to its filter.
    st.rerun()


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
    _pedal_monitor()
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
        controls, panel = st.columns(DASHBOARD_COLUMNS, gap="large")
        with controls:
            with st.container(key="dashboard_left_column", height="stretch"):
                _render_control_workspace(tasks, rig, registry)
                st.divider()
                _render_sidebar_platform_controls(rig)
                _render_session_service_controls(registry)
                _render_status(registry)
                _render_mode_status(registry)
        with panel:
            with st.container(key="dashboard_right_column", height="stretch"):
                _render_content_workspace(servers, plots, cameras, registry)


if __name__ == "__main__":
    main()
