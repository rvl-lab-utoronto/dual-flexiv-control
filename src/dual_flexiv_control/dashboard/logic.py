"""Values and pure functions behind the dashboard page.

The page CSS, the layout constants, and functions that only compute values:
status wording for arms, leaders and cameras, FACTR gain labels, how Storage
groups datasets by task, and policy-training progress read from job logs.
Nothing here builds widgets, so all of it can be tested without a browser.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import logging
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

from ..visualization import theme as _theme
from . import arms as _arms
from . import policy_pulls as _policy_pulls
from . import runner as _runner
from . import skills as _skills
from . import storage as _storage
from . import training as _training
from .arms import ArmStatus
from .arms import LeaderStatus
from .arms import discover_arms
from .arms import read_live_joint_positions
from .arms import read_live_stream
from .cameras import CameraStatus
from .cameras import discover_camera_views
from .evaluation import _PolicyEvalDatasetSummary
from .evaluation import _eval_episode_policy_id
from .evaluation import _mapping
from .tasks import TaskInfo
from .tasks import save_start_qpos

log = logging.getLogger(__name__)

ARM_COLOR_HEX = {
    side: "#" + "".join(f"{channel:02x}" for channel in color)
    for side, color in _theme.ARM_COLORS.items()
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

#: Run row: the same label share, followed by policy, host, port, launch, reset.
EVAL_ROW_COLUMNS = (0.55, 1.4, 1.4, 0.75, 1.1, 1.1)

#: Server controls under the Run row: label, skill or argument, inspector or help.
SERVER_ROW_COLUMNS = (0.8, 2.55, 2.95)

# Eval "Policy type": ``auto`` asks the server (see policy/profiles.py).
AUTO_POLICY = "auto"

#: What the Run row calls a policy profile, when it is not its config name.
#: ``stream`` is "code as policy": a program drives the arm, either a skill the
#: skill server runs (chosen in the Skill row) or a program you start yourself.
POLICY_LABELS = {"stream": "code as policy"}


def policy_label(name: str | None) -> str:
    return POLICY_LABELS.get(name, name) if name else ""


EVAL_POLICY_TYPE_HELP = (
    "Policy profile for this eval run. 'auto' asks the policy server at the "
    "chosen host and port what it is (robot, RTC, force conditioning, backend) "
    "and uses the profile whose server_match fits; with no host and port, or "
    "when nothing matches, it uses the task's policy config. Choose a type by "
    "hand for servers that advertise nothing (e.g. acme's multipart HTTP) or "
    "for policies that run locally. 'default' always uses the task's policy config. "
    "'code as policy' runs code on the arm: a skill from the skill library (choose it "
    "in the Skill row), or, with no skill chosen, a program you start yourself."
)

# Keep each policy-learning log compact: past this height it scrolls on its own.
POLICY_JOB_LOG_MAX_HEIGHT_PX = 420

POLICY_JOB_LOG_MIN_HEIGHT_PX = 96

POLICY_JOB_LOG_LINE_HEIGHT_PX = 20

#: Full platform restart target used by the GNOME Desktop launcher.
PLATFORM_RESTART_SCRIPT = Path(
    os.environ.get("DFC_PLATFORM_RESTART_SCRIPT")
    or Path.home() / "bin" / "launch-dfc-platform.sh"
)


@dataclass(frozen=True)
class StorageTaskGroup:
    """One task's recorded demonstration, evaluation, and skill-replay assets."""

    key: str
    label: str
    demonstrations: tuple[_storage.DatasetInfo, ...] = ()
    evaluations: tuple[_storage.DatasetInfo, ...] = ()
    skill_recordings: tuple[_storage.DatasetInfo, ...] = ()

#: Trim the default top padding and enlarge per-episode action icons in Storage
#: (scoped via the ``st-key-stor_rows`` container class).
PAGE_CSS = """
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
.st-key-server_control_row,
.st-key-skill_control_row,
.st-key-eval_control_row {
    padding-block: 0.35rem;
}
.st-key-server_control_row .stColumn:has(.st-key-cap_inspector) {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content;
}
.st-key-cap_inspector a {
    font-size: 0.875rem;
    padding-inline: 0.6rem;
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
.st-key-run_stop_actions > .st-key-run_stop {
    flex: 1 1 0;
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
PAGE_CSS += """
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
    ARM_COLOR_HEX["left"],
    ARM_COLOR_HEX["right"],
    ARM_COLOR_HEX["left"],
    ARM_COLOR_HEX["right"],
)


def status_dot(color: str, label: str | None = None) -> str:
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


def status_label(color: str, text: str) -> str:
    """Flat status text using the same palette as :func:`_status_dot`."""
    color = color if color in {"green", "orange", "red", "gray"} else "gray"
    return f'<span class="dfc-status-label-{color}">{text}</span>'


def restart_platform_from_desktop() -> None:
    """Hand the Desktop launcher's full restart script to the user service manager.

    The script terminates the current dashboard process tree. Running it as a
    direct child of the dashboard would make it terminate itself with that tree, so
    a transient user unit owns it before the restart begins.
    """
    script = PLATFORM_RESTART_SCRIPT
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


def eval_launchable(view) -> bool:
    """Whether Eval can start from the dashboard's current session view.

    Eval needs follower observations and gets actions from
    the policy server rather than the FACTR leaders.  In particular, leader
    health must never become a launch gate.  A connected follower reporting an
    E-stop/fault is still launchable: the daemon forces that eval into a dry run
    (policy + visualization, no arm commands).  Missing follower telemetry still
    gates launch because the policy observation cannot be formed.
    """
    return view.state == "viewing" and not view.arms_down


def record_task_home_pose(task: TaskInfo, sides: tuple[str, ...]) -> dict[str, list[float]]:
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


def arm_row_markdown(s: ArmStatus) -> str:
    """One arm's status row, as markdown."""
    connected = s.source == "live"
    dot = status_dot(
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
    return (
        f"{dot} **{s.info.name}** · {operation}  \n"
        f"E-stop: {estop} · Servo: {servo} · Mode: {mode}"
    )


def leader_row_markdown(
    s: LeaderStatus,
    poll: dict,
    service_state: str | None,
    unit_state: str | None = None,
    api_state: str | None = None,
) -> str:
    """One leader's row, as markdown: a name plus a simple four-state health label.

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
    dot = status_dot(color)
    return f"{dot} **{s.name}** · {status_label(color, text)}"


def format_factr_gain(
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


def factr_gain_markup(value: str) -> str:
    """Compact centered readout sized to sit beside one toggle button."""
    return (
        '<div style="text-align:center; line-height:1.1; padding-top:0.15rem; '
        'white-space:nowrap;">'
        '<span style="font-size:0.7rem; opacity:0.7;">GAIN</span><br>'
        f'<span style="font-size:1rem; font-weight:650;">{value}</span>'
        "</div>"
    )


def factr_toggle_action(states: list[str]) -> str | None:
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


def factr_torque_help(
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


def factr_toggle_button_css(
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


def camera_row_markdown(s: CameraStatus) -> str:
    """One camera's detection row, as markdown."""
    dot = status_dot(
        "green" if s.detected else "gray",
        "detected" if s.detected else "no signal",
    )
    if s.detected:
        detail = f":green[detected] · {', '.join(s.live_views)}"
    else:
        detail = ":gray[no signal]"
    return f"{dot} **{s.camera}**  \n{detail}"


def parse_port(raw: str) -> tuple[int | None, str | None]:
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


def service_message_section(message: str) -> str | None:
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


def restart_service_group(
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


def task_for_skill(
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


def reset_skill_for_task(
    task: TaskInfo | None,
    infos: list[_skills.SkillInfo],
) -> _skills.SkillInfo | None:
    """Resolve a task's configured reset only when its skill file is available."""
    reset_skill = None if task is None else getattr(task, "reset_skill", None)
    if not reset_skill:
        return None
    return next((info for info in infos if info.name == reset_skill), None)


def storage_task_groups(
    tasks: list[TaskInfo],
    datasets,
) -> list[StorageTaskGroup]:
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
        StorageTaskGroup(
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


def storage_datasets_for_kind(
    group: StorageTaskGroup, kind: str | None
) -> tuple[_storage.DatasetInfo, ...]:
    """Return the datasets behind a rollout filter without changing renderer."""
    if kind is None:
        return group.demonstrations + group.skill_recordings + group.evaluations
    return {
        "Demo": group.demonstrations,
        "Skill": group.skill_recordings,
        "Eval": group.evaluations,
    }.get(kind, ())


def _comma_sweep_tokens(raw: object, label: str) -> tuple[tuple[str, ...], str]:
    """Parse one comma-delimited sweep field, preserving order and uniqueness."""
    text = str(raw)
    parts = text.split(",")
    if not text.strip():
        return (), f"{label} requires at least one value."
    if any(not part.strip() for part in parts):
        return (), f"{label} contains an empty comma-separated value."
    return tuple(dict.fromkeys(part.strip() for part in parts)), ""


def positive_int_sweep(raw: object, label: str) -> tuple[tuple[int, ...], str]:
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


def training_sweep_configs(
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


def policy_job_state(job: _training.PolicyTrainingJob) -> str:
    return {
        "queued": "🟠 queued",
        "running": "🟢 running",
        "succeeded": "✅ succeeded",
        "failed": "🛑 failed",
        "interrupted": "⚪ unknown",
        "unknown": "⚪ unknown",
    }.get(job.state, f"⚪ {job.state}")


def policy_job_dataset_summary(job: _training.PolicyTrainingJob) -> str:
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


def policy_training_progress(job: _training.PolicyTrainingJob):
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
    if not policy_job_progress_is_live(job, progress):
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


def policy_job_progress_is_live(
    job: _training.PolicyTrainingJob,
    progress=None,
) -> bool:
    """Accept fresh OpenPI progress even if a stale registry says interrupted."""
    if job.running:
        return True
    if progress is None:
        progress = policy_training_progress(job)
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


def policy_checkpoint_steps(job: _training.PolicyTrainingJob) -> tuple[int, ...]:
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


def job_with_cluster_launch_metadata(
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


def pull_policy_checkpoint(
    job: _training.PolicyTrainingJob,
    *,
    progress=None,
) -> _training.PulledPolicy:
    """Pull a retained checkpoint without requiring the active job to finish."""
    pull_job = job_with_cluster_launch_metadata(job)
    checkpoints = policy_checkpoint_steps(job)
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


def policy_job_progress_markup(
    job: _training.PolicyTrainingJob,
    *,
    downloaded_policy: bool = False,
    downloaded_checkpoint_step: int | None = None,
    download_target_checkpoint_step: int | None = None,
) -> str:
    """Training and checkpoint-download progress on one layered bar, as HTML.

    Before any progress is known the result is a plain caption instead; it is
    the only result that does not start with ``<div``.
    """
    pull_status = _policy_pulls.status(getattr(job, "job_id", ""))
    pulling = pull_status is not None and pull_status.running
    progress = policy_training_progress(job)
    if progress is None:
        if not pulling and not downloaded_policy:
            return (
                f"Step unavailable / {job.config.num_train_steps:,} · waiting for "
                "training progress in the local log"
            )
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
        for step in policy_checkpoint_steps(job)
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
    training_is_live = policy_job_progress_is_live(job, progress)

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
    return (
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
    )


def pulled_policy_checkpoint_step(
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


def policy_eval_totals_label(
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


def policy_eval_annotation_sources(policy_id: str) -> tuple[tuple[object, tuple], ...]:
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


def policy_learning_view_signature(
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


def policy_eval_metadata_revision(root: str | None = None) -> tuple:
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
