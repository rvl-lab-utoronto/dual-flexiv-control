"""Pure logic and CSS shared with the Streamlit dashboard, without importing it.

``dashboard/app.py`` imports Streamlit at module level, and its test-suite pins
that file's source text, so the helpers both front ends need cannot simply be
imported (that would pull Streamlit into this UI) or moved out (that would
rewrite the file the Streamlit dashboard and its tests are built on). Instead
this module compiles a whitelist of ``app.py``'s top-level definitions — the
page CSS, the layout constants, and functions that only compute values — from
its syntax tree, in a namespace that has their real dependencies and a
recording stand-in for ``st``. One source of truth, no Streamlit import, and
``app.py`` untouched. When the Streamlit front end is retired these move into
ordinary modules.

Row renderers such as ``_render_arm_row`` end in a single ``st.markdown(...)``
call; :func:`markdown_of` runs one against the recorder and returns that text,
so status rows are worded identically in both UIs.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import html
import itertools
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import types
from dataclasses import dataclass
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from dual_flexiv_control import dashboard as _dashboard_pkg
from dual_flexiv_control.dashboard import arms as _arms
from dual_flexiv_control.dashboard import cameras as _cameras
from dual_flexiv_control.dashboard import policy_pulls as _policy_pulls
from dual_flexiv_control.dashboard import skills as _skills
from dual_flexiv_control.dashboard import storage as _storage
from dual_flexiv_control.dashboard import training as _training
from dual_flexiv_control.dashboard.arms import configured_leader_sides
from dual_flexiv_control.dashboard.arms import discover_arms
from dual_flexiv_control.dashboard.arms import read_live_joint_positions
from dual_flexiv_control.dashboard.arms import read_live_stream
from dual_flexiv_control.dashboard.cameras import discover_camera_views
from dual_flexiv_control.dashboard.evaluation import _PolicyEvalDatasetSummary
from dual_flexiv_control.dashboard.evaluation import _eval_episode_policy_id
from dual_flexiv_control.dashboard.evaluation import _mapping
from dual_flexiv_control.dashboard.tasks import TaskInfo
from dual_flexiv_control.dashboard.tasks import save_start_qpos
from dual_flexiv_control.visualization import theme as _theme
from dual_flexiv_control.visualization.theme import MODE_BACKGROUNDS as _MODE_BG

APP_PATH = Path(_dashboard_pkg.__file__).resolve().parent / "app.py"

#: Top-level names assigned in ``app.py`` that are plain values.
CONSTANTS = frozenset({
    "_ARM_COLORS", "_ARM_COLOR_HEX", "VIEWER_HEIGHT_PX", "CONTROL_MODES", "CONTENT_VIEWS",
    "STORAGE_KINDS", "DASHBOARD_COLUMNS", "CONTROL_ROW_COLUMNS", "TASK_ROW_COLUMNS", "LEADER_ROW_COLUMNS",
    "_TASK_LEADER_ACTION_TTL_S", "EVAL_ROW_COLUMNS", "AUTO_POLICY", "EVAL_POLICY_TYPE_HELP", "_PAGE_CSS", "_PLATFORM_RESTART_SCRIPT",
    "POLICY_JOB_LOG_MAX_HEIGHT_PX", "POLICY_JOB_LOG_MIN_HEIGHT_PX", "POLICY_JOB_LOG_LINE_HEIGHT_PX",
    "_COMPAT_OPENPI_PROGRESS", "_COMPAT_OPENPI_REMAINING", "_COMPAT_OPENPI_RATE",
    "_OPENPI_CHECKPOINT_EVENT", "_COSMOS_CHECKPOINT_EVENT",
})
#: Top-level functions in ``app.py`` that compute values (or end in ``st.markdown``).
FUNCTIONS = frozenset({
    "_status_dot", "_status_label", "_eval_launchable", "_record_task_home_pose",
    "_format_factr_gain", "_factr_gain_markup", "_factr_toggle_action", "_factr_config_value",
    "_factr_nonzero", "_factr_configured", "_factr_gain_state", "_factr_term_state",
    "_factr_state_label", "_factr_torque_help", "_factr_toggle_button_css", "_parse_port",
    "_service_message_section", "_task_for_skill", "_reset_skill_for_task",
    "_restart_service_group", "_restart_platform_from_desktop", "_render_arm_row", "_render_leader_row", "_render_camera_row",
    "_storage_task_groups", "_storage_datasets_for_kind",
    "_comma_sweep_tokens", "_positive_int_sweep", "_training_sweep_configs", "_policy_job_state",
    "_policy_job_dataset_summary", "_compatible_progress_value", "_compatible_remaining_seconds",
    "_compatible_steps_per_second", "_policy_training_progress",
    "_policy_average_steps_per_second", "_policy_steps_per_second", "_gradient_step_rate_text",
    "_policy_eta_text", "_policy_job_progress_is_live", "_retained_policy_checkpoints",
    "_policy_checkpoint_steps", "_compact_step", "_job_with_cluster_launch_metadata",
    "_pull_policy_checkpoint", "_pulled_policy_checkpoint_step", "_policy_eval_totals_label",
    "_policy_eval_annotation_sources", "_policy_learning_view_signature",
    "_policy_eval_metadata_revision", "_render_policy_job_progress",
})
#: Top-level classes in ``app.py`` that only hold values.
CLASSES = frozenset({"_StorageTaskGroup", "_CompatibleTrainingProgress"})


class _Recorder:
    """Stands in for ``st``: records ``markdown``/``caption`` text, rejects the rest."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _record(self, body: str, *_args: Any, **_kwargs: Any) -> None:
        self._local.calls = [*getattr(self._local, "calls", []), str(body)]

    markdown = _record
    caption = _record

    def take(self) -> list[str]:
        calls = getattr(self._local, "calls", [])
        self._local.calls = []
        return calls

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(
            f"st.{name} is not available to logic shared with the NiceGUI dashboard"
        )


_ST = _Recorder()


def _assigned_names(node: ast.stmt) -> set[str]:
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    else:
        return set()
    return {t.id for t in targets if isinstance(t, ast.Name)}


def _load() -> types.ModuleType:
    tree = ast.parse(APP_PATH.read_text(), filename=str(APP_PATH))
    body: list[ast.stmt] = []
    found: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            node.decorator_list = []
            body.append(node)
            found.add(node.name)
        elif isinstance(node, ast.ClassDef) and node.name in CLASSES:
            body.append(node)
            found.add(node.name)
        elif _assigned_names(node) & CONSTANTS:
            body.append(node)
            found |= _assigned_names(node)
    missing = (CONSTANTS | FUNCTIONS | CLASSES) - found
    if missing:
        raise ImportError(
            f"{APP_PATH.name} no longer defines {sorted(missing)}; update "
            "nicegui_dashboard/streamlit_port.py"
        )
    module = types.ModuleType(f"{__name__}._app")
    module.__file__ = str(APP_PATH)
    module.__dict__.update(
        st=_ST, dataclass=dataclass, dt=dt, json=json, replace=replace, _policy_pulls=_policy_pulls,
        _PolicyEvalDatasetSummary=_PolicyEvalDatasetSummary, _eval_episode_policy_id=_eval_episode_policy_id,
        _mapping=_mapping, itertools=itertools, _training=_training, TaskInfo=TaskInfo, _storage=_storage, math=math, time=time, os=os, html=html, re=re, Path=Path, subprocess=subprocess,
        log=logging.getLogger("dual_flexiv_control.dashboard.app"),
        _arms=_arms, _cameras=_cameras, _skills=_skills, _theme=_theme, _MODE_BG=_MODE_BG,
        discover_arms=discover_arms, discover_camera_views=discover_camera_views,
        read_live_joint_positions=read_live_joint_positions,
        read_live_stream=read_live_stream, save_start_qpos=save_start_qpos,
        configured_leader_sides=configured_leader_sides,
    )
    # ``@dataclass`` looks its class's module up in ``sys.modules``.
    sys.modules[module.__name__] = module
    exec(compile(ast.Module(body=body, type_ignores=[]), str(APP_PATH), "exec"), module.__dict__)
    return module


_app = _load()

ARM_COLOR_HEX: dict[str, str] = _app._ARM_COLOR_HEX
CONTROL_MODES: tuple[str, ...] = _app.CONTROL_MODES
CONTENT_VIEWS: tuple[str, ...] = _app.CONTENT_VIEWS
STORAGE_KINDS: tuple[str, ...] = _app.STORAGE_KINDS
VIEWER_HEIGHT_PX: int = _app.VIEWER_HEIGHT_PX
DASHBOARD_COLUMNS = _app.DASHBOARD_COLUMNS
CONTROL_ROW_COLUMNS = _app.CONTROL_ROW_COLUMNS
TASK_ROW_COLUMNS = _app.TASK_ROW_COLUMNS
LEADER_ROW_COLUMNS = _app.LEADER_ROW_COLUMNS
EVAL_ROW_COLUMNS = _app.EVAL_ROW_COLUMNS
AUTO_POLICY: str = _app.AUTO_POLICY
EVAL_POLICY_TYPE_HELP: str = _app.EVAL_POLICY_TYPE_HELP
TASK_LEADER_ACTION_TTL_S: float = _app._TASK_LEADER_ACTION_TTL_S
PAGE_CSS: str = _app._PAGE_CSS
PLATFORM_RESTART_SCRIPT: Path = Path(
    os.environ.get("DFC_PLATFORM_RESTART_SCRIPT") or _app._PLATFORM_RESTART_SCRIPT
)
MODE_BACKGROUNDS = _MODE_BG
# The restart helper reads the module global, so the override has to land there.
_app._PLATFORM_RESTART_SCRIPT = PLATFORM_RESTART_SCRIPT

status_dot = _app._status_dot
status_label = _app._status_label
eval_launchable = _app._eval_launchable
record_task_home_pose = _app._record_task_home_pose
format_factr_gain = _app._format_factr_gain
factr_gain_markup = _app._factr_gain_markup
factr_toggle_action = _app._factr_toggle_action
factr_torque_help = _app._factr_torque_help
factr_toggle_button_css = _app._factr_toggle_button_css
parse_port = _app._parse_port
service_message_section = _app._service_message_section
task_for_skill = _app._task_for_skill
reset_skill_for_task = _app._reset_skill_for_task
restart_service_group = _app._restart_service_group
restart_platform_from_desktop = _app._restart_platform_from_desktop
StorageTaskGroup = _app._StorageTaskGroup
storage_task_groups = _app._storage_task_groups
storage_datasets_for_kind = _app._storage_datasets_for_kind
positive_int_sweep = _app._positive_int_sweep
training_sweep_configs = _app._training_sweep_configs
policy_job_state = _app._policy_job_state
# ``app.py`` caches this per (path, size, mtime); decorators are dropped on load.
_app._retained_policy_checkpoints = lru_cache(maxsize=256)(_app._retained_policy_checkpoints)
POLICY_JOB_LOG_MAX_HEIGHT_PX: int = _app.POLICY_JOB_LOG_MAX_HEIGHT_PX
POLICY_JOB_LOG_MIN_HEIGHT_PX: int = _app.POLICY_JOB_LOG_MIN_HEIGHT_PX
POLICY_JOB_LOG_LINE_HEIGHT_PX: int = _app.POLICY_JOB_LOG_LINE_HEIGHT_PX
policy_job_dataset_summary = _app._policy_job_dataset_summary
policy_training_progress = _app._policy_training_progress
policy_job_progress_is_live = _app._policy_job_progress_is_live
policy_checkpoint_steps = _app._policy_checkpoint_steps
job_with_cluster_launch_metadata = _app._job_with_cluster_launch_metadata
pull_policy_checkpoint = _app._pull_policy_checkpoint
pulled_policy_checkpoint_step = _app._pulled_policy_checkpoint_step
policy_eval_totals_label = _app._policy_eval_totals_label
policy_eval_annotation_sources = _app._policy_eval_annotation_sources
policy_learning_view_signature = _app._policy_learning_view_signature
policy_eval_metadata_revision = _app._policy_eval_metadata_revision


def markdown_of(name: str, *args: Any, **kwargs: Any) -> str:
    """Run a whitelisted ``_render_*_row`` and return the markdown it emitted."""
    if name not in FUNCTIONS:
        raise KeyError(name)
    _ST.take()
    getattr(_app, name)(*args, **kwargs)
    return "\n\n".join(_ST.take())
