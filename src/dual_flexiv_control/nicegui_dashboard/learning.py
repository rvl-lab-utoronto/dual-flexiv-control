"""The Policy Learning tab: launch training sweeps, follow jobs, serve checkpoints.

A port of ``dashboard/app.py::_render_policy_learning_workspace`` and the
renderers under it. Everything that stages, launches, polls, pulls or serves is
``dashboard/training.py`` (with ``policy_pulls``, ``training_dataset`` and
``evaluation``); the sweep expansion, the progress bar markup and the other
value-only helpers are the Streamlit app's own functions, taken through
``streamlit_port``. This module lays the widgets out the way Streamlit does and
keeps the form per page, as ``session_state`` did.

Streamlit redraws parts of this tab from timed fragments (progress and pulls
every second, local servers every two, remote state every thirty). One timer
does the same here, and only while the tab is the visible one.
"""

from __future__ import annotations

import html as _html
import itertools
import logging
import re
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from nicegui import run
from nicegui import ui

from dual_flexiv_control.dashboard import logs as _logs
from dual_flexiv_control.dashboard import policy_pulls as _policy_pulls
from dual_flexiv_control.dashboard import storage as _storage
from dual_flexiv_control.dashboard import training as _training
from dual_flexiv_control.dashboard import training_dataset as _training_dataset
from dual_flexiv_control.dashboard.evaluation import _policy_eval_figure
from dual_flexiv_control.dashboard.evaluation import _policy_eval_summary_index

from . import stx
from . import streamlit_port as sp
from .storage import RECORDING_PHASES
from .storage import open_annotator_dialog

if TYPE_CHECKING:
    from .page import DashboardPage

log = logging.getLogger(__name__)

#: Streamlit's fragment cadences, in ticks of the one-second timer.
SERVER_TICKS = 2
REMOTE_TICKS = 30
MASK_COLUMNS = [1.1, 1.3, 1.3, 1.3, 1.1, 1.1, 1.1]
CAMERA_MASK_LABELS = {
    "static_left": "Mask static left",
    "wrist_left": "Mask left wrist",
    "wrist_right": "Mask right wrist",
}
INT_SWEEP_HELP = "Enter one or more positive integers separated by commas."
REGISTER_DEFAULTS = {
    "learning_register_family": "cosmos",
    "learning_register_type": "cosmos",
    "learning_register_label": "Cosmos Policy/Predict2",
    "learning_register_job_name": "cosmos-policy-replug",
    "learning_register_service": "cosmos-policy-replug.service",
    "learning_register_steps": 50_000,
    "learning_register_output_space": "qpos",
}
BORABORA_REGISTER_OUTPUT = (
    "/data/james/cosmos-policy-output/cosmos_policy/"
    "cosmos_v2_finetune/cosmos_policy_replug_flexiv_single_blackwell"
)
BORABORA_REGISTER_LOG = "/data/james/cosmos-policy-output/cosmos-policy-replug.log"


# ---------------------------------------------------------------------------
# Values (no UI)
# ---------------------------------------------------------------------------


def sweep_count(value: object) -> int:
    """How many sweep members one launcher field holds (``_sweep_state_count``)."""
    if isinstance(value, str):
        return len(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    try:
        return len(value)  # type: ignore[arg-type]
    except TypeError:
        return 1


def sweep_field(field_key: str, label: str, value: object) -> tuple[str, str]:
    """The keyed container and the label of one sweep field (``_sweep_field_container``)."""
    count = sweep_count(value)
    safe_key = re.sub(r"[^A-Za-z0-9_-]+", "_", field_key)
    state = "active" if count > 1 else "single"
    return (
        f"learning_sweep_field_{safe_key}_{state}",
        f"{label} `×{count}`" if count > 1 else label,
    )


@dataclass(frozen=True)
class SweepPlan:
    """What the launcher form currently describes."""

    configs: tuple
    warnings: tuple[str, ...]
    available_cameras: frozenset
    job_name_missing: bool
    launch_disabled: bool


def plan_sweep(
    datasets: tuple,
    host,
    *,
    policy_labels: tuple[str, ...],
    output_labels: tuple[str, ...],
    mode_labels: tuple[str, ...],
    train_steps_raw: str,
    batch_sizes_raw: str,
    gpu_types: tuple[str, ...],
    gpu_devices_raw: str,
    walltimes: tuple[str, ...],
    camera_masks: dict[str, bool],
    proprio_masks: dict[str, bool],
    job_name: str,
    freeze_paligemma_backbone: bool,
    wandb_enabled: bool,
) -> SweepPlan:
    """Validate the form and expand it into jobs, as ``_render_policy_learning_panel`` does."""
    policy_by_label = {policy.label: policy for policy in _training.BASE_POLICIES}
    output_by_label = {label: key for key, label in _training.OUTPUT_SPACE_LABELS.items()}
    mode_by_label = {label: key for key, label in _training.FINETUNE_MODE_LABELS.items()}
    policy_keys = tuple(policy_by_label[label].key for label in policy_labels)
    output_spaces = tuple(output_by_label[label] for label in output_labels)
    finetune_modes = tuple(mode_by_label[label] for label in mode_labels)

    train_steps, train_steps_error = sp.positive_int_sweep(train_steps_raw, "Training steps")
    batch_sizes, batch_sizes_error = sp.positive_int_sweep(batch_sizes_raw, "Batch size")
    gpu_devices, gpu_devices_error = sp.positive_int_sweep(gpu_devices_raw, "GPU request")

    camera_sets = [
        {key.removeprefix("observation.images.") for key in ds.video_keys} for ds in datasets
    ]
    available = frozenset(set.intersection(*camera_sets) if camera_sets else set())
    masked_cameras = tuple(
        camera for camera in _training.TRAINING_CAMERAS
        if camera_masks.get(camera) or camera not in available
    )
    masked_proprio = tuple(arm for arm in _training.PROPRIO_ARMS if proprio_masks.get(arm))
    all_cameras_masked = len(masked_cameras) == len(_training.TRAINING_CAMERAS)
    invalid_gpu_batches = tuple(
        (batch, gpus) for batch, gpus in itertools.product(batch_sizes, gpu_devices)
        if batch % gpus
    )
    incompatible: dict[str, list[str]] = {}
    for output_space in output_spaces:
        for dataset in datasets:
            features = getattr(dataset, "features", None)
            if not isinstance(features, dict):
                continue
            try:
                _training.policy_action_source(features, output_space)
            except ValueError:
                incompatible.setdefault(output_space, []).append(dataset.repo_id)

    warnings: list[str] = []
    if all_cameras_masked:
        warnings.append("Leave at least one available training camera unmasked.")
    parse_errors = tuple(
        error for error in (train_steps_error, batch_sizes_error, gpu_devices_error) if error
    )
    warnings.extend(parse_errors)
    missing = tuple(
        label
        for label, values in (
            ("base model", policy_keys),
            ("output space", output_spaces),
            ("fine-tuning method", finetune_modes),
            ("GPU partition", gpu_types),
            ("walltime", walltimes),
        )
        if not values
    )
    if missing:
        warnings.append(f"Choose at least one {', '.join(missing)} option.")
    if invalid_gpu_batches:
        pairs = ", ".join(
            f"batch {batch} / {gpus} GPU{'s' if gpus != 1 else ''}"
            for batch, gpus in invalid_gpu_batches
        )
        warnings.append(f"Batch size must be divisible by GPU request: {pairs}.")
    if incompatible:
        details = "; ".join(
            f"{_training.policy_output_space(output_space).label}: {', '.join(repo_ids)}"
            for output_space, repo_ids in incompatible.items()
        )
        warnings.append(f"Selected output spaces do not match these datasets: {details}.")

    prefix = _training.job_name_suffix(job_name)
    configs = sp.training_sweep_configs(
        base_policies=policy_keys,
        output_spaces=output_spaces,
        finetune_modes=finetune_modes,
        train_steps=train_steps,
        batch_sizes=batch_sizes,
        gpu_types=tuple(gpu_types),
        gpu_devices=gpu_devices,
        walltimes=tuple(walltimes),
        job_name_prefix=prefix,
        training_host=host.key,
        masked_cameras=masked_cameras,
        masked_proprio=masked_proprio,
        freeze_paligemma_backbone=freeze_paligemma_backbone,
        wandb_enabled=wandb_enabled,
    )
    disabled = (
        any(ds.num_episodes <= 0 for ds in datasets)
        or all_cameras_masked
        or bool(parse_errors)
        or bool(missing)
        or bool(invalid_gpu_batches)
        or not prefix
        or bool(incompatible)
        or not configs
    )
    return SweepPlan(tuple(configs), tuple(warnings), available, not prefix, disabled)


def launch_label(count: int) -> str:
    return f"Launch {count} policy learning job{'s' if count != 1 else ''}"


def launch_help(plan: SweepPlan, dataset_count: int, host_label: str) -> str:
    if plan.launch_disabled:
        return "Resolve the highlighted sweep fields before launching."
    count = len(plan.configs)
    if dataset_count > 1:
        return (
            f"Compile all selected datasets once and launch {count} jobs on {host_label} "
            "over the combined episodes. Remote executors keep running if the dashboard "
            "disconnects."
        )
    return (
        f"Launch {count} jobs on {host_label} over this dataset. Remote executors keep "
        "running if the dashboard disconnects."
    )


def generated_names_caption(configs: tuple, limit: int = 6) -> str:
    preview = ", ".join(f"`{config.job_name}`" for config in configs[:limit])
    remaining = len(configs) - limit
    if remaining > 0:
        preview = f"{preview}, … (+{remaining})"
    return f"Generated job name{'s' if len(configs) != 1 else ''}: {preview}"


@dataclass(frozen=True)
class JobCard:
    """What one job-history card needs beyond the job record itself."""

    pulled_available: bool
    checkpoint_steps: tuple[int, ...]
    pulled_checkpoint_step: int | None
    pulled_is_current: bool
    pullable: bool
    download_target_step: int | None
    progress_is_live: bool


def job_card(job, pulled) -> JobCard:
    """The checkpoint and pull state of a job (``_render_policy_learning_history``)."""
    pulled_available = bool(pulled is not None and _training.pulled_policy_available(pulled))
    checkpoint_steps = sp.policy_checkpoint_steps(job)
    latest = max(checkpoint_steps, default=None)
    pulled_step = (
        sp.pulled_policy_checkpoint_step(pulled)
        if pulled_available and pulled is not None
        else None
    )
    succeeded = job.state == "succeeded" and job.returncode in (None, 0)
    pull_status = _policy_pulls.status(job.job_id)
    return JobCard(
        pulled_available=pulled_available,
        checkpoint_steps=checkpoint_steps,
        pulled_checkpoint_step=pulled_step,
        pulled_is_current=bool(
            pulled_available
            and (latest is None or (pulled_step is not None and pulled_step >= latest))
        ),
        pullable=bool(
            getattr(job, "model_family", "openpi") in {"openpi", "cosmos"}
            and (bool(checkpoint_steps) or succeeded)
        ),
        download_target_step=latest or (job.config.num_train_steps if succeeded else None),
        progress_is_live=sp.policy_job_progress_is_live(job)
        or bool(pull_status is not None and pull_status.running),
    )


def progress_markup(job, card: JobCard) -> tuple[str, bool]:
    """The progress row of a job and whether it is a caption (no progress yet)."""
    text = sp.markdown_of(
        "_render_policy_job_progress",
        job,
        downloaded_policy=card.pulled_available,
        downloaded_checkpoint_step=card.pulled_checkpoint_step,
        download_target_checkpoint_step=card.download_target_step,
    )
    return text, not text.startswith("<div")


def resume_control(job, checkpoint_steps: tuple[int, ...]) -> tuple[bool, str] | None:
    """``(resumable, help)`` of the Resume button, or ``None`` when it is not shown."""
    if job.running or job.state == "succeeded":
        return None
    live = bool(job.state == "interrupted" and sp.policy_job_progress_is_live(job))
    resumable = bool(
        job.state in {"failed", "interrupted"} and job.command and checkpoint_steps and not live
    )
    if not checkpoint_steps:
        help_text = "No retained checkpoint is available to resume from."
    elif not job.command:
        help_text = "This imported job does not have a recorded training command."
    elif live:
        help_text = "Training still appears active from its fresh log output."
    elif job.state not in {"failed", "interrupted"}:
        help_text = "Refresh the job status before resuming it."
    else:
        help_text = (
            "Continue this job from its newest checkpoint, preserving optimizer "
            "state and its existing Weights & Biases run."
        )
    return resumable, help_text


def pull_label(pull_status, pulled_is_current: bool) -> str:
    if pull_status is not None and pull_status.running:
        return "Pulling checkpoint…"
    if pulled_is_current:
        return "✓ Checkpoint pulled"
    if pull_status is not None and pull_status.state == "failed":
        return "Retry pull"
    return "Pull checkpoint"


def pull_help(job) -> str:
    cosmos = getattr(job, "model_family", "openpi") == "cosmos"
    return (
        "Download only the newest retained checkpoint's serving artifacts "
        + ("(Cosmos model state and run config) " if cosmos
           else "(parameters and normalization stats) ")
        + "and add it to Policies. Optimizer/training state and older "
        "checkpoints stay remote. "
        "Other checkpoint pulls can run at the same time."
    )


def log_height(preview: str) -> int:
    """The height Streamlit gives a run-log preview of this many lines."""
    lines = max(1, preview.count("\n") + 1)
    return min(
        sp.POLICY_JOB_LOG_MAX_HEIGHT_PX,
        max(
            sp.POLICY_JOB_LOG_MIN_HEIGHT_PX,
            sp.POLICY_JOB_LOG_MIN_HEIGHT_PX + (lines - 1) * sp.POLICY_JOB_LOG_LINE_HEIGHT_PX,
        ),
    )


def artifact_paths(job) -> str:
    text = f"Output: `{job.output_dir}`  \nLog: `{job.log_path}`  \n"
    if _training.is_remote_job(job):
        try:
            host_label = _training.job_training_host(job).label
        except ValueError:
            host_label = job.training_host or "remote host"
        text += (
            f"Host: `{host_label}` · `{job.cluster_target}`  \n"
            f"Remote output: `{job.remote_output_dir}`  \n"
            f"Remote log: `{job.remote_log_path}`  \n"
        )
    return text + f"Record: `{job.record_path}`"


def policy_model_family(policy) -> str:
    if policy.metadata is not None:
        return policy.metadata.model.family
    return "cosmos" if policy.policy_type == "cosmos" else "openpi"


def policy_heading(policy) -> str:
    mode = _training.FINETUNE_MODE_LABELS.get(
        policy.config.finetune_mode, policy.config.finetune_mode
    )
    model_label = policy.policy_label.removeprefix("OpenPI ").removesuffix(" Base")
    job_name = _training.job_name_suffix(policy.config.job_name) or "Unnamed job"
    step = sp.pulled_policy_checkpoint_step(policy)
    step_label = f"{step:,} grad steps" if step is not None else "grad steps unknown"
    return f"**{model_label}: {mode}** · {step_label}  \n**`{job_name}`**"


def eval_rate_caption(summaries: tuple) -> str:
    parts = []
    for summary in summaries:
        rate = summary.success_rate
        rate_text = "—" if rate is None else f"{rate:.0%}"
        qualifiers = " · ".join(
            part for part in (
                summary.condition_label if summary.condition_names != ("nominal",) else "",
                summary.engine_label,
            ) if part
        )
        parts.append(
            f"**{summary.task_label}** · `{summary.dataset_repo_id}`"
            + (f" · {qualifiers}" if qualifiers else "")
            + f" · SR {rate_text} ({summary.success}/{summary.annotated} annotated) · "
            f"{summary.unannotated} unannotated"
        )
    return "  \n".join(parts)


def server_signature(server, available: bool) -> tuple:
    if server is None:
        return (None, None, None, available)
    return (server.pid, server.port, server.returncode, available)


# ---------------------------------------------------------------------------
# The panel
# ---------------------------------------------------------------------------


class LearningPanel:
    """Form state, pending actions and live regions of one page's Policy Learning tab."""

    def __init__(self, page: DashboardPage) -> None:
        self.page = page
        self.holder = None
        self.form_holder = None
        self.history_holder = None
        self.timer = None
        self.visible = False
        self._ticks = 0
        self._busy = False
        self._context: tuple | None = None
        # data
        self.root_dir = ""
        self.datasets: list = []
        self.eval_summaries: dict = {}
        self.eval_revision: tuple = ()
        self.policies: list = []
        self.jobs: list = []
        self._rendered_signature: tuple = ()
        # form (Streamlit's keyed widget state)
        self.selected: tuple[str, ...] = ()
        self.form: dict[str, Any] = {}
        self.reg: dict[str, Any] = dict(REGISTER_DEFAULTS)
        self.register_open = False
        # history
        self.delete_pending: str | None = None
        self.server_type: dict[str, str] = {}
        self.server_port: dict[str, int] = {}
        self.server_log_open: set[str] = set()
        self.chart_open: set[str] = set()
        self.job_open: set[str] = set()
        self.pull_ack: dict[str, str] = {}
        self.annotator_service: Any = None
        #: One-render messages, keyed by where Streamlit would have emitted them.
        self._notes: dict[str, tuple[str, str, str | None]] = {}
        # live regions of the current history render
        self._progress: list[dict] = []
        self._pulls: list[dict] = []
        self._servers: list[dict] = []
        self._logs: list[dict] = []
        self._links: list[dict] = []

    # -- data -------------------------------------------------------------------------

    def host(self):
        return self.page.bus.active_cluster_host()

    def annotator(self) -> str:
        return self.page.bus.active_cluster_user()

    def recording_locked(self) -> bool:
        active = self.page.registry.active()
        return active is not None and active.phase in RECORDING_PHASES

    def reload(self) -> None:
        """Read recordings, the policy shelf and the local job records again."""
        self.root_dir = _storage.collection_root()
        all_datasets = _storage.discover_datasets(self.root_dir)
        self.datasets = [ds for ds in all_datasets if ds.kind == "collection"]
        self.eval_summaries = _policy_eval_summary_index(all_datasets, annotator=self.annotator())
        self.eval_revision = sp.policy_eval_metadata_revision(self.root_dir)
        self.reload_history()

    def reload_history(self) -> None:
        self.policies = _training.pulled_policies()
        self.jobs = _training.history(refresh_cluster=False)
        self._rendered_signature = sp.policy_learning_view_signature(
            self.jobs, self.policies, self.eval_revision
        )

    def _url(self, url: str) -> str:
        from .content import browser_url

        return browser_url(url, self.page.content.host_header if self.page.content else None)

    def _context_signature(self) -> tuple:
        return (self.host().key, self.annotator(), self.recording_locked())

    # -- plumbing ---------------------------------------------------------------------

    def build(self) -> None:
        self.reload()
        self.holder = stx.el("div", "stx-slot").style("display:contents")
        self._context = self._context_signature()
        self.timer = ui.timer(1.0, self._tick, active=False)
        self.render()

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        if self.timer is not None:
            self.timer.active = self.visible

    def on_show(self) -> None:
        """The tab became visible again: pick up recordings and jobs made meanwhile."""
        if self.holder is None:
            return
        self._begin()
        self.reload()
        self._context = self._context_signature()
        self.render()

    def on_snapshot(self) -> None:
        if self.holder is None or self.holder.is_deleted:
            return
        context = self._context_signature()
        if context == self._context:
            return
        host_changed = self._context is None or context[0] != self._context[0]
        user_changed = self._context is None or context[1] != self._context[1]
        self._context = context
        if host_changed:
            self._render_form()
        if user_changed:
            # Outcome totals are per annotator.
            self.eval_summaries = _policy_eval_summary_index(
                _storage.discover_datasets(self.root_dir), annotator=self.annotator()
            )
        self._render_history()

    def render(self) -> None:
        if self.holder is None:
            return
        self.holder.clear()
        with self.holder:
            self.form_holder = stx.el("div", "stx-slot").style("display:contents")
            stx.divider()
            self.history_holder = stx.el("div", "stx-slot").style("display:contents")
        self._render_form()
        self._render_history()

    def _render_form(self) -> None:
        if self.form_holder is None or self.form_holder.is_deleted:
            return
        self.form_holder.clear()
        with self.form_holder:
            self._build_form()

    def _render_history(self) -> None:
        if self.history_holder is None or self.history_holder.is_deleted:
            return
        self.history_holder.clear()
        self._progress, self._pulls, self._servers, self._logs, self._links = [], [], [], [], []
        with self.history_holder:
            self._build_history()

    def _begin(self) -> None:
        self._notes = {}

    def _note(self, slot: str) -> None:
        note = self._notes.get(slot)
        if note is not None:
            kind, text, icon = note
            stx.alert(kind, text, icon)

    def _fail(self, slot: str, text: str, icon: str | None = None) -> None:
        self._notes[slot] = ("error", text, icon)

    def _toast(self, message: str, icon: str | None = None) -> None:
        self.page.toast(message, icon)

    # -- workspace --------------------------------------------------------------------

    def _build_form(self) -> None:
        hosts = self.page.bus.cluster_hosts()
        host = self.host()
        labels = {item.key: item.label for item in hosts}
        stx.selectbox(
            [item.key for item in hosts], host.key, key="learning_training_host",
            label="Training host", format_func=lambda value: labels.get(value, str(value)),
            on_change=self._set_host,
            help="Select where the dataset snapshot is staged and training runs. "
            "This also switches the host shown in the top connection card.",
        )
        stx.caption(
            "Stage a complete local dataset and fine-tune an OpenPI base policy on "
            f"{host.label}. Remote state and mirrored logs are recorded under "
            "`outputs/train/history`."
        )
        self._build_registration(host)
        if not self.datasets:
            stx.alert("info", f"No demonstration datasets recorded yet under `{self.root_dir}`.")
            return
        by_id = {dataset.repo_id: dataset for dataset in self.datasets}
        self.selected = tuple(repo_id for repo_id in self.selected if repo_id in by_id)
        stx.multiselect(
            list(by_id), self.selected, key="learning_datasets", label="Training datasets",
            placeholder="Select one or more demonstration datasets…",
            on_change=self._set_selected,
        )
        selected = tuple(by_id[repo_id] for repo_id in self.selected)
        if not selected:
            stx.alert("info", "Select at least one demonstration dataset to configure training.")
            return
        for ds in selected:
            stx.caption(
                f"`{ds.repo_id}` · `{ds.path}` · {ds.num_episodes} episodes · "
                f"{ds.num_frames} frames · {_storage.human_size(ds.size_bytes)}"
            )
        self._build_launcher(selected, host)

    async def _set_host(self, key: str) -> None:
        self._begin()
        # The top connection card owns the choice; on_snapshot redraws this tab.
        await self.page._cluster_select(host=key)

    def _set_selected(self, values: tuple) -> None:
        self._begin()
        self.selected = tuple(values)
        self._render_form()

    def _set_form(self, key: str, value: Any) -> None:
        self._begin()
        self.form[key] = value
        self._render_form()

    # -- register an existing learner ---------------------------------------------------

    def _build_registration(self, host) -> None:
        def toggled(is_open: bool) -> None:
            self.register_open = is_open

        with stx.expander(
            "Register remote policy training", expanded=self.register_open, on_toggle=toggled
        ):
            stx.caption(
                "Adopt an existing user service on a direct GPU host. DFC mirrors "
                "its log, tracks steps/checkpoints, polls systemd, and uses the same "
                "service for Resume; the service remains the owner of its command "
                "and environment."
            )
            if not self.datasets:
                stx.alert("info", "Record a demonstration dataset before registering its learner.")
                return
            reg = self.reg
            by_id = {dataset.repo_id: dataset for dataset in self.datasets}
            if reg.get("learning_register_dataset") not in by_id:
                reg["learning_register_dataset"] = (
                    "dfc/replug" if "dfc/replug" in by_id else next(iter(by_id))
                )
            output_key = f"learning_register_output::{host.key}"
            log_key = f"learning_register_log::{host.key}"
            borabora = host.key == "borabora"
            reg.setdefault(output_key, BORABORA_REGISTER_OUTPUT if borabora else "")
            reg.setdefault(log_key, BORABORA_REGISTER_LOG if borabora else "")
            holder: dict[str, stx.Button] = {}

            def blocked() -> bool:
                return (
                    host.executor != "direct"
                    or not str(reg[output_key]).strip()
                    or not str(reg[log_key]).strip()
                )

            def store(key: str, value: Any) -> None:
                reg[key] = value
                if "button" in holder:
                    holder["button"].set_disabled(blocked())

            def text_field(key: str, label: str) -> None:
                stx.text_input(
                    str(reg[key]), key=key, label=label,
                    on_change=lambda value, key=key: store(key, value),
                )

            stx.selectbox(
                list(by_id), reg["learning_register_dataset"], key="learning_register_dataset",
                label="Source dataset",
                on_change=lambda value: store("learning_register_dataset", value),
            )
            identity = stx.columns(3)
            for column, key, label in zip(
                identity,
                ("learning_register_family", "learning_register_type", "learning_register_label"),
                ("Model family", "Policy type", "Policy label"),
                strict=True,
            ):
                with column:
                    text_field(key, label)
            job = stx.columns(3)
            with job[0]:
                text_field("learning_register_job_name", "Job name")
            with job[1]:
                text_field("learning_register_service", "systemd user service")
            with job[2]:
                stx.number_input(
                    int(reg["learning_register_steps"]), key="learning_register_steps",
                    label="Training steps", min_value=1, step=1_000,
                    on_change=lambda value: store("learning_register_steps", value),
                )
            stx.selectbox(
                list(_training.OUTPUT_SPACE_LABELS), reg["learning_register_output_space"],
                key="learning_register_output_space", label="Policy output space",
                format_func=_training.OUTPUT_SPACE_LABELS.__getitem__,
                on_change=lambda value: store("learning_register_output_space", value),
            )
            text_field(output_key, "Remote output directory")
            text_field(log_key, "Remote training log")
            if host.executor != "direct":
                stx.alert(
                    "info",
                    "Select a direct training host such as Borabora to register a "
                    "systemd-managed learner.",
                )
            holder["button"] = stx.button(
                "Register training job", key="learning_register_remote", disabled=blocked(),
                on_click=lambda _e: self._register(host, by_id, output_key, log_key),
            )
            self._note("register")

    async def _register(self, host, by_id: dict, output_key: str, log_key: str) -> None:
        self._begin()
        reg = self.reg
        dataset = by_id[reg["learning_register_dataset"]]
        duration_s = (
            float(dataset.num_frames) / float(dataset.fps) if getattr(dataset, "fps", 0) else 0.0
        )
        user = self.annotator()
        try:
            registered = await run.io_bound(
                lambda: _training.register_remote_service_job(
                    repo_id=dataset.repo_id,
                    job_name=str(reg["learning_register_job_name"]),
                    policy_type=str(reg["learning_register_type"]),
                    policy_label=str(reg["learning_register_label"]),
                    model_family=str(reg["learning_register_family"]),
                    output_space=str(reg["learning_register_output_space"]),
                    num_train_steps=int(reg["learning_register_steps"]),
                    training_host=host.key,
                    cluster_user=user,
                    remote_service=str(reg["learning_register_service"]),
                    remote_output_dir=str(reg[output_key]),
                    remote_log_path=str(reg[log_key]),
                    dataset_num_episodes=dataset.num_episodes,
                    dataset_duration_s=duration_s,
                )
            )
        except Exception as exc:  # noqa: BLE001 - surface remote attach failures
            self._fail("register", f"Could not register remote policy training: {stx.safe(exc)}")
            self._render_form()
            return
        self._toast(
            f"Registered `{registered.config.job_name}`: {sp.policy_job_state(registered)}.", "🔗"
        )
        await run.io_bound(self.reload_history)
        self.render()

    # -- the launcher -----------------------------------------------------------------

    def _sweep_multiselect(
        self, column, label: str, options, *, default: tuple, key: str, field_key: str,
        format_func=str, help_text: str = "",
    ) -> tuple:
        values = tuple(self.form.setdefault(key, tuple(default)))
        container_key, display_label = sweep_field(field_key, label, values)
        with column, stx.container(container_key):
            stx.multiselect(
                options, values, key=key, label=display_label, help=help_text or None,
                format_func=format_func, on_change=lambda new: self._set_form(key, tuple(new)),
            )
        return values

    def _sweep_text_input(
        self, column, label: str, *, default: str, key: str, field_key: str, help_text: str = "",
    ) -> str:
        value = str(self.form.setdefault(key, default))
        container_key, display_label = sweep_field(field_key, label, value)
        with column, stx.container(container_key):
            stx.text_input(
                value, key=key, label=display_label, help=help_text or None, commit=True,
                on_change=lambda new: self._set_form(key, new),
            )
        return value

    def _build_launcher(self, datasets: tuple, host) -> None:
        form = self.form
        policy_by_label = {policy.label: policy for policy in _training.BASE_POLICIES}
        default_policy = next(
            policy for policy in _training.BASE_POLICIES
            if policy.key == _training.DEFAULT_BASE_POLICY
        )
        model_row = stx.columns(2)
        policy_labels = self._sweep_multiselect(
            model_row[0], "Base model", tuple(policy_by_label),
            default=(default_policy.label,), key="learning_base_policy_sweep",
            field_key="base_policy",
        )
        primary = policy_by_label[policy_labels[0]].key if policy_labels else default_policy.key
        defaults = _training.default_config(primary, host.key)
        output_labels = self._sweep_multiselect(
            model_row[1], "Output space", tuple(_training.OUTPUT_SPACE_LABELS.values()),
            default=(_training.OUTPUT_SPACE_LABELS[defaults.output_space],),
            key="learning_output_space_sweep", field_key="output_space",
            help_text="The action representation learned by OpenPI and emitted by the "
            "policy server. It must match the selected datasets and eval control mode.",
        )
        stx.caption(
            f"Training datasets: {len(datasets)} selected · "
            f"{sum(ds.num_episodes for ds in datasets)} episodes · "
            f"{sum(ds.num_frames for ds in datasets)} frames"
        )
        if len(datasets) > 1:
            stx.caption(
                "The selected datasets will be compiled into one immutable LeRobot "
                "snapshot and submitted to every job in the sweep. Per-episode task "
                "instructions and DFC annotations are preserved."
            )

        shape = stx.columns(3)
        mode_labels = self._sweep_multiselect(
            shape[0], "Fine-tuning method", tuple(_training.FINETUNE_MODE_LABELS.values()),
            default=(
                _training.FINETUNE_MODE_LABELS.get(
                    defaults.finetune_mode,
                    _training.FINETUNE_MODE_LABELS[_training.DEFAULT_FINETUNE_MODE],
                ),
            ),
            key="learning_finetune_mode_sweep", field_key="finetune_mode",
            help_text="LoRA freezes the base weights and trains adapters; full fine-tuning "
            "updates all parameters.",
        )
        train_steps_raw = self._sweep_text_input(
            shape[1], "Training steps", default=str(defaults.num_train_steps),
            key="learning_train_steps_sweep", field_key="train_steps", help_text=INT_SWEEP_HELP,
        )
        batch_sizes_raw = self._sweep_text_input(
            shape[2], "Batch size", default=str(defaults.batch_size),
            key="learning_batch_size_sweep", field_key="batch_size", help_text=INT_SWEEP_HELP,
        )

        slurm = host.executor == "slurm"
        resources = stx.columns(3)
        gpu_types = self._sweep_multiselect(
            resources[0], "GPU partition", host.gpu_types, default=(defaults.gpu_type,),
            format_func=host.gpu_label_map.__getitem__,
            key=f"learning_gpu_type_sweep::{host.key}", field_key=f"gpu_type_{host.key}",
            help_text="GPU model requested from Slurm." if slurm
            else "GPU model installed on the direct training host.",
        )
        gpu_devices_raw = self._sweep_text_input(
            resources[1], "GPU request", default=str(defaults.gpu_devices),
            key=f"learning_gpu_devices_sweep::{host.key}", field_key=f"gpu_devices_{host.key}",
            help_text="Comma-separated GPU counts requested from Slurm and used by OpenPI's "
            "FSDP mesh." if slurm
            else "Comma-separated GPU counts locked on the host and used by OpenPI FSDP.",
        )
        walltimes = self._sweep_multiselect(
            resources[2], "Walltime", host.walltimes, default=(defaults.walltime,),
            format_func=host.walltime_label_map.__getitem__,
            key=f"learning_walltime_sweep::{host.key}", field_key=f"walltime_{host.key}",
            help_text="Requests the maximum Slurm walltime." if slurm
            else "Direct-host jobs run until they finish or the host is stopped.",
        )

        camera_masks = {
            camera: bool(form.setdefault(f"learning_camera_mask_default_off::{camera}", False))
            for camera in _training.TRAINING_CAMERAS
        }
        proprio_masks = {
            arm: bool(form.setdefault(f"learning_mask_proprio::{arm}", False))
            for arm in _training.PROPRIO_ARMS
        }
        job_name = str(form.setdefault("learning_job_name_prefix", ""))
        freeze = bool(form.setdefault("learning_freeze_paligemma_backbone", False))
        wandb = bool(form.setdefault("learning_wandb_default_on", True))
        plan = plan_sweep(
            datasets, host,
            policy_labels=policy_labels, output_labels=output_labels, mode_labels=mode_labels,
            train_steps_raw=train_steps_raw, batch_sizes_raw=batch_sizes_raw,
            gpu_types=gpu_types, gpu_devices_raw=gpu_devices_raw, walltimes=walltimes,
            camera_masks=camera_masks, proprio_masks=proprio_masks, job_name=job_name,
            freeze_paligemma_backbone=freeze, wandb_enabled=wandb,
        )

        def flag(key: str, label: str, **kwargs: Any) -> None:
            stx.checkbox(
                label, bool(form[key]), key=key,
                on_change=lambda on, key=key: self._set_form(key, bool(on)), **kwargs,
            )

        masks = stx.columns(MASK_COLUMNS)
        with masks[0]:
            stx.markdown("**Camera masking**")
        for column, camera in zip(masks[1:4], _training.TRAINING_CAMERAS, strict=True):
            available = camera in plan.available_cameras
            with column:
                flag(
                    f"learning_camera_mask_default_off::{camera}", CAMERA_MASK_LABELS[camera],
                    disabled=not available,
                    help="Exclude this camera from the combined training job." if available
                    else "This camera is not present in every selected dataset.",
                )
        with masks[4]:
            stx.markdown("**Proprio masking**")
        for column, arm in zip(masks[5:7], _training.PROPRIO_ARMS, strict=True):
            with column:
                flag(f"learning_mask_proprio::{arm}", f"Mask {arm} arm")

        for warning in plan.warnings:
            stx.alert("warning", warning)
        stx.text_input(
            job_name, key="learning_job_name_prefix", label="Job name", commit=True,
            placeholder="Required prefix, for example: replug",
            on_change=lambda new: self._set_form("learning_job_name_prefix", new),
            help="Required. Sweep member names are generated automatically by appending "
            "the parameters that vary to this prefix.",
        )
        if plan.job_name_missing:
            stx.caption(":red[Enter a job name prefix before launching training.]")
        options = stx.columns(2)
        with options[0]:
            flag(
                "learning_freeze_paligemma_backbone", "Freeze PaliGemma backbone",
                help="Freeze PaliGemma's vision and language backbone. The action "
                "expert and policy heads remain trainable.",
            )
        with options[1]:
            flag("learning_wandb_default_on", "Log this run to Weights & Biases")
        if plan.configs:
            stx.caption(generated_names_caption(plan.configs))
        stx.button(
            launch_label(len(plan.configs)), key="learning_launch", kind="primary",
            disabled=plan.launch_disabled,
            help=launch_help(plan, len(datasets), host.label),
            on_click=lambda _e: self._launch(datasets, plan.configs, host),
        )
        self._note("launch")

    async def _launch(self, datasets: tuple, configs: tuple, host) -> None:
        self._begin()
        count = len(configs)
        training_dataset = datasets[0]
        if len(datasets) > 1:
            self._toast(f"Compiling {len(datasets)} datasets into one training snapshot…", "⏳")
            try:
                training_dataset = await run.io_bound(
                    _training_dataset.compile_training_datasets, datasets
                )
            except Exception as exc:  # noqa: BLE001 - surface local merge failures
                log.exception("Could not compile the selected training datasets")
                self._fail("launch", f"Could not compile the selected datasets: {stx.safe(exc)}")
                self._render_form()
                return
        launch_kwargs: dict[str, Any] = {"cluster_user": self.annotator()}
        if host.key != "killarney":
            launch_kwargs["training_host"] = host.key
        self._toast(f"Launching {count} policy learning jobs…", "⏳")

        def launch_all() -> tuple[int, list[str]]:
            launched, failures = 0, []
            for config in configs:
                try:
                    _training.launch(training_dataset, config, **launch_kwargs)
                    launched += 1
                except Exception as exc:  # noqa: BLE001 - report partial sweeps
                    log.exception("Could not launch policy sweep member %s", config.job_name)
                    failures.append(f"{config.job_name}: {exc}")
            return launched, failures

        launched, failures = await run.io_bound(launch_all)
        await run.io_bound(self.reload_history)
        if failures:
            self._fail(
                "launch",
                f"Launched {launched} of {count} policy learning jobs. "
                f"Failed: {stx.safe('; '.join(failures))}",
            )
        else:
            detail = (
                f" on the compiled {training_dataset.num_episodes}-episode dataset"
                if len(datasets) > 1 else ""
            )
            self._toast(
                f"Launched {count} policy learning job{'s' if count != 1 else ''}{detail}."
            )
        self.render()

    # -- policies ---------------------------------------------------------------------

    def _build_history(self) -> None:
        self._build_policies()
        stx.divider()
        stx.subheader("Job history")
        if not self.jobs:
            stx.alert("info", "No policy-learning jobs have been launched yet.")
            return
        policies_by_job = {policy.source_job_id: policy for policy in self.policies}
        for job in self.jobs:
            self._build_job(job, policies_by_job.get(job.job_id))

    def _build_policies(self) -> None:
        stx.subheader("Policies")
        if not self.policies:
            self.delete_pending = None
            stx.alert("info", "No checkpoints have been pulled from Job history yet.")
            return
        if self.delete_pending not in {policy.policy_id for policy in self.policies}:
            self.delete_pending = None
        for policy in self.policies:
            self._build_policy(policy)

    def _build_policy(self, policy) -> None:
        policy_id = policy.policy_id
        available = _training.pulled_policy_available(policy)
        server = _training.local_policy_server_status(policy_id)
        server_running = server is not None and server.running
        pull_status = _policy_pulls.status(policy.source_job_id)
        pull_running = pull_status is not None and pull_status.running
        mode = _training.FINETUNE_MODE_LABELS.get(
            policy.config.finetune_mode, policy.config.finetune_mode
        )
        with stx.container(border=True):
            card = stx.columns((1, 1), gap="large", valign="top")
            with card[0]:
                heading = stx.columns([3, 1.2, 0.8], valign="center")
                with heading[0]:
                    stx.markdown(policy_heading(policy))
                with heading[1]:
                    with stx.popover("View config", key=f"policy_config::{policy_id}",
                                     stretch=True):
                        checkpoint_name = Path(policy.checkpoint).name or "unknown"
                        state = "🟢 available" if available else "🔴 missing"
                        stx.caption(
                            f"{mode} · checkpoint `{checkpoint_name}` · {state} · "
                            f"source job `{policy.source_job_id}`"
                        )
                        stx.caption(f"`{policy.checkpoint}`")
                        stx.json_block(asdict(policy.config))
                with heading[2]:
                    stx.button(
                        "Delete", key=f"policy_delete::{policy_id}", width="content",
                        disabled=server_running or pull_running,
                        help="Stop the local server before deleting this policy."
                        if server_running
                        else "Wait for the checkpoint pull to finish before deleting."
                        if pull_running
                        else "Delete this stored policy and its downloaded artifacts.",
                        on_click=lambda _e: self._ask_delete(policy_id),
                    )
                # Streamlit draws the server controls from a fragment (its own container).
                with stx.container():
                    slot = stx.el("div", "stx-slot").style("display:contents")
                entry = {
                    "policy": policy, "slot": slot,
                    "signature": server_signature(server, available),
                }
                self._servers.append(entry)
                with slot:
                    self._build_server_controls(policy, server, available)
                if self.delete_pending == policy_id:
                    remote = policy.source_backend in {"cluster", "remote"}
                    consequence = (
                        "The locally downloaded checkpoint files will also be removed."
                        if remote
                        else "The source training job and its checkpoint files will remain."
                    )
                    stx.alert(
                        "error",
                        f"Delete stored policy `{policy_id}`? {consequence} "
                        "This cannot be undone.",
                    )
                    actions = stx.columns(2)
                    with actions[0]:
                        stx.button(
                            "✓ Confirm delete", key=f"policy_delete_confirm::{policy_id}",
                            kind="primary", disabled=server_running or pull_running,
                            on_click=lambda _e: self._delete_policy(policy),
                        )
                        self._note(f"delete::{policy_id}")
                    with actions[1]:
                        stx.button(
                            "Cancel", key=f"policy_delete_cancel::{policy_id}",
                            on_click=lambda _e: self._ask_delete(None),
                        )
            summaries = self.eval_summaries.get(policy_id, ())
            with card[1]:
                if summaries:
                    self._build_eval(policy_id, summaries)

    def _ask_delete(self, policy_id: str | None) -> None:
        self._begin()
        self.delete_pending = policy_id
        self._render_history()

    async def _delete_policy(self, policy) -> None:
        self._begin()
        try:
            await run.io_bound(
                lambda: _training.delete_pulled_policy(policy, background_artifacts=True)
            )
        except Exception as exc:  # noqa: BLE001 - keep the shelf usable
            self._fail(
                f"delete::{policy.policy_id}", f"Could not delete stored policy: {stx.safe(exc)}"
            )
            self._render_history()
            return
        self.delete_pending = None
        cleanup = (
            " Disk cleanup is continuing in the background."
            if policy.source_backend in {"cluster", "remote"} else ""
        )
        self._toast(f"Deleted stored policy `{policy.policy_id}`.{cleanup}", "🗑️")
        await run.io_bound(self.reload_history)
        self._render_history()

    # -- local policy servers ---------------------------------------------------------

    def _build_server_controls(self, policy, server, available: bool) -> None:
        policy_id = policy.policy_id
        if policy_model_family(policy) == "cosmos":
            stx.caption(
                "Cosmos model bundle stored locally. Serving still runs through a "
                "Cosmos `/act` server; the OpenPI local launcher is not compatible."
            )
            return
        running = server is not None and server.running
        recorded = (
            server.server_type
            if server is not None and server.server_type in _training.POLICY_SERVER_TYPES
            else "openpi"
        )
        if running:
            self.server_type[policy_id] = recorded
        server_type = self.server_type.setdefault(policy_id, recorded)
        port = self.server_port.setdefault(policy_id, server.port if running else 8000)

        def set_type(value: str) -> None:
            self.server_type[policy_id] = value

        def set_port(value: int) -> None:
            self.server_port[policy_id] = int(value)

        controls = stx.columns([1.1, 1, 2], valign="bottom")
        with controls[0]:
            stx.selectbox(
                _training.POLICY_SERVER_TYPES, server_type, key=f"policy_server_type::{policy_id}",
                label="Server version", disabled=running, on_change=set_type,
                format_func=_training.POLICY_SERVER_LABELS.__getitem__,
                help="OpenPI RTC adds asynchronous test-time Real-Time Chunking with "
                "committed-prefix guidance. It currently requires a JAX qpos policy.",
            )
        with controls[1]:
            stx.number_input(
                port, key=f"policy_server_port::{policy_id}", label="Local server port",
                min_value=1024, max_value=65535, step=1, disabled=running, on_change=set_port,
            )
        if running:
            with controls[2]:
                stx.caption(
                    f"🟢 Local {_training.POLICY_SERVER_LABELS[server.server_type]} "
                    f"process `{server.pid}` · `ws://localhost:{server.port}`"
                )
                stx.button(
                    "■ Stop local server", key=f"policy_server_stop::{policy_id}",
                    on_click=lambda _e: self._stop_server(policy_id, server.port),
                )
            self._build_server_log(policy_id, server)
            return
        with controls[2]:
            stx.button(
                "▶ Launch local server", key=f"policy_server_launch::{policy_id}",
                kind="primary", disabled=not available,
                help="Run this pulled checkpoint on the dashboard machine. The server is "
                "never submitted to Slurm.",
                on_click=lambda _e: self._launch_server(policy),
            )
        self._note(f"server::{policy_id}")
        if server is not None and not server.running:
            stx.caption(
                f":red[Local server exited with code {server.returncode}] · "
                f"log `{server.log_path}`"
            )
            self._build_server_log(policy_id, server)
        if not available:
            stx.caption(
                ":red[Checkpoint files are unavailable] · pull this job again from Job history."
            )

    def _build_server_log(self, policy_id: str, server) -> None:
        def toggled(is_open: bool) -> None:
            (self.server_log_open.add if is_open else self.server_log_open.discard)(policy_id)

        with stx.expander(
            "Server log", expanded=policy_id in self.server_log_open, on_toggle=toggled
        ):
            self._build_log_preview(
                Path(server.log_path), "Download server log", "Server log preview",
                key=f"policy_server_log_download::{server.job_id}",
                missing="Local server log is not available",
            )

    async def _launch_server(self, policy) -> None:
        self._begin()
        policy_id = policy.policy_id
        port = self.server_port.get(policy_id, 8000)
        server_type = self.server_type.get(policy_id, "openpi")
        self._toast("Launching the local policy server…", "⏳")
        try:
            launched = await run.io_bound(
                lambda: _training.launch_pulled_policy_server(
                    policy, port=port, server_type=server_type
                )
            )
        except Exception as exc:  # noqa: BLE001 - surface local launch failures
            self._fail(
                f"server::{policy_id}",
                f"Could not launch the local policy server: {stx.safe(exc)}",
            )
        else:
            self._toast(
                f"{_training.POLICY_SERVER_LABELS[launched.server_type]} process "
                f"{launched.pid} is warmed up and ready on port {launched.port}."
            )
        self._render_history()

    async def _stop_server(self, policy_id: str, port: int) -> None:
        self._begin()
        stopped = await run.io_bound(_training.stop_local_policy_server, policy_id)
        if stopped:
            self._toast(f"Stopped local policy server on port {port}.")
        else:
            self._toast("The local policy server had already exited.", "⚠️")
        self._render_history()

    # -- evaluation outcomes ----------------------------------------------------------

    def _build_eval(self, policy_id: str, summaries: tuple) -> None:
        rollout_count = sum(summary.total for summary in summaries)
        locked = self.recording_locked()
        annotator = self.annotator()
        heading = stx.columns([2, 1.25], valign="center")
        with heading[0]:
            stx.markdown("**Evaluation outcomes**")
        with heading[1]:
            stx.button(
                f"📝 Annotate ({rollout_count})", key=f"policy_eval_annotate::{policy_id}",
                disabled=rollout_count <= 0 or not annotator or locked,
                help="Open every eval rollout recorded for this exact policy artifact in "
                "the official OopsieData annotator. Stop the active recording first."
                if locked
                else "Open every eval rollout recorded for this exact policy artifact "
                "across all eval datasets in the official OopsieData annotator.",
                on_click=lambda _e: self._annotate(policy_id, annotator),
            )
        self._note(f"annotate::{policy_id}")
        chart = None

        def draw() -> None:
            chart.clear()
            if policy_id not in self.chart_open:
                return
            with chart:
                stx.caption(eval_rate_caption(summaries))
                stx.plotly_chart(
                    _policy_eval_figure(summaries), key=f"policy_eval_chart::{policy_id}",
                    mode_bar=False,
                )

        def toggled(on: bool) -> None:
            (self.chart_open.add if on else self.chart_open.discard)(policy_id)
            draw()

        # Charts are drawn on request: a shelf can hold dozens of policies.
        stx.toggle(
            sp.policy_eval_totals_label(summaries), policy_id in self.chart_open,
            key=f"policy_eval_chart_open::{policy_id}", on_change=toggled,
            help="Show the per-dataset, per-condition outcome chart for this policy.",
        )
        chart = stx.el("div", "stx-slot").style("display:contents")
        draw()

    def _close_annotator(self) -> None:
        service, self.annotator_service = self.annotator_service, None
        if service is not None:
            service.stop()

    async def _annotate(self, policy_id: str, annotator: str) -> None:
        from dual_flexiv_control.dashboard import oopsie_annotator as _oopsie_annotator

        self._begin()
        self._close_annotator()
        if self.page.content is not None:
            self.page.content.storage._close_annotator()
        self._toast(
            "Converting this policy's eval rollouts and opening the official "
            "OopsieData annotator…",
            "⏳",
        )

        def start():
            return _oopsie_annotator.start_task_service(
                sp.policy_eval_annotation_sources(policy_id), annotator
            )

        try:
            service = await run.io_bound(start)
        except Exception as exc:  # noqa: BLE001 - leave policy cards usable
            self._fail(
                f"annotate::{policy_id}",
                f"Could not open OopsieData annotator: {stx.safe(exc)}", "⚠️",
            )
            self._render_history()
            return
        self.annotator_service = service

        def dismissed() -> None:
            self._close_annotator()
            self.reload()
            self._render_history()

        open_annotator_dialog(
            self.page, service, f"policy {policy_id}", self._url(service.url), dismissed
        )

    # -- job history ------------------------------------------------------------------

    def _build_job(self, job, pulled) -> None:
        card = job_card(job, pulled)
        with stx.container(border=True):
            heading = stx.columns([3.2, 1.6, 1.2], valign="center")
            name = _training.job_name_suffix(job.config.job_name) or "Unnamed job"
            with heading[0]:
                stx.markdown(
                    f'<span class="dfc-policy-job-name">{_html.escape(name)}</span> · '
                    '<span class="dfc-policy-job-dataset">'
                    f"{_html.escape(str(job.repo_id))}</span> · "
                    f"{_html.escape(sp.policy_job_state(job))}"
                )
            with heading[1]:
                stx.markdown(f"**{stx.safe(job.policy_label)}**")
            with heading[2]:
                stx.caption(stx.safe(job.started_at or "time unavailable"))
            stx.caption(sp.policy_job_dataset_summary(job))
            row = stx.columns([4, 1.25], valign="center")
            with row[0]:
                if card.progress_is_live:
                    # A fragment in Streamlit: it owns a container and redraws each second.
                    with stx.container():
                        slot = stx.el("div", "stx-slot").style("display:contents")
                    entry = {"job": job, "card": card, "slot": slot, "markup": None}
                    self._progress.append(entry)
                else:
                    slot = stx.el("div", "stx-slot").style("display:contents")
                    entry = {"job": job, "card": card, "slot": slot, "markup": None}
                self._draw_progress(entry, progress_markup(job, card))
            with row[1]:
                self._build_resume(job, card.checkpoint_steps)
                with stx.container():
                    slot = stx.el("div", "stx-slot").style("display:contents")
                entry = {"job": job, "card": card, "slot": slot, "signature": None}
                self._pulls.append(entry)
                self._draw_pull(entry)
            if job.detail:
                stx.caption(stx.safe(job.detail))
            artifacts = stx.columns([4, 1.25], valign="top")
            with artifacts[0]:
                self._build_artifacts(job)
            with artifacts[1]:
                if job.running:
                    with stx.container():
                        slot = stx.el("div", "stx-slot").style("display:contents")
                    entry = {"job": job, "slot": slot, "url": None}
                    self._links.append(entry)
                else:
                    slot = stx.el("div", "stx-slot").style("display:contents")
                    entry = {"job": job, "slot": slot, "url": None}
                self._draw_link(entry, _training.wandb_run_url(job))

    def _draw_progress(self, entry: dict, markup: tuple[str, bool]) -> None:
        if markup == entry["markup"] or entry["slot"].is_deleted:
            return
        entry["markup"] = markup
        text, is_caption = markup
        entry["slot"].clear()
        with entry["slot"]:
            if is_caption:
                stx.caption(text)
            else:
                stx.markdown(text, is_html=True)

    def _build_resume(self, job, checkpoint_steps: tuple[int, ...]) -> None:
        control = resume_control(job, checkpoint_steps)
        if control is None:
            return
        resumable, help_text = control
        stx.button(
            "▶ Resume", key=f"policy_resume::{job.job_id}", disabled=not resumable,
            help=help_text, on_click=lambda _e: self._resume(job),
        )
        self._note(f"resume::{job.job_id}")

    async def _resume(self, job) -> None:
        self._begin()
        resumer = getattr(_training, "resume", None)
        if resumer is None:
            self._fail(
                f"resume::{job.job_id}",
                "The live dashboard backend predates resume support; reload the "
                "dashboard process and try again.",
            )
            self._render_history()
            return
        self._toast("Resubmitting from the newest checkpoint…", "⏳")
        try:
            resumed = await run.io_bound(
                lambda: resumer(sp.job_with_cluster_launch_metadata(job))
            )
        except Exception as exc:  # noqa: BLE001 - surface submission failures in UI
            self._fail(
                f"resume::{job.job_id}", f"Could not resume policy-learning job: {stx.safe(exc)}"
            )
            self._render_history()
            return
        remote_id = f" ({resumed.cluster_job_id})" if resumed.cluster_job_id else ""
        self._toast(f"Resumed policy-learning job `{job.job_id}`{remote_id}.", "▶")
        await run.io_bound(self.reload_history)
        self._render_history()

    def _draw_pull(self, entry: dict) -> None:
        job, card = entry["job"], entry["card"]
        status = _policy_pulls.status(job.job_id)
        signature = None if status is None else (status.state, status.running, status.detail)
        if entry["signature"] == (signature,) or entry["slot"].is_deleted:
            return
        entry["signature"] = (signature,)
        pulling = status is not None and status.running
        entry["slot"].clear()
        with entry["slot"]:
            stx.button(
                pull_label(status, card.pulled_is_current), key=f"policy_pull::{job.job_id}",
                disabled=not card.pullable or card.pulled_is_current or pulling,
                help=pull_help(job), on_click=lambda _e: self._pull(job),
            )
            if status is not None and not pulling and status.state == "failed":
                stx.alert("error", f"Checkpoint pull failed: {stx.safe(status.detail)}")

    def _pull(self, job) -> None:
        self._begin()
        self.pull_ack.pop(job.job_id, None)
        pull_job = sp.job_with_cluster_launch_metadata(job)
        _policy_pulls.start(
            job.job_id,
            lambda progress: sp.pull_policy_checkpoint(pull_job, progress=progress),
        )
        # The card's bar now also shows the download, refreshed each second.
        self._render_history()

    def _build_artifacts(self, job) -> None:
        def toggled(is_open: bool) -> None:
            (self.job_open.add if is_open else self.job_open.discard)(job.job_id)

        with stx.expander(
            "Artifacts and logs", expanded=job.job_id in self.job_open, on_toggle=toggled
        ):
            stx.markdown(stx.safe(artifact_paths(job)))
            if job.running:
                with stx.container():
                    slot = stx.el("div", "stx-slot").style("display:contents")
                self._logs.append({"job": job, "slot": slot})
            else:
                slot = stx.el("div", "stx-slot").style("display:contents")
            with slot:
                self._build_job_log(job)
            if job.command:
                stx.code(" ".join(job.command))

    def _build_job_log(self, job) -> None:
        note = None
        if _training.is_remote_job(job) and not job.log_synced_at:
            note = (
                "The local file currently contains submission details; connect to "
                "the cluster to mirror the Slurm run log."
            )
        self._build_log_preview(
            Path(job.log_path), "Download run log", "Run log preview",
            key=f"policy_log_download::{job.job_id}",
            missing="Local log is not available yet", note=note,
        )

    def _build_log_preview(
        self, path: Path, download: str, title: str, *, key: str, missing: str,
        note: str | None = None,
    ) -> None:
        try:
            size = path.stat().st_size
        except OSError as exc:
            stx.caption(f"{missing}: {stx.safe(exc)}")
            return
        if note:
            stx.caption(note)
        stx.download_button(download, path, key=key)
        stx.caption(f"{title} · {_storage.human_size(size)}")
        preview = _logs.read_tail(path)
        stx.code(preview, height=log_height(preview))

    def _draw_link(self, entry: dict, url: str) -> None:
        if entry["url"] == (url,) or entry["slot"].is_deleted:
            return
        entry["url"] = (url,)
        job = entry["job"]
        wandb_enabled = bool(getattr(job.config, "wandb_enabled", False))
        entry["slot"].clear()
        with entry["slot"]:
            stx.link_button(
                "Open in W&B", url or "https://wandb.ai/", key=f"policy_wandb::{job.job_id}",
                icon="open_in_new", disabled=not url,
                help=None if url
                else "Waiting for the W&B run URL to appear in the mirrored log."
                if wandb_enabled
                else "Weights & Biases logging was disabled for this job.",
            )

    # -- timed refresh ----------------------------------------------------------------

    async def _tick(self) -> None:
        if not self.visible or self._busy:
            return
        if self.history_holder is None or self.history_holder.is_deleted:
            return
        self._busy = True
        try:
            self._ticks += 1
            await self._tick_progress()
            if await self._tick_pulls():
                return
            if self._ticks % SERVER_TICKS == 0:
                await self._tick_servers()
            if self._ticks % REMOTE_TICKS == 0:
                await self._tick_remote()
        except Exception:  # noqa: BLE001 - a rebuilt card must not stop the timer
            log.debug("policy learning refresh skipped", exc_info=True)
        finally:
            self._busy = False

    async def _tick_progress(self) -> None:
        entries = list(self._progress)
        if not entries:
            return
        markups = await run.io_bound(
            lambda: [progress_markup(entry["job"], entry["card"]) for entry in entries]
        )
        for entry, markup in zip(entries, markups, strict=True):
            self._draw_progress(entry, markup)

    async def _tick_pulls(self) -> bool:
        """Redraw changed pull buttons; ``True`` when a finished pull redrew the tab."""
        finished = None
        for entry in list(self._pulls):
            job = entry["job"]
            status = _policy_pulls.status(job.job_id)
            if status is not None and not status.running and status.state == "succeeded":
                marker = status.finished_at or status.checkpoint
                if self.pull_ack.get(job.job_id) != marker:
                    self.pull_ack[job.job_id] = marker
                    finished = Path(status.checkpoint).name or "checkpoint"
                    continue
            self._draw_pull(entry)
        if finished is None:
            return False
        self._toast(f"Pulled checkpoint {finished} into Policies.")
        await run.io_bound(self.reload_history)
        self._render_history()
        return True

    async def _tick_servers(self) -> None:
        entries = list(self._servers)
        if not entries:
            return

        def read() -> list[tuple]:
            return [
                (
                    _training.local_policy_server_status(entry["policy"].policy_id),
                    _training.pulled_policy_available(entry["policy"]),
                )
                for entry in entries
            ]

        for entry, (server, available) in zip(entries, await run.io_bound(read), strict=True):
            signature = server_signature(server, available)
            if signature == entry["signature"] or entry["slot"].is_deleted:
                continue
            entry["signature"] = signature
            entry["slot"].clear()
            with entry["slot"]:
                self._build_server_controls(entry["policy"], server, available)

    async def _tick_remote(self) -> None:
        # Refresh running jobs' log previews and W&B links in place.
        for entry in list(self._logs):
            if entry["slot"].is_deleted:
                continue
            entry["slot"].clear()
            with entry["slot"]:
                self._build_job_log(entry["job"])
        for entry in list(self._links):
            self._draw_link(entry, _training.wandb_run_url(entry["job"]))
        # The annotator dialog stays put while its sync thread rewrites metadata.
        if self.annotator_service is not None:
            return

        def read() -> tuple:
            return sp.policy_learning_view_signature(
                _training.history(), _training.pulled_policies(),
                sp.policy_eval_metadata_revision(self.root_dir),
            )

        if await run.io_bound(read) != self._rendered_signature:
            await run.io_bound(self.reload)
            self._render_history()
