"""The Storage tab: browse, replay, annotate, download, move and delete rollouts.

Everything that reads or changes recordings is ``dashboard/storage.py`` (and
``skills``, ``replay``, ``downloads``, ``oopsie_annotator``); the task grouping
is in ``dashboard/logic.py``. This module lays the widgets out and keeps the
selection per page.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any

from nicegui import run
from nicegui import ui

from . import downloads as _downloads
from . import skills as _skills
from . import storage as _storage
from .tasks import discover_tasks
from dual_flexiv_control.datasets import OOPSIE_OUTCOME_LABELS

from . import stx
from . import logic

if TYPE_CHECKING:
    from .page import DashboardPage

log = logging.getLogger(__name__)

#: Run phases that write recordings; stored rollouts are read-only meanwhile.
RECORDING_PHASES = ("collection", "eval", "skill")
ROW_COLUMNS = [0.6, 5, 0.8, 0.8, 0.8]


def sel_key(repo_id: str, index: int) -> str:
    return f"stor_sel::{repo_id}::{index}"


def episode_details(ds, episode, annotator: str) -> str:
    """The markdown of one rollout row, before its download link.

    Recorded text is escaped here because this markdown subset passes raw HTML
    through.
    """
    task = stx.safe(episode.tasks[0]) if episode.tasks else "—"
    repo = stx.safe(ds.repo_id)
    details = (
        f"**#{episode.index}** · :gray[Collected {_storage.episode_collected_date(episode)}] · "
        f"{episode.length} frames · {episode.duration_s:.1f}s  \n"
        f":gray[{task} · {repo}]"
    )
    metadata = episode.metadata or {}
    if ds.kind == "eval":
        policy_meta = metadata.get("policy", {})
        rollout = metadata.get("rollout", {})
        metrics = metadata.get("metrics", {})
        status = "complete" if rollout.get("completed") else "partial"
        metric_text = f" · success {metrics['success']}" if "success" in metrics else ""
        details += (
            f"  \n:violet[Eval · {stx.safe(policy_meta.get('name', 'unknown policy'))} · "
            f"{stx.safe(policy_meta.get('control_kind', 'unknown control'))} · {status}"
            f"{stx.safe(metric_text)}]"
        )
        if rollout.get("failed"):
            failure = str(rollout.get("failure") or "no reason recorded")
            failure = stx.safe(failure).replace("[", "(").replace("]", ")")
            details += f"  \n:red[Failed run · not a trial of the task · {failure}]"
    elif ds.kind == "skill":
        skill_meta = metadata.get("skill", {})
        source_episode = metadata.get("replay", {}).get("source_episode")
        source_text = f" · source #{source_episode}" if source_episode is not None else ""
        details += (
            f"  \n:green[Skill rollout · {stx.safe(skill_meta.get('name', 'unknown skill'))}"
            f"{stx.safe(source_text)}]"
        )
    else:
        details += "  \n:blue[Demo]"
    annotation = _storage.oopsie_annotation_from_metadata(episode.metadata, annotator)
    if isinstance(annotation, dict):
        outcome = str(annotation.get("outcome") or "")
        if outcome in OOPSIE_OUTCOME_LABELS:
            details += (
                f"  \n:green[Annotated · {OOPSIE_OUTCOME_LABELS[outcome]} · {stx.safe(annotator)}]"
            )
    return details


def open_annotator_dialog(page, service, scope_label: str, url: str, dismissed) -> None:
    """The dialog around the official OopsieData annotator.

    ``dismissed`` runs however the dialog goes away; it stops ``service``.
    """
    workspace = service.workspace
    with page.root, ui.dialog() as dialog:
        with stx.dialog("Annotate rollouts", "📝", dialog.close, large=True):
            stx.caption(
                f"Official OopsieData annotator · `{scope_label}` · "
                f"{len(workspace.targets)} rollout(s) · annotator `{workspace.annotator}`"
            )
            stx.iframe(url, height=860)
            if service.error:
                stx.alert("warning", stx.safe(service.error), "⚠️")
            stx.caption(
                "The official Save annotation action writes native HDF5 attrs; DFC "
                "mirrors those attrs into the dataset sidecar automatically. Source "
                "rollout files stay read-only."
            )
            stx.button("Close annotator", on_click=lambda _e: dialog.close())
    dialog.on("hide", lambda _e: dismissed())
    dialog.open()


class StoragePanel:
    """Selection and pending actions of one page's Storage tab."""

    def __init__(self, page: DashboardPage) -> None:
        self.page = page
        self.holder = None
        self.footer = None
        self.root_dir = ""
        self.groups: list = []
        self.task_key: str | None = None
        self.kind: str | None = None
        self.selected: set[tuple[str, int]] = set()
        self.pending: dict | None = None
        self.replay_target: tuple[str, int] | None = None
        self.replay_logged: tuple[str, int] | None = None
        self.replay_url: str | None = None
        self.download_format: dict[str, str] = {}
        self.download_ready: dict[str, dict] = {}
        self.annotator_service: Any = None
        #: One-render messages, keyed by where Streamlit would have emitted them.
        self._notes: dict[str, tuple[str, str, str | None]] = {}
        self._locked = False
        self._ctx: dict[str, Any] = {}

    # -- data -------------------------------------------------------------------------

    def reload(self) -> None:
        """Walk the recording roots again (Streamlit: a full rerun of the tab)."""
        self.root_dir = _storage.collection_root()
        self.groups = logic.storage_task_groups(
            discover_tasks(), _storage.discover_datasets(self.root_dir)
        )

    def recording_locked(self) -> bool:
        active = self.page.registry.active()
        return active is not None and active.phase in RECORDING_PHASES

    def annotator(self) -> str:
        return self.page.bus.active_cluster_user()

    def _url(self, url: str) -> str:
        from .content import browser_url

        return browser_url(url, self.page.content.host_header if self.page.content else None)

    # -- plumbing ---------------------------------------------------------------------

    def build(self) -> None:
        self.reload()
        # Streamlit redraws the browser from a fragment, which owns a container.
        with stx.container():
            self.holder = stx.el("div", "stx-slot").style("display:contents")
        self._locked = self.recording_locked()
        self.render()

    def on_show(self) -> None:
        """The tab became visible again: pick up recordings made meanwhile."""
        if self.holder is None:
            return
        self.reload()
        self.render()

    def on_snapshot(self) -> None:
        if self.holder is None or self.holder.is_deleted:
            return
        locked = self.recording_locked()
        if locked != self._locked:
            self._locked = locked
            if not locked:
                self.reload()  # a run just finished: its rollout is on disk now
            self.render()

    def render(self) -> None:
        if self.holder is None:
            return
        self.holder.clear()
        with self.holder:
            with stx.container("storage_selector_section"):
                group = self._build_selector()
                self._build_contents(group)

    def refresh(self, *, reload: bool = False) -> None:
        if reload:
            self.reload()
        self.render()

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

    # -- selector ---------------------------------------------------------------------

    def _build_selector(self):
        by_key = {group.key: group for group in self.groups}
        if self.task_key not in by_key:
            self.task_key = next(iter(by_key), None)
        cols = stx.columns((0.42, 2.58, 0.8), gap="small", valign="center")
        with cols[0]:
            stx.markdown('<div class="dfc-storage-task-label">Task</div>', is_html=True)
        with cols[1]:
            stx.selectbox(
                list(by_key), self.task_key, key="storage_task",
                placeholder="Select a recorded task…" if by_key else "No recorded tasks",
                disabled=not by_key, format_func=lambda key: by_key[key].label,
                on_change=self._set_task,
            )
        with cols[2]:
            stx.button(
                "↻ Refresh", key="storage_refresh",
                help="Re-scan the recording and skill roots.",
                on_click=lambda _e: self._rescan(),
            )
        group = by_key.get(self.task_key)
        stx.segmented(
            logic.STORAGE_KINDS, self.kind, key="storage_kind", required=False,
            disabled=group is None, on_change=self._set_kind,
        )
        return group

    def _set_task(self, key: str) -> None:
        self._begin()
        self.task_key = key
        self.render()

    def _set_kind(self, kind: str | None) -> None:
        self._begin()
        self.kind = kind
        self.render()

    async def _rescan(self) -> None:
        self._begin()
        _storage.reset()
        _skills.reset()
        await run.io_bound(self.reload)
        self.page._reload_config(force=True)
        self.render()

    # -- one task ---------------------------------------------------------------------

    def _build_contents(self, group) -> None:
        if group is None:
            stx.alert("info", f"No recorded tasks yet under `{self.root_dir}`.")
            return
        self._build_task_annotation(group)
        datasets = logic.storage_datasets_for_kind(group, self.kind)
        if not datasets:
            if self.kind is None:
                noun = "rollouts"
            else:
                noun = "skill replays" if self.kind == "Skill" else f"{self.kind.lower()} rollouts"
            stx.alert("info", f"No {noun} have been recorded for `{group.label}`.")
            return
        task_name = group.key.removeprefix("task:") if group.key.startswith("task:") else None
        self._build_rollouts(datasets, task_name)

    def _build_task_annotation(self, group) -> None:
        datasets = logic.storage_datasets_for_kind(group, None)
        rollout_count = sum(dataset.num_episodes for dataset in datasets)
        annotator = self.annotator()
        cols = stx.columns([3, 1.25], valign="center")
        with cols[0]:
            stx.caption(
                "Task annotation always includes every Demo, Skill, and Eval rollout in "
                f"`{group.label}`, regardless of the rollout filter."
            )
        with cols[1]:
            stx.button(
                f"📝 Annotate task ({rollout_count})", key=f"stor_annotate_task::{group.key}",
                disabled=rollout_count <= 0 or not annotator or self.recording_locked(),
                help="Convert every rollout belonging to this Storage task to complete "
                "OopsieData episodes, then review and save per-user annotations in the "
                "official tool. Episode checkbox selection and the rollout filter do not "
                "change this task-wide scope.",
                on_click=lambda _e: self._annotate(group, datasets, annotator),
            )
            self._note("annotate")

    # -- rollouts ---------------------------------------------------------------------

    def _build_rollouts(self, datasets, task_name: str | None) -> None:
        locked = self.recording_locked()
        dataset_by_repo = {ds.repo_id: ds for ds in datasets}
        rows: list[tuple[Any, Any]] = []
        empty, unreadable = [], []
        for ds in datasets:
            if ds.num_episodes <= 0:
                empty.append(ds)
                continue
            try:
                rows.extend((ds, episode) for episode in _storage.list_episodes(ds))
            except Exception as exc:  # noqa: BLE001 - one recording must not hide its peers
                unreadable.append((ds, str(exc)))

        stx.caption(
            f"{self.kind or 'All'} · {len(rows)} rollouts · "
            f"{sum(episode.length for _ds, episode in rows)} frames · "
            f"{_storage.human_size(sum(ds.size_bytes for ds in datasets))}"
        )
        if locked:
            stx.alert(
                "warning",
                "A rollout is being recorded — stop it before changing stored rollouts.", "⚠️",
            )
        for ds in empty:
            stx.alert(
                "info", f"`{ds.repo_id}` has no committed rollouts (empty or interrupted)."
            )
            if not self._build_dataset_confirmation(ds) and not locked:
                self._build_delete_dataset_button(ds)
        for ds, error in unreadable:
            stx.alert("error", f"Could not read `{ds.repo_id}`: {stx.safe(error)}")
            if not self._build_dataset_confirmation(ds) and not locked:
                self._build_delete_dataset_button(ds)
        self._note("delete")
        if not rows:
            return

        annotator = self.annotator()
        download_server = None
        if any(episode.data_path is not None for _ds, episode in rows):
            try:
                download_server = _downloads.start_server()
            except Exception as exc:  # noqa: BLE001 - downloads should not hide Storage
                stx.alert("warning", f"Episode downloads are unavailable: {stx.safe(exc)}", "⚠️")

        # Rows that no longer exist cannot stay selected.
        self.selected &= {(ds.repo_id, episode.index) for ds, episode in rows}
        self._ctx = {
            "rows": rows, "dataset_by_repo": dataset_by_repo, "locked": locked,
            "download_server": download_server, "task_name": task_name,
        }
        with stx.container("stor_rows", height=1050, border=True):
            header = stx.columns(ROW_COLUMNS)
            for column, label in zip(
                header, ("Select", "Episode", "Replay", "Teach", "Delete"), strict=True
            ):
                with column:
                    stx.markdown(
                        f'<div class="dfc-storage-column-header">{label}</div>', is_html=True
                    )
            for ds, episode in rows:
                self._build_row(ds, episode, annotator, download_server, locked, task_name)
        self.footer = stx.el("div", "stx-slot").style("display:contents")
        self._render_footer()

    def _build_row(self, ds, episode, annotator, download_server, locked, task_name) -> None:
        ref = (ds.repo_id, episode.index)
        row = stx.columns(ROW_COLUMNS)
        with row[0]:
            stx.checkbox(
                "select", ref in self.selected, key=sel_key(*ref), collapsed=True,
                disabled=locked, on_change=lambda on, ref=ref: self._toggle(ref, on),
            )
        details = episode_details(ds, episode, annotator)
        if download_server is not None and episode.data_path is not None:
            try:
                bundle = _storage.episode_download(ds, episode)
                url = self._url(
                    download_server.register_archive(
                        bundle.filename,
                        files={item.archive_path: item.path for item in bundle.files},
                        generated_files={bundle.manifest_path: bundle.manifest},
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep the row usable
                log.warning(
                    "could not publish %s episode %d: %s", ds.repo_id, episode.index, exc
                )
                details += "  \n:orange[Episode download unavailable]"
            else:
                details += (
                    f"  \n[⬇ Episode data · {_storage.human_size(bundle.size_bytes)} source]({url})"
                )
        with row[1]:
            stx.markdown(details)
        with row[2]:
            stx.button(
                "▶", key=f"stor_play::{ds.repo_id}::{episode.index}", width="content",
                help="Replay this rollout (3D arms + cameras + plots).",
                on_click=lambda _e: self._replay(*ref),
            )
        with row[3]:
            stx.button(
                "🎓", key=f"stor_teach::{ds.repo_id}::{episode.index}", width="content",
                disabled=locked or ds.kind != "collection",
                help="Teach this demonstration's measured trajectory as a skill.",
                on_click=lambda _e: self._teach(ds, episode.index, task_name),
            )
        with row[4]:
            stx.button(
                "🗑️", key=f"stor_del::{ds.repo_id}::{episode.index}", width="content",
                disabled=locked,
                on_click=lambda _e: self._ask_delete({ds.repo_id: [episode.index]}),
            )

    def _toggle(self, ref: tuple[str, int], on: bool) -> None:
        self._begin()
        self.selected.add(ref) if on else self.selected.discard(ref)
        self._render_footer()

    # -- below the table ---------------------------------------------------------------

    def _render_footer(self) -> None:
        if self.footer is None or self.footer.is_deleted:
            return
        self.footer.clear()
        with self.footer:
            self._build_footer()

    def _build_footer(self) -> None:
        rows = self._ctx["rows"]
        dataset_by_repo = self._ctx["dataset_by_repo"]
        locked = self._ctx["locked"]
        selected_rows = [
            (ds, episode) for ds, episode in rows if (ds.repo_id, episode.index) in self.selected
        ]
        selectable = [] if locked else [(ds.repo_id, episode.index) for ds, episode in rows]
        selected_locked = locked and bool(selected_rows)
        selections: dict[str, list[int]] = {}
        for ds, episode in selected_rows:
            selections.setdefault(ds.repo_id, []).append(episode.index)

        stx.divider()
        bar = stx.columns([1, 1, 2, 2])
        with bar[0]:
            stx.button(
                "Select all", disabled=not selectable,
                on_click=lambda _e: self._select(selectable, True),
            )
        with bar[1]:
            stx.button(
                "Clear", disabled=not selected_rows,
                on_click=lambda _e: self._select(list(self.selected), False),
            )
        with bar[2]:
            stx.button(
                f"↪️ Move selected ({len(selected_rows)})",
                disabled=selected_locked or not selected_rows,
                on_click=lambda _e: self._open_move_dialog(dataset_by_repo, selections),
            )
        with bar[3]:
            stx.button(
                f"🗑️ Delete selected ({len(selected_rows)})", kind="primary",
                disabled=selected_locked or not selected_rows,
                on_click=lambda _e: self._ask_delete(selections),
            )

        if len(selections) == 1:
            repo_id = next(iter(selections))
            self._build_selected_download(
                dataset_by_repo[repo_id],
                [episode for ds, episode in rows if ds.repo_id == repo_id],
                selections[repo_id], locked=selected_locked,
                download_server=self._ctx["download_server"],
            )
        elif len(selections) > 1:
            stx.alert(
                "info",
                "Individual rollout downloads are available in each row. To build one "
                "multi-rollout archive, select rollouts from a single recording.",
            )
        self._build_rollout_confirmation(dataset_by_repo)
        self._note("teach")
        if self.replay_target and self.replay_target[0] in dataset_by_repo:
            self._build_replay(dataset_by_repo[self.replay_target[0]])

    def _select(self, refs, on: bool) -> None:
        self._begin()
        self.selected = (self.selected | set(refs)) if on else (self.selected - set(refs))
        self.render()

    # -- downloads --------------------------------------------------------------------

    def _build_selected_download(
        self, ds, episodes, selected: list[int], *, locked: bool, download_server
    ) -> None:
        labels = tuple(_storage.DOWNLOAD_FORMATS.values())
        by_label = {label: key for key, label in _storage.DOWNLOAD_FORMATS.items()}
        label = self.download_format.get(ds.repo_id)
        if label not in labels:
            label = labels[0]
        format_key = by_label[label]
        username = self.annotator() if format_key == "oopsie" else ""
        signature = (ds.repo_id, tuple(selected), format_key, username)
        ready = self.download_ready.get(ds.repo_id)
        if ready is not None and ready.get("signature") != signature:
            self.download_ready.pop(ds.repo_id, None)
            ready = None
        disabled = (
            locked or not selected or download_server is None
            or (format_key == "oopsie" and not username)
        )
        chosen = [episode for episode in episodes if episode.index in set(selected)]

        def set_format(value: str) -> None:
            self._begin()
            self.download_format[ds.repo_id] = value
            self._render_footer()

        controls = stx.columns([1, 3])
        with controls[0]:
            stx.selectbox(
                labels, label, key=f"stor_download_format::{ds.repo_id}",
                label="Download format", on_change=set_format,
                help="LeRobot creates a reindexed dataset; HDF5 uses OopsieData format v1.",
            )
            if format_key == "oopsie":
                stx.caption(
                    f"Operator: `{username or 'unavailable'}` · cluster username",
                    help="The OopsieData operator name is the username configured for cluster "
                    "authentication. The lab ID comes from contributor_config.yaml.",
                )
        with controls[1]:
            stx.button(
                f"Build selected download ({len(selected)})",
                key=f"stor_download_build::{ds.repo_id}", disabled=disabled,
                on_click=lambda _e: self._build_download(
                    ds, chosen, format_key, username, signature, download_server
                ),
            )
            self._note("download")
            if ready is not None:
                stx.link_button(
                    f"⬇ Download {ready['filename']} · "
                    f"{_storage.human_size(ready['size_bytes'])}",
                    ready["url"],
                )
        if ready is None and format_key == "oopsie":
            stx.caption(
                "OopsieData export requires a configured contributor lab ID and measured "
                "gripper opening width in every selected episode."
            )

    async def _build_download(
        self, ds, chosen, format_key, username, signature, download_server
    ) -> None:
        self._begin()
        self._toast(f"Building {_storage.DOWNLOAD_FORMATS[format_key]} archive…", "⏳")

        def build() -> dict:
            bundle = _storage.selected_episode_download(
                ds, chosen, format_key, cluster_username=username
            )
            url = download_server.register_archive(
                bundle.filename, files={item.archive_path: item.path for item in bundle.files}
            )
            return {
                "signature": signature, "url": url, "filename": bundle.filename,
                "size_bytes": bundle.size_bytes,
            }

        try:
            ready = await run.io_bound(build)
        except Exception as exc:  # noqa: BLE001 - report conversion failure in the tab
            self.download_ready.pop(ds.repo_id, None)
            self._fail("download", f"Could not build selected download: {stx.safe(exc)}", "⚠️")
        else:
            ready["url"] = self._url(ready["url"])
            self.download_ready[ds.repo_id] = ready
        self._render_footer()

    # -- delete -----------------------------------------------------------------------

    def _ask_delete(self, selections: dict[str, list[int]]) -> None:
        self._begin()
        self.pending = {"rollouts": {repo: list(idx) for repo, idx in selections.items()}}
        self._render_footer()

    def _cancel_pending(self, *, whole: bool = False) -> None:
        self._begin()
        self.pending = None
        self.render() if whole else self._render_footer()

    def _build_delete_dataset_button(self, ds) -> None:
        def ask(_e) -> None:
            self._begin()
            self.pending = {"repo_id": ds.repo_id, "whole": True}
            self.render()

        stx.button(
            "🗑️ Delete task recording", key=f"stor_delds::{ds.repo_id}", kind="primary",
            on_click=ask,
        )

    def _build_dataset_confirmation(self, ds) -> bool:
        pending = self.pending
        if not pending or pending.get("repo_id") != ds.repo_id:
            return False
        whole = pending.get("whole", False)
        idxs = pending.get("indices")
        if whole or (idxs is not None and len(idxs) >= ds.num_episodes):
            target = "the **entire task recording**"
        else:
            target = f"**{len(idxs)} episode(s)**: {idxs}"
        stx.alert("error", f"Delete {target}? This cannot be undone.")
        actions = stx.columns(2)
        with actions[0]:
            stx.button(
                "✓ Confirm delete", kind="primary",
                on_click=lambda _e: self._delete_dataset(ds, None if whole else idxs),
            )
        with actions[1]:
            stx.button("Cancel", on_click=lambda _e: self._cancel_pending(whole=True))
        return True

    def _build_rollout_confirmation(self, dataset_by_repo) -> bool:
        selections = self.pending.get("rollouts") if self.pending else None
        if not selections:
            return False
        valid = {
            repo_id: [int(index) for index in indices]
            for repo_id, indices in selections.items()
            if repo_id in dataset_by_repo and indices
        }
        if not valid:
            self.pending = None
            return False
        count = sum(len(indices) for indices in valid.values())
        scope = f" across {len(valid)} recordings" if len(valid) > 1 else ""
        stx.alert("error", f"Delete **{count} rollout(s)**{scope}? This cannot be undone.")
        actions = stx.columns(2)
        with actions[0]:
            stx.button(
                "✓ Confirm delete", key="stor_confirm_rollouts", kind="primary",
                on_click=lambda _e: self._delete_rollouts(dataset_by_repo, valid),
            )
        with actions[1]:
            stx.button(
                "Cancel", key="stor_cancel_rollouts",
                on_click=lambda _e: self._cancel_pending(),
            )
        return True

    def _forget(self, repo_ids) -> None:
        """Drop selection and replay state that pointed into reindexed recordings."""
        touched = set(repo_ids)
        self.selected = {ref for ref in self.selected if ref[0] not in touched}
        if self.replay_target and self.replay_target[0] in touched:
            self.replay_target = None
            self.replay_logged = None

    async def _delete_dataset(self, ds, indices: list[int] | None) -> None:
        self._begin()

        def delete() -> str:
            if indices is None:
                _storage.delete_dataset(ds)
                return f"Removed task recording `{ds.repo_id}`."
            result = _storage.delete_episodes(ds, indices)
            if result == "dataset-removed":
                return f"Removed task recording `{ds.repo_id}`."
            return f"Deleted {len(indices)} episode(s) from `{ds.repo_id}`; re-indexed."

        try:
            message = await run.io_bound(delete)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            self._fail("delete", f"Delete failed: {stx.safe(exc)}")
            self.render()
            return
        self._forget([ds.repo_id])
        self.pending = None
        self._toast(message, "🗑️")
        await run.io_bound(self.reload)
        self.render()

    async def _delete_rollouts(self, dataset_by_repo, selections: dict[str, list[int]]) -> None:
        self._begin()
        touched: list[str] = []
        deleted = 0

        def delete() -> None:
            nonlocal deleted
            for repo_id, indices in selections.items():
                _storage.delete_episodes(dataset_by_repo[repo_id], indices)
                deleted += len(indices)
                touched.append(repo_id)

        try:
            await run.io_bound(delete)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            self._fail(
                "delete", f"Delete failed after removing {deleted} rollout(s): {stx.safe(exc)}"
            )
            self._forget(touched)
            await run.io_bound(self.reload)
            self.render()
            return
        self._forget(touched)
        self.pending = None
        self._toast(f"Deleted {deleted} rollout(s).", "🗑️")
        await run.io_bound(self.reload)
        self.render()

    # -- move -------------------------------------------------------------------------

    def _open_move_dialog(self, dataset_by_repo, selections: dict[str, list[int]]) -> None:
        sources = [dataset_by_repo[repo_id] for repo_id in selections]
        count = sum(len(indices) for indices in selections.values())
        kinds = sorted({source.kind for source in sources})
        state: dict[str, Any] = {"mode": "Existing storage path", "name": "", "existing": {}}
        all_datasets = _storage.discover_datasets(_storage.collection_root())
        source_repos = {source.repo_id for source in sources}
        candidates = {
            kind: [
                ds for ds in all_datasets if ds.kind == kind and ds.repo_id not in source_repos
            ]
            for kind in kinds
        }

        def resolve() -> tuple[dict | None, str]:
            """Destinations (None until complete) and a task-name error."""
            if state["mode"] == "New storage path":
                if not state["name"].strip():
                    return None, ""
                try:
                    return _storage.storage_task_destinations(sources, state["name"]), ""
                except (TypeError, ValueError) as exc:
                    return None, str(exc)
            if len(state["existing"]) == len(kinds):
                return {kind: ds.repo_id for kind, ds in state["existing"].items()}, ""
            return None, ""

        with self.page.root, ui.dialog() as dialog:
            with stx.dialog("Move selected rollouts", "↪️", dialog.close) as body:
                pass

        def set_mode(mode: str) -> None:
            state["mode"] = mode
            draw()

        def set_name(name: str) -> None:
            state["name"] = name
            draw_tail()

        def set_existing(kind: str, ds) -> None:
            if ds is None:
                state["existing"].pop(kind, None)
            else:
                state["existing"][kind] = ds
            draw_tail()

        tail_holder: dict[str, Any] = {}

        def draw_tail() -> None:
            tail = tail_holder["el"]
            tail.clear()
            if state.get("moving"):
                with tail:
                    stx.caption("Moving and validating the selected recordings…")
                return
            destinations, name_error = resolve()
            locked = self.recording_locked()
            with tail:
                if name_error:
                    stx.alert("error", stx.safe(name_error), "⚠️")
                elif destinations is not None:
                    prefix = (
                        "New recording(s): " if state["mode"] == "New storage path"
                        else "Append to: "
                    )
                    stx.caption(
                        prefix + ", ".join(f"`{repo_id}`" for repo_id in destinations.values())
                    )
                if locked:
                    stx.alert(
                        "warning", "A rollout started while this dialog was open; stop it first."
                    )
                error = tail_holder.get("error")
                if error:
                    stx.alert("error", error, "⚠️")
                stx.button(
                    f"↪️ Move {count} rollout(s)", kind="primary",
                    disabled=destinations is None or bool(name_error) or locked,
                    on_click=lambda _e: move(),
                )

        def draw() -> None:
            body.clear()
            with body:
                stx.markdown(
                    f"Move **{count} rollout(s)** from {len(sources)} recording(s). Source "
                    "recordings are reindexed after the move."
                )
                stx.segmented(
                    ("Existing storage path", "New storage path"), state["mode"],
                    key="stor_move_destination_mode", on_change=set_mode,
                )
                if state["mode"] == "New storage path":
                    stx.text_input(
                        state["name"], key="stor_move_task_name", label="New task name",
                        placeholder="example_task", on_change=set_name,
                        help="Used as the Storage task and dataset name. The original rollout "
                        "language instruction is retained; this does not create a runnable "
                        "task YAML.",
                    )
                else:
                    for kind in kinds:
                        options = candidates[kind]
                        stx.selectbox(
                            options, state["existing"].get(kind),
                            key=f"stor_move_existing_{kind}",
                            label=f"Existing {kind} storage path",
                            placeholder=(
                                f"Select an existing {kind} recording…" if options
                                else f"No other {kind} recordings available"
                            ),
                            disabled=not options,
                            format_func=lambda ds: ds.repo_id.removeprefix("dfc/"),
                            on_change=lambda ds, kind=kind: set_existing(kind, ds),
                        )
                tail_holder["el"] = stx.el("div", "stx-slot").style("display:contents")
            draw_tail()

        async def move() -> None:
            # A second click can otherwise queue a second move of the old paths.
            if state.get("moving"):
                return
            state["moving"] = True
            tail_holder["error"] = None
            new = state["mode"] == "New storage path"
            task_name = state["name"] if new else None
            existing = None if new else dict(state["existing"])
            draw_tail()
            self._toast("Building and validating the moved recordings…", "⏳")
            try:
                result = await run.io_bound(
                    lambda: _storage.move_episodes_to_task(
                        _storage.collection_root(),
                        [(dataset_by_repo[repo], indices) for repo, indices in selections.items()],
                        task_name,
                        existing_destinations=existing,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep the dialog open with context
                state["moving"] = False
                tail_holder["error"] = f"Could not move selected rollouts: {stx.safe(exc)}"
                draw_tail()
                return
            self._begin()
            self._forget(selections)
            _storage.reset()
            dialog.close()
            self._toast(
                f"Moved {result.moved_episodes} rollout(s) to `{result.task_name}`.", "↪️"
            )
            await run.io_bound(self.reload)
            self.render()

        draw()
        dialog.open()

    # -- annotate ---------------------------------------------------------------------

    def _close_annotator(self) -> None:
        service, self.annotator_service = self.annotator_service, None
        if service is not None:
            service.stop()

    async def _annotate(self, group, datasets, annotator: str) -> None:
        from . import oopsie_annotator as _oopsie_annotator

        self._begin()
        self._close_annotator()
        self._toast(
            "Converting the complete task and opening the official OopsieData annotator…", "⏳"
        )

        def start():
            sources = tuple(
                (dataset, tuple(_storage.list_episodes(dataset)))
                for dataset in datasets
                if dataset.num_episodes > 0
            )
            return _oopsie_annotator.start_task_service(sources, annotator)

        try:
            service = await run.io_bound(start)
        except Exception as exc:  # noqa: BLE001 - leave Storage usable
            self._fail("annotate", f"Could not open OopsieData annotator: {stx.safe(exc)}", "⚠️")
            self.render()
            return
        self.annotator_service = service

        def dismissed() -> None:
            # Persist final attrs and stop only the disposable annotation helper.
            self._close_annotator()
            self.refresh(reload=True)

        open_annotator_dialog(self.page, service, group.label, self._url(service.url), dismissed)

    # -- replay -----------------------------------------------------------------------

    async def _replay(self, repo_id: str, index: int) -> None:
        """Select one episode and log it into the dedicated Rerun viewer."""
        from . import replay as _replay_backend

        self._begin()
        self.replay_target = (repo_id, int(index))
        self.replay_logged = None
        ds = self._ctx.get("dataset_by_repo", {}).get(repo_id)
        if ds is None:
            self._render_footer()
            return
        self._toast(f"Loading episode #{index} (decoding video + posing arms)…", "⏳")
        target = self.replay_target

        def load() -> tuple[str, int]:
            viewer = _replay_backend.start_replay_viewer()
            return viewer.web_url, _replay_backend.log_episode(ds, index)

        try:
            url, frames = await run.io_bound(load)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            self._fail("replay", f"Replay failed: {stx.safe(exc)}")
        else:
            if self.replay_target == target:
                self.replay_url = self._url(url)
                self.replay_logged = target
                self._toast(f"Loaded {frames} frames — press play or scrub the timeline.", "▶")
        self._render_footer()

    def _close_replay(self) -> None:
        self._begin()
        self.replay_target = None
        self.replay_logged = None
        self._render_footer()

    def _build_replay(self, ds) -> None:
        repo_id, index = self.replay_target
        # Dataset shrank/reindexed after deletion, leaving a stale target.
        if index < 0 or index >= ds.num_episodes:
            self.replay_target = None
            self.replay_logged = None
            return
        stx.divider()
        head = stx.columns([5, 1.25, 1.25, 1])
        with head[0]:
            stx.markdown(f"### ▶ Replaying episode **#{index}** of `{repo_id}`")
        with head[1]:
            stx.button(
                "← Previous", key=f"replay_prev::{repo_id}::{index}", disabled=index <= 0,
                help="Load the previous episode in this dataset.",
                on_click=lambda _e: self._replay(repo_id, index - 1),
            )
        with head[2]:
            stx.button(
                "Next →", key=f"replay_next::{repo_id}::{index}",
                disabled=index >= ds.num_episodes - 1,
                help="Load the next episode in this dataset.",
                on_click=lambda _e: self._replay(repo_id, index + 1),
            )
        with head[3]:
            stx.button("✕ Close", on_click=lambda _e: self._close_replay())
        self._note("replay")
        if self.replay_logged != self.replay_target or not self.replay_url:
            return
        stx.caption(
            "Solid arms = measured follower joint state · translucent ghost = "
            "commanded follower joint target (`action`) · "
            "press play (▶) or scrub the synchronized Rerun timeline."
        )
        stx.iframe(self.replay_url, height=logic.VIEWER_HEIGHT_PX)

    # -- teach ------------------------------------------------------------------------

    async def _teach(self, ds, index: int, task_name: str | None) -> None:
        """Save one episode's measured trajectory as a skill, one click."""
        self._begin()
        name = _skills.default_name(ds.repo_id, index)
        self._toast(f"Teaching `{name}` from episode #{index}…", "⏳")
        try:
            info = await run.io_bound(
                lambda: _skills.teach_from_episode(ds, index, name, task_name=task_name)
            )
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            self._fail("teach", f"Teach failed: {stx.safe(exc)}")
            self._render_footer()
            return
        self._toast(
            f"Taught skill `{info.name}` — {info.frames} frames · "
            f"{info.duration_s:.1f}s · {', '.join(info.sides)}. "
            "Repeat it from the Viewer tab.",
            "🎓",
        )
        await run.io_bound(self.reload)
        self.page._reload_config(force=True)
        self.page.update()
        self.render()
