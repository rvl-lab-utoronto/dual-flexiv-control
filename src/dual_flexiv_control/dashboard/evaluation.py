"""Committed evaluation outcomes by policy, dataset, and condition combination."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

from ..collection import evaluation_catalog as _eval_catalog
from ..collection.dataset_metadata import metadata_path, read_dataset_metadata
from . import storage as _storage

log = logging.getLogger(__name__)

EVALUATION_VIEW_REVISION = 9


@dataclass(frozen=True)
class _PolicyEvalDatasetSummary:
    """Outcome counts for one policy, dataset, and condition combination."""

    policy_id: str
    dataset_repo_id: str
    task_label: str
    success: int
    failure: int
    unannotated: int
    condition_names: tuple[str, ...] = ("unknown",)
    condition_label: str = "Unknown condition"
    inferred: int = 0
    serving_backend: str = "unknown"
    inference_mode: str | None = None

    @property
    def annotated(self) -> int:
        return self.success + self.failure

    @property
    def total(self) -> int:
        return self.annotated + self.unannotated

    @property
    def success_rate(self) -> float | None:
        return self.success / self.annotated if self.annotated else None

    @property
    def engine_label(self) -> str:
        mode = {
            ("openpi", None): "No RTC",
            ("lerobot", "train_rtc"): "Train RTC",
            ("lerobot", "rtc_guided"): "Test RTC",
            ("lerobot", "rtc_trained"): "All RTC",
            ("lerobot", "no_rtc"): "No RTC",
            ("hold", None): "Hold",
            ("cosmos", None): "Cosmos",
            ("gr00t", None): "GR00T",
            ("cleandiffuser", None): "CleanDiffuser",
        }.get((self.serving_backend, self.inference_mode))
        if mode is not None:
            return mode
        backend = {
            "openpi": "OpenPI",
            "lerobot": "LeRobot",
            "hold": "Hold",
            "cosmos": "Cosmos",
            "gr00t": "GR00T",
            "cleandiffuser": "CleanDiffuser",
        }.get(self.serving_backend, "")
        if not backend or not self.inference_mode:
            return backend
        fallback_mode = self.inference_mode.replace("_", " ")
        return f"{backend} · {fallback_mode}"


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _eval_episode_policy_id(metadata: Mapping | None) -> str:
    """Resolve the immutable pulled-policy identity recorded by the server."""
    policy = _mapping(_mapping(metadata).get("policy"))
    server = _mapping(policy.get("server"))
    artifact = _mapping(server.get("policy_artifact"))
    artifact_id = artifact.get("artifact_id")
    return str(artifact_id).strip() if artifact_id is not None else ""


def _eval_episode_serving_profile(
    metadata: Mapping | None,
) -> tuple[str, str | None]:
    """Return the normalized inference backend and optional mode."""
    policy = _mapping(_mapping(metadata).get("policy"))
    server = _mapping(policy.get("server"))
    backend = str(
        policy.get("serving_backend") or server.get("serving_backend") or ""
    ).strip().lower()
    if not backend:
        if policy.get("kind") == "hold":
            backend = "hold"
        elif server.get("lerobot_version"):
            backend = "lerobot"
        elif server.get("model_type"):
            backend = "openpi"
        else:
            backend = "unknown"
    mode = server.get("inference_mode")
    return backend, None if mode is None else str(mode)


def _eval_dataset_task_label(
    dataset: _storage.DatasetInfo,
    episodes: list[_storage.EpisodeInfo],
) -> str:
    """Return a compact task identity without conflating eval datasets."""
    dataset_meta = _mapping(_mapping(dataset.metadata).get("dataset"))
    task_meta = _mapping(dataset_meta.get("task"))
    if not task_meta and episodes:
        task_meta = _mapping(_mapping(episodes[0].metadata).get("task"))
    name = str(task_meta.get("id") or task_meta.get("name") or "").strip()
    if name:
        return name
    collection_repo_id = str(task_meta.get("collection_repo_id") or "").rstrip("/")
    if collection_repo_id:
        return collection_repo_id.rsplit("/", 1)[-1]
    return dataset.repo_id.rstrip("/").rsplit("/", 1)[-1]


def _eval_episode_outcome_bucket(metadata: Mapping, annotator: str) -> str:
    """Use the latest valid human outcome across users, then the quick metric.

    ``annotator`` is retained for caller compatibility; shared rates must not
    depend on who is viewing them. Multiple labels never multiply an episode.
    """
    native = _mapping(metadata.get("episode_annotations"))
    legacy = _mapping(_mapping(metadata.get("annotations")).get("oopsie"))
    outcomes = []
    for username in sorted(set(native) | set(legacy)):
        try:
            attrs = _storage.oopsie_annotation_attrs_from_metadata(metadata, username)
            if attrs is None:
                continue
            annotation = _storage.read_oopsie_annotation_attrs(attrs)
        except Exception as exc:  # noqa: BLE001 - one bad label must not hide a card
            log.warning("could not decode OopsieData eval annotation: %s", exc)
            continue
        outcome = str(_mapping(annotation).get("outcome") or "").strip().lower()
        if outcome not in {"failure", "success", "success_suboptimal", "success_side_effect"}:
            continue
        raw_timestamp = attrs.get("timestamp") or attrs.get("annotated_at")
        try:
            timestamp = datetime.fromisoformat(str(raw_timestamp).replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=timezone.utc)
            recorded_at = timestamp.timestamp()
        except (ValueError, TypeError, OverflowError):
            recorded_at = float("-inf")
        # Stable username tie-break keeps equal/missing timestamps viewer-independent.
        outcomes.append((recorded_at, username, "failure" if outcome == "failure" else "success"))
    if outcomes:
        return max(outcomes)[2]

    value = _mapping(metadata.get("metrics")).get("success")
    return (
        "success"
        if value is True
        else "failure"
        if value is False
        else "unannotated"
    )


def _eval_episode_conditions(metadata: Mapping, tasks: Mapping) -> tuple:
    """Prefer recorded conditions; infer legacy views only from exact camera maps."""
    rollout = _mapping(metadata.get("rollout"))
    selected = rollout.get("conditions")
    single = _mapping(rollout.get("condition"))

    def identity(entries):
        labels = {}
        for entry in entries:
            entry = {"name": entry} if isinstance(entry, str) else _mapping(entry)
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            if name in {"canonical", "nominal"}:
                name = "nominal"
            label = str(_mapping(entry.get("config")).get("label") or "").strip()
            labels[name] = (
                "Nominal" if name == "nominal"
                else label or name.replace("_", " ").title()
            )
        if len(labels) > 1:
            labels.pop("nominal", None)
        if not labels:
            return ("nominal",), "Nominal"
        names = tuple(sorted(labels))
        return names, " + ".join(labels[name] for name in names)

    if isinstance(selected, list) and selected:
        names, label = identity(selected)
        return names, label, False
    if single.get("name"):
        names, label = identity([single])
        return names, label, False
    # Curacao records no eval conditions (yet): an episode without any is a
    # nominal rollout. ``tasks`` is kept for the jeju-compatible signature.
    return ("nominal",), "Nominal", False


def _policy_eval_summary_index_in_memory(
    datasets,
    annotator: str = "",
    *,
    policy_task_ids: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[_PolicyEvalDatasetSummary, ...]]:
    """Aggregate episodes by exact policy, supported task, dataset, and conditions.

    Missing policy task metadata remains permissive for legacy artifacts.
    """
    counts: dict[tuple, dict[str, object]] = {}
    tasks: dict = {}  # no task-defined conditions to classify against (see _eval_episode_conditions)
    for dataset in datasets:
        if dataset.kind != "eval" or dataset.num_episodes <= 0:
            continue
        try:
            episodes = _storage.list_episodes(dataset)
        except Exception as exc:  # noqa: BLE001 - one bad eval must not hide others
            log.warning("skipping unreadable eval dataset %s: %s", dataset.repo_id, exc)
            continue
        task_label = _eval_dataset_task_label(dataset, episodes)
        for episode in episodes:
            metadata = _mapping(episode.metadata)
            policy_id = _eval_episode_policy_id(metadata)
            if not policy_id:
                # Legacy endpoint-only records cannot be assigned safely to an
                # exact pulled checkpoint, so do not guess from a display name.
                continue
            supported = (
                None if policy_task_ids is None else policy_task_ids.get(policy_id)
            )
            if supported and task_label not in supported:
                continue
            names, label, inferred = _eval_episode_conditions(metadata, tasks)
            backend, inference_mode = _eval_episode_serving_profile(metadata)
            key = (policy_id, dataset.repo_id, names, backend, inference_mode)
            row = counts.setdefault(
                key,
                {
                    "task_label": task_label,
                    "condition_label": label,
                    "inferred": 0,
                    "success": 0,
                    "failure": 0,
                    "unannotated": 0,
                },
            )
            bucket = _eval_episode_outcome_bucket(metadata, annotator)
            row[bucket] = int(row[bucket]) + 1
            row["inferred"] = int(row["inferred"]) + int(inferred)

    by_policy: dict[str, list[_PolicyEvalDatasetSummary]] = {}
    for (policy_id, repo_id, names, backend, inference_mode), row in counts.items():
        by_policy.setdefault(policy_id, []).append(
            _PolicyEvalDatasetSummary(
                policy_id=policy_id,
                dataset_repo_id=repo_id,
                task_label=str(row["task_label"]),
                success=int(row["success"]),
                failure=int(row["failure"]),
                unannotated=int(row["unannotated"]),
                condition_names=names,
                condition_label=str(row["condition_label"]),
                serving_backend=backend,
                inference_mode=inference_mode,
                inferred=int(row["inferred"]),
            )
        )
    return {
        policy_id: tuple(
            sorted(
                rows,
                key=lambda row: (
                    row.condition_names != ("nominal",),
                    row.condition_names,
                    row.task_label,
                    row.dataset_repo_id,
                    row.serving_backend,
                    row.inference_mode or "",
                ),
            )
        )
        for policy_id, rows in by_policy.items()
    }


def _normalizer_revision(tasks: Mapping) -> str:
    """Fingerprint everything besides the sidecar that shapes catalog rows.

    No task definitions feed the classification on curacao, so the view
    revision alone invalidates rows written by an older normalizer.
    """
    return f"{EVALUATION_VIEW_REVISION}:curacao"


def _dataset_task_label_from_metadata(
    dataset_repo_id: str,
    dataset_metadata: Mapping,
    episodes: Mapping,
) -> str:
    dataset_payload = _mapping(dataset_metadata.get("dataset"))
    task = _mapping(dataset_payload.get("task"))
    if not task:
        first = next(
            (
                _mapping(metadata).get("task")
                for _index, metadata in sorted(
                    episodes.items(),
                    key=lambda item: (
                        int(item[0]) if str(item[0]).isdigit() else float("inf")
                    ),
                )
                if isinstance(metadata, Mapping)
            ),
            {},
        )
        task = _mapping(first)
    task_id = str(task.get("id") or task.get("name") or "").strip()
    if task_id:
        return task_id
    collection_repo_id = str(task.get("collection_repo_id") or "").rstrip("/")
    if collection_repo_id:
        return collection_repo_id.rsplit("/", 1)[-1]
    return str(dataset_repo_id).rstrip("/").rsplit("/", 1)[-1]


def _catalog_root(datasets) -> tuple[Path, tuple] | None:
    eval_datasets = tuple(
        dataset
        for dataset in datasets
        if dataset.kind == "eval" and dataset.num_episodes > 0
    )
    if not eval_datasets or any(not getattr(dataset, "path", None) for dataset in eval_datasets):
        return None
    root = Path(_storage.collection_root()).absolute()
    for dataset in eval_datasets:
        try:
            Path(dataset.path).absolute().relative_to(root)
        except ValueError:
            return None
    return root, eval_datasets


def _sync_evaluation_catalog(
    root: Path,
    datasets: tuple,
    tasks: Mapping,
    annotator: str,
) -> None:
    """Backfill changed sidecars and discard rows for removed eval datasets."""
    normalizer_revision = _normalizer_revision(tasks)
    revisions = _eval_catalog.source_revisions(root)
    active_paths = tuple(Path(dataset.path).absolute() for dataset in datasets)

    for dataset in datasets:
        dataset_path = Path(dataset.path).absolute()
        sidecar = metadata_path(dataset_path)
        try:
            stat = sidecar.stat()
            source_revision = (
                int(stat.st_mtime_ns),
                int(stat.st_size),
                normalizer_revision,
            )
        except FileNotFoundError:
            source_revision = (-1, -1, normalizer_revision)
        if revisions.get(str(dataset_path)) == source_revision:
            continue

        try:
            dataset_metadata = read_dataset_metadata(dataset_path)
        except Exception as exc:  # noqa: BLE001 - one sidecar must not hide all plots
            log.warning(
                "could not index eval metadata for %s: %s",
                dataset.repo_id,
                exc,
            )
            continue
        episodes = _mapping(dataset_metadata.get("episodes"))
        task_label = _dataset_task_label_from_metadata(
            dataset.repo_id, dataset_metadata, episodes
        )
        rows = []
        for raw_index, raw_metadata in episodes.items():
            try:
                episode_index = int(raw_index)
            except (TypeError, ValueError):
                log.warning(
                    "ignoring non-integer eval episode key %r in %s",
                    raw_index,
                    dataset.repo_id,
                )
                continue
            if episode_index < 0 or episode_index >= int(dataset.num_episodes):
                continue
            metadata = _mapping(raw_metadata)
            names, label, inferred = _eval_episode_conditions(metadata, tasks)
            rows.append(_eval_catalog.episode_record(
                dataset_path=dataset_path,
                dataset_repo_id=dataset.repo_id,
                episode_index=episode_index,
                metadata=metadata,
                dataset_task_id=task_label,
                condition_names=names,
                condition_label=label,
                condition_inferred=inferred,
                outcome=_eval_episode_outcome_bucket(metadata, annotator),
            ))

        _eval_catalog.replace_dataset(
            root,
            dataset_path=dataset_path,
            dataset_repo_id=dataset.repo_id,
            task_id=task_label,
            source_mtime_ns=source_revision[0],
            source_size=source_revision[1],
            normalizer_revision=normalizer_revision,
            episodes=rows,
        )

    _eval_catalog.remove_missing_datasets(root, active_paths)


def _policy_eval_summary_index_database(
    datasets,
    annotator: str,
    policy_task_ids: Mapping[str, tuple[str, ...]] | None,
) -> dict[str, tuple[_PolicyEvalDatasetSummary, ...]] | None:
    resolved = _catalog_root(datasets)
    if resolved is None:
        return None
    root, eval_datasets = resolved
    tasks: dict = {}  # no task-defined conditions to classify against (see _eval_episode_conditions)
    _sync_evaluation_catalog(root, eval_datasets, tasks, annotator)

    by_policy: dict[str, list[_PolicyEvalDatasetSummary]] = {}
    for row in _eval_catalog.summary_rows(root):
        policy_id = str(row["policy_id"])
        task_label = str(row["task_id"])
        supported = (
            None if policy_task_ids is None else policy_task_ids.get(policy_id)
        )
        if supported and task_label not in supported:
            continue
        names = tuple(str(name) for name in json.loads(row["condition_names_json"]))
        by_policy.setdefault(policy_id, []).append(
            _PolicyEvalDatasetSummary(
                policy_id=policy_id,
                dataset_repo_id=str(row["dataset_repo_id"]),
                task_label=task_label,
                success=int(row["success"]),
                failure=int(row["failure"]),
                unannotated=int(row["unannotated"]),
                condition_names=names,
                condition_label=str(row["condition_label"]),
                inferred=int(row["inferred"]),
                serving_backend=str(row["serving_backend"]),
                inference_mode=(
                    None
                    if row["inference_mode"] is None
                    else str(row["inference_mode"])
                ),
            )
        )
    return {
        policy_id: tuple(
            sorted(
                rows,
                key=lambda row: (
                    row.condition_names != ("nominal",),
                    row.condition_names,
                    row.task_label,
                    row.dataset_repo_id,
                    row.serving_backend,
                    row.inference_mode or "",
                ),
            )
        )
        for policy_id, rows in by_policy.items()
    }


def _policy_eval_summary_index(
    datasets,
    annotator: str = "",
    *,
    policy_task_ids: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, tuple[_PolicyEvalDatasetSummary, ...]]:
    """Synchronize the eval catalog and aggregate plot rows with indexed SQL."""
    datasets = tuple(datasets)
    try:
        index = _policy_eval_summary_index_database(
            datasets, annotator, policy_task_ids
        )
    except Exception:  # noqa: BLE001 - plots retain the portable sidecar fallback
        log.exception("evaluation catalog query failed; using sidecar fallback")
        index = None
    if index is not None:
        return index
    return _policy_eval_summary_index_in_memory(
        datasets,
        annotator,
        policy_task_ids=policy_task_ids,
    )


def _policy_eval_figure(summaries: tuple[_PolicyEvalDatasetSummary, ...]):
    """Build one stacked outcome column per condition, dataset, and engine."""
    import plotly.graph_objects as go

    categories = [
        (
            f"{summary.dataset_repo_id}::{','.join(summary.condition_names)}::"
            f"{summary.serving_backend}::{summary.inference_mode or ''}"
        )
        for summary in summaries
    ]
    multiple_datasets = len({summary.dataset_repo_id for summary in summaries}) > 1
    labels = [
        "<br>".join(
            filter(
                None,
                (
                    (
                        "Nominal"
                        if summary.condition_names == ("nominal",)
                        else summary.condition_label.replace(" + ", "<br>")
                    ),
                    summary.task_label if multiple_datasets else "",
                ),
            )
        )
        for summary in summaries
    ]
    figure = go.Figure()
    for label, field, color in (
        ("Success", "success", "#22c55e"),
        ("Failure", "failure", "#ef4444"),
        ("Unannotated", "unannotated", "#64748b"),
    ):
        values = [int(getattr(summary, field)) for summary in summaries]
        figure.add_bar(
            name=label,
            x=categories,
            y=values,
            marker_color=color,
            customdata=[[index] for index in range(len(summaries))],
            text=[str(value) if value else "" for value in values],
            textposition="inside",
            # Keep the chart visually quiet while preserving Plotly click events.
            # ``skip`` suppresses events as well as the tooltip.
            hoverinfo="none",
        )
    for category, summary in zip(categories, summaries):
        rate = summary.success_rate
        figure.add_annotation(
            x=category,
            y=summary.total,
            text="SR —" if rate is None else f"SR {rate:.0%}",
            showarrow=False,
            yshift=12,
            font={"size": 12, "color": "#e5e7eb"},
        )
    figure.update_layout(
        barmode="stack",
        height=330,
        margin={"l": 42, "r": 12, "t": 54, "b": 95},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#d1d5db"},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0,
        },
        xaxis={
            "title": None,
            "tickmode": "array",
            "tickvals": categories,
            "ticktext": labels,
            "tickangle": 0,
            "automargin": True,
            "gridcolor": "rgba(148,163,184,0.08)",
        },
        yaxis={
            "title": "Rollouts",
            "rangemode": "tozero",
            "dtick": 5,
            "gridcolor": "rgba(148,163,184,0.18)",
        },
        hovermode=False,
    )
    return figure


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
