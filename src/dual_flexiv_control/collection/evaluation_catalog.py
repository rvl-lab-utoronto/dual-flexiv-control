"""Indexed SQLite catalog for evaluation episode metadata.

LeRobot datasets remain portable: their complete DFC metadata stays in each
meta/dfc.json sidecar. This catalog stores one queryable row per eval episode
under the recording root and can be rebuilt deterministically from those sidecars.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3

CATALOG_RELATIVE_PATH = Path(".dfc") / "evaluations.sqlite3"
CATALOG_SCHEMA_VERSION = 1


def catalog_path(recording_root: str | os.PathLike[str]) -> Path:
    """Return the central evaluation catalog below one recording root."""
    return Path(recording_root).absolute() / CATALOG_RELATIVE_PATH


def _connect(recording_root: str | os.PathLike[str]) -> sqlite3.Connection:
    path = catalog_path(recording_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    version = int(connection.execute("PRAGMA user_version").fetchone()[0])
    if version not in (0, CATALOG_SCHEMA_VERSION):
        connection.close()
        raise RuntimeError(
            f"unsupported evaluation catalog schema {version}; "
            f"expected {CATALOG_SCHEMA_VERSION}"
        )
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            dataset_path TEXT PRIMARY KEY,
            repo_id TEXT NOT NULL,
            task_id TEXT NOT NULL DEFAULT '',
            source_mtime_ns INTEGER NOT NULL DEFAULT -1,
            source_size INTEGER NOT NULL DEFAULT -1,
            normalizer_revision TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS eval_episodes (
            dataset_path TEXT NOT NULL,
            episode_index INTEGER NOT NULL CHECK (episode_index >= 0),
            dataset_repo_id TEXT NOT NULL,
            run_id TEXT NOT NULL DEFAULT '',
            recorded_at TEXT,
            task_id TEXT NOT NULL DEFAULT '',
            policy_id TEXT NOT NULL DEFAULT '',
            policy_name TEXT NOT NULL DEFAULT '',
            serving_backend TEXT NOT NULL DEFAULT 'unknown',
            inference_mode TEXT,
            condition_key TEXT NOT NULL,
            condition_names_json TEXT NOT NULL,
            condition_label TEXT NOT NULL,
            condition_inferred INTEGER NOT NULL DEFAULT 0
                CHECK (condition_inferred IN (0, 1)),
            outcome TEXT NOT NULL DEFAULT 'unannotated'
                CHECK (outcome IN ('success', 'failure', 'unannotated')),
            completed INTEGER CHECK (completed IS NULL OR completed IN (0, 1)),
            metadata_json TEXT NOT NULL,
            PRIMARY KEY (dataset_path, episode_index),
            FOREIGN KEY (dataset_path) REFERENCES datasets(dataset_path)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_eval_policy_group
            ON eval_episodes(
                policy_id, dataset_repo_id, condition_key, outcome
            );
        CREATE INDEX IF NOT EXISTS idx_eval_task
            ON eval_episodes(task_id, policy_id);
        CREATE INDEX IF NOT EXISTS idx_eval_run
            ON eval_episodes(run_id);
        CREATE INDEX IF NOT EXISTS idx_eval_backend
            ON eval_episodes(serving_backend, inference_mode);
        """
    )
    if version == 0:
        connection.execute(f"PRAGMA user_version = {CATALOG_SCHEMA_VERSION}")
        connection.commit()
    return connection


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _condition_identity(metadata: Mapping) -> tuple[tuple[str, ...], str]:
    rollout = _mapping(metadata.get("rollout"))
    selected = rollout.get("conditions")
    single = _mapping(rollout.get("condition"))
    if isinstance(selected, list) and selected:
        entries = selected
    elif selected == []:
        entries = [{"name": "nominal", "config": {"label": "Canonical"}}]
    elif single.get("name"):
        entries = [single]
    else:
        return ("unknown",), "Unknown condition"

    labels: dict[str, str] = {}
    for raw in entries:
        entry = {"name": raw} if isinstance(raw, str) else _mapping(raw)
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        if name in {"canonical", "nominal"}:
            name = "nominal"
        label = str(_mapping(entry.get("config")).get("label") or "").strip()
        labels[name] = (
            "Canonical"
            if name == "nominal"
            else label or name.replace("_", " ").title()
        )
    if len(labels) > 1:
        labels.pop("nominal", None)
    if not labels:
        return ("nominal",), "Canonical"
    names = tuple(sorted(labels))
    return names, " + ".join(labels[name] for name in names)


def episode_record(
    *,
    dataset_path: str | os.PathLike[str],
    dataset_repo_id: str,
    episode_index: int,
    metadata: Mapping,
    dataset_task_id: str = "",
    condition_names: Iterable[str] | None = None,
    condition_label: str | None = None,
    condition_inferred: bool = False,
    outcome: str | None = None,
) -> dict[str, object]:
    """Normalize one complete episode payload into indexed query columns."""
    policy = _mapping(metadata.get("policy"))
    server = _mapping(policy.get("server"))
    artifact = _mapping(server.get("policy_artifact"))
    task = _mapping(metadata.get("task"))
    rollout = _mapping(metadata.get("rollout"))

    if condition_names is None:
        names, default_label = _condition_identity(metadata)
    else:
        names = tuple(sorted({
            str(name).strip() for name in condition_names if str(name).strip()
        })) or ("unknown",)
        default_label = " + ".join(
            "Canonical" if name == "nominal" else name.replace("_", " ").title()
            for name in names
        )
    label = str(condition_label or default_label)

    selected_outcome = outcome
    if selected_outcome is None:
        success = _mapping(metadata.get("metrics")).get("success")
        selected_outcome = (
            "success"
            if success is True
            else "failure"
            if success is False
            else "unannotated"
        )
    if selected_outcome not in {"success", "failure", "unannotated"}:
        raise ValueError(f"invalid evaluation outcome {selected_outcome!r}")

    backend = str(
        policy.get("serving_backend") or server.get("serving_backend") or ""
    ).strip().lower()
    if not backend:
        if policy.get("kind") == "hold":
            backend = "hold"
        elif server.get("lerobot_version"):
            backend = "lerobot"
        elif server.get("model_type"):
            # Historical OpenPI servers predate the explicit backend field.
            backend = "openpi"
        else:
            backend = "unknown"
    task_id = str(
        dataset_task_id
        or task.get("id")
        or task.get("name")
        or ""
    ).strip()
    policy_id = str(artifact.get("artifact_id") or "").strip()
    completed = rollout.get("completed")
    completed_value = None if completed is None else int(bool(completed))
    names_json = json.dumps(list(names), separators=(",", ":"))

    return {
        "dataset_path": str(Path(dataset_path).absolute()),
        "episode_index": int(episode_index),
        "dataset_repo_id": str(dataset_repo_id),
        "run_id": str(metadata.get("run_id") or ""),
        "recorded_at": (
            None
            if metadata.get("recorded_at") is None
            else str(metadata.get("recorded_at"))
        ),
        "task_id": task_id,
        "policy_id": policy_id,
        "policy_name": str(policy.get("name") or ""),
        "serving_backend": backend,
        "inference_mode": (
            None
            if server.get("inference_mode") is None
            else str(server.get("inference_mode"))
        ),
        "condition_key": names_json,
        "condition_names_json": names_json,
        "condition_label": label,
        "condition_inferred": int(bool(condition_inferred)),
        "outcome": selected_outcome,
        "completed": completed_value,
        "metadata_json": json.dumps(
            dict(metadata), sort_keys=True, separators=(",", ":"), default=str
        ),
    }


_EPISODE_COLUMNS = (
    "dataset_path",
    "episode_index",
    "dataset_repo_id",
    "run_id",
    "recorded_at",
    "task_id",
    "policy_id",
    "policy_name",
    "serving_backend",
    "inference_mode",
    "condition_key",
    "condition_names_json",
    "condition_label",
    "condition_inferred",
    "outcome",
    "completed",
    "metadata_json",
)
_EPISODE_PLACEHOLDERS = ", ".join("?" for _ in _EPISODE_COLUMNS)
_EPISODE_UPDATE = ", ".join(
    f"{column}=excluded.{column}"
    for column in _EPISODE_COLUMNS
    if column not in {"dataset_path", "episode_index"}
)
_EPISODE_UPSERT = (
    f"INSERT INTO eval_episodes ({', '.join(_EPISODE_COLUMNS)}) "
    f"VALUES ({_EPISODE_PLACEHOLDERS}) "
    "ON CONFLICT(dataset_path, episode_index) DO UPDATE SET "
    f"{_EPISODE_UPDATE}"
)


def _episode_values(row: Mapping) -> tuple:
    return tuple(row[column] for column in _EPISODE_COLUMNS)


def upsert_episode_metadata(
    recording_root: str | os.PathLike[str],
    *,
    dataset_path: str | os.PathLike[str],
    dataset_repo_id: str,
    episode_index: int,
    metadata: Mapping,
    dataset_task_id: str = "",
) -> None:
    """Immediately index a newly committed eval episode.

    The source revision is deliberately marked dirty. The dashboard's next sync
    enriches legacy condition inference and human annotation precedence.
    """
    row = episode_record(
        dataset_path=dataset_path,
        dataset_repo_id=dataset_repo_id,
        episode_index=episode_index,
        metadata=metadata,
        dataset_task_id=dataset_task_id,
    )
    now = datetime.now(timezone.utc).isoformat()
    path = str(Path(dataset_path).absolute())
    with closing(_connect(recording_root)) as connection, connection:
        connection.execute(
            """
            INSERT INTO datasets(
                dataset_path, repo_id, task_id, source_mtime_ns, source_size,
                normalizer_revision, updated_at
            ) VALUES (?, ?, ?, -1, -1, '', ?)
            ON CONFLICT(dataset_path) DO UPDATE SET
                repo_id=excluded.repo_id,
                task_id=excluded.task_id,
                source_mtime_ns=-1,
                source_size=-1,
                normalizer_revision='',
                updated_at=excluded.updated_at
            """,
            (path, str(dataset_repo_id), str(dataset_task_id), now),
        )
        connection.execute(_EPISODE_UPSERT, _episode_values(row))


def source_revisions(
    recording_root: str | os.PathLike[str],
) -> dict[str, tuple[int, int, str]]:
    """Return the sidecar revision indexed for every cataloged dataset."""
    with closing(_connect(recording_root)) as connection, connection:
        return {
            str(row["dataset_path"]): (
                int(row["source_mtime_ns"]),
                int(row["source_size"]),
                str(row["normalizer_revision"]),
            )
            for row in connection.execute(
                """
                SELECT dataset_path, source_mtime_ns, source_size,
                       normalizer_revision
                FROM datasets
                """
            )
        }


def replace_dataset(
    recording_root: str | os.PathLike[str],
    *,
    dataset_path: str | os.PathLike[str],
    dataset_repo_id: str,
    task_id: str,
    source_mtime_ns: int,
    source_size: int,
    normalizer_revision: str,
    episodes: Iterable[Mapping],
) -> None:
    """Atomically replace all catalog rows sourced from one sidecar."""
    path = str(Path(dataset_path).absolute())
    rows = tuple(episodes)
    now = datetime.now(timezone.utc).isoformat()
    with closing(_connect(recording_root)) as connection, connection:
        connection.execute(
            """
            INSERT INTO datasets(
                dataset_path, repo_id, task_id, source_mtime_ns, source_size,
                normalizer_revision, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(dataset_path) DO UPDATE SET
                repo_id=excluded.repo_id,
                task_id=excluded.task_id,
                source_mtime_ns=excluded.source_mtime_ns,
                source_size=excluded.source_size,
                normalizer_revision=excluded.normalizer_revision,
                updated_at=excluded.updated_at
            """,
            (
                path,
                str(dataset_repo_id),
                str(task_id),
                int(source_mtime_ns),
                int(source_size),
                str(normalizer_revision),
                now,
            ),
        )
        connection.execute(
            "DELETE FROM eval_episodes WHERE dataset_path = ?", (path,)
        )
        if rows:
            connection.executemany(
                _EPISODE_UPSERT, (_episode_values(row) for row in rows)
            )


def remove_missing_datasets(
    recording_root: str | os.PathLike[str],
    active_dataset_paths: Iterable[str | os.PathLike[str]],
) -> None:
    """Delete rows for eval datasets no longer present below the root."""
    active = tuple(sorted({
        str(Path(path).absolute()) for path in active_dataset_paths
    }))
    with closing(_connect(recording_root)) as connection, connection:
        if not active:
            connection.execute("DELETE FROM datasets")
            return
        placeholders = ", ".join("?" for _ in active)
        connection.execute(
            f"DELETE FROM datasets WHERE dataset_path NOT IN ({placeholders})",
            active,
        )


def summary_rows(
    recording_root: str | os.PathLike[str],
) -> tuple[sqlite3.Row, ...]:
    """Aggregate plot-ready outcome counts entirely in SQL."""
    with closing(_connect(recording_root)) as connection, connection:
        return tuple(connection.execute(
            """
            SELECT
                policy_id,
                dataset_repo_id,
                task_id,
                condition_names_json,
                serving_backend,
                inference_mode,
                MIN(condition_label) AS condition_label,
                SUM(CASE WHEN outcome = 'success' THEN 1 ELSE 0 END) AS success,
                SUM(CASE WHEN outcome = 'failure' THEN 1 ELSE 0 END) AS failure,
                SUM(CASE WHEN outcome = 'unannotated' THEN 1 ELSE 0 END)
                    AS unannotated,
                SUM(condition_inferred) AS inferred
            FROM eval_episodes
            WHERE policy_id <> ''
            GROUP BY
                policy_id,
                dataset_repo_id,
                task_id,
                condition_key,
                serving_backend,
                inference_mode,
                condition_names_json
            ORDER BY
                policy_id,
                dataset_repo_id,
                condition_key,
                serving_backend,
                inference_mode
            """
        ))
