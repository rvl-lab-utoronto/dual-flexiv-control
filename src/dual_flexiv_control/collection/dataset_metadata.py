"""DFC-owned metadata stored alongside a LeRobot dataset.

LeRobot owns ``meta/info.json`` and the parquet episode tables. Per-episode DFC
annotations (collection timestamp, policy identity, rollout status, and future
metrics such as success) live in one small atomic JSON sidecar instead of adding
repeated string columns to every recorded frame.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading

DFC_METADATA_FILE = "dfc.json"
DFC_METADATA_VERSION = 1
_METADATA_LOCK = threading.RLock()


def metadata_path(dataset_dir: str | os.PathLike[str]) -> Path:
    return Path(dataset_dir) / "meta" / DFC_METADATA_FILE


def read_dataset_metadata(dataset_dir: str | os.PathLike[str]) -> dict:
    """Return the DFC sidecar, or an empty dict for legacy datasets."""
    path = metadata_path(dataset_dir)
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"DFC dataset metadata at {path} must be a JSON object")
    episodes = value.get("episodes", {})
    if not isinstance(episodes, dict):
        raise ValueError(f"DFC dataset metadata at {path} has invalid episodes")
    return value


def write_dataset_metadata(dataset_dir: str | os.PathLike[str], value: dict) -> None:
    """Atomically replace the DFC sidecar."""
    with _METADATA_LOCK:
        path = metadata_path(dataset_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
            os.replace(tmp, path)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass


def initialize_dataset_metadata(
    dataset_dir: str | os.PathLike[str],
    *,
    kind: str,
    dataset: dict | None = None,
) -> dict:
    """Create/validate the sidecar and return its current contents.

    A dataset may be resumed by later runs, but its semantic kind may not change:
    demonstrations, evaluations, and skill replays must never silently share one
    LeRobot folder.
    """
    with _METADATA_LOCK:
        current = read_dataset_metadata(dataset_dir)
        if current:
            existing_kind = str(current.get("kind", "collection"))
            if existing_kind != kind:
                raise ValueError(
                    f"dataset metadata identifies {existing_kind!r}, not {kind!r}"
                )
            return current
        current = {
            "schema_version": DFC_METADATA_VERSION,
            "kind": kind,
            "dataset": dict(dataset or {}),
            "episodes": {},
        }
        write_dataset_metadata(dataset_dir, current)
        return current


def add_episode_metadata(
    dataset_dir: str | os.PathLike[str], episode_index: int, metadata: dict
) -> None:
    """Attach metadata to one already-committed LeRobot episode."""
    with _METADATA_LOCK:
        current = read_dataset_metadata(dataset_dir)
        if not current:
            raise ValueError("DFC dataset metadata was not initialized")
        episodes = current.setdefault("episodes", {})
        episodes[str(int(episode_index))] = dict(metadata)
        write_dataset_metadata(dataset_dir, current)


def set_episode_annotation(
    dataset_dir: str | os.PathLike[str],
    episode_index: int,
    *,
    annotator: str,
    annotation_attrs: dict,
    kind: str,
) -> dict:
    """Merge native OopsieData annotator-group attrs into one episode entry.

    Legacy datasets may not have a DFC sidecar yet, so annotation is also a
    valid point at which to initialize one. Existing episode provenance,
    metrics, and other annotators are retained.
    """
    annotator = str(annotator).strip()
    if not annotator:
        raise ValueError("annotator must not be empty")
    if not isinstance(annotation_attrs, dict):
        raise TypeError("annotation_attrs must be a dict")

    with _METADATA_LOCK:
        current = read_dataset_metadata(dataset_dir)
        if not current:
            current = {
                "schema_version": DFC_METADATA_VERSION,
                "kind": str(kind),
                "dataset": {},
                "episodes": {},
            }
        elif str(current.get("kind", "collection")) != str(kind):
            raise ValueError(
                f"dataset metadata identifies {current.get('kind')!r}, not {kind!r}"
            )

        episodes = current.setdefault("episodes", {})
        episode_key = str(int(episode_index))
        episode = dict(episodes.get(episode_key) or {})
        episode_annotations = dict(episode.get("episode_annotations") or {})
        episode_annotations[annotator] = dict(annotation_attrs)
        episode["episode_annotations"] = episode_annotations
        episodes[episode_key] = episode
        write_dataset_metadata(dataset_dir, current)
        return dict(annotation_attrs)


def remap_episode_metadata(
    metadata: dict, old_indices_in_new_order: list[int]
) -> dict:
    """Re-index episode annotations after LeRobot rebuilds a dataset."""
    out = dict(metadata)
    old = metadata.get("episodes", {}) if metadata else {}
    out["episodes"] = {
        str(new_index): old[str(old_index)]
        for new_index, old_index in enumerate(old_indices_in_new_order)
        if str(old_index) in old
    }
    return out
