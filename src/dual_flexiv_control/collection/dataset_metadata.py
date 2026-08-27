"""DFC-owned metadata stored alongside a LeRobot dataset.

LeRobot owns ``meta/info.json`` and the parquet episode tables.  Evaluation
annotations (policy identity, rollout status, and future metrics such as
success) are application metadata, so DFC keeps them in one small atomic JSON
sidecar instead of adding repeated string columns to every recorded frame.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DFC_METADATA_FILE = "dfc.json"
DFC_METADATA_VERSION = 1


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
    demonstrations and evaluations must never silently share one LeRobot folder.
    """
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
    current = read_dataset_metadata(dataset_dir)
    if not current:
        raise ValueError("DFC dataset metadata was not initialized")
    episodes = current.setdefault("episodes", {})
    episodes[str(int(episode_index))] = dict(metadata)
    write_dataset_metadata(dataset_dir, current)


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

