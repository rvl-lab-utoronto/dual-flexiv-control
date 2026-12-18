"""DFC-owned metadata stored alongside a LeRobot dataset.

LeRobot owns ``meta/info.json`` and the parquet episode tables. Per-episode DFC
annotations (collection timestamp, policy identity, rollout status, and future
metrics such as success) live in one small atomic JSON sidecar instead of adding
repeated string columns to every recorded frame.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import threading

DFC_METADATA_FILE = "dfc.json"
DFC_METADATA_VERSION = 1
_METADATA_LOCK = threading.RLock()
# Sidecars whose file lock this process already holds, for re-entrant updates.
_HELD_FILE_LOCKS: dict[Path, int] = {}


@contextmanager
def _metadata_update(dataset_dir: str | os.PathLike[str]):
    """Serialize one sidecar read-modify-write across threads and processes.

    The session daemon writes eval episodes and relabels outcomes while the
    dashboard saves annotations into the same sidecar. Like ``DatasetLock``, the
    lock file sits beside the dataset so copies of the dataset tree never carry it.
    """
    dataset = Path(dataset_dir).absolute()
    with _METADATA_LOCK:
        if dataset in _HELD_FILE_LOCKS:
            _HELD_FILE_LOCKS[dataset] += 1
            try:
                yield
            finally:
                _HELD_FILE_LOCKS[dataset] -= 1
            return
        dataset.parent.mkdir(parents=True, exist_ok=True)
        with (dataset.parent / f".{dataset.name}.metadata.lock").open("a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            _HELD_FILE_LOCKS[dataset] = 1
            try:
                yield
            finally:
                del _HELD_FILE_LOCKS[dataset]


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
    with _metadata_update(dataset_dir):
        current = read_dataset_metadata(dataset_dir)
        if current:
            existing_kind = str(current.get("kind", "collection"))
            if existing_kind != kind:
                raise ValueError(
                    f"dataset metadata identifies {existing_kind!r}, not {kind!r}"
                )
            # Resumed datasets can gain auxiliary streams partway through.
            # Only episodes with their own sidecar entry have samples.
            if dataset:
                stored = current.setdefault("dataset", {})
                if not isinstance(stored, dict):
                    raise ValueError(f"invalid DFC dataset metadata in {dataset_dir}")
                changed = False
                if "full_rate_proprio" in dataset and "full_rate_proprio" not in stored:
                    stored["full_rate_proprio"] = dataset["full_rate_proprio"]
                    changed = True
                live = dataset.get("live_visualization") or {}
                if "sidecar" in live and "sidecar" not in stored.get("live_visualization", {}):
                    stored.setdefault("live_visualization", dict(live))["sidecar"] = live["sidecar"]
                    changed = True
                if changed:
                    write_dataset_metadata(dataset_dir, current)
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
    with _metadata_update(dataset_dir):
        current = read_dataset_metadata(dataset_dir)
        if not current:
            raise ValueError("DFC dataset metadata was not initialized")
        episodes = current.setdefault("episodes", {})
        episodes[str(int(episode_index))] = dict(metadata)
        write_dataset_metadata(dataset_dir, current)


def set_episode_metric(
    dataset_dir: str | os.PathLike[str],
    episode_index: int,
    name: str,
    value,
    *,
    expected_recorded_at: str | None = None,
    source: str | None = None,
) -> dict:
    """Set one quick metric on a committed episode and return its metadata.

    The rollout writes ``metrics`` once, when it saves. This is the only later
    writer, used when the operator picks or changes the outcome afterwards.
    The source changes atomically with the value, including when an operator
    confirms the same verdict a policy already reported.

    Deleting an episode re-indexes the ones after it. A caller acting on an
    episode it saw earlier passes that episode's ``recorded_at`` so a different
    episode now at the same index is refused rather than relabeled.
    """
    with _metadata_update(dataset_dir):
        current = read_dataset_metadata(dataset_dir)
        episodes = current.get("episodes") or {}
        episode_key = str(int(episode_index))
        episode = episodes.get(episode_key)
        if not isinstance(episode, dict):
            raise KeyError(
                f"episode {episode_key} has no DFC metadata in {dataset_dir}"
            )
        if (
            expected_recorded_at is not None
            and episode.get("recorded_at") != expected_recorded_at
        ):
            raise ValueError(
                f"episode {episode_key} in {dataset_dir} is no longer the one "
                "that was saved; reload and try again"
            )
        metrics = dict(episode.get("metrics") or {})
        origin = f"{name}_source"
        if name not in metrics or metrics[name] is not value or metrics.get(origin) != source:
            metrics[name] = value
            if value is not None and source is not None:
                metrics[origin] = source
            else:
                metrics.pop(origin, None)
            episode = {**episode, "metrics": metrics}
            episodes[episode_key] = episode
            write_dataset_metadata(dataset_dir, current)
        return dict(episode)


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

    with _metadata_update(dataset_dir):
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
