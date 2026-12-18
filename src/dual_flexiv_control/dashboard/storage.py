"""Recorded-episode storage: discover, download, move, and delete saved episodes.

Backs the dashboard's **Storage** tab. Collection and eval write episodes as
LeRobot datasets under ``recording.root`` (one folder per ``repo_id``,
possibly namespaced, e.g. ``dfc/pick``). This module:

* finds every dataset under that root (any folder with a ``meta/info.json``),
* lists each dataset's episodes (index, frame count, duration, task, data + MP4s),
* builds portable, episode-scoped download manifests,
* moves selected episodes into a new or existing task while preserving annotations,
* deletes episodes — single or in bulk.

Deletion detail: LeRobot's :func:`dataset_tools.delete_episodes` is an *immutable*
op (it builds a fresh, re-indexed dataset and refuses to empty one). So a partial
delete rebuilds into a temp dir and atomically swaps it into place; deleting every
episode just removes the dataset folder. Both leave the on-disk dataset
self-consistent (contiguous ``episode_index`` / frame index, updated meta + stats).
"""

from __future__ import annotations

import atexit
from collections.abc import Mapping
import copy
import contextlib
from datetime import datetime
from datetime import timezone
import json
import logging
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path

from ..collection.dataset_lock import DatasetLock
from ..collection.dataset_metadata import read_dataset_metadata
from ..collection.dataset_metadata import remap_episode_metadata
from ..collection.dataset_metadata import set_episode_annotation
from ..collection.dataset_metadata import write_dataset_metadata
from ..datasets import EpisodeRef
from ..datasets import DfcGripperPositionTransform
from ..datasets import LeRobotEpisodeReader
from ..datasets import OopsieIdentity
from ..datasets import OopsieSink
from ..datasets import convert_episodes
from ..datasets import export_lerobot_subset
from ..datasets import oopsie_annotation_attrs
from ..datasets import read_oopsie_annotation_attrs
from ..lerobot_local import local_dataset_tools

log = logging.getLogger(__name__)


_LOCK = threading.Lock()
_ROOT: str | None = None
_EXPORT_LOCK = threading.Lock()
_EXPORT_ROOT: Path | None = None
_MUTATION_LOCK = threading.RLock()

_STORAGE_TASK_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")

_EPISODE_SIDECAR_PATHS = {
    "live_visualization": "live_visualization/episode-{episode_index:06d}",
    "full_rate_proprio": "full_rate_proprio/episode_{episode_index:06d}",
}

DOWNLOAD_FORMATS = {
    "lerobot": "LeRobot",
    "oopsie": "HDF5 (OopsieData)",
}


@dataclass(frozen=True)
class EpisodeVideo:
    """One finalized camera MP4 belonging to a saved episode."""

    key: str                   # LeRobot feature key, e.g. observation.images.static_left
    label: str                 # compact camera label for the Storage UI
    path: str                  # absolute existing MP4 path
    filename: str              # friendly exported download filename
    size_bytes: int


@dataclass(frozen=True)
class EpisodeDownloadFile:
    """One existing file included in an episode download archive."""

    path: str
    archive_path: str
    size_bytes: int


@dataclass(frozen=True)
class EpisodeDownload:
    """A portable archive description for one committed episode."""

    filename: str
    manifest_path: str
    manifest: bytes
    files: tuple[EpisodeDownloadFile, ...]
    size_bytes: int


@dataclass(frozen=True)
class SelectedEpisodeDownload:
    """One format-specific archive containing all selected episodes."""

    format: str
    filename: str
    files: tuple[EpisodeDownloadFile, ...]
    size_bytes: int


@dataclass(frozen=True)
class MoveEpisodesResult:
    """Completed task move, after source and destination datasets are committed."""

    task_name: str
    moved_episodes: int
    destinations: tuple[str, ...]
    removed_sources: tuple[str, ...]


@dataclass(frozen=True)
class EpisodeInfo:
    """One recorded episode within a dataset, including its stable reference."""

    ref: EpisodeRef
    length: int              # frames
    duration_s: float        # length / fps
    tasks: tuple[str, ...]   # language instruction(s)
    data_path: str | None = None
    videos: tuple[EpisodeVideo, ...] = ()
    metadata: dict | None = None   # DFC eval annotation; None for demonstrations
    recorded_at: str | None = None  # ISO timestamp; file-mtime fallback for legacy data

    @property
    def index(self) -> int:
        """Compatibility shorthand for ``ref.episode_index``."""
        return self.ref.episode_index


@dataclass(frozen=True)
class DatasetInfo:
    """A LeRobot dataset on disk under the recording root."""

    repo_id: str             # path relative to the root, e.g. "dfc/pick"
    path: str                # absolute dataset directory
    num_episodes: int
    num_frames: int
    fps: float
    video_keys: tuple[str, ...]
    size_bytes: int
    kind: str = "collection"      # collection | eval | skill
    metadata: dict | None = None
    features: dict | None = None

    def episode_ref(self, episode_index: int) -> EpisodeRef:
        """Return the stable reference for one episode in this dataset."""
        return EpisodeRef.from_dataset(self, episode_index)


def episode_revision(episode: EpisodeInfo) -> tuple:
    """Fingerprint immutable episode payloads for stale-dialog detection."""
    files = []
    if episode.data_path:
        files.append(episode.data_path)
    files.extend(video.path for video in episode.videos)
    payloads = []
    for raw_path in files:
        path = Path(raw_path).absolute()
        try:
            stat = path.stat()
        except OSError:
            payloads.append((str(path), None, None, None))
        else:
            payloads.append(
                (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
            )
    return (
        episode.ref.to_dict()["dataset_path"],
        episode.index,
        episode.length,
        tuple(episode.tasks),
        tuple(payloads),
    )


def episode_oopsie_annotation(
    ds: DatasetInfo,
    episode_index: int,
    annotator: str,
) -> dict | None:
    """Return one user's current Oopsie annotation from fresh sidecar data."""
    metadata = read_dataset_metadata(ds.path)
    episode = (metadata.get("episodes") or {}).get(str(int(episode_index)), {})
    return oopsie_annotation_from_metadata(episode, annotator)


def oopsie_annotation_attrs_from_metadata(
    metadata: Mapping[str, object] | None,
    annotator: str,
) -> dict | None:
    """Read native attrs, with compatibility for the first DFC integration."""
    metadata = metadata or {}
    stored = metadata.get("episode_annotations") or {}
    if not isinstance(stored, Mapping):
        raise ValueError("episode_annotations must be a mapping")
    raw = stored.get(str(annotator))
    if isinstance(raw, Mapping):
        return dict(raw)

    legacy_root = metadata.get("annotations") or {}
    if not isinstance(legacy_root, Mapping):
        raise ValueError("annotations must be a mapping")
    legacy_oopsie = legacy_root.get("oopsie") or {}
    if not isinstance(legacy_oopsie, Mapping):
        raise ValueError("annotations.oopsie must be a mapping")
    legacy = legacy_oopsie.get(str(annotator))
    if not isinstance(legacy, Mapping):
        return None
    return oopsie_annotation_attrs(
        legacy,
        annotated_at=str(
            legacy.get("annotated_at") or legacy.get("timestamp") or ""
        ) or None,
    )


def oopsie_annotation_from_metadata(
    metadata: Mapping[str, object] | None,
    annotator: str,
) -> dict | None:
    """Decode one user's native OopsieData attrs for display in a form."""
    attrs = oopsie_annotation_attrs_from_metadata(metadata, annotator)
    return read_oopsie_annotation_attrs(attrs) if attrs is not None else None


def save_episode_oopsie_annotation(
    ds: DatasetInfo,
    episode: EpisodeInfo,
    annotator: str,
    payload: Mapping[str, object],
    *,
    expected_revision: tuple,
) -> dict:
    """Validate and atomically persist one human annotation.

    The payload files must still be the exact files shown when the dialog
    opened. A deletion/reindex therefore fails visibly instead of attaching a
    human label to a different episode that inherited the same integer index.
    """
    if episode.ref.dataset_path != Path(ds.path).absolute() or (
        episode.ref.repo_id != ds.repo_id
    ):
        raise ValueError("episode does not belong to the requested dataset")
    annotator = str(annotator).strip()
    if not annotator:
        raise ValueError("annotator username must not be empty")
    if episode_revision(episode) != tuple(expected_revision):
        raise RuntimeError(
            "the episode changed after the annotation dialog opened; close and "
            "reselect it before saving"
        )
    annotation_attrs = oopsie_annotation_attrs(payload)
    set_episode_annotation(
        ds.path,
        episode.index,
        annotator=annotator,
        annotation_attrs=annotation_attrs,
        kind=ds.kind,
    )
    return read_oopsie_annotation_attrs(annotation_attrs)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #


def collection_root() -> str:
    """Absolute ``recording.root`` (where datasets live); composed once, cached."""
    global _ROOT
    with _LOCK:
        if _ROOT is None:
            _ROOT = _compose_root()
        return _ROOT


def reset() -> None:
    """Drop the cached root so the next call re-reads config (Reset services)."""
    global _ROOT
    with _LOCK:
        _ROOT = None


def _compose_root() -> str:
    from hydra import compose
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra

    from dual_flexiv_control.configs import register_configs

    from .arms import compose_overrides

    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base=None, config_module="dual_flexiv_control.conf"):
        cfg = compose(config_name="config", overrides=compose_overrides())
    root = str(cfg.recording.root)
    return os.path.abspath(root)


def discover_datasets(root: str | None = None) -> list[DatasetInfo]:
    """Every LeRobot dataset under ``root`` (a folder with ``meta/info.json``).

    Datasets may be namespaced (nested ``<ns>/<name>``); ``repo_id`` is the path
    relative to the root. Ordered by ``repo_id``. Unreadable/corrupt datasets are
    skipped (logged), never raised — one bad folder must not hide the rest.
    """
    root = root or collection_root()
    if not os.path.isdir(root):
        return []
    out: list[DatasetInfo] = []
    for info_path in Path(root).rglob("meta/info.json"):
        ds_dir = info_path.parent.parent
        try:
            relative_parts = ds_dir.relative_to(root).parts
        except ValueError:
            continue
        if any(part.startswith(".") for part in relative_parts):
            continue
        repo_id = os.path.relpath(ds_dir, root).replace(os.sep, "/")
        try:
            out.append(_read_dataset(repo_id, str(ds_dir), info_path))
        except Exception:  # noqa: BLE001 - a broken dataset must not hide the others
            log.exception("skipping unreadable dataset at %s", ds_dir)
    out.sort(key=lambda d: d.repo_id)
    return out


def _read_dataset(repo_id: str, ds_dir: str, info_path: Path) -> DatasetInfo:
    info = json.loads(info_path.read_text())
    dfc_metadata = read_dataset_metadata(ds_dir)
    # LeRobot v2 wrote ``video_keys`` at the top level; v3 derives the same list
    # from features whose dtype is ``video``. Accept both so old and newly
    # recorded datasets expose identical downloads.
    video_keys = list(info.get("video_keys", []) or [])
    if not video_keys:
        video_keys = [
            key
            for key, feature in (info.get("features", {}) or {}).items()
            if isinstance(feature, dict) and feature.get("dtype") == "video"
        ]
    return DatasetInfo(
        repo_id=repo_id,
        path=ds_dir,
        num_episodes=int(info.get("total_episodes", 0)),
        num_frames=int(info.get("total_frames", 0)),
        fps=float(info.get("fps", 0) or 0),
        video_keys=tuple(video_keys),
        size_bytes=_dir_size(ds_dir),
        kind=str(dfc_metadata.get("kind", "collection")),
        metadata=dfc_metadata or None,
        features=dict(info.get("features", {}) or {}),
    )


def list_episodes(ds: DatasetInfo) -> list[EpisodeInfo]:
    """Per-episode index / frame count / duration / task, oldest → newest.

    Purely local (never contacts the Hub). Storage deliberately reads the
    LeRobot metadata files directly instead of constructing
    ``LeRobotDatasetMetadata``: Hugging Face expands and repeatedly validates
    every per-feature statistics column before LeRobot drops those columns. A
    dataset with hundreds of DFC visualization features can therefore take
    seconds to list even though this table needs only a handful of scalar
    fields. Projecting those fields at the Parquet layer keeps the operation
    proportional to the number of episodes rather than the width of the
    training schema.

    An empty/partial dataset (no committed episodes — e.g. a crashed run)
    returns ``[]``. A genuinely unreadable dataset raises :class:`ValueError`
    with the underlying local cause (the caller offers to delete it).
    """
    if ds.num_episodes <= 0:
        return []  # nothing committed yet; skip the metadata load entirely
    try:
        info = json.loads(
            (Path(ds.path) / "meta" / "info.json").read_text(encoding="utf-8")
        )
        fps = float(info.get("fps", ds.fps) or 1.0)
        rows = _episode_metadata_rows(ds)
    except Exception as exc:  # noqa: BLE001 - surface a clean local error
        raise ValueError(
            f"dataset metadata is unreadable (likely an incomplete/corrupt "
            f"recording): {type(exc).__name__}: {exc}"
        ) from exc

    episodes = []
    for row in rows:
        index = int(row["episode_index"])
        length = int(
            row.get("length")
            or int(row.get("dataset_to_index", 0))
            - int(row.get("dataset_from_index", 0))
        )
        raw_tasks = row.get("tasks") or []
        tasks = [raw_tasks] if isinstance(raw_tasks, str) else raw_tasks
        data_path = _episode_data_path(ds, info, row)
        videos = _episode_videos(ds, info, row)
        episode_metadata = (ds.metadata or {}).get("episodes", {}).get(str(index))
        episodes.append(
            EpisodeInfo(
                ref=ds.episode_ref(index),
                length=length,
                duration_s=length / fps,
                tasks=tuple(str(t) for t in tasks),
                data_path=data_path,
                videos=videos,
                metadata=episode_metadata,
                recorded_at=_episode_recorded_at(
                    episode_metadata, data_path, videos
                ),
            )
        )
    episodes.sort(key=lambda e: e.index)
    return episodes


def _episode_metadata_rows(ds: DatasetInfo) -> list[dict]:
    """Read only the episode columns used by Storage from LeRobot v2/v3 metadata."""
    meta_root = Path(ds.path) / "meta"
    parquet_paths = sorted((meta_root / "episodes").glob("chunk-*/*.parquet"))
    if parquet_paths:
        # Import lazily so non-Storage dashboard views do not pay PyArrow's
        # import cost. Unlike datasets.Dataset.from_parquet, this projection is
        # pushed into the Parquet reader before its wide stats schema is built.
        import pyarrow.dataset as pa_dataset

        wanted = {
            "episode_index",
            "tasks",
            "length",
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        }
        for key in ds.video_keys:
            prefix = f"videos/{key}/"
            wanted.update(
                {
                    prefix + "chunk_index",
                    prefix + "file_index",
                }
            )
        episode_dataset = pa_dataset.dataset(
            [str(path) for path in parquet_paths],
            format="parquet",
        )
        columns = sorted(wanted & set(episode_dataset.schema.names))
        if "episode_index" not in columns:
            raise ValueError(
                f"episode metadata has no episode_index: {parquet_paths[0]}"
            )
        return episode_dataset.to_table(columns=columns).to_pylist()

    # LeRobot v2 stores one JSON object per episode. Retaining this small
    # fallback keeps old recordings visible without importing LeRobot/HF.
    jsonl_path = meta_root / "episodes.jsonl"
    if jsonl_path.is_file():
        return [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    json_path = meta_root / "episodes.json"
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [dict(row) for row in payload]
        if isinstance(payload, dict):
            source = payload.get("episodes", payload)
            if isinstance(source, dict):
                return [dict(row) for row in source.values()]
    raise FileNotFoundError(f"no episode metadata below {meta_root}")


def _episode_template_path(
    ds: DatasetInfo,
    info: dict,
    row: dict,
    template_key: str,
    *,
    prefix: str,
    video_key: str | None = None,
) -> Path:
    """Expand one LeRobot v2/v3 data or video path from a projected row."""
    episode_index = int(row["episode_index"])
    chunks_size = max(1, int(info.get("chunks_size", 1000) or 1000))
    chunk_index = int(row.get(prefix + "chunk_index", episode_index // chunks_size))
    file_index = int(row.get(prefix + "file_index", episode_index))
    template = str(info.get(template_key) or "").strip()
    if not template:
        raise ValueError(f"meta/info.json has no {template_key}")
    relative = template.format(
        chunk_index=chunk_index,
        file_index=file_index,
        episode_chunk=chunk_index,
        episode_index=episode_index,
        video_key=video_key or "",
    )
    path = Path(relative)
    return path if path.is_absolute() else Path(ds.path) / path


def _episode_data_path(ds: DatasetInfo, info: dict, row: dict) -> str | None:
    """Resolve the finalized Parquet data file for one committed episode."""
    episode_index = int(row["episode_index"])
    try:
        path = _episode_template_path(ds, info, row, "data_path", prefix="data/")
        path = path.resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"not a regular file: {path}")
    except Exception as exc:  # noqa: BLE001 - keep other episodes discoverable
        log.warning(
            "saved data unavailable for %s episode %d: %s",
            ds.repo_id,
            episode_index,
            exc,
        )
        return None
    if path.suffix.lower() != ".parquet":
        log.warning("saved episode data is not Parquet; skipping download: %s", path)
        return None
    return str(path)


def _episode_videos(ds: DatasetInfo, info: dict, row: dict) -> tuple[EpisodeVideo, ...]:
    """Resolve every finalized MP4 from local LeRobot path templates."""
    episode_index = int(row["episode_index"])
    videos = []
    for key in ds.video_keys:
        try:
            path = _episode_template_path(
                ds,
                info,
                row,
                "video_path",
                prefix=f"videos/{key}/",
                video_key=key,
            )
            path = path.resolve(strict=True)
            size_bytes = path.stat().st_size
        except Exception as exc:  # noqa: BLE001 - one missing video must not hide the episode
            log.warning(
                "saved video unavailable for %s episode %d (%s): %s",
                ds.repo_id,
                episode_index,
                key,
                exc,
            )
            continue
        if path.suffix.lower() != ".mp4":
            log.warning("saved video is not MP4; skipping download: %s", path)
            continue
        label = key.removeprefix("observation.images.")
        videos.append(
            EpisodeVideo(
                key=key,
                label=label,
                path=str(path),
                filename=_video_filename(ds.repo_id, episode_index, label),
                size_bytes=size_bytes,
            )
        )
    return tuple(videos)


def _episode_recorded_at(
    metadata: dict | None,
    data_path: str | None,
    videos: tuple[EpisodeVideo, ...],
) -> str | None:
    """Return a persisted timestamp, or infer one for legacy recordings.

    New DFC recordings store ``recorded_at`` per episode. Older demonstration
    datasets predate that sidecar field, so their episode-scoped Parquet/video
    modification time is the best available collection-date signal.
    """
    recorded_at = (metadata or {}).get("recorded_at")
    if recorded_at:
        return str(recorded_at)
    paths = ([data_path] if data_path else []) + [video.path for video in videos]
    for path in paths:
        try:
            modified = Path(path).stat().st_mtime
        except OSError:
            continue
        return datetime.fromtimestamp(modified, timezone.utc).isoformat()
    return None


def episode_collected_date(episode: EpisodeInfo) -> str:
    """Format an episode's local collection date and time for Storage."""
    if not episode.recorded_at:
        return "time unavailable"
    value = episode.recorded_at.strip()
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value[:16] if len(value) >= 16 else "time unavailable"
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone()
    return stamp.strftime("%Y-%m-%d %H:%M")


def episode_download(ds: DatasetInfo, episode: EpisodeInfo) -> EpisodeDownload:
    """Describe a self-contained raw-data archive for one committed episode.

    The archive is intentionally episode-scoped instead of pretending to be a
    re-indexed LeRobot dataset. It contains the episode's Parquet rows unchanged,
    every finalized camera MP4, and a manifest carrying the feature schema, task,
    original episode index, and DFC evaluation annotation.
    """
    if episode.data_path is None:
        raise ValueError(
            f"episode {episode.index} has no finalized Parquet data file"
        )

    stem = _episode_filename_stem(ds.repo_id, episode.index)
    data_path = Path(episode.data_path).resolve(strict=True)
    files = [
        EpisodeDownloadFile(
            path=str(data_path),
            archive_path=f"{stem}/data/episode.parquet",
            size_bytes=data_path.stat().st_size,
        )
    ]
    video_manifest = {}
    for video in episode.videos:
        archive_path = f"{stem}/videos/{_portable_component(video.key)}.mp4"
        video_manifest[video.key] = archive_path.removeprefix(f"{stem}/")
        files.append(
            EpisodeDownloadFile(
                path=video.path,
                archive_path=archive_path,
                size_bytes=video.size_bytes,
            )
        )

    manifest_value = {
        "archive_format": "dual-flexiv-control-episode",
        "archive_version": 1,
        "dataset": {
            "repo_id": ds.repo_id,
            "kind": ds.kind,
            "fps": ds.fps,
            "features": ds.features or {},
        },
        "episode": {
            "index": episode.index,
            "length": episode.length,
            "duration_s": episode.duration_s,
            "tasks": list(episode.tasks),
            "metadata": episode.metadata,
        },
        "files": {
            "data": "data/episode.parquet",
            "videos": video_manifest,
        },
    }
    manifest = (json.dumps(manifest_value, indent=2, sort_keys=True) + "\n").encode()
    files_tuple = tuple(files)
    return EpisodeDownload(
        filename=f"{stem}.tar.gz",
        manifest_path=f"{stem}/manifest.json",
        manifest=manifest,
        files=files_tuple,
        size_bytes=len(manifest) + sum(item.size_bytes for item in files_tuple),
    )


def selected_episode_download(
    ds: DatasetInfo,
    episodes: list[EpisodeInfo] | tuple[EpisodeInfo, ...],
    format: str,
    *,
    cluster_username: str = "",
) -> SelectedEpisodeDownload:
    """Build a format-specific archive tree for selected committed episodes.

    LeRobot output is a self-contained, reindexed dataset. OopsieData output is
    written and validated by the official toolkit; its contributor ``lab_id`` is
    read from the user's Oopsie config, while ``operator_name`` is the dashboard's
    cluster-auth username. Conversion artifacts live in a process-owned temporary
    workspace until the dashboard download server shuts down.
    """
    format = str(format)
    if format not in DOWNLOAD_FORMATS:
        raise ValueError(
            f"unknown download format {format!r}; choose from {sorted(DOWNLOAD_FORMATS)}"
        )
    episodes = tuple(episodes)
    if not episodes:
        raise ValueError("no episodes selected")
    refs = tuple(episode.ref for episode in episodes)
    if any(
        ref.dataset_path != Path(ds.path).absolute() or ref.repo_id != ds.repo_id
        for ref in refs
    ):
        raise ValueError("selected episodes do not belong to the requested dataset")
    if len({ref.episode_index for ref in refs}) != len(refs):
        raise ValueError("selected episodes contain duplicate indices")

    session = Path(tempfile.mkdtemp(prefix="export-", dir=_export_root()))
    root_name = f"{_portable_component(ds.repo_id)}-{format}"
    destination = session / root_name
    try:
        if format == "lerobot":
            export_lerobot_subset(refs, destination)
        else:
            identity = OopsieIdentity.from_contributor_config(cluster_username)
            convert_episodes(
                refs,
                reader=LeRobotEpisodeReader(decode_videos=False),
                transforms=[DfcGripperPositionTransform()],
                sink=OopsieSink(destination, identity=identity),
            )
        files = tuple(
            EpisodeDownloadFile(
                path=str(path),
                archive_path=(Path(root_name) / path.relative_to(destination)).as_posix(),
                size_bytes=path.stat().st_size,
            )
            for path in sorted(destination.rglob("*"))
            if path.is_file()
        )
        if not files:
            raise RuntimeError(f"{DOWNLOAD_FORMATS[format]} export produced no files")
    except BaseException:
        shutil.rmtree(session, ignore_errors=True)
        raise
    count = len(episodes)
    filename = (
        f"{_portable_component(ds.repo_id)}-{count}-episode"
        f"{'s' if count != 1 else ''}-{format}.tar.gz"
    )
    return SelectedEpisodeDownload(
        format=format,
        filename=filename,
        files=files,
        size_bytes=sum(item.size_bytes for item in files),
    )


def _export_root() -> Path:
    """Process-owned workspace whose files remain valid for streamed downloads."""
    global _EXPORT_ROOT
    with _EXPORT_LOCK:
        if _EXPORT_ROOT is None:
            _EXPORT_ROOT = Path(tempfile.mkdtemp(prefix="dfc-downloads-"))
            atexit.register(shutil.rmtree, _EXPORT_ROOT, ignore_errors=True)
        return _EXPORT_ROOT


def _episode_filename_stem(repo_id: str, episode_index: int) -> str:
    """Portable archive/directory stem identifying one dataset episode."""
    clean_repo = _portable_component(repo_id)
    return f"{clean_repo}-episode-{episode_index:04d}"


def _portable_component(value: str) -> str:
    """Convert an identifier to one safe, readable archive path component."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-") or "item"


def _video_filename(repo_id: str, episode_index: int, label: str) -> str:
    """Stable, portable exported filename identifying dataset/episode/camera."""
    clean_repo = _portable_component(repo_id)
    clean_label = _portable_component(label)
    return f"{clean_repo}-episode-{episode_index:04d}-{clean_label}.mp4"


def delete_dataset(ds: DatasetInfo) -> None:
    """Remove an entire dataset folder — works even when it's corrupt/unreadable."""
    with _MUTATION_LOCK, DatasetLock(ds.path):
        shutil.rmtree(ds.path, ignore_errors=True)
    log.info("removed dataset %s at %s", ds.repo_id, ds.path)


# --------------------------------------------------------------------------- #
# Deletion
# --------------------------------------------------------------------------- #


def delete_episodes(ds: DatasetInfo, indices) -> str:
    """Delete ``indices`` under the dataset's recording lease; see below.

    Raises ``RuntimeError`` when the dataset is being recorded into.
    """
    with _MUTATION_LOCK, DatasetLock(ds.path):
        return _delete_episodes_unlocked(ds, indices)


def _delete_episodes_unlocked(ds: DatasetInfo, indices) -> str:
    """Delete ``indices`` from the dataset in place. Returns a short status string.

    Deleting every episode removes the dataset folder ("dataset-removed"); a
    partial delete rebuilds a re-indexed dataset in a sibling temp dir and swaps
    it in atomically ("reindexed"). Raises ``ValueError`` on an empty/invalid set.
    """
    indices = sorted({int(i) for i in indices})
    if not indices:
        raise ValueError("no episodes selected")
    total = ds.num_episodes
    invalid = [i for i in indices if i < 0 or i >= total]
    if invalid:
        raise ValueError(f"invalid episode indices: {invalid}")

    if len(indices) >= total:  # deleting all -> just remove the folder
        shutil.rmtree(ds.path, ignore_errors=True)
        log.info("removed dataset %s (all %d episodes)", ds.repo_id, total)
        return "dataset-removed"

    tmp = ds.path + ".__editing__"
    backup = ds.path + ".__old__"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)
    try:
        dfc_metadata = read_dataset_metadata(ds.path)
        with local_dataset_tools() as (open_dataset, dataset_tools):
            source = open_dataset(ds.repo_id, root=ds.path)
            dataset_tools.delete_episodes(
                source, indices, output_dir=tmp, repo_id=ds.repo_id
            )
        if dfc_metadata:
            kept = [i for i in range(total) if i not in set(indices)]
            rebuilt_metadata = remap_episode_metadata(dfc_metadata, kept)
            _copy_episode_sidecars(
                ds.path,
                tmp,
                dfc_metadata,
                rebuilt_metadata,
                [(old_index, new_index) for new_index, old_index in enumerate(kept)],
            )
            write_dataset_metadata(tmp, rebuilt_metadata)
        # Swap in the rebuilt dataset: move the old aside, promote the temp, then
        # drop the old. Rename within one directory is atomic on POSIX.
        os.replace(ds.path, backup)
        os.replace(tmp, ds.path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)
    log.info("deleted %d episode(s) from %s; reindexed", len(indices), ds.repo_id)
    return "reindexed"


def validate_storage_task_name(task_name: str) -> str:
    """Validate one new Storage task name without silently changing it."""
    task_name = str(task_name).strip()
    if not task_name:
        raise ValueError("task name must not be empty")
    if not _STORAGE_TASK_NAME.fullmatch(task_name):
        raise ValueError(
            "task name must start with a letter or number and contain only letters, "
            "numbers, underscores, or hyphens (80 characters maximum)"
        )
    return task_name


def storage_task_destinations(
    datasets: list[DatasetInfo] | tuple[DatasetInfo, ...],
    task_name: str,
) -> dict[str, str]:
    """Return the canonical destination repo for each selected rollout kind."""
    task_name = validate_storage_task_name(task_name)
    datasets = tuple(datasets)
    if not datasets:
        raise ValueError("no source datasets selected")
    namespaces = {
        dataset.repo_id.rsplit("/", 1)[0]
        if "/" in dataset.repo_id
        else ""
        for dataset in datasets
    }
    if len(namespaces) != 1:
        raise ValueError(
            "selected datasets span multiple namespaces; move one namespace at a time"
        )
    namespace = namespaces.pop()

    def repo(leaf: str) -> str:
        return f"{namespace}/{leaf}" if namespace else leaf

    suffix = {
        "collection": task_name,
        "eval": f"{task_name}_eval",
        "skill": f"{task_name}_skill_moved",
    }
    unknown = sorted({dataset.kind for dataset in datasets} - set(suffix))
    if unknown:
        raise ValueError(f"unsupported rollout kinds: {unknown}")
    return {kind: repo(suffix[kind]) for kind in sorted({ds.kind for ds in datasets})}


def _retarget_task_metadata(
    value: dict,
    *,
    task_name: str,
    collection_repo_id: str,
) -> dict:
    """Copy one metadata object and point its task identity at the new group."""
    out = copy.deepcopy(dict(value))
    task = out.get("task") or {}
    if not isinstance(task, dict):
        task = {}
    task = dict(task)
    task["name"] = task_name
    task["collection_repo_id"] = collection_repo_id
    out["task"] = task
    return out


def _moved_dataset_metadata(
    moves: list[dict],
    *,
    kind: str,
    task_name: str,
    collection_repo_id: str,
    existing: DatasetInfo | None = None,
) -> dict:
    """Merge source sidecars in the same order as LeRobot merges their subsets."""
    base = copy.deepcopy(
        (existing.metadata if existing is not None else moves[0]["metadata"]) or {}
    )
    base["schema_version"] = int(base.get("schema_version", 1))
    base["kind"] = kind
    dataset_metadata = base.get("dataset") or {}
    if not isinstance(dataset_metadata, dict):
        dataset_metadata = {}
    base["dataset"] = _retarget_task_metadata(
        dataset_metadata,
        task_name=task_name,
        collection_repo_id=collection_repo_id,
    )
    moved_episodes = copy.deepcopy(base.get("episodes") or {}) if existing else {}
    if not isinstance(moved_episodes, dict):
        raise ValueError(
            "DFC metadata for the existing destination has invalid episodes"
        )
    next_index = existing.num_episodes if existing is not None else 0
    for move in moves:
        old_episodes = (move["metadata"] or {}).get("episodes") or {}
        if not isinstance(old_episodes, dict):
            raise ValueError(
                f"DFC metadata for {move['dataset'].repo_id!r} has invalid episodes"
            )
        for old_index in move["indices"]:
            old_value = old_episodes.get(str(old_index))
            if isinstance(old_value, dict):
                moved_episodes[str(next_index)] = _retarget_task_metadata(
                    old_value,
                    task_name=task_name,
                    collection_repo_id=collection_repo_id,
                )
            next_index += 1
    base["episodes"] = moved_episodes
    return base


def _copy_or_link_file(source: str, destination: str) -> str:
    """Hard-link an immutable sidecar file when possible, otherwise copy it."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def _copy_episode_sidecars(
    source_root: str | os.PathLike[str],
    destination_root: str | os.PathLike[str],
    source_metadata: Mapping,
    destination_metadata: dict,
    episode_mapping: list[tuple[int, int]],
    *,
    already_copied: bool = False,
) -> None:
    """Copy DFC-owned per-episode payloads and rewrite their relative paths."""
    source_root = Path(source_root).resolve()
    destination_root = Path(destination_root)
    source_episodes = source_metadata.get("episodes") or {}
    destination_episodes = destination_metadata.setdefault("episodes", {})
    if not isinstance(source_episodes, Mapping) or not isinstance(
        destination_episodes, dict
    ):
        raise ValueError("DFC metadata has invalid episodes")

    for old_index, new_index in episode_mapping:
        source_episode = source_episodes.get(str(old_index))
        destination_episode = destination_episodes.get(str(new_index))
        if not isinstance(source_episode, Mapping) or not isinstance(
            destination_episode, dict
        ):
            continue
        for key, path_template in _EPISODE_SIDECAR_PATHS.items():
            sidecar = source_episode.get(key)
            if not isinstance(sidecar, Mapping) or not sidecar.get("path"):
                continue
            relative_source = Path(str(sidecar["path"]))
            if relative_source.is_absolute():
                raise ValueError(f"{key} path must be relative: {relative_source}")
            source_path = (source_root / relative_source).resolve()
            try:
                source_path.relative_to(source_root)
            except ValueError as exc:
                raise ValueError(
                    f"{key} path escapes its dataset: {relative_source}"
                ) from exc
            if not source_path.is_dir():
                # Old versions of Storage could leave stale references after a move.
                # Do not propagate those broken references into the rebuilt dataset.
                destination_episode.pop(key, None)
                log.warning("dropping missing %s sidecar at %s", key, source_path)
                continue
            if already_copied:
                # A complete tree was staged without reindexing. Keep the
                # original relative path after checking it, even for old layouts.
                continue
            relative_destination = Path(
                path_template.format(episode_index=new_index)
            )
            destination_path = destination_root / relative_destination
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                source_path,
                destination_path,
                copy_function=_copy_or_link_file,
            )
            copied_sidecar = copy.deepcopy(dict(sidecar))
            copied_sidecar["path"] = relative_destination.as_posix()
            destination_episode[key] = copied_sidecar


def _move_metadata(dataset: DatasetInfo) -> dict:
    """Refresh annotations under the move lease before staging a replacement."""
    if not (Path(dataset.path) / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"dataset no longer available: {dataset.repo_id}")
    metadata = read_dataset_metadata(dataset.path)
    if str(metadata.get("kind", dataset.kind)) != dataset.kind:
        raise RuntimeError(f"dataset {dataset.repo_id!r} changed kind while Storage was open")
    return metadata


def _existing_destination_identity(
    destinations: Mapping[str, DatasetInfo],
) -> tuple[str, str]:
    """Return the shared task name and collection repo for existing targets."""
    identities = []
    for kind, dataset in destinations.items():
        metadata = dataset.metadata or {}
        dataset_metadata = metadata.get("dataset") or {}
        task = dataset_metadata.get("task") or {}
        if not isinstance(task, Mapping):
            task = {}
        leaf = dataset.repo_id.rsplit("/", 1)[-1]
        inferred_name = leaf
        if kind == "eval" and leaf.endswith("_eval"):
            inferred_name = leaf[:-5]
        elif kind == "skill" and "_skill_" in leaf:
            inferred_name = leaf.split("_skill_", 1)[0]
        task_name = str(task.get("name") or inferred_name)
        collection_repo_id = str(task.get("collection_repo_id") or "")
        if not collection_repo_id:
            namespace = (
                dataset.repo_id.rsplit("/", 1)[0]
                if "/" in dataset.repo_id
                else ""
            )
            collection_repo_id = (
                f"{namespace}/{task_name}" if namespace else task_name
            )
        identities.append((task_name, collection_repo_id))
    if len(set(identities)) != 1:
        raise ValueError("existing destinations must belong to the same Storage task")
    return identities[0]


def move_episodes_to_task(
    root: str | os.PathLike[str],
    selections: list[tuple[DatasetInfo, list[int] | tuple[int, ...]]]
    | tuple[tuple[DatasetInfo, list[int] | tuple[int, ...]], ...],
    task_name: str | None = None,
    *,
    existing_destinations: Mapping[str, DatasetInfo] | None = None,
) -> MoveEpisodesResult:
    """Move selected episodes into a new task or append to existing datasets.

    Every destination and every partially retained source is built and validated
    before any live dataset path changes. The commit uses same-filesystem renames,
    retains source backups until all destinations are promoted, and rolls back on
    promotion failure. Pass exactly one of ``task_name`` or
    ``existing_destinations`` (one destination per selected rollout kind).
    """
    if (task_name is None) == (existing_destinations is None):
        raise ValueError(
            "provide either a new task name or existing destinations, but not both"
        )
    if task_name is not None:
        task_name = validate_storage_task_name(task_name)
    root_path = Path(os.path.abspath(os.fspath(root)))
    if not root_path.is_dir():
        raise FileNotFoundError(f"recording root does not exist: {root_path}")
    selections = tuple(selections)
    if not selections:
        raise ValueError("no episodes selected")

    moves: list[dict] = []
    seen_repos = set()
    for dataset, raw_indices in selections:
        if not isinstance(dataset, DatasetInfo):
            raise TypeError("each move source must be a DatasetInfo")
        if dataset.repo_id in seen_repos:
            raise ValueError(f"duplicate move source {dataset.repo_id!r}")
        seen_repos.add(dataset.repo_id)
        expected_path = root_path.joinpath(*dataset.repo_id.split("/"))
        if Path(os.path.abspath(dataset.path)) != expected_path:
            raise ValueError(
                f"dataset {dataset.repo_id!r} is not inside recording root {root_path}"
            )
        indices = sorted({int(index) for index in raw_indices})
        if not indices:
            raise ValueError(f"no episodes selected from {dataset.repo_id!r}")
        invalid = [
            index for index in indices if index < 0 or index >= dataset.num_episodes
        ]
        if invalid:
            raise ValueError(
                f"invalid episode indices for {dataset.repo_id!r}: {invalid}"
            )
        moves.append(
            {
                "dataset": dataset,
                "indices": indices,
                "kind": dataset.kind,
            }
        )
    moves.sort(key=lambda move: move["dataset"].repo_id)

    selected_kinds = {move["kind"] for move in moves}
    existing_by_kind: dict[str, DatasetInfo] = {}
    if existing_destinations is None:
        assert task_name is not None
        destinations = storage_task_destinations(
            [move["dataset"] for move in moves], task_name
        )
        collection_repo_id = next(
            (repo for kind, repo in destinations.items() if kind == "collection"),
            None,
        )
        if collection_repo_id is None:
            sample_repo = next(iter(destinations.values()))
            namespace = sample_repo.rsplit("/", 1)[0] if "/" in sample_repo else ""
            collection_repo_id = f"{namespace}/{task_name}" if namespace else task_name
    else:
        existing_by_kind = dict(existing_destinations)
        if set(existing_by_kind) != selected_kinds:
            raise ValueError(
                "existing destinations must contain exactly one dataset for each "
                f"selected rollout kind: {sorted(selected_kinds)}"
            )
        for kind, dataset in existing_by_kind.items():
            if not isinstance(dataset, DatasetInfo):
                raise TypeError("each existing destination must be a DatasetInfo")
            if dataset.kind != kind:
                raise ValueError(
                    f"destination {dataset.repo_id!r} is {dataset.kind!r}, not {kind!r}"
                )
            expected_path = root_path.joinpath(*dataset.repo_id.split("/"))
            if Path(os.path.abspath(dataset.path)) != expected_path:
                raise ValueError(
                    f"destination {dataset.repo_id!r} is not inside recording root "
                    f"{root_path}"
                )
            if not expected_path.is_dir():
                raise FileNotFoundError(
                    f"existing destination no longer exists: {dataset.repo_id}"
                )
        destinations = {
            kind: dataset.repo_id for kind, dataset in sorted(existing_by_kind.items())
        }
    source_repos = {move["dataset"].repo_id for move in moves}
    collisions = sorted(source_repos & set(destinations.values()))
    if collisions:
        raise ValueError(
            f"a destination is also a selected source dataset: {collisions}"
        )
    destination_paths = {
        kind: root_path.joinpath(*repo_id.split("/"))
        for kind, repo_id in destinations.items()
    }
    with _MUTATION_LOCK, contextlib.ExitStack() as leases:
        # Refuse while any source or destination is being recorded into.
        for path in sorted({Path(move["dataset"].path) for move in moves}
                           | set(destination_paths.values())):
            leases.enter_context(DatasetLock(path))
        # Another move may have committed while this request was queued.
        # Opening a missing path in LeRobot would recreate an empty directory.
        for kind, repo_id in destinations.items():
            if kind not in existing_by_kind and destination_paths[kind].exists():
                raise FileExistsError(f"new task destination already exists: {repo_id}")
        for move in moves:
            move["metadata"] = _move_metadata(move["dataset"])
        if existing_by_kind:
            existing_by_kind = {
                kind: replace(dataset, metadata=_move_metadata(dataset))
                for kind, dataset in existing_by_kind.items()
            }
            task_name, collection_repo_id = _existing_destination_identity(existing_by_kind)
        stage = Path(tempfile.mkdtemp(prefix=".dfc-move-", dir=root_path))
        source_states: list[dict] = []
        destination_states: list[dict] = []
        try:
            with local_dataset_tools() as (open_dataset, dataset_tools):
                loaded_sources = {}
                for kind, destination_repo in destinations.items():
                    kind_moves = [move for move in moves if move["kind"] == kind]
                    existing_destination = existing_by_kind.get(kind)
                    destination_build = stage.joinpath(
                        "destinations", *destination_repo.split("/")
                    )
                    destination_build.parent.mkdir(parents=True, exist_ok=True)
                    single_source = existing_destination is None and len(kind_moves) == 1
                    whole_copy = single_source and (
                        len(kind_moves[0]["indices"]) == kind_moves[0]["dataset"].num_episodes
                    )
                    subset_datasets = []
                    if existing_destination is not None:
                        current_destination = open_dataset(
                            destination_repo,
                            root=existing_destination.path,
                        )
                        if (
                            int(current_destination.meta.total_episodes)
                            != existing_destination.num_episodes
                        ):
                            raise RuntimeError(
                                f"destination {destination_repo!r} changed while "
                                "Storage was open"
                            )
                        subset_datasets.append(current_destination)
                    for move in kind_moves:
                        dataset = move["dataset"]
                        if whole_copy:
                            # No indices or video offsets change. Preserve the original
                            # shards and stats. The DFC sidecar is replaced atomically.
                            shutil.copytree(
                                dataset.path, destination_build, copy_function=_copy_or_link_file
                            )
                            continue
                        source = open_dataset(dataset.repo_id, root=dataset.path)
                        total = int(source.meta.total_episodes)
                        if total != dataset.num_episodes:
                            raise RuntimeError(
                                f"dataset {dataset.repo_id!r} changed while Storage was open"
                            )
                        if len(move["indices"]) == total:
                            subset_datasets.append(source)
                            continue
                        subset_path = stage / "subsets" / f"{len(loaded_sources):04d}"
                        loaded_sources[dataset.repo_id] = source
                        selected = set(move["indices"])
                        # delete_episodes already writes a complete, reindexed
                        # dataset. Only stage it separately for an actual merge.
                        subset = dataset_tools.delete_episodes(
                            source,
                            [index for index in range(total) if index not in selected],
                            output_dir=destination_build if single_source else subset_path,
                            repo_id=destination_repo if single_source else dataset.repo_id,
                        )
                        subset_datasets.append(subset)
                    if not single_source:
                        dataset_tools.merge_datasets(
                            subset_datasets,
                            destination_repo,
                            output_dir=destination_build,
                        )
                    existing_count = (
                        existing_destination.num_episodes
                        if existing_destination is not None
                        else 0
                    )
                    expected_episodes = existing_count + sum(
                        len(move["indices"]) for move in kind_moves
                    )
                    expected_frames = (
                        kind_moves[0]["dataset"].num_frames if whole_copy
                        else sum(int(subset.meta.total_frames) for subset in subset_datasets)
                    )
                    destination_metadata = _moved_dataset_metadata(
                        kind_moves,
                        kind=kind,
                        task_name=task_name,
                        collection_repo_id=collection_repo_id,
                        existing=existing_destination,
                    )
                    if (
                        existing_destination is not None
                        and existing_destination.metadata
                    ):
                        _copy_episode_sidecars(
                            existing_destination.path,
                            destination_build,
                            existing_destination.metadata,
                            destination_metadata,
                            [
                                (episode_index, episode_index)
                                for episode_index in range(existing_count)
                            ],
                        )
                    next_index = existing_count
                    for move in kind_moves:
                        _copy_episode_sidecars(
                            move["dataset"].path,
                            destination_build,
                            move["metadata"],
                            destination_metadata,
                            [
                                (old_index, next_index + offset)
                                for offset, old_index in enumerate(move["indices"])
                            ],
                            already_copied=whole_copy,
                        )
                        next_index += len(move["indices"])
                    write_dataset_metadata(destination_build, destination_metadata)
                    move_check = open_dataset(
                        destination_repo,
                        root=destination_build,
                    )
                    if (
                        int(move_check.meta.total_episodes) != expected_episodes
                        or int(move_check.meta.total_frames) != expected_frames
                    ):
                        raise RuntimeError(
                            f"could not validate destination {destination_repo!r}"
                        )

                for move in moves:
                    dataset = move["dataset"]
                    total = dataset.num_episodes
                    if len(move["indices"]) >= total:
                        move["remainder_path"] = None
                        continue
                    remainder = stage.joinpath(
                        "remainders", *dataset.repo_id.split("/")
                    )
                    remainder.parent.mkdir(parents=True, exist_ok=True)
                    dataset_tools.delete_episodes(
                        loaded_sources[dataset.repo_id],
                        move["indices"],
                        output_dir=remainder,
                        repo_id=dataset.repo_id,
                    )
                    removed = set(move["indices"])
                    kept = [index for index in range(total) if index not in removed]
                    if move["metadata"]:
                        remainder_metadata = remap_episode_metadata(
                            move["metadata"], kept
                        )
                        _copy_episode_sidecars(
                            dataset.path,
                            remainder,
                            move["metadata"],
                            remainder_metadata,
                            [
                                (old_index, new_index)
                                for new_index, old_index in enumerate(kept)
                            ],
                        )
                        write_dataset_metadata(remainder, remainder_metadata)
                    remainder_check = open_dataset(
                        dataset.repo_id,
                        root=remainder,
                    )
                    if int(remainder_check.meta.total_episodes) != len(kept):
                        raise RuntimeError(
                            f"could not validate remainder for {dataset.repo_id!r}"
                        )
                    move["remainder_path"] = remainder
                loaded_sources.clear()

            # Commit sources first, but retain each original under the hidden staging
            # tree until every new destination has been promoted successfully.
            for move in moves:
                dataset = move["dataset"]
                source_path = Path(dataset.path)
                backup = stage.joinpath("backups", *dataset.repo_id.split("/"))
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source_path, backup)
                state = {"source": source_path, "backup": backup, "replacement": False}
                source_states.append(state)
                remainder = move["remainder_path"]
                if remainder is not None:
                    source_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(remainder, source_path)
                    state["replacement"] = True

            for kind, destination_repo in destinations.items():
                destination_path = destination_paths[kind]
                existing_destination = existing_by_kind.get(kind)
                if existing_destination is None and destination_path.exists():
                    raise FileExistsError(
                        f"new task destination appeared during move: {destination_repo}"
                    )
                destination_state = {
                    "target": destination_path,
                    "backup": None,
                    "promoted": False,
                }
                destination_states.append(destination_state)
                if existing_destination is not None:
                    if not destination_path.exists():
                        raise FileNotFoundError(
                            f"existing destination disappeared during move: "
                            f"{destination_repo}"
                        )
                    backup = stage.joinpath(
                        "destination-backups", *destination_repo.split("/")
                    )
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(destination_path, backup)
                    destination_state["backup"] = backup
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                destination_build = stage.joinpath(
                    "destinations", *destination_repo.split("/")
                )
                os.replace(destination_build, destination_path)
                destination_state["promoted"] = True
        except BaseException:
            for ordinal, state in enumerate(reversed(destination_states)):
                target = state["target"]
                if state["promoted"] and target.exists():
                    rollback_target = stage / "rollback-targets" / f"{ordinal:04d}"
                    rollback_target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, rollback_target)
                backup = state["backup"]
                if backup is not None and backup.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(backup, target)
            for ordinal, state in enumerate(reversed(source_states)):
                source_path = state["source"]
                backup = state["backup"]
                if source_path.exists():
                    discarded = stage / "rollback-remainders" / f"{ordinal:04d}"
                    discarded.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(source_path, discarded)
                if backup.exists():
                    source_path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(backup, source_path)
            shutil.rmtree(stage, ignore_errors=True)
            raise
        shutil.rmtree(stage, ignore_errors=True)

    removed_sources = tuple(
        move["dataset"].repo_id
        for move in moves
        if len(move["indices"]) >= move["dataset"].num_episodes
    )
    return MoveEpisodesResult(
        task_name=task_name,
        moved_episodes=sum(len(move["indices"]) for move in moves),
        destinations=tuple(destinations.values()),
        removed_sources=removed_sources,
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def human_size(n: int) -> str:
    """Bytes -> human string (e.g. ``1.4 GB``)."""
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _dir_size(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total
