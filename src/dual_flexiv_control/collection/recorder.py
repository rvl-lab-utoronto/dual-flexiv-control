"""LeRobot dataset recorder — collection/eval sink (lazy ``lerobot`` import).

The loop is decoupled from LeRobot behind the tiny :class:`Recorder` protocol
(``add_frame`` / ``save_episode`` / ``discard_episode`` / ``finalize``), so it is
testable with a fake and the heavy ``lerobot`` dependency is imported only when a
real recording actually runs.

:class:`LeRobotRecorder` wraps ``LeRobotDataset`` and turns on its **async image
writer** (background threads/processes) plus **streaming video encoding** so disk
I/O and video encoding never stall the fixed-rate control loop — the real-time
capability LeRobot provides for on-robot recording. If ``lerobot`` is not
installed it raises an actionable :class:`RecorderUnavailable` at construction.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime
from datetime import timezone
import inspect
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Protocol

from .dataset_lock import DatasetLock
from .dataset_metadata import add_episode_metadata
from .dataset_metadata import initialize_dataset_metadata
from .dataset_metadata import read_dataset_metadata

log = logging.getLogger(__name__)


_LEROBOT_METADATA_LOAD_LOCK = threading.Lock()


class RecorderUnavailable(RuntimeError):
    """Raised when a real LeRobot recorder cannot be constructed — the ``lerobot``
    dependency is missing, or an existing dataset at the destination cannot
    safely be appended to (schema mismatch / resume disabled)."""


@contextlib.contextmanager
def _hub_offline():
    """Force LeRobot/HF fully local while loading a local dataset.

    Datasets recorded here are local-only (``repo_id`` is not a real Hub repo). Without
    this, a failed *local* load (e.g. an incomplete dataset from a crashed run) makes
    LeRobot fall back to downloading from the Hub — which 401s on the bogus repo id and
    crashes collection. Offline turns that into a clean local error we can act on.
    """
    saved = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")}
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _disk_features(dataset_dir: str) -> dict:
    """The ``features`` dict recorded in an existing dataset's ``meta/info.json``."""
    try:
        info = json.loads(open(os.path.join(dataset_dir, "meta", "info.json")).read())
    except (OSError, ValueError):
        return {}
    feats = info.get("features")
    return feats if isinstance(feats, dict) else {}


def _load_projected_episodes(local_dir):
    """Load only append-routing columns from LeRobot episode metadata.

    LeRobot 0.6.1's ``load_episodes`` loads every parquet column through
    ``datasets.Dataset.from_parquet`` and calls ``select_columns`` afterwards.
    DFC recordings have ten statistics columns for every feature, so a rich
    visualization schema turns that into thousands of columns and makes resume
    take many seconds.  The writer only needs the non-``stats/`` columns to
    choose the next data/video/metadata files.  Projecting at the parquet scan
    preserves the same ``datasets.Dataset`` return type without materializing
    the statistics schema.
    """
    import pyarrow as pa  # noqa: PLC0415 - optional collection dependency
    import pyarrow.parquet as pq  # noqa: PLC0415
    from datasets import Dataset  # noqa: PLC0415

    episode_dir = Path(local_dir) / "meta" / "episodes"
    paths = sorted(episode_dir.glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"Provided directory does not contain any parquet file: {episode_dir}"
        )

    started = time.perf_counter()
    columns = [
        name
        for name in pq.ParquetFile(paths[0]).schema_arrow.names
        if not name.startswith("stats/")
    ]
    # pyarrow releases the GIL, so read the per-episode files in parallel: same
    # tables, same order. Sequential reads of ~170 files took 4-5 s and
    # dominated recording start-up; 16 threads take ~0.3 s.
    with ThreadPoolExecutor(max_workers=max(1, min(16, len(paths)))) as pool:
        tables = list(pool.map(lambda path: pq.read_table(path, columns=columns), paths))
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)
    episodes = Dataset(table)
    log.info(
        "loaded %d LeRobot episode route(s), %d/%d metadata columns in %.3fs",
        len(episodes),
        len(columns),
        pq.ParquetFile(paths[0]).metadata.num_columns,
        time.perf_counter() - started,
    )
    return episodes


@contextlib.contextmanager
def _project_lerobot_episode_metadata(lerobot_dataset):
    """Use DFC's projected loader while an official local resume is built.

    This is deliberately scoped to the synchronous ``resume`` call.  It keeps
    all writer/video construction in LeRobot while fixing the order of its
    episode-column projection.  The lock prevents another in-process metadata
    construction from observing the temporary loader replacement.
    """
    resume = getattr(lerobot_dataset, "resume", None)
    resume_fn = getattr(resume, "__func__", resume)
    metadata_cls = getattr(resume_fn, "__globals__", {}).get(
        "LeRobotDatasetMetadata"
    )
    metadata_module = inspect.getmodule(metadata_cls)
    if metadata_module is None or not hasattr(metadata_module, "load_episodes"):
        # Older/fake LeRobot implementations do not expose the v3 metadata
        # loader. Preserve their normal resume behavior.
        yield
        return

    with _LEROBOT_METADATA_LOAD_LOCK:
        original = metadata_module.load_episodes
        metadata_module.load_episodes = _load_projected_episodes
        try:
            yield
        finally:
            metadata_module.load_episodes = original


def _schema_mismatches(existing: dict, expected: dict) -> list[str]:
    """Differences between an existing dataset's features and this run's (empty =
    safe to append).

    Only the keys this writer produces are compared — LeRobot's bookkeeping
    features (timestamp, indices) are its own. ``names`` are compared too, when
    both sides carry them: the same state dim can hide a different per-side
    layout. The reverse direction matters as well: a feature the dataset has but
    this run no longer produces (a removed camera, a dropped arm) would fail
    ``add_frame`` just the same.
    """
    diffs: list[str] = []
    for key, spec in expected.items():
        have = existing.get(key)
        if have is None:
            diffs.append(f"{key}: not in the existing dataset")
            continue
        want_dtype = str(spec.get("dtype", ""))
        have_dtype = str(have.get("dtype", ""))
        want_shape = [int(x) for x in spec.get("shape", ())]
        have_shape = [int(x) for x in have.get("shape", ())]
        if have_dtype != want_dtype:
            diffs.append(
                f"{key}: dtype {have_dtype!r} on disk vs {want_dtype!r} in this run"
            )
        elif have_shape != want_shape:
            diffs.append(f"{key}: shape {have_shape} on disk vs {want_shape} in this run")
        elif (have.get("names") and spec.get("names")
              and list(have["names"]) != list(spec["names"])):
            diffs.append(f"{key}: same shape but a different layout (names differ)")
    for key in existing:
        if (
            key == "action"
            or key.startswith("observation.")
            or key.startswith("eval.")
            or key.startswith("skill.")
            or key.startswith("viz.")
            or key.startswith("viz_meta.")
        ) and key not in expected:
            diffs.append(f"{key}: in the existing dataset but not produced by this run")
    return diffs


def _resumable(dataset_dir: str) -> bool:
    """Whether ``dataset_dir`` is a complete dataset worth resuming (>=1 episode).

    A crashed prior run can leave a half-written dataset (``meta/`` present but
    missing ``tasks.parquet`` / episode data, ``total_episodes == 0``). Resuming that
    fails; such leftovers are recreated fresh instead.
    """
    info = os.path.join(dataset_dir, "meta", "info.json")
    tasks = os.path.join(dataset_dir, "meta", "tasks.parquet")
    if not (os.path.isfile(info) and os.path.isfile(tasks)):
        return False
    try:
        return int(json.loads(open(info).read()).get("total_episodes", 0) or 0) > 0
    except (OSError, ValueError):
        return False


class Recorder(Protocol):
    """What the collection loop needs from a recording sink."""

    def add_frame(
        self,
        frame: dict,
        *,
        live_snapshot: dict | None = None,
        live_values: dict | None = None,
        tick_timestamp_ns: int | None = None,
    ) -> None: ...
    def save_episode(self, metadata: dict | None = None) -> None: ...
    def discard_episode(self) -> None: ...
    def finalize(self) -> None: ...


class LeRobotRecorder:
    """Real sink: appends frames/episodes to a LeRobot dataset on disk.

    ``cfg`` (:class:`~dual_flexiv_control.configs.CollectionCfg` or
    :class:`~dual_flexiv_control.configs.EvalCfg`) carries the
    dataset *identity* (``repo_id``, ``frequency_hz`` → fps); ``recording``
    (:class:`~dual_flexiv_control.configs.RecordingCfg`) the export *machinery*
    (root, encoders, writer threading). ``features`` is the spec from
    :meth:`FrameBuilder.features`. The dataset lives at ``root/repo_id``; when
    ``resume`` and that folder already exists it is opened for append, otherwise
    it is created. Appending is gated on the on-disk features matching this
    run's: a dataset recorded under a different rig raises
    :class:`RecorderUnavailable` (and is never overwritten).
    """

    def __init__(
        self,
        cfg,
        recording,
        features: dict,
        robot_type: str = "dual_flexiv",
        *,
        dataset_kind: str | None = None,
        dataset_metadata: dict | None = None,
    ) -> None:
        # Held for the recorder's lifetime so Storage cannot delete, re-index or
        # move this dataset underneath a live recording (and vice versa).
        try:
            self._dataset_lock = DatasetLock(Path(recording.root) / cfg.repo_id)
        except RuntimeError as exc:
            raise RecorderUnavailable(str(exc)) from exc
        try:
            self._initialize(
                cfg, recording, features, robot_type,
                dataset_kind=dataset_kind, dataset_metadata=dataset_metadata,
            )
        except BaseException:
            self._dataset_lock.close()
            raise

    def _initialize(
        self,
        cfg,
        recording,
        features: dict,
        robot_type: str,
        *,
        dataset_kind: str | None,
        dataset_metadata: dict | None,
    ) -> None:
        LeRobotDataset = _import_lerobot()
        self._cfg = cfg
        self._recording = recording
        root = os.path.abspath(recording.root)
        dataset_dir = os.path.join(root, cfg.repo_id)
        self._dataset_dir = dataset_dir
        if dataset_kind is not None:
            try:
                existing_metadata = read_dataset_metadata(dataset_dir)
            except ValueError as exc:
                raise RecorderUnavailable(
                    f"existing dataset at {dataset_dir} has unreadable DFC metadata: {exc}"
                ) from exc
            existing_kind = existing_metadata.get("kind") if existing_metadata else None
            if existing_kind is not None and existing_kind != dataset_kind:
                raise RecorderUnavailable(
                    f"existing dataset at {dataset_dir} is {existing_kind!r}, not "
                    f"{dataset_kind!r}; refusing to mix dataset kinds"
                )
        fps = int(round(cfg.frequency_hz))

        create_kwargs = dict(
            image_writer_processes=int(recording.image_writer_processes),
            image_writer_threads=int(recording.image_writer_threads),
        )
        # streaming_encoding is a newer LeRobot option; pass it only if supported.
        if _accepts(LeRobotDataset.create, "streaming_encoding"):
            create_kwargs["streaming_encoding"] = bool(recording.streaming_encoding)

        has_meta = os.path.isdir(os.path.join(dataset_dir, "meta"))
        resumable = has_meta and _resumable(dataset_dir)
        if recording.resume and resumable:
            # Appending is only safe when the on-disk features match what this run
            # records. A dataset recorded under a different rig (single-arm vs
            # bimanual, different cameras or state signals) would otherwise resume
            # fine and then explode mid-run at the first add_frame — after the arms
            # are already in control. Refuse up front, and never touch the data.
            diffs = _schema_mismatches(_disk_features(dataset_dir), features)
            if diffs:
                raise RecorderUnavailable(
                    f"existing dataset at {dataset_dir} was recorded with a "
                    "different schema than this run produces — appending would "
                    "corrupt it, so it is left untouched:\n  - "
                    + "\n  - ".join(diffs)
                    + "\nThis usually means the rig / cameras / state signals "
                    "changed since it was recorded (e.g. single-arm vs bimanual). "
                    "Record to a fresh dataset with e.g. "
                    + (
                        "skill.recording_repo_id=" if dataset_kind == "skill"
                        else f"task.{dataset_kind or 'collection'}.repo_id="
                    )
                    + "<namespace>/<name>, or move the "
                    "existing folder away."
                )
            log.info("resuming LeRobot dataset at %s", dataset_dir)
            # resume() (not the read-only constructor) opens the dataset in WRITE mode
            # with the async image writer + streaming encoder — same kwargs as create().
            # LeRobot otherwise constructs a 2,000+ column HF episode dataset
            # before dropping its stats columns. Project those columns at the
            # parquet scan so this synchronous pre-control step stays subsecond.
            with _hub_offline(), _project_lerobot_episode_metadata(LeRobotDataset):
                self._ds = LeRobotDataset.resume(cfg.repo_id, root=dataset_dir, **create_kwargs)
        else:
            # A COMPLETE dataset only lands here when resume is disabled; recorded
            # episodes are never deleted on the recorder's own initiative.
            if resumable:
                raise RecorderUnavailable(
                    f"a complete dataset already exists at {dataset_dir} and "
                    "recording.resume is disabled — refusing to delete recorded "
                    "episodes. Re-enable resume to append, record elsewhere via "
                    f"task.{dataset_kind or 'collection'}.repo_id="
                    "<namespace>/<name>, or move the "
                    "existing folder away."
                )
            # A leftover half-written dataset (meta/ present but not resumable — e.g. a
            # prior crashed run) would make create() fail on the existing dir; clear it.
            if has_meta:
                log.warning(
                    "existing dataset at %s is incomplete/not resumable — recreating fresh",
                    dataset_dir,
                )
                shutil.rmtree(dataset_dir, ignore_errors=True)
            log.info("creating LeRobot dataset at %s (fps=%d)", dataset_dir, fps)
            with _hub_offline():   # create is local; keep HF off the path entirely
                self._ds = LeRobotDataset.create(
                    repo_id=cfg.repo_id,
                    fps=fps,
                    features=features,
                    root=dataset_dir,
                    robot_type=robot_type,
                    use_videos=bool(recording.video),
                    **create_kwargs,
                )
        self._dataset_kind = dataset_kind
        if dataset_kind is not None:
            try:
                initialize_dataset_metadata(
                    dataset_dir, kind=dataset_kind, dataset=dataset_metadata
                )
            except ValueError as exc:
                raise RecorderUnavailable(
                    f"existing dataset at {dataset_dir} has incompatible DFC "
                    f"metadata: {exc}"
                ) from exc
        self._episodes = 0

    @property
    def dataset(self):
        return self._ds

    @property
    def episodes_saved(self) -> int:
        return self._episodes

    @property
    def dataset_dir(self) -> str:
        return self._dataset_dir

    def add_frame(
        self,
        frame: dict,
        *,
        live_snapshot: dict | None = None,
        live_values: dict | None = None,
        tick_timestamp_ns: int | None = None,
    ) -> None:
        # The raw sink accepts the shared recorder's call surface for backwards
        # compatibility, but only EpisodeRecorder interprets synchronization data.
        self._ds.add_frame(frame)

    def save_episode(self, metadata: dict | None = None) -> None:
        if metadata is not None and self._dataset_kind is None:
            raise RuntimeError(
                "episode metadata requires dataset_kind when constructing the recorder"
            )
        episode_metadata = None
        if self._dataset_kind is not None:
            episode_metadata = dict(metadata or {})
            episode_metadata.setdefault(
                "recorded_at", datetime.now(timezone.utc).isoformat()
            )
        episode_index = int(getattr(self._ds.meta, "total_episodes", 0))
        self._ds.save_episode()
        if episode_metadata is not None:
            add_episode_metadata(self._dataset_dir, episode_index, episode_metadata)
        self._episodes += 1
        self._last_saved_episode = {
            "dataset_dir": self._dataset_dir,
            "episode_index": episode_index,
            "recorded_at": (episode_metadata or {}).get("recorded_at"),
        }
        if getattr(self._recording, "push_to_hub", False):
            try:
                self._ds.push_to_hub()
            except Exception:  # noqa: BLE001 - a push failure must not lose the local data
                log.exception("push_to_hub failed (episode kept locally)")

    @property
    def last_saved_episode(self) -> dict | None:
        """Where the newest committed episode lives, or None before any save."""
        return getattr(self, "_last_saved_episode", None)

    def discard_episode(self) -> None:
        """Drop the in-progress episode buffer without writing it (re-record)."""
        clear = getattr(self._ds, "clear_episode_buffer", None)
        if clear is not None:
            clear()
        else:  # older API: reset the buffer explicitly
            self._ds.episode_buffer = self._ds.create_episode_buffer()

    def finalize(self) -> None:
        for method in ("finalize", "stop_image_writer"):
            fn = getattr(self._ds, method, None)
            if fn is not None:
                try:
                    fn()
                except Exception:  # noqa: BLE001 - teardown must not raise
                    log.exception("LeRobot %s failed", method)
        self._dataset_lock.close()


def _import_lerobot():
    """Return ``LeRobotDataset`` or raise :class:`RecorderUnavailable`."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
        return LeRobotDataset
    except ImportError:
        pass
    try:  # older module path
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
        return LeRobotDataset
    except ImportError as exc:
        raise RecorderUnavailable(
            "collection and eval recording require the 'lerobot' package. "
            "Install it with:  pip install 'dual-flexiv-control[collection]'  "
            "or  pip install 'dual-flexiv-control[policy]'  "
            "(or  pip install lerobot)."
        ) from exc


def _accepts(fn, param: str) -> bool:
    import inspect

    try:
        return param in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
