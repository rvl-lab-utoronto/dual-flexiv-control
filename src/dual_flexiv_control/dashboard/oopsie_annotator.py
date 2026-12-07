"""Bridge complete DFC Storage tasks into OopsieData's official annotator UI.

The installed annotator is HDF5-only. DFC therefore converts every rollout in the
selected Storage task into complete, validated, disposable OopsieData episodes
before launching the official Flask UI. A small synchronizer copies only the current
user's native ``episode_annotations/<annotator>`` attrs back into ``meta/dfc.json``.

Source Parquet, videos, tasks, robot processes, and running jobs are never modified.
"""

from __future__ import annotations

import argparse
import atexit
import copy
import contextlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..collection.dataset_metadata import read_dataset_metadata
from ..collection.dataset_metadata import set_episode_annotation
from ..datasets import DfcGripperPositionTransform
from ..datasets import EpisodeAsset
from ..datasets import EpisodeData
from ..datasets import EpisodeRef
from ..datasets import OopsieIdentity
from ..datasets import OopsieSink
from ..datasets import convert_episodes
from ..datasets import oopsie_annotation_attrs
from ..datasets import read_oopsie_annotation_attrs


@dataclass(frozen=True)
class AnnotationTarget:
    """One source episode and its fully converted disposable HDF5 episode."""

    dataset_path: str
    dataset_kind: str
    episode: Any
    expected_revision: tuple
    source_annotation_fingerprint: str
    h5_path: Path


@dataclass(frozen=True)
class AnnotationWorkspace:
    """Temporary files shown by one official OopsieData annotation session."""

    root: Path
    cleanup_root: Path
    annotator: str
    signature: tuple
    targets: tuple[AnnotationTarget, ...]


class _ProjectedAnnotationReader:
    """Read only the LeRobot columns required by the OopsieData sink."""

    format_name = "lerobot"

    def __init__(self, sources: tuple[tuple[Any, tuple], ...]) -> None:
        targets = {}
        for dataset, episodes in sources:
            for episode in episodes:
                key = episode.ref.key
                if key in targets:
                    raise ValueError(f"duplicate annotation episode {episode.ref.label}")
                targets[key] = (dataset, episode)
        self._targets = targets

    @staticmethod
    def _features(dataset) -> dict[str, dict]:
        features = getattr(dataset, "features", None)
        if isinstance(features, dict) and features:
            return copy.deepcopy(features)
        info_path = Path(dataset.path) / "meta" / "info.json"
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            features = info["features"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"LeRobot dataset {dataset.repo_id!r} has no readable feature schema"
            ) from exc
        if not isinstance(features, dict):
            raise ValueError(
                f"LeRobot dataset {dataset.repo_id!r} features must be a mapping"
            )
        return copy.deepcopy(features)

    @staticmethod
    def _projection(features: dict[str, dict], ref: EpisodeRef) -> tuple[str, ...]:
        required = ("observation.state", "action")
        missing = [key for key in required if key not in features]
        if missing:
            raise ValueError(f"episode {ref.label} has no required feature(s) {missing}")

        action_names = features["action"].get("names")
        if not isinstance(action_names, (list, tuple)):
            raise ValueError(f"episode {ref.label} action feature has no names")
        sides = []
        for raw_name in action_names:
            parts = str(raw_name).split(".")
            if len(parts) == 2 and parts[1] == "gripper" and parts[0] not in sides:
                sides.append(parts[0])

        projection = list(required)
        direct_key = "observation.gripper_position"
        if direct_key in features:
            projection.append(direct_key)
        for side in sides:
            value_key = f"viz.{side}.gripper"
            valid_key = f"viz_meta.{side}.gripper.valid"
            if value_key in features:
                projection.append(value_key)
            if valid_key in features:
                projection.append(valid_key)
        return tuple(projection)

    @staticmethod
    def _array(value, spec: dict, *, key: str, frame_index: int) -> np.ndarray:
        raw_dtype = spec.get("dtype")
        try:
            dtype = np.dtype(raw_dtype) if raw_dtype else None
        except TypeError:
            dtype = None
        array = np.asarray(value, dtype=dtype)
        shape = tuple(int(size) for size in (spec.get("shape") or ()))
        if shape:
            expected = int(np.prod(shape))
            if array.size != expected:
                raise ValueError(
                    f"frame {frame_index} {key!r} has {array.size} values; "
                    f"expected {expected} for shape {shape}"
                )
            array = array.reshape(shape)
        return np.array(array, copy=True)

    def read_episode(self, ref: EpisodeRef) -> EpisodeData:
        try:
            dataset, episode = self._targets[ref.key]
        except KeyError as exc:
            raise KeyError(f"unregistered annotation episode {ref.label}") from exc
        if episode.data_path is None:
            raise FileNotFoundError(f"episode {ref.label} has no Parquet data path")

        try:
            import pyarrow.compute as pa_compute
            import pyarrow.parquet as pa_parquet
        except ImportError as exc:
            raise RuntimeError("projected annotation reads require pyarrow") from exc

        features = self._features(dataset)
        projection = self._projection(features, ref)
        parquet_path = Path(episode.data_path).resolve(strict=True)
        parquet = pa_parquet.ParquetFile(parquet_path)
        available = set(parquet.schema_arrow.names)
        missing = [key for key in projection[:2] if key not in available]
        if missing:
            raise ValueError(f"episode {ref.label} Parquet is missing {missing}")
        columns = [key for key in projection if key in available]
        if "episode_index" in available:
            columns.append("episode_index")
        table = pa_parquet.read_table(parquet_path, columns=columns)
        if "episode_index" in table.column_names:
            table = table.filter(
                pa_compute.equal(table["episode_index"], ref.episode_index)
            )
        if table.num_rows != int(episode.length):
            raise ValueError(
                f"episode {ref.label} projected {table.num_rows} frame(s); "
                f"metadata declares {episode.length}"
            )

        value_columns = [key for key in columns if key != "episode_index"]
        values = {key: table[key].to_pylist() for key in value_columns}
        frames = tuple(
            {
                key: self._array(
                    values[key][frame_index],
                    features[key],
                    key=key,
                    frame_index=frame_index,
                )
                for key in value_columns
            }
            for frame_index in range(table.num_rows)
        )

        selected_features = {
            key: copy.deepcopy(features[key]) for key in value_columns
        }
        assets = {}
        for video in episode.videos:
            feature = copy.deepcopy(features.get(video.key, {}))
            selected_features[video.key] = feature
            assets[video.key] = EpisodeAsset(
                key=video.key,
                path=video.path,
                media_type="video/mp4",
                metadata={"feature": feature},
            )
        dataset_metadata = dict(getattr(dataset, "metadata", None) or {})
        return EpisodeData(
            ref=ref,
            fps=float(dataset.fps),
            features=selected_features,
            frames=frames,
            tasks=tuple(episode.tasks),
            metadata=copy.deepcopy(dict(episode.metadata or {})),
            source_metadata={
                "format": self.format_name,
                "projection": list(value_columns),
                "dfc_dataset": {
                    key: copy.deepcopy(value)
                    for key, value in dataset_metadata.items()
                    if key != "episodes"
                },
            },
            assets=assets,
        )


def prepare_workspace(ds, episodes: tuple, annotator: str) -> AnnotationWorkspace:
    """Compatibility wrapper for preparing episodes from one dataset."""
    return prepare_task_workspace(((ds, tuple(episodes)),), annotator)


def prepare_task_workspace(
    sources: tuple[tuple[Any, tuple], ...],
    annotator: str,
) -> AnnotationWorkspace:
    """Convert every rollout in one Storage task for the official UI."""
    from dual_flexiv_control.dashboard import storage

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "OopsieData annotation requires dual-flexiv-control[dashboard]"
        ) from exc

    annotator = str(annotator).strip()
    if not annotator:
        raise ValueError("annotator username must not be empty")
    sources = tuple((ds, tuple(episodes)) for ds, episodes in sources)
    source_episodes = tuple(
        (ds, episode)
        for ds, episodes in sources
        for episode in episodes
    )
    if not source_episodes:
        raise ValueError("task has no rollouts to annotate")

    refs = tuple(episode.ref for _ds, episode in source_episodes)
    for ds, episode in source_episodes:
        ref = episode.ref
        if (
            ref.dataset_path != Path(ds.path).absolute()
            or ref.repo_id != ds.repo_id
        ):
            raise ValueError(
                f"episode {ref.label} does not belong to its task dataset"
            )
    if len({ref.key for ref in refs}) != len(refs):
        raise ValueError("task rollouts contain duplicate episode references")

    revisions = {
        episode.ref.key: storage.episode_revision(episode)
        for _ds, episode in source_episodes
    }
    cleanup_root = Path(tempfile.mkdtemp(prefix="dfc-oopsie-annotate-"))
    root = cleanup_root / "samples"
    try:
        identity = OopsieIdentity.from_contributor_config(annotator)
        summary = convert_episodes(
            refs,
            reader=_ProjectedAnnotationReader(sources),
            transforms=(DfcGripperPositionTransform(),),
            sink=OopsieSink(root, identity=identity),
        )
        root = summary.output_path

        converted: dict[tuple[str, str, int], tuple[Path, dict | None]] = {}
        for h5_path in sorted(root.rglob("*.h5")):
            with h5py.File(h5_path, "r") as handle:
                raw_ref = handle.attrs.get("dfc_source_ref")
                if raw_ref is None:
                    raise RuntimeError(
                        f"converted episode {h5_path.name} has no DFC source reference"
                    )
                annotator_group = handle.get(f"episode_annotations/{annotator}")
                source_attrs = (
                    _native_attrs(dict(annotator_group.attrs))
                    if isinstance(annotator_group, h5py.Group)
                    else None
                )
            if isinstance(raw_ref, bytes):
                raw_ref = raw_ref.decode("utf-8")
            ref = EpisodeRef.from_dict(json.loads(str(raw_ref)))
            if ref.key in converted:
                raise RuntimeError(f"duplicate converted episode reference {ref.label}")
            converted[ref.key] = (h5_path, source_attrs)

        targets = []
        for ds, episode in source_episodes:
            converted_episode = converted.pop(episode.ref.key, None)
            if converted_episode is None:
                raise RuntimeError(
                    f"conversion did not produce episode {episode.ref.label}"
                )
            h5_path, source_attrs = converted_episode
            revision = revisions[episode.ref.key]
            if storage.episode_revision(episode) != revision:
                raise RuntimeError(
                    f"episode {episode.index} changed while preparing annotation"
                )
            # A DFC eval result is not itself a human annotation. Seed it only
            # into this disposable form so the annotator gets the information;
            # sync baselining below prevents the seed from being persisted until
            # the official UI actually writes an annotation.
            metrics = (episode.metadata or {}).get("metrics") or {}
            metric_success = metrics.get("success")
            if source_attrs is None and isinstance(metric_success, bool):
                seeded_attrs = oopsie_annotation_attrs(
                    {"outcome": "success" if metric_success else "failure"}
                )
                with h5py.File(h5_path, "r+") as handle:
                    group = handle.require_group("episode_annotations").require_group(
                        annotator
                    )
                    for key, value in seeded_attrs.items():
                        group.attrs[key] = value
            targets.append(
                AnnotationTarget(
                    dataset_path=str(Path(ds.path).absolute()),
                    dataset_kind=str(ds.kind),
                    episode=episode,
                    expected_revision=revision,
                    source_annotation_fingerprint=_attrs_fingerprint(
                        source_attrs
                    ),
                    h5_path=h5_path,
                )
            )
        if converted:
            raise RuntimeError("conversion produced unrequested OopsieData episodes")
    except BaseException:
        shutil.rmtree(cleanup_root, ignore_errors=True)
        raise

    signature = (
        tuple(
            (
                str(Path(ds.path).absolute()),
                tuple(episode.index for episode in episodes),
            )
            for ds, episodes in sources
        ),
        tuple(target.expected_revision for target in targets),
        annotator,
    )
    return AnnotationWorkspace(
        root,
        cleanup_root,
        annotator,
        signature,
        tuple(targets),
    )


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("0.0.0.0", 0))
        return int(probe.getsockname()[1])


def _attrs_fingerprint(attrs: dict | None) -> str:
    return json.dumps(attrs, sort_keys=True) if attrs is not None else ""


def _native_attr_value(value: Any) -> Any:
    """Detach one HDF5 attr without changing its native OopsieData meaning."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _native_attr_value(item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, (list, tuple)):
        return [_native_attr_value(item) for item in value]
    return value


def _native_attrs(attrs: dict) -> dict:
    return {str(key): _native_attr_value(value) for key, value in attrs.items()}


def _workspace_annotation_fingerprints(
    workspace: AnnotationWorkspace,
) -> dict[str, str]:
    """Baseline annotations already present in the disposable workspace."""
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("OopsieData annotation requires h5py") from exc

    fingerprints: dict[str, str] = {}
    for target in workspace.targets:
        with h5py.File(target.h5_path, "r") as handle:
            group = handle.get(f"episode_annotations/{workspace.annotator}")
            if isinstance(group, h5py.Group):
                attrs = _native_attrs(dict(group.attrs))
                fingerprints[str(target.h5_path)] = json.dumps(attrs, sort_keys=True)
    return fingerprints


def sync_workspace(
    workspace: AnnotationWorkspace,
    fingerprints: dict[str, str] | None = None,
) -> int:
    """Synchronize the official annotator's current-user groups into DFC metadata."""
    from dual_flexiv_control.dashboard import storage

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("OopsieData annotation requires h5py") from exc

    fingerprints = fingerprints if fingerprints is not None else {}
    saved = 0
    for target in workspace.targets:
        if storage.episode_revision(target.episode) != target.expected_revision:
            raise RuntimeError(
                f"episode {target.episode.index} changed while annotating; "
                "its annotation was not attached"
            )
        with h5py.File(target.h5_path, "r") as handle:
            group = handle.get(f"episode_annotations/{workspace.annotator}")
            if not isinstance(group, h5py.Group):
                continue
            raw_attrs = dict(group.attrs)
        # Validate through the installed schema, then retain the official writer's
        # physical attr map byte-for-byte modulo JSON-safe scalar detachment.
        read_oopsie_annotation_attrs(raw_attrs)
        attrs = _native_attrs(raw_attrs)
        fingerprint = json.dumps(attrs, sort_keys=True)
        target_key = str(target.h5_path)
        if fingerprints.get(target_key) == fingerprint:
            continue
        current_metadata = read_dataset_metadata(target.dataset_path)
        current_episode = (current_metadata.get("episodes") or {}).get(
            str(target.episode.index), {}
        )
        current_attrs = storage.oopsie_annotation_attrs_from_metadata(
            current_episode,
            workspace.annotator,
        )
        current_source_fingerprint = _attrs_fingerprint(current_attrs)
        previous_workspace_fingerprint = fingerprints.get(target_key)
        # Before the first human save, source must still match preparation time.
        # After a sync, it may instead match the last workspace attrs. This
        # distinction lets a DFC-only prefill differ from the untouched source
        # without weakening concurrent-annotation detection.
        if current_source_fingerprint not in {
            target.source_annotation_fingerprint,
            previous_workspace_fingerprint,
        }:
            raise RuntimeError(
                f"episode {target.episode.index} was annotated by "
                f"{workspace.annotator!r} in another session; reload before saving"
            )
        set_episode_annotation(
            target.dataset_path,
            target.episode.index,
            annotator=workspace.annotator,
            annotation_attrs=attrs,
            kind=target.dataset_kind,
        )
        fingerprints[target_key] = fingerprint
        saved += 1
    return saved


class OopsieAnnotationService:
    """Own one official annotator process and synchronize its native attrs."""

    def __init__(self, workspace: AnnotationWorkspace) -> None:
        self.workspace = workspace
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/"
        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        # Existing human attrs and DFC-metric prefills are the initial UI state,
        # not a new save. Only a later official-writer change is synchronized.
        self._last_attrs = _workspace_annotation_fingerprints(workspace)
        self._error = ""
        self._log_path = workspace.root / "annotator.log"
        self._log_stream = self._log_path.open("ab")
        self._process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dual_flexiv_control.dashboard.oopsie_annotator",
                "--serve",
                str(workspace.root),
                "--annotator",
                workspace.annotator,
                "--port",
                str(self.port),
            ],
            stdin=subprocess.DEVNULL,
            stdout=self._log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise
        self._sync_thread = threading.Thread(
            target=self._sync_loop,
            name="dfc-oopsie-annotation-sync",
            daemon=True,
        )
        self._sync_thread.start()
        atexit.register(self.stop)

    @property
    def signature(self) -> tuple:
        return self.workspace.signature

    @property
    def error(self) -> str:
        return self._error

    def _wait_until_ready(self, timeout_s: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                detail = ""
                try:
                    detail = self._log_path.read_text(errors="replace")[-2000:]
                except OSError:
                    pass
                raise RuntimeError(
                    "OopsieData annotator exited during startup"
                    + (f": {detail.strip()}" if detail.strip() else "")
                )
            try:
                with urllib.request.urlopen(
                    f"{self.url}api/task/state", timeout=0.25
                ) as response:
                    if response.status == 200:
                        return
            except OSError:
                pass
            time.sleep(0.1)
        raise RuntimeError("OopsieData annotator did not start within 10 seconds")

    def _sync_loop(self) -> None:
        while not self._stop_event.wait(0.5):
            self.sync_once()

    def sync_once(self) -> int:
        """Copy newly saved native attrs back to DFC metadata."""
        with self._sync_lock:
            try:
                saved = sync_workspace(self.workspace, self._last_attrs)
            except Exception as exc:  # Retry transient HDF writer/reader overlap.
                self._error = str(exc)
                return 0
            self._error = ""
            return saved

    def stop(self, *, remove_workspace: bool = True) -> None:
        """Stop only this disposable annotation helper and retain all synced labels."""
        self._stop_event.set()
        sync_thread = getattr(self, "_sync_thread", None)
        if sync_thread is not None and sync_thread is not threading.current_thread():
            sync_thread.join(timeout=1)
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        # The writer is now quiescent, so the final read cannot race an HDF5 r+ save.
        with contextlib.suppress(Exception):
            self.sync_once()
        stream = getattr(self, "_log_stream", None)
        if stream is not None and not stream.closed:
            stream.close()
        if remove_workspace:
            shutil.rmtree(self.workspace.cleanup_root, ignore_errors=True)


def start_service(ds, episodes: tuple, annotator: str) -> OopsieAnnotationService:
    """Compatibility wrapper for starting an annotation session on one dataset."""
    return OopsieAnnotationService(prepare_workspace(ds, episodes, annotator))


def start_task_service(
    sources: tuple[tuple[Any, tuple], ...],
    annotator: str,
) -> OopsieAnnotationService:
    """Prepare every rollout in one Storage task and start the official UI."""
    return OopsieAnnotationService(prepare_task_workspace(sources, annotator))


def _serve(samples_dir: Path, annotator: str, port: int) -> None:
    """Run the installed official Flask application for a dashboard iframe."""
    from oopsie_data_tools.annotation_tool.annotator_server import app
    from oopsie_data_tools.annotation_tool.annotator_server import configure_runtime

    configure_runtime(samples_dir, annotator, browse_only=True)
    app.run(
        host="0.0.0.0",
        port=int(port),
        debug=False,
        use_reloader=False,
        threaded=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serve", type=Path, required=True)
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    _serve(args.serve, args.annotator, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
