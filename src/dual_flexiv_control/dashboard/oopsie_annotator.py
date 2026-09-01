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

from ..collection.dataset_metadata import read_dataset_metadata
from ..collection.dataset_metadata import set_episode_annotation
from ..datasets import DfcGripperPositionTransform
from ..datasets import EpisodeRef
from ..datasets import LeRobotEpisodeReader
from ..datasets import OopsieIdentity
from ..datasets import OopsieSink
from ..datasets import convert_episodes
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
            reader=LeRobotEpisodeReader(decode_videos=False),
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
        expected_source = fingerprints.get(
            target_key,
            target.source_annotation_fingerprint,
        )
        if _attrs_fingerprint(current_attrs) != expected_source:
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
        self._last_attrs: dict[str, str] = {}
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
