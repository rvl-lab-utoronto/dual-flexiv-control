"""Build immutable, multi-source LeRobot snapshots for policy learning."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import datetime as dt
import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path

from dual_flexiv_control.collection.dataset_metadata import read_dataset_metadata
from dual_flexiv_control.collection.dataset_metadata import write_dataset_metadata

from .storage import DatasetInfo
from .storage import _hub_offline


_REPO_ROOT = Path(__file__).resolve().parents[3]
_COMPILE_LOCK = threading.Lock()
_SAFE_REPO_PART = re.compile(r"^[A-Za-z0-9._-]+$")
_TRAINING_AUXILIARY_PREFIXES = ("viz.", "viz_meta.")


def _output_root() -> Path:
    return Path(
        os.environ.get(
            "DFC_TRAIN_OUTPUT_ROOT",
            str(_REPO_ROOT / "outputs" / "train"),
        )
    ).expanduser()


def _source_record(dataset: DatasetInfo) -> dict[str, object]:
    return {
        "repo_id": dataset.repo_id,
        "path": str(Path(dataset.path).expanduser().resolve()),
        "num_episodes": int(dataset.num_episodes),
        "num_frames": int(dataset.num_frames),
    }


def _compiled_dfc_metadata(
    datasets: Sequence[DatasetInfo],
    *,
    compiled_repo_id: str,
    created_at: str,
) -> dict[str, object]:
    """Merge DFC sidecars without changing episode-owned task information."""
    episodes: dict[str, object] = {}
    sources = []
    compiled_index = 0
    for dataset in datasets:
        metadata = read_dataset_metadata(dataset.path)
        source_episodes = metadata.get("episodes") or {}
        if not isinstance(source_episodes, dict):
            raise ValueError(
                f"DFC metadata for {dataset.repo_id!r} has invalid episodes"
            )
        sources.append(
            {
                **_source_record(dataset),
                "kind": str(metadata.get("kind", dataset.kind)),
                "dataset_metadata": copy.deepcopy(metadata.get("dataset") or {}),
                "compiled_episode_start": compiled_index,
                "compiled_episode_end": compiled_index + dataset.num_episodes,
            }
        )
        for source_index in range(dataset.num_episodes):
            value = copy.deepcopy(source_episodes.get(str(source_index)) or {})
            if not isinstance(value, dict):
                raise ValueError(
                    f"DFC metadata for {dataset.repo_id!r} episode "
                    f"{source_index} is not an object"
                )
            value["training_compilation_source"] = {
                "repo_id": dataset.repo_id,
                "episode_index": source_index,
            }
            episodes[str(compiled_index)] = value
            compiled_index += 1

    return {
        "schema_version": 1,
        "kind": "training_compilation",
        "dataset": {
            "training_compilation": {
                "repo_id": compiled_repo_id,
                "created_at": created_at,
                "sources": sources,
            }
        },
        "episodes": episodes,
    }


def _validate_sources(datasets: Sequence[DatasetInfo]) -> tuple[DatasetInfo, ...]:
    ordered = tuple(sorted(datasets, key=lambda dataset: dataset.repo_id))
    if len(ordered) < 2:
        raise ValueError("at least two datasets are required for compilation")

    repo_ids: set[str] = set()
    paths: set[Path] = set()
    for dataset in ordered:
        if not isinstance(dataset, DatasetInfo):
            raise TypeError("every compilation source must be a DatasetInfo")
        parts = tuple(part for part in dataset.repo_id.split("/") if part)
        if not parts or any(
            part in {".", ".."} or _SAFE_REPO_PART.fullmatch(part) is None
            for part in parts
        ):
            raise ValueError(f"unsafe source repo id: {dataset.repo_id!r}")
        if dataset.repo_id in repo_ids:
            raise ValueError(f"duplicate source repo id: {dataset.repo_id!r}")
        repo_ids.add(dataset.repo_id)
        path = Path(dataset.path).expanduser().resolve(strict=True)
        if path in paths:
            raise ValueError(f"duplicate source path: {path}")
        paths.add(path)
        if dataset.num_episodes <= 0:
            raise ValueError(f"dataset {dataset.repo_id!r} has no committed episodes")
    return ordered


def _dataset_info(repo_id: str, path: Path) -> DatasetInfo:
    info = json.loads((path / "meta" / "info.json").read_text(encoding="utf-8"))
    features = dict(info.get("features") or {})
    video_keys = tuple(
        key
        for key, feature in features.items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    )
    size_bytes = sum(
        item.stat().st_size
        for item in path.rglob("*")
        if item.is_file()
    )
    return DatasetInfo(
        repo_id=repo_id,
        path=str(path),
        num_episodes=int(info.get("total_episodes", 0)),
        num_frames=int(info.get("total_frames", 0)),
        fps=float(info.get("fps", 0) or 0),
        video_keys=video_keys,
        size_bytes=size_bytes,
        kind="training_compilation",
        metadata=read_dataset_metadata(path),
        features=features,
    )


def _training_features(features: dict) -> dict:
    """Return the merge schema after removing non-policy recording telemetry."""
    return {
        key: copy.deepcopy(feature)
        for key, feature in features.items()
        if not key.startswith(_TRAINING_AUXILIARY_PREFIXES)
    }


def _schema_difference(reference: dict, candidate: dict) -> str:
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    changed = sorted(
        key
        for key in set(reference) & set(candidate)
        if reference[key] != candidate[key]
    )
    parts = []
    if missing:
        parts.append(f"missing {missing}")
    if extra:
        parts.append(f"extra {extra}")
    if changed:
        parts.append(f"different definitions for {changed}")
    return "; ".join(parts) or "unknown difference"


def _validate_training_schemas(sources: Sequence[object]) -> dict:
    """Require matching policy schemas while allowing optional viz telemetry."""
    reference_source = sources[0]
    reference = _training_features(reference_source.meta.features)
    for source in sources[1:]:
        candidate = _training_features(source.meta.features)
        if candidate != reference:
            raise ValueError(
                "datasets have incompatible policy-training features after "
                f"excluding visualization telemetry: {source.repo_id!r} versus "
                f"{reference_source.repo_id!r} "
                f"({_schema_difference(reference, candidate)})"
            )
    return reference


def _project_parquet_file(
    source: Path,
    destination: Path,
    keep,
    *,
    replacements: dict[str, int] | None = None,
) -> None:
    """Copy selected Parquet columns without materializing excluded telemetry."""
    import pyarrow as arrow
    import pyarrow.parquet as parquet

    parquet_file = parquet.ParquetFile(source)
    columns = [name for name in parquet_file.schema_arrow.names if keep(name)]
    table = parquet_file.read(columns=columns).replace_schema_metadata(None)
    for name, value in (replacements or {}).items():
        column_index = table.schema.get_field_index(name)
        if column_index < 0:
            continue
        field = table.schema.field(column_index)
        values = arrow.array([value] * table.num_rows, type=field.type)
        table = table.set_column(column_index, field, values)
    destination.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_table(table, destination)


def _project_source_for_training(source, destination: Path) -> None:
    """Build a lightweight, source-preserving view without ``viz*`` columns."""
    source_root = Path(source.root)
    training_features = _training_features(dict(source.meta.features))
    retained = set(training_features)

    shutil.copytree(source_root / "meta", destination / "meta")

    info_path = destination / "meta" / "info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["features"] = {
        key: feature
        for key, feature in (info.get("features") or {}).items()
        if key in retained
    }
    info_path.write_text(
        json.dumps(info, indent=4, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    stats_path = destination / "meta" / "stats.json"
    if stats_path.is_file():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        stats_path.write_text(
            json.dumps(
                {key: value for key, value in stats.items() if key in retained},
                indent=4,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    for source_path in sorted((source_root / "data").glob("chunk-*/*.parquet")):
        relative = source_path.relative_to(source_root)
        _project_parquet_file(
            source_path,
            destination / relative,
            lambda name: name in retained,
        )

    episodes_root = destination / "meta" / "episodes"
    for destination_path in sorted(episodes_root.glob("chunk-*/*.parquet")):
        relative = destination_path.relative_to(destination)
        source_path = source_root / relative

        def keep_episode_column(name: str) -> bool:
            if name.startswith("stats/"):
                feature = name.removeprefix("stats/").rsplit("/", 1)[0]
                return feature in retained
            if name.startswith("videos/"):
                feature = name.removeprefix("videos/").rsplit("/", 1)[0]
                return feature in retained
            return True

        projected_path = destination_path.with_suffix(".projected.parquet")
        chunk_index = int(destination_path.parent.name.removeprefix("chunk-"))
        file_index = int(destination_path.stem.removeprefix("file-"))
        _project_parquet_file(
            source_path,
            projected_path,
            keep_episode_column,
            replacements={
                "meta/episodes/chunk_index": chunk_index,
                "meta/episodes/file_index": file_index,
            },
        )
        os.replace(projected_path, destination_path)

    videos_root = source_root / "videos"
    if videos_root.is_dir():
        os.symlink(
            videos_root.resolve(),
            destination / "videos",
            target_is_directory=True,
        )


def compile_training_datasets(
    datasets: Sequence[DatasetInfo],
) -> DatasetInfo:
    """Compile multiple datasets into one immutable, training-ready snapshot.

    Source datasets are opened read-only. LeRobot's native aggregation remaps
    episode/frame indices and unifies the task table, retaining the language
    instruction assigned to every frame. The completed snapshot is promoted by
    one atomic rename and can then be staged or consumed as a normal dataset.
    """
    ordered = _validate_sources(datasets)
    created_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    unique = uuid.uuid4().hex[:8]
    snapshot_id = f"{stamp}-{unique}"
    compiled_repo_id = f"dfc/combined-{snapshot_id}"
    compiled_root = _output_root() / "compiled_datasets"
    snapshot_root = compiled_root / snapshot_id
    destination = snapshot_root.joinpath(*compiled_repo_id.split("/"))
    building_root = compiled_root / f".{snapshot_id}.building-{uuid.uuid4().hex}"
    building_destination = building_root.joinpath(*compiled_repo_id.split("/"))

    with _COMPILE_LOCK:
        compiled_root.mkdir(parents=True, exist_ok=True)
        try:
            with _hub_offline():
                from lerobot.datasets import dataset_tools
                from lerobot.datasets.lerobot_dataset import LeRobotDataset

                sources = []
                loaded_sources = []
                for dataset in ordered:
                    source = LeRobotDataset(dataset.repo_id, root=dataset.path)
                    if int(source.meta.total_episodes) != dataset.num_episodes:
                        raise RuntimeError(
                            f"dataset {dataset.repo_id!r} changed while Policy "
                            "Learning was open"
                        )
                    if int(source.meta.total_frames) != dataset.num_frames:
                        raise RuntimeError(
                            f"dataset {dataset.repo_id!r} frame count changed while "
                            "Policy Learning was open"
                        )
                    loaded_sources.append(source)

                _validate_training_schemas(loaded_sources)
                normalized_root = building_root / ".normalized_sources"
                for ordinal, source in enumerate(loaded_sources):
                    projected_root = normalized_root / f"{ordinal:04d}"
                    _project_source_for_training(source, projected_root)
                    sources.append(
                        LeRobotDataset(source.repo_id, root=projected_root)
                    )

                building_destination.parent.mkdir(parents=True, exist_ok=True)
                merged = dataset_tools.merge_datasets(
                    sources,
                    compiled_repo_id,
                    output_dir=building_destination,
                )
                expected_episodes = sum(dataset.num_episodes for dataset in ordered)
                expected_frames = sum(dataset.num_frames for dataset in ordered)
                if int(merged.meta.total_episodes) != expected_episodes:
                    raise RuntimeError("compiled dataset has an unexpected episode count")
                if int(merged.meta.total_frames) != expected_frames:
                    raise RuntimeError("compiled dataset has an unexpected frame count")
                sources.clear()
                loaded_sources.clear()
                shutil.rmtree(normalized_root, ignore_errors=True)

            write_dataset_metadata(
                building_destination,
                _compiled_dfc_metadata(
                    ordered,
                    compiled_repo_id=compiled_repo_id,
                    created_at=created_at,
                ),
            )
            manifest = {
                "format": "dfc-training-compilation",
                "version": 1,
                "repo_id": compiled_repo_id,
                "created_at": created_at,
                "sources": [_source_record(dataset) for dataset in ordered],
            }
            (building_destination / "DFC_TRAINING_COMPILATION.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            # Reload from disk before promotion so a broken aggregation never
            # becomes visible as a launch target.
            with _hub_offline():
                from lerobot.datasets.lerobot_dataset import LeRobotDataset

                checked = LeRobotDataset(
                    compiled_repo_id,
                    root=building_destination,
                )
                if int(checked.meta.total_episodes) != sum(
                    dataset.num_episodes for dataset in ordered
                ):
                    raise RuntimeError("could not validate the compiled dataset")
            os.replace(building_root, snapshot_root)
        except BaseException:
            shutil.rmtree(building_root, ignore_errors=True)
            raise

    return _dataset_info(compiled_repo_id, destination)
