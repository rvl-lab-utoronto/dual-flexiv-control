"""Atomic, read-only export of selected episodes as a valid LeRobot dataset."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

from ..collection.dataset_metadata import read_dataset_metadata
from ..collection.dataset_metadata import remap_episode_metadata
from ..collection.dataset_metadata import write_dataset_metadata
from .lerobot import _hub_offline
from .model import EpisodeRef


def _copy_or_link(source: str, destination: str) -> str:
    """Hard-link immutable payloads when possible, falling back to a copy."""
    try:
        os.link(source, destination)
        return destination
    except OSError:
        return shutil.copy2(source, destination)


def export_lerobot_subset(
    refs: tuple[EpisodeRef, ...] | list[EpisodeRef],
    destination: str | os.PathLike[str],
) -> Path:
    """Write selected source episodes as a self-contained, reindexed dataset.

    The source is never modified. Episode order follows the original dataset,
    and ``DFC_EXPORT_MANIFEST.json`` records each original-to-exported index.
    """
    refs = tuple(refs)
    if not refs:
        raise ValueError("at least one episode reference is required")
    if any(not isinstance(ref, EpisodeRef) for ref in refs):
        raise TypeError("all refs must be EpisodeRef instances")
    first = refs[0]
    if any(
        ref.dataset_path != first.dataset_path or ref.repo_id != first.repo_id
        for ref in refs[1:]
    ):
        raise ValueError("a LeRobot subset export must come from one dataset")
    selected = sorted({ref.episode_index for ref in refs})
    if len(selected) != len(refs):
        raise ValueError("duplicate episode references are not allowed")

    destination = Path(destination).absolute()
    if destination.exists():
        raise FileExistsError(f"export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    building = destination.with_name(
        f".{destination.name}.building-{uuid.uuid4().hex}"
    )
    try:
        with _hub_offline():
            from lerobot.datasets import dataset_tools
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            source = LeRobotDataset(first.repo_id, root=first.dataset_path)
            total = int(source.meta.total_episodes)
            invalid = [index for index in selected if index < 0 or index >= total]
            if invalid:
                raise ValueError(f"invalid episode indices: {invalid}")
            discarded = [index for index in range(total) if index not in selected]
            if discarded:
                dataset_tools.delete_episodes(
                    source,
                    discarded,
                    output_dir=building,
                    repo_id=first.repo_id,
                )
            else:
                shutil.copytree(
                    first.dataset_path,
                    building,
                    copy_function=_copy_or_link,
                )

        dfc_metadata = read_dataset_metadata(first.dataset_path)
        if dfc_metadata:
            write_dataset_metadata(
                building,
                remap_episode_metadata(dfc_metadata, selected),
            )
        manifest = {
            "archive_format": "lerobot",
            "archive_version": 1,
            "source": {
                "dataset_path": str(first.dataset_path),
                "repo_id": first.repo_id,
            },
            "episodes": [
                {"source_index": old, "export_index": new}
                for new, old in enumerate(selected)
            ],
        }
        (building / "DFC_EXPORT_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n"
        )
        os.replace(building, destination)
    except BaseException:
        shutil.rmtree(building, ignore_errors=True)
        raise
    return destination
