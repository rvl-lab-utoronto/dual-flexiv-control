"""LeRobot source adapter for the common episode model."""

from __future__ import annotations

import contextlib
import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from ..collection.dataset_metadata import read_dataset_metadata
from .model import EpisodeAsset
from .model import EpisodeData
from .model import EpisodeRef


@contextlib.contextmanager
def _hub_offline():
    """Prevent a malformed local reference from falling back to the Hub."""
    names = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")
    saved = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _memory_value(value: Any) -> Any:
    """Detach source-owned containers while retaining values and structure."""
    # Torch is optional.  Duck typing keeps this module importable without it.
    detach = getattr(value, "detach", None)
    if callable(detach):
        tensor = detach()
        cpu = getattr(tensor, "cpu", None)
        if callable(cpu):
            tensor = cpu()
        numpy = getattr(tensor, "numpy", None)
        if callable(numpy):
            return np.array(numpy(), copy=True)
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if isinstance(value, np.generic):
        return value.copy()
    if isinstance(value, Mapping):
        return {str(key): _memory_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_memory_value(item) for item in value)
    if isinstance(value, list):
        return [_memory_value(item) for item in value]
    return copy.deepcopy(value)


class LeRobotEpisodeReader:
    """Materialize local LeRobot episodes without dropping source columns."""

    format_name = "lerobot"

    def __init__(self, *, decode_videos: bool = True) -> None:
        self.decode_videos = bool(decode_videos)

    def read_episode(self, ref: EpisodeRef) -> EpisodeData:
        if not isinstance(ref, EpisodeRef):
            raise TypeError("ref must be an EpisodeRef")
        info_path = ref.dataset_path / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(
                f"LeRobot dataset {ref.repo_id!r} has no metadata at {info_path}"
            )

        with _hub_offline():
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            dataset = LeRobotDataset(ref.repo_id, root=ref.dataset_path)
            try:
                native_episode = dataset.meta.episodes[ref.episode_index]
            except (IndexError, KeyError) as exc:
                raise IndexError(
                    f"episode {ref.episode_index} does not exist in {ref.repo_id!r}"
                ) from exc
            episode_row = dict(native_episode)
            lo = int(episode_row["dataset_from_index"])
            hi = int(episode_row["dataset_to_index"])
            if lo < 0 or hi < lo:
                raise ValueError(
                    f"episode {ref.label} has invalid frame range [{lo}, {hi})"
                )
            features = copy.deepcopy(dict(dataset.meta.features))
            source = dataset if self.decode_videos else dataset.hf_dataset
            frames = tuple(
                {str(key): _memory_value(value) for key, value in source[index].items()}
                for index in range(lo, hi)
            )
            assets: dict[str, EpisodeAsset] = {}
            for key, feature in features.items():
                if feature.get("dtype") != "video":
                    continue
                relative = Path(
                    dataset.meta.get_video_file_path(ref.episode_index, key)
                )
                path = relative if relative.is_absolute() else ref.dataset_path / relative
                path = path.resolve(strict=True)
                assets[key] = EpisodeAsset(
                    key=key,
                    path=path,
                    media_type="video/mp4",
                    metadata={"feature": copy.deepcopy(feature)},
                )
            info = copy.deepcopy(dict(getattr(dataset.meta, "info", {}) or {}))
            fps = float(dataset.meta.fps)

        dfc = read_dataset_metadata(ref.dataset_path)
        annotations = (dfc.get("episodes", {}) or {}).get(
            str(ref.episode_index), {}
        )
        return EpisodeData(
            ref=ref,
            fps=fps,
            features=features,
            frames=frames,
            tasks=tuple(str(task) for task in (episode_row.get("tasks") or ())),
            metadata=copy.deepcopy(dict(annotations)),
            source_metadata={
                "format": self.format_name,
                "dataset": info,
                "episode": _memory_value(episode_row),
                "dfc_dataset": {
                    key: copy.deepcopy(value)
                    for key, value in dfc.items()
                    if key != "episodes"
                },
            },
            assets=assets,
        )
