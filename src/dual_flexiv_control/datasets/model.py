"""Source-neutral in-memory episode contracts.

These types deliberately contain no LeRobot, HDF5, dashboard, or robot SDK
imports.  A format adapter resolves an :class:`EpisodeRef` and returns an
:class:`EpisodeData`; converters can therefore operate on a stable contract
without coupling their target format to DFC's current recorder.
"""

from __future__ import annotations

import math
import operator
import os
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Mapping
from typing import Protocol
from typing import runtime_checkable


@dataclass(frozen=True, slots=True)
class EpisodeRef:
    """Stable identity of one committed episode in a local dataset.

    ``dataset_path`` is the absolute path to the dataset directory itself (the
    directory containing ``meta/``), not the parent recording root.  ``repo_id``
    retains the logical dataset identity because formats such as LeRobot use it
    independently of the physical path.
    """

    dataset_path: Path
    repo_id: str
    episode_index: int

    def __post_init__(self) -> None:
        path = Path(os.path.abspath(os.fspath(Path(self.dataset_path).expanduser())))
        repo_id = str(self.repo_id).replace("\\", "/")
        parts = repo_id.split("/")
        if not repo_id or repo_id.startswith("/") or any(
            part in {"", ".", ".."} for part in parts
        ):
            raise ValueError(
                "repo_id must be a non-empty relative path without empty, '.' or '..' parts"
            )
        try:
            episode_index = operator.index(self.episode_index)
        except TypeError as exc:
            raise TypeError("episode_index must be an integer") from exc
        if episode_index < 0:
            raise ValueError("episode_index must be non-negative")
        object.__setattr__(self, "dataset_path", path)
        object.__setattr__(self, "repo_id", "/".join(parts))
        object.__setattr__(self, "episode_index", int(episode_index))

    @classmethod
    def from_dataset(cls, dataset: Any, episode_index: int) -> "EpisodeRef":
        """Build a reference from any object exposing ``path`` and ``repo_id``."""
        try:
            path = dataset.path
            repo_id = dataset.repo_id
        except AttributeError as exc:
            raise TypeError("dataset must expose path and repo_id") from exc
        return cls(path, repo_id, episode_index)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "EpisodeRef":
        """Restore a reference persisted by :meth:`to_dict`."""
        try:
            return cls(
                value["dataset_path"],
                value["repo_id"],
                value["episode_index"],
            )
        except KeyError as exc:
            raise ValueError(f"episode reference is missing {exc.args[0]!r}") from exc

    @property
    def key(self) -> tuple[str, str, int]:
        """Hashable physical + logical identity suitable for caches and jobs."""
        return (str(self.dataset_path), self.repo_id, self.episode_index)

    @property
    def label(self) -> str:
        """Compact human-facing identity."""
        return f"{self.repo_id}#{self.episode_index}"

    def to_dict(self) -> dict[str, str | int]:
        """JSON-safe provenance payload."""
        return {
            "dataset_path": str(self.dataset_path),
            "repo_id": self.repo_id,
            "episode_index": self.episode_index,
        }


@dataclass(frozen=True, slots=True)
class EpisodeAsset:
    """External episode payload such as a finalized camera video."""

    key: str
    path: Path
    media_type: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        key = str(self.key)
        media_type = str(self.media_type)
        if not key:
            raise ValueError("asset key must not be empty")
        if not media_type:
            raise ValueError("asset media_type must not be empty")
        object.__setattr__(
            self,
            "path",
            Path(os.path.abspath(os.fspath(Path(self.path).expanduser()))),
        )
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "media_type", media_type)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class EpisodeData:
    """A source-neutral episode frame table plus external assets.

    Frames retain every source column.  Adapters may normalize container types
    (for example Torch tensors to NumPy arrays), but must not select, rename, or
    semantically transform fields; those operations belong in an explicit
    converter transform.

    ``metadata`` is DFC/application annotation for this episode.
    ``source_metadata`` preserves format-native dataset and episode metadata so
    a round-trip or specialized exporter does not lose information it understands.
    ``transform_history`` records explicit derived representations added after
    reading, including the parameters required to audit or reproduce them.
    """

    ref: EpisodeRef
    fps: float
    features: Mapping[str, Mapping[str, Any]]
    frames: tuple[Mapping[str, Any], ...]
    tasks: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    assets: Mapping[str, EpisodeAsset] = field(default_factory=dict)
    transform_history: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.ref, EpisodeRef):
            raise TypeError("ref must be an EpisodeRef")
        fps = float(self.fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be finite and positive")
        features = {
            str(name): dict(spec) for name, spec in dict(self.features).items()
        }
        if any(not isinstance(frame, Mapping) for frame in self.frames):
            raise TypeError("each frame must be a mapping")
        frames = tuple(dict(frame) for frame in self.frames)
        object.__setattr__(self, "fps", fps)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "tasks", tuple(str(task) for task in self.tasks))
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "source_metadata", dict(self.source_metadata))
        assets = dict(self.assets)
        if any(not isinstance(asset, EpisodeAsset) for asset in assets.values()):
            raise TypeError("each asset must be an EpisodeAsset")
        if any(str(key) != asset.key for key, asset in assets.items()):
            raise ValueError("asset mapping keys must match EpisodeAsset.key")
        object.__setattr__(self, "assets", assets)
        if any(not isinstance(item, Mapping) for item in self.transform_history):
            raise TypeError("each transform history item must be a mapping")
        object.__setattr__(
            self,
            "transform_history",
            tuple(dict(item) for item in self.transform_history),
        )

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps


@runtime_checkable
class EpisodeReader(Protocol):
    """A source-format adapter that materializes one referenced episode."""

    format_name: str

    def read_episode(self, ref: EpisodeRef) -> EpisodeData: ...
