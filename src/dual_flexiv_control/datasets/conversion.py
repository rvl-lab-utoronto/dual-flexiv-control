"""Format-neutral episode conversion orchestration.

Readers own source decoding, transforms own semantic mapping, and sinks own the
target format plus atomic destination handling.  This module deliberately has
no format registry: the eventual CLI will construct explicit built-in adapters
so importing DFC never imports optional HDF5/RLDS dependencies.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from typing import runtime_checkable

from .model import EpisodeData
from .model import EpisodeReader
from .model import EpisodeRef

log = logging.getLogger(__name__)

EpisodeTransform = Callable[[EpisodeData], EpisodeData]


@runtime_checkable
class EpisodeSink(Protocol):
    """Stateful target-format writer configured for one destination dataset."""

    format_name: str

    def write_episode(self, episode: EpisodeData) -> None: ...
    def finalize(self) -> str | os.PathLike[str]: ...
    def abort(self) -> None: ...


@dataclass(frozen=True, slots=True)
class ConversionSummary:
    """Completed conversion result suitable for CLI/dashboard reporting."""

    source_format: str
    target_format: str
    output_path: Path
    episodes: tuple[EpisodeRef, ...]
    frame_count: int


def convert_episodes(
    refs: Iterable[EpisodeRef],
    *,
    reader: EpisodeReader,
    sink: EpisodeSink,
    transforms: Iterable[EpisodeTransform] = (),
) -> ConversionSummary:
    """Convert referenced episodes in order and finalize the target once.

    A sink is responsible for writing into a temporary destination and promoting
    it atomically from ``finalize``.  On any read/transform/write/finalize error,
    ``abort`` is called best-effort and the original exception is preserved.
    """
    refs = tuple(refs)
    if not refs:
        raise ValueError("at least one episode reference is required")
    if any(not isinstance(ref, EpisodeRef) for ref in refs):
        raise TypeError("all refs must be EpisodeRef instances")
    keys = [ref.key for ref in refs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate episode references are not allowed")
    transforms = tuple(transforms)

    converted: list[EpisodeRef] = []
    frame_count = 0
    try:
        for ref in refs:
            episode = reader.read_episode(ref)
            if episode.ref != ref:
                raise ValueError(
                    f"reader returned {episode.ref.label} for requested {ref.label}"
                )
            for transform in transforms:
                episode = transform(episode)
                if not isinstance(episode, EpisodeData):
                    raise TypeError("episode transforms must return EpisodeData")
                if episode.ref != ref:
                    raise ValueError("episode transforms must preserve EpisodeRef identity")
            sink.write_episode(episode)
            converted.append(ref)
            frame_count += episode.frame_count
        output = Path(os.path.abspath(os.fspath(sink.finalize())))
    except BaseException:
        try:
            sink.abort()
        except Exception:  # noqa: BLE001 - preserve the conversion failure
            log.exception("converter sink abort failed")
        raise

    return ConversionSummary(
        source_format=str(reader.format_name),
        target_format=str(sink.format_name),
        output_path=output,
        episodes=tuple(converted),
        frame_count=frame_count,
    )
