"""Format-neutral conversion orchestration."""

from __future__ import annotations

from dataclasses import replace

import pytest

from dual_flexiv_control.datasets import EpisodeData
from dual_flexiv_control.datasets import EpisodeRef
from dual_flexiv_control.datasets import convert_episodes


class Reader:
    format_name = "source"

    def __init__(self, frames=2):
        self.frames = frames
        self.read = []

    def read_episode(self, ref):
        self.read.append(ref)
        return EpisodeData(
            ref=ref,
            fps=10,
            features={"value": {"dtype": "float32", "shape": [1]}},
            frames=tuple({"value": [i]} for i in range(self.frames)),
        )


class Sink:
    format_name = "target"

    def __init__(self, output, *, fail=False):
        self.output = output
        self.fail = fail
        self.episodes = []
        self.finalized = False
        self.aborted = False

    def write_episode(self, episode):
        if self.fail:
            raise RuntimeError("write failed")
        self.episodes.append(episode)

    def finalize(self):
        self.finalized = True
        return self.output

    def abort(self):
        self.aborted = True


def _refs(tmp_path):
    return [
        EpisodeRef(tmp_path / "dataset", "dfc/source", 0),
        EpisodeRef(tmp_path / "dataset", "dfc/source", 1),
    ]


def test_convert_episodes_runs_ordered_pipeline_and_reports_summary(tmp_path):
    reader = Reader()
    sink = Sink(tmp_path / "converted")

    def annotate(episode):
        return replace(episode, metadata={"converted": True})

    refs = _refs(tmp_path)
    summary = convert_episodes(
        refs, reader=reader, sink=sink, transforms=[annotate]
    )

    assert reader.read == refs
    assert [episode.ref for episode in sink.episodes] == refs
    assert all(episode.metadata == {"converted": True} for episode in sink.episodes)
    assert sink.finalized and not sink.aborted
    assert summary.source_format == "source"
    assert summary.target_format == "target"
    assert summary.output_path == tmp_path / "converted"
    assert summary.episodes == tuple(refs)
    assert summary.frame_count == 4


def test_convert_episodes_aborts_sink_without_masking_failure(tmp_path):
    sink = Sink(tmp_path / "converted", fail=True)
    with pytest.raises(RuntimeError, match="write failed"):
        convert_episodes(_refs(tmp_path), reader=Reader(), sink=sink)
    assert sink.aborted and not sink.finalized


def test_convert_episodes_rejects_empty_and_duplicate_refs(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        convert_episodes([], reader=Reader(), sink=Sink(tmp_path))
    ref = _refs(tmp_path)[0]
    with pytest.raises(ValueError, match="duplicate"):
        convert_episodes([ref, ref], reader=Reader(), sink=Sink(tmp_path))


def test_convert_episodes_rejects_wrong_reader_identity(tmp_path):
    requested = _refs(tmp_path)[0]

    class WrongReader(Reader):
        def read_episode(self, ref):
            return super().read_episode(
                EpisodeRef(ref.dataset_path, ref.repo_id, ref.episode_index + 1)
            )

    sink = Sink(tmp_path / "converted")
    with pytest.raises(ValueError, match="reader returned"):
        convert_episodes([requested], reader=WrongReader(), sink=sink)
    assert sink.aborted


def test_convert_episodes_rejects_transform_identity_change(tmp_path):
    requested = _refs(tmp_path)[0]

    def wrong_identity(episode):
        return replace(
            episode,
            ref=EpisodeRef(
                episode.ref.dataset_path,
                episode.ref.repo_id,
                episode.ref.episode_index + 1,
            ),
        )

    sink = Sink(tmp_path / "converted")
    with pytest.raises(ValueError, match="preserve EpisodeRef"):
        convert_episodes(
            [requested], reader=Reader(), sink=sink, transforms=[wrong_identity]
        )
    assert sink.aborted
