"""Resuming datasets whose earlier episodes predate full-rate recording."""

import pytest

from dual_flexiv_control.collection import dataset_metadata as metadata
from dual_flexiv_control.collection.full_rate import FullRateProprioSidecar


def test_resume_adds_full_rate_manifest_without_rewriting_episode_history(tmp_path):
    root = tmp_path / "eval"
    legacy = {"task": {"instruction": "reset"}, "live_visualization": {"streams": {}}}
    old = {"metrics": {"success": True}, "episode_annotations": {"user": {"tags": ["ok"]}}}
    metadata.initialize_dataset_metadata(root, kind="eval", dataset=legacy)
    metadata.add_episode_metadata(root, 0, old)

    manifest = FullRateProprioSidecar.dataset_manifest(15.)
    updated = metadata.initialize_dataset_metadata(
        root, kind="eval", dataset={"task": {"instruction": "changed"}, "full_rate_proprio": manifest}
    )
    assert updated["dataset"] == {**legacy, "full_rate_proprio": manifest}
    assert updated["episodes"] == {"0": old}
    assert metadata.read_dataset_metadata(root) == updated

    new = {"full_rate_proprio": {"path": "full_rate_proprio/episode_000001",
                                "streams": {"right/temperature": 14}}}
    metadata.add_episode_metadata(root, 1, new)
    saved = metadata.read_dataset_metadata(root)
    assert saved["episodes"] == {"0": old, "1": new}
    assert saved["dataset"] == updated["dataset"]


@pytest.mark.parametrize("existing", [{}, {"live_visualization": {"streams": {"old": {}}}}])
def test_resume_adds_depth_without_changing_existing_episodes(tmp_path, existing):
    metadata.initialize_dataset_metadata(tmp_path, kind="eval", dataset=existing)
    metadata.add_episode_metadata(tmp_path, 0, {"rollout": {"completed": True}})
    sidecar = {"format": "dfc.live_visualization.v2", "streams": {"cam/static/depth": {}}}
    live = {"streams": {}, "sidecar": sidecar}
    metadata.initialize_dataset_metadata(tmp_path, kind="eval", dataset={"live_visualization": live})
    saved = metadata.read_dataset_metadata(tmp_path)
    assert saved["dataset"]["live_visualization"] == {**existing.get("live_visualization", live), "sidecar": sidecar}
    assert saved["episodes"] == {"0": {"rollout": {"completed": True}}}


def test_resume_keeps_existing_manifest_and_does_not_rewrite_it(tmp_path, monkeypatch):
    root = tmp_path / "eval"
    dataset = {"full_rate_proprio": FullRateProprioSidecar.dataset_manifest(15.)}
    saved = metadata.initialize_dataset_metadata(root, kind="eval", dataset=dataset)
    monkeypatch.setattr(metadata, "write_dataset_metadata", lambda *_: pytest.fail("unexpected write"))
    for incoming in (dataset, None, {"full_rate_proprio": {"format": "other"}}):
        assert metadata.initialize_dataset_metadata(root, kind="eval", dataset=incoming) == saved


def test_incompatible_kind_cannot_add_manifest(tmp_path):
    root = tmp_path / "demo"
    saved = metadata.initialize_dataset_metadata(root, kind="collection")
    with pytest.raises(ValueError, match="collection"):
        metadata.initialize_dataset_metadata(
            root, kind="eval", dataset={"full_rate_proprio": FullRateProprioSidecar.dataset_manifest(15.)}
        )
    assert metadata.read_dataset_metadata(root) == saved
