"""Eval outcome tracking: exact-policy aggregation, shared labels, SQLite catalog."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from dual_flexiv_control.collection import evaluation_catalog
from dual_flexiv_control.collection.dataset_metadata import write_dataset_metadata
from dual_flexiv_control.dashboard import evaluation


def _episode(policy_id, success=None, annotation=None):
    metadata = {
        "policy": {"name": "same-display-name", "server": {
            "policy_artifact": {"artifact_id": policy_id},
        }},
        "metrics": {} if success is None else {"success": success},
    }
    if annotation:
        from dual_flexiv_control.datasets import oopsie_annotation_attrs
        metadata["episode_annotations"] = {
            "operator": oopsie_annotation_attrs({"outcome": annotation}),
        }
    return SimpleNamespace(metadata=metadata)


def test_outcomes_group_exact_checkpoint_and_keep_unlabelled_out_of_rate(monkeypatch):
    datasets = [SimpleNamespace(
        kind=kind, repo_id=repo, num_episodes=len(episodes), metadata={}, episodes=episodes,
    ) for kind, repo, episodes in (
        ("eval", "dfc/task_a", [
            _episode("policy-a", True), _episode("policy-a", False),
            _episode("policy-a"), _episode("policy-b", True), _episode("", True),
        ]),
        ("eval", "dfc/task_b", [_episode("policy-a", False, "success_suboptimal")]),
        ("collection", "dfc/demos", [_episode("policy-a", True)]),
    )]
    monkeypatch.setattr(evaluation._storage, "list_episodes", lambda ds: ds.episodes)
    index = evaluation._policy_eval_summary_index(datasets, "operator")
    assert set(index) == {"policy-a", "policy-b"}
    first, second = index["policy-a"]
    assert (first.success, first.failure, first.unannotated) == (1, 1, 1)
    assert first.success_rate == 0.5
    # The human label outranks the quick metric for every viewer.
    assert second.success_rate == 1.0
    assert evaluation._policy_eval_summary_index(datasets)["policy-a"][1].success == 1
    assert index["policy-b"][0].total == 1
    figure = evaluation._policy_eval_figure(index["policy-a"])
    assert [trace.name for trace in figure.data] == ["Success", "Failure", "Unannotated"]
    assert [item.text for item in figure.layout.annotations] == ["SR 50%", "SR 100%"]


@pytest.mark.parametrize("viewer", ["operator", "other-user", ""])
def test_eval_rates_share_other_users_annotations_without_duplicate_counts(monkeypatch, viewer):
    from dual_flexiv_control.datasets import oopsie_annotation_attrs

    episode = _episode("policy-a", False, "success")
    episode.metadata["episode_annotations"]["another-annotator"] = oopsie_annotation_attrs(
        {"outcome": "success"}, annotated_at="2026-09-07T20:00:00+00:00",
    )
    dataset = SimpleNamespace(
        kind="eval", repo_id="dfc/task", num_episodes=1, metadata={}, episodes=[episode],
    )
    monkeypatch.setattr(evaluation._storage, "list_episodes", lambda ds: ds.episodes)
    [summary] = evaluation._policy_eval_summary_index([dataset], viewer)["policy-a"]
    assert (summary.total, summary.annotated, summary.success_rate) == (1, 1, 1.0)


def test_latest_annotation_wins_for_every_viewer_and_legacy_labels_are_shared():
    from dual_flexiv_control.datasets import oopsie_annotation_attrs

    episode = _episode("policy-a", True)
    episode.metadata["episode_annotations"] = {
        "first": oopsie_annotation_attrs(
            {"outcome": "success"}, annotated_at="2026-09-07T18:00:00Z",
        ),
        "second": oopsie_annotation_attrs(
            {"outcome": "failure"}, annotated_at="2026-09-07T15:00:00-04:00",
        ),
        "broken": {"taxonomy": "not valid annotation data"},
    }
    for viewer in ("first", "second", "new-user", ""):
        assert evaluation._eval_episode_outcome_bucket(episode.metadata, viewer) == "failure"
    legacy = {"annotations": {"oopsie": {"old-user": {
        "outcome": "success", "annotated_at": "2026-09-07T12:00:00Z",
    }}}}
    assert evaluation._eval_episode_outcome_bucket(legacy, "new-user") == "success"


def test_eval_metric_remains_fallback_when_no_valid_human_annotation_exists():
    metadata = {"metrics": {"success": False}, "episode_annotations": {"broken": {}}}
    assert evaluation._eval_episode_outcome_bucket(metadata, "any-user") == "failure"
    assert evaluation._eval_episode_outcome_bucket({}, "any-user") == "unannotated"


def test_episodes_without_recorded_conditions_are_nominal():
    assert evaluation._eval_episode_conditions({}, {}) == (("nominal",), "Nominal", False)
    recorded = {"rollout": {"conditions": [{"name": "dim_light"}]}}
    assert evaluation._eval_episode_conditions(recorded, {})[0] == ("dim_light",)


def _catalog_dataset(root: Path, episodes: dict[str, dict]):
    path = root / "dfc" / "replug_eval_policy-a"
    metadata = {
        "schema_version": 1,
        "kind": "eval",
        "dataset": {"task": {"name": "replug"}},
        "episodes": episodes,
    }
    write_dataset_metadata(path, metadata)
    return SimpleNamespace(
        kind="eval", repo_id="dfc/replug_eval_policy-a", path=str(path),
        num_episodes=len(episodes), metadata=metadata,
    )


def _sidecar_episode(success, backend="openpi"):
    return {
        "run_id": "run",
        "task": {"name": "replug"},
        "policy": {"name": "policy-a", "kind": "remote", "server": {
            "serving_backend": backend,
            "policy_artifact": {"artifact_id": "policy-a"},
        }},
        "rollout": {"completed": True},
        "metrics": {} if success is None else {"success": success},
    }


def test_catalog_backfills_sidecars_and_summaries_come_from_sql(tmp_path, monkeypatch):
    dataset = _catalog_dataset(tmp_path, {
        "0": _sidecar_episode(True),
        "1": _sidecar_episode(False),
        "2": _sidecar_episode(None, backend="cosmos"),
    })
    monkeypatch.setattr(evaluation._storage, "collection_root", lambda: str(tmp_path))
    monkeypatch.setattr(
        evaluation._storage, "list_episodes",
        lambda _dataset: (_ for _ in ()).throw(
            AssertionError("the SQL path must not read LeRobot episode tables")
        ),
    )
    rows = evaluation._policy_eval_summary_index([dataset])["policy-a"]
    assert {
        row.serving_backend: (row.success, row.failure, row.unannotated) for row in rows
    } == {"openpi": (1, 1, 0), "cosmos": (0, 0, 1)}
    by_backend = {row.serving_backend: row for row in rows}
    assert (by_backend["openpi"].success, by_backend["openpi"].failure) == (1, 1)
    assert by_backend["cosmos"].engine_label == "Cosmos"
    assert evaluation_catalog.catalog_path(tmp_path).is_file()
    with sqlite3.connect(evaluation_catalog.catalog_path(tmp_path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM eval_episodes").fetchone()[0] == 3

    # An unchanged sidecar is never reparsed.
    monkeypatch.setattr(
        evaluation, "read_dataset_metadata",
        lambda _path: (_ for _ in ()).throw(AssertionError("reparsed")),
    )
    assert len(evaluation._policy_eval_summary_index([dataset])["policy-a"]) == 2
