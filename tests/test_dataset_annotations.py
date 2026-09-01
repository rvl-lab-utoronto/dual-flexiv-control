"""Canonical OopsieData annotations and DFC sidecar persistence."""

from __future__ import annotations

import pytest

from dual_flexiv_control.collection import read_dataset_metadata
from dual_flexiv_control.collection import set_episode_annotation
from dual_flexiv_control.collection import write_dataset_metadata
from dual_flexiv_control.datasets import normalize_oopsie_annotation
from dual_flexiv_control.datasets import oopsie_annotation_attrs
from dual_flexiv_control.datasets import read_oopsie_annotation_attrs


def test_oopsie_annotation_normalization_matches_conditional_form_fields():
    annotation = normalize_oopsie_annotation(
        {
            "outcome": "success",
            "episode_description": "This hidden value must not survive.",
            "failure_category": ["collision"],
            "severity": "catastrophic",
            "additional_notes": "Reviewed twice.",
        },
        annotated_at="2026-08-31T12:00:00+00:00",
    )

    assert annotation == {
        "schema": "oopsie_failure_taxonomy_v2",
        "source": "human",
        "annotated_at": "2026-08-31T12:00:00+00:00",
        "outcome": "success",
        "episode_description": "",
        "failure_category": [],
        "severity": "",
        "additional_notes": "Reviewed twice.",
    }


def test_oopsie_annotation_normalization_rejects_unknown_taxonomy_values():
    with pytest.raises(ValueError, match="unrecognized failure_category"):
        normalize_oopsie_annotation(
            {
                "outcome": "failure",
                "failure_category": ["mystery"],
                "severity": "low",
            }
        )


def test_episode_annotation_merge_preserves_provenance_and_other_users(tmp_path):
    dataset = tmp_path / "dataset"
    write_dataset_metadata(
        dataset,
        {
            "schema_version": 1,
            "kind": "eval",
            "dataset": {"task": {"name": "pick"}},
            "episodes": {
                "3": {
                    "recorded_at": "2026-08-31T11:00:00+00:00",
                    "metrics": {"success": False},
                }
            },
        },
    )
    first = oopsie_annotation_attrs(
        {"outcome": "success"},
        annotated_at="2026-08-31T12:00:00+00:00",
    )
    second = oopsie_annotation_attrs(
        {
            "outcome": "failure",
            "episode_description": "Dropped before placement.",
            "failure_category": ["manipulation"],
            "severity": "low",
        },
        annotated_at="2026-08-31T12:01:00+00:00",
    )

    set_episode_annotation(
        dataset,
        3,
        annotator="kutyash",
        annotation_attrs=first,
        kind="eval",
    )
    set_episode_annotation(
        dataset,
        3,
        annotator="qtcc",
        annotation_attrs=second,
        kind="eval",
    )

    metadata = read_dataset_metadata(dataset)
    episode = metadata["episodes"]["3"]
    assert episode["recorded_at"] == "2026-08-31T11:00:00+00:00"
    assert episode["metrics"] == {"success": False}
    assert episode["episode_annotations"] == {
        "kutyash": first,
        "qtcc": second,
    }
    assert read_oopsie_annotation_attrs(first)["outcome"] == "success"


def test_episode_annotation_can_initialize_a_legacy_dataset_sidecar(tmp_path):
    dataset = tmp_path / "legacy"
    annotation = oopsie_annotation_attrs(
        {"outcome": "success_suboptimal", "episode_description": "Slow grasp."},
        annotated_at="2026-08-31T12:00:00+00:00",
    )

    set_episode_annotation(
        dataset,
        0,
        annotator="kutyash",
        annotation_attrs=annotation,
        kind="collection",
    )

    metadata = read_dataset_metadata(dataset)
    assert metadata["kind"] == "collection"
    assert metadata["episodes"]["0"]["episode_annotations"]["kutyash"] == annotation


def test_native_attrs_match_oopsiedata_physical_annotation_structure():
    attrs = oopsie_annotation_attrs(
        {
            "outcome": "failure",
            "episode_description": "Dropped the object.",
            "failure_category": ["grasp"],
            "severity": "low",
        },
        annotated_at="2026-08-31T12:00:00+00:00",
    )

    assert set(attrs) == {
        "schema",
        "source",
        "timestamp",
        "episode_description",
        "taxonomy_schema",
        "additional_notes",
        "success",
        "taxonomy",
    }
    assert attrs["success"] == 0.0
    assert attrs["taxonomy_schema"] == "oopsiedata_taxonomy_schema_v2"
