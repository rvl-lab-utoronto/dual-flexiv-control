"""OopsieData's native annotation payload and HDF5-attribute representation."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from datetime import timezone
from typing import Any


OOPSIE_OUTCOME_LABELS = {
    "success": "Success",
    "success_suboptimal": "Success, suboptimal execution",
    "success_side_effect": "Success, unwanted side-effect",
    "failure": "Failure",
}
OOPSIE_CATEGORY_LABELS = {
    "reaching": "Reaching (pre contact)",
    "grasp": "Grasp (at contact)",
    "manipulation": "Manipulation (post contact)",
    "sequencing_semantic": "Sequencing or semantic",
    "collision": "Collision",
    "hardware": "Hardware/mechanical issue",
    "not_attempted": "Task not attempted",
    "other": "Other",
}
OOPSIE_SEVERITY_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "catastrophic": "Catastrophic",
}
OOPSIE_OUTCOME_FIELDS = {
    "success": frozenset(),
    "success_suboptimal": frozenset({"episode_description"}),
    "success_side_effect": frozenset(
        {"episode_description", "failure_category", "severity"}
    ),
    "failure": frozenset(
        {"episode_description", "failure_category", "severity"}
    ),
}

_TEXT_LIMIT = 16_384


def _schema_api():
    """Load the optional official schema only when annotation is requested."""
    try:
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            ANNOTATION_SCHEMA_CURRENT,
        )
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            annotation_attrs_dict,
        )
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            FAILURE_CATEGORIES,
        )
        from oopsie_data_tools.annotation_tool.annotation_schema import OUTCOMES
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            read_annotation_attrs,
        )
        from oopsie_data_tools.annotation_tool.annotation_schema import SEVERITIES
        from oopsie_data_tools.annotation_tool.annotation_schema import (
            validate_annotation_vocabulary,
        )
        from oopsie_data_tools.utils.validation.annotation_completeness import (
            is_complete,
        )
    except ImportError as exc:
        raise RuntimeError(
            "OopsieData annotation requires oopsie-data-tools; install "
            "dual-flexiv-control[dashboard]"
        ) from exc
    return {
        "schema": ANNOTATION_SCHEMA_CURRENT,
        "annotation_attrs_dict": annotation_attrs_dict,
        "outcomes": tuple(OUTCOMES),
        "categories": tuple(FAILURE_CATEGORIES),
        "severities": tuple(SEVERITIES),
        "read_annotation_attrs": read_annotation_attrs,
        "validate": validate_annotation_vocabulary,
        "is_complete": is_complete,
    }


def _text(payload: Mapping[str, Any], key: str) -> str:
    value = str(payload.get(key, "") or "").strip()
    if len(value) > _TEXT_LIMIT:
        raise ValueError(f"{key} exceeds {_TEXT_LIMIT} characters")
    return value


def normalize_oopsie_annotation(
    payload: Mapping[str, Any],
    *,
    annotated_at: str | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize one annotation using Oopsie's current schema.

    Conditionally hidden fields are cleared exactly as the official web form
    does, preventing values from a previous outcome from surviving invisibly.
    """
    if not isinstance(payload, Mapping):
        raise TypeError("annotation payload must be a mapping")
    api = _schema_api()
    if set(OOPSIE_OUTCOME_LABELS) != set(api["outcomes"]):
        raise RuntimeError("DFC outcome labels are out of sync with OopsieData")
    if set(OOPSIE_CATEGORY_LABELS) != set(api["categories"]):
        raise RuntimeError("DFC failure-category labels are out of sync with OopsieData")
    if set(OOPSIE_SEVERITY_LABELS) != set(api["severities"]):
        raise RuntimeError("DFC severity labels are out of sync with OopsieData")

    outcome = str(payload.get("outcome", "") or "").strip().lower()
    raw_categories = payload.get("failure_category") or ()
    if isinstance(raw_categories, str):
        raw_categories = (raw_categories,)
    if not isinstance(raw_categories, (list, tuple, set, frozenset)):
        raise ValueError("failure_category must be a sequence")
    categories = []
    for value in raw_categories:
        category = str(value).strip().lower()
        if category and category not in categories:
            categories.append(category)

    visible = OOPSIE_OUTCOME_FIELDS.get(outcome, frozenset())
    normalized = {
        "outcome": outcome,
        "episode_description": (
            _text(payload, "episode_description")
            if "episode_description" in visible
            else ""
        ),
        "failure_category": (
            categories if "failure_category" in visible else []
        ),
        "severity": (
            str(payload.get("severity", "") or "").strip().lower()
            if "severity" in visible
            else ""
        ),
        "additional_notes": _text(payload, "additional_notes"),
    }
    error = api["validate"](normalized)
    if error:
        raise ValueError(error)

    timestamp = str(
        annotated_at
        or payload.get("annotated_at")
        or payload.get("timestamp")
        or datetime.now(timezone.utc).isoformat()
    ).strip()
    if not timestamp:
        raise ValueError("annotated_at must not be empty")
    return {
        "schema": api["schema"],
        "source": "human",
        "annotated_at": timestamp,
        **normalized,
    }


def oopsie_annotation_attrs(
    payload: Mapping[str, Any],
    *,
    annotated_at: str | None = None,
) -> dict[str, Any]:
    """Return the exact attrs stored on ``episode_annotations/<annotator>``.

    DFC's LeRobot source has no HDF5 group on which to place these values, so
    ``meta/dfc.json`` stores this mapping verbatim until an OopsieData HDF5 is
    materialized. No DFC-specific wrapper or alternate taxonomy is introduced.
    """
    annotation = normalize_oopsie_annotation(payload, annotated_at=annotated_at)
    attrs = _schema_api()["annotation_attrs_dict"](annotation)
    return {
        str(key): _json_attr_value(value)
        for key, value in attrs.items()
    }


def read_oopsie_annotation_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Decode native OopsieData group attrs into the official form payload."""
    if not isinstance(attrs, Mapping):
        raise TypeError("OopsieData annotation attrs must be a mapping")
    annotation = dict(_schema_api()["read_annotation_attrs"](attrs))
    error = _schema_api()["validate"](annotation)
    if error:
        raise ValueError(error)
    return annotation


def oopsie_annotation_is_complete(attrs: Mapping[str, Any]) -> bool:
    """Use OopsieData's own per-outcome completeness definition."""
    return bool(_schema_api()["is_complete"](read_oopsie_annotation_attrs(attrs)))


def _json_attr_value(value: Any) -> Any:
    """Detach numpy/HDF scalar values into JSON-compatible native values."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_attr_value(item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, tuple):
        return [_json_attr_value(item) for item in value]
    if isinstance(value, list):
        return [_json_attr_value(item) for item in value]
    return value
