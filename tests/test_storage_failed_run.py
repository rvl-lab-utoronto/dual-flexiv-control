"""The Storage tab shows a failed run's episode as one, with the reason."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui")

from dual_flexiv_control.dashboard.storage_panel import episode_details  # noqa: E402


def _episode(rollout: dict, metrics: dict | None = None):
    return SimpleNamespace(
        index=1, tasks=["take a block"], length=19, duration_s=1.3,
        recorded_at="2026-12-10T19:47:23+00:00",
        metadata={"policy": {"name": "skills", "control_kind": "qpos"},
                  "rollout": rollout, "metrics": metrics or {}},
    )


def test_a_failed_runs_episode_is_shown_as_one_with_its_reason():
    ds = SimpleNamespace(kind="eval", repo_id="dfc/wooden_jenga_sweep_eval_wooden_jenga_sweep")
    error = "StaleDataError: stream 'right/q': newest sample is 0.21s old [limit 0.2s]"
    text = episode_details(ds, _episode({"completed": False, "failed": True, "failure": error}),
                           "tester")
    assert ":red[Failed run · not a trial of the task · StaleDataError: stream 'right/q'" in text
    assert "(limit 0.2s)" in text  # brackets cannot end the red span early
    assert "success" not in text.split(":red[")[0]  # no automatic label
    plain = episode_details(ds, _episode({"completed": True, "failed": False}, {"success": True}),
                            "tester")
    assert "Failed run" not in plain and "success True" in plain
