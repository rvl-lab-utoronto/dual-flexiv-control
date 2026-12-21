"""Decision offers surface a bounded project index without loading simulator code."""
from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace

from dfc_skill_server.simulation_service import SimulationService


def service(directory, scope):
    return SimulationService(SimpleNamespace(directory=directory, fields={"profile": scope}), "test-image")


def test_offer_reports_recent_scoped_revisions_without_files_or_jobs(tmp_path):
    local = service(tmp_path, "local")
    other = service(tmp_path, "other")
    project = {"simulator.py": "raise AssertionError('never run this')", "scene.json": "private"}
    assert local.offer(False)["simulations"] == []
    for i in range(17):
        local.store.save(f"model{i}", project, "original")
    updated = local.store.save("model0", project, "new\nlayout " + "🪵" * 500, revision=1)
    other.store.save("model0", project, "other scope")
    other.store.save("model0", project, "other scope", revision=1)
    other.store.save("other", project, "unrelated")
    local.store.enqueue("model0", "codex", "private request", 2, None, b"snapshot")

    offer = service(tmp_path, "local").offer(True)
    assert offer["simulation_default"] == "jenga" and offer["simulations_truncated"] is True
    rows = offer["simulations"]
    assert len(rows) == 16 and {row["name"] for row in rows} == {"model0", *(f"model{i}" for i in range(2, 17))}
    first = rows[0]
    assert set(first) == {"name", "revision", "summary", "digest"}
    assert first["name"] == "model0" and first["revision"] == 2 and first["digest"] == updated["digest"]
    assert first["summary"].startswith("new layout") and first["summary"].endswith("…")
    assert len(first["summary"].encode()) <= 512
    assert "private" not in json.dumps(offer) and "other scope" not in json.dumps(offer)
    assert len(local.store.catalog()["simulations"]) == 17


def test_a_busy_mailbox_does_not_hide_projects_and_a_broken_store_is_reported(tmp_path):
    local = service(tmp_path, "local")
    local.store.save("model", {"simulator.py": "pass"}, "first")
    with closing(sqlite3.connect(local.store.path)) as db:
        db.execute("BEGIN EXCLUSIVE")
        # Projects are read from git, so a busy mailbox does not delay or hide them.
        assert [row["name"] for row in local.offer(False)["simulations"]] == ["model"]
    local.store.bank.repo.path.joinpath("objects").rename(tmp_path / "gone")
    offer = local.offer(False)
    assert offer["simulations_unavailable"] is True
    assert offer["simulation_default"] is None
