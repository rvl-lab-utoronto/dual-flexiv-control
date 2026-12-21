"""Scoped simulation projects and worker leases, without Docker or model calls."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
import sqlite3

import pytest

from dfc_skill_server import simulation_store
from dfc_skill_server.simulation_store import SimulationStore

FILES = {"simulator.py": "raise AssertionError('never run in the host')", "parts.json": '["é"]'}


@pytest.fixture
def store(tmp_path):
    return SimulationStore(tmp_path / "private", {"profile": "sorting"})


def enqueue(store, *, token="", agent="codex", revision=None, instruction="test", **kwargs):
    return store.enqueue("sorting", agent, instruction, revision, "empty" if revision is None else None,
                         b"frozen", token=token, **kwargs)["job_id"]


def test_reopen_and_inspect_pinned_sources(store):
    first = store.save("sorting", FILES, "first")
    second = store.save("sorting", {"simulator.py": "pass"}, "changed", 1)
    assert first["digest"] != second["digest"]
    reopened = SimulationStore(store.directory, store.fields)
    assert reopened.get("sorting", 1) == dict(first, files=FILES)
    assert reopened.inspect("sorting", 1, "parts.json") == dict(first, files=sorted(FILES), source='["é"]')
    assert reopened.inspect("sorting") == dict(second, files=["simulator.py"])
    assert reopened.catalog()["simulations"] == [{k: v for k, v in second.items() if k != "ok"}]
    with pytest.raises(ValueError, match="unknown"):
        reopened.inspect("sorting", filename="parts.json")
    other = SimulationStore(store.directory, {"profile": "other"})
    assert other.catalog()["simulations"] == []
    with pytest.raises(ValueError, match="unknown"):
        other.get("sorting")
    assert other.save("sorting", FILES, "another profile")["revision"] == 1
    for rev in (None, 0, 1, True, 2.0, -2, "2", 3):
        with pytest.raises(ValueError, match="revision"):
            store.save("sorting", FILES, "blind or stale", rev)
    assert store.get("sorting")["revision"] == 2


def test_invalid_or_tampered_projects(store):
    for bad_name in ("", "../sorting", "bad\n", "_private", "2", "x" * 65, 1):
        with pytest.raises(ValueError, match="name"):
            store.save(bad_name, FILES, "first")
    for files in ({}, {"simulator.py": ""}, {**FILES, "../escape.py": ""}):
        with pytest.raises(ValueError):
            store.save("sorting", files, "test")
    with pytest.raises(ValueError, match="summary"):
        store.save("sorting", FILES, "é" * 2049)
    store.save("sorting", FILES, "first")
    with store.bank.write() as draft:  # A commit made outside the store that leaves the digest behind.
        draft.write("simulations/sorting/simulator.py", "altered")
        draft.commit("tamper")
    with pytest.raises(ValueError, match="digest"):
        store.get("sorting")
    store.directory.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        store.catalog()


def test_guard_decline_rolls_back_both_writes(store):
    @contextmanager
    def expired():
        raise ValueError("expired")
        yield

    with pytest.raises(ValueError, match="expired"):
        store.save("sorting", FILES, "first", commit_guard=expired)
    with pytest.raises(ValueError, match="expired"):
        enqueue(store, token="once", commit_guard=expired)
    assert store.catalog() == {"ok": True, "simulations": [], "jobs": []}
    assert store.claim(("codex",), token="once") is None
    assert enqueue(store, token="once")


def test_scoped_mailbox_and_one_use_worker_lease(store):
    worker = SimulationStore(store.directory, None)
    job_id = enqueue(store, token="slot")
    assert store.job(job_id)["status"] == "queued"
    assert worker.catalog()["jobs"] == []
    with pytest.raises(ValueError, match="unknown"):
        worker.job(job_id)
    with pytest.raises(ValueError, match="inactive"):
        store.finish(job_id, summary="too early")
    with pytest.raises(ValueError, match="already"):
        enqueue(worker, token="slot")
    assert worker.claim(("fable",), token="slot") is None
    assert worker.claim(("codex",), token="previous") is None
    assert worker.claim(("codex",)) is None
    with ThreadPoolExecutor(2) as executor:
        attempts = list(executor.map(lambda _: worker.claim(("codex",), token="slot"), range(2)))
    assert attempts.count(None) == 1
    claimed = next(job for job in attempts if job)
    assert claimed == dict(scope=store.scope, fields=store.fields, job_id=job_id, name="sorting", revision=None,
                           agent="codex", template="empty", instruction="test", snapshot=b"frozen")
    assert store.job(job_id)["status"] == "running"
    with pytest.raises(ValueError, match="inactive"):
        worker.finish(job_id, files=FILES, summary="wrong scope")
    completed = store.finish(job_id, files=FILES, summary="created", diagnostics={"contacts": 3})
    assert completed == SimulationStore(store.directory, store.fields).job(job_id)
    assert completed["revision"] == 1 and completed["status"] == "completed"
    assert completed["diagnostics"] == {"contacts": 3}
    assert store.get("sorting", completed["revision"])["files"] == FILES
    for public in (store.catalog()["jobs"][0], completed):
        assert not ({"scope", "token", "instruction", "snapshot", "files"} & public.keys())
    with pytest.raises(ValueError, match="inactive"):
        store.finish(job_id, files=FILES, summary="double finish")
    with pytest.raises(ValueError, match="already"):
        enqueue(store, token="slot", revision=1)
    assert worker.history("sorting") == []
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone() == (0,)


def test_followups_bound_history_and_stale_edit(store):
    store.save("sorting", FILES, "first")
    with pytest.raises(ValueError, match="revision"):
        enqueue(store)
    for i in range(6):
        job_id = enqueue(store, revision=1, agent="fable", instruction=f"question{i}")
        assert store.claim(("codex", "fable"))["revision"] == 1
        reply = store.finish(job_id, summary=f"answer{i}")
        assert reply["revision"] == 1
    late = enqueue(store, revision=1)
    store.claim(("codex",))
    latest = store.save("sorting", {"simulator.py": "pass"}, "changed", 1)
    failed = store.finish(late, files=FILES, summary="conflicting edit")
    assert failed["status"] == "failed" and failed["revision"] is None
    assert "requires revision 2" in failed["error"]
    assert store.get("sorting")["digest"] == latest["digest"]
    assert store.history("sorting") == [
        {"instruction": f"question{i}", "summary": f"answer{i}"} for i in range(2, 6)
    ]


def test_queue_bounds_failure_and_timeouts_release_snapshots(store, monkeypatch):
    now = 10_000
    monkeypatch.setattr(simulation_store.time, "time", lambda: now)
    monkeypatch.setattr(simulation_store, "_MAX_SNAPSHOT", 4)
    with pytest.raises(ValueError, match="snapshot"):
        enqueue(store)
    monkeypatch.setattr(simulation_store, "_MAX_SNAPSHOT", 6)
    with pytest.raises(ValueError, match="instruction"):
        enqueue(store, instruction="é" * 4097)
    failed, running, queued = [enqueue(store) for _ in range(3)]
    separate = SimulationStore(store.directory, {"profile": "other"})
    with pytest.raises(ValueError, match="full"):
        enqueue(separate)
    assert store.claim(("codex",))["job_id"] == failed
    assert store.finish(failed, error="worker failed")["error"] == "worker failed"
    assert store.claim(("codex",))["job_id"] == running
    now += simulation_store._QUEUE_TIMEOUT + 1
    assert store.claim(("codex",)) is None
    assert store.job(queued)["status"] == "failed"
    assert store.job(running)["status"] == "running"
    now += simulation_store._RUN_TIMEOUT
    assert store.finish(running, summary="late", files=FILES)["status"] == "failed"
    assert store.catalog()["simulations"] == []
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM snapshots").fetchone() == (0,)
