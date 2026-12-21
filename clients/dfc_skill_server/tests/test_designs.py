"""Persistence, composition and concurrent edits without a rig or worker."""

from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing
import sqlite3
import stat
import threading

import pytest

from dfc_skill_server import designs
from dual_flexiv_control import skill_bank
from dfc_skill_server.designs import DesignStore

SCOPE = {"rig": "demo", "profile": "sorting"}
NATIVE = {"look", "stack"}


@pytest.fixture
def store(tmp_path):
    return DesignStore(tmp_path / "private", SCOPE, NATIVE)


def test_read_only_store_does_not_initialize_a_fresh_or_old_catalogue(tmp_path):
    folder = tmp_path / "private ?#"
    view = DesignStore(folder, SCOPE, NATIVE, read_only=True)
    assert view.list() == {} and view.memories() == []
    assert view.reflection_receipt("first") is None
    with pytest.raises(ValueError, match="read-only"):
        view.apply_reflection([], launch_id="first", previous=[], started=1)
    with pytest.raises(ValueError, match="unknown"):
        view.get("scan")
    with pytest.raises(ValueError, match="read-only"):
        view.save("scan", source="pass")
    with pytest.raises(ValueError, match="read-only"):
        view.remember("scan", "note", launch_id="first")
    assert not folder.exists()
    folder.mkdir(mode=0o700)
    assert not view.memories() and not view.path.exists()
    writer = DesignStore(folder, SCOPE, NATIVE)
    first = writer.save("scan", source="source")
    # A bank that has only ever saved a skill holds no notes or receipts file.
    before = writer.bank.repo.state()
    assert view.list() == writer.list() and view.get("scan") == first
    assert view.memories() == [] and view.reflection_receipt("first") is None
    assert writer.bank.repo.state() == before
    assert not DesignStore(folder, SCOPE, NATIVE).memories()
    folder.chmod(0o755)
    with pytest.raises(ValueError, match="private directory"):
        view.memories()


@pytest.mark.parametrize("field,replacement", [("source", "different"), ("steps", '["stack"]')])
def test_get_refuses_tampered_skill_content(store, field, replacement):
    store.save("scan", source="original")
    store.save("pair", steps=["look"])
    name = "scan" if field == "source" else "pair"
    with store.bank.write() as draft:  # A commit made outside the store that leaves the digest behind.
        if field == "source":
            draft.write("skills/scan.py", replacement)
        else:
            skills = draft.json("skills.json", {})
            skills[name]["steps"] = json.loads(replacement)
            draft.put("skills.json", skills)
        draft.commit("tamper")
    with pytest.raises(ValueError, match="digest mismatch"):
        store.get(name)


def test_memories_are_scoped_editable_bounded_and_separate_from_skills(store, tmp_path, monkeypatch):
    monkeypatch.setattr(designs, "_MAX_MEMORIES", 2)
    viewer = DesignStore(tmp_path / "private", SCOPE, NATIVE, read_only=True)
    assert viewer.memories() == []
    store.remember("scan", "old", launch_id="first")
    other = store.remember("look", "é" * 512, launch_id="first")
    with pytest.raises(ValueError, match="limit"):
        store.remember("third", "unavailable", launch_id="first")
    current = store.remember("scan", "raise Exception('opaque text')", launch_id="second")
    assert current["key"] == "scan" and current["launch_id"] == "second"
    assert current["updated_at"] >= other["updated_at"] > 0
    assert viewer.memories() == [{**current, "text": "raise Exception('opaque text')"},
                                 {**other, "text": "é" * 512}]
    assert viewer.list() == {}
    for key in ("rig", "profile"):
        separate = DesignStore(tmp_path / "private", {**SCOPE, key: "another"}, NATIVE)
        assert separate.memories() == []
        separate.remember("scan", "unrelated", launch_id="another")
    assert viewer.memories()[0]["launch_id"] == "second"


def _failure(**changes):
    return {"launch_id": "last", "t": 100, "error": "private error", "end_reason": "error",
            "decisions": [{"status": "accepted", "selected": "pick", "tools": ["remember"]}],
            "status": {"rejected": 1, "last_reject": "right: workspace gate: would come within 5 mm"},
            "attempts": [{"skill": "pick", "design_revision": 3, "start_row": 20, "end_row": 274,
                          "results": {"text": "private skill output"}}], **changes}


def test_review_capacity_is_separate_from_agent_notes(store):
    store.remember_review({"t": 5, "launch_id": "prior"}, "preliminary")
    with pytest.raises(ValueError, match="1024"):
        store.remember("lesson", "x" * 1025, launch_id="prior")
    with pytest.raises(ValueError, match="key"):
        store.remember("system.last_review", "replace", launch_id="prior")
    with pytest.raises(ValueError, match="oversized"):
        store.apply_reflection([], launch_id="prior", previous=[], started=1,
                               summary="界" * (designs._MAX_REVIEW_BYTES // 3 + 1))
    assert store.memories()[0]["text"] == "preliminary"
    assert store.reflection_receipt("prior") is None


def test_failure_is_scoped_read_only_and_never_uses_an_agent_slot(store, tmp_path):
    store.remember_failure(_failure())
    for i in range(16):
        store.remember(f"key{i}", "original", launch_id="first")
    with pytest.raises(ValueError, match="limit"):
        store.remember("another", "too many", launch_id="other")
    with pytest.raises(ValueError, match="key"):
        store.remember("system.last_failure", "edited", launch_id="other")
    viewer = DesignStore(tmp_path / "private", SCOPE, NATIVE, read_only=True)
    assert len(viewer.memories()) == 17
    assert not DesignStore(tmp_path / "private", {**SCOPE, "rig": "other"}, NATIVE).memories()
    with pytest.raises(ValueError, match="read-only"):
        viewer.remember_failure(_failure())
    note = viewer.memories()[-1]
    assert note["key"] == "system.last_failure" and note["launch_id"] == "last"
    assert "pick revision 3" in note["text"] and "254 command rows" in note["text"]
    assert "5 mm" in note["text"] and "private" not in note["text"]
    store.remember_failure(_failure(t=200, launch_id="new", status={}, error="StaleObservation: private"))
    store.remember_failure(_failure())
    assert len(viewer.memories()) == 17
    latest = viewer.memories()[-1]
    assert latest["launch_id"] == "new" and "stale" in latest["text"] and "private" not in latest["text"]


@pytest.mark.parametrize("changes", [
    {"dry_run": True}, {"attempts": []}, {"error": None}, {"end_reason": "stopped"},
    {"end_reason": "agent_exit"}, {"error": "cancelled by operator or agent"}, {"decisions": []},
    {"decisions": [{"status": "accepted", "tools": ["remember"]}, {"status": "accepted", "tools": []}]},
])
def test_no_failure_note_for_stops_normal_runs_and_unconsented_peers(store, changes):
    store.remember_failure(_failure(**changes))
    assert store.memories() == []


def test_reflection_corrects_notes_from_this_run_and_preserves_receipts(store):
    old = store.remember("table", "old reading", launch_id="past")
    store.remember("closed_gripper_tip_offset", "estimate", launch_id="run")
    snapshot = store.memories()
    notes = [{"key": "closed_gripper_tip_offset", "text": "corrected from measured geometry"},
             {"key": "table", "text": "updated reading"},
             {"key": "camera", "text": "new observation"},
             {"key": "clutter", "text": "another observation"}]
    receipts = store.apply_reflection(notes, launch_id="run", previous=snapshot, started=old["updated_at"])
    assert [r["key"] for r in receipts] == [n["key"] for n in notes]
    assert all(set(r) == {"key", "updated_at", "launch_id"} and r["launch_id"] == "run" for r in receipts)
    expected = {n["key"]: {**n, **r} for n, r in zip(notes, receipts)}
    assert {n["key"]: n for n in store.memories()} == expected

    store.remember("table", "later reading", launch_id="next")
    reopened = DesignStore(store.path.parent, SCOPE, NATIVE, read_only=True)
    assert reopened.reflection_receipt("run") == receipts
    assert store.apply_reflection(notes, launch_id="run", previous=snapshot, started=1) == receipts
    assert next(n for n in store.memories() if n["key"] == "table")["text"] == "later reading"
    other = DesignStore(store.path.parent, {**SCOPE, "profile": "other"}, NATIVE)
    assert other.reflection_receipt("run") is None


def test_empty_reflection_is_a_durable_noop(store):
    assert store.reflection_receipt("empty") is None
    assert store.apply_reflection([], launch_id="empty", previous=[], started=1) == []
    assert store.reflection_receipt("empty") == []
    assert store.apply_reflection([{"key": "unexpected", "text": "retry"}],
                                  launch_id="empty", previous=[], started=1) == []
    assert store.memories() == []


@pytest.mark.parametrize("change", [None, {"text": "different"}, {"launch_id": "another"}, {"updated_at": 1}])
def test_reflection_requires_exact_previous_note_and_rolls_back_whole_batch(store, change):
    row = store.remember("scan", "original", launch_id="past")
    original = store.memories()
    snapshot = [{**original[0], **change}] if change else []
    notes = [{"key": "fresh", "text": "new"}, {"key": "scan", "text": "correction"}]
    with pytest.raises(ValueError, match="changed"):
        store.apply_reflection(notes, launch_id="run", previous=snapshot, started=row["updated_at"])
    assert store.memories() == original and store.reflection_receipt("run") is None


def test_reflection_cannot_change_another_runs_newer_note_even_if_seen(store):
    store.remember("scan", "later measurement", launch_id="next")
    snapshot = store.memories()
    with pytest.raises(ValueError, match="another launch"):
        store.apply_reflection([{"key": "scan", "text": "old reading"}],
                               launch_id="run", previous=snapshot, started=1)
    assert store.memories() == snapshot and store.reflection_receipt("run") is None


@pytest.mark.parametrize("invalid", [
    [{"key": "system.last_failure", "text": "replace"}],
    [{"key": "a", "text": "invalid", "launch_id": "other"}],
    [{"key": "a", "text": "é" * 513}],
    [{"key": "a", "text": " "}],
    [{"key": "a", "text": "1"}, {"key": "a", "text": "2"}],
    [{"key": str(key), "text": "extra"} for key in "abcde"],
])
def test_reflection_rejects_invalid_batches_without_a_receipt(store, invalid):
    store.remember_failure(_failure())
    before = store.memories()
    with pytest.raises(ValueError):
        store.apply_reflection(invalid, launch_id="run", previous=before, started=150.)
    assert store.memories() == before and store.reflection_receipt("run") is None


def test_reflection_obeys_shared_agent_quota_without_displacing_any_note(store, monkeypatch):
    monkeypatch.setattr(designs, "_MAX_MEMORIES", 2)
    store.remember_failure(_failure())
    store.remember("scan", "initial", launch_id="run")
    previous = store.memories()
    notes = [{"key": "scan", "text": "corrected"}, {"key": "next", "text": "added"}]
    with pytest.raises(ValueError, match="limit"):
        store.apply_reflection([*notes, {"key": "overflow", "text": "extra"}],
                               launch_id="run", previous=previous, started=1)
    assert store.memories() == previous and store.reflection_receipt("run") is None
    store.apply_reflection(notes, launch_id="run", previous=previous, started=1)
    assert {r["key"] for r in store.memories()} == {"scan", "next", "system.last_failure"}


def test_reflection_cannot_commit_notes_without_receipt(store, monkeypatch):
    def refuse(self, ref, new, old):
        raise OSError("branch unavailable")

    # Notes, review and receipt are one commit: if the branch cannot move, none of them is saved.
    monkeypatch.setattr(skill_bank.Repo, "update", refuse)
    with pytest.raises(OSError, match="branch unavailable"):
        store.apply_reflection([{"key": "scan", "text": "new"}], launch_id="run", previous=[], started=1)
    assert store.memories() == [] and store.reflection_receipt("run") is None


def test_competing_reflections_only_commit_once_per_launch(store):
    barrier = threading.Barrier(2)

    def apply(key):
        barrier.wait(timeout=5)
        return store.apply_reflection([{"key": key, "text": "observation"}],
                                      launch_id="run", previous=[], started=1)

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(apply, ["left", "right"])
    assert first == second == store.reflection_receipt("run")
    assert store.memories() == [{**first[0], "text": "observation"}]


def test_source_is_opaque_and_revisions_persist(store, tmp_path):
    assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o700
    assert store.list() == {}
    source = "not even valid Python!\n"
    first = store.save("scan", source=source, summary="Inspect the scene")
    metadata = {"summary": "Inspect the scene", "revision": 1,
                "digest": hashlib.sha256(source.encode()).hexdigest()}
    assert first == {"name": "scan", "source": source, **metadata}
    assert store.list() == {"scan": metadata}
    second = store.save("scan", steps=["look", "stack"], revision=1)
    assert second == {"name": "scan", "steps": ["look", "stack"], "revision": 2,
                      "summary": "Inspect the scene",
                      "digest": hashlib.sha256(b'["look","stack"]').hexdigest()}
    reopened = DesignStore(tmp_path / "private", dict(reversed(SCOPE.items())), NATIVE)
    assert reopened.get("scan", revision=1) == first
    assert reopened.get("scan") == second
    assert reopened.list() == {"scan": {k: v for k, v in second.items() if k != "name"}}
    assert reopened.save("scan", source="pass", revision=2, summary="")["revision"] == 3
    assert store.get("scan", revision=2) == second
    assert store.get("scan")["summary"] == ""


@pytest.mark.parametrize("key", ["rig", "profile"])
def test_scope_does_not_leak_or_share_revisions(store, tmp_path, key):
    store.save("scan", source="old")
    other = DesignStore(tmp_path / "private", {**SCOPE, key: "other"}, NATIVE)
    assert not other.list()
    with pytest.raises(ValueError):
        other.get("scan")
    with pytest.raises(ValueError, match="unknown"):
        other.save("pair", steps=["look", "scan"])
    assert other.save("scan", source="new", revision=0)["revision"] == 1
    assert store.get("scan")["source"] == "old"


@pytest.mark.parametrize("name", ["", "look", "hold", "resume", "list", "class", "_x",
                                  "a/b", "../x", "a\n", 1, "12", "a" * 65])
def test_invalid_names(store, name):
    with pytest.raises(ValueError):
        store.save(name, source="pass")
    assert not store.list()


@pytest.mark.parametrize("kwargs", [
    {}, {"steps": [], "source": "pass"}, {"source": " "}, {"source": 1},
    {"source": "é" * (24 * 1024 + 1)}, {"steps": ["look"], "summary": "é" * 257},
    {"steps": []}, {"steps": ["look"] * 9}, {"steps": ("stack",)}, {"steps": ["resume"]},
    {"steps": ["hold"]}, {"steps": ["unknown"]}, {"steps": [42]}, {"steps": ["look", "new"]},
    {"source": "pass", "revision": -1}, {"source": "pass", "revision": False},
    {"source": "pass", "revision": 1}, {"source": "pass", "revision": 0.0},
], ids=lambda args: ",".join(args))
def test_invalid_definitions_never_commit(store, kwargs):
    with pytest.raises(ValueError):
        store.save("new", **kwargs)
    assert not store.list()


def test_no_blind_or_stale_overwrite(store):
    store.save("new", source="é" * (24 * 1024), summary="é" * 256)
    latest = store.save("new", source="draft", revision=1)
    for revision in (None, 0, 1, 3, True, "2", 2.0):
        with pytest.raises(ValueError, match="revision"):
            store.save("new", source="overwrite", revision=revision)
    assert store.get("new") == latest


def test_catalogue_change_does_not_redirect_a_sequence_or_block_unrelated_edits(store, tmp_path):
    store.save("scan", source="pass")
    store.save("pair", steps=["scan", "stack"])
    store.save("twice", steps=["pair", "pair"])
    changed = DesignStore(tmp_path / "private", SCOPE, {"look", "stack", "scan"})
    assert not changed.list()
    with pytest.raises(ValueError, match="reserved"):
        changed.save("scan", source="pass", revision=1)
    reduced = DesignStore(tmp_path / "private", SCOPE, {"look"})
    assert set(reduced.list()) == {"scan"}
    reduced.save("other", steps=["look"])
    assert set(store.list()) == {"scan", "pair", "twice", "other"}


def test_edit_checks_cycles_and_expansion_of_dependents(store):
    first = store.save("scan", steps=["look", "stack"])
    store.save("twice", steps=["scan", "scan"])
    store.save("four_times", steps=["twice", "twice"])
    with pytest.raises(ValueError, match="cycle"):
        store.save("scan", revision=1, steps=["four_times"])
    with pytest.raises(ValueError, match="expanded"):
        store.save("scan", revision=1, steps=["look", "stack", "look"])
    with pytest.raises(ValueError, match="expanded"):
        store.save("overflow", steps=["four_times", "look"])
    assert store.get("scan") == first
    assert "overflow" not in store.list()
    assert store.save("scan", source="pass", revision=1)["revision"] == 2


def test_bound_nesting_even_with_one_leaf(store):
    child = "look"
    for level in range(8):
        name = f"layer_{level}"
        store.save(name, steps=[child])
        child = name
    with pytest.raises(ValueError, match="nesting"):
        store.save("too_deep", steps=[child])


def test_quota_limits_names_and_revisions_but_keeps_history(store, monkeypatch):
    monkeypatch.setattr(designs, "_MAX_DESIGNS", 1)
    monkeypatch.setattr(designs, "_MAX_REVISIONS", 2)
    first = store.save("scan", source="one")
    with pytest.raises(ValueError, match="limit"):
        store.save("another", source="two")
    second = store.save("scan", source="two", revision=1)
    with pytest.raises(ValueError, match="limit"):
        store.save("scan", source="three", revision=2)
    assert store.get("scan") == second
    assert store.get("scan", revision=1) == first


def _edit(directory, barrier, source):
    store = DesignStore(directory, SCOPE, NATIVE)
    revision = store.get("scan")["revision"]
    barrier.wait(timeout=10)
    try:
        store.save("scan", source=source, revision=revision)
    except ValueError as exc:
        assert "requires revision 2" in str(exc)
        raise SystemExit(2) from None


def test_only_one_process_can_append_the_same_revision(store, tmp_path):
    store.save("scan", source="initial")
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    writers = [ctx.Process(target=_edit, args=(tmp_path / "private", barrier, source))
               for source in ("first", "second")]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join(timeout=15)
    assert sorted(w.exitcode for w in writers) == [0, 2]
    assert store.get("scan")["revision"] == 2
    assert store.get("scan")["source"] in ("first", "second")
