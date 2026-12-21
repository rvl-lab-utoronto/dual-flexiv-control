"""Read the committed profile and an exact saved revision without starting a run."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from dfc_skill_server.server import Refused
from dual_flexiv_control import skill_bank
from test_skill_server import _commit, _git, repo, server  # noqa: F401 - local repository fixtures


PROFILE = {
    "task": "demo_task",
    "cameras": ["cam/static/left", "cam/static/right"],
    "arguments": {"layers": {"type": "int", "min": 1},
                  "blocks_per_layer": {"from": "literal", "value": 3}},
}
SOURCE = "/profiles/tower/designs/scan/source"


@pytest.fixture
def library(server):  # noqa: F811
    path = server.repo / "skills/profiles.json"
    path.write_text(json.dumps({"tower": PROFILE, "other": PROFILE}))
    _git(server.repo, "add", "skills")
    _commit(server.repo)
    server.agent_image = "test-worker"
    assert server.refresh()
    return server


def test_profile_source_uses_exact_committed_fields_and_never_launches(library):
    (library.repo / "skills/profiles.json").write_text('{"tower":{"summary":"uncommitted"}}')
    library.refresh()
    catalog = library.http("/catalog")[1]
    assert catalog["profile_inspection"] is True
    assert "blocks_per_layer" not in json.dumps(catalog)
    assert library.http("/profiles/tower/source") == (200, {
        "profile": "tower", "commit": catalog["library"]["commit"], "file": "skills/profiles.json",
        "source": json.dumps({"tower": PROFILE}, indent=2)})
    assert library.http("/profiles/wave/source")[0] == 404  # Native skill, separate endpoint.
    assert library.http("/skills/wave/source")[0] == 200
    assert library.http("/profiles/unknown/source")[0] == 404
    assert not library.rigs and library.current is None


def test_missing_storage_is_read_only(library):
    assert library.http("/profiles/tower/memories") == (200, {
        "profile": "tower", "commit": library.state.commit, "memories": []})
    assert library.http("/profiles/unknown/memories")[0] == 404
    assert library.http(SOURCE + "?revision=1")[0] == 404
    assert not (Path(library.runtime_dir) / "agent/designs").exists()


def test_memories_use_the_profile_scope_and_stay_out_of_polls(library):
    store = library._design_store("test_rig", library.resolve("tower", {"layers": 1}))
    saved = store.remember("previous", "Visible only for tower", launch_id="f" * 32)
    assert library.http("/profiles/tower/memories") == (200, {
        "profile": "tower", "commit": library.state.commit,
        "memories": [{**saved, "text": "Visible only for tower"}]})
    assert library.http("/profiles/other/memories")[1]["memories"] == []
    for route in ("/catalog", "/status", "/inspection"):
        assert "Visible only for tower" not in json.dumps(library.http(route))


def test_read_saved_sources_and_sequences_in_required_argument_profile(library):
    with pytest.raises(Refused, match="needs a value for layers"):
        library.resolve("tower", {})
    store = library._design_store("test_rig", library.resolve("tower", {"layers": 2}))
    first = store.save("scan", source='raise RuntimeError("opaque source")', summary="First")
    second = store.save("scan", revision=1, steps=["wave"], summary="Second")
    for record in (first, second):
        assert library.http(SOURCE + f"?revision={record['revision']}") == (200, {
            "profile": "tower", "commit": library.state.commit, **record})
    for route in ("/status", "/inspection"):
        summary = library.http(route)[1]
        assert summary["saved_skills"]["tower"]["scan"]["revision"] == 2
        assert "opaque source" not in json.dumps(summary)
    assert library.http(SOURCE.replace("tower", "other") + "?revision=1")[0] == 404
    library.agent_image = None
    assert library.http(SOURCE + "?revision=1")[0] == 404
    assert library.http("/profiles/tower/memories")[0] == 404
    library.agent_image = "test-worker"
    library.rig_default = "other_rig"
    assert library.http(SOURCE + "?revision=1")[0] == 404
    assert not library.rigs


def test_reject_bad_revisions_names_and_changed_content(library):
    store = library._design_store("test_rig", library.resolve("tower", {"layers": 1}))
    store.save("scan", source="first")
    for query in ("", "?revision=", "?revision=0", "?revision=-1", "?revision=1.0",
                  "?revision=1&revision=2", "?revision=1&revision=", "?revision=1%0A"):
        assert library.http(SOURCE + query)[0] == 400
    for name in ("_private", "wave", "hold", "..%2Fscan"):
        assert library.http(SOURCE.replace("scan", name) + "?revision=1")[0] == 404
    assert library.http(SOURCE + "?revision=2")[0] == 404
    with store.bank.write() as draft:  # A commit made outside the store that leaves the digest behind.
        draft.write("skills/scan.py", "changed")
        draft.commit("tamper")
    code, body = library.http(SOURCE + "?revision=1")
    assert code == 404 and "changed" not in str(body)


def test_unavailable_sequences_stay_hidden_after_a_catalog_change(library):
    store = library._design_store("test_rig", library.resolve("tower", {"layers": 1}))
    store.save("scan", steps=["wave"])
    store.save("other_scan", steps=["wave"])
    store.save("other_scan", source="new", revision=1)
    (library.repo / "skills/demo.py").unlink()
    _commit(library.repo)
    assert library.refresh()
    assert library.http(SOURCE + "?revision=1")[0] == 404
    other = SOURCE.replace("scan", "other_scan")
    assert library.http(other + "?revision=1")[0] == 404
    assert library.http(other + "?revision=2")[1]["source"] == "new"


def test_skill_bank_indexes_saved_revisions_across_tasks_on_one_rig(library):
    (library.repo / "skills/profiles.json").write_text(json.dumps({
        "tower": PROFILE, "layer": {**PROFILE, "task": "place_blocks"}}))
    _git(library.repo, "add", "skills")
    _commit(library.repo)
    assert library.refresh()
    tower = library.resolve("tower", {"layers": 3})
    layer = library.resolve("layer", {"layers": 1})
    local = library._design_store("test_rig", tower)
    foreign = library._design_store("test_rig", layer)
    library._design_store("different_rig", layer).save("hidden", source="different rig")
    local.save("align", source="local")
    foreign.save("align", source="foreign", summary="Square corners")
    foreign.save("align", source="updated", revision=1)
    foreign.save("pack", steps=["align", "align"])
    for i in range(7):
        foreign.save(f"scan{i}", source="unrequested")
    foreign.remember("note", "private note", launch_id="prior")
    foreign.apply_reflection([], launch_id="prior", previous=[], started=1,
                             summary="private review", experiment={
                                 "ended": 2, "episode": 9, "scores": {"correctness": 4},
                                 "skills": [{"name": "align", "revision": 1}]})
    bank = tower.skill_bank
    first = bank()
    assert len(first["skills"]) == first["next_offset"] == 8
    second = bank(offset=first["next_offset"])
    assert second["next_offset"] is None and len(second["skills"]) == 2
    rows = first["skills"] + second["skills"]
    assert len({(r["profile"], r["name"]) for r in rows}) == 10
    assert all(word not in str(rows) for word in ("hidden", "source", "steps", "private", "unrequested"))
    match, = bank(query="CORNERS")["skills"]
    assert match == rows[0] and match["name"] == "align" and match["revision"] == 2
    assert match["profile"] == "layer" and match["task"] == "place_blocks"
    assert match["last_reviewed_run"] == {"episode": 9, "revision": 1, "ended": 2, "scores": {"correctness": 4}}
    assert bank(query="place_blocks") == bank(profile="layer")
    assert bank(query="blocks corners")["skills"] == [match]
    assert bank(query="no match") == {"skills": [], "next_offset": None}
    assert bank(profile="layer", skill="align", revision=1)["source"] == "foreign"
    assert bank(profile="layer", skill="align")["source"] == "updated"
    brief = bank(profile="layer", skill="align", declaration_only=True)
    assert brief["declaration_origin"] == "inferred" and "source" not in brief
    assert bank(profile="layer", skill="pack")["steps"] == ["align", "align"]
    assert bank(profile="tower", skill="align")["source"] == "local"
    assert local.list().keys() == {"align"} and local.memories() == []
    assert not library.rigs
    for args in ({"profile": "absent"}, {"profile": "layer", "skill": "hidden"},
                 {"profile": "layer", "skill": "align", "revision": 3}):
        with pytest.raises(ValueError):
            bank(**args)
    with foreign.bank.write() as draft:
        draft.write("skills/align.py", "corrupt")
        draft.commit("tamper")
    with pytest.raises(ValueError, match="unavailable"):
        bank(profile="layer", skill="align")


def test_scope_names_the_bank_and_the_saved_list_follows_the_store_file(library):
    store = library._design_store("test_rig", library.resolve("tower", {"layers": 1}))
    code, body = library.http("/profiles/tower/scope")
    assert code == 200 and body["scope_sha256"] == store.scope.hex() and body["commit"] == library.state.commit
    assert {key: body["scope"][key] for key in ("rig", "profile", "task")} == {
        "rig": "test_rig", "profile": "tower", "task": "demo_task"}
    assert sorted(body["scope"]) == ["cameras", "profile", "rig", "sides", "task"]
    assert library.http("/profiles/other/scope")[1]["scope_sha256"] != store.scope.hex()
    assert library.http("/profiles/unknown/scope")[0] == 404
    store.save("scan", source="def run(robot): pass", summary="First")
    assert library.http("/status")[1]["saved_skills"]["tower"]["scan"]["revision"] == 1
    # Another process points the bank's branch at an empty history, as starting a task fresh does.
    skill_bank.start_fresh(Path(library.runtime_dir), store.fields, label="loop A")
    assert "tower" not in library.http("/status")[1]["saved_skills"]


def test_the_active_agent_profile_keys_the_bank_and_the_saved_list(library):
    from dual_flexiv_control import agent_profiles

    runtime = Path(library.runtime_dir)
    resolution = library.resolve("tower", {"layers": 1})
    outside = library._design_store("test_rig", resolution)
    outside.save("scan", source="def run(robot): pass", summary="Before profiles")
    assert library.http("/status")[1]["agent_profile"] is None
    (runtime / "agent").chmod(0o700)
    agent_profiles.create(runtime, "Astra", "astra63")
    agent_profiles.create(runtime, "Claude", "fable")
    status = library.http("/status")[1]
    assert status["agent_profile"] == {"id": "astra", "name": "Astra", "agent": "astra63"}
    assert "tower" not in status["saved_skills"]
    body = library.http("/profiles/tower/scope")[1]
    assert body["scope"]["agent_profile"] == "astra" and body["scope_sha256"] != outside.scope.hex()
    astra = library._design_store("test_rig", resolution)
    assert astra.scope.hex() == body["scope_sha256"]
    astra.save("place", source="def run(robot): pass", summary="Astra's")
    assert list(library.http("/status")[1]["saved_skills"]["tower"]) == ["place"]
    agent_profiles.activate(runtime, "claude")
    status = library.http("/status")[1]
    assert status["agent_profile"]["agent"] == "fable" and "tower" not in status["saved_skills"]
    # A broken file refuses the bank instead of falling back to the unnamed cluster.
    agent_profiles.path(runtime).write_text("{")
    status = library.http("/status")[1]
    assert status["agent_profile"] is None and "profiles.json" in status["agent_profile_error"]
    assert status["saved_skills"] == {} and library.http("/profiles/tower/scope")[0] != 200
