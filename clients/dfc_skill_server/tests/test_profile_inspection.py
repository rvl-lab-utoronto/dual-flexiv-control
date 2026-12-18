"""Read the committed profile and an exact saved revision without starting a run."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3

import pytest

from dfc_skill_server.server import Refused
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
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE designs SET source = 'changed' WHERE name = 'scan'")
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
