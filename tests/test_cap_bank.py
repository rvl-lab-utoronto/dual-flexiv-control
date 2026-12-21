"""The Skill bank tab asks the skill server for the scope and whether the task is running before it changes anything."""

import pytest

pytest.importorskip("nicegui")

from dfc_skill_server.designs import DesignStore
from dual_flexiv_control import skill_snapshots
from dual_flexiv_control.dashboard import cap_bank, cap_library, skill_panel

BASE = "http://127.0.0.1:28100"
FIELDS = {"rig": "bimanual", "profile": "tower", "task": "tower", "sides": ["right"], "cameras": ["static"]}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "agent").mkdir(parents=True, mode=0o700)
    store = DesignStore(runtime / "agent/designs", FIELDS, set())
    store.save("assemble", source="def run(robot): pass", summary="First")
    state = {"status": {"serving_backend": "dfc-skill-server", "runtime_dir": str(runtime), "current": None}}

    def get(base, path, **_):
        assert base == BASE
        if path == "/status":
            return 200, state["status"]
        if path == "/profiles/tower/scope":
            return 200, {"profile": "tower", "scope": FIELDS, "scope_sha256": store.scope.hex()}
        return 404, {"error": f"no such path {path!r}"}

    monkeypatch.setattr(skill_panel, "get", get)
    for module in (cap_bank, cap_library):
        monkeypatch.setattr(module, "_runtime_dir", lambda: str(runtime))
    return store, state


def test_the_tab_saves_empties_and_restores_through_the_server_scope(rig):
    store, state = rig
    shown = cap_bank.view(BASE, "tower")
    assert shown["live"]["skills"]["assemble"]["revision"] == 1 and shown["saved"] is None and not shown["snapshots"]
    saved = cap_bank.act(BASE, "tower", "save", label="loop A", note="")
    shown = cap_bank.view(BASE, "tower")
    assert shown["saved"]["id"] == saved["id"] and [item["id"] for item in shown["snapshots"]] == [saved["id"]]
    state["status"]["current"] = {"profile": "tower"}
    with pytest.raises(skill_snapshots.Refused, match="running"):
        cap_bank.act(BASE, "tower", "fresh", label="loop A", note="")
    assert store.list()
    state["status"]["current"] = {"profile": "another"}
    assert cap_bank.act(BASE, "tower", "fresh", label="loop A", note="")["snapshot"]["id"] == saved["id"]
    assert store.list() == {} and cap_bank.view(BASE, "tower")["live"]["digest"] is None
    cap_bank.act(BASE, "tower", "restore", ident=saved["id"])
    assert store.list()["assemble"]["revision"] == 1


def test_nothing_changes_for_another_runtime_or_an_older_server(rig):
    store, state = rig
    state["status"]["runtime_dir"] = "/somewhere/else"
    with pytest.raises(skill_snapshots.Refused, match="Cannot verify"):
        cap_bank.act(BASE, "tower", "fresh", label="loop A", note="")
    with pytest.raises(skill_snapshots.Refused, match="older than this page"):
        cap_bank.view(BASE, "reset")
    assert store.list()


def test_a_bank_reads_as_one_line_with_mean_scores():
    item = {"skills": {"assemble": {"revision": 208, "revisions": 208}, "prepare": {"revision": 1, "revisions": 1}},
            "notes": 1, "simulations": {"table": 2},
            "runs": [{"scores": {"correctness": 5, "robustness": 1}}, {"scores": {"correctness": 2, "robustness": None}},
                     {"scores": None}]}
    assert cap_bank.holds(item) == ("assemble r208 (208 revisions), prepare r1 · 1 note · 3 reviewed runs · "
                                    "1 simulation project")
    assert cap_bank.scores(item) == "correctness 3.5 · robustness 1.0"
