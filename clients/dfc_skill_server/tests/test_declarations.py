"""MORSL-style skill metadata stays on demand and separate from execution."""

import hashlib
import json
import sqlite3
from types import SimpleNamespace

import pytest

from dfc_policy_client.declarations import check_edge, normalize
from dfc_skill_server import tool_docs
from dfc_skill_server.catalog import Entry, EntryError
from dfc_skill_server.declarations import describe
from dfc_skill_server.designs import DesignStore
from dfc_skill_server.skill_packs import export_skills
from dual_flexiv_control.tools import build_tools
from dual_flexiv_control.tools.declarations import topic_declaration

SOURCE = """def run(robot):
    value = robot.parameters["width"]
    robot.results["sample"] = robot.camera("static_left")
    yield from robot.hold()
"""
DECL = {"inputs": {"robot": {"type": "Robot"}}, "outputs": {"sample": {"type": "RGBImage"}},
        "parameters": {"width": {"type": "float", "unit": "m", "default": 0.02}},
        "preconditions": ["Static camera is available"]}


def test_pinned_topics_and_registered_tools_match(monkeypatch):
    api = tool_docs.reference()
    monkeypatch.setattr(tool_docs, "_reference", lambda image: {"topics": api})
    library = build_tools(SimpleNamespace(sam3_url="", foundationstereo_url="",
                                          foundationstereo_fast_url="", timeout_s=1))
    for name in api:
        if not api[name].get("signature", "").startswith(name + "("):
            continue
        info = tool_docs.lookup("worker", name)
        assert normalize(info["declaration"]) == info["declaration"]
        if name.startswith("robot.tools."):
            assert library.declaration(name.removeprefix("robot.tools.")) == info["declaration"]
            assert tool_docs.lookup("worker", name[6:])["declaration"] == info["declaration"]
    for name in library.names:
        assert library.declaration(name)["outputs"]
    # Older pinned worker only published the named method on each group.
    del api["robot.tools.molmo"]["signature"]
    assert tool_docs.lookup("worker", "robot.tools.molmo")["declaration"] == library.declaration("molmo")
    assert "declaration" not in tool_docs.lookup("worker", "robot.tools")
    assert "declaration" not in api["robot.tools.sam3"]


def test_wiring_requires_compatible_types_frames_units_and_presence():
    api = tool_docs.reference()

    def get(name):
        return topic_declaration(name, api[name])

    sam = get("tools.sam3")
    assert get("tools.sam3.track")["outputs"] == sam["outputs"]
    assert check_edge(get("robot.camera"), "image", sam, "image")["compatible"]
    assert get("robot.planning.joint_path")["parameters"]["seed"]["type"] == "int"
    assert get("robot.kinematics.ik")["inputs"]["seed"]["type"] == "JointVector"
    assert set(get("tools.curobo.plan_linear")["outputs"]) == {"q"}
    assert "retract_q" in get("tools.curobo.plan_grasp_motion")["outputs"]
    assert sam["parameters"]["threshold"]["default"] == 0.5
    cloud = get("robot.geometry.mask_to_world_points")
    assert check_edge(cloud, "points", get("robot.geometry.compute_obb"), "points")["compatible"]
    assert not check_edge(sam, "masks", cloud, "mask")["compatible"]
    stereo = get("tools.foundationstereo")
    assert "optional" in check_edge(stereo, "depth_m", cloud, "depth")["reasons"][0]
    attachment = get("robot.geometry.cloud_to_attachment")
    planner = get("tools.curobo.plan_with_grasped_object")
    assert "frame mismatch" in check_edge(attachment, "attachment", planner, "attachment")["reasons"][0]
    with pytest.raises(ValueError):
        check_edge(cloud, "bogus", cloud, "depth")
    cloud["outputs"]["points"]["unit"] = "mm"
    assert "unit mismatch" in check_edge(cloud, "points", get("robot.geometry.compute_obb"), "points")["reasons"][0]


@pytest.mark.parametrize("change", [{"schema": "invalid"}, {"preconditions": "ready"},
    {"inputs": {"bad-name": {"type": "Image"}}}, {"parameters": {"width": {"default": 1}}},
    {"outputs": {"x": {"type": "str", "optional": 0}}}, {"outputs": {"x": {"type": "x", "default": float("nan")}}},
    {"preconditions": ["a" * 512] * 25}, {"execute": True}])
def test_invalid_contract_rolls_back(tmp_path, change):
    store = DesignStore(tmp_path / "db", {"profile": "layer"}, set())
    with pytest.raises(ValueError):
        store.save("scan", source=SOURCE, declaration={**DECL, **change})
    assert not store.list()
    with pytest.raises(EntryError):
        Entry.profile("scan", "demo", {"declaration": {**DECL, **change}})


def test_immutable_declarations_inherit_only_on_same_kind(tmp_path):
    store = DesignStore(tmp_path / "db", {"profile": "layer"}, {"native"})
    first = store.save("scan", source=SOURCE, declaration=DECL)
    assert first["digest"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert "declaration" not in store.list()["scan"]
    second = store.save("scan", source=SOURCE + "\n", revision=1)
    assert describe(second)["declaration_origin"] == "inherited"
    assert second["declaration_revision"] == 1
    third = store.save("scan", source=SOURCE, revision=2, declaration={**DECL, "outputs": {}})
    assert third["declaration_revision"] == 3
    fourth = store.save("scan", steps=["native"], revision=3)
    assert "declaration" not in fourth and describe(fourth)["declaration_origin"] == "inferred"
    assert store.get("scan", revision=1) == first
    assert store.get("scan", revision=2) == second
    assert store.get("scan", revision=3) == third
    assert Entry.profile("scan", "demo", {"declaration": DECL}).declaration == normalize(DECL)


def test_legacy_read_only_db_and_archive_export(tmp_path):
    scope = {"profile": "layer", "task": "stack"}
    db = tmp_path / "agent/designs"
    writer = DesignStore(db, scope, set())
    writer.save("cameraView", source=SOURCE, summary="Read camera\n---\nname: injection")
    report = {"launch_id": "a" * 32, "memory_scope": scope, "designs": writer.list()}
    writer.save("cameraView", source="never run", revision=1)
    with sqlite3.connect(writer.path) as conn:
        conn.execute("DROP TABLE design_declarations")
    reader = DesignStore(db, scope, set(), read_only=True)
    before = reader.path.read_bytes()
    pack = tmp_path / "pack"
    pack.mkdir()
    export_skills(pack, tmp_path, report)
    folder, = pack.iterdir()
    data = json.loads((folder / "declaration.json").read_text())
    assert data["revision"] == 1 and data["declaration_origin"] == "inferred"
    assert data["declaration"]["outputs"]["sample"]["type"] == "unknown"
    assert "width" in data["declaration"]["parameters"]
    assert "static_left" in str(data["declaration"]["preconditions"])
    header = (folder / "SKILL.md").read_text().splitlines()
    assert header[1] == "name: " + folder.name and header[3] == "---"
    assert "source" not in data and "def run" not in str(header)
    assert reader.path.read_bytes() == before
