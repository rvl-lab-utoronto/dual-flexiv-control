"""Small synthetic pushes through the same MuJoCo replay as recorded Jenga sweeps."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pyarrow")

from dual_flexiv_control.real2sim import scene
from dual_flexiv_control.real2sim.sysid.tower import Tower

DEFAULT = {name: knob.default for name, knob in Tower.knobs.items()}


@pytest.fixture
def snapshot(tmp_path):
    manifest = {
        "config": {
            "block_mass_kg": 0.12,
            "block_size": [0.15, 0.05, 0.03],
            "finger_size": [0.009, 0.0145, 0.035],
        },
        "model": {"friction": 0.1, "by_slot": {"1:0": 0.3}},
        "probes": [],
    }
    for i, split in enumerate(("train", "val", "train", "train", "test")):
        name = f"probe_{i:03d}"
        camera = {"out_mm": 10 + i, "layer": 2, "slot": 0} if i != 3 else None
        entry = {"name": name, "split": split, "episode": f"run#{i}", "layers": 3, "camera": camera}
        manifest["probes"].append(entry)
        if split == "val":
            entry["gap_m"] = 0.002
        # Missing test and unlabelled files must not break a run.
        if split != "test" and camera:
            tip = [[-0.075, 0, 0.045], [-0.065 + 0.001 * i, 0, 0.045]]
            np.savez(tmp_path / f"{name}.npz", tip=tip, times=[0.0, 0.1])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_defaults_changes_and_export(snapshot):
    tower = Tower(snapshot, 1)
    actual, prior = tower.evaluate(DEFAULT, "val")
    np.testing.assert_array_equal(actual, [11])
    export = snapshot / "export"
    export.mkdir()
    tower.export(DEFAULT, export)
    assert {p.name for p in export.iterdir()} == {"tower_3.xml", "tower_3_gap2000um.xml"}
    original = scene.build_xml(tower.config, 3, 0.1, {"1:0": 0.3})
    assert (export / "tower_3.xml").read_text() == original
    changed = dict(DEFAULT, slot_weight=0.5, friction_scale=1.25, contact_time_s=0.02)
    candidate = snapshot / "candidate"
    candidate.mkdir()
    tower.export(changed, candidate)
    model = ET.parse(candidate / "tower_3.xml")
    default = model.find("default/geom")
    assert default.get("solref") == "0.02 1"
    assert float(default.get("friction").split()[0]) == pytest.approx(0.125)
    slot = model.find("worldbody/body[@name='block_2_1']/geom")
    assert float(slot.get("friction").split()[0]) == pytest.approx(0.25)
    _, predicted = tower.evaluate(changed, "val")
    assert np.isfinite(predicted).all() and not np.allclose(predicted, prior)
    with pytest.raises(ValueError, match="train or val"):
        tower.evaluate(DEFAULT, "test")


def test_parallel_replay_and_frozen_inputs(snapshot):
    tower = Tower(snapshot, 2)
    measured, predicted = tower.evaluate(DEFAULT, "train")
    np.testing.assert_array_equal(measured, [10, 12])
    sequential = Tower(snapshot, 1)
    np.testing.assert_allclose(sequential.evaluate(DEFAULT, "train")[1], predicted)
    assert sequential.fingerprint == tower.fingerprint
    np.savez(snapshot / "probe_000.npz", tip=np.zeros((2, 3)), times=[0.0, 0.1])
    assert Tower(snapshot, 1).fingerprint != tower.fingerprint
    np.testing.assert_allclose(sequential.evaluate(DEFAULT, "train")[1], predicted)


@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"camera": None}, "no camera labels for val"),
        ({"camera": {"slot": 0, "layer": 2}}, "invalid camera label"),
        ({"episode": "run#0"}, "overlap"),
        ({"name": "probe_000"}, "duplicate"),
        ({"name": "../probe_000"}, "invalid or missing probe"),
    ],
)
def test_invalid_data(snapshot, update, reason):
    file = snapshot / "manifest.json"
    m = json.loads(file.read_text())
    m["probes"][1].update(update)
    file.write_text(json.dumps(m))
    with pytest.raises(ValueError, match=reason):
        Tower(snapshot, 1)
