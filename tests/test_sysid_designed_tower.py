"""Synthetic tower geometry and a short push, no recorded data."""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("pyarrow")

from dual_flexiv_control.real2sim.sysid.core import normalize
from dual_flexiv_control.real2sim.sysid.designed_tower import SOURCE, DesignedTower
from dual_flexiv_control.real2sim.sysid.equations import Equation
from dual_flexiv_control.real2sim.sysid.tower import Tower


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
    for i, split in enumerate(("train", "val")):
        name = f"probe_{i:03d}"
        manifest["probes"].append({
            "name": name, "split": split, "episode": f"run#{i}", "layers": 3, "gap_m": 0.002 * i,
            "camera": {"out_mm": 10 + i, "layer": 2, "slot": 0},
        })
        tip = [[-0.075, 0, 0.045], [-0.065, 0, 0.045]]
        np.savez(tmp_path / f"{name}.npz", tip=tip, times=[0.0, 0.1])
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path


def test_baseline_matches_default_tower(snapshot):
    original, designed = Tower(snapshot, 1), DesignedTower(snapshot, 1)
    designed.equation = Equation(SOURCE, [])
    defaults = normalize(original.knobs, {})
    assert designed._models({}) == original._models(defaults)
    np.testing.assert_array_equal(designed.evaluate({}, "train"), original.evaluate(defaults, "train"))


def test_block_inputs_export_and_replay(snapshot):
    tower = DesignedTower(snapshot, 1)
    baseline = tower._models({})
    tower.equation = Equation(
        "feature_0 = f0 + gain * above\nfeature_1 = 0.02 - 0.005 * center\nfeature_2 = 1 + slot * 0.2",
        ["gain"],
    )
    params = {"gain": 0.05}
    tower.export(params, snapshot)
    for name, xml in baseline.items():
        root, prior = ET.parse(snapshot / name), ET.fromstring(xml)
        for path in ("default/geom", "worldbody/geom", "worldbody/body[@name='left_1']/geom"):
            assert root.find(path).attrib == prior.find(path).attrib
        center = root.find("worldbody/body[@name='block_2_1']/geom")
        assert center.get("priority") == "1"
        assert center.get("friction") == "0.35 .001 .0001"
        assert center.get("solref") == "0.015 1.0"
        edge = root.find("worldbody/body[@name='block_1_0']/geom")
        assert edge.get("friction") == "0.2 .001 .0001"
        assert edge.get("solref") == "0.02 0.8"
    measured, predicted = tower.evaluate(params, "val")
    np.testing.assert_array_equal(measured, [11])
    assert np.isfinite(predicted).all()


@pytest.mark.parametrize("source", [
    "feature_0 = f0", SOURCE + "\nfeature_3 = 1",
    SOURCE.replace("f0", "0.51 * above"), SOURCE.replace("0.010", "0.004"),
    SOURCE.replace("feature_2 = 1", "feature_2 = 3.01"),
])
def test_invalid_output_rejected_before_replay(snapshot, source):
    tower = DesignedTower(snapshot, 1)
    tower.equation = Equation(source, [])
    with pytest.raises(ValueError, match="three features|out of bounds"):
        tower.evaluate({}, "train")
