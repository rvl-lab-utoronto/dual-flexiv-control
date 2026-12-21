"""The rig interface: derived from the rig's own files, named by a digest."""

import copy
import json
from types import SimpleNamespace

import pytest

from dual_flexiv_control import rig_interface
from dual_flexiv_control.session import compose_config

RIGS = ("bimanual", "bench", "left_only", "right_only", "right_wrist")


def calibration(tmp_path, **changes):
    """A rig calibration file under a runtime folder; returns the folder."""
    facts = {
        "side": "right", "left_camera": "left", "right_camera": "right", "image_size": [1280, 720],
        "K": [[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]], "baseline_m": 0.12,
        "T_base_camera": [[1.0, 0.0, 0.0, 0.5], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.8], [0.0, 0.0, 0.0, 1.0]],
        "T_flange_tcp": [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.2], [0.0, 0.0, 0.0, 1.0]],
        "table": {"center": [0.5, 0.0, 0.0], "half": [0.4, 0.6, 0.01], "yaw": 0.0, "z": 0.0},
        "calibration_sources": {"static": "a test"}, **changes,
    }
    (tmp_path / "calibrations").mkdir(exist_ok=True)
    (tmp_path / "calibrations" / "static_stereo.json").write_text(json.dumps(facts))
    return tmp_path


@pytest.fixture
def bimanual(tmp_path):
    return rig_interface.load("bimanual", calibration(tmp_path))


def nodes_declare(config):
    """Every stream the arm, camera and depth nodes of this rig declare when they start."""
    from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface
    from dual_flexiv_control.interfaces.realsense.interface import RealSenseInterface
    from dual_flexiv_control.interfaces.stereo_depth import StereoDepthInterface
    from dual_flexiv_control.interfaces.zed.interface import ZedInterface
    from dual_flexiv_control.policy_streams import build_depth_node

    specs = []
    for side, arm in config.arms.items():
        specs += FlexivInterface.declare_streams(SimpleNamespace(side=side, arm=arm))
    for name, cam in config.cameras.items():
        node = {"realsense": RealSenseInterface, "zed": ZedInterface}[cam.backend.lower()]
        specs += node.declare_streams(SimpleNamespace(cam_name=name, cam=cam))
    for name in config.depth or {}:
        node = build_depth_node(config, name, "run")
        specs += StereoDepthInterface.declare_streams(node)
    return {spec.name: spec for spec in specs}


@pytest.mark.parametrize("rig", ("bimanual", "right_wrist"))
def test_the_streams_are_the_ones_the_nodes_declare(rig, tmp_path):
    runtime = calibration(tmp_path)
    config = compose_config([f"rig={rig}", "policy=skills", f"runtime.runtime_dir={runtime}"])
    declared, published = rig_interface.derive(config)["streams"], nodes_declare(config)

    assert set(declared) == set(published)
    for name, spec in published.items():
        assert declared[name]["shape"] == list(spec.sample_shape), name
        assert declared[name]["dtype"] == spec.dtype, name
        assert declared[name]["rate_hz"] == spec.rate_hz, name


@pytest.mark.parametrize("rig", RIGS)
def test_every_rig_file_has_an_interface(rig, tmp_path):
    interface = rig_interface.load(rig, calibration(tmp_path))

    assert json.loads(json.dumps(interface)) == interface  # plain data
    assert set(interface["arms"]) and interface["streams"]
    assert interface["digest"] == rig_interface.digest(interface)
    assert interface["contract"] == rig_interface.contract(interface)
    names_no_file = any(gap.startswith("calibration:") for gap in interface["gaps"])
    assert names_no_file == (interface["calibration"] is None)


def test_names_units_and_the_action_row(bimanual):
    streams = bimanual["streams"]

    assert streams["right/q"] == {"shape": [7], "dtype": "float64", "rate_hz": 200.0, "of": "arms.right",
                                  "names": [f"joint_{i}" for i in range(7)], "units": ["rad"] * 7}
    assert streams["left/gripper"]["units"] == ["m", "N", "bool"]
    assert streams["cam/static/left"]["shape"] == [720, 1280, 3]
    assert streams["cam/static/depth"] == {"shape": [720, 1280], "dtype": "float32", "rate_hz": 2.0,
                                           "of": "depth.static", "units": "m"}
    assert streams["cam/wrist_left/depth"]["shape"] == [480, 640]
    assert bimanual["commands"]["size"] == 16
    assert [(block["side"], block["field"], block["at"], block["gripper_at"])
            for block in bimanual["commands"]["row"]] == [("left", "q_d", 0, 7), ("right", "q_d", 8, 15)]
    assert bimanual["commands"]["names"][7:9] == ["left.gripper", "right.q_d.0"]


def test_how_this_machine_provides_it_is_left_out(bimanual, tmp_path):
    config = compose_config(["rig=bimanual", "policy=skills", f"runtime.runtime_dir={tmp_path}"])
    text = json.dumps(bimanual)

    for arm in config.arms.values():
        assert arm.serial not in text and arm.gripper.name not in text
    for cam in config.cameras.values():
        assert not cam.serial or cam.serial not in text
    for depth in config.depth.values():
        assert depth.url not in text and depth.model not in text
    assert str(tmp_path) not in text  # where the files are on this machine
    assert "calibration_sources" not in bimanual["calibration"]["facts"]


def test_the_same_rig_gives_the_same_digests_from_any_runtime_folder(bimanual, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()

    again = rig_interface.load("bimanual", calibration(other))

    assert (again["contract"], again["digest"]) == (bimanual["contract"], bimanual["digest"])


def test_a_recalibration_changes_the_digest_and_not_the_contract(bimanual, tmp_path):
    moved = rig_interface.load("bimanual", calibration(tmp_path, baseline_m=0.121))

    assert moved["contract"] == bimanual["contract"]
    assert moved["digest"] != bimanual["digest"]


def test_a_new_calibration_fact_changes_the_contract(bimanual, tmp_path):
    more = rig_interface.load("bimanual", calibration(tmp_path, gripper_max_open_m=0.1))

    assert more["contract"] != bimanual["contract"]


def test_a_changed_stream_changes_the_contract(bimanual):
    for change in (lambda i: i["streams"]["right/q"].update(shape=[6]),
                   lambda i: i["streams"]["cam/static/left"].update(rate_hz=15.0),
                   lambda i: i["streams"].pop("left/wrench_tcp"),
                   lambda i: i["commands"]["row"][0].update(field="pose_d"),
                   lambda i: i["cameras"]["static"].update(width=1920),
                   lambda i: i["models"]["arm_urdf"].update(sha256="0" * 64)):
        changed = copy.deepcopy(bimanual)
        change(changed)
        assert rig_interface.contract(changed) != bimanual["contract"]


def test_labels_and_notes_are_not_part_of_either_digest(bimanual):
    renamed = {**bimanual, "rig": "another name", "gaps": []}

    assert rig_interface.contract(renamed) == bimanual["contract"]
    assert rig_interface.digest(renamed) == bimanual["digest"]


def test_task_and_policy_settings_do_not_change_it(bimanual, tmp_path):
    for overrides in (["task=jenga_tower_bimanual"], ["task=cube", "task.eval.frequency_hz=30"]):
        assert rig_interface.load("bimanual", tmp_path, overrides)["digest"] == bimanual["digest"]


def test_a_broken_calibration_file_is_refused(tmp_path):
    runtime = calibration(tmp_path)
    (runtime / "calibrations" / "static_stereo.json").write_text("{not json")

    with pytest.raises(rig_interface.InterfaceError):
        rig_interface.load("bimanual", runtime)


def test_what_a_skill_may_read_is_declared_or_a_named_gap(bimanual):
    from dfc_skill_server.shared import sensor_names

    declared = set(bimanual["streams"])
    readable = sensor_names(bimanual["arms"], cameras=[name for name in declared if name.startswith("cam/")])

    assert declared <= readable
    absent = {name for name in readable - declared if not name.startswith("cam/")}
    assert absent == {f"{side}/{signal}" for side in ("left", "right")
                      for signal in ("wrench_tcp_j7", "j7_drift", "j7_load")}
    assert any("j7_drift" in gap for gap in bimanual["gaps"])


def test_published_streams_are_compared_with_the_declared_ones(bimanual):
    def entry(name, shape, dtype="float64"):
        return SimpleNamespace(name=name, sample_shape=tuple(shape), dtype=dtype)

    entries = [entry(name, spec["shape"], spec["dtype"]) for name, spec in bimanual["streams"].items()
               if name not in ("left/q", "right/q")]
    entries += [entry("right/q", (6,)), entry("factr/left", (8,)), entry("right/j7_load", (4,))]

    found = rig_interface.stream_differences(bimanual, entries)

    assert found["missing"] == ["left/q"]
    assert found["different"] == ["right/q: declared float64 [7], published float64 [6]"]
    assert found["undeclared"] == ["factr/left", "right/j7_load"]


def test_the_command_prints_the_interface(tmp_path, capsys):
    runtime = calibration(tmp_path)

    assert rig_interface.main(["bimanual", "--runtime", str(runtime)]) == 0
    assert "action row: 16 values" in capsys.readouterr().out
    assert rig_interface.main(["bimanual", "--runtime", str(runtime), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["rig"] == "bimanual"
