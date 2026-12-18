"""Agent help must describe the pinned SDK without making any SDK calls."""

from pathlib import Path
import subprocess
import sys

from dfc_skill_server import tool_docs
from dfc_skill_server.rig import api_reference
from dfc_skill_server.shared import sensor_names
from dual_flexiv_control.policy import rdk_docs
from dual_flexiv_control.policy.code import SkillLibrary


ROOT = Path(__file__).resolve().parents[3]


def test_controller_topics_include_complete_official_entries_and_wrapper_limits():
    topics = tool_docs.reference()
    switch = topics["robot.switch_controller"]
    assert "stops the" in switch["doc"] and "10 N" in switch["doc"]
    rdk = switch["rdk"]
    assert rdk["version"] == "1.8.0"
    assert rdk["revision"] == topics["rdk"]["revision"]
    assert rdk["revision"] in (ROOT / "native/flexiv_rt_controller/CMakeLists.txt").read_text()
    assert "Apache License" in rdk_docs.LICENSE.read_text()
    mode = rdk["entries"]["Robot.SwitchMode"]
    assert mode["signature"] == "void SwitchMode(Mode mode);"
    assert mode["doc"].count("@throw") == 3
    assert "@param[in] mode" in mode["doc"] and "@note" in mode["doc"]
    assert "automatically stop before making the mode transition" in mode["doc"]
    assert "complete stop" in rdk["entries"]["Robot.Stop"]["doc"]
    for key in ("Robot.SetJointImpedance", "Robot.SetCartesianImpedance"):
        assert "@warning" in topics["robot.set_control_coefficients"]["rdk"]["entries"][key]["doc"]
    force = topics["robot.set_wrench"]["rdk"]["entries"]
    assert "wrench sensed at TCP" in force["Robot.SendCartesianMotionForce"]["doc"]
    assert "moment control" in force["Robot.SetMaxContactWrench"]["doc"]
    assert "@param[in] force_limit" in topics["robot.set_grip_force"]["rdk"]["entries"]["Gripper.Move"]["doc"]


def test_index_covers_native_methods_and_data_without_exposing_new_callables():
    bindings = {}
    topics = tool_docs.reference(bindings=bindings)
    for key, names in rdk_docs.TOOLS.items():
        assert tuple(topics[key]["rdk"]["entries"]) == names
    for symbol in rdk_docs.symbols():
        key = f"rdk.{symbol}"
        assert key in topics["rdk"]["members"] and key not in bindings
        assert topics[key]["doc"] and topics[key]["signature"]
        assert f"/{topics[key]['revision']}/include/flexiv/rdk/" in topics[key]["url"]
    assert "rdk" not in topics["robot.kinematics.jacobian"]
    assert "robot.model.Reload" not in topics and "robot.model.Update" not in topics
    for key in topics["robot.model.studio"]["members"]:
        regular = key.replace(".studio.", ".")
        assert topics[key]["rdk"] == topics[regular]["rdk"]
        assert bindings[key] == bindings[regular]
    assert set(topics["robot.model.evaluate"]["rdk"]["entries"]) >= {
        f"Model.{name}" for name in ("g", "c", "M", "C", "J", "dJ", "T", "Update")
    }
    assert "4x4" in topics["robot.model.transform"]["doc"]
    assert topics["robot.arm().switch_controller"]["rdk"] == topics["robot.switch_controller"]["rdk"]
    assert bindings["robot.arm().action"] != bindings["robot.action"]
    for key, item in topics.items():
        if "members" in item:
            assert len(set(item["members"])) == len(item["members"]), key
            assert set(item["members"]) <= topics.keys(), key


def test_every_exposed_hardware_signal_has_its_official_definition():
    topics = tool_docs.reference()
    signals = {s.split("/")[1] for s in sensor_names(["right"]) if s.startswith("right/")}
    # Derived J7 estimates have no corresponding RDK RobotStates members.
    assert signals == rdk_docs.SIGNALS.keys() | {"wrench_tcp_j7", "j7_drift", "j7_load"}
    for name in rdk_docs.SIGNALS:
        topic = f"rdk.signals.{name}"
        assert topic in topics["rdk.signals"]["members"]
        assert topics[topic]["rdk"]["entries"]
    assert "RobotStates.ext_wrench_in_world" in topics["robot.wrench"]["rdk"]["entries"]
    assert "RobotStates.timestamp" in topics["rdk.signals.robot_timestamp"]["rdk"]["entries"]
    assert "GripperStates.force" in topics["robot.grip_force"]["rdk"]["entries"]
    assert topics["streams.last"]["rdk"] == topics["robot.sensors.last"]["rdk"]


def test_text_reference_includes_official_docs_once_per_declaration():
    api = api_reference(SkillLibrary(load=False))
    assert api.count("#### Robot.SwitchMode\n") == 1
    assert "automatically stop before making the mode transition" in api
    assert "#### Model.T\n" in api and "#### RobotStates.tau_ext\n" in api


def test_reference_regenerates_from_local_native_build_if_available():
    checkout = ROOT / "build/native-flexiv-rt/_deps/flexiv_rdk_headers-src"
    if (checkout / ".git").exists():
        subprocess.run([sys.executable, "scripts/build_rdk_docs.py", "--check"], cwd=ROOT, check=True)
