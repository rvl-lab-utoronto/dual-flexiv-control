"""Cross-process run reports: why an arm left control reaches the run outcome."""

import json
import time
from types import SimpleNamespace

from dual_flexiv_control.run_reports import SAVED_EPISODE
from dual_flexiv_control.run_reports import arm_fault_report
from dual_flexiv_control.run_reports import clear_report
from dual_flexiv_control.run_reports import read_report
from dual_flexiv_control.run_reports import write_report


def test_report_roundtrips_and_rejects_one_from_an_earlier_run(tmp_path):
    assert read_report(tmp_path, "run-a", SAVED_EPISODE) is None
    before = time.time()
    write_report(tmp_path, "run-a", SAVED_EPISODE, {"episode_index": 3})
    report = read_report(tmp_path, "run-a", SAVED_EPISODE, since_ts=before)
    assert report["episode_index"] == 3
    assert report["ts"] >= before
    # A later run starts after this report was written and must not adopt it.
    assert read_report(tmp_path, "run-a", SAVED_EPISODE, since_ts=time.time() + 1) is None
    assert read_report(tmp_path, "run-b", SAVED_EPISODE) is None
    clear_report(tmp_path, "run-a", SAVED_EPISODE)
    clear_report(tmp_path, "run-a", SAVED_EPISODE)
    assert read_report(tmp_path, "run-a", SAVED_EPISODE) is None


def test_torn_or_untimed_report_is_ignored(tmp_path):
    write_report(tmp_path, "run", arm_fault_report("left"), {"reason": "x"})
    path = tmp_path / "run" / "reports" / "arm_fault_left.json"
    path.write_text("{not json")
    assert read_report(tmp_path, "run", arm_fault_report("left")) is None
    path.write_text(json.dumps({"reason": "x"}))
    assert read_report(tmp_path, "run", arm_fault_report("left"), since_ts=0.0) is None
    path.write_text(json.dumps(["reason"]))
    assert read_report(tmp_path, "run", arm_fault_report("left")) is None


def test_arm_interface_publishes_why_it_left_control(tmp_path):
    from dual_flexiv_control.interfaces.flexiv.interface import FlexivInterface

    node = FlexivInterface.__new__(FlexivInterface)
    node.name = "flexiv:left"
    node.side = "left"
    node.runtime_dir = str(tmp_path)
    node.run_id = "run"
    node._source = SimpleNamespace(fault_reason=lambda: "E-stop pressed")
    node._report_fault(node._source_fault_reason(), cause="robot")
    report = read_report(tmp_path, "run", arm_fault_report("left"))
    assert report == {**report, "side": "left", "reason": "E-stop pressed", "cause": "robot"}

    # A backend that cannot name its fault, or an unwritable runtime dir, is not
    # allowed to disturb the stop path.
    node._source = SimpleNamespace()
    assert node._source_fault_reason() is None
    blocked = tmp_path / "file"
    blocked.write_text("")
    node.runtime_dir = str(blocked)
    node._report_fault("ignored", cause="halt")


class _Robot:
    def __init__(self, *, estop=False, fault=False, status="MINOR_FAULT", broken=False):
        self._estop, self._fault, self._status, self._broken = estop, fault, status, broken

    def estop_released(self):
        if self._broken:
            raise RuntimeError("connection lost")
        return not self._estop

    def fault(self):
        return self._fault

    def operational_status(self):
        return SimpleNamespace(name=self._status)


def test_flexiv_source_names_estop_and_fault_status():
    from dual_flexiv_control.interfaces.flexiv.source import FlexivSource

    source = FlexivSource.__new__(FlexivSource)
    source._robot = None
    assert source.fault_reason() is None
    source._robot = _Robot()
    assert source.fault_reason() is None
    source._robot = _Robot(estop=True, fault=True)
    assert source.fault_reason() == "E-stop pressed"
    source._robot = _Robot(fault=True, status="CRITICAL_FAULT")
    assert source.fault_reason() == "robot fault (critical fault)"
    source._robot = _Robot(broken=True)
    assert source.fault_reason() == "robot fault"


def _daemon(tmp_path):
    from dual_flexiv_control.session import SessionDaemon

    daemon = SessionDaemon.__new__(SessionDaemon)
    daemon.config = SimpleNamespace(runtime=SimpleNamespace(runtime_dir=str(tmp_path)))
    daemon.run_id = "run"
    return daemon


def test_session_attributes_a_failed_run_to_the_arm_that_reported_a_fault(tmp_path):
    daemon = _daemon(tmp_path)
    started = time.time()
    run = SimpleNamespace(fault_side=None, command_sides=["left", "right"])
    # A deadman report is a symptom of the rollout dying, never the cause.
    write_report(tmp_path, "run", arm_fault_report("left"),
                 {"reason": "no setpoint", "cause": "deadman"})
    assert daemon._arm_fault(run, started) is None
    write_report(tmp_path, "run", arm_fault_report("right"),
                 {"reason": "joint 3 jumped", "cause": "halt"})
    assert daemon._arm_fault(run, started) == {
        "side": "right", "label": "Flexiv right arm", "reason": "joint 3 jumped",
    }
    # Reports from before this run started are ignored.
    assert daemon._arm_fault(run, time.time() + 1) is None
    # The watchdog's named side wins, even without a reason of its own.
    run.fault_side = "left"
    fault = daemon._arm_fault(run, started)
    assert fault["side"] == "left" and fault["reason"] == "no setpoint"
