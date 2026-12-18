"""Recording provenance across hardware sessions, simulated runs and episode saves."""

import os
from unittest.mock import Mock

import numpy as np
import pytest

from dual_flexiv_control import configs
from dual_flexiv_control.collection import provenance, read_dataset_metadata
from dual_flexiv_control.recording import EpisodeRecorder
from dual_flexiv_control.run_reports import arm_control_report, write_report


def _arm():
    controller = configs.ControlCfg(
        kind="qpos", mode="NRT_JOINT_IMPEDANCE", send_fn="SendJointPosition",
        command={"q_d": 7}, streamed=["q_d"],
        joint_impedance=configs.JointImpedanceCfg(K_q_fraction=1.0, Z_q=[0.8] * 7),
    )
    return configs.ArmCfg(control_enabled=True, control=controller, streams={})


def test_recording_round_trip_preserves_each_arm_and_run_revisions(tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    revisions = {"dual-flexiv-control": {"commit": "a" * 40, "dirty": True}}
    snapshot = Mock(return_value=revisions)
    monkeypatch.setattr(provenance, "recording_revisions", snapshot)
    runtime = configs.RuntimeCfg(runtime_dir=str(tmp_path), sim=False, phase="collection")
    recording = configs.RecordingCfg(root=str(tmp_path), video=False)
    cfg = configs.CollectionCfg(repo_id="dfc/test")
    factr = configs.FactrCfg(
        servers={"left": configs.FactrServerCfg(port=5001)},
        leaders={"left": configs.FactrLeaderCfg()},
    )
    factr.launch.enabled = True
    arms = {"left": _arm(), "right": _arm()}
    context = provenance.RecordingProvenance(runtime, "run", recording, arms, cfg.coeffs, factr)
    arms["right"].control.joint_impedance.K_q_fraction = 0.1
    recorder = EpisodeRecorder.create(
        cfg, recording,
        {key: {"dtype": "float32", "shape": (7,), "names": list("abcdefg")}
         for key in ("observation.state", "action")},
        dataset_kind="collection", dataset_metadata={}, run_id="run", provenance=context,
    )
    try:
        for side, nominal in (("left", 900), ("right", 1200)):
            write_report(tmp_path, "run", arm_control_report(side, os.getpid()), {
                "backend": "native", "K_q_nom": [nominal] * 7, "K_q": [nominal / 3] * 7,
                "Z_q": [0.8] * 7, "timestamp_ns": 12345678901234567,
                "max_joint_vel": 1.5, "max_joint_acc": 2.0,
            })
        for _ in range(2):
            recorder.add_frame({"observation.state": np.zeros(7, dtype=np.float32),
                                "action": np.ones(7, dtype=np.float32), "task": "test"})
            recorder.save_episode()
    finally:
        recorder.finalize()
    snapshot.assert_called_once_with(factr_workdir=factr.launch.workdir, repository_paths={})
    episodes = read_dataset_metadata(tmp_path / cfg.repo_id)["episodes"]
    assert len(episodes) == 2
    for episode in episodes.values():
        assert episode["repositories"] == revisions
        ctrl = episode["control"]
        assert ctrl["coeffs"]["joint_stiffness_scale"] == 1 / 3
        assert "control_gains" in ctrl["factr_leaders"]["left"]
        left, right = ctrl["arms"]["left"], ctrl["arms"]["right"]
        assert right["controller"]["joint_impedance"]["K_q_fraction"] == 1.0
        assert left["applied"]["K_q"] == [300.0] * 7
        assert right["applied"]["K_q"] == [400.0] * 7
        assert right["applied"]["timestamp_ns"] == 12345678901234567


def test_missing_stale_overlapping_and_simulated_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "recording_revisions", lambda **kwargs: {})
    runtime = configs.RuntimeCfg(runtime_dir=str(tmp_path), sim=False, phase="eval")

    def snapshot():
        return provenance.RecordingProvenance(
            runtime, "same-session", configs.RecordingCfg(), {"right": _arm()},
            configs.stiff_coeffs(),
        )

    def publish(pid):
        write_report(tmp_path, "same-session", arm_control_report("right", pid),
                     {"K_q": [600] * 7})

    publish(os.getpid())  # stale report from an earlier consumer with this PID
    current = snapshot()
    publish(os.getpid() + 1)  # another consumer sharing the session
    accepted = {"commit": "b" * 40, "dirty": False}
    episode = {"policy": {"server": {"skill": accepted}}}
    current.annotate(episode)
    assert episode["repositories"]["skill-library"] == accepted
    assert episode["control"]["arms"]["right"]["applied"] is None
    runtime.sim = True
    sim = snapshot()
    publish(os.getpid())
    current.annotate(episode)
    assert episode["control"]["arms"]["right"]["applied"]["K_q"] == [600] * 7
    sim.annotate(episode)
    assert episode["control"]["arms"]["right"]["applied"] is None
    assert episode["control"]["sim"]
