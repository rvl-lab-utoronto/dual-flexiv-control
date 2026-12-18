"""Per-arm controller targets, using generated rows and synthetic telemetry only."""

import time
import numpy as np
import pytest

from dfc_skill_server.execute import preflight, run_episode
from dual_flexiv_control.policy.code import CodePolicy, SkillError, compile_program
from test_decisions import Episode, rig
from test_window import Episode as OrderedEpisode
from test_window import command


PROGRAM = """
def run(robot):
    robot.switch_controller("left", "cartesian_force")
    robot.set_wrench("left", [0, 0, 2, 0, 0, 0])
    robot.set_control_coefficients("right", stiffness_scale=0.4)
    yield robot.action({"right": robot.q("right") + 0.001})
    robot.set_control_coefficients("left", damping_ratio=0.5)
    robot.set_wrench("left", [0] * 6)
    yield from robot.hold(0.001)
    robot.switch_controller("left", "joint_impedance", damping_ratio=0.65)
    yield from robot.hold(0.001)
"""


class ControlEpisode(Episode):
    info = {"dynamic_control": 1}
    confirm = True

    def command(self, q, gripper=None, gripper_force=None, *, controllers=None):
        self.commands.append((q, controllers))
        if self.confirm and controllers:
            self.status = {"controllers": {
                side: {k: v for k, v in profile.items() if k != "wrench"}
                for side, profile in controllers.items()
            }}

    def wait_status(self, previous, timeout_s):
        time.sleep(timeout_s)


def test_program_controls_each_arm_and_preserves_old_peers():
    episode = ControlEpisode()
    report = run_episode(episode, rig(), PROGRAM, "controller.py", settle_s=0)
    assert report["finished"] and not report["error"]
    requests = [(q, c) for q, c in episode.commands if c]
    q, first = requests[0]
    np.testing.assert_array_equal(q["left"], np.zeros(7))
    np.testing.assert_array_equal(q["right"], np.full(7, 0.001))
    assert first["left"]["wrench"][2] == 0
    assert any(c["left"].get("wrench", [0] * 6)[2] == 2 for _, c in requests)
    assert first["right"]["stiffness_scale"] == [0.4] * 7
    assert any(c["left"]["damping_ratio"] == [0.5] * 6 for _, c in requests)
    assert requests[-1][1]["left"]["mode"] == "joint_impedance"
    assert requests[-1][1]["right"] == first["right"]
    old = run_episode(Episode(), rig(), PROGRAM, "controller.py", settle_s=0)
    assert "did not advertise dynamic control" in old["error"]


def test_nonordered_idle_never_repeats_active_wrench():
    episode = ControlEpisode()
    source = """
def run(robot):
    robot.switch_controller("right", "cartesian_force", wrench=[0, 0, 3, 0, 0, 0])
    yield from robot.hold(0.001)
"""
    report = run_episode(episode, rig(), source, "contact.py", settle_s=0.04)
    assert report["finished"] and not report["error"]
    forces = [c["right"]["wrench"][2] for _, c in episode.commands if c]
    assert len(forces) >= 2
    assert forces[0] == 0 and forces.count(3) == 1 and forces[-1] == 0


def test_failed_mode_ack_blocks_every_nonzero_wrench(monkeypatch):
    from dfc_skill_server import execute

    monkeypatch.setattr(execute, "CONTROLLER_TIMEOUT_S", 0.05)
    episode = ControlEpisode()
    episode.confirm = False
    report = run_episode(episode, rig(), PROGRAM, "unconfirmed.py", settle_s=0)
    assert "acknowledgement timed out" in report["error"]
    requests = [p for _, p in episode.commands if p]
    assert len(requests) > 1
    assert all(p["left"]["wrench"] == [0] * 6 for p in requests)


def test_ordered_row_handoff_never_extends_force_but_keeps_gains():
    episode = OrderedEpisode()
    robot = rig().robot()
    robot.switch_controller("left", "cartesian_force", wrench=[0, 0, 3, 0, 0, 0])
    robot.set_control_coefficients("right", stiffness_scale=0.5)
    target = dict(command(1), controllers=robot.controllers)
    episode.window.submit(target)
    target["controllers"]["left"]["wrench"][2] = 4
    episode.ack(0, 1)
    episode.window.drain()
    episode.window.idle()
    first, idle = [t["controllers"] for _, t in episode.sent]
    assert first["left"]["wrench"][2] == 3
    assert idle["left"]["wrench"] == [0] * 6
    assert idle["right"] == first["right"]
    assert episode.held["controllers"] == idle


def test_one_slot_preview_gives_waiting_producer_first_use_of_new_credit():
    from dfc_skill_server.window import CommandWindow

    episode = OrderedEpisode()
    episode.info["lookahead_steps"] = 1
    window = CommandWindow(episode, episode.held, episode.stop.is_set, episode.report)
    robot = rig().robot()
    robot.switch_controller("right", "cartesian_force", wrench=[0, 0, 2, 0, 0, 0])
    target = dict(command(1), controllers=robot.controllers)
    window.submit(target)

    def race(previous, timeout_s):
        episode.ack(0, 1)
        window.idle()  # the sender sees the newly released slot first
        assert len(episode.sent) == 1

    episode.wait_status = race
    window.wait_for_room()
    window.submit(target)
    episode.ack(0, 2)
    window.idle()
    assert [row["controllers"]["right"]["wrench"][2] for _, row in episode.sent] == [2, 2, 0]


def test_ordered_profile_change_waits_for_arm_even_after_motion_credit(monkeypatch):
    from dfc_skill_server import rollout

    class DelayedArm(Episode):
        info = {"dynamic_control": 1, "lookahead_steps": 3}

        def command(self, *, q, order, controllers=None, **kwargs):
            assert order == (0, len(self.commands) + 1)
            self.commands.append(controllers)
            self.status = {**self.status, "order": order}
            if controllers:
                request = {s: {k: v for k, v in p.items() if k != "wrench"}
                           for s, p in controllers.items()}
                if request != self.status.get("controllers"):
                    assert not any(controllers["left"].get("wrench", []))
                    # Delay readiness until at least one zero-wrench idle renewal.
                    if len(self.commands) >= 2 and self.commands[-2] == controllers:
                        self.status["controllers"] = request
            return True

        def wait_status(self, previous, timeout_s):
            time.sleep(0.001)

    class SyntheticRollout:
        def __init__(self, skills, decisions, stub, episode, *args, **kwargs):
            self.robot = stub.robot()
            self.episode = episode
            self.policy = CodePolicy(compile_program(PROGRAM), self.robot,
                                     continuous=True, chunk_steps=1)

        def step(self, observe, *, window):
            window.wait_for_room()
            row = self.policy.infer(observe())[0]
            if self.policy.finished:
                window.drain()
                self.episode.active = False
                self.episode.end_reason = "stopped"
                return None
            return row

        def close(self):
            self.policy.close()

    monkeypatch.setattr(rollout, "Rollout", SyntheticRollout)
    episode = DelayedArm()
    report = run_episode(episode, rig(), skills={}, settle_s=0)
    assert report["finished"] and not report["error"]
    requests = [c["left"] for c in episode.commands if c]
    assert requests[0]["wrench"] == requests[1]["wrench"] == [0] * 6
    assert sum(c.get("wrench", [0] * 6)[2] == 2 for c in requests) == 1
    assert requests[-1]["mode"] == "joint_impedance"


def test_force_companion_and_return_row_hold_even_with_raw_rows():
    stub = rig()
    robot = stub.robot()
    def stream(r):
        r.switch_controller("left", "cartesian_force")
        yield np.ones(stub.layout.dim)
        r.switch_controller("left", "joint_impedance")
        yield np.ones(stub.layout.dim)
        yield np.ones(stub.layout.dim)

    policy = CodePolicy(stream, robot, chunk_steps=1)
    obs = {"observation.state": np.zeros(14)}
    for i in range(3):
        row = policy.infer(obs)[0]
        np.testing.assert_array_equal(row[:7], np.full(7, float(i == 2)))
        np.testing.assert_array_equal(row[8:15], np.ones(7))


def test_offline_preview_and_invalid_profiles():
    stub = rig()
    stub.joint_limits = lambda _: {
        s: {"lower": -np.ones(7), "upper": np.ones(7), "velocity": np.ones(7)}
        for s in stub.sides
    }
    obs = {"observation.state": np.zeros(14)}
    summary = preflight(stub, PROGRAM, "preview.py", obs)
    assert summary["ok"] and summary["controller_rows"] == 3
    assert summary["controllers"]["right"]["stiffness_scale"] == [0.4] * 7
    bad = preflight(stub, PROGRAM.replace("0, 0, 2", "0, 0, 20"), "preview.py", obs)
    assert not bad["ok"] and "10 N" in bad["error"]
    robot = stub.robot()
    with pytest.raises(SkillError):
        robot.set_wrench("left", [0] * 6)
    with pytest.raises(SkillError):
        robot.switch_controller("unknown", "cartesian_force")
    with pytest.raises(SkillError):
        robot.set_control_coefficients("right", mode="cartesian_force")
    assert not robot.controllers
