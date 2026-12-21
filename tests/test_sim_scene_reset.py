"""A simulated run can ask its table for the starting scene again; an edited skill is then tried from there."""

import ast
import threading
import time

import numpy as np
import pytest

from dual_flexiv_control.real2sim import tower_world


def test_reset_waits_for_the_world_server(tmp_path):
    shared = tower_world.link()
    shared.announce(tmp_path, port=0)
    scene = tower_world.Scene(tmp_path / "world.json")
    seen = []

    def serve():
        while (token := shared.take_reset(tmp_path)) is None:
            time.sleep(.01)
        seen.append(token)
        shared.finish_reset(tmp_path, token)

    thread = threading.Thread(target=serve)
    thread.start()
    began = time.time()
    scene.reset(settle_s=.2)
    thread.join()
    assert seen and shared.reset_done(tmp_path, seen[0]) is not None
    assert time.time() - began >= .2
    assert shared.take_reset(tmp_path) is None  # answered once


def test_reset_needs_a_served_table(tmp_path):
    with pytest.raises(RuntimeError, match="no simulated table"):
        tower_world.Scene(tmp_path / "world.json").reset()


def test_reset_gives_up_when_nobody_answers(tmp_path):
    tower_world.link().announce(tmp_path, port=0)
    with pytest.raises(TimeoutError):
        tower_world.Scene(tmp_path / "world.json").reset(timeout_s=.1)


def test_homing_program_is_a_generator_with_the_home_joints():
    rollout = pytest.importorskip("dfc_skill_server.rollout")
    home = {"right": np.arange(7) / 10, "left": -np.arange(7) / 10}
    source = rollout._homing_program(home)
    tree = ast.parse(source)
    assert tree.body[0].name == "run"
    assert str((np.arange(7) / 10).tolist()) in source
