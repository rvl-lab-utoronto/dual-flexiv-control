"""The arm's force reading reaches programs, in the check and in a run."""

from __future__ import annotations

import numpy as np
from conftest import HOME, FakeEpisode, FakeStreams

from dfc_agent.execute import preflight, run_episode

FEELS = '''\
def run(robot):
    robot.results["force"] = [round(float(v), 3) for v in robot.wrench("right")[:3]]
    yield from robot.hold(0.05)
'''


class WrenchStreams(FakeStreams):
    def __init__(self, q, frames, wrench):
        super().__init__(q, frames)
        self.wrench = wrench

    def value(self, name, max_age_s=None):
        if name == "right/wrench_world":
            if self.wrench is None:
                raise KeyError(name)               # not published, as Streams reports it
            return np.asarray(self.wrench, dtype=np.float32)
        return super().value(name, max_age_s)


def test_a_program_reads_the_wrench_in_the_check_and_in_a_run(rig, frames):
    streams = WrenchStreams({"right": HOME}, frames, [1.5, -2.0, 0.25, 0, 0, 0])
    observation = rig.observation(streams)
    assert np.allclose(observation["observation.wrench.right"], [1.5, -2.0, 0.25, 0, 0, 0])
    report = preflight(rig, FEELS, "feels.py", observation)
    assert report["ok"] and report["results"]["force"] == [1.5, -2.0, 0.25]
    report = run_episode(FakeEpisode(streams), rig, FEELS, "feels.py", settle_s=0.0)
    assert report["error"] is None and report["results"]["force"] == [1.5, -2.0, 0.25]


def test_without_a_wrench_stream_a_program_that_asks_for_it_fails_the_check(rig, frames):
    streams = WrenchStreams({"right": HOME}, frames, None)
    observation = rig.observation(streams)
    assert "observation.wrench.right" not in observation
    report = preflight(rig, FEELS, "feels.py", observation)
    assert not report["ok"] and "no wrench reading" in report["error"]
    assert report["rows"] == 0
