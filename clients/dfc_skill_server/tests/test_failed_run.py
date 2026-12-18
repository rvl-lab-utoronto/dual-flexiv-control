"""A skill that ends with an error tells the control service so, with the error.

The service reports such a run as failed (not as a normal finish) only when the
``done`` message carries ``error``; ``success=false`` alone means the skill ran
and did not succeed. The program and the arm are stand-ins here: what is under
test is how :func:`run_episode` ends the episode.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server import execute


class _Episode:
    """The parts of ``dfc_policy_client.Episode`` that ``run_episode`` uses."""

    dry_run = False
    sides = ["right"]
    streams = None
    instruction = "take a block"
    rejected = 0
    end_detail = ""

    def __init__(self, stale_after: int | None = None) -> None:
        self.active = True
        self.end_reason = None
        self.status: dict = {}
        self.dones: list[dict] = []
        self._reads = 0
        self._stale_after = stale_after

    def rate(self, _hz):
        return SimpleNamespace(sleep=lambda: time.sleep(0.002))

    def q(self, side, max_age_s=None):
        self._reads += 1
        if self._stale_after is not None and self._reads > self._stale_after and max_age_s == 0.2:
            raise RuntimeError("StaleDataError: stream 'right/q': newest sample is 0.21s old "
                               "(limit 0.2s)")
        return np.zeros(7)

    home = wait_q = lambda self, side: np.zeros(7)  # noqa: E731

    def command(self, q, gripper=None):
        pass

    def has_gripper(self, side):
        return False

    def done(self, success=None, note="", timeout_s=10.0, *, error=None):
        self.dones.append({"success": success, "note": note, "error": error})
        self.active, self.end_reason = False, "done"
        return "done"


def _rig():
    return SimpleNamespace(
        sides=("right",), rate_hz=200.0, skills=None,
        robot=lambda home, policy_streams=None, native_streams=None: SimpleNamespace(results={}),
        observation=lambda streams, task=None, depth=False: {},
        frames=lambda streams, max_age_s=2.0: {},
        layout=SimpleNamespace(split=lambda row: {"right": {"q": row, "gripper": 0.0}},
                               field=lambda side: "q"),
    )


class _Program:
    """A compiled program stand-in: raises ``error`` on its first step, or never ends."""

    def __init__(self, error: BaseException | None) -> None:
        self.error = error
        self.finished = False

    def infer(self, observation):
        if self.error is not None:
            raise self.error
        time.sleep(0.005)
        return [np.zeros(7)]

    def close(self):
        pass


@pytest.fixture
def program(monkeypatch):
    from dual_flexiv_control.policy import code

    made = SimpleNamespace(error=None)
    monkeypatch.setattr(code, "compile_program", lambda source, filename, skills=None, robot=None: None)
    monkeypatch.setattr(code, "CodePolicy",
                        lambda compiled, robot, chunk_steps=1, name="": _Program(made.error))
    return made


def test_a_skill_that_raises_ends_the_episode_with_its_error(program):
    program.error = ValueError("push_m 0.050 m is more than the slender fingertips can enter")
    episode = _Episode()
    report = execute.run_episode(episode, _rig(), "source", "jenga_rounds.py", settle_s=0.0)
    assert "push_m 0.050 m is more than the slender fingertips can enter" in report["error"]
    (done,) = episode.dones
    assert done["success"] is False
    assert done["error"] == report["error"]


def test_stale_telemetry_ends_the_episode_with_that_error(program):
    episode = _Episode(stale_after=3)
    report = execute.run_episode(episode, _rig(), "source", "jenga_rounds.py", settle_s=0.0)
    assert report["error"].startswith("RuntimeError: StaleDataError: stream 'right/q'")
    (done,) = episode.dones
    assert done["success"] is False and done["error"] == report["error"]


def test_a_program_that_only_judges_itself_failed_sends_no_error(program, monkeypatch):
    episode = _Episode()
    original = _Program.infer

    def finish(self, observation):
        self.finished = True
        return original(self, observation)

    monkeypatch.setattr(_Program, "infer", finish)
    report = execute.run_episode(episode, _rig(), "source", "jenga_rounds.py", settle_s=0.0,
                                 success=lambda _report: False)
    assert report["error"] is None and report["finished"]
    (done,) = episode.dones
    assert done == {"success": False, "note": "program finished; success=False", "error": None}


def test_an_error_too_long_for_one_frame_is_cut(program):
    program.error = ValueError("x" * 50_000)
    episode = _Episode()
    execute.run_episode(episode, _rig(), "source", "jenga_rounds.py", settle_s=0.0)
    (done,) = episode.dones
    assert len(done["error"]) == execute.ERROR_LIMIT and len(done["note"]) == 500
