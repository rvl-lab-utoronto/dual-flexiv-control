from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import HOME, FakeEpisode

from dfc_agent.execute import preflight, run_episode
from dfc_agent.loop import Agent
from dfc_agent.model import ClaudeModel, ModelError, ScriptedModel, _echo
from dfc_agent.prompts import parse_reply
from dfc_agent.rig import StaleObservation, camera_key

MOVE = '''\
def run(robot):
    start = robot.q("right")
    goal = start.copy()
    goal[5] += 0.1
    n = robot.steps(1.0)
    for i in range(1, n + 1):
        yield robot.action({"right": start + (goal - start) * i / n}, gripper=1.0)
    robot.results["moved_rad"] = float(goal[5] - start[5])
'''

JUMP = '''\
def run(robot):
    q = robot.q("right")
    q[2] += 0.5
    yield robot.action({"right": q})
'''

RAISES = '''\
def run(robot):
    yield from robot.hold(0.05)
    robot.results["stage"] = "about to divide"
    x = 1 / 0
'''

PAST_LIMIT = '''\
def run(robot):
    q = robot.q("right")
    upper = robot.kinematics.limits("right")["upper"]
    while True:
        q[3] += 0.005
        robot.results["target"] = float(q[3])
        if q[3] > upper[3] + 0.2:
            break
        yield robot.action({"right": q})
'''

FOREVER = "def run(robot):\n    yield from robot.hold()\n"


def fenced(source: str) -> str:
    return f"Here is the program.\n```python\n{source}```\n"


def check(rig, streams, source, **kwargs):
    return preflight(rig, source, "/tmp/program.py", rig.observation(streams), **kwargs)


# --------------------------------------------------------------------------- #
# Offline check
# --------------------------------------------------------------------------- #


def test_a_smooth_program_passes_and_reports_what_it_would_do(rig, streams):
    report = check(rig, streams, MOVE)
    assert report["ok"], report
    assert report["rows"] == 100 and report["seconds"] == pytest.approx(1.0)
    assert report["peak_joint_speed"] == pytest.approx(0.1, rel=1e-3)
    assert report["results"] == {"moved_rad": pytest.approx(0.1)}
    # The check observed, it did not act: the measured joints are untouched.
    assert np.array_equal(streams.q["right"], HOME)


def test_a_jump_from_the_measured_position_is_caught(rig, streams):
    report = check(rig, streams, JUMP)
    assert not report["ok"] and report["stage"] == "speed"
    assert "joint 3" in report["error"] and "the measured position" in report["error"]
    assert "50.00 rad/s" in report["error"] and "limit is 1.00 rad/s" in report["error"]


def test_a_program_error_names_the_exception_and_the_line(rig, streams):
    report = check(rig, streams, RAISES)
    assert report["stage"] == "run"
    assert report["error"] == "ZeroDivisionError: division by zero (program line 4: x = 1 / 0)"
    assert report["rows"] == 5 and report["results"] == {"stage": "about to divide"}


def test_leaving_the_joint_limits_is_caught_before_the_arm_would(rig, streams):
    report = check(rig, streams, PAST_LIMIT)
    assert report["stage"] == "limits" and "joint 4" in report["error"], report
    upper = rig.joint_limits(rig.robot())["right"]["upper"][3]
    assert report["results"]["target"] == pytest.approx(upper, abs=0.006)


def test_a_program_that_never_returns_is_caught(rig, streams):
    report = check(rig, streams, FOREVER, max_seconds=0.5)
    assert report["stage"] == "timeout" and report["rows"] == 50


@pytest.mark.parametrize("source, text", [
    ("def run(robot)\n    yield\n", "SyntaxError"),
    ("def run(robot):\n    return 1\n", "must be a generator"),
    ("import os\ndef run(robot):\n    yield\n", "imports are unavailable"),
    ("x = 1\n", "defines no run(robot)"),
])
def test_a_program_that_does_not_load_is_caught(rig, streams, source, text):
    report = check(rig, streams, source)
    assert report["stage"] == "load" and text in report["error"], report


def test_home_is_usable_offline_once_a_run_has_supplied_it(rig, streams):
    source = "def run(robot):\n    yield from robot.hold_home(0.1)\n"
    assert "no home pose" in check(rig, streams, source)["error"]
    assert check(rig, streams, source, home={"right": HOME})["ok"]


def test_the_check_starts_an_arm_at_home_when_a_run_would(rig, streams):
    source = ('def run(robot):\n    robot.results["start"] = float(robot.q("right")[5])\n'
              '    yield from robot.hold(0.05)\n')
    streams.q["right"] = HOME + 0.3          # the arm is sitting somewhere else
    assert check(rig, streams, source)["results"]["start"] == pytest.approx(HOME[5] + 0.3)
    report = check(rig, streams, source, home={"right": HOME})
    assert report["ok"] and report["results"]["start"] == pytest.approx(HOME[5])


# --------------------------------------------------------------------------- #
# Reading the session's streams
# --------------------------------------------------------------------------- #


def test_observation_names_cameras_the_way_programs_ask_for_them(rig, streams, frames):
    assert camera_key("cam/static/left") == "static_left"
    observation = rig.observation(streams, task="tidy up")
    assert observation["task"] == "tidy up"
    assert np.array_equal(observation["observation.state"], HOME)
    assert np.array_equal(observation["observation.images.static_left"], frames["cam/static/left"])
    robot = rig.robot()
    robot._observe(observation)
    assert robot.cameras == ("static_left", "static_right") and robot.parameters == {"side": "right"}


def test_a_stereo_pair_read_mid_publication_uses_the_newest_capture_both_have(rig, streams):
    now, ms = time.monotonic_ns(), 1_000_000
    # The left view of the newest capture is out; the right one is not yet.
    streams.pinned = {"cam/static/left": [now - 66 * ms, now - 33 * ms, now],
                      "cam/static/right": [now - 99 * ms, now - 66 * ms, now - 33 * ms]}
    frames = rig.frames(streams)
    assert set(frames) == {"cam/static/left", "cam/static/right"}
    streams.pinned["cam/static/right"] = [now - 99 * ms, now - 67 * ms, now - 34 * ms]
    with pytest.raises(StaleObservation, match="no capture shared"):
        rig.frames(streams)
    # A pair that matches but is old is not acted on either.
    old = [now - 900 * ms, now - 800 * ms]
    streams.pinned = {"cam/static/left": old, "cam/static/right": old}
    with pytest.raises(StaleObservation, match="is stale"):
        rig.frames(streams)


def test_missing_joint_telemetry_is_an_error_not_a_guess(rig, streams):
    streams.q.clear()
    with pytest.raises(StaleObservation, match="right"):
        rig.observation(streams)


# --------------------------------------------------------------------------- #
# Running on (a fake of) the robot
# --------------------------------------------------------------------------- #


def test_run_streams_the_program_then_finishes_the_episode_without_judging_it(rig, streams):
    episode = FakeEpisode(streams)
    report = run_episode(episode, rig, MOVE, "/tmp/program.py", settle_s=0.05)
    assert report["error"] is None and report["finished"] and report["rows"] == 100
    assert report["results"] == {"moved_rad": pytest.approx(0.1)}
    # The arm followed: every row's target was sent, and it ends at the goal.
    sent = np.array([q["right"][5] for q, _ in episode.commands])
    assert sent.min() == pytest.approx(HOME[5]) and sent.max() == pytest.approx(HOME[5] + 0.1)
    assert streams.q["right"][5] == pytest.approx(HOME[5] + 0.1)
    assert np.all(np.abs(np.diff(sent)) <= 0.001 + 1e-9)  # nothing skipped ahead
    assert episode.commands[-1][1] == {"right": 1.0}
    assert set(report["before"]) == set(report["after"]) == {"static_left", "static_right"}
    assert episode.finished == (None, "program finished; outcome judged afterwards")


def test_a_rejected_target_stops_the_run_and_is_reported(rig, streams):
    episode = FakeEpisode(streams, reject_after=20)
    report = run_episode(episode, rig, MOVE, "/tmp/program.py", settle_s=0.05)
    assert not report["finished"]
    assert report["error"] == ("RuntimeError: the service rejected a target: "
                               "right: jump of 0.9 rad exceeds 0.011 rad")
    assert report["status"]["rejected"] >= 1 and report["after"]
    assert episode.finished[0] is False


def test_a_program_error_on_the_robot_ends_the_run_as_a_failure(rig, streams):
    episode = FakeEpisode(streams)
    report = run_episode(episode, rig, RAISES, "/tmp/program.py", settle_s=0.05)
    assert "ZeroDivisionError" in report["error"] and "program line 4" in report["error"]
    assert report["results"] == {"stage": "about to divide"} and episode.finished[0] is False


def test_a_run_for_other_arms_is_refused_before_anything_is_sent(rig, streams):
    episode = FakeEpisode(streams, sides=("left",))
    report = run_episode(episode, rig, MOVE, "/tmp/program.py")
    assert report["error"] == ("the program drives ['right'] but this run only lets a program "
                               "command ['left']")
    assert episode.commands == [] and episode.finished[0] is False


def test_a_run_that_also_drives_another_arm_is_fine_that_arm_just_holds(rig, streams):
    episode = FakeEpisode(streams, sides=("left", "right"))
    report = run_episode(episode, rig, MOVE, "/tmp/program.py", settle_s=0.05)
    assert report["error"] is None and report["finished"]
    assert all(set(q) == {"right"} for q, _ in episode.commands)


def test_the_operator_stopping_the_run_is_reported_as_such(rig, streams):
    episode = FakeEpisode(streams)
    original = episode.command

    def command(q, gripper=None):
        if episode.status["accepted"] >= 10:
            episode.end_reason, episode.end_detail = "stopped", "operator"
        return original(q, gripper)

    episode.command = command
    report = run_episode(episode, rig, MOVE, "/tmp/program.py")
    assert report["error"] == "the run ended before the program finished: stopped operator"
    assert episode.finished is None  # the service already ended it


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


def make_agent(model, rig, streams, tmp_path, episodes=(), **kwargs):
    queue = list(episodes)
    waited: list[float] = []

    def next_episode():
        waited.append(time.monotonic())
        return queue.pop(0).begin() if queue else None

    agent = Agent(model, rig, system_prompt="Dashboard instructions", open_streams=lambda: streams, next_episode=next_episode,
                  out_dir=tmp_path, api="(api reference)", say=lambda text: None, **kwargs)
    return agent, waited


def user_text(model, i):
    content = model.requests[i][1][-1]["content"]
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def test_a_failed_check_is_repaired_then_run_then_judged(rig, streams, tmp_path):
    model = ScriptedModel([fenced(JUMP), fenced(MOVE), "DONE: success — joint 6 moved 0.1 rad."])
    episode = FakeEpisode(streams)
    agent, waited = make_agent(model, rig, streams, tmp_path, [episode])
    outcome = agent.run("Rotate joint 6 by 0.1 rad")

    assert outcome.status == "success" and outcome.runs == 1
    assert outcome.note == "joint 6 moved 0.1 rad."
    d = outcome.session_dir
    assert (d / "program_01.py").read_text() == JUMP
    assert json.loads((d / "program_01.check.json").read_text())["stage"] == "speed"
    assert json.loads((d / "program_02.check.json").read_text())["ok"]
    run = json.loads((d / "program_02.run.json").read_text())
    assert run["finished"] and run["results"] == {"moved_rad": pytest.approx(0.1)}
    assert (d / "final.py").read_text() == MOVE and outcome.program == d / "program_02.py"
    assert (d / "program_02.run.after.static_left.jpg").stat().st_size > 0
    # Only the program that passed the check ever reached the robot.
    assert len(waited) == 1 and episode.closed and len(episode.commands) >= 100

    system, first = model.requests[0]
    assert system == (d / "system_prompt.md").read_text() == "Dashboard instructions"
    assert "(api reference)" in user_text(model, 0) and "Driven arms: right" in user_text(model, 0)
    assert "Task: Rotate joint 6 by 0.1 rad" in user_text(model, 0)
    assert sum(block["type"] == "image" for block in first[-1]["content"]) == 2
    assert "offline check failed (speed)" in user_text(model, 1) and "Nothing moved" in user_text(model, 1)
    review = model.requests[2][1][-1]["content"]
    assert sum(block["type"] == "image" for block in review) == 4  # before and after, two cameras
    assert "The program ran to its end." in user_text(model, 2)
    assert "Up to 4 more run(s)" in user_text(model, 2)
    # The conversation alternates and carries the model's own turns back.
    assert [m["role"] for m in model.requests[2][1]] == ["user", "assistant"] * 2 + ["user"]


def test_check_only_never_waits_for_a_run(rig, streams, tmp_path):
    agent, waited = make_agent(ScriptedModel([fenced(MOVE)]), rig, streams, tmp_path, check_only=True)
    outcome = agent.run("move")
    assert outcome.status == "checked" and outcome.runs == 0 and waited == []
    assert not (outcome.session_dir / "final.py").exists()


def test_what_the_model_says_about_a_program_reaches_the_operator(rig, streams, tmp_path):
    reply = "Check the gripper is empty first.\n```python\n" + MOVE + "```\nIt opens the gripper."
    agent, _ = make_agent(ScriptedModel([reply]), rig, streams, tmp_path, check_only=True)
    said: list[str] = []
    agent.say = said.append
    outcome = agent.run("move")

    notes = "Check the gripper is empty first.\n\nIt opens the gripper.\n"
    assert (outcome.session_dir / "program_01.notes.md").read_text() == notes
    shown = next(text for text in said if "notes" in text)
    assert "    Check the gripper is empty first." in shown and "def run" not in shown
    # Shown before the check result, so before any prompt to start a run.
    assert said.index(shown) < next(i for i, text in enumerate(said) if "offline check" in text)


def test_the_model_is_told_where_runs_start_and_how_many_checks_are_left(layout, streams, tmp_path):
    from dfc_agent.rig import Rig

    rig = Rig(layout, cameras=["cam/static/left", "cam/static/right"], home={"right": HOME})
    streams.q["right"] = HOME + 0.3              # sitting away from home when the task is given
    model = ScriptedModel([fenced(JUMP), fenced(MOVE), "DONE: success"])
    episode = FakeEpisode(streams)
    agent, _ = make_agent(model, rig, streams, tmp_path, [episode], max_repairs=2)
    outcome = agent.run("move")

    assert "moving the arm to the task's home pose" in user_text(model, 0)
    assert "1 more check(s) may fail in a row" in user_text(model, 1)
    # Checked from home, run from home: no correction was needed.
    assert json.loads((outcome.session_dir / "program_02.check.json").read_text())["ok"]
    assert abs(episode.commands[0][0]["right"][5] - HOME[5]) < 0.01
    assert "Correction" not in user_text(model, 2) and outcome.status == "success"


def test_the_home_pose_comes_from_the_task_the_eval_will_use():
    from dfc_agent.rig import Rig

    rig = Rig.from_config("bimanual", ["left"], task="default")
    assert rig.home["left"] == pytest.approx([0, 0, 0, np.pi / 2, 0, 0, 0])
    assert Rig.from_config("bimanual", ["left"]).home == {}


def test_repeated_check_failures_give_up_without_moving(rig, streams, tmp_path):
    agent, waited = make_agent(ScriptedModel([fenced(JUMP)] * 3), rig, streams, tmp_path,
                               [FakeEpisode(streams)], max_repairs=2)
    outcome = agent.run("move")
    assert outcome.status == "gave_up" and "3 programs in a row" in outcome.note
    assert waited == [] and outcome.program is None


def test_a_run_the_service_cut_short_is_revised_and_starts_from_home_again(rig, streams, tmp_path):
    model = ScriptedModel([fenced(MOVE), fenced(MOVE), "DONE: failure\nThe sponge did not move."])
    first, second = FakeEpisode(streams, reject_after=30), FakeEpisode(streams)
    agent, _ = make_agent(model, rig, streams, tmp_path, [first, second])
    outcome = agent.run("move")
    assert "The run stopped with an error" in user_text(model, 1)
    assert "the service rejected a target" in user_text(model, 1)
    # The first run left the arm part-way; the second eval homed it before the program.
    assert first.commands[-1][0]["right"][5] > HOME[5] + 0.02
    assert abs(second.commands[0][0]["right"][5] - HOME[5]) < 0.01
    # The model is told where runs start, once the service has said so.
    assert "Correction to where runs start" in user_text(model, 1)
    assert "Correction" not in user_text(model, 2)
    assert outcome.status == "failure" and outcome.note == "The sponge did not move."
    assert outcome.runs == 2 and not (outcome.session_dir / "final.py").exists()


def test_running_out_of_runs_asks_for_a_verdict_and_stops_at_a_new_program(rig, streams, tmp_path):
    model = ScriptedModel([fenced(MOVE), fenced(MOVE)])
    agent, waited = make_agent(model, rig, streams, tmp_path, [FakeEpisode(streams)], max_runs=1)
    outcome = agent.run("move")
    assert "No more runs are available" in user_text(model, 1)
    assert outcome.status == "gave_up" and outcome.runs == 1 and len(waited) == 1


def test_no_run_started_means_stopped_with_the_program_kept(rig, streams, tmp_path):
    agent, _ = make_agent(ScriptedModel([fenced(MOVE)]), rig, streams, tmp_path, [])
    outcome = agent.run("move")
    assert outcome.status == "stopped" and outcome.program.read_text() == MOVE


def test_an_unreadable_reply_gets_one_reminder(rig, streams, tmp_path):
    model = ScriptedModel(["I think it would be best to...", "DONE: failure no calibration."])
    agent, _ = make_agent(model, rig, streams, tmp_path)
    assert agent.run("move").status == "failure"
    assert "could not read that reply" in user_text(model, 1)
    agent, _ = make_agent(ScriptedModel(["hm", "hmm"]), rig, streams, tmp_path)
    with pytest.raises(ModelError, match="neither a program nor a verdict"):
        agent.run("move again")


# --------------------------------------------------------------------------- #
# Replies and the model client
# --------------------------------------------------------------------------- #


def test_parse_reply():
    decision = parse_reply("Plan: nudge.\n```python\ndef run(robot):\n    yield\n```\nDONE: success")
    assert decision.kind == "program" and decision.source == "def run(robot):\n    yield\n"
    assert decision.note == "Plan: nudge.\n\nDONE: success"
    assert parse_reply("```python\ndef run(robot):\n    yield\n```").note == ""
    # A snippet that is not a program does not count as one.
    assert parse_reply("```python\nx = 1\n```\nDONE: failure: no tools").kind == "done"
    done = parse_reply("Looking at the frames:\nDONE: Success - the sponge is in the box.")
    assert (done.kind, done.success, done.note) == ("done", True, "the sponge is in the box.")
    assert parse_reply("done, I think").kind == "unclear"


class _FakeAnthropic:
    """Stands in for the SDK module: records the request, returns a canned message."""

    class APIStatusError(Exception):
        pass

    AuthenticationError = RateLimitError = APIConnectionError = APIStatusError

    def __init__(self, message):
        self.calls: list[tuple[str, dict]] = []
        outer = self

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *exc):
                return None

        def endpoint(name):
            def stream(**request):
                outer.calls.append((name, request))
                return Stream()
            return SimpleNamespace(stream=stream)

        self.Anthropic = lambda: SimpleNamespace(
            messages=endpoint("messages"), beta=SimpleNamespace(messages=endpoint("beta")))


def block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def test_claude_model_sends_the_conversation_and_returns_text_and_the_turn(monkeypatch):
    content = [block("thinking", thinking=""), block("text", text="DONE: "), block("text", text="success")]
    fake = _FakeAnthropic(SimpleNamespace(stop_reason="end_turn", content=content))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    messages = [{"role": "user", "content": [{"type": "text", "text": "Task: x"}]}]
    reply = ClaudeModel(effort="xhigh").reply("SYSTEM", messages)
    assert reply.text == "DONE: success" and reply.content is content  # thinking goes back too
    name, request = fake.calls[0]
    assert name == "beta" and request["fallbacks"] == "default"
    assert request["betas"] == ["server-side-fallback-2026-07-01"]
    assert request["model"] == "claude-opus-5-5" and request["output_config"] == {"effort": "xhigh"}
    assert request["system"][0]["text"] == "SYSTEM" and request["messages"] is messages
    assert "thinking" not in request and "temperature" not in request

    ClaudeModel(fallback=False).reply("SYSTEM", messages)
    name, request = fake.calls[1]
    assert name == "messages" and "fallbacks" not in request and "betas" not in request


@pytest.mark.parametrize("stop_reason, text", [("refusal", "declined"), ("max_tokens", "cut off")])
def test_claude_model_does_not_pass_off_a_refusal_or_a_truncation_as_a_reply(
        monkeypatch, stop_reason, text):
    message = SimpleNamespace(stop_reason=stop_reason, content=[block("text", text="def run")],
                              stop_details=SimpleNamespace(category="cyber"))
    monkeypatch.setitem(sys.modules, "anthropic", _FakeAnthropic(message))
    with pytest.raises(ModelError, match=text):
        ClaudeModel().reply("SYSTEM", [])


def test_missing_credentials_are_reported_as_such(monkeypatch):
    fake = _FakeAnthropic(None)

    def stream(**request):
        raise TypeError('"Could not resolve authentication method. Expected one of api_key..."')

    fake.Anthropic = lambda: SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    with pytest.raises(ModelError, match="no Claude API credentials found"):
        ClaudeModel().reply("SYSTEM", [])


def test_after_a_fallback_only_the_declined_models_text_is_replayed():
    content = [block("thinking"), block("text", text="a"), block("fallback"),
               block("thinking"), block("text", text="b")]
    assert [b.type for b in _echo(content)] == ["text", "fallback", "thinking", "text"]
    assert _echo(content[:2]) == content[:2]
