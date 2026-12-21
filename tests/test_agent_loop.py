"""The agent switch, and a person's own skill run on the rollout's decision channel."""

from __future__ import annotations

import tempfile
import threading

import pytest

from dual_flexiv_control import agent_loop


def test_the_switch_defaults_to_the_agent_and_refuses_anything_else(tmp_path):
    assert agent_loop.enabled(tmp_path) is True
    agent_loop.switch(tmp_path, False)
    assert agent_loop.enabled(tmp_path) is False
    agent_loop.switch(tmp_path, True)
    assert agent_loop.enabled(tmp_path) is True
    with pytest.raises(ValueError):
        agent_loop.switch(tmp_path, "yes")
    agent_loop.path(tmp_path).write_text('{"agent": 1}')
    with pytest.raises(ValueError):
        agent_loop.enabled(tmp_path)


def test_an_operator_selects_one_offered_skill_and_stays_until_it_returns():
    pytest.importorskip("dfc_skill_server")
    from dfc_skill_server.decisions import AgentChannel

    with tempfile.TemporaryDirectory() as private:  # short path, private directory
        channel = AgentChannel(f"{private}/agent.sock", "continuous", None)
        channel.start()
        try:
            decisions = channel.begin("a" * 32, threading.Event())
            offer = {"question": "What next?", "choices": ["hold", "wave"], "context": {"reason": ""},
                     "images": {}, "timeout_s": 60.0}
            chosen, started, result = [], threading.Event(), []

            def rollout():
                chosen.append(decisions.wait_for_skill(offer, lambda: False))
                assert decisions.model == agent_loop.OPERATOR
                started.wait(5)  # the skill runs; then the rollout holds and offers again
                decisions.wait_for_skill({**offer, "context": {"reason": "waved twice"}}, lambda: False)

            def operator():
                result.append(agent_loop.run_skill(channel.path, "a" * 32, "wave", started=started.set))

            threads = [threading.Thread(target=rollout, daemon=True), threading.Thread(target=operator, daemon=True)]
            for thread in threads:
                thread.start()
            threads[1].join(10)
            assert chosen == ["wave"] and result == ["waved twice"]
            with pytest.raises(ValueError, match="does not offer"):
                agent_loop.run_skill(channel.path, "a" * 32, "hold")
            decisions.end("done")
        finally:
            channel.close()


def test_run_skill_is_allowed_only_while_holding_with_the_agent_out():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard.cap_manual import controls

    holding = {"agent": {"attached": False},
               "current": {"launch_id": "a", "rollout": {"state": "holding", "skills": ["wave"]}}}
    assert controls(holding, False, None, "wave")[0] is True
    assert controls(holding, False, None, None)[0] is False
    assert controls(holding, True, None, "wave")[0] is False
    assert controls(holding, None, None, "wave")[0] is False
    assert controls({"agent": {}, "current": None}, False, None, "wave")[0] is False
    attached = {**holding, "agent": {"attached": True, "model": "fable"}}
    allowed, note = controls(attached, False, None, "wave")
    assert not allowed and "fable" in note
    running = {**holding, "current": {"launch_id": "a", "rollout": {"state": "running"}}}
    assert controls(running, False, None, "wave")[0] is False
    job = {"skill": "wave", "launch_id": "a", "state": "running", "message": ""}
    allowed, note = controls(holding, False, job, "wave")
    assert not allowed and note.startswith("Running wave")
    done = {**job, "state": "done", "message": "wave: waved twice"}
    allowed, note = controls(holding, False, done, "wave")
    assert allowed and note.startswith("wave: waved twice")
