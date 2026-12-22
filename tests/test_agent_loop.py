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
                result.append(agent_loop.run_skill(channel.path, "a" * 32, "wave",
                                                   started=lambda session: started.set()))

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


def test_stop_reaches_the_rollout_once_and_never_the_next_skill():
    pytest.importorskip("dfc_skill_server")
    from dfc_skill_server.decisions import AgentChannel

    with tempfile.TemporaryDirectory() as private:
        channel = AgentChannel(f"{private}/agent.sock", "continuous", None)
        channel.start()
        try:
            decisions = channel.begin("a" * 32, threading.Event())
            offer = {"question": "What next?", "choices": ["hold", "wave"], "context": {"reason": "stopped"},
                     "images": {}, "timeout_s": 60.0}
            seen = []

            def rollout():  # a skill is running: poll for the stop as each step does, then hold and offer
                import time
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and not decisions.take_interrupt():
                    time.sleep(0.01)
                seen.append(time.monotonic() < deadline)
                decisions.wait_for_skill(offer, lambda: len(seen) > 1)

            thread = threading.Thread(target=rollout, daemon=True)
            thread.start()
            agent_loop.stop_skill(channel.path, "a" * 32)   # nobody attached: attach, stop, read the hold's offer
            assert seen == [True]
            assert decisions.take_interrupt() is False       # taken once
            seen.append("done")
            thread.join(5)
            decisions.end("done")
        finally:
            channel.close()


def test_stop_skill_is_offered_for_our_own_skill_or_an_unattached_one():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard.cap_manual import can_stop

    running = {"agent": {"attached": False},
               "current": {"launch_id": "a", "rollout": {"state": "running", "skill": "wave"}}}
    assert can_stop(running, False, None) is True
    assert can_stop(running, True, None) is False                     # the agent drives: switch it off first
    attached = {**running, "agent": {"attached": True, "model": "operator"}}
    assert can_stop(attached, False, None) is False
    ours = {"skill": "wave", "launch_id": "a", "state": "running", "session": object()}
    assert can_stop(attached, False, ours) is True
    assert can_stop(attached, False, {**ours, "launch_id": "b"}) is False
    holding = {**running, "current": {"launch_id": "a", "rollout": {"state": "holding"}}}
    assert can_stop(holding, False, ours) is False


def test_a_refresh_gets_a_fresh_offer_and_chooses_nothing():
    pytest.importorskip("dfc_skill_server")
    from dfc_skill_server.decisions import AgentChannel

    with tempfile.TemporaryDirectory() as private:
        channel = AgentChannel(f"{private}/agent.sock", "continuous", None)
        channel.start()
        try:
            decisions = channel.begin("a" * 32, threading.Event())
            built, chosen = [], []

            def offer():   # as the rollout builds one: anew for each peer that attaches
                built.append(1)
                options = {"wave": {"summary": "", "arguments": {}},
                           "build": {"revision": len(built), "designed": True, "arguments": {}}}
                return {"question": "What next?", "choices": ["hold", "wave", "build"],
                        "context": {"reason": "", "options": options}, "images": {}, "timeout_s": 60.0}

            thread = threading.Thread(target=lambda: chosen.append(decisions.wait_for_skill(offer, lambda: bool(chosen))),
                                      daemon=True)
            thread.start()
            assert agent_loop.refresh_skills(channel.path, "a" * 32) == {"build": 1}   # saved skills only
            assert agent_loop.refresh_skills(channel.path, "a" * 32) == {"build": 2}
            assert chosen == [] and thread.is_alive()        # nothing was selected: the rollout still holds
            decisions.end("done")
        finally:
            channel.close()


def test_refresh_is_offered_while_the_rollout_holds_with_nobody_on_its_channel():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard.cap_manual import can_refresh, revisions

    holding = {"agent": {"attached": False},
               "current": {"launch_id": "a", "rollout": {"state": "holding"},
                           "designs": {"build": {"revision": 2}, "aside": {"revision": 1}}}}
    assert can_refresh(holding, False, None) is True
    assert can_refresh(holding, True, None) is False                       # the agent drives
    assert can_refresh({**holding, "agent": {"attached": True}}, False, None) is False
    assert can_refresh(holding, False, {"state": "running", "launch_id": "a"}) is False
    assert can_refresh(holding, False, {"state": "refreshing", "launch_id": "a"}) is False
    assert can_refresh(holding, False, {"state": "done", "launch_id": "a"}) is True
    running = {**holding, "current": {**holding["current"], "rollout": {"state": "running"}}}
    assert can_refresh(running, False, None) is False
    assert can_refresh({"agent": {}, "current": None}, False, None) is False
    assert revisions(holding) == "aside r1, build r2" and revisions({"current": None}) == ""


def test_a_refresh_gives_up_when_the_rollout_makes_no_offer():
    pytest.importorskip("dfc_skill_server")
    from dfc_skill_server.decisions import AgentChannel

    with tempfile.TemporaryDirectory() as private:
        channel = AgentChannel(f"{private}/agent.sock", "continuous", None)
        channel.start()
        try:
            decisions = channel.begin("a" * 32, threading.Event())   # a rollout that offers nothing
            with pytest.raises(TimeoutError):
                agent_loop.refresh_skills(channel.path, "a" * 32, timeout_s=0.3)
            decisions.end("done")
        finally:
            channel.close()


def test_a_refresh_says_what_it_found_even_when_nothing_changed():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard.cap_manual import held, idle_note, reread_note

    status = {"current": {"designs": {"build": {"revision": 2}}},
              "saved_skills": {"tower": {"build": {"revision": 2}}}}
    assert held(status) == {"build": 2} and held({"current": None}) == {}
    assert reread_note({"build": 2}, {"build": 2}) == "Bank read again: nothing new since build r2."
    assert reread_note({}, {}) == "Bank read again: it holds no saved skill for this task."
    assert reread_note({"build": 2, "old": 1}, {"build": 3, "sweep": 1}) == \
        "Bank read again: build r2 → r3; new sweep r1; gone old."
    assert idle_note(status).endswith("which holds tower: build r2.")
    assert idle_note({"saved_skills": {}}).endswith("which holds no saved skill.")
