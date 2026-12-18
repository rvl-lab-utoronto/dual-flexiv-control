"""The program server against a fake eval: catalog, selection, runs, HTTP."""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from conftest import HOME, FakeEpisode
from dfc_program_server.catalog import Catalog, Entry, EntryError
from dfc_program_server.server import ProgramServer, Refused

SKILL_FILE = '''\
ENTRY = {
    "wiggle": {
        "summary": "Move one joint out and back",
        "task": "default",
        "parameters_file": "wiggle",
        "success_status": ["done"],
        "arguments": {
            "side": {"from": "literal", "value": "right"},
            "joint": {"type": "int", "default": 5, "min": 0, "max": 6},
            "amount_rad": {"type": "float", "default": 0.1, "min": 0.0, "max": 0.3, "unit": "rad"},
            "seconds": {"from": "parameters", "key": "timing.seconds"},
        },
    },
}


def wiggle(robot, side, joint, amount_rad, seconds, report=None):
    """Move one joint by ``amount_rad`` and back."""
    start = robot.q(side)
    goal = start.copy()
    goal[joint] += amount_rad
    n = robot.steps(seconds)
    for i in range(1, n + 1):
        yield robot.action({side: start + (goal - start) * i / n})
    for i in range(1, n + 1):
        yield robot.action({side: goal + (start - goal) * i / n})
    report["status"] = "done"


def helper_not_an_entry(x):
    """Not listed."""
    return x
'''

SLOW_PROGRAM = '''\
"""Hold for a long time (to be cancelled)."""


def run(robot):
    yield from robot.hold(30.0)
'''

PARAM_PROGRAM = '''\
"""Report a parameter the operator set."""

ENTRY = {"param_program": {"arguments": {
    "speed": {"type": "float", "default": 0.2, "min": 0.0, "max": 1.0, "key": "motion.speed"}}}}


def run(robot):
    robot.results["seen"] = {"speed": robot.parameters["motion"]["speed"],
                             "keep": robot.parameters["keep"], "status": "ok"}
    yield from robot.hold(0.05)
'''


class FakeClient:
    """Hands out queued episodes, as the stream socket would during an eval."""

    def __init__(self):
        self.episodes: queue.Queue = queue.Queue()
        self.infos: list[dict] = []

    def factory(self, runtime_dir, info):
        self.infos.append(info)
        return self

    def wait_for_episode(self, timeout_s=None):
        try:
            return self.episodes.get(timeout=timeout_s)
        except queue.Empty:
            return None


@pytest.fixture
def skills_dir(tmp_path):
    folder = tmp_path / "skills"
    folder.mkdir()
    (folder / "moves.py").write_text(SKILL_FILE)
    return folder


@pytest.fixture
def server(tmp_path, layout, frames, streams, skills_dir):
    from dfc_program_server.rig import Rig

    runtime = tmp_path / "runtime"
    (runtime / "programs").mkdir(parents=True)
    (runtime / "programs" / "slow_hold.py").write_text(SLOW_PROGRAM)
    (runtime / "programs" / "param_program.py").write_text(PARAM_PROGRAM)
    (runtime / "calibrations").mkdir()
    (runtime / "calibrations" / "wiggle.parameters.json").write_text(
        json.dumps({"timing": {"seconds": 0.2}, "keep": 1}))
    client = FakeClient()

    def rig_factory(rig_name, sides, *, task, cameras, parameters, skills, tools):
        return Rig(layout, cameras=list(frames), rate_hz=100.0, max_joint_vel=1.0,
                   parameters=parameters, skills=skills, home={"right": HOME})

    class Opened:
        def __enter__(self):
            return streams

        def __exit__(self, *exc):
            return None

    s = ProgramServer(runtime, rig="bimanual", skills_dir=skills_dir,
                      client_factory=client.factory, rig_factory=rig_factory,
                      streams_factory=lambda _dir: Opened(),
                      policy_streams_factory=lambda *a: None)
    s.fake_client = client
    yield s
    s.close()


def wait_for(predicate, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# -- catalog --------------------------------------------------------------------


def test_every_package_program_is_an_entry_and_declarations_load_cleanly():
    catalog = Catalog.load()
    programs = {name for name, e in catalog.entries.items() if e.kind == "program"}
    assert {"hold_home", "jenga_stack"} <= programs
    assert programs.isdisjoint({"wooden_jenga", "wooden_jenga_right",
                                "wooden_jenga_sweep", "jenga_take_block"})
    assert catalog.problems == []


def test_skill_entries_come_only_from_declarations(server):
    entries = server.catalog.entries
    assert entries["wiggle"].kind == "skill"
    assert "helper_not_an_entry" not in entries
    arguments = {a["name"]: a for a in entries["wiggle"].to_json()["arguments"]}
    assert arguments["joint"]["operator"] and not arguments["side"]["operator"]


@pytest.mark.parametrize("bad, problem", [
    ('ENTRY = {"nope": {}}\n\ndef f(robot):\n    """x"""\n    yield None\n', "not a public function"),
    ('ENTRY = {"f": {"arguments": {"a": {"type": "colour"}}}}\n\ndef f(robot, a):\n    """x"""\n    yield None\n',
     "needs 'from' or a 'type'"),
    ('ENTRY = {"f": {}}\n\ndef f(robot, a):\n    """x"""\n    yield None\n', "gives no value for ['a']"),
    ('ENTRY = {"f": {}}\n\ndef f(robot):\n    """x"""\n    return 1\n', "is not a generator"),
    ('ENTRY = dict(f={})\n\ndef f(robot):\n    """x"""\n    yield None\n', "plain literal"),
])
def test_a_bad_declaration_is_left_out_and_named(tmp_path, bad, problem):
    (tmp_path / "bad.py").write_text(bad)
    catalog = Catalog.load(skills_dir=tmp_path)
    assert [e for e in catalog.entries.values() if e.kind == "skill"] == []
    assert any(problem in p for p in catalog.problems), catalog.problems


def test_operator_values_are_checked_against_the_declaration(server):
    entry = server.catalog.get("wiggle")
    params = {"timing": {"seconds": 0.2}}
    parameters, values = entry.resolve({"joint": 3}, params)
    assert values == {"joint": 3, "amount_rad": 0.1}
    assert parameters["_entry_arguments"] == {"side": "right", "joint": 3, "amount_rad": 0.1,
                                              "seconds": 0.2}
    for bad, message in [({"joint": 9}, "outside"), ({"joint": 1.5}, "whole number"),
                         ({"amount_rad": True}, "number"), ({"side": "left"}, "no operator argument"),
                         ({"speed": 1}, "no operator argument")]:
        with pytest.raises(EntryError, match=message):
            entry.resolve(bad, params)
    with pytest.raises(EntryError, match="no 'timing.seconds'"):
        entry.resolve({}, {})


def test_a_program_argument_is_written_into_its_parameters(server):
    entry = server.catalog.get("param_program")
    parameters, _ = entry.resolve({"speed": 0.5}, {"keep": 1})
    assert parameters == {"keep": 1, "motion": {"speed": 0.5}}
    # Left alone, it keeps the parameters file's value; absent there, the default.
    parameters, values = entry.resolve({}, {"motion": {"speed": 0.9}})
    assert parameters["motion"]["speed"] == 0.9 and values == {"speed": 0.9}
    assert entry.resolve({}, {})[1] == {"speed": 0.2}
    with pytest.raises(EntryError, match="outside"):
        entry.resolve({}, {"motion": {"speed": 4.0}})  # a filed value is checked too


# -- selection and runs ----------------------------------------------------------------


def test_select_then_a_run_drives_the_eval_and_saves_a_report(server, streams):
    status = server.select("wiggle", {"amount_rad": 0.2})
    assert status["state"] == "armed" and status["selection"]["parameters_file"].endswith(
        "wiggle.parameters.json")
    episode = FakeEpisode(streams).begin()
    server.fake_client.episodes.put(episode)
    assert wait_for(lambda: episode.finished is not None)
    assert wait_for(lambda: server.state == "armed" and server.last_run is not None)
    assert episode.finished[0] is True  # success_status "done" was reported
    joints = np.array([q["right"][5] for q, _ in episode.commands])
    assert joints.max() == pytest.approx(HOME[5] + 0.2, abs=1e-6)
    assert server.fake_client.infos[-1]["entry"] == "wiggle"
    report = server.run_report("run_test")
    assert report["entry"] == "wiggle" and report["success"] is True
    assert report["arguments"] == {"joint": 5, "amount_rad": 0.2}
    assert report["results"]["wiggle"]["status"] == "done"


def test_a_run_for_another_task_is_refused_before_any_target(server, streams):
    server.select("wiggle")
    episode = FakeEpisode(streams).begin()
    episode.task_name = "wooden_jenga"
    server.fake_client.episodes.put(episode)
    assert wait_for(lambda: episode.finished is not None)
    assert episode.finished[0] is False and "for task 'default'" in episode.finished[1]
    assert episode.commands == []


def test_cancel_ends_the_run_and_the_selection_stays_armed(server, streams):
    server.select("slow_hold")
    episode = FakeEpisode(streams).begin()
    server.fake_client.episodes.put(episode)
    assert wait_for(lambda: server.state == "running" and episode.commands)
    with pytest.raises(Refused):
        server.deselect()
    server.cancel()
    assert wait_for(lambda: episode.finished is not None)
    assert episode.finished == (False, "cancelled by the operator")
    assert wait_for(lambda: server.state == "armed")
    assert "cancelled" in server.last_run["error"]


def test_parameters_and_operator_values_reach_the_program(server, streams):
    server.select("param_program", {"speed": 0.7}, parameters_file="wiggle")
    episode = FakeEpisode(streams).begin()
    server.fake_client.episodes.put(episode)
    assert wait_for(lambda: server.last_run is not None)
    assert server.last_run["results"]["seen"] == {"speed": 0.7, "keep": 1, "status": "ok"}
    assert server.last_run["success"] is None  # no success_status: the operator judges


def test_preflight_checks_up_to_the_first_target_without_sending(server):
    server.select("wiggle")
    report = server.preflight()
    assert report["ok"] and report["rows"] == 1
    assert report["first_target"]["right"][5] == pytest.approx(HOME[5] + 0.1 / 20, abs=1e-6)
    full = server.preflight(full=True)
    assert full["ok"] and full["rows"] == 40 and full["results"]["wiggle"]["status"] == "done"


def test_submitted_programs_are_listed_apart_and_cannot_shadow_the_library(server):
    entry = server.submit("agent_try_1", SLOW_PROGRAM)
    assert entry["kind"] == "submitted"
    with pytest.raises(EntryError, match="library"):
        server.submit("hold_home", SLOW_PROGRAM)
    with pytest.raises(EntryError, match="defines no run"):
        server.submit("agent_try_2", "x = 1\n")


def test_nothing_runs_while_idle(server, streams):
    episode = FakeEpisode(streams).begin()
    server.fake_client.episodes.put(episode)
    time.sleep(0.3)
    assert episode.commands == [] and episode.finished is None  # never picked up
    assert server.fake_client.infos == []


# -- HTTP -----------------------------------------------------------------------------


def test_http_api(server):
    from dfc_program_server.http import serve

    httpd = serve(server, port=0, background=True)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        request = urllib.request.Request(
            base + path, data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert call("/status")[1]["state"] == "idle"
        names = {e["name"] for e in call("/catalog")[1]["entries"]}
        assert {"wiggle", "hold_home", "slow_hold"} <= names
        assert call("/select", {"entry": "wiggle", "arguments": {"joint": 99}})[0] == 400
        assert call("/cancel", {})[0] == 409
        code, status = call("/select", {"entry": "wiggle"})
        assert code == 200 and status["state"] == "armed"
        assert call("/preflight", {})[1]["ok"]
        assert call("/log?since=0")[1]["lines"]
        assert call("/nope")[0] == 404
        assert call("/deselect", {})[1]["state"] == "idle"
    finally:
        httpd.shutdown()


# -- the agent's runner ------------------------------------------------------------------

AGENT_PROGRAM = '''\
def run(robot):
    start = robot.q("right")
    goal = start.copy()
    goal[5] += 0.1
    n = robot.steps(0.2)
    for i in range(1, n + 1):
        yield robot.action({"right": start + (goal - start) * i / n})
    robot.results["moved_rad"] = 0.1
'''


def test_the_agent_submits_arms_and_reads_back_a_run(server, streams, tmp_path):
    """The agent's ServerRunner: submit, arm, wait for a person's eval, read the report."""
    import threading

    server_runner = pytest.importorskip("dfc_agent.server_runner")
    from dfc_program_server.http import serve

    httpd = serve(server, port=0, background=True)
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        runner = server_runner.ServerRunner(base, session="t 1", sides=["right"],
                                            parameters_file=None, say=lambda _t: None, poll_s=0.05)
        out = {}
        thread = threading.Thread(
            target=lambda: out.setdefault("ran", runner(AGENT_PROGRAM, tmp_path / "p.py")))
        thread.start()
        assert wait_for(lambda: server.state == "armed")
        assert server.selection.entry.name == "agent_t_1_01" and server.selection.sides == ["right"]
        assert server.selection.entry.kind == "submitted"
        episode = FakeEpisode(streams).begin()  # a person started the eval
        server.fake_client.episodes.put(episode)
        thread.join(timeout=10.0)
        result, home = out["ran"]
        assert result["error"] is None and result["finished"]
        assert result["results"] == {"moved_rad": 0.1}
        assert result["status"]["rejected"] == 0
        assert home["right"] == pytest.approx(HOME)
        assert set(result["before"]) == set(result["after"])
        # A submitted program is never in the library.
        assert "agent_t_1_01" not in {e.name for e in server.catalog.entries.values()
                                      if e.kind != "submitted"}

        # Disarmed from the dashboard while waiting: the agent stops without a run.
        out.clear()
        thread = threading.Thread(
            target=lambda: out.setdefault("ran", runner(AGENT_PROGRAM, tmp_path / "p.py")))
        thread.start()
        assert wait_for(lambda: server.state == "armed"
                        and server.selection.entry.name == "agent_t_1_02")
        server.deselect()
        thread.join(timeout=10.0)
        assert out["ran"] is None
    finally:
        httpd.shutdown()


def test_the_agent_runner_says_how_to_start_a_missing_server():
    server_runner = pytest.importorskip("dfc_agent.server_runner")
    with pytest.raises(server_runner.ProgramServerError, match="serve.sh start"):
        server_runner.ServerRunner("http://127.0.0.1:9", session="x", sides=["right"],
                                   parameters_file=None)
