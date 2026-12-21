"""Each agent profile has a name, an agent and its own cluster of saved skills; one profile is active."""

import json
import socket

import pytest

from dfc_skill_server.designs import DesignStore
from dual_flexiv_control import agent_profiles as profiles

TOWER = {"rig": "bimanual", "profile": "tower", "task": "tower", "sides": ["left", "right"], "cameras": ["static"]}
SOURCE = "def run(robot):\n    yield robot.action({})\n"


@pytest.fixture
def runtime(tmp_path):
    root = tmp_path / "runtime"
    (root / "agent").mkdir(parents=True, mode=0o700)
    return root


def bank(runtime, ident):
    return DesignStore(runtime / "agent/designs", profiles.scoped(TOWER, ident), set())


def test_a_runtime_without_the_file_has_no_profiles_and_the_first_one_becomes_active(runtime):
    assert profiles.read(runtime) == {"active": None, "profiles": {}} and profiles.active(runtime) is None
    assert profiles.create(runtime, " GPT  Astra ", "astra63") == "gpt-astra"
    assert profiles.create(runtime, "Claude", "fable") == "claude"
    assert profiles.active(runtime) == {"id": "gpt-astra", "name": "GPT Astra", "agent": "astra63"}
    assert profiles.path(runtime).stat().st_mode & 0o777 == 0o600
    profiles.activate(runtime, "claude")
    assert profiles.active(runtime)["agent"] == "fable"


def test_a_name_and_an_agent_change_and_the_id_stays(runtime):
    profiles.create(runtime, "Astra", "astra63")
    profiles.create(runtime, "Claude", "opus")
    profiles.change(runtime, "claude", name="Claude Fable", agent="fable")
    assert profiles.read(runtime)["profiles"]["claude"]["name"] == "Claude Fable"
    for wrong, match in ((dict(name="astra"), "already"), (dict(name=" "), "1 to 40"), (dict(agent="no such!"), "alias")):
        with pytest.raises(profiles.Invalid, match=match):
            profiles.change(runtime, "claude", **wrong)
    with pytest.raises(profiles.Invalid, match="already"):
        profiles.create(runtime, "ASTRA", "astra")
    with pytest.raises(profiles.Invalid, match="active profile cannot be deleted"):
        profiles.delete(runtime, "astra")
    profiles.delete(runtime, "claude")
    assert list(profiles.read(runtime)["profiles"]) == ["astra"]
    with pytest.raises(profiles.Invalid, match="empty or already used"):
        profiles.create(runtime, "Unnamed", "opus")  # The branch prefix of a runtime without profiles.


def test_a_broken_file_is_refused_and_never_read_as_no_profiles(runtime):
    for text in ("{", '{"active": "x", "profiles": {}}', '{"active": null, "profiles": {"a": {"name": "A"}}}',
                 '{"active": "b", "profiles": {"a": {"name": "A", "agent": "opus", "created_at": 1}}}'):
        profiles.path(runtime).write_text(text)
        with pytest.raises(profiles.Invalid):
            profiles.active(runtime)


def test_each_profile_keys_its_own_cluster_as_the_design_store_does(runtime):
    astra, claude, outside = bank(runtime, "astra"), bank(runtime, "claude"), bank(runtime, None)
    assert len({astra.scope, claude.scope, outside.scope}) == 3
    assert profiles.digest(profiles.scoped(TOWER, "astra")) == astra.scope
    assert (astra.bank.name, claude.bank.name, outside.bank.name) == ("astra/tower", "claude/tower", "unnamed/tower")
    assert profiles.digest(profiles.scoped({**TOWER, profiles.KEY: "astra"}, None)) == outside.scope
    astra.save("assemble", source=SOURCE, summary="Astra's")
    assert claude.list() == {} and outside.list() == {}


def test_the_active_profile_names_the_attached_agent(runtime):
    from dual_flexiv_control.policy.auto_agent import _command

    directory = runtime / "agent"
    settings = directory / "auto-attach.yaml"
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(directory / "agent.sock"))
        settings.write_text("agent: opus\nsend_images: true\n")
        assert _command(directory, "launch")[0] == "opus"
        profiles.create(runtime, "Astra", "astra63")
        profiles.create(runtime, "Claude", "fable")
        with pytest.raises(ValueError, match="active agent profile names the agent"):
            _command(directory, "launch")
        settings.write_text("send_images: true\n")
        alias, command = _command(directory, "launch")
        assert alias == "astra63" and command[command.index("--agent") + 1] == "astra63"
        profiles.activate(runtime, "claude")
        assert _command(directory, "launch")[0] == "fable"
        profiles.path(runtime).write_text(json.dumps({"active": "gone", "profiles": {}}))
        with pytest.raises(ValueError):
            _command(directory, "launch")
