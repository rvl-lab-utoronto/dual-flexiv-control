"""Agent Manager with real NiceGUI elements and no session or hardware."""

import asyncio
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

nicegui = pytest.importorskip("nicegui")

from dual_flexiv_control.dashboard import cap, cap_library, skill_panel, tasks

BASE = "http://selected-server:28101"
CATALOG = {
    "library": {"commit": "abc"},
    "skills": [{"name": "wave", "file": "wave.py", "summary": "Wave", "record": None}],
    "helpers": [{"name": "measure", "file": "tools.py", "summary": "Read distance"}],
    "files": ["tools.py", "wave.py"],
}
STATUS = {"serving_backend": "dfc-skill-server", "library": CATALOG["library"],
          "catalog_digest": "launchable-skills", "agent": None, "current": None}
PROFILE_CATALOG = {
    "library": {"commit": "def", "repo": "/tmp/new-library"},
    "digest": "profile-only",
    "profiles": [{"name": "reset", "task": "reset", "summary": "Reset the scene",
                  "arguments": [{"name": "count", "type": "int", "default": 2}]}],
    "skills": [], "helpers": [], "files": [],
}


@pytest.fixture
def client(monkeypatch):
    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            yield client
    finally:
        client.delete()


def _at(client, host):
    """As if the browser had reached this page under ``host``."""
    client._request = SimpleNamespace(url=SimpleNamespace(hostname=host, scheme="http"))


def test_dashboard_link_opens_the_agent_manager_service_on_the_same_host(client, monkeypatch):
    _at(client, "rig.example.ts.net")
    panel = skill_panel.SkillPanel(SimpleNamespace(task_name=None))
    panel.point_at("selected-server", 28101)
    panel.catalog, panel.reachable, panel.choice = CATALOG, True, "wave"
    panel.build()
    link, = [e for e in client.elements.values() if e.tag == "a" and "href" in e.props]
    assert any("Agent Manager" in e.content for e in link if isinstance(e, nicegui.ui.html))
    url = urlsplit(link.props["href"])
    assert link.props["target"] == "_blank"
    assert (url.scheme, url.hostname, url.port, url.path) == ("http", "rig.example.ts.net", 8505, "/")
    # The skill server's address never travels through the browser.
    assert parse_qs(url.query) == {"skill": ["wave"]}
    monkeypatch.setenv(skill_panel.AGENT_MANAGER_PORT_ENV, "9001")
    _at(client, "::1")
    assert skill_panel.agent_manager_url(None) == "http://[::1]:9001/"


def test_agent_manager_service_takes_its_server_from_the_command_line_only(client, monkeypatch):
    from dual_flexiv_control.dashboard import agent_manager

    args = agent_manager.parse_args(["--server", "http://127.0.0.1:28100/"])
    assert (args.server, args.host, args.port, args.dashboard_port) == ("http://127.0.0.1:28100", "127.0.0.1", 8505, None)
    for bad in ("127.0.0.1:28100", "https://127.0.0.1:28100", "http://127.0.0.1", "http://u:p@host:1",
                "http://host:1/status", "http://host:1?x=1", "http://host:notaport"):
        with pytest.raises(SystemExit):
            agent_manager.parse_args(["--server", bad])

    pages = {}
    served = {}
    monkeypatch.setattr(nicegui.ui, "page", lambda path, **kw: lambda fn: pages.setdefault(path, fn))
    monkeypatch.setattr(nicegui.ui, "run", lambda **kw: served.update(kw))
    monkeypatch.setattr(nicegui.app, "add_static_files", lambda *a, **kw: None)
    monkeypatch.setattr(cap.ui, "timer", lambda *a, **kw: None)
    agent_manager.main(["--server", "http://127.0.0.1:28100", "--host", "0.0.0.0", "--dashboard-port", "8504"])
    assert (served["host"], served["port"], served["reload"]) == ("0.0.0.0", 8505, False)
    assert set(pages) == {"/"}
    _at(client, "rig.example.ts.net")
    pages["/"](skill="wave")
    back, = [e for e in client.elements.values() if e.tag == "a" and "cap-back" in e.classes]
    assert back.props["href"] == "http://rig.example.ts.net:8504/"
    assert any(getattr(e, "text", "") == "127.0.0.1:28100" for e in client.elements.values())


def test_the_dashboard_does_not_serve_the_agent_manager_page():
    from dual_flexiv_control.dashboard import launch
    import inspect

    source = inspect.getsource(launch)
    assert "/cap" not in source and "import cap" not in source


def test_run_can_select_a_task_only_profile_alongside_legacy_skills(client, monkeypatch):
    panel = skill_panel.SkillPanel(SimpleNamespace(task_name="reset", update=lambda: None))
    panel.point_at("selected-server", 28101)
    panel.visible = True
    panel.catalog, panel.choice = CATALOG, "wave"
    status = {**STATUS, "library": PROFILE_CATALOG["library"], "agent": {"mode": "continuous"},
              "catalog_digest": PROFILE_CATALOG["digest"], "skills": ["reset"]}
    monkeypatch.setattr(skill_panel, "get", lambda base, path, **kw:
                        (200, status if path == "/status" else PROFILE_CATALOG))
    asyncio.run(panel._poll())
    panel.build()
    assert panel.choice is None and panel.selection() == "reset"
    assert panel.problem() is None and panel.entry("wave") is None
    panel._set_value("reset", "count", "3")
    assert panel.launch() == {"skill": "reset", "arguments": {"count": 3}, "continuous": True}
    captions = " ".join(e.content for e in client.elements.values() if isinstance(e, nicegui.ui.html))
    assert "new-library" in captions and "cijntje-skills" not in captions
    panel.catalog = {**PROFILE_CATALOG, "skills": CATALOG["skills"]}
    panel.choose("wave")
    assert panel.launch()["skill"] == "wave"
    panel.choose("reset")
    panel.status = {**status, "agent": None}
    assert panel.entry("reset") is None and panel.launch() is None
    assert panel.entry("wave") is not None


def test_library_clears_previous_code_and_follows_saved_skills_without_refetching(client, monkeypatch):
    view = cap_library.LibraryView(BASE, "wave")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    catalog, requests = CATALOG, []

    def get(base, path):
        requests.append(path)
        if path == "/catalog":
            return 200, catalog
        assert path == "/files/wave.py"
        return 200, {"commit": "abc", "source": "def wave(): pass"}

    monkeypatch.setattr(skill_panel, "get", get)
    asyncio.run(view.update(STATUS))
    assert view.editor.visible
    catalog = {**PROFILE_CATALOG, "profiles": []}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"]}
    asyncio.run(view.update(status))
    assert view.selection == "" and not view.entries and not view.files and not view.saved
    assert "empty" in view.message.text and not view.editor.visible and not view.filebar.visible
    assert not view.description.visible and not view.editor.value and not view.filename.text

    designs = {"reset": {"scan": {"revision": 1, "summary": "Find blocks", "source": "private"}}}
    asyncio.run(view.update({**status, "saved_skills": designs}))
    assert view.selection == ("reset", "scan") and not view.editor.visible
    assert "reset" in view.message.text and "v1" in view.message.text
    assert "private" not in str(view.saved)
    designs["reset"]["scan"].update(revision=2, summary="Find loose blocks")
    designs["other"] = {"scan": {"revision": 3, "summary": "Other setup"}}
    asyncio.run(view.update({**status, "saved_skills": designs}))
    assert view.selection == ("reset", "scan") and "v2" in view.message.text
    assert "Find loose blocks" in [e.text for e in view.description]
    asyncio.run(view.select(("other", "scan")))
    assert "other" in view.message.text and "v3" in view.message.text
    asyncio.run(view.update(status))
    assert view.selection == "" and not view.description.visible and "empty" in view.message.text
    assert requests == ["/catalog", "/files/wave.py", "/catalog"]


def test_profile_opens_committed_declaration_and_shared_code(client, monkeypatch, tmp_path):
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    folder = tmp_path / "agent"
    folder.mkdir(mode=0o700)
    prompt = folder / "system_prompt.txt"
    prompt.write_text("My dashboard instructions")
    prompt.chmod(0o600)
    view = cap_library.LibraryView("http://127.0.0.1:28100", "jenga_reset")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    catalog = {**PROFILE_CATALOG, "profile_inspection": True, "profiles": [
        {"name": "jenga_reset", "task": "jenga_reset", "summary": "Build a tower"}]}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"],
              "runtime_dir": str(tmp_path)}
    source = json.dumps({"jenga_reset": {"arguments": {"blocks_per_layer": {"value": 3}}}})
    responses = {"/catalog": catalog, "/profiles/jenga_reset/source":
                 {"profile": "jenga_reset", "file": "skills/profiles.json", "commit": "def", "source": source}}
    monkeypatch.setattr(skill_panel, "get", lambda base, path: (200, responses[path]))
    asyncio.run(view.update(status))
    assert view.selection == "jenga_reset" and view.editor.value == source
    assert view.editor.language == "JSON" and not view.editor.enabled
    asyncio.run(view.select("jenga_reset", part="Task YAML"))
    assert view.editor.language == "YAML" and "language_instruction" in view.editor.value
    assert "Local checkout" in view.filename.text
    # The platform's own source and the agent prompt are not parts of a task's page.
    for label in ("Prompt source", "Agent decisions", "Skill runner"):
        asyncio.run(view.select("jenga_reset", part=label))
        assert view.part == "Profile" and view.editor.value == source
    assert list(cap_library._policy_files(view.base, catalog["profiles"][0])) == ["Task YAML"]
    assert not cap_library._policy_files(BASE, catalog["profiles"][0])
    assert "Task YAML" not in cap_library._policy_files(view.base, {"task": "../private"})


@pytest.mark.parametrize("reviewer", [False, True])
def test_prompt_editor_uses_only_the_saved_role_text(client, monkeypatch, tmp_path, reviewer):
    base = "http://localhost:28100"
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    monkeypatch.setattr(skill_panel, "get", lambda *_: (200, {**STATUS, "runtime_dir": str(tmp_path)}))
    monkeypatch.setattr(nicegui.ui, "notify", lambda *a, **kw: None)
    view = cap.SystemPromptView(base, reviewer=reviewer)
    assert not view.button.visible
    asyncio.run(view.show())
    assert not view.dialog.value
    view.button.set_visibility(True)
    asyncio.run(view.show())
    assert view.field.value == "" and not view.save.enabled
    view.field.set_value(" ")
    assert not view.save.enabled
    draft = "My instructions.\nKeep this trailing newline.\n"
    view.field.set_value(draft)
    assert view.save.enabled
    with pytest.raises(ValueError, match="local skill server"):
        cap_library.save_system_prompt(BASE, view.original, "remote", reviewer)
    asyncio.run(view.submit())
    assert not view.dialog.value
    path = tmp_path / "agent" / ("reviewer_prompt.txt" if reviewer else "system_prompt.txt")
    assert path.read_text() == draft and path.stat().st_mode & 0o777 == 0o600
    assert cap_library.read_system_prompt(not reviewer) == ""
    with pytest.raises(ValueError, match="changed elsewhere"):
        cap_library.save_system_prompt(base, view.original, "stale", reviewer)
    asyncio.run(view.show())
    assert view.field.value == draft and not view.save.enabled
    view.field.set_value("Edited")
    asyncio.run(view.submit())
    assert cap_library.read_system_prompt(reviewer) == "Edited"


def test_prompt_editor_rejects_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(cap_library, "_runtime_dir", lambda: str(tmp_path))
    directory = tmp_path / "agent"
    directory.mkdir(mode=0o700)
    (directory / "system_prompt.txt").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="private"):
        cap_library.read_system_prompt()


def test_prompt_editor_uses_local_task_and_rechecks_policy(client, monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "TASK_GROUP_DIR", tmp_path)
    path = tmp_path / "reset.yaml"
    path.write_text('language_instruction: "Initial prompt"\n')
    base = "http://localhost:28100"
    status = {**STATUS, "library": PROFILE_CATALOG["library"], "catalog_digest": PROFILE_CATALOG["digest"],
              "runtime_dir": cap_library._runtime_dir()}
    catalog = PROFILE_CATALOG
    monkeypatch.setattr(skill_panel, "get", lambda base, path: (200, status if path == "/status" else catalog))

    for host, runtime in [(BASE, status["runtime_dir"]), (base, "/other"), (base, status["runtime_dir"])]:
        view = cap_library.LibraryView(host, "reset")
        monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
        asyncio.run(view.update({**status, "runtime_dir": runtime}))
        buttons = [e.text for e in view.description.descendants() if isinstance(e, nicegui.ui.button)]
        assert ("Edit task prompt" in buttons) == (host == base and runtime == status["runtime_dir"])
        expected = "Initial prompt" if host == base and runtime == status["runtime_dir"] else "Reset the scene"
        assert view.profiles["reset"]["summary"] == expected
        assert expected in [e.text for e in view.description if isinstance(e, nicegui.ui.label)]
    asyncio.run(view._edit_prompt("reset", "reset"))
    draft, = [e for e in view.prompt_dialog.descendants() if isinstance(e, nicegui.ui.textarea)]
    assert draft.value == "Initial prompt"
    draft.set_value("Edited")
    asyncio.run(view.update({**status, "last_run": {"launch_id": "new"}}))
    assert draft.value == "Edited" and view.prompt_dialog.value
    with pytest.raises(ValueError, match="local skill server"):
        cap_library._save_prompt(BASE, "reset", "reset", "Initial prompt", "Edited")
    catalog = {**PROFILE_CATALOG, "profiles": [{"name": "reset", "task": "another"}]}
    with pytest.raises(ValueError, match="verify the task"):
        cap_library._save_prompt(base, "reset", "reset", "Initial prompt", "Edited")
    assert tasks.read_task_prompt("reset") == "Initial prompt"
    catalog = PROFILE_CATALOG
    cap_library._save_prompt(base, "reset", "reset", "Initial prompt", "Edited")
    assert tasks.read_task_prompt("reset") == "Edited"
    asyncio.run(view.update(status))
    assert view.profiles["reset"]["summary"] == "Edited"
    assert PROFILE_CATALOG["profiles"][0]["summary"] == "Reset the scene"


def test_profile_summary_tracks_shared_task_edits_without_a_new_commit(client, monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "TASK_GROUP_DIR", tmp_path)
    path = tmp_path / "goal.yaml"
    path.write_text('language_instruction: "Original goal"\n')
    catalog = {**PROFILE_CATALOG, "profile_inspection": True, "profiles": [
        {"name": "one", "task": "goal", "summary": "Old description"}, {"name": "two", "task": "goal"}]}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"],
              "runtime_dir": cap_library._runtime_dir()}
    source = json.dumps({"one": {"task": "goal"}})
    responses = {"/catalog": catalog, "/profiles/one/source":
                 {"profile": "one", "file": "skills/profiles.json", "commit": "def", "source": source}}
    monkeypatch.setattr(skill_panel, "get", lambda base, path: (200, responses[path]))
    view = cap_library.LibraryView("http://localhost:28100", "one")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    asyncio.run(view.update(status))
    assert view.profiles["one"]["summary"] == view.profiles["two"]["summary"] == "Original goal"
    view.search.set_value("center")
    prompt = "Restore the tower.\n\nPlace it in the center."
    tasks.save_task_prompt("goal", prompt, expected="Original goal")
    asyncio.run(view.update(status))
    assert view.profiles["one"]["summary"] == view.profiles["two"]["summary"] == prompt
    assert prompt in [e.text for e in view.description if isinstance(e, nicegui.ui.label)]
    assert {e.text for e in view.nav.descendants() if isinstance(e, nicegui.ui.label)} >= {"one", "two"}
    assert view.editor.value == source
    path.write_text("invalid: [")
    asyncio.run(view.update(status))
    assert "unavailable" in view.profiles["one"]["summary"]
    path.write_text('language_instruction: "Restored"\n')
    asyncio.run(view.update(status))
    assert view.profiles["one"]["summary"] == "Restored"


def test_saved_source_tracks_version_and_keeps_pinned_version_during_updates(client, monkeypatch):
    view = cap_library.LibraryView(BASE, "")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    catalog = {**PROFILE_CATALOG, "profile_inspection": True, "profiles": []}
    entry = {"revision": 1, "summary": "Look", "digest": "a"}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"],
              "saved_skills": {"reset": {"scan": entry}}}
    source = 'raise RuntimeError("do not execute")'
    calls = []

    def get(base, path):
        calls.append(path)
        if path == "/catalog":
            return 200, catalog
        assert path.startswith("/profiles/reset/designs/scan/source?revision=")
        n = int(path.split("=")[-1])
        spec = {"source": source} if n == 1 else {"steps": ["inspect", "place"]}
        return 200, {"profile": "reset", "commit": "def", "name": "scan", "revision": n,
                     "digest": "a" if n == 1 else "b", "summary": f"Revision {n}", **spec}

    monkeypatch.setattr(skill_panel, "get", get)
    asyncio.run(view.update(status))
    assert view.editor.visible and view.editor.value == source
    assert view.filename.text == "scan-r1.source.py" and not view.editor.enabled
    asyncio.run(view.update(status))
    assert len(calls) == 2
    entry.update(revision=2, digest="b")
    asyncio.run(view.update(status))
    assert json.loads(view.editor.value) == {"steps": ["inspect", "place"]}
    assert view.editor.language == "JSON"
    view.focus(("reset", "scan"), 1)
    asyncio.run(view.update(status))
    assert view.editor.value == source and view.editor.language == "Python"
    entry.update(revision=3)
    asyncio.run(view.update(status))
    assert view.editor.value == source and view.version == 1
    assert any(getattr(e, "text", None) == "Revision 1" for e in view.description)
    assert len(calls) == 4
    asyncio.run(view.select(("reset", "scan")))
    assert view.editor.visible
    entry.update(digest="unexpected")
    asyncio.run(view.update(status))
    assert not view.editor.visible and "changed" in view.message.text
    view.focus(("reset", "scan"), 9)
    asyncio.run(view.update(status))
    assert not view.editor.visible and "Revision 9 is unavailable" in view.message.text


def test_profile_only_on_older_server_shows_labeled_metadata(client, monkeypatch):
    view = cap_library.LibraryView(BASE, "reset")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    monkeypatch.setattr(skill_panel, "get", lambda base, path: (200, PROFILE_CATALOG))
    asyncio.run(view.update({**STATUS, "library": PROFILE_CATALOG["library"],
                             "catalog_digest": PROFILE_CATALOG["digest"]}))
    assert view.editor.visible and "Catalog metadata" in view.filename.text
    assert "Reset the scene" in view.editor.value


def test_slow_revision_response_cannot_overwrite_a_new_selection(client, monkeypatch):
    view = cap_library.LibraryView(BASE, "reset")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    catalog = {**PROFILE_CATALOG, "profile_inspection": True}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"],
              "saved_skills": {"reset": {"scan": {"revision": 2, "digest": "b"}}}}
    waiting, release = asyncio.Event(), asyncio.Event()

    async def io_bound(fn, base, path):
        if path == "/catalog":
            return 200, catalog
        if path == "/profiles/reset/source":
            return 200, {"profile": "reset", "file": "profiles.json", "commit": "def", "source": "{}"}
        if path.endswith("?revision=1"):
            waiting.set()
            await release.wait()
            return 200, {"profile": "reset", "name": "scan", "commit": "def", "revision": 1,
                         "digest": "a", "source": "stale"}
        assert path.endswith("?revision=2")
        return 200, {"profile": "reset", "name": "scan", "commit": "def", "revision": 2,
                     "digest": "b", "source": "latest"}

    async def switch():
        await view.update(status)
        first = asyncio.create_task(view.select(("reset", "scan"), version=1))
        await asyncio.wait_for(waiting.wait(), 1)
        await view.select(("reset", "scan"))
        release.set()
        await first

    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    asyncio.run(switch())
    assert view.editor.value == "latest" and view.filename.text == "scan-r2.source.py"


def test_source_target_for_continuous_runs_links_profile_or_specific_design():
    item = {"commit": "abc", "profile": "reset", "rollout": {}, "designs": {"look": {"revision": 2}}}
    status = {**STATUS, "skills": ["reset"], "current": item}
    assert cap._source_target(status) == ("reset", None)
    item["rollout"]["skill"] = "look"
    assert cap._source_target(status) == (("reset", "look"), 2)
    item["rollout"]["design_revision"] = 1
    assert cap._source_target(status) == (("reset", "look"), 1)
    item["commit"] = "older"
    assert cap._source_target(status) is None


def test_library_follows_commit_and_never_executes_or_mislabels_source(client, monkeypatch):
    jumps = []
    requests = []
    view = cap_library.LibraryView(BASE, "wave")
    monkeypatch.setattr(view.editor, "reveal_line", jumps.append)
    source = 'raise RuntimeError("do not execute")\n\ndef measure():\n    pass\n'
    catalog = CATALOG
    response = (200, {"source": source, "commit": "abc"})

    def get(base, path):
        assert base == BASE
        requests.append(path)
        if path == "/catalog":
            return 200, catalog
        if path == "/files/tools.py":
            return response
        assert path == "/files/wave.py"
        return 200, {"source": "def wave(): pass", "commit": "abc"}

    monkeypatch.setattr(skill_panel, "get", get)
    asyncio.run(view.update(STATUS))
    assert view.selection == "wave" and not view.editor.enabled
    asyncio.run(view.select("measure"))
    assert view.editor.value == source and jumps == [1, 3]
    asyncio.run(view.update(STATUS))
    assert requests == ["/catalog", "/files/wave.py", "/files/tools.py"]
    asyncio.run(view.update({**STATUS, "last_run": {"launch_id": "second"}}))
    assert jumps == [1, 3]  # A ledger update does not move the reader.
    # A helper-only change leaves the launchable entry digest unchanged.
    status = {**STATUS, "library": {"commit": "def"}}
    asyncio.run(view.update(status))
    assert not view.editor.visible  # The catalog and header are from different snapshots.
    catalog = {**CATALOG, "library": status["library"]}
    asyncio.run(view.update(status))
    assert not view.editor.visible  # The file and catalog disagree too.
    response = (200, {"source": source + "# updated\n", "commit": "def"})
    asyncio.run(view.update(status))
    assert view.editor.visible and view.editor.value.endswith("# updated\n")
    assert view.selection == "measure" and jumps[-1] == 3


def test_older_server_only_offers_launchable_sources():
    legacy = {"skills": CATALOG["skills"], "helpers": CATALOG["helpers"]}
    assert cap_library.source_path(legacy, "wave.py") == "/skills/wave/source"
    assert cap_library.source_path(legacy, "tools.py") is None
    assert cap_library.source_path(CATALOG, "../absent.py") is None


def test_active_history_tracks_launch_not_dashboard_selection_or_next_peer(client):
    view = cap.RunView()
    view.update(STATUS)
    assert not view.grid.visible and "No active run" in view.idle.text
    pending = {"question": "<script>?", "choices": ["yes", "no"], "context": {"stage": "<pick>"},
               "default": "no", "selected": "no", "status": "pending", "timeout_s": 5}
    current = {"run_id": "reused", "launch_id": "a", "agent_mode": "assisted",
               "agent_model": "human", "agent_attached": False, "skill": "play",
               "decisions": [pending], "results": {"stage": "checking"}}
    next_agent = {"skill": "wave", "model": "other", "mode": "shadow", "attached": True}
    view.update({**STATUS, "agent": next_agent, "current": current})
    assert "play" in view.summary.content and "checking" in view.results.content
    assert "human · assisted · disconnected" in view.agent.content
    row, = view.rows
    assert "Selected" not in row.content and "pending" in row.content
    assert "&lt;script&gt;" in row.content and "&lt;pick&gt;" in row.content
    answer = {**pending, "status": "accepted", "reply": "yes", "selected": "yes", "latency_ms": 50}
    last = {**current, "decisions": [answer], "seconds": 8, "success": True}
    view.update({**STATUS, "last_run": last, "agent": next_agent})
    assert view.idle.visible and "other" in view.idle.text and "Last run" in view.summary.content
    assert "human" in view.agent.content and "other" not in view.agent.content
    assert view.rows == [row] and "50 ms" in row.content and "Selected</dt><dd>yes" in row.content
    view.update({**STATUS, "current": {**current, "launch_id": "b", "decisions": []}})
    assert not view.rows and row.is_deleted and "Waiting" in view.empty.text


def test_shadow_reply_is_distinct_from_the_selected_default():
    text = cap.decision_html(3, {"status": "accepted", "question": "Continue?", "shadow": True,
                                "reply": "stop", "selected": "continue", "default": "continue"})
    assert "#3 · Shadow" in text and "Reply</dt><dd>stop" in text
    assert "Selected</dt><dd>continue" in text


def test_profile_stays_distinct_from_the_current_skill():
    item = {"profile": "table", "skill": None, "agent_mode": "continuous",
            "rollout": {"state": "holding", "skill": None, "attempt": 0}}
    details = cap._run_details(item, True)
    assert "Profile · table" in details and "Waiting for first skill" in details
    assert "None" not in details and "Running" not in details
    item.update(skill="pick", rollout={"state": "running", "skill": "pick", "attempt": 1})
    details = cap._run_details(item, True)
    assert "Profile · table" in details and "Running · pick" in details
    assert "Running · table" not in details


def test_agent_tool_activity_omits_source_and_images():
    event = {"status": "accepted", "question": "What next?", "tools": ["python", "check", "run"],
             "digest": "a" * 64, "selected": "run",
             "tool_calls": [{"name": "python", "status": "ok", "latency_ms": 20.3,
                             "code": "private-code", "image": "private-image"},
                            {"name": "check", "status": "error", "latency_ms": 600.2}]}
    html = cap.decision_html(1, event)
    assert "python ok (20 ms)" in html and "check error (600 ms)" in html
    assert "a" * 12 in html and "private" not in html


def test_saved_profiles_are_visible_without_a_run_but_source_and_arguments_are_private(client):
    view = cap.RunView()
    saved = {"<profile>": {"<pair>": {"revision": 3, "summary": "Look & <pick>",
                                      "steps": ["scan", "<pick>"], "arguments": "private-args"},
                           "scan": {"revision": 1, "source": "private-source"}}}
    view.update({**STATUS, "saved_skills": saved})
    assert view.idle.visible and view.saved.visible and not view.grid.visible
    html = view.saved.content
    assert "Saved skills by profile" in html and "&lt;profile&gt;" in html
    assert "&lt;pair&gt;" in html and "v3" in html and "Look &amp; &lt;pick&gt;" in html
    assert "scan → &lt;pick&gt;" in html and "private" not in html
    view.update(STATUS)
    assert not view.saved.visible and not view.saved.content


@pytest.mark.parametrize("model", [
    "anthropic:claude-opus-5-5", "openai:gpt-6-astra", "openai:gpt-6.2-astra", "openai:gpt-6.3-astra",
])
def test_agent_session_shows_saved_skills_checked_prefix_and_remaining_sequence(client, model):
    view = cap.RunView()
    steps = ["scan", "place", "report"]
    event = {"status": "accepted", "selected": steps, "reply": steps, "question": "What next?",
             "tools": ["python", "check", "run", "design", "inspect", "compose"],
             "tool_calls": [
                 {"name": "design", "status": "ok", "latency_ms": 8, "skill": "scan",
                  "revision": 2, "source": "private-code"},
                 {"name": "check", "status": "ok", "latency_ms": 352, "skill": "scan",
                  "rows": 1, "stage": "<handoff>", "image": "private-image"},
             ]}
    item = {"profile": "table", "launch_id": "a", "agent_mode": "continuous",
            "agent_model": model, "agent_attached": True,
            "rollout": {"state": "running", "skill": "scan", "attempt": 1, "remaining": steps[1:]},
            "designs": {"scan": {"revision": 2, "summary": "<scan>"}}, "decisions": [event]}
    view.update({**STATUS, "saved_skills": {"table": item["designs"]}, "current": item})
    assert not view.idle.visible and not view.saved.visible
    assert "Saved skills" in view.designs.content and "&lt;scan&gt;" in view.designs.content
    assert "Running · scan" in view.summary.content and "place → report" in view.summary.content
    header = view.agent.content
    assert model in header and "Agent tab" in header
    assert "Agent session" in header and "continuous · attached" in header
    assert "recent local history" in header and "sequential API request" in header
    assert "Reconnecting starts a new conversation" in header and "no hosted thread" in header
    assert "frozen observation" in header and "only the first step" in header
    row, = view.rows
    assert "design · inspect · check · choose" in row.content
    assert "python" not in row.content and "private" not in row.content
    assert "scan → place → report" in row.content and "scan · v2" in row.content
    assert "check ok (352 ms)" in row.content and "scan · 1 row · &lt;handoff&gt;" in row.content
    failure = {"state": "holding", "check_error": "bad <target>", "reason": "bad <target>"}
    view.update({**STATUS, "current": {**item, "rollout": failure}})
    html = view.summary.content
    assert "Holding last target" in html and "Check failed" in html
    assert html.count("bad &lt;target&gt;") == 1 and "Remaining steps" not in html
    view.update({**STATUS, "last_run": item, "saved_skills": {"table": item["designs"]}})
    assert "Remaining steps" not in view.summary.content and "Last run" in view.summary.content
    assert view.saved.visible and not view.designs.content and "Last agent session" in view.agent.content


@pytest.mark.parametrize("model", ["anthropic:claude-opus-5-5", "openai:gpt-6.3-astra"])
def test_agent_simulation_tools_match_offered_coding_capabilities(model):
    event = {"model": model, "tools": [
        "python", "check", "run", "design", "inspect", "compose", "simulate",
        "list_simulations", "inspect_simulation", "save_simulation", "simulation_job", "replay", "remember",
    ]}
    html = cap.decision_html(1, event)
    assert "list_simulations · inspect_simulation · save_simulation · simulation_job" in html
    assert "choose · replay · remember" in html
    assert "develop_simulation" not in html
    event["tools"].append("develop_simulation")
    assert "develop_simulation" in cap.decision_html(1, event)


def test_opus_on_legacy_server_only_shows_available_tools():
    html = cap.decision_html(1, {"model": "anthropic:claude-opus-5-5",
                                 "tools": ["python", "check", "run"]})
    assert "choose · python · check · run" in html and "design" not in html


def test_short_check_shows_outstanding_longer_recheck():
    html = cap._tool_activity([{"name": "check", "status": "ok", "latency_ms": 30,
                                "rows": 1, "recheck_rows": 100}])
    assert "warning" in html and "1 row · Recheck 100 rows or revise" in html


@pytest.fixture
def transcript(tmp_path, monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "clients/dfc_agent/src"))
    from dfc_agent.transcript import Transcript

    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    socket = tmp_path / "agent" / "agent.sock"
    socket.parent.mkdir(mode=0o700)
    recorder = Transcript(socket)
    recorder.begin("a" * 32, "offer1")
    return recorder


def _send(transcript, messages, model="claude-opus-5-5"):
    import json
    request = {"messages": messages, "model": model, "tools": [{"name": "inspect"}]}
    transcript.request(SimpleNamespace(method="POST", url=SimpleNamespace(path="/v1/messages"),
                                       headers={"x-api-key": "secret"}, content=json.dumps(request).encode()))
    return request


@pytest.mark.parametrize(("model", "label"), [("claude-opus-5-5", "Opus"), ("gpt-6.3-astra", "GPT-6.3 Astra")])
def test_conversation_follows_latest_and_pins_earlier_requests(client, transcript, model, label):
    import json
    import sqlite3
    from dual_flexiv_control.dashboard.cap_conversation import ConversationView, _read, format_call

    prompt = {"role": "user", "content": [{"type": "text", "text": "Task & <test>"},
                                          {"type": "image", "source": {"media_type": "image/jpeg",
                                                                      "data": "anBlZw=="}}]}
    request = _send(transcript, [prompt], model)
    view = ConversationView("http://127.0.0.1:28100")
    item = {"launch_id": "a" * 32}
    asyncio.run(view.update({"current": item}))
    assert f"Waiting for {label}" in view.body.content
    assert view.call["request"] == request
    assert "Task &amp; &lt;test&gt;" in view.body.content and "base64,anBlZw==" in view.body.content
    content = [{"type": "text", "text": "Inspect first."},
               {"type": "tool_use", "name": "inspect", "input": {"code": "print(1)\n1+1"}, "id": "t"}]
    response = {"role": "assistant", "content": content, "stop_reason": "tool_use"}
    transcript.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(response).encode()))
    result = {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "<script>"}]}
    transcript.result(result)
    asyncio.run(view.update({"current": item}))
    assert view.call == dict(request=request, response=response, result=result, failure=None)
    assert f"Selected response · {label}" in view.body.content and f"{label}</strong>" in view.body.content
    assert "Inspect first." in view.body.content and "print(1)\n1+1" in view.body.content
    assert "&lt;script&gt;" in view.body.content and "secret" not in format_call(view.call, True)
    assert _read(transcript.path, 0, view.revision)[2] is None
    view.picker.value = 1
    replay = _send(transcript, [prompt, {"role": "assistant", "content": content},
                                {"role": "user", "content": [result]}], model)
    asyncio.run(view.update({"current": item}))
    assert view.call["request"] == request and len(view.picker.options) == 3
    view.picker.value = 0
    asyncio.run(view.update({"last_run": item}))
    assert view.call["request"] == replay and "Earlier messages" in view.body.content
    with sqlite3.connect(transcript.path) as db:
        assert db.execute("SELECT count(*) FROM messages").fetchone() == (3,)
    asyncio.run(view.update({"current": {"launch_id": "b" * 32}}))
    assert not view.call and not view.body.content and "No local" in view.title.text


def test_transcript_reconnect_and_network_failure(client, transcript):
    from dfc_agent.transcript import Transcript
    from dual_flexiv_control.dashboard.cap_conversation import _read, transcript_path

    message = {"role": "user", "content": [{"type": "text", "text": "Task"}]}
    _send(transcript, [message])
    transcript.failure(TimeoutError("never record this"))
    attached = Transcript(transcript.directory.parent / "agent.sock")
    attached.begin("a" * 32, "offer2")
    _send(attached, [message])
    options, _, call = _read(transcript.path, 1, None)
    assert call["failure"] == "TimeoutError" and "never record" not in str(call)
    assert "Session 2" in options[2] and "Session 1" in options[1]
    assert transcript_path("http://other-server:28100", "a" * 32) is None
    assert transcript_path("http://127.0.0.1:28100", "../../secret") is None
    attached.begin("../../secret", "offer3")
    _send(attached, [message])
    assert attached.path is None


def test_transcript_marks_retried_requests_without_recording_http_errors(transcript):
    import sqlite3

    _send(transcript, [])
    transcript.response(SimpleNamespace(is_success=False))
    _send(transcript, [])
    with sqlite3.connect(transcript.path) as db:
        assert db.execute("SELECT failure FROM calls ORDER BY id").fetchall() == [
            ("Retried by SDK",), (None,)]


def test_episode_context_reads_first_request_across_sessions(client, transcript):
    from dual_flexiv_control.dashboard.cap_conversation import ConversationView

    task = {"task": "Build <one> layer", "image_order": ["left"],
            "memory_index": ["grasp", "system.last_failure"],
            "memories": [{"key": "system.last_review", "text": "line one\n<line two>", "updated_at": 42},
                         {"launch_id": "a" * 32, "text": "prior\n<assessment>", "updated_at": 41}],
            "last_review": {"text": "graded\n<now>", "updated_at": 43, "launch_id": "c" * 32},
            "earlier_reviews": [{"launch_id": "b" * 32, "text": "before\n<that>", "updated_at": 40}],
            "unfamiliar_field": {"extra": True}}
    message = {"role": "user", "content": [
        {"type": "text", "text": json.dumps(task)},
        {"type": "image", "source": {"media_type": "image/jpeg", "data": "anBlZw=="}}]}
    transcript.record_request(model="gpt-6.3-astra", system="Original <prompt>", messages=[message],
                              tools=[{"name": "inspect", "input_schema": {"type": "object"}}], max_tokens=1024)
    transcript.record_response(SimpleNamespace(content=[SimpleNamespace(type="text", text="Later response")],
                                               stop_reason="end_turn"))
    transcript.session = "new session"
    transcript.begin("a" * 32, "offer2")
    _send(transcript, [{"role": "user", "content": [{"type": "text", "text": "Later input"}]}])
    view = ConversationView("http://localhost:28100")
    asyncio.run(view.update({"current": {"launch_id": "a" * 32}}))
    assert view.initial.button.visible and view.initial.body.content == ""
    asyncio.run(view.initial.show())
    html = view.initial.body.content
    assert view.initial.dialog.value and view.picker.value == 0 and view.heading.text == "Request #2"
    assert "First recorded request #1" in html and "Original &lt;prompt&gt;" in html
    assert "Build &lt;one&gt; layer" in html and "base64,anBlZw==" in html
    assert "system.last_review" in html and "line one\n&lt;line two&gt;" in html
    assert "Earlier review · aaaaaaaa" in html and "prior\n&lt;assessment&gt;" in html
    assert "Review of the last episode" in html and "graded\n&lt;now&gt;" in html
    assert "Earlier review · bbbbbbbb" in html and "before\n&lt;that&gt;" in html
    assert "Memory index · 2" in html and "system.last_failure" in html
    assert all(k in html for k in ("updated_at", "unfamiliar_field", "inspect", "input_schema", "1024"))
    assert "Later" not in html and "<prompt>" not in html
    asyncio.run(view.update({"current": {"launch_id": "b" * 32}}))
    assert not view.initial.button.visible and view.initial.path is None


def test_review_context_matches_selected_local_launch(client, transcript):
    from dual_flexiv_control.dashboard.cap_reviews import ReviewsView

    root = transcript.directory.parents[1]
    for launch in ("a" * 32, "b" * 32):
        transcript.begin(launch, "offer")
        _send(transcript, [{"role": "user", "content": [{"type": "text", "text": f"Task {launch}"}]}])
        job = root / "agent" / "reflections" / launch
        job.mkdir(parents=True)
        (job / "status.json").write_text(json.dumps({"status": "local", "updated_at": 30, "launch_id": launch}))
    view = ReviewsView("http://localhost:28100")
    status = {"serving_backend": "dfc-skill-server", "runtime_dir": str(root)}
    asyncio.run(view.update(status))
    latest = list(view.picker.options)[1]
    assert view.initial.path.stem == latest
    earlier = list(view.picker.options)[2]
    view.picker.set_value(earlier)
    assert not view.initial.button.visible
    asyncio.run(view.update(status))
    asyncio.run(view.initial.show())
    assert f"Task {earlier}" in view.initial.body.content and latest not in view.initial.body.content
    asyncio.run(view.update({}))
    assert not view.initial.button.visible and view.initial.path is None


def test_conversation_request_list_and_picker_share_selection(client, transcript):
    import json
    from dual_flexiv_control.dashboard.cap_conversation import ConversationView

    prompt = {"role": "user", "content": [{"type": "text", "text": "Task"}]}
    _send(transcript, [prompt])
    response = {"content": [{"type": "tool_use", "id": "x", "name": "choose",
                             "input": {"choice": "<step>"}}]}
    transcript.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(response).encode()))
    view = ConversationView("http://localhost:28100")
    status = {"current": {"launch_id": "a" * 32}}
    asyncio.run(view.update(status))
    assert view.reader.visible and not view.empty.visible
    assert "&lt;step&gt;" in view.rows[1].content and "<step>" not in view.rows[1].content
    assert view.follow.props["aria-pressed"] == "true"

    view._toggle_follow()  # Pin the current request before another decision arrives.
    transcript.begin("a" * 32, "offer2")
    _send(transcript, [prompt])
    asyncio.run(view.update(status))
    assert list(view.rows) == [2, 1] and view.picker.value == 1
    assert view.rows[1].props["aria-current"] == "true"
    assert "Decision 1" in view.context.text and "Selected response" in view.body.content
    assert view.follow.props["aria-pressed"] == "false"

    view._toggle_follow()
    asyncio.run(view.update(status))
    assert view.rows[2].props["aria-current"] == "true"
    assert "Decision 2" in view.context.text and "Waiting for Opus" in view.body.content
    view.raw.set_value(True)
    assert "Request JSON" in view.body.content and "cap-trace" not in view.body.content
    asyncio.run(view.update({"current": {"launch_id": "b" * 32}}))
    assert view.empty.visible and not view.reader.visible


def test_conversation_scrolls_on_new_content_and_resuming_follow(client, transcript, monkeypatch):
    import json
    from dual_flexiv_control.dashboard.cap_conversation import ConversationView

    prompt = {"role": "user", "content": [{"type": "text", "text": "Task"}]}
    _send(transcript, [prompt])
    view = ConversationView("http://localhost:28100")
    asyncio.run(view.update({"current": {"launch_id": "a" * 32}}))
    scrolled = []
    monkeypatch.setattr(view, "_scroll_to_bottom", lambda: scrolled.append(view.body.content))

    def poll(*, expect_scroll):
        asyncio.run(view.refresh())
        assert scrolled == ([view.body.content] if expect_scroll else [])
        scrolled.clear()

    response = {"content": [{"type": "tool_use", "id": "t", "name": "inspect", "input": {}}]}
    reply = SimpleNamespace(is_success=True, read=lambda: json.dumps(response).encode())
    transcript.response(reply)
    poll(expect_scroll=True)
    transcript.result({"type": "tool_result", "tool_use_id": "t", "content": "done"})
    poll(expect_scroll=True)
    poll(expect_scroll=False)  # An unchanged poll should leave the reader alone.

    view._toggle_follow()
    poll(expect_scroll=False)
    view._toggle_follow()  # Resume on the same request without a new revision.
    poll(expect_scroll=True)
    _send(transcript, [prompt])
    poll(expect_scroll=True)
    view._toggle_follow()
    transcript.response(reply)
    poll(expect_scroll=False)
    _send(transcript, [prompt])
    poll(expect_scroll=False)


def test_conversation_retry_notice_clears_on_recovery(client, transcript, monkeypatch):
    import sqlite3
    from dual_flexiv_control.dashboard import cap_conversation

    _send(transcript, [{"role": "user", "content": [{"type": "text", "text": "Task"}]}])
    view = cap_conversation.ConversationView("http://localhost:28100")
    asyncio.run(view.update({"current": {"launch_id": "a" * 32}}))
    row = view.rows[1]

    def locked(*args):
        raise sqlite3.OperationalError("busy")

    with monkeypatch.context() as patch:
        patch.setattr(cap_conversation, "_read", locked)
        asyncio.run(view.refresh())
        assert view.problem.visible and not view.empty.visible
    asyncio.run(view.refresh())
    assert not view.problem.visible and view.rows[1] is row


def test_transcript_directory_failure_does_not_interrupt_agent(transcript):
    transcript.directory.mkdir(mode=0o755)
    transcript.directory.chmod(0o755)
    _send(transcript, [])
    assert transcript.disabled and not transcript.path.exists()


def test_exit_dialogue_survives_interrupted_sqlite_commit(client, transcript):
    import json
    import sqlite3
    import subprocess
    import sys
    from dual_flexiv_control.dashboard.cap_conversation import ConversationView

    _send(transcript, [{"role": "user", "content": [{"type": "text", "text": "Task"}]}])
    response = {"role": "assistant", "content": [
        {"type": "tool_use", "id": "end", "name": "choose", "input": {"choice": "exit"}}]}
    transcript.response(SimpleNamespace(is_success=True, read=lambda: json.dumps(response).encode()))
    # Spill dirty pages to disk and simulate termination before the local result commits.
    subprocess.run([sys.executable, "-c", """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
db.execute('PRAGMA cache_size=1')
db.execute('UPDATE calls SET result=zeroblob(500000)')
os._exit(0)
""", str(transcript.path)], check=True)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        with sqlite3.connect(transcript.path.as_uri() + "?mode=ro", uri=True) as db:
            db.execute("SELECT * FROM calls").fetchall()
    view = ConversationView("http://127.0.0.1:28100")
    asyncio.run(view.update({"last_run": {"launch_id": "a" * 32, "end_reason": "agent_exit"}}))
    assert view.call["response"] == response and view.call["result"] is None
    assert "choose · exit" in view.body.content
    # The service's last run may be lost on restart, but the local transcript persists.
    asyncio.run(view.update({"runtime_dir": str(transcript.directory.parents[1])}))
    assert view.call["response"] == response


def test_trace_prioritizes_summaries_and_actions_over_raw_payloads():
    from dual_flexiv_control.dashboard.cap_conversation import format_call
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Read <depth>", "signature": "secret-signature"},
            {"type": "tool_use", "id": "t", "name": "inspect", "input": {"code": "data()"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": True,
                                     "content": [{"type": "text", "text": "missing camera"}]}]},
    ]
    call = {"request": {"messages": messages, "tools": []}, "failure": None, "result": None,
            "response": {"usage": {"input_tokens": 10}, "content": [
                {"type": "thinking", "thinking": "", "signature": "second-signature"},
                {"type": "text", "text": "I need assistance."},
                {"type": "tool_use", "name": "choose", "id": "e", "input": {"choice": "exit"}}]}}
    html = format_call(call)
    assert html.count('class="cap-reason-open"') == 1
    assert 'aria-haspopup="dialog"' in html
    assert html.index("View full summary") < html.index("Read &lt;depth&gt;") < html.index("inspect · Python · Error")
    assert html.index("I need assistance.") < html.index("choose · exit")
    assert "<details open" not in html and "second-signature" not in html
    for title in ("Input", "Response metadata", "Tool definitions and request settings"):
        assert f"<details><summary>{title}</summary>" in html
    assert "second-signature" in format_call(call, raw=True)


def test_decision_note_visible_without_provider_summary_and_escaped():
    from dual_flexiv_control.dashboard.cap_conversation import format_call

    args = {"choice": "look", "decision_note": "The <left> edge is occluded. Check the other view."}
    call = {"request": {"messages": [{"role": "user", "content": []}]}, "failure": None, "result": None,
            "response": {"content": [{"type": "tool_use", "id": "t", "name": "choose", "input": args}],
                         "usage": {"input_tokens": 50, "output_tokens": 42,
                                   "output_tokens_details": {"reasoning_tokens": 23}}}}
    html = format_call(call)
    assert html.index("Decision note") < html.index("The &lt;left&gt; edge") < html.index("choose · look")
    assert "<left>" not in html and html.count("occluded") == 1
    assert "Reasoning tokens <b>23</b>" in html and "View full summary" not in html
    assert "decision_note" in format_call(call, raw=True)
    del args["decision_note"]
    assert "No decision notes or reasoning summaries were recorded" in format_call(call)


def test_simulation_disclosure_distinguishes_scene_draft_and_skill():
    from dual_flexiv_control.dashboard.cap_conversation import _action

    for args, label in [({}, "Scene preview"), ({"source": "draft"}, "Draft"), ({"choice": "lift"}, "lift")]:
        html = _action({"type": "tool_use", "id": "s", "name": "simulate", "input": args}, None)
        assert "simulate · " + label in html and "view_in_ar" in html


def test_selected_response_shows_total_input_and_cache_breakdown():
    from dual_flexiv_control.dashboard.cap_conversation import format_call

    messages = [{"role": "user", "content": [{"type": "text", "text": "Task"}]}]
    usage = {"input_tokens": 50, "cache_creation_input_tokens": 1200,
             "cache_read_input_tokens": 4800, "output_tokens": 120}
    call = {"request": {"messages": messages}, "failure": None, "result": None,
            "response": {"content": [{"type": "text", "text": "Done."}], "usage": usage}}
    html = format_call(call)
    assert html.index("Selected response") < html.index("cap-usage") < html.index("Request details")
    assert "Input tokens <b>6,050</b>" in html and "Output tokens <b>120</b>" in html
    assert "Cache read <b>4,800</b>" in html and "Cache written <b>1,200</b>" in html
    assert "cap-usage" not in format_call(call, raw=True)
    usage.update(cache_read_input_tokens=0, cache_creation_input_tokens=0)
    assert "Cache read <b>0</b>" in format_call(call)
    usage.clear()
    assert "cap-usage" not in format_call(call)
    usage.update(input_tokens="<script>")
    assert "cap-usage" not in format_call(call) and "<script>" not in format_call(call)
    usage.update(input_tokens=6000, input_tokens_details={"cached_tokens": 4000})
    html = format_call(call)
    assert "Input tokens <b>6,000</b>" in html and "Cache read <b>4,000</b>" in html


def test_truncated_response_distinguishes_partial_tool_from_earlier_completed_call():
    from dual_flexiv_control.dashboard.cap_conversation import format_call

    messages = [{"role": "user", "content": [{"type": "text", "text": "Task"}]},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "inspect",
                                                    "input": {"code": "1"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "1"}]}]
    response = {"stop_reason": "max_tokens", "usage": {"input_tokens": 100, "output_tokens": 4096},
                "content": [{"type": "tool_use", "name": "<design>", "input": {"source": "<script>"}}]}
    call = {"request": {"messages": messages}, "failure": None, "result": None, "response": response}
    html = format_call(call)
    assert "inspect · Python" in html and html.count("check_circle_outline") == 1
    assert "Incomplete response" in html and "Output token limit reached. No tool ran" in html
    assert "Incomplete tool request · &lt;design&gt;" in html and "Output tokens <b>4,096</b>" in html
    assert "<design>" not in html and "<script>" not in html
    response["content"] = []
    assert "Output token limit reached." in format_call(call)


def test_saved_skills_are_listed_under_their_task(client, monkeypatch):
    catalog = {**PROFILE_CATALOG, "profiles": [{"name": "reset", "task": "reset"}, {"name": "stack", "task": "stack"}]}
    saved = {"reset": {"scan": {"revision": 2, "summary": "Find blocks"}, "sweep": {"revision": 1, "summary": "Clear"}},
             "stack": {"place": {"revision": 5, "summary": "Find a gap"}},
             "retired": {"old": {"revision": 1, "summary": "Find nothing"}}}
    status = {**STATUS, "library": catalog["library"], "catalog_digest": catalog["digest"], "saved_skills": saved}
    monkeypatch.setattr(skill_panel, "get", lambda base, path: (200, catalog))
    view = cap_library.LibraryView(BASE, "reset")
    monkeypatch.setattr(view.editor, "reveal_line", lambda line: None)
    asyncio.run(view.update(status))

    def rows():
        return [e.text for e in view.nav.descendants() if isinstance(e, nicegui.ui.label)]

    # Only the task in view is open; the others show how many skills they hold.
    # Skills saved for a profile the library no longer has keep their own group.
    assert rows() == ["Tasks · 2", "reset", "2", "scan · v2", "sweep · v1", "stack", "1",
                      "Saved skills · retired", "old · v1"]
    # The count is the control that hides and lists a task's skills, and the operator's choice holds.
    view._toggle("reset")
    view._toggle("stack")
    assert rows()[:6] == ["Tasks · 2", "reset", "2", "stack", "1", "place · v5"]
    asyncio.run(view.update({**status, "last_run": {"launch_id": "f" * 32}}))
    assert rows()[:6] == ["Tasks · 2", "reset", "2", "stack", "1", "place · v5"]
    asyncio.run(view.select(("reset", "scan")))
    assert rows()[:5] == ["Tasks · 2", "reset", "2", "scan · v2", "sweep · v1"]
    view._toggle("stack")
    view.search.set_value("find")
    assert rows() == ["Tasks · 2", "reset", "2", "scan · v2", "stack", "1", "place · v5",
                      "Saved skills · retired", "old · v1"]
    view.search.set_value("reset")
    assert rows() == ["Tasks · 1", "reset", "2"]


def test_a_continuous_server_gets_no_profile_dropdown_on_the_dashboard(client):
    _at(client, "localhost")
    panel = skill_panel.SkillPanel(SimpleNamespace(task_name="reset"))
    panel.point_at("127.0.0.1", 28100)
    panel.catalog, panel.reachable = PROFILE_CATALOG, True
    panel.status = {"agent": {"mode": "continuous", "attached": False}}
    panel.visible = True
    panel.build()
    assert not [e for e in client.elements.values() if isinstance(e, nicegui.ui.select)]
    text = " ".join(e.content for e in client.elements.values() if isinstance(e, nicegui.ui.html))
    assert "reset" in text and "Agent Manager" in text
    assert panel.launch() == {"skill": "reset", "arguments": {}, "continuous": True}


def test_agent_manager_switch_and_operator_run(client, monkeypatch, tmp_path):
    from dual_flexiv_control import agent_loop
    from dual_flexiv_control.dashboard import cap_manual

    monkeypatch.setattr(cap_manual, "local_runtime", lambda base, status: True)
    started = []
    monkeypatch.setattr(cap_manual, "start", lambda *args: started.append(args) or True)
    view = cap_manual.ManualView("http://127.0.0.1:1")
    status = {"runtime_dir": str(tmp_path), "agent": {"attached": False},
              "current": {"launch_id": "a" * 32,
                          "rollout": {"state": "holding", "skills": ["wave", "stack"]}}}
    view.update(status)
    assert view.switch.value is True and not view.button.enabled   # the agent chooses
    assert view.select.options == ["wave", "stack"]
    view.switch.set_value(False)                                   # as a click does
    assert agent_loop.enabled(tmp_path) is False
    view.select.set_value("stack")
    assert view.button.enabled
    view._run()
    assert started == [("http://127.0.0.1:1", str(tmp_path), "a" * 32, "stack")]
    view.update({**status, "current": None, "saved_skills": {"reset": {"stack": {}, "sort": {}}}})
    assert not view.button.enabled and "Press ▶ Run" in view.note.text
    # Before a rollout the saved skills can already be chosen; the choice survives into the rollout.
    assert view.select.options == ["sort", "stack"] and view.select.enabled and view.select.value == "stack"
    view.update(status, shown=False)
    assert not view.card.visible and view.select.value == "stack"
