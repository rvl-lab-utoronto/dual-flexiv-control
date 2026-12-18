"""The inspector's Memories tab works without a running session or skill server."""

import asyncio
from unittest.mock import Mock

import pytest

nicegui = pytest.importorskip("nicegui")

from dual_flexiv_control.dashboard import cap_memories, skill_panel

BASE = "http://selected-server:28100"
STATUS = {"library": {"commit": "abc"}, "skills": ["play", "reset"], "saved_skills": {"legacy": {}},
          "current": {"profile": "reset"}, "last_run": {"profile": "legacy"}}
NOTE = {"key": "Lighting", "text": "Use the side camera", "launch_id": "a" * 32, "updated_at": 1755500123.5}


def response(*notes, profile="reset", commit="abc"):
    return 200, {"profile": profile, "commit": commit, "memories": list(notes)}


@pytest.fixture
def get(monkeypatch):
    async def io_bound(fn, *args, **kwargs):
        return fn(*args, **kwargs)

    reader = Mock()
    monkeypatch.setattr(skill_panel, "get", reader)
    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    client = nicegui.Client(nicegui.ui.page("/cap"))
    try:
        with client:
            yield reader
    finally:
        client.delete()


def test_profile_defaults_and_empty_states(get):
    view = cap_memories.MemoriesView(BASE, "not-an-available-profile")
    asyncio.run(view.update({}))
    assert not view.picker.visible and "No profiles" in view.title.text
    get.assert_not_called()
    get.return_value = response()
    asyncio.run(view.update(STATUS))
    assert view.picker.value == "reset" and view.picker.options == ["legacy", "play", "reset"]
    assert not view.search.visible and view.title.text == "No memories yet"
    assert view.empty.visible and not view.listing.visible
    get.assert_called_once_with(BASE, "/profiles/reset/memories")
    get.return_value = response(profile="legacy")
    asyncio.run(view.update({**STATUS, "skills": ["play"], "current": None}))
    assert view.picker.value == "legacy"


def test_requested_profile_and_untrusted_note_text(get):
    profile = "a / b"
    view = cap_memories.MemoriesView(BASE, profile)
    note = {**NOTE, "key": "<key>", "text": "first & second\n<script>bad()</script>", "launch_id": "<run>"}
    get.return_value = response(note, profile=profile)
    asyncio.run(view.update({**STATUS, "skills": [profile, "reset"]}))
    get.assert_called_once_with(BASE, "/profiles/a%20%2F%20b/memories")
    html = view.listing.content
    assert "&lt;key&gt;" in html and "&lt;run&gt;" in html
    assert "first &amp; second\n&lt;script&gt;" in html and "<script>" not in html
    assert "<time>" in html and view.count.text == "1"


def test_search_and_live_updates_without_rerendering_unchanged_content(get, monkeypatch):
    view = cap_memories.MemoriesView(BASE, "reset")
    other = {**NOTE, "key": "Grasp", "text": "Observe the block"}
    get.return_value = response(NOTE, other)
    asyncio.run(view.update(STATUS))
    view.search.set_value("  SIDE ")
    assert view.count.text == "1 of 2" and "Lighting" in view.listing.content
    assert "Grasp" not in view.listing.content
    render = Mock(wraps=view.listing.set_content)
    monkeypatch.setattr(view.listing, "set_content", render)
    asyncio.run(view.update(STATUS))
    render.assert_not_called()
    get.return_value = response(other)
    asyncio.run(view.update(STATUS))
    assert view.empty.visible and view.title.text == "No matching memories"
    assert view.search.visible and view.count.text == "0 of 1"
    view.search.set_value("")
    assert view.listing.visible and "Grasp" in view.listing.content
    assert get.call_count == 3


@pytest.mark.parametrize("failed, title", [
    ((404, {}), "Memories unavailable"),
    ((0, {"error": "private detail"}), "Couldn’t load memories"),
    (response({"key": "incomplete"}), "Invalid memory data"),
    (response(NOTE, profile="play"), "Refreshing memories…"),
    (response(NOTE, commit="outdated"), "Refreshing memories…"),
])
def test_unavailable_or_stale_data_clears_notes_then_recovers(get, failed, title):
    view = cap_memories.MemoriesView(BASE, "reset")
    get.side_effect = [response(NOTE), failed, response(NOTE)]
    asyncio.run(view.update(STATUS))
    asyncio.run(view.update(STATUS))
    assert view.title.text == title and view.empty.visible and not view.listing.content
    assert "private detail" not in view.detail.text
    asyncio.run(view.update(STATUS))
    assert not view.empty.visible and NOTE["text"] in view.listing.content


def test_profile_switch_ignores_old_poll_and_stays_selected(get, monkeypatch):
    view = cap_memories.MemoriesView(BASE, "")
    waiting = asyncio.Event()
    release = asyncio.Event()
    picks = []

    async def io_bound(fn, base, path):
        if path == "/profiles/reset/memories":
            waiting.set()
            await release.wait()
            return response(NOTE)
        assert path == "/profiles/play/memories"
        return response({**NOTE, "text": "New profile"}, profile="play")

    monkeypatch.setattr(nicegui.run, "io_bound", io_bound)
    monkeypatch.setattr(nicegui.background_tasks, "create_or_defer", lambda job, **kwargs: picks.append(job))

    async def switch():
        first = asyncio.create_task(view.update(STATUS))
        await asyncio.wait_for(waiting.wait(), 1)
        view.picker.set_value("play")
        await picks.pop()
        release.set()
        await first
        assert "New profile" in view.listing.content
        await view.update(STATUS)
        assert view.profile == "play" and NOTE["text"] not in view.listing.content

    asyncio.run(switch())
