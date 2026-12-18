"""Read-only view of the agent's notes for one rig and profile."""

from __future__ import annotations

from datetime import datetime
from urllib.parse import quote

from nicegui import run, ui

from . import skill_panel, stx
from .stx import esc


def _note_row(note: dict) -> tuple[str, str]:
    """Index the original text for search and escape it only for display."""
    key, text, launch = note["key"], note["text"], note["launch_id"]
    stamp = datetime.fromtimestamp(note["updated_at"]).astimezone().strftime("%b %d, %Y · %H:%M:%S %Z")
    return " ".join((key, text, launch)).casefold(), (
        f'<li><div><h3>{esc(key)}</h3><p>{esc(text)}</p></div>'
        f'<div class="cap-memory-origin"><time>{esc(stamp)}</time>'
        f'<div>Run <code>{esc(launch)}</code></div></div></li>'
    )


class MemoriesView:
    def __init__(self, base: str, skill: str) -> None:
        self.base = base
        self.profile = skill
        self.commit = None
        self.notes = []
        self._serial = 0
        with stx.el("div", "cap-card cap-memory-panel"):
            with stx.el("header", "cap-memory-header"):
                with stx.el("div", "cap-memory-heading"):
                    stx.raw("Agent memories", tag="h2")
                    self.count = ui.label().classes("cap-badge")
                    ui.label("Notes saved across runs for this rig and profile.").classes("cap-muted")
                self.picker = ui.select([], label="Profile", on_change=self._pick)
                self.picker.props('outlined dense popup-content-class=cap-request-menu aria-label="Profile"')
                self.picker.set_visibility(False)
                self.search = ui.input(placeholder="Search memories", on_change=self._render)
                self.search.props('outlined dense clearable aria-label="Search memories"')
                with self.search.add_slot("prepend"):
                    ui.icon("search")
            self.listing = stx.raw("", "cap-memory-list", tag="ol", aria_label="Saved memories", tabindex="0")
            with stx.el("div", "cap-memory-empty", role="status") as self.empty:
                self.icon = ui.icon("bookmarks")
                self.title = ui.label().classes("cap-empty-title")
                self.detail = ui.label().classes("cap-muted")
        self._reset()

    def _message(self, icon: str, title: str, detail: str = "") -> None:
        self.notes = []
        self.listing.set_content("")
        self.listing.set_visibility(False)
        self.count.set_visibility(False)
        self.search.set_visibility(False)
        self.empty.set_visibility(True)
        self.icon.set_name(icon)
        self.title.set_text(title)
        self.detail.set_text(detail)

    def _reset(self) -> None:
        self._message("hourglass_empty", "Loading memories…")
        self.search.set_value("")

    def _pick(self):
        # set_options also calls this handler when the first profile is selected.
        if self.picker.value != self.profile:
            self.profile = self.picker.value
            self._reset()
            return self._load()

    async def update(self, status: dict) -> None:
        names = [*(status.get("skills") or []), *(status.get("saved_skills") or {})]
        profiles = sorted({name for name in names if isinstance(name, str) and name})
        current = (status.get("current") or {}).get("profile")
        last = (status.get("last_run") or {}).get("profile")
        profile = next((p for p in (self.profile, current, last) if p in profiles),
                       profiles[0] if profiles else None)
        commit = (status.get("library") or {}).get("commit")
        if (profile, commit) != (self.profile, self.commit):
            self.profile, self.commit = profile, commit
            self._reset()
        if self.picker.options != profiles:
            self.picker.set_options(profiles, value=profile)
            self.picker.set_visibility(bool(profiles))
        await self._load()

    async def _load(self) -> None:
        # An operator can change profiles while the tab's periodic poll is waiting.
        self._serial += 1
        serial = self._serial
        if not self.profile:
            self._message("folder_open", "No profiles available", "Waiting for a profile in the skill library.")
            return
        path = "/profiles/" + quote(self.profile, safe="") + "/memories"
        code, body = await run.io_bound(skill_panel.get, self.base, path)
        if serial != self._serial:
            return
        if code == 404:
            self._message("info_outline", "Memories unavailable",
                          "This skill server does not provide memories for the selected profile.")
            return
        if code != 200 or not isinstance(body, dict) or not isinstance(body.get("memories"), list):
            self._message("cloud_off", "Couldn’t load memories", "Retrying automatically.")
            return
        if body.get("profile") != self.profile or body.get("commit") != self.commit:
            self._message("sync", "Refreshing memories…", "Waiting for the current profile and library.")
            return
        try:
            notes = [_note_row(note) for note in body["memories"]]
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            self._message("warning_amber", "Invalid memory data", "Retrying automatically.")
            return
        if not notes:
            self._message("bookmarks", "No memories yet", "When the agent saves a note, it will appear here.")
        elif notes != self.notes:
            self.notes = notes
            self._render()

    def _render(self) -> None:
        if not self.notes:
            return
        query = (self.search.value or "").strip().casefold()
        matches = [html for keywords, html in self.notes if query in keywords]
        self.count.set_text(f"{len(matches)} of {len(self.notes)}" if query else str(len(self.notes)))
        self.count.set_visibility(True)
        self.search.set_visibility(True)
        self.listing.set_content("".join(matches))
        self.listing.set_visibility(bool(matches))
        self.empty.set_visibility(not matches)
        if not matches:
            self.icon.set_name("search_off")
            self.title.set_text("No matching memories")
            self.detail.set_text("Try a different keyword or clear the search.")
