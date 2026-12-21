"""Browse the skill library and edit local task instructions."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import tempfile
from functools import partial
from pathlib import Path
from urllib.parse import quote, urlsplit

import yaml
from nicegui import run, ui

from ..review_status import private_directory
from . import cap_bank, cap_profiles, skill_panel, stx, tasks
from .session import _runtime_dir

Selection = str | tuple[str, str]  # Catalog name or (profile, saved skill).


def _policy_files(base: str, entry: dict) -> dict[str, Path]:
    """The task's own file in this checkout. No server-supplied directories."""
    if urlsplit(base).hostname not in {"localhost", "127.0.0.1", "::1"}:
        return {}
    path = tasks.task_path(entry.get("task") or "")
    return {"Task YAML": path} if path and path.is_file() and path.resolve() == path else {}


def local_runtime(base: str, status: dict) -> bool:
    return (urlsplit(base).hostname in {"localhost", "127.0.0.1", "::1"}
            and status.get("serving_backend") == "dfc-skill-server"
            and status.get("runtime_dir") == str(Path(_runtime_dir())))


def _verify_runtime(base: str) -> None:
    code, status = skill_panel.get(base, "/status")
    if code != 200 or not isinstance(status, dict) or not local_runtime(base, status):
        raise ValueError("Cannot verify the local skill server. Try again when it reconnects.")


def _system_path(reviewer: bool = False, sim: bool = False) -> Path:
    directory = private_directory(Path(_runtime_dir()) / "agent")
    path = directory / ("sim_prompt.txt" if sim else "reviewer_prompt.txt" if reviewer else "system_prompt.txt")
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("The system prompt must be a private local file.")
    return path


def read_system_prompt(reviewer: bool = False, sim: bool = False) -> str:
    """A new runtime starts with an empty editor until the operator saves a prompt."""
    path = _system_path(reviewer, sim)
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def save_system_prompt(base: str, expected: str, prompt: str, reviewer: bool = False, sim: bool = False) -> None:
    if not isinstance(prompt, str) or not prompt.strip() or "\x00" in prompt:
        raise ValueError("Enter a non-empty text prompt.")
    _verify_runtime(base)
    path = _system_path(reviewer, sim)
    # Serialize compares and publish a complete file to concurrent attachments.
    with (path.parent / ".system_prompt.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if read_system_prompt(reviewer, sim) != expected:
            raise ValueError("The prompt changed elsewhere. Copy your draft and reopen the editor.")
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            draft = Path(temp) / path.name
            draft.write_text(prompt, encoding="utf-8")
            draft.chmod(0o600)
            draft.replace(path)


def _save_prompt(base: str, name: str, task: str, expected: str, prompt: str) -> None:
    # A dialog can outlive a server restart or a change to the profile.
    _verify_runtime(base)
    code, catalog = skill_panel.get(base, "/catalog")
    if code != 200 or not isinstance(catalog, dict) or not any(
        entry.get("name") == name and entry.get("task") == task
        for entry in catalog.get("profiles", [])
    ):
        raise ValueError("Cannot verify the task for this policy. Reopen the editor.")
    tasks.save_task_prompt(task, prompt, expected=expected)


def _local_profiles(entries: list[dict]) -> dict[str, dict]:
    """Resolve each task once, leaving the server's committed metadata intact."""
    prompts = {}
    profiles = {}
    for entry in entries:
        task = entry.get("task")
        if isinstance(task, str) and task:
            if task not in prompts:
                try:
                    prompts[task] = tasks.read_task_prompt(task)
                except (OSError, ValueError, yaml.YAMLError):
                    prompts[task] = "Task prompt unavailable. Check the task YAML."
            entry = {**entry, "summary": prompts[task]}
        profiles[entry["name"]] = entry
    return profiles


def source_path(catalog: dict, filename: str) -> str | None:
    """Older servers can only return files which contain a launchable skill."""
    if filename in catalog.get("files", []):
        return "/files/" + quote(filename, safe="")
    for entry in catalog.get("skills", []):
        if entry["file"] == filename:
            return "/skills/" + quote(entry["name"], safe="") + "/source"
    return None


def definition_line(source: str, name: str) -> int:
    match = re.search(rf"^def\s+{re.escape(name)}\s*\(", source, re.MULTILINE)
    return source.count("\n", 0, match.start()) + 1 if match else 1


class LibraryView:
    def __init__(self, base: str, skill: str) -> None:
        self.base = base
        self.selection: Selection = skill
        self.catalog: dict = {}
        self.profiles: dict[str, dict] = {}
        self.entries: dict[str, dict] = {}
        self.saved: dict[tuple[str, str], dict] = {}
        self.files: list[str] = []
        self.status: dict = {}
        self.open: set[str] = set()  # Tasks whose saved skills are listed in the sidebar.
        self._opened: Selection | None = None
        self.revision = self.loaded = None
        self._design_meta: dict = {}
        self.version: int | None = None  # None follows the latest saved revision.
        self.part = "Profile"
        self._request = 0
        self._focus = False
        self._local = False
        self.prompt_dialog = ui.dialog().props("persistent")
        with stx.el("aside", "cap-card cap-sidebar"):
            # Which agent's cluster of saved skills the tasks below show, and future runs use.
            self.agent_profiles = cap_profiles.ProfileBar(base, lambda: list(self.profiles))
            self.search = ui.input(placeholder="Search the library", on_change=self._list)
            self.search.props("outlined dense clearable aria-label='Search the library'")
            with self.search.add_slot("prepend"):
                ui.icon("search")
            self.nav = stx.el("nav", "cap-nav", aria_label="Library")
        with stx.el("div", "cap-card cap-detail"):
            self.problem = ui.label().classes("cap-error")
            self.problem.set_visibility(False)
            self.description = stx.el("div", "cap-description")
            with stx.el("div", "cap-filebar") as self.filebar:
                ui.icon("description")
                self.filename = ui.label()
                self.lines = ui.label().classes("cap-muted")
                ui.button("Top", icon="vertical_align_top",
                          on_click=lambda: self.editor.reveal_line(1)).props("flat dense no-caps")
            self.message = ui.label().classes("cap-muted")
            self.editor = ui.codemirror(language="Python", theme="githubDark").classes("cap-source")
            self.editor.disable()
            # A task's saved skills, notes and reviews: save them, start the task over, or put a snapshot back.
            self.bank = cap_bank.BankView(base)
            self._message("Loading library…")

    def _message(self, text: str) -> None:
        self.message.set_text(text)
        self.message.set_visibility(bool(text))
        self.filebar.set_visibility(not text)
        self.editor.set_visibility(not text)
        self.bank.panel.set_visibility(False)

    def focus(self, selection: Selection, version: int | None = None) -> None:
        self.search.set_value("")
        self.selection, self.version, self.part = selection, version, "Profile"
        self._focus = True

    async def update(self, status: dict) -> None:
        self.status = status
        if self.bank.panel.visible and self.selection in self.profiles:
            await self.bank.update(status, self.selection)
        local = local_runtime(self.base, status)
        self.agent_profiles.update(status, local)
        if self._local != local:
            self._local = local
            self._focus = True
        # A helper-only edit can change the commit without changing the launch digest.
        last = status.get("last_run") or {}
        revision = ((status.get("library") or {}).get("commit"), status.get("catalog_digest"),
                    status.get("started_at"), last.get("launch_id"))
        saved = {(profile, name): {"name": name, "revision": entry["revision"],
                                   "summary": entry.get("summary"), "digest": entry.get("digest")}
                 for profile, skills in sorted((status.get("saved_skills") or {}).items())
                 for name, entry in sorted(skills.items())}
        same_catalog = self.revision == revision
        if not same_catalog and not await self._load_catalog(revision):
            return
        # Task YAML edits do not change the Git commit or catalog digest.
        changed = await self._refresh_profiles()
        if same_catalog and self.saved == saved and not self._focus and not changed:
            return
        unchanged = self.saved.get(self.selection) == saved.get(self.selection)
        self.saved = saved
        choices = [*self.profiles, *self.saved, *self.entries, *self.files]
        if self.selection not in choices:
            run = status.get("current") or last
            self.selection = run.get("profile") if run.get("profile") in choices else next(iter(choices), "")
            self.version, self.part = None, "Profile"
        elif self.editor.visible and self.loaded and not self._focus and unchanged:
            # Ledger and design updates should not move the reader within a file.
            self._list()
            if self.selection in self.entries:
                self._describe(self.entries[self.selection])
            return
        self._focus = False
        await self.select(self.selection, version=self.version, part=self.part)

    async def _load_catalog(self, revision: tuple) -> bool:
        # Never leave one revision's source visible under another revision's hash.
        if self.revision is None or self.revision[:3] != revision[:3]:
            self._request += 1
            self.profiles = {}
            self.catalog, self.entries, self.files, self.saved = {}, {}, [], {}
            self.revision = self.loaded = None
            self.nav.clear()
            self._describe({})
            self.editor.set_value("")
            self.filename.set_text("")
            self.lines.set_text("")
            self._message("Loading library…")
        code, catalog = await run.io_bound(skill_panel.get, self.base, "/catalog")
        if code != 200 or not isinstance(catalog, dict) or not isinstance(catalog.get("skills"), list):
            self.problem.set_text("Catalog unavailable. Retrying…")
            self.problem.set_visibility(True)
            return False
        if (catalog.get("library") or {}).get("commit") != revision[0] \
                or catalog.get("digest", revision[1]) != revision[1]:
            return False  # Changed between status and catalog. Retry with a matching pair.
        self.catalog, self.revision = catalog, revision
        self.entries = {e["name"]: e for e in catalog["skills"] + catalog.get("helpers", [])}
        self.files = sorted(set(catalog.get("files", [])) | {e["file"] for e in self.entries.values()})
        self.problem.set_text("\n".join(catalog.get("problems") or []))
        self.problem.set_visibility(bool(self.problem.text))
        return True

    async def _refresh_profiles(self) -> bool:
        entries = self.catalog.get("profiles", [])
        profiles = (await run.io_bound(_local_profiles, entries) if self._local and entries
                    else {e["name"]: e for e in entries})
        if profiles == self.profiles:
            return False
        if self.selection in profiles and profiles[self.selection] != self.profiles.get(self.selection):
            self._focus = True
        self.profiles = profiles
        return True

    def _row(self, name: Selection, icon: str, kind: str) -> None:
        active = name == self.selection
        with stx.el("button", f"cap-row {kind}" + (" selected" if active else ""),
                    type="button", aria_pressed=str(active).lower()) as button:
            ui.icon(icon)
            ui.label(f"{name[1]} · v{self.saved[name]['revision']}" if isinstance(name, tuple) else name)
        button.on("click", partial(self.select, name))

    def _task(self, name: str, saved: int, searching: bool) -> None:
        """A task's row, with the number of its saved skills as the control that lists or hides them."""
        with stx.el("div", "cap-task"):
            self._row(name, "account_tree", "policy")
            if not saved:
                return
            what = f"{saved} saved skill{'' if saved == 1 else 's'} of {name}"
            if searching:  # A search lists every match, whatever is open.
                ui.label(str(saved)).classes("cap-task-count").props(f'title="{what}"')
                return
            shown = name in self.open
            with stx.el("button", "cap-task-count", type="button", aria_expanded=str(shown).lower(),
                        aria_label=("Hide the " if shown else "Show the ") + what, title=what) as toggle:
                ui.label(str(saved))
                ui.icon("expand_more" if shown else "chevron_right")
            toggle.on("click", partial(self._toggle, name))

    def _toggle(self, name: str) -> None:
        self.open ^= {name}
        self._list()

    def _list(self) -> None:
        query = (self.search.value or "").strip().casefold()

        def matches(entry: dict) -> bool:
            return query in " ".join([entry["name"], entry.get("file", ""), entry.get("summary") or ""]).casefold()

        def hits(items: list) -> list:
            return [key for key, entry in items if query in f"{key[1]} {entry['summary'] or ''}".casefold()]

        # A task's saved skills are its contents: they are listed under it, for the task in view or a search.
        by_task: dict[str, list] = {}
        for key, entry in self.saved.items():
            by_task.setdefault(key[0], []).append((key, entry))
        if self.selection != self._opened:
            # Going to a task or one of its skills opens it once; after that the operator's toggle holds.
            self._opened = self.selection
            self.open.add(self.selection[0] if isinstance(self.selection, tuple) else self.selection)
        tasks_shown = []
        for entry in self.profiles.values():
            items = by_task.pop(entry["name"], [])
            found = hits(items) if query else [key for key, _ in items] if entry["name"] in self.open else []
            if matches(entry) or found:
                tasks_shown.append((entry["name"], len(items), found))
        # Skills saved for a profile the library no longer has.
        orphans = [(profile, hits(items)) for profile, items in by_task.items()]
        orphans = [(profile, found) for profile, found in orphans if found]
        skills = [e for e in self.catalog.get("skills", []) if matches(e)]
        helpers = [e for e in self.catalog.get("helpers", []) if matches(e)]
        files = [f for f in self.files if query in f.casefold() or any(e["file"] == f for e in helpers)]
        self.nav.clear()
        with self.nav:
            if tasks_shown:
                ui.label(f"Tasks · {len(tasks_shown)}").classes("cap-kicker")
                for name, count, found in tasks_shown:
                    self._task(name, count, bool(query))
                    for key in found:
                        self._row(key, "bookmark", "skill nested")
            for profile, found in orphans:
                ui.label(f"Saved skills · {profile}").classes("cap-kicker")
                for key in found:
                    self._row(key, "bookmark", "skill")
            if skills:
                ui.label(f"Launchable skills · {len(skills)}").classes("cap-kicker")
                for entry in skills:
                    self._row(entry["name"], "bolt", "skill")
            if files:
                ui.label(f"Python files · {len(files)}").classes("cap-kicker")
                for filename in files:
                    self._row(filename, "description", "file")
                    for entry in helpers:
                        if entry["file"] == filename:
                            self._row(entry["name"], "functions", "helper")
            if not tasks_shown and not orphans and not skills and not files:
                ui.label("No matches" if query else "Empty library").classes("cap-muted")

    def _describe(self, entry: dict) -> ui.label | None:
        self.description.clear()
        self.description.set_visibility(bool(entry))
        if not entry:
            return
        with self.description:
            ui.label(entry.get("signature") or entry["name"]).classes("cap-signature")
            summary = ui.label(entry.get("summary") or "")
            if "record" in entry:
                details = [
                    "Task " + (entry.get("task") or "any"),
                    "Arms " + (", ".join(entry.get("sides") or []) or "from parameters"),
                    skill_panel.record_text(entry["record"]),
                ]
                ui.label("  ·  ".join(details)).classes("cap-muted")
                with stx.el("details"):
                    stx.raw("Skill details", tag="summary")
                    if entry.get("doc"):
                        ui.label(entry["doc"])
                    ui.label("Cameras · " + (", ".join(entry.get("cameras") or []) or "none"))
                    for arg in entry.get("arguments") or []:
                        ui.label(f"{arg['name']} ({arg.get('type')}) · default {arg.get('default')} "
                                 + (arg.get("doc") or ""))
            return summary

    def _show(self, filename: str, source: str, *, line: int = 1, highlight=False) -> None:
        self.filename.set_text(filename)
        self.lines.set_text(f"{len(source.splitlines())} lines")
        languages = {".json": "JSON", ".yaml": "YAML", ".txt": "Markdown"}
        self.editor.set_language(languages.get(Path(filename).suffix, "Python"))
        self.editor.decorations = []
        self.editor.set_value(source)
        self._message("")
        if highlight:
            self.editor.decorations = [{"kind": "line", "line": line, "class": "cap-definition"}]
        self.editor.reveal_line(line)

    async def _fetch(self, path: str) -> dict | None:
        request = self._request
        self.loaded = None
        self._message("Loading source…")
        code, data = await run.io_bound(skill_panel.get, self.base, path)
        if request != self._request:
            return None
        if code != 200 or not isinstance(data, dict):
            self._message("Source unavailable. Select the entry to retry.")
            return None
        if data.get("commit") != self.catalog["library"]["commit"]:
            self._message("The library changed. Refreshing…")
            self.revision = None
            return None
        return data

    async def _edit_prompt(self, name: str, task: str) -> None:
        if not self._local or self.prompt_dialog.value:
            return
        request = self._request
        try:
            original = await run.io_bound(tasks.read_task_prompt, task)
        except (OSError, ValueError, yaml.YAMLError):
            ui.notify("Could not read the local task prompt. Check the task YAML.", type="negative")
            return
        if request != self._request or self.prompt_dialog.value:
            return

        def changed() -> None:
            error.set_visibility(False)
            save.set_enabled(bool((draft.value or "").strip()) and draft.value != original)

        async def submit() -> None:
            if not save.enabled or not self.prompt_dialog.value:
                return
            save.disable()
            cancel.disable()
            draft.disable()
            try:
                await run.io_bound(_save_prompt, self.base, name, task, original, draft.value)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                error.set_text(str(exc) if isinstance(exc, ValueError) else "Could not save the task YAML.")
                error.set_visibility(True)
                draft.enable()
                cancel.enable()
                save.enable()
                return
            self.prompt_dialog.close()
            ui.notify(f"Saved the prompt for {task}.", type="positive")
            if await self._refresh_profiles():
                if self.selection in self.profiles and self._focus:
                    self._focus = False
                    await self.select(self.selection, part=self.part)
                else:
                    self._list()

        self.prompt_dialog.clear()
        with self.prompt_dialog, ui.card().classes("cap-prompt"):
            ui.label("Edit task prompt").classes("cap-prompt-title")
            ui.label(f"Changes apply to future runs and recordings of {task}. "
                     "An active run keeps its original prompt.")
            draft = ui.textarea("Task prompt", value=original, on_change=changed).props(
                "outlined autofocus rows=8")
            error = ui.label().props("role=alert").classes("cap-prompt-error")
            error.set_visibility(False)
            with ui.row():
                cancel = ui.button("Cancel", on_click=self.prompt_dialog.close).props("flat no-caps")
                save = ui.button("Save prompt", on_click=submit).props("unelevated no-caps")
                save.disable()
        self.prompt_dialog.open()

    async def _policy(self, name: str) -> None:
        entry = self.profiles[name]
        files = _policy_files(self.base, entry)
        parts = ("Profile", *files, *([cap_bank.PART] if self._local else []))
        if self.part not in parts:
            self.part = "Profile"
        self._describe(entry).classes("cap-profile-summary")
        with self.description:
            ui.label("The profile defines the task. The agent selects skills during the run.").classes("cap-muted")
            with stx.el("div", "cap-policy-files"):
                if self._local and "Task YAML" in files:
                    ui.button("Edit task prompt", icon="edit",
                              on_click=partial(self._edit_prompt, name, entry["task"])).props(
                        "flat dense no-caps").classes("cap-edit-prompt")
                for part in parts:
                    ui.button(part, on_click=partial(self.select, name, part=part)).props(
                        "flat dense no-caps").classes("is-selected" if part == self.part else "")
        if self.part == cap_bank.PART:
            self.loaded = None
            self._message("")
            self.filebar.set_visibility(False)
            self.editor.set_visibility(False)
            self.bank.panel.set_visibility(True)
            await self.bank.update(self.status, name)
            return
        if self.part in files:
            path = files[self.part]
            request = self._request
            self.loaded = None
            self._message("Loading source…")
            try:
                source = await run.io_bound(path.read_text, encoding="utf-8")
            except (OSError, ValueError):
                if request == self._request:
                    self._message("Local source unavailable.")
                return
            if request != self._request:
                return
            self._show(f"Local checkout · {path.name}", source)
        elif self.catalog.get("profile_inspection"):
            data = await self._fetch(f"/profiles/{quote(name, safe='')}/source")
            if data is None:
                return
            if (data.get("profile") != name or not isinstance(data.get("file"), str)
                    or not isinstance(data.get("source"), str)):
                self._message("The server returned a different policy. Select the profile to retry.")
                return
            self._show(data["file"], data["source"])
        else:
            # Older catalogs omit literal arguments. Don't call this the committed source.
            self._show("Catalog metadata · profile.json", json.dumps(entry, indent=2, ensure_ascii=False))
        self.loaded = ("profile", name, self.part)

    async def _design(self, name: tuple[str, str]) -> None:
        profile, skill = name
        current = self.saved[name]
        latest = current["revision"]
        version = self.version or latest
        if not 1 <= version <= latest:
            self._describe({"name": skill})
            self._message(f"Revision {version} is unavailable. Select the skill to see the latest version.")
            return
        key = ("design", name, version)
        digest = current.get("digest") if version == latest else None
        cached = (self.loaded == key and self.editor.visible
                  and (not digest or self._design_meta.get("digest") == digest))
        summary = self._design_meta.get("summary") if cached else None
        label = self._describe(current if version == latest else {"name": skill, "summary": summary})
        if not self.catalog.get("profile_inspection"):
            self._message(f"Saved for profile {profile} · v{version}. Update the skill server to view source.")
            return

        async def pick(event):
            if name == self.selection:
                await self.select(name, version=event.value or None)

        with self.description:
            with stx.el("div", "cap-design-meta"):
                ui.label(f"{profile} · Saved skill").classes("cap-muted")
                options = {0: f"Latest · v{latest}", **{n: f"v{n}" for n in range(latest, 0, -1)}}
                ui.select(options, value=self.version or 0, on_change=pick).props(
                    "outlined dense options-dense aria-label='Skill version'").classes("cap-version")
                if self._local and profile in self.profiles:
                    ui.button(cap_bank.PART, icon="inventory_2",
                              on_click=partial(self.select, profile, part=cap_bank.PART)).props(
                        "flat dense no-caps").classes("cap-open-bank")
        if cached:
            return
        data = await self._fetch(f"/profiles/{quote(profile, safe='')}/designs/{quote(skill, safe='')}"
                                 f"/source?revision={version}")
        if data is None:
            return
        if (data.get("profile") != profile or data.get("name") != skill or data.get("revision") != version
                or digest and digest != data.get("digest")):
            self._message("The saved revision changed. Select the skill to retry.")
            return
        if version != latest and label is not None:
            label.set_text(data.get("summary") or "")
        if "steps" in data:
            self._show(f"{skill} · v{version} · sequence.json",
                       json.dumps({"steps": data["steps"]}, ensure_ascii=False, indent=2))
        elif isinstance(data.get("source"), str):
            self._show(f"{skill}-r{version}.source.py", data["source"])
        else:
            self._message("This revision has no source.")
            return
        self.loaded = key
        self._design_meta = {"summary": data.get("summary"), "digest": data.get("digest")}

    async def select(self, name: Selection, *, version: int | None = None, part="Profile") -> None:
        if name and name not in self.saved and name not in self.profiles and name not in self.entries \
                and name not in self.files:
            return  # Click from an older catalog.
        self._request += 1
        self.selection, self.version, self.part = name, version, part
        self._list()
        if isinstance(name, tuple):
            await self._design(name)
            return
        if name in self.profiles:
            await self._policy(name)
            return
        entry = self.entries.get(name, {})
        self._describe(entry)
        filename = entry.get("file", name)
        if not filename:
            self._message("The library is empty. Skills will appear here when the agent saves them.")
            return
        path = source_path(self.catalog, filename)
        if not path:
            self._message("Update the skill server to view helper-only files.")
            return
        key = (self.catalog["library"]["commit"], filename)
        if self.loaded != key:
            data = await self._fetch(path)
            if data is None:
                return
            if not isinstance(data.get("source"), str):
                self._message("Source unavailable. Select the file to retry.")
                return
            self.loaded = key
            source = data["source"]
        else:
            source = self.editor.value
        self._show(filename, source, line=definition_line(source, name), highlight=bool(entry))
