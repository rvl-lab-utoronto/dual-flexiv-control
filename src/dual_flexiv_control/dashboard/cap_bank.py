"""Save a task's skill bank, start the task over, and put a saved bank back."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from nicegui import run, ui

from .. import skill_snapshots
from . import skill_panel, stx
from .cap_library import local_runtime
from .session import _runtime_dir
from .stx import esc


def _when(t) -> str:
    try:
        return datetime.fromtimestamp(t).strftime("%b %d, %Y · %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def holds(item: dict) -> str:
    """``assemble r208 (208 revisions) · 3 notes · 12 reviewed runs`` for a bank or a snapshot."""
    skills = ", ".join(
        f"{name} r{skill['revision']}" + (f" ({skill['revisions']} revisions)" if skill["revisions"] > 1 else "")
        for name, skill in item["skills"].items())
    skills = f"{_plural(len(item['skills']), 'skill')}: {skills}" if len(item["skills"]) > 3 else skills or "no skills"
    parts = [skills, _plural(item["notes"], "note"), _plural(len(item["runs"]), "reviewed run")]
    if item["simulations"]:
        parts.append(_plural(len(item["simulations"]), "simulation project"))
    return " · ".join(parts)


def scores(item: dict) -> str:
    """Mean review score per axis over the reviewed runs, in the order the reviewer gave them."""
    totals: dict[str, list] = {}
    for row in item["runs"]:
        for axis, value in (row.get("scores") or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals.setdefault(axis, []).append(value)
    return " · ".join(f"{axis} {sum(values) / len(values):.1f}" for axis, values in totals.items())


def _scope(base: str, profile: str) -> tuple[dict, bytes]:
    code, body = skill_panel.get(base, "/profiles/" + quote(profile, safe="") + "/scope")
    if code == 404 and "no such path" in str((body or {}).get("error")):
        raise skill_snapshots.Refused("The skill server is older than this page. Restart it to manage skill banks.")
    if code != 200 or not isinstance(body, dict) or body.get("profile") != profile:
        raise skill_snapshots.Refused(str((body or {}).get("error") or "The skill server did not name this task's bank."))
    return body["scope"], bytes.fromhex(body["scope_sha256"])


def view(base: str, profile: str) -> dict:
    """What the tab shows for one task: the live bank, where it is saved, the snapshots and what blocks a change."""
    runtime = Path(_runtime_dir())
    fields, scope = _scope(base, profile)
    live = skill_snapshots.contents(runtime / "agent/designs", scope)
    saved = skill_snapshots.saved_as(runtime, scope, live["digest"])
    snapshots = [item for item in skill_snapshots.listing(runtime) if item.get("profile") == profile]
    return {"profile": profile, "scope": scope.hex(), "live": live, "saved": saved, "snapshots": snapshots,
            "reviewing": skill_snapshots.reviewing(runtime, profile)}


def act(base: str, profile: str, action: str, **arguments) -> dict:
    """Do one change after asking the skill server again for the scope and that the task is not running."""
    runtime = Path(_runtime_dir())
    code, status = skill_panel.get(base, "/status")
    if code != 200 or not isinstance(status, dict) or not local_runtime(base, status):
        raise skill_snapshots.Refused("Cannot verify the local skill server. Try again when it reconnects.")
    fields, scope = _scope(base, profile)
    if action == "save":
        return skill_snapshots.save(runtime, fields, scope, **arguments)
    if (status.get("current") or {}).get("profile") == profile:
        raise skill_snapshots.Refused("This task is running. Stop the run first.")
    if action == "fresh":
        return skill_snapshots.start_fresh(runtime, fields, scope, **arguments)
    return skill_snapshots.restore(runtime, arguments["ident"], fields, scope)


class BankView:
    def __init__(self, base: str, profile: str = "") -> None:
        self.base = base
        self.asked = profile
        self.signature = None
        self.shown: dict | None = None
        self._pending = None
        with stx.el("div", "cap-review-picker") as self.actions:
            self.picker = ui.select([], label="Task").props('outlined dense aria-label="Task"')
            self.picker.on_value_change(self._forget)
        self.note = ui.label().classes("cap-sim-note")
        with stx.el("div", "cap-bank-body") as self.body:
            stx.raw("<h3>Live bank</h3><p>Everything the loop has learned for this task: the saved skills with "
                    "every revision, the agent's notes, the reviewed runs and the simulation projects.</p>",
                    "cap-review-content")
            self.live = stx.raw("", "cap-review-content cap-bank-live")
            with stx.el("div", "cap-bank-form"):
                self.label = ui.input(label="Label", on_change=self._typed).props(
                    'outlined dense maxlength=80 aria-label="Snapshot label"')
                self.text = ui.input(label="Note (optional)").props(
                    'outlined dense maxlength=400 aria-label="Snapshot note"').classes("cap-bank-note")
                self.save = ui.button("Save a copy", icon="save", on_click=self._save).props("outline no-caps")
                self.fresh = ui.button("Save and start fresh", icon="restart_alt", on_click=self._ask_fresh).props(
                    "unelevated no-caps")
            self.blocked = ui.label().classes("cap-sim-note")
            stx.raw("<h3>Snapshots</h3>", "cap-review-content")
            self.listing = stx.el("div", "cap-review-content cap-bank-list")
        self.body.set_visibility(False)
        self.dialog = ui.dialog()
        with self.dialog, ui.card().classes("cap-prompt cap-bank-confirm"):
            self.question = ui.label().classes("cap-prompt-title")
            self.detail = ui.label()
            with ui.row():
                ui.button("Cancel", on_click=self.dialog.close).props("flat no-caps")
                self.confirm = ui.button("Confirm", on_click=self._confirmed).props("unelevated no-caps")

    def _forget(self) -> None:
        self.signature = None
        self.label.set_value("")
        self.text.set_value("")

    def _typed(self) -> None:
        self._enable()

    def _enable(self) -> None:
        shown = self.shown
        empty = not shown or shown["live"]["digest"] is None
        labelled = bool((self.label.value or "").strip())
        saved = bool(shown and shown["saved"])
        self.save.set_enabled(not empty and not saved and labelled)
        # A bank that is already saved needs no new label to be emptied.
        self.fresh.set_enabled(not empty and (saved or labelled) and not (shown and shown["blocked"]))

    async def update(self, status: dict) -> None:
        if not local_runtime(self.base, status):
            self.picker.set_visibility(False)
            self.body.set_visibility(False)
            self.note.set_text("Skill banks are managed on the local DFC server.")
            return
        names = {*(status.get("skills") or []), *(status.get("saved_skills") or {})}
        saved = sorted(name for name in (status.get("saved_skills") or {}) if isinstance(name, str))
        profiles = sorted(name for name in names if isinstance(name, str) and name)
        selected = self.picker.value
        if profiles != list(self.picker.options):
            recent = [(status.get(key) or {}).get("profile") for key in ("current", "last_run")]
            value = next((name for name in (selected, self.asked, *recent, *saved, *profiles) if name in profiles),
                         None)
            self.picker.set_options(profiles, value=value)
            selected = value
        self.picker.set_visibility(bool(profiles))
        if not selected:
            self.body.set_visibility(False)
            self.note.set_text("No task is available in the skill library.")
            return
        try:
            shown = await run.io_bound(view, self.base, selected)
        except skill_snapshots.Refused as exc:
            self.body.set_visibility(False)
            self.note.set_text(str(exc))
            self.signature = None
            return
        except (OSError, ValueError, KeyError, TypeError):
            self.note.set_text("Cannot read the skill bank. Retrying…")
            return
        if selected != self.picker.value:
            return
        running = (status.get("current") or {}).get("profile") == selected
        shown["blocked"] = ("This task is running. Stop the run before changing its bank." if running else
                            f"A review of run {shown['reviewing'][0][:8]} is still under way. Its notes would land "
                            "in the new bank, so wait for it to finish." if shown["reviewing"] else "")
        signature = hashlib.sha256(json.dumps(
            [selected, shown["scope"], shown["live"]["digest"], shown["saved"] and shown["saved"]["id"],
             [item["id"] for item in shown["snapshots"]], shown["blocked"]]).encode()).hexdigest()
        self.note.set_text("")
        self.body.set_visibility(True)
        if signature == self.signature:
            return
        self.signature, self.shown = signature, shown
        self._render()

    def _render(self) -> None:
        shown = self.shown
        live, saved = shown["live"], shown["saved"]
        if live["digest"] is None:
            html = "<p><b>Empty.</b> The next run of this task starts with no saved skill, note or review.</p>"
        else:
            state = (f"Saved as <b>{esc(saved['label'])}</b>, {esc(_when(saved['created_at']))}." if saved else
                     "<b>Not saved.</b> It has changed since the last snapshot, or has never been saved.")
            mean = scores(live)
            html = (f"<p>{esc(holds(live))}</p>" + (f"<p>Mean review scores: {esc(mean)}</p>" if mean else "")
                    + f"<p>{state}</p>")
        self.live.set_content(html)
        self.blocked.set_text(shown["blocked"])
        self._enable()
        self.listing.clear()
        with self.listing:
            if not shown["snapshots"]:
                stx.raw("<p>None yet for this task.</p>")
            for item in shown["snapshots"]:
                is_live = bool(saved) and item["digest"] == live["digest"]
                prompts = item.get("prompts") or {}
                origin = " · ".join(filter(None, [
                    item.get("reason"),
                    prompts.get("system_prompt.txt") and f"agent prompt {prompts['system_prompt.txt'][:8]}",
                    prompts.get("reviewer_prompt.txt") and f"reviewer prompt {prompts['reviewer_prompt.txt'][:8]}",
                    item.get("platform_commit") and f"platform {item['platform_commit'][:8]}",
                    item.get("source_runtime") and f"copied from {item['source_runtime']}"]))
                mean = scores(item)
                with stx.el("article", "cap-bank-item"):
                    stx.raw(
                        f"<header><strong>{esc(item['label'])}</strong><span>{esc(_when(item['created_at']))}</span>"
                        + ('<span class="cap-badge">live now</span>' if is_live else "") + "</header>"
                        f"<p>{esc(holds(item))}</p>"
                        + (f"<p>Mean review scores: {esc(mean)}</p>" if mean else "")
                        + (f"<p>{esc(item['note'])}</p>" if item.get("note") else "")
                        + f'<p class="cap-bank-origin">{esc(origin)}</p>'
                        f'<p class="cap-bank-origin"><code>{esc(item["folder"])}</code></p>')
                    button = ui.button("Restore", icon="settings_backup_restore",
                                       on_click=lambda _, item=item: self._ask_restore(item)).props("outline no-caps")
                    button.set_enabled(not is_live and not shown["blocked"])

    async def _run(self, action: str, done: str, **arguments) -> None:
        profile = self.picker.value
        for control in (self.save, self.fresh, self.confirm):
            control.disable()
        try:
            result = await run.io_bound(act, self.base, profile, action, **arguments)
        except skill_snapshots.Refused as exc:
            ui.notify(str(exc), type="negative")
        except (OSError, ValueError, KeyError):
            ui.notify("Could not change the skill bank.", type="negative")
        else:
            ui.notify(done.format(label=(result.get("snapshot") or result)["label"]), type="positive")
            self.label.set_value("")
            self.text.set_value("")
        finally:
            self.confirm.enable()
            self.signature = None
            self._enable()

    async def _save(self) -> None:
        await self._run("save", "Saved as “{label}”.", label=self.label.value or "", note=self.text.value or "")

    def _ask(self, question: str, detail: str, confirm: str, pending) -> None:
        self.question.set_text(question)
        self.detail.set_text(detail)
        self.confirm.set_text(confirm)
        self._pending = pending
        self.dialog.open()

    def _ask_fresh(self) -> None:
        shown = self.shown
        if not shown or not self.fresh.enabled:
            return
        saved = shown["saved"]
        label = saved["label"] if saved else (self.label.value or "").strip()
        self._ask(
            f"Start {shown['profile']} fresh?",
            f"Its live bank ({holds(shown['live'])}) "
            + (f"is already saved as “{label}” and is removed from the live store."
               if saved else f"is saved as “{label}”, then removed from the live store.")
            + " The next run of this task starts with no saved skill, note or review. Other tasks are not "
            "touched, and the snapshot can be restored.",
            "Start fresh" if saved else "Save and start fresh",
            lambda: self._run("fresh", "Started fresh. The old bank is “{label}”.", label=label,
                              note=self.text.value or ""))

    def _ask_restore(self, item: dict) -> None:
        shown = self.shown
        if not shown:
            return
        live = shown["live"]
        before = ("The live bank is empty, so nothing is saved first." if live["digest"] is None else
                  f"What is live now is already saved as “{shown['saved']['label']}”." if shown["saved"] else
                  f"What is live now ({holds(live)}) is saved first as “before restoring {item['label']}”.")
        self._ask(f"Restore “{item['label']}”?",
                  f"It becomes the live bank of {shown['profile']}: {holds(item)}. {before}", "Restore",
                  lambda: self._run("restore", "Restored “{label}”.", ident=item["id"]))

    async def _confirmed(self) -> None:
        pending, self._pending = self._pending, None
        self.dialog.close()
        if pending:
            await pending()
