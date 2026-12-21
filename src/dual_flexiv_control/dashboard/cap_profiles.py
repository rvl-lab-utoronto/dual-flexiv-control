"""Agent profiles in the Skill library: choose the active one, and add, rename and remove profiles."""

from __future__ import annotations

from pathlib import Path

import yaml
from nicegui import run, ui

from .. import agent_profiles, skill_bank
from . import cap_bank, skill_panel, stx
from .session import _runtime_dir

_REGISTRY = Path(__file__).resolve().parents[3] / "clients/dfc_agent/src/dfc_agent/agents.yaml"


def aliases() -> list[str]:
    """Agent aliases of the registry in this checkout, as suggestions. The agent program has the final say."""
    try:
        agents = yaml.safe_load(_REGISTRY.read_text(encoding="utf-8"))["agents"]
        return [name for name in agents if isinstance(name, str)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def holdings(base: str, tasks: list[str], idents: list[str]) -> dict:
    """What each profile's cluster holds over the library's tasks, and what is saved outside every profile.

    ``{id or None: {"skills": count, "tasks": [task, ...]}}``. Tasks whose scope the server refuses are skipped.
    """
    folder = Path(_runtime_dir()) / "agent/designs"
    held = {ident: {"skills": 0, "tasks": []} for ident in [*idents, None]}
    for task in tasks:
        try:
            fields = cap_bank._scope(base, task)
        except skill_bank.Refused:
            continue
        for ident, entry in held.items():
            bank = skill_bank.contents(folder, agent_profiles.scoped(fields, ident))
            if bank["digest"] is not None:
                entry["skills"] += len(bank["skills"])
                entry["tasks"].append(task)
    return held


def _verified(base: str) -> dict:
    """The local server's status; profiles are changed only in the runtime that server uses."""
    code, status = skill_panel.get(base, "/status")
    if code != 200 or not isinstance(status, dict) or not cap_bank.local_runtime(base, status):
        raise agent_profiles.Invalid("Cannot verify the local skill server. Try again when it reconnects.")
    return status


def act(base: str, action: str, tasks: list[str], **arguments) -> str:
    """Do one change to the profiles file; the message to show."""
    runtime = Path(_runtime_dir())
    status = _verified(base)
    if action == "create":
        ident = agent_profiles.create(runtime, arguments["name"], arguments["agent"])
        made = agent_profiles.read(runtime)
        return (f"Created “{made['profiles'][ident]['name']}”."
                + (" It is the active profile." if made["active"] == ident else ""))
    ident = arguments["ident"]
    if action == "change":
        agent_profiles.change(runtime, ident, name=arguments["name"], agent=arguments["agent"])
        return "Saved."
    if action == "activate":
        if status.get("current"):
            raise agent_profiles.Invalid("A run is in progress. Stop it before changing the active profile.")
        agent_profiles.activate(runtime, ident)
        entry = agent_profiles.read(runtime)["profiles"][ident]
        return f"“{entry['name']}” is active. Future runs attach {entry['agent']} and use its skills."
    held = holdings(base, tasks, [ident])[ident]
    if held["tasks"]:
        raise agent_profiles.Invalid(
            f"This profile still holds saved skills, notes or reviews for {', '.join(held['tasks'])}. "
            "Start those tasks fresh in this profile first; that keeps them as snapshots.")
    agent_profiles.delete(runtime, ident)
    return "Deleted."


class ProfileBar:
    """The active agent profile at the top of the library sidebar, with the dialog that manages profiles."""

    def __init__(self, base: str, tasks) -> None:
        self.base, self.tasks = base, tasks  # tasks() names the library's task profiles.
        self.state = None
        self._setting = False
        self._status: dict = {}
        with stx.el("div", "cap-agent-profile"):
            self.select = ui.select({}, label="Agent profile", on_change=self._chosen).props(
                'outlined dense options-dense aria-label="Active agent profile"')
            self.manage = ui.button(icon="tune", on_click=self._open).props(
                'flat dense aria-label="Manage agent profiles" title="Manage agent profiles"')
        self.note = ui.label().classes("cap-muted cap-agent-profile-note")
        self.dialog = ui.dialog()
        with self.dialog, ui.card().classes("cap-prompt cap-agent-profiles"):
            ui.label("Agent profiles").classes("cap-prompt-title")
            ui.label("A profile is one agent with its own cluster of saved skills, notes and reviews for every "
                     "task. Runs attach the active profile's agent and read and grow only its cluster."
                     ).classes("cap-muted")
            self.rows = stx.el("div", "cap-agent-profiles-list")
            self.outside = ui.label().classes("cap-sim-note")
            ui.label("New profile").classes("cap-kicker")
            with stx.el("div", "cap-agent-profiles-row"):
                self.name = ui.input(label="Name").props('outlined dense maxlength=40 aria-label="New profile name"')
                self.agent = ui.input(label="Agent alias", autocomplete=aliases()).props(
                    'outlined dense aria-label="New profile agent alias"')
                ui.button("Create", icon="add", on_click=self._create).props("unelevated no-caps")
            known = aliases()
            if known:
                ui.label("Agent aliases in this checkout's registry: " + ", ".join(known)).classes("cap-muted")
            with ui.row():
                ui.button("Close", on_click=self.dialog.close).props("flat no-caps")

    def update(self, status: dict, local: bool) -> None:
        self._status = status
        if "agent_profile" not in status:
            state = ("old", None)
        elif not local:
            state = ("remote", status["agent_profile"])
        else:
            try:
                state = ("local", agent_profiles.read(Path(_runtime_dir())), status.get("agent_profile_error"))
            except agent_profiles.Invalid as exc:
                state = ("invalid", str(exc))
        if state == self.state:
            return
        self.state = state
        kind = state[0]
        options, value, note = {}, None, ""
        if kind == "old":
            note = "Restart the skill server to use agent profiles."
        elif kind == "invalid":
            note = state[1]
        elif kind == "remote":
            if state[1]:
                options, value = {state[1]["id"]: f"{state[1]['name']} · {state[1]['agent']}"}, state[1]["id"]
            note = "Profiles are managed on the local DFC server."
        else:
            data = state[1]
            options = {ident: f"{entry['name']} · {entry['agent']}" for ident, entry in data["profiles"].items()}
            value = data["active"]
            note = state[2] or ("" if options else "No profiles: one unnamed skill cluster, and the agent named "
                                "in auto-attach.yaml. Create a profile to give each agent its own.")
        self._setting = True
        try:
            self.select.set_options(options, value=value)
        finally:
            self._setting = False
        self.select.set_enabled(kind == "local" and len(options) > 1)
        self.manage.set_enabled(kind == "local")
        self.note.set_text(note)
        self.note.set_visibility(bool(note))

    async def _do(self, action: str, **arguments) -> bool:
        try:
            message = await run.io_bound(act, self.base, action, list(self.tasks()), **arguments)
        except ValueError as exc:  # Invalid and Refused both say why.
            ui.notify(str(exc), type="negative")
            done = False
        except OSError:
            ui.notify("Could not change the agent profiles.", type="negative")
            done = False
        else:
            ui.notify(message, type="positive")
            done = True
        self.state = None
        self.update(self._status, True)
        if self.dialog.value:
            await self._fill()
        return done

    async def _chosen(self, event) -> None:
        if self._setting or self.state is None or self.state[0] != "local" or event.value == self.state[1]["active"]:
            return
        await self._do("activate", ident=event.value)

    async def _open(self) -> None:
        self.dialog.open()
        await self._fill()

    async def _create(self) -> None:
        if await self._do("create", name=self.name.value or "", agent=self.agent.value or ""):
            self.name.set_value("")
            self.agent.set_value("")

    async def _fill(self) -> None:
        try:
            data = agent_profiles.read(Path(_runtime_dir()))
            held = await run.io_bound(holdings, self.base, list(self.tasks()), list(data["profiles"]))
        except (ValueError, OSError) as exc:
            self.rows.clear()
            self.outside.set_text(str(exc))
            return
        self.rows.clear()
        with self.rows:
            if not data["profiles"]:
                ui.label("None yet.").classes("cap-muted")
            for ident, entry in data["profiles"].items():
                has, is_active = held[ident], ident == data["active"]
                with stx.el("div", "cap-agent-profiles-row"):
                    name = ui.input(label="Name", value=entry["name"]).props(
                        f'outlined dense maxlength=40 aria-label="Name of profile {ident}"')
                    agent = ui.input(label="Agent alias", value=entry["agent"], autocomplete=aliases()).props(
                        f'outlined dense aria-label="Agent alias of profile {ident}"')
                    ui.button("Save", on_click=lambda _, ident=ident, name=name, agent=agent: self._do(
                        "change", ident=ident, name=name.value or "", agent=agent.value or "")).props(
                        "outline no-caps")
                    if is_active:
                        ui.label("Active").classes("cap-badge")
                    else:
                        ui.button("Make active", on_click=lambda _, ident=ident: self._do(
                            "activate", ident=ident)).props("outline no-caps")
                        remove = ui.button(icon="delete", on_click=lambda _, ident=ident: self._do(
                            "delete", ident=ident)).props(
                            f'flat dense aria-label="Delete profile {entry["name"]}" title="Delete this profile"')
                        remove.set_enabled(not has["tasks"])
                held_text = (f"{has['skills']} saved skill{'' if has['skills'] == 1 else 's'} in "
                             f"{', '.join(has['tasks'])}" if has["tasks"] else "Nothing saved yet")
                ui.label(f"id {ident} · {held_text}").classes("cap-muted cap-agent-profiles-held")
        outside = held[None]
        self.outside.set_text(
            f"Saved outside every profile, and used by no run now: {outside['skills']} skills in "
            f"{', '.join(outside['tasks'])}, on the branches unnamed/<task>. Snapshot one and restore it "
            "into a profile to use it."
            if outside["tasks"] and data["profiles"] else "")
