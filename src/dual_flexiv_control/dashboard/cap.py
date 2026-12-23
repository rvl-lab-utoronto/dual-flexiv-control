"""Agent Manager page. ``agent_manager.py`` serves it for one skill server."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from . import skill_panel, stx
from .cap_fidelity import FidelityView
from .cap_conversation import ConversationView, _last_transcript, decision_cost, transcript_path
from .cap_manual import ManualView
from .cap_library import LibraryView, Selection, local_runtime, read_system_prompt, save_system_prompt
from .cap_memories import MemoriesView
from .cap_reviews import ReviewsView
from .cap_sim import SimView
from .cap_steering import conversation_model
from .stx import esc


class SystemPromptView:
    def __init__(self, base: str, *, reviewer: bool = False, sim: bool = False) -> None:
        self.base = base
        self.reviewer = reviewer
        self.sim = sim
        self.role = "Sim agent" if sim else "Reviewer" if reviewer else "Agent"
        self.original = ""
        self.button = ui.button("System prompt", icon="article", on_click=self.show).props(
            f'outline dense no-caps title="Edit {self.role.lower()} system prompt"').classes("cap-role-prompt")
        self.button.set_visibility(False)
        self.dialog = ui.dialog().props("persistent")
        with self.dialog, ui.card().classes("cap-prompt cap-system-prompt"):
            ui.label(f"{self.role} system prompt").classes("cap-prompt-title")
            ui.label("The sim agent uses this prompt each time it looks at the first frame of a real rollout. "
                     "It does not run until a prompt is saved." if sim else
                     "This prompt defines the grading criteria, scales and recommendations for new Codex and API reviews."
                     if reviewer else "All decision agents use this prompt when they attach to this runtime.")
            self.field = ui.textarea(on_change=self.changed).props(
                f"outlined aria-label='{self.role} system prompt text' rows=18")
            self.error = ui.label().props("role=alert").classes("cap-prompt-error")
            with ui.row():
                ui.button("Copy prompt", icon="content_copy").props("flat no-caps").on(
                    "click", js_handler="""async (event) => {
                        const field = event.currentTarget.closest('.cap-system-prompt').querySelector('textarea')
                        try {
                            await navigator.clipboard.writeText(field.value)
                            Quasar.Notify.create({message: 'Prompt copied', type: 'positive'})
                        } catch {
                            field.focus()
                            field.select()
                            Quasar.Notify.create({message: 'Text selected. Use Copy on your device.'})
                        }
                    }""")
                self.cancel = ui.button("Cancel", on_click=self.dialog.close).props("flat no-caps")
                self.save = ui.button("Save prompt", on_click=self.submit).props("unelevated no-caps")
            self.changed()

    def changed(self) -> None:
        draft = self.field.value or ""
        self.error.set_visibility(False)
        self.save.set_enabled(bool(draft.strip()) and draft != self.original)

    async def submit(self) -> None:
        if not self.dialog.value or not self.save.enabled or not self.field.enabled:
            return
        for control in (self.field, self.save, self.cancel):
            control.disable()
        try:
            await run.io_bound(save_system_prompt, self.base, self.original, self.field.value, self.reviewer,
                               self.sim)
        except (OSError, ValueError) as exc:
            self.error.set_text(str(exc) if isinstance(exc, ValueError) else "Could not save the system prompt.")
            self.error.set_visibility(True)
        else:
            self.dialog.close()
            ui.notify("System prompt saved for new rollouts." if self.sim else
                      "System prompt saved for new reviews." if self.reviewer else
                      "System prompt saved for new agent sessions.", type="positive")
        finally:
            self.field.enable()
            self.cancel.enable()
            self.save.enable()

    async def show(self) -> None:
        if not self.button.visible:
            return
        try:
            prompt = await run.io_bound(read_system_prompt, self.reviewer, self.sim)
        except (OSError, ValueError):
            ui.notify(f"Cannot read the local {self.role.lower()} system prompt.", type="negative")
            return
        if self.button.visible and not self.dialog.value:
            self.original = prompt
            self.field.set_value(prompt)
            self.changed()
            self.dialog.open()


def build(base: str, skill: str, *, dashboard: str | None = None) -> None:
    """The Agent Manager page for the skill server at ``base``.

    ``base`` comes from the service's command line, never from the browser.
    ``dashboard`` is the dashboard's address when one runs beside this service.
    """
    ui.add_head_html('<link rel="stylesheet" href="/_dfc/static/stx.css">')
    # NiceGUI caches static URLs for an hour. Pair a new layout with its matching CSS.
    css_version = (Path(__file__).parent / "static/cap.css").stat().st_mtime_ns
    ui.add_head_html(f'<link rel="stylesheet" href="/_dfc/static/cap.css?v={css_version}">')
    ui.add_head_html('<link rel="stylesheet" href="/_dfc/static/cap_memories.css">')
    summary_version = (Path(__file__).parent / "static/cap_summary.js").stat().st_mtime_ns
    ui.add_head_html(f'<script defer src="/_dfc/static/cap_summary.js?v={summary_version}"></script>')
    with stx.el("main", "stApp cap"):
        with stx.el("header", "cap-header"):
            if dashboard:
                with stx.el("a", "cap-back", href=dashboard):
                    ui.icon("arrow_back")
                    ui.label("Dashboard")
            stx.raw("Agent Manager", tag="h1")
            ui.label(base.removeprefix("http://")).classes("cap-endpoint")
            state = ui.label("Connecting…").classes("cap-state")
        with stx.el("div", "cap-toolbar"):
            with ui.tabs(value="library").props("inline-label no-caps") as tabs:
                ui.tab("library", "Skill library", icon="folder_open")
                ui.tab("memories", "Memories", icon="bookmarks")
                ui.tab("run", "Active run", icon="timeline")
                ui.tab("agent", "Agent", icon="forum")
                ui.tab("reviewer", "Reviewer", icon="fact_check")
                ui.tab("sim", "Sim", icon="view_in_ar")
                ui.tab("fidelity", "Fidelity", icon="compare")
            revision = ui.label().classes("cap-revision")
            source = ui.button("View source", icon="code").props("flat dense no-caps")
            source.set_visibility(False)
        notice = ui.label().classes("cap-notice")
        notice.set_visibility(False)
        manual = ManualView(base)  # heads the Skill library tab: who drives the rollout, and Run skill
        body = stx.el("div", "cap-body")
        body.set_visibility(False)
        with body:
            with stx.el("section", "cap-library") as library_panel:
                library = LibraryView(base, skill)
            with stx.el("section", "cap-memories") as memories_panel:
                memories = MemoriesView(base, skill)
            with stx.el("section", "cap-run") as run_panel:
                run_cost = stx.raw("", "cap-card cap-decision-cost q-mb-md", title=(
                    "Standard token prices across all decision sessions. Partial estimates have "
                    "missing usage, pricing or cache counts."))
                run_cost.set_visibility(False)
                active = RunView()
            with stx.el("section", "cap-card cap-transcript") as chat_panel:
                conversation = ConversationView(base)
                with conversation.actions:
                    agent_prompt = SystemPromptView(base)
            with stx.el("section", "cap-card cap-reviews") as reviews_panel:
                reviews = ReviewsView(base)
                with reviews.actions:
                    reviewer_prompt = SystemPromptView(base, reviewer=True)
            with stx.el("section", "cap-card cap-reviews cap-sim") as sim_panel:
                sim = SimView(base)
                with sim.actions:
                    sim_prompt = SystemPromptView(base, sim=True)
            with stx.el("section", "cap-card cap-reviews cap-fid") as fidelity_panel:
                fidelity = FidelityView(base)
            fidelity_panel.bind_visibility_from(tabs, "value", value="fidelity")
            sim_panel.bind_visibility_from(tabs, "value", value="sim")
            reviews_panel.bind_visibility_from(tabs, "value", value="reviewer")
            library_panel.bind_visibility_from(tabs, "value", value="library")
            memories_panel.bind_visibility_from(tabs, "value", value="memories")
            run_panel.bind_visibility_from(tabs, "value", value="run")
            chat_panel.bind_visibility_from(tabs, "value", value="agent")

        source_skill = None

        def open_source() -> None:
            if source_skill:
                library.focus(*source_skill)
                tabs.set_value("library")

        source.on_click(open_source)

        async def refresh() -> None:
            # Keep the ordinary dashboard and the library view off the decision feed.
            nonlocal source_skill
            tab = tabs.value
            show_run = tab == "run"
            code, status = await run.io_bound(
                skill_panel.get, base, "/inspection" if show_run else "/status", timeout_s=1.5)
            if show_run and code == 404:  # An older server still has live status.
                code, status = await run.io_bound(skill_panel.get, base, "/status", timeout_s=1.5)
            if tab != tabs.value:
                return
            if code != 200 or not isinstance(status, dict) or \
                    status.get("serving_backend") != "dfc-skill-server":
                state.set_text("Offline")
                agent_prompt.button.set_visibility(False)
                reviewer_prompt.button.set_visibility(False)
                sim_prompt.button.set_visibility(False)
                state.classes(replace="cap-state")
                revision.set_text("")
                source.set_visibility(False)
                notice.set_text(f"Cannot reach a CaP skill server at {base}. Retrying…")
                notice.set_visibility(True)
                body.set_visibility(False)
                manual.card.set_visibility(False)
                return
            current = status.get("current")
            local = local_runtime(base, status)
            agent_prompt.button.set_visibility(local)
            reviewer_prompt.button.set_visibility(local)
            sim_prompt.button.set_visibility(local)
            state.set_text(_active_label(current) if current else "Idle")
            holding = ((current or {}).get("rollout") or {}).get("state") == "holding"
            state.classes(replace="cap-state is-holding" if holding else
                          "cap-state is-running" if current else "cap-state")
            repo = status.get("library") or {}
            revision.set_text(" / ".join(filter(None, [
                repo.get("branch"), (repo.get("commit") or "")[:8],
            ])))
            message = repo.get("error") or (
                "The checkout has local edits. The server uses the committed files."
                if repo.get("dirty") else "")
            notice.set_text(message)
            notice.set_visibility(bool(message))
            body.set_visibility(True)
            manual.update(status, shown=tab == "library")
            if tab == "agent":
                source.set_visibility(False)
                await conversation.update(status)
            elif tab == "reviewer":
                source.set_visibility(False)
                await reviews.update(status)
            elif tab == "sim":
                source.set_visibility(False)
                await sim.update(status)
            elif tab == "fidelity":
                source.set_visibility(False)
                await fidelity.update(status)
            elif tab == "memories":
                source.set_visibility(False)
                await memories.update(status)
            elif show_run:
                cost_html = ""
                if local_runtime(base, status):
                    item = current or status.get("last_run")
                    path = (transcript_path(base, item.get("launch_id")) if item else
                            await run.io_bound(_last_transcript, base, status["runtime_dir"]))
                    cost = await run.io_bound(decision_cost, path)
                    if tab != tabs.value:
                        return
                    if cost.calls or (path and item and item.get("agent_mode") == "continuous"):
                        scope = "This run" if current else "Last run" if item else "Latest local transcript"
                        coverage = (f"{cost.priced} of {cost.calls} request{'s' if cost.calls != 1 else ''} priced"
                                    if cost.calls else "No usage recorded")
                        cost_html = (
                            f'<strong>Est. decision cost (USD)</strong><span>{scope} <b>{esc(cost.label)}</b></span>'
                            f'<span>{coverage}</span><span>Excludes separate Codex account usage.</span>')
                run_cost.set_content(cost_html)
                run_cost.set_visibility(bool(cost_html))
                active.update(status)
                source_skill = _source_target(status)
                source.set_visibility(bool(source_skill))
            else:
                await library.update(status)

        lock = asyncio.Lock()

        async def poll() -> None:
            async with lock:
                await refresh()

        async def switch() -> None:
            # The hidden tab can be several launches behind. Get a fresh snapshot
            # before revealing it, including when the previous poll is finishing.
            body.set_visibility(False)
            source.set_visibility(False)
            manual.card.set_visibility(False)
            await poll()

        tabs.on_value_change(switch)
        ui.timer(skill_panel.POLL_S, poll)


def _source_target(status: dict) -> tuple[Selection, int | None] | None:
    """Keep a run's links on the same commit and saved revision."""
    item = status.get("current") or status.get("last_run") or {}
    if not item.get("commit") or item["commit"] != (status.get("library") or {}).get("commit"):
        return None
    profile = item.get("profile")
    rollout = item.get("rollout") or {}
    name = rollout.get("skill") or item.get("skill")
    design = (item.get("designs") or {}).get(name)
    if design and profile:
        return (profile, name), rollout.get("design_revision") or design["revision"]
    for candidate in (name, profile):
        if candidate and ("skills" not in status or candidate in status["skills"]):
            return candidate, None
    return None


def _fields(items: dict) -> str:
    return "<dl>" + "".join(
        f"<dt>{esc(label)}</dt><dd>{esc(value)}</dd>"
        for label, value in items.items() if value is not None and value != ""
    ) + "</dl>"


def _json(value: object) -> str:
    return f'<pre>{esc(json.dumps(value, ensure_ascii=False, indent=2))}</pre>'


def _agent_text(agent: dict) -> str:
    if not agent:
        return "Agent off"
    who = (agent.get("model") or "Attached agent") if agent.get("attached") else "No agent attached"
    return " · ".join(filter(None, [who, agent.get("mode"), agent.get("skill")]))


def _active_label(current: dict) -> str:
    rollout = current.get("rollout") or {}
    if rollout.get("state") == "exiting":
        return "Agent ending episode"
    skill = rollout.get("skill") if rollout else current.get("skill")
    if not skill:
        if rollout.get("state") != "holding":
            return "Starting rollout"
        if rollout.get("attempt") or rollout.get("check_error"):
            return "Holding last target"
        return "Holding · Waiting for first skill"
    state = "Holding last target" if rollout.get("state") == "holding" else "Running"
    return f"{state} · {skill}"


def _choice(value):
    return " → ".join(value) if isinstance(value, list) else value


def _saved_skills(skills: dict) -> str:
    """Only display published metadata. Never include a stored program or its arguments."""
    cards = []
    for name, skill in sorted(skills.items()):
        steps = _choice(skill.get("steps"))
        cards.append(
            '<li><div class="cap-saved-name">'
            f'<strong>{esc(name)}</strong><span>v{esc(skill["revision"])}</span></div>'
            + (f'<div>{esc(skill["summary"])}</div>' if skill.get("summary") else "")
            + (f'<div class="cap-steps">{esc(steps)}</div>' if steps else "")
            + '</li>'
        )
    return '<ul class="cap-saved">' + "".join(cards) + "</ul>"


def _saved_profiles(profiles: dict) -> str:
    groups = "".join(
        f'<section><h3>{esc(name)}</h3>{_saved_skills(skills)}</section>'
        for name, skills in sorted(profiles.items()) if skills
    )
    return f'<h2>Saved skills by profile</h2>{groups}' if groups else ""


def _run_details(item: dict, current: bool) -> str:
    started = item.get("started")
    seconds = time.time() - started if current and started else item.get("seconds")
    duration = None
    if seconds is not None:
        minutes, remaining = divmod(max(0, int(seconds)), 60)
        duration = f"{minutes}:{remaining:02d}"
    rollout = item.get("rollout") or {}
    continuous = item.get("agent_mode") == "continuous"
    name = item.get("profile") or item.get("skill") or "—"
    outcome = _active_label(item) if continuous else "Running"
    if not current:
        outcome = ("Failed" if item.get("error") or item.get("success") is False
                   else "Succeeded" if item.get("success") else "Agent ended episode"
                   if item.get("end_reason") == "agent_exit" else item.get("end_reason") or "Ended")
    remaining = rollout.get("remaining") if current else None
    check_error = rollout.get("check_error")
    return (
        f'<div class="cap-kicker">{"Active run" if current else "Last run"}</div>'
        f'<h2>{"Profile · " if continuous else ""}{esc(name)}</h2>'
        + _fields({
            "State": outcome + (" · dry run" if item.get("dry_run") else ""),
            "Reason": rollout.get("reason") if rollout.get("reason") != check_error else None,
            "Attempt": rollout.get("attempt") if current else None,
            "Attempts": item.get("attempt_count") if not current else None,
            "Elapsed" if current else "Duration": duration, "Skill status": item.get("status"),
        })
        + (f'<div class="cap-error"><strong>Check failed</strong><br>{esc(check_error)}</div>'
           if check_error else "")
        + (f'<h3>Remaining steps</h3><div class="cap-steps">{esc(_choice(remaining))}</div>'
           if remaining else "")
        + (f'<div class="cap-error">{esc(item["error"])}</div>' if item.get("error") else "")
    )


def _run_metadata(item: dict) -> str:
    started = item.get("started")
    arguments = "Profile arguments" if item.get("agent_mode") == "continuous" else "Arguments"
    return (
        "<details><summary>Run details</summary>"
        + _fields({
            "Offered skills": ", ".join((item.get("rollout") or {}).get("skills") or []),
            "Task": item.get("task"), "Run ID": item.get("run_id"),
            "Launch ID": item.get("launch_id"), "Commit": (item.get("commit") or "")[:12],
            "Started": datetime.fromtimestamp(started).astimezone().strftime("%b %d, %H:%M:%S %Z")
            if started else None,
        })
        + (f"<h3>{arguments}</h3>" + _json(item["arguments"]) if item.get("arguments") else "")
        + "</details>"
    )


def _tool_activity(calls: list[dict]) -> str:
    rows = []
    for call in calls:
        name, status = call["name"], call["status"]
        label = f'{name} {status} ({call["latency_ms"]:.0f} ms)'
        info = [_choice(call.get("skill"))]
        if call.get("revision") is not None:
            info.append(f'v{call["revision"]}')
        if call.get("rows") is not None:
            info.append(f'{call["rows"]} row' + ("" if call["rows"] == 1 else "s"))
        info.extend([call.get("stage"), (call.get("digest") or "")[:12]])
        if call.get("recheck_rows"):
            count = call["recheck_rows"]
            info.append(f'Recheck {count} row' + ("" if count == 1 else "s") + " or revise")
        detail = " · ".join(filter(None, info))
        shade = "good" if status == "ok" and not call.get("recheck_rows") else "warning"
        rows.append(f'<li><span class="cap-call {shade}">{esc(label)}</span>'
                    f'<span>{esc(detail)}</span></li>')
    return '<ol class="cap-calls">' + "".join(rows) + "</ol>" if rows else ""


def decision_html(index: int, event: dict, *, persistent=False) -> str:
    """The agent's answer can differ from the selected choice, especially in shadow mode."""
    status = event.get("status", "pending")
    if event.get("model"):
        persistent = conversation_model(event["model"]) is not None
    kind = "Notification" if event.get("notify") else "Shadow" if event.get("shadow") else "Decision"
    shade = {"accepted": "good", "pending": "waiting"}.get(status, "warning")
    latency = event.get("latency_ms")
    timing = f"{latency:,.0f} ms" if latency is not None else ""
    if status == "pending" and event.get("timeout_s"):
        timing = f"{event['timeout_s']:g} s timeout"
    meta = " · ".join(filter(None, [event.get("model"), timing]))
    selected = event.get("selected")
    if event.get("notify") or (not event.get("shadow") and status in (
            "pending", "cancelled", "unavailable", "unanswered", "disconnected")):
        selected = None
    reply = event.get("reply")
    fields = _fields({
        "Program SHA-256": (event.get("digest") or "")[:12],
        "Reply": _choice(reply) if reply != selected or event.get("shadow") else None,
        "Selected": _choice(selected),
    })
    context = event.get("context") or {}
    reason = context.get("reason")
    tools = event.get("tools") or []
    if persistent and not (event.get("notify") or event.get("shadow")):
        # A design-capable server also advertises the legacy SDK commands.
        # Only display the tools that the local agent exposed to the model.
        if "design" in tools:
            visible = ("docs", "source", "simulate", "list_simulations", "inspect_simulation",
                       "save_simulation", "develop_simulation", "simulation_job")
            tools = ["design", "inspect", *(t for t in visible if t in tools),
                     "check", "choose", *(t for t in ("replay", "remember", "recall") if t in tools)]
        else:
            tools = ["choose", *tools]
    detail = ""
    if context or event.get("choices") or tools:
        detail = "<details><summary>Choices and controller context</summary>" + _fields({
            "Choices": " · ".join(event.get("choices") or []), "Default": event.get("default"),
            "Tools": " · ".join(tools),
        }) + (_json(context) if context else "") + "</details>"
    if event.get("truncated"):
        detail += '<div class="cap-muted">Large event shortened for display.</div>'
    return (
        f'<div class="cap-event-meta"><span>#{index} · {kind}</span>'
        f'<span class="cap-badge {shade}">{esc(status)}</span><span>{esc(meta)}</span></div>'
        f'<h3>{esc(event.get("question") or "")}</h3>'
        + (f'<div class="cap-muted">{esc(reason)}</div>' if reason else "")
        + _tool_activity(event.get("tool_calls", []))
        + fields + detail
    )


class RunView:
    """Update progress and individual decision rows independently so open context stays open."""

    def __init__(self) -> None:
        self.idle = ui.label().classes("cap-idle")
        self.saved = stx.raw("", "cap-card cap-profiles")
        with stx.el("div", "cap-grid") as self.grid:
            with stx.el("aside", "cap-card cap-summary"):
                self.summary = stx.raw("")
                self.designs = stx.raw("")
                self.metadata = stx.raw("")
                self.results = stx.raw("")
            with stx.el("div", "cap-card cap-history"):
                self.agent = stx.raw("", "cap-agent")
                self.empty = ui.label().classes("cap-muted")
                self.events = stx.el("div", "cap-events")
        self.launch = None
        self.persistent = False
        self.rows: list[ui.html] = []
        self.previous: list[dict] = []

    def update(self, status: dict) -> None:
        agent = status.get("agent") or {}
        current = status.get("current")
        item = current or status.get("last_run")
        self.idle.set_visibility(not current)
        self.idle.set_text("No active run · " + _agent_text(agent))
        saved = status.get("saved_skills") or {}
        profiles = _saved_profiles(saved) if not current else ""
        self.saved.set_content(profiles)
        self.saved.set_visibility(bool(profiles))
        self.grid.set_visibility(bool(item))
        if not item:
            return
        self.summary.set_content(_run_details(item, bool(current)))
        self.metadata.set_content(_run_metadata(item))
        designs = item.get("designs") or {}
        if not current and designs == saved.get(item.get("profile")):
            designs = {}  # The same revisions are already visible in the profile list.
        title = "Saved skills" if current else "Saved skills available during this run"
        self.designs.set_content(f'<h3>{title}</h3>' + _saved_skills(designs) if designs else "")
        results = item.get("results")
        self.results.set_content("<h3>Results</h3>" + _json(results) if results else "")
        mode = item.get("agent_mode") or "off"
        events = item.get("decisions") or []
        model = item.get("agent_model")
        persistent = mode == "continuous" and conversation_model(model) is not None
        attached = item.get("agent_attached", agent.get("attached"))
        if mode == "off":
            who = "Agent off for this skill"
        elif current and not attached and not model:
            who = f"No agent attached · {mode}"
        else:
            who = f"{model or 'Model not reported'} · {mode}"
            if current:
                who += " · " + ("attached" if attached else "disconnected")
        title = "Agent history"
        if persistent:
            title = "Agent session" if current else "Last agent session"
        note = ('<div class="cap-session-note">The agent sends recent local history with each '
                'sequential API request. Reconnecting starts a new conversation. '
                'There is no hosted thread. Open the Agent tab for the messages.</div>' if persistent else "")
        if any("check" in event.get("tools", []) for event in events):
            note += ('<div class="cap-session-note">Checks use a frozen observation and send '
                     'no motion. A sequence check tests only the first step.</div>')
        self.agent.set_content(
            f'<h2>{title} <span>{len(events)} decision{"" if len(events) == 1 else "s"}</span></h2>'
            f'<div>{esc(who)}</div>{note}')
        self.empty.set_visibility(not events)
        self.empty.set_text(
            "This server does not publish decision history." if "decisions" not in item else
            "Waiting for the first decision…" if current and mode != "off" else
            "No decisions recorded for this run.")
        launch = item.get("launch_id") or (item.get("run_id"), item.get("started"))
        if self.launch != launch or len(events) < len(self.rows):
            self.events.clear()
            self.rows.clear()
            self.previous = []
            self.launch = launch
        for i, event in enumerate(events):
            if i == len(self.rows):
                with self.events:
                    self.rows.append(stx.raw("", "cap-event", tag="article"))
            if i >= len(self.previous) or self.previous[i] != event or self.persistent != persistent:
                self.rows[i].set_content(decision_html(i + 1, event, persistent=persistent))
        self.persistent = persistent
        self.previous = events
