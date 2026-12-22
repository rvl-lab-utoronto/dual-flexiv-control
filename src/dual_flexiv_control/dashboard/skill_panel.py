"""The skill server's rollout and its arguments, under Run.

Shown when the Run row is "code as policy" (``stream``), where the skill is
optional (none chosen: the run waits for a program the operator starts), or
points at a skill server some other way (``auto`` on a server whose metadata
says it is one), where a skill is required. The dashboard reads the
server over plain HTTP on the same port (``/status``, ``/catalog``). Nothing
here starts, arms or loads anything on the server: the chosen skill and its
arguments travel with ▶ Run, and the session daemon checks them with the server
before any arm moves. A continuous server offers no choice here: ▶ Run starts
the Task row's own rollout profile holding, and the Agent Manager says who
selects skills after that (the agent, or a person with its Run skill button).
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from nicegui import run
from nicegui import ui

from . import logic
from . import stx

log = logging.getLogger(__name__)

START_HINT = "clients/dfc_skill_server/serve.sh start"
POLL_S = 1.0

# The Agent Manager is its own service (``agent_manager.py``) on this host.
AGENT_MANAGER_PORT_ENV = "DFC_AGENT_MANAGER_PORT"
AGENT_MANAGER_PORT = 8505


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Stay on the server selected in the Run row."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_http = urllib.request.build_opener(_NoRedirect)


def sibling_url(port: int, query: dict | None = None) -> str:
    """Another service on this machine, under the name the browser used to reach this page."""
    try:
        url = ui.context.client.request.url
    except RuntimeError:  # built outside a page request
        url = None
    host = getattr(url, "hostname", None) or "localhost"
    if ":" in host:
        host = f"[{host}]"
    scheme = "https" if getattr(url, "scheme", "http") == "https" else "http"
    return f"{scheme}://{host}:{int(port)}/" + ("?" + urlencode(query) if query else "")


def agent_manager_url(skill: str | None) -> str:
    port = int(os.environ.get(AGENT_MANAGER_PORT_ENV) or AGENT_MANAGER_PORT)
    return sibling_url(port, {"skill": skill} if skill else None)


def _t(text: object) -> str:
    """Server-supplied text, safe inside a ``:color[...]`` caption."""
    return stx.safe(text).replace("[", "(").replace("]", ")").replace("`", "'")


def get(base: str, path: str, *, timeout_s: float = 2.0) -> tuple[int, Any]:
    """``(status code, JSON)`` from the skill server; code 0 when unreachable."""
    try:
        with _http.open(base + path, timeout=timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except (OSError, HTTPException, ValueError):
            return exc.code, {"error": str(exc)}
    except (OSError, HTTPException, ValueError) as exc:
        return 0, {"error": str(exc)}


def record_text(record: dict | None) -> str:
    """``3 of 5 succeeded (2 at this commit)`` from a catalog entry's ledger record."""
    if not record:
        return "no runs yet"
    runs, wins = record.get("runs") or 0, record.get("successes") or 0
    text = f"{wins} of {runs} succeeded" if runs else "no real-arm runs"
    here = record.get("at_commit") or {}
    if runs and here.get("runs") != runs:
        text += f" ({here.get('successes', 0)} of {here.get('runs', 0)} at this commit)"
    if record.get("dry_runs"):
        text += f" · {record['dry_runs']} dry"
    return text


def typed_arguments(entry: dict, typed: dict) -> dict:
    """The operator's values for ``entry``, converted from what was typed.

    Left-out or blank fields are not sent: the server fills in the default.
    Raises ValueError naming the field that is not a number.
    """
    out = {}
    for argument in entry.get("arguments") or []:
        name = argument["name"]
        if name not in typed:
            continue
        value = typed[name]
        if argument.get("type") in ("int", "float") and isinstance(value, str):
            text = value.strip()
            if not text:
                continue
            try:
                value = int(text) if argument["type"] == "int" else float(text)
            except ValueError:
                raise ValueError(f"{name}: {text!r} is not a number") from None
        out[name] = value
    return out


def last_run_text(last: dict) -> str:
    """The Skill row's caption for the server's last run; red when it ended with an error."""
    label = "Last rollout · profile" if last.get("agent_mode") == "continuous" else "Last run ·"
    name = last.get("profile") or last.get("skill")
    head = f"{label} `{_t(name)}` at `{str(last.get('commit'))[:7]}`"
    if last.get("error"):
        return f":red[{head} · failed with an error: {_t(last['error'])}]"
    if last.get("agent_mode") == "continuous" and last.get("success") is None:
        attempts = last.get("attempt_count", 0)
        reason = ("Agent ended episode" if last.get("end_reason") == "agent_exit"
                  else _t(last.get("end_reason") or "ended"))
        return f":gray[{head} · {reason} · {_t(attempts)} {'attempt' if attempts == 1 else 'attempts'}]"
    outcome = ("success" if last.get("success") else "failed"
               if last.get("success") is False else "judge it yourself")
    return f":gray[{head} · {outcome}]"


def continuous_text(status: dict, choice: str | None) -> str | None:
    """Describe the selected launch when idle, or the actual attempt during a rollout."""
    agent = status.get("agent") or {}
    connection = "Agent attached" if agent.get("attached") else "No agent attached"
    if agent.get("attached") and agent.get("model"):
        connection += f" · `{_t(agent['model'])}`"
    current = status.get("current")
    if not current:
        if not choice or agent.get("mode") != "continuous":
            return None
        selection = (
            "The attached agent takes priority and can select the first skill without further input."
            if agent.get("attached") else
            "A configured local agent can attach automatically and select the first skill without "
            "further input. An agent attached before **Run** takes priority."
        )
        if status.get("agent_image"):
            return (f":orange[Continuous rollout] · {connection}. **Run** starts in hold. "
                    "An attached or automatically connected agent can save skills and execute "
                    "sequences without another click. **Agent Manager** has the agent switch, "
                    "the agent session and a Run button for any offered skill. "
                    "Use **Stop** to end the rollout.")
        return (f":orange[Continuous rollout] · {connection}. **Run** starts in hold at "
                f"the current position. {selection} After completion or a recoverable error, "
                "the controller holds the last target until the next choice. **Agent Manager** "
                "has the agent switch and a Run button for any offered skill. **Stop** ends the rollout.")
    if current.get("agent_mode") != "continuous":
        return None
    rollout = current.get("rollout") or {}
    skill = _t(rollout["skill"]) if rollout.get("skill") else None
    attempt = f" · attempt {_t(rollout['attempt'])}" if rollout.get("attempt") else ""
    if rollout.get("state") == "exiting":
        action = "Agent ending episode"
    elif rollout.get("check_error"):
        action = f":orange[Holding · Check failed] · {_t(str(rollout['check_error'])[:200])}"
    elif not skill:
        action = (":orange[Holding initial target] · Waiting for the agent's first skill"
                  if rollout.get("state") == "holding" else "Starting rollout")
    elif rollout.get("state") == "holding":
        reason = " ".join(str(rollout.get("reason") or "").split())
        if len(reason) > 200:
            reason = reason[:199] + "…"
        detail = f" · {_t(reason)}" if reason else ""
        action = f":orange[Holding last target] · `{skill}`{attempt}{detail}"
        if rollout.get("skills", True):
            action += " · Waiting for a skill"
    else:
        action = f":green[●] Running `{skill}`{attempt}"
    if rollout.get("remaining"):
        action += " · Up next " + " → ".join(f"`{_t(name)}`" for name in rollout["remaining"])
    if current.get("designs"):
        action += f" · Saved skills {len(current['designs'])}"
    skills = rollout.get("skills") or []
    if skills and rollout.get("state") == "holding":
        names = ", ".join(f"`{_t(name)}`" for name in skills[:4])
        action += f" · Offered {names}" + (f" and {len(skills) - 4} more" if len(skills) > 4 else "")
    return (f"{action} · {connection} · run `{_t(current.get('run_id'))}` "
            "· **Stop** ends the rollout")


class SkillPanel:
    def __init__(self, page) -> None:
        self.page = page
        self.visible = False
        self.base: str | None = None
        self.reachable: bool | None = None
        self.status: dict | None = None
        self.catalog: dict | None = None
        self.choice: str | None = None
        self._external_task: str | None = None
        self.values: dict[str, dict[str, Any]] = {}   # skill -> argument -> typed value
        #: Code as policy: no skill is a valid choice (a program you start drives the run).
        self.optional = False
        self._timer = None
        #: The empty Task row was filled once from the server's last rollout; clearing it afterwards sticks.
        self._task_defaulted = False

    # -- polling ---------------------------------------------------------------

    def start(self) -> None:
        """Create the poll timer (inside the page's client context)."""
        self._timer = ui.timer(POLL_S, self._poll)

    def point_at(self, host: str, port: int) -> None:
        base = f"http://{host}:{int(port)}"
        if base != self.base:
            self.base, self.reachable, self.status, self.catalog = base, None, None, None
            self._external_task = None

    async def _poll(self) -> None:
        if not self.visible or self.base is None:
            return
        base = self.base
        code, status = await run.io_bound(get, base, "/status", timeout_s=0.8)
        if base != self.base:
            return
        reachable = (code == 200 and isinstance(status, dict)
                     and status.get("serving_backend") == "dfc-skill-server")
        changed = reachable != self.reachable or (reachable and status != self.status)
        self.reachable = reachable
        if reachable:
            self.status = status
            if self.catalog is None or self.catalog.get("digest") != status.get("catalog_digest") \
                    or self.catalog.get("library") != status.get("library"):
                code, catalog = await run.io_bound(get, base, "/catalog")
                if base != self.base:
                    return
                if code != 200 or not isinstance(catalog, dict) or (
                        "digest" in catalog and catalog["digest"] != status.get("catalog_digest")):
                    catalog = None  # Don't offer a previous library while retrying.
                changed = changed or self.catalog != catalog
                self.catalog = catalog
        else:
            self.status = None
        if reachable and self._default_task():
            return
        if changed:
            self.page.update()

    def _default_task(self) -> bool:
        """With no profile dropdown, an empty Task row would leave ▶ Run with nothing to start.

        Fill it once with the task of the server's last rollout, when that task still has
        exactly one rollout profile. True when the Task row was set (the page then redraws).
        """
        if self._task_defaulted or not self.continuous or self.catalog is None:
            return False
        self._task_defaulted = True
        task = ((self.status or {}).get("last_run") or {}).get("task")
        if self.page.task_name or not task \
                or task not in {t.name for t in getattr(self.page, "_tasks", [])} \
                or sum(e.get("task") == task for e in self._entries()) != 1:
            return False
        self.page._set_task(task)
        return True

    # -- what the Run row asks -------------------------------------------------

    @property
    def continuous(self) -> bool:
        return ((self.status or {}).get("agent") or {}).get("mode") == "continuous"

    def _entries(self) -> list[dict]:
        catalog = self.catalog or {}
        skills = catalog.get("skills", [])
        return skills + catalog.get("profiles", []) if self.continuous else skills

    def selection(self) -> str | None:
        """The Task row's own rollout profile on a continuous server; a legacy server's chosen skill."""
        task = self.page.task_name
        entries = self._entries()
        if self.continuous and not task:
            return None
        if not self.continuous or (self.optional and self._external_task == task):
            return self.choice if any(e["name"] == self.choice for e in entries) else None
        if any(e["name"] == self.choice and e.get("task") in (task, None) for e in entries):
            return self.choice
        matches = [e["name"] for e in entries if e.get("task") == task]
        if task in matches:
            return task
        return matches[0] if len(matches) == 1 else None

    def entry(self, name: str | None = None) -> dict | None:
        name = self.selection() if name is None else name
        for entry in self._entries():
            if entry["name"] == name:
                return entry
        return None

    def problem(self) -> str | None:
        """Why ▶ Run cannot start a skill run now, or None."""
        if not self.visible:
            return None
        entry = self.entry() if self.reachable else None
        if entry is None and self.optional:
            return None  # the run waits for a program the operator starts
        if not self.reachable:
            return "the skill server is not answering"
        if entry is None:
            if not self.continuous:
                return "choose a skill"
            task = self.page.task_name
            if not task:
                return "choose a task"
            several = sum(e.get("task") == task for e in self._entries()) > 1
            return (f"the skill library has several rollout profiles for task {task}" if several
                    else f"the skill library has no rollout profile for task {task}")
        try:
            typed_arguments(entry, self.values.get(entry["name"], {}))
        except ValueError as exc:
            return str(exc)
        task = self.page.task_name
        if entry.get("task") and task and entry["task"] != task:
            return f"{entry['name']} is for task {entry['task']}"
        return None

    def launch(self) -> dict | None:
        """Pin a continuous profile so a changed server cannot execute it as a skill."""
        entry = self.entry() if self.visible and self.reachable else None
        if entry is None:
            return None
        launch = {"skill": entry["name"],
                  "arguments": typed_arguments(entry, self.values.get(entry["name"], {}))}
        if self.continuous:
            launch["continuous"] = True
        return launch

    # -- view ------------------------------------------------------------------

    def signature(self) -> tuple:
        self.visible = True
        return (self.base, self.reachable, self.optional,
                json.dumps(self.status, sort_keys=True, default=str),
                (self.catalog or {}).get("digest"), self.choice,
                json.dumps(self.values, sort_keys=True), self.page.task_name)

    def hide(self) -> None:
        self.visible = False

    def choose(self, name: str | None) -> None:
        self.choice = name
        self._external_task = self.page.task_name if self.optional and name is None else None
        entry = self.entry(name)
        # The skill's task gives the run its home pose and dataset: follow it.
        if entry and entry.get("task") and entry["task"] != self.page.task_name \
                and entry["task"] in {t.name for t in getattr(self.page, "_tasks", [])}:
            self.page._set_task(entry["task"])
            return
        self.page.update()

    def _set_value(self, skill: str, name: str, value: Any) -> None:
        self.values.setdefault(skill, {})[name] = value
        self.page.update()

    def build(self) -> None:
        status = self.status or {}
        library = (self.catalog or {}).get("library") or status.get("library") or {}
        current = status.get("current")
        entries = self._entries()
        names = [entry["name"] for entry in entries]
        if self.choice not in names:
            self.choice = None
        selected = self.selection()
        if self.continuous:
            label = "Skill server"
        else:
            label = "Skill"
            placeholder = "Choose a skill…"
            help_text = ("What the skill server runs when you press ▶ Run. Choosing a skill "
                         "fills the Task row.")
            summaries = {entry["name"]: entry.get("summary") or "" for entry in entries}
            if self.optional:
                placeholder = "External program"
                help_text += " Clear this field to wait for a program you start yourself."
        with stx.container("server_control_row"):
            cols = stx.columns(logic.SERVER_ROW_COLUMNS, gap="small", valign="center")
        with cols[0]:
            stx.markdown(f'<h4 class="dfc-inline-control-label">{label}</h4>')
        with cols[1]:
            if self.continuous:
                # No choice to make here: the Task row names the rollout, and the
                # Agent Manager decides who drives it and which skill runs.
                stx.caption(
                    f"▶ Run starts the `{_t(selected)}` rollout holding at the current position."
                    if selected else ":orange[Select a task in the Task row above. ▶ Run starts its rollout.]"
                    if not self.page.task_name
                    else ":gray[▶ Run waits for a program you start yourself.]"
                    if self.optional else f":red[{_t(self.problem() or 'no rollout profile')}]",
                    help="The rollout streams a hold target until a skill is chosen. In Agent "
                         "Manager, switch the agent in or out of the loop and run any offered "
                         "skill yourself.")
            else:
                stx.selectbox(
                    names, selected, key="skill_choice", clearable=True,
                    placeholder=placeholder if self.reachable else "Skill server not answering",
                    on_change=self.choose, disabled=not self.reachable,
                    format_func=lambda n: f"{n} — {summaries.get(n, '')}" if summaries.get(n) else n,
                    help=help_text,
                )
        with cols[2]:
            stx.link_button(
                "Agent Manager", agent_manager_url(selected), key="cap_inspector",
                icon="open_in_new", help="Switch the agent in or out of the loop, run a skill "
                "yourself, and open skill source, agent memories and the live run in a new tab. Agent Manager is its own service and shows the skill server it was "
                "started for.",
            )
        if self.reachable is None:
            stx.caption(":gray[Skill server · checking…]")
            return
        if not self.reachable:
            if self.optional:
                stx.caption(f":orange[No skill server at `{self.base}` (start it with "
                            f"`{START_HINT}`).] ▶ Run waits for a program you start yourself.")
            else:
                stx.caption(f":red[●] No skill server at `{self.base}`. "
                            f"Start it with `{START_HINT}`.")
            return
        if library.get("error"):
            stx.caption(f":red[skill library: {_t(library['error'])}]")
        if library.get("commit"):
            dirty = " · :orange[uncommitted edits are not run]" if library.get("dirty") else ""
            title = Path(library.get("repo") or "").name or "Skill library"
            stx.caption(f":gray[{_t(title)} @ `{library.get('short') or library['commit'][:7]}`"
                        f"{' (' + _t(library['branch']) + ')' if library.get('branch') else ''}]"
                        f"{dirty}")
        for problem in (self.catalog or {}).get("problems") or []:
            stx.caption(f":red[catalog: {_t(problem)}]")
        entry = self.entry()
        if entry is None and self.optional and not current:
            stx.caption(":gray[▶ Run waits for an external program you start yourself. "
                        "The run fails if none connects.]")
        continuous = continuous_text(status, selected)
        if continuous:
            stx.caption(continuous)
        elif current:
            stx.caption(f":green[●] Running `{current.get('skill')}` · run `{current.get('run_id')}`"
                        + self._status_suffix(current.get("results") or {}))
        if entry is not None:
            self._build_arguments(entry)
            task = self.page.task_name
            where = f"task `{entry['task']}`" if entry.get("task") else "any task"
            views = ", ".join(f"`{v}`" for v in entry.get("cameras") or []) or "none"
            arms = ", ".join(entry.get("sides") or []) or "from parameters"
            details = f"{where} · arms {arms} · views {views}"
            if self.continuous:
                stx.caption(f":gray[Rollout profile · {details}]")
            else:
                stx.caption(f":gray[{_t(entry.get('summary'))} · {details} · "
                            f"{record_text(entry.get('record'))}]",
                            help=_t(entry.get("doc") or ""), wide_help=True)
            if entry.get("task") and task and entry["task"] != task:
                stx.caption(f":red[{entry['name']} is for task `{entry['task']}`; the Task row "
                            f"has `{task}`. Pick that task to run it.]")
        last = status.get("last_run")
        if last and not current:
            stx.caption(last_run_text(last))

    @staticmethod
    def _status_suffix(results: dict) -> str:
        for value in results.values():
            if isinstance(value, dict) and "status" in value:
                return f" · status `{_t(value['status'])}`"
        return ""

    def _build_arguments(self, entry: dict) -> None:
        arguments = entry.get("arguments") or []
        if not arguments:
            return
        typed = self.values.setdefault(entry["name"], {})
        for argument in arguments:
            name, kind = argument["name"], argument.get("type")
            unit = f" [{argument['unit']}]" if argument.get("unit") else ""
            bounds = ""
            if argument.get("min") is not None or argument.get("max") is not None:
                bounds = f" · {argument.get('min', '')}…{argument.get('max', '')}{unit}"
            help_text = f"{argument.get('doc') or name}{bounds} · default {argument.get('default')}"
            with stx.container(f"skill_arg_row_{name}"):
                cols = stx.columns(logic.SERVER_ROW_COLUMNS, gap="small", valign="center")
            with cols[0]:
                stx.caption(f"{name}{unit}")
            with cols[1]:
                key = f"skill_arg_{entry['name']}_{name}"
                if kind == "bool":
                    stx.checkbox(
                        argument.get("doc") or name, bool(typed.get(name, argument.get("default"))),
                        key=key, help=help_text,
                        on_change=lambda v, n=name: self._set_value(entry["name"], n, bool(v)))
                elif kind == "choice":
                    stx.selectbox(
                        argument.get("choices") or [], typed.get(name, argument.get("default")),
                        key=key, help=help_text,
                        on_change=lambda v, n=name: self._set_value(entry["name"], n, v))
                else:
                    shown = typed.get(name)
                    stx.text_input(
                        "" if shown is None else str(shown), key=key, commit=True,
                        placeholder=f"{argument.get('default')}", help=help_text,
                        on_change=lambda v, n=name: self._set_value(entry["name"], n, v))
            with cols[2]:
                if argument.get("doc") and kind != "bool":
                    stx.caption(f":gray[{_t(argument['doc'])}]")
