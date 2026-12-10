"""The skill server's own controls, under the Run row: which skill, its arguments.

Shown when the Run row is "code as policy" (``stream``), where the skill is
optional (none chosen: the run waits for a program the operator starts), or
points at a skill server some other way (``auto`` on a server whose metadata
says it is one), where a skill is required. The dashboard reads the
server over plain HTTP on the same port (``/status``, ``/catalog``). Nothing
here starts, arms or loads anything on the server: the chosen skill and its
arguments travel with ▶ Run, and the session daemon checks them with the server
before any arm moves.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from nicegui import run
from nicegui import ui

from . import logic
from . import stx

log = logging.getLogger(__name__)

START_HINT = "clients/dfc_skill_server/serve.sh start"
POLL_S = 1.0


def _t(text: object) -> str:
    """Server-supplied text, safe inside a ``:color[...]`` caption."""
    return stx.safe(text).replace("[", "(").replace("]", ")").replace("`", "'")


def get(base: str, path: str, *, timeout_s: float = 2.0) -> tuple[int, Any]:
    """``(status code, JSON)`` from the skill server; code 0 when unreachable."""
    try:
        with urllib.request.urlopen(base + path, timeout=timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"error": str(exc)}
    except (OSError, ValueError) as exc:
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
    head = f"Last run · `{_t(last.get('skill'))}` at `{str(last.get('commit'))[:7]}`"
    if last.get("error"):
        return f":red[{head} · failed with an error: {_t(last['error'])}]"
    outcome = ("success" if last.get("success") else "failed"
               if last.get("success") is False else "judge it yourself")
    return f":gray[{head} · {outcome}]"


class SkillPanel:
    def __init__(self, page) -> None:
        self.page = page
        self.visible = False
        self.base: str | None = None
        self.reachable: bool | None = None
        self.status: dict | None = None
        self.catalog: dict | None = None
        self.choice: str | None = None
        self.values: dict[str, dict[str, Any]] = {}   # skill -> argument -> typed value
        #: Code as policy: no skill is a valid choice (a program you start drives the run).
        self.optional = False
        self._timer = None

    # -- polling ---------------------------------------------------------------

    def start(self) -> None:
        """Create the poll timer (inside the page's client context)."""
        self._timer = ui.timer(POLL_S, self._poll)

    def point_at(self, host: str, port: int) -> None:
        base = f"http://{host}:{int(port)}"
        if base != self.base:
            self.base, self.reachable, self.status, self.catalog = base, None, None, None

    async def _poll(self) -> None:
        if not self.visible or self.base is None:
            return
        base = self.base
        code, status = await run.io_bound(get, base, "/status", timeout_s=0.8)
        if base != self.base:
            return
        reachable = code == 200 and status.get("serving_backend") == "dfc-skill-server"
        changed = reachable != self.reachable or (reachable and status != self.status)
        self.reachable = reachable
        if reachable:
            self.status = status
            if self.catalog is None or self.catalog.get("digest") != status.get("catalog_digest") \
                    or (self.catalog.get("library") or {}).get("dirty") != \
                    (status.get("library") or {}).get("dirty"):
                code, catalog = await run.io_bound(get, base, "/catalog")
                if code == 200 and base == self.base:
                    self.catalog, changed = catalog, True
        else:
            self.status = None
        if changed:
            self.page.update()

    # -- what the Run row asks -------------------------------------------------

    def entry(self, name: str | None = None) -> dict | None:
        name = self.choice if name is None else name
        for entry in (self.catalog or {}).get("skills", []):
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
            return "choose a skill"
        try:
            typed_arguments(entry, self.values.get(entry["name"], {}))
        except ValueError as exc:
            return str(exc)
        task = self.page.task_name
        if entry.get("task") and task and entry["task"] != task:
            return f"{entry['name']} is for task {entry['task']}"
        return None

    def launch(self) -> dict | None:
        """``{"skill", "arguments"}`` for the start command, or None."""
        entry = self.entry() if self.visible and self.reachable else None
        if entry is None:
            return None
        return {"skill": entry["name"],
                "arguments": typed_arguments(entry, self.values.get(entry["name"], {}))}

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
        entries = (self.catalog or {}).get("skills", [])
        names = [entry["name"] for entry in entries]
        if self.choice not in names:
            self.choice = None
        summaries = {entry["name"]: entry.get("summary") or "" for entry in entries}
        with stx.container("server_control_row"):
            cols = stx.columns(logic.SERVER_ROW_COLUMNS, gap="small", valign="center")
        with cols[0]:
            stx.markdown('<h4 class="dfc-inline-control-label">Skill</h4>')
        with cols[1]:
            stx.selectbox(
                names, self.choice, key="skill_choice", clearable=True,
                placeholder=(("No skill: a program you start" if self.optional
                              else "Choose a skill…") if self.reachable
                             else "Skill server not answering"),
                on_change=self.choose, disabled=not self.reachable,
                format_func=lambda n: f"{n} — {summaries.get(n, '')}" if summaries.get(n) else n,
                help="What the skill server runs when you press ▶ Run. Choosing one moves "
                     "nothing; its task fills the Task row. With no skill chosen, the run "
                     "waits for a program you start yourself (the agent, a script)."
                     if self.optional else
                     "What the skill server runs when you press ▶ Run. Choosing one moves "
                     "nothing; its task fills the Task row.",
            )
        with cols[2]:
            if library.get("commit"):
                dirty = " · :orange[uncommitted edits are not run]" if library.get("dirty") else ""
                stx.caption(f":gray[cijntje-skills @ `{library.get('short') or library['commit'][:7]}`"
                            f"{' (' + _t(library['branch']) + ')' if library.get('branch') else ''}]"
                            f"{dirty}")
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
        for problem in (self.catalog or {}).get("problems") or []:
            stx.caption(f":red[catalog: {_t(problem)}]")
        entry = self.entry()
        if entry is None and self.optional and not current:
            stx.caption(":gray[No skill chosen: ▶ Run waits for a program you start yourself "
                        "(the agent, a script); it fails if none connects.]")
        if current:
            stx.caption(f":green[●] Running `{current.get('skill')}` · run `{current.get('run_id')}`"
                        + self._status_suffix(current.get("results") or {}))
        if entry is not None:
            self._build_arguments(entry)
            task = self.page.task_name
            where = f"task `{entry['task']}`" if entry.get("task") else "any task"
            streams = ", ".join(f"`{s}`" for s in entry.get("streams") or {}) or "none"
            stx.caption(f":gray[{_t(entry.get('summary'))} · {where} · arms "
                        f"{', '.join(entry.get('sides') or []) or 'from parameters'} · streams "
                        f"{streams} · {record_text(entry.get('record'))}]",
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
