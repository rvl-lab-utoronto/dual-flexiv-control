"""The Program row under the Run row: pick what the program server runs.

Shown when the Run row's policy is a stream policy. The dashboard talks to the
program server over its localhost HTTP API only: it lists the entries and
loads the chosen one with its default arguments (the argument form, preflight
and log views are not shown for now; their calls remain). It never starts, restarts or signals the server's process, and nothing
here starts a run: the ▶ Run button does.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from nicegui import run
from nicegui import ui
from omegaconf import OmegaConf

from .policy_servers import POLICY_GROUP_DIR

from . import logic
from . import stx

log = logging.getLogger(__name__)

PROGRAM_SERVER_URL = os.environ.get("DFC_PROGRAM_SERVER_URL", "http://127.0.0.1:28100")
START_HINT = "clients/dfc_program_server/serve.sh start"
POLL_S = 1.0
LOG_LINES = 14


def _t(text: object) -> str:
    """Server-supplied text, safe inside a ``:color[...]`` caption."""
    return stx.safe(text).replace("[", "(").replace("]", ")").replace("`", "'")


def is_stream_policy(policy: str | None, policy_dir: Path = POLICY_GROUP_DIR) -> bool:
    if not policy:
        return False
    path = Path(policy_dir) / f"{policy}.yaml"
    return path.is_file() and str(OmegaConf.load(path).get("kind", "remote")) == "stream"


def call(path: str, body: dict | None = None, *, timeout_s: float = 2.0) -> tuple[int, Any]:
    """``(status code, JSON)`` from the program server; code 0 when unreachable."""
    request = urllib.request.Request(
        PROGRAM_SERVER_URL + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read())
        except ValueError:
            return exc.code, {"error": str(exc)}
    except (OSError, ValueError) as exc:
        return 0, {"error": str(exc)}


class ProgramPanel:
    def __init__(self, page) -> None:
        self.page = page
        self.visible = False
        self.reachable: bool | None = None
        self.status: dict | None = None
        self.catalog: dict | None = None
        self.catalog_sha: Any = None
        self.choice: str | None = None
        self.values: dict[str, dict[str, Any]] = {}   # entry -> argument -> typed text/value
        self.parameters_file = ""
        self.preflight: dict | None = None
        self.message: tuple[str, str] | None = None   # (kind, text)
        self.lines: list[dict] = []
        self.busy: str | None = None
        self._timer = None

    # -- polling ---------------------------------------------------------------

    def start(self) -> None:
        """Create the poll timer (inside the page's client context)."""
        self._timer = ui.timer(POLL_S, self._poll)

    async def _poll(self) -> None:
        if not self.visible:
            return
        code, status = await run.io_bound(call, "/status", timeout_s=0.8)
        reachable = code == 200
        changed = reachable != self.reachable or (reachable and status != self.status)
        self.reachable = reachable
        if reachable:
            self.status = status
            if self.catalog is None or self.catalog_sha != status.get("started_at"):
                code, catalog = await run.io_bound(call, "/catalog")
                if code == 200:
                    self.catalog, self.catalog_sha, changed = catalog, status.get("started_at"), True
            since = self.lines[-1]["seq"] if self.lines else 0
            if status.get("log_seq", 0) != since:
                code, body = await run.io_bound(call, f"/log?since={since if status.get('log_seq', 0) > since else 0}")
                if code == 200:
                    fresh = body.get("lines") or []
                    self.lines = (self.lines + fresh if since and fresh and fresh[0]["seq"] > since
                                  else fresh)[-200:]
                    changed = True
        else:
            self.status = None
        if changed:
            self.page.update()

    async def _post(self, label: str, path: str, body: dict | None = None,
                    timeout_s: float = 10.0) -> tuple[int, Any]:
        self.busy, self.message = label, None
        self.page.update()
        try:
            code, reply = await run.io_bound(call, path, body or {}, timeout_s=timeout_s)
        finally:
            self.busy = None
        if code == 0:
            self.message = ("error", f"Program server unreachable: {reply.get('error')}")
        elif code != 200:
            self.message = ("error", str(reply.get("error") or reply))
        self.page.update()
        return code, reply

    # -- actions ---------------------------------------------------------------

    def _entry(self, name: str | None) -> dict | None:
        for entry in (self.catalog or {}).get("entries", []):
            if entry["name"] == name:
                return entry
        return None

    def _arguments(self, entry: dict) -> dict:
        """The operator's arguments, converted from what was typed."""
        typed = self.values.get(entry["name"], {})
        out = {}
        for argument in entry["arguments"]:
            name = argument["name"]
            if not argument["operator"] or name not in typed:
                continue
            value = typed[name]
            if argument["type"] in ("int", "float") and isinstance(value, str):
                text = value.strip()
                if not text:
                    continue
                try:
                    value = int(text) if argument["type"] == "int" else float(text)
                except ValueError:
                    raise ValueError(f"{name}: {text!r} is not a number") from None
            out[name] = value
        return out

    async def arm(self) -> None:
        entry = self._entry(self.choice)
        if entry is None:
            return
        try:
            arguments = self._arguments(entry)
        except ValueError as exc:
            self.message = ("error", str(exc))
            self.page.update()
            return
        self.preflight = None
        code, _ = await self._post("arming", "/select", {
            "entry": entry["name"], "arguments": arguments,
            "parameters_file": self.parameters_file.strip() or None})
        if code == 200:
            self.message = ("info", f"Selected {entry['name']}. Start it with ▶ Run.")
            self.page.update()

    async def run_preflight(self, full: bool = False) -> None:
        code, reply = await self._post("preflight", "/preflight", {"full": full}, timeout_s=600.0)
        if code == 200:
            self.preflight = reply
            self.page.update()

    async def simple(self, label: str, path: str) -> None:
        await self._post(label, path)

    async def reload(self) -> None:
        code, catalog = await self._post("reloading", "/reload")
        if code == 200:
            self.catalog = catalog
            self.page.update()

    # -- view ------------------------------------------------------------------

    def signature(self) -> tuple:
        self.visible = True
        return (self.reachable, json.dumps(self.status, sort_keys=True, default=str),
                self.catalog_sha, self.choice, json.dumps(self.values, sort_keys=True),
                self.parameters_file, json.dumps(self.preflight, default=str), self.message,
                len(self.lines) and self.lines[-1]["seq"], self.busy,
                self.page.task_name, self._policy_name())

    def _policy_name(self) -> str | None:
        return getattr(self.page, "program_policy", None)

    def hide(self) -> None:
        self.visible = False

    def build(self) -> None:
        """One row: which program the program server runs for the next ▶ Run.

        Choosing one loads it on the server with its default arguments;
        clearing the choice unloads it. Nothing moves until a run is started.
        """
        policy = self._policy_name()
        status = self.status or {}
        state, selection = status.get("state"), status.get("selection")
        running = state == "running"
        entries = [e for e in (self.catalog or {}).get("entries", [])
                   if not e.get("policy") or not policy or e["policy"] == policy]
        names = [e["name"] for e in entries]
        kinds = {e["name"]: e["kind"] for e in entries}
        if self.busy is None:  # show what the server has, not what was last clicked
            loaded = (selection or {}).get("entry")
            self.choice = loaded if loaded in names else None
        with stx.container("server_control_row"):
            cols = stx.columns(logic.SERVER_ROW_COLUMNS, gap="small", valign="center")
        with cols[0]:
            stx.markdown('<h4 class="dfc-inline-control-label">Program</h4>')
        with cols[1]:
            stx.selectbox(
                names, self.choice, key="program_entry", clearable=True,
                placeholder="Select a program…" if self.reachable else "Program server not running",
                format_func=lambda n: n if kinds.get(n) == "program" else f"{n} ({kinds.get(n)})",
                on_change=lambda v: asyncio.create_task(self.choose(v)),
                disabled=not self.reachable or running or self.busy is not None,
                help="What the program server runs when you press ▶ Run, with its default "
                     "arguments. Choosing a program moves nothing.",
            )
        if self.reachable is None:
            stx.caption(":gray[Program server · checking…]")
            return
        if not self.reachable:
            stx.caption(f":red[●] Program server is not running at `{PROGRAM_SERVER_URL}`. "
                        f"Start it with `{START_HINT}`; until then ▶ Run waits for a "
                        "program you start yourself.")
            return
        if self.busy:
            stx.caption(f":gray[{self.busy}…]")
        elif running:
            stx.caption(f":green[●] Running `{(selection or {}).get('entry')}`")
        elif state == "idle":
            stx.caption(":orange[No program selected: ▶ Run will wait for a program you "
                        "start yourself.]")
        for problem in status.get("catalog_problems") or []:
            stx.caption(f":red[catalog: {_t(problem)}]")
        if self.message and self.message[0] == "error":
            stx.caption(f":red[{_t(self.message[1])}]")
        self._build_mismatch(selection, policy)
        self._build_run(status)

    async def choose(self, name: str | None) -> None:
        """Load ``name`` on the server for the next run; ``None`` unloads."""
        if name is None:
            await self.simple("clearing", "/deselect")
            return
        self.choice = name
        await self.arm()

    def _build_mismatch(self, selection: dict | None, policy: str | None) -> None:
        if not selection:
            return
        task = self.page.task_name
        problems = []
        if selection.get("task") and task and selection["task"] != task:
            problems.append(f"it is for task `{selection['task']}`, the Task row has `{task}`")
        if selection.get("policy") and policy and selection["policy"] != policy:
            problems.append(f"it is for policy `{selection['policy']}`, the Run row has `{policy}`")
        if problems:
            stx.caption(":red[" + "; ".join(problems) + " — the server will refuse that run]")

    def _build_run(self, status: dict) -> None:
        last = status.get("last_run")
        if status.get("current") or not last:
            return
        outcome = ("success" if last.get("success") else "failed" if last.get("success") is False
                   else "judge it yourself")
        error = f" · {_t(last['error'])}" if last.get("error") else ""
        stx.caption(f":gray[Last run · `{last.get('entry')}` · {outcome}{error}]")
