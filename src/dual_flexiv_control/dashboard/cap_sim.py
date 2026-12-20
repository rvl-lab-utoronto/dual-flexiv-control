"""The simulated table, the sim agent's environment generator per task, and what it made of each real rollout."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from . import skill_panel, stx
from .cap_library import local_runtime
from .session import _runtime_dir
from .stx import esc

STUDIO_PORT_ENV = "DFC_SIM_STUDIO_PORT"
STUDIO_PORT = 8506

_STATUS = {"completed": "Analyzed", "analyzing": "Analyzing…", "failed": "Failed",
           "no_prompt": "Waiting for a sim agent prompt"}


def _uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def _when(t) -> str:
    try:
        return datetime.fromtimestamp(t).strftime("%b %d · %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def studio_port() -> int:
    return int(os.environ.get(STUDIO_PORT_ENV) or STUDIO_PORT)


def _studio_up() -> bool:
    """Whether the simulated table's page answers on this machine."""
    try:
        with socket.create_connection(("127.0.0.1", studio_port()), timeout=.3):
            return True
    except OSError:
        return False


def _snapshot(runtime: Path, task: str | None) -> dict:
    """Text only. Pictures are read when something changed."""
    from dual_flexiv_control.real2sim import layouts

    store = layouts.Store(runtime)
    rollouts = store.recent(40)
    tasks = sorted({*store.tasks(), *(row["task"] for row in rollouts)})
    if task not in tasks:
        task = rollouts[0]["task"] if rollouts else tasks[0] if tasks else None
    current = store.generator(task) if task else None
    rows = [row for row in rollouts if row["task"] == task]
    key = [task, tasks,
           current and [current["revision"], [(a["name"], a["enabled"]) for a in current["axes"]]],
           [(row["launch_id"], row["status"].get("status")) for row in rows]]
    return {"task": task, "tasks": tasks, "generator": current, "rollouts": rows,
            "signature": hashlib.sha256(json.dumps(key).encode()).hexdigest()}


def _pictures(runtime: Path, snapshot: dict) -> dict:
    from dual_flexiv_control.real2sim import layouts

    store = layouts.Store(runtime)
    current = snapshot["generator"]
    pictures = {"samples": [], "evidence": {}}
    if not current:
        return pictures
    for path in store.samples(snapshot["task"], current["revision"]):
        pictures["samples"].append(_uri(path.read_bytes()))
    for launch in {axis["launch_id"] for axis in current["axes"]}:
        try:
            cameras = store.launch(launch)["cameras"]
            camera = "static_left" if "static_left" in cameras else cameras[0]
            pictures["evidence"][launch] = _uri(layouts.thumbnail(store.frame(launch, camera)))
        except (OSError, ValueError, KeyError, IndexError):
            continue
    return pictures


def _set_enabled(runtime: Path, task: str, name: str, enabled: bool) -> None:
    from dual_flexiv_control.real2sim import layouts

    layouts.Store(runtime).set_enabled(task, name, enabled)


class SimView:
    def __init__(self, base: str) -> None:
        self.base = base
        self.signature = None
        with stx.el("div", "cap-review-picker") as self.actions:
            self.picker = ui.select({}, label="Task").props('outlined dense aria-label="Task"')
            self.picker.on_value_change(self._forget)
        # The simulator's own page, served by the world server. It is built once and never rebuilt, so the
        # view and its camera stay put while the rest of the tab refreshes.
        with stx.el("div", "cap-sim-studio") as self.studio:
            stx.raw("<h3>Simulated table</h3><p>Randomize scene draws a starting layout from this task's "
                    "generator. Simulate rollout runs the saved skill on the scene as it stands, with no agent.</p>",
                    "cap-review-content")
            stx.raw(f'<iframe title="Simulated table" src="{esc(skill_panel.sibling_url(studio_port()))}" '
                    'allow="fullscreen"></iframe>')
        self.studio.set_visibility(False)
        self.studio_note = ui.label().classes("cap-sim-note")
        self.note = ui.label().classes("cap-sim-note")
        self.body = stx.el("div", "cap-sim-body")

    def _forget(self) -> None:
        self.signature = None

    async def _toggle(self, task: str, name: str, enabled: bool) -> None:
        try:
            await run.io_bound(_set_enabled, Path(_runtime_dir()), task, name, enabled)
        except (OSError, ValueError):
            ui.notify("Could not change the axis.", type="negative")
        else:
            ui.notify(f"{name} switched {'on' if enabled else 'off'} for new simulated scenes.", type="positive")
        self.signature = None

    async def update(self, status: dict) -> None:
        if not local_runtime(self.base, status):
            self.picker.set_visibility(False)
            self.body.set_visibility(False)
            self.studio.set_visibility(False)
            self.studio_note.set_text("")
            self.note.set_text("The sim agent is available on the local DFC server.")
            return
        runtime = Path(_runtime_dir())
        up = await run.io_bound(_studio_up)
        self.studio.set_visibility(up)
        self.studio_note.set_text("" if up else "The simulated table is not running. Start it with: "
                                  "systemctl --user start dfc-sim-studio")
        selected = self.picker.value
        try:
            snapshot = await run.io_bound(_snapshot, runtime, selected)
            if snapshot["signature"] == self.signature or selected != self.picker.value:
                return
            pictures = await run.io_bound(_pictures, runtime, snapshot)
        except (OSError, ValueError, KeyError, TypeError):
            self.note.set_text("Cannot read the sim agent's files. Retrying…")
            return
        if selected != self.picker.value:
            return
        signature = snapshot["signature"]
        if snapshot["tasks"] != list(self.picker.options):
            self.picker.set_options(snapshot["tasks"], value=snapshot["task"])
        self.picker.set_visibility(len(snapshot["tasks"]) > 1)
        self.signature = signature
        self.body.set_visibility(True)
        self.body.clear()
        with self.body:
            self._build(snapshot, pictures)

    def _build(self, snapshot: dict, pictures: dict) -> None:
        current, task = snapshot["generator"], snapshot["task"]
        if task is None:
            self.note.set_text("No real rollout has been recorded for the sim agent yet. "
                               "It looks at the first frame of each one once its prompt is saved.")
            return
        self.note.set_text("")
        if current is None:
            stx.raw(f"<h3>{esc(task)}</h3><p>No environment generator yet.</p>", "cap-review-content")
        else:
            stx.raw(
                f"<h3>{esc(task)}</h3><p>Generator revision <b>{current['revision']}</b> · "
                f"{esc(_when(current.get('updated_at')))} · from rollout "
                f"<b>{esc(current['launch_id'][:8])}</b></p><p>{esc(current.get('summary') or '')}</p>",
                "cap-review-content")
            if pictures["samples"]:
                stx.raw("<h3>Sampled starting scenes</h3><div class='cap-sim-samples'>" + "".join(
                    f'<img alt="Simulated starting scene" src="{uri}">' for uri in pictures["samples"]) + "</div>",
                    "cap-review-content")
            stx.raw("<h3>Axes</h3>", "cap-review-content")
            for axis in current["axes"]:
                with stx.el("article", "cap-sim-axis" + ("" if axis["enabled"] else " is-off")):
                    with stx.el("div"):
                        with stx.el("header"):
                            stx.raw(esc(axis["name"]), tag="h4")
                            ui.switch("On" if axis["enabled"] else "Off", value=axis["enabled"],
                                      on_change=lambda e, name=axis["name"]: self._toggle(task, name, e.value)
                                      ).props(f'dense aria-label="Use axis {axis["name"]}"')
                        stx.raw(
                            f"<dl><dt>Varies</dt><dd>{esc(axis['varies'])}</dd>"
                            f"<dt>Range</dt><dd>{esc(axis['range'])}</dd>"
                            f"<dt>Why</dt><dd>{esc(axis['reasoning'])}</dd>"
                            f"<dt>Added</dt><dd>revision {axis['revision']}, rollout "
                            f"{esc(axis['launch_id'][:8])}</dd></dl>")
                    uri = pictures["evidence"].get(axis["launch_id"])
                    if uri:
                        stx.raw(f'<img alt="First frame of rollout {esc(axis["launch_id"][:8])}" src="{uri}">')
        rows = []
        for row in snapshot["rollouts"]:
            status = row["status"]
            label = _STATUS.get(status.get("status"), "Waiting")
            detail = status.get("summary") or status.get("reason") or ""
            if status.get("status") == "completed":
                added = status.get("added") or []
                label += (" · no change" if status.get("covered") else
                          f" · revision {status.get('revision')}" + (f" · added {', '.join(added)}" if added else ""))
            rows.append(f"<article><strong>{esc(_when(row['started']))} · {esc(row['launch_id'][:8])}</strong> "
                        f"<span>{esc(label)}</span><p>{esc(detail)}</p></article>")
        stx.raw("<h3>Real rollouts</h3>" + ("".join(rows) or "<p>None yet.</p>"), "cap-review-content")
