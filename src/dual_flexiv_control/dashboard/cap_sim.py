"""The Sim tab: a measured real rollout played back beside its simulated replay, and under it the
sim agent's environment generator per task with what it made of each real rollout.

The player shows what ``scripts/sim_fidelity.py`` measured (``real2sim/fidelity_reports.py``): the
recording's own video next to the simulator's viewer, which is asked to show the same moment of the
replay (``dfc_sim_world.link.Replay``), and a timeline of the rollout's chunks: each grasp, and each
move between two. ``static/cap_replay.js`` is the player; this module gives it what to play and
passes the moment it shows on to the viewer.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
import os
import socket
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from . import cap_variants, skill_panel, stx
from .cap_library import local_runtime
from .session import _runtime_dir
from .stx import esc

STUDIO_PORT_ENV = "DFC_SIM_STUDIO_PORT"
STUDIO_PORT = 8506

MEDIA = "/_dfc/sim/replay"
# Which open page has the simulated table for its player, when it last asked and last moved; a
# holder silent for HOLD_S has let go, and one still for STILL_S can be taken over from.
_HOLDER = {"view": None, "asked": 0., "moved": 0.}
HOLD_S, STILL_S = 3., 1.
_STATUS = {"completed": "Analyzed", "analyzing": "Analyzing…", "failed": "Failed",
           "no_prompt": "Waiting for a sim agent prompt"}
_HOLDS = {"nothing": "nothing", "thickness": "a block by its thickness", "width": "a block by its width"}
_TRANSPORT = """
<div class="cap-replay-track" role="group" aria-label="Chunks of this rollout, with how far the objects overlap and how different the pictures look"><canvas aria-hidden="true"></canvas><div class="cap-replay-head"></div></div>
<div class="cap-replay-transport">
  <button type="button" data-act="prev" aria-label="Previous chunk" title="Previous chunk"><span class="material-icons" aria-hidden="true">skip_previous</span></button>
  <button type="button" data-act="play" aria-label="Play" title="Play"><span class="material-icons" aria-hidden="true">play_arrow</span></button>
  <button type="button" data-act="next" aria-label="Next chunk" title="Next chunk"><span class="material-icons" aria-hidden="true">skip_next</span></button>
  <span class="cap-replay-time">0:00 / 0:00</span>
  <span class="cap-replay-overlap" title="How far the objects of the task overlap in the simulated and the real picture (IoU of their masks): 1 is every one in place"></span>
  <span class="cap-replay-dists" title="How different the simulated and the real picture look (DISTS): 0 is identical, lower is better"></span>
  <label><input type="checkbox" checked> Stop at the end of each chunk</label>
  <label>Speed <select aria-label="Playback speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
  <span class="cap-replay-key"><i class="is-overlap"></i>object overlap (IoU), higher is better <i class="is-dists"></i>picture difference (DISTS), lower is better <i class="is-grasp"></i>grasp <i class="is-move"></i>move</span>
</div>
<p class="cap-replay-caption" aria-live="polite"></p>
"""


def serve_media(app) -> None:
    """Serve a measured launch's recorded video to the player, by launch only."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    from dual_flexiv_control.real2sim import fidelity_reports

    @app.get(MEDIA + "/{launch}/real.mp4")
    def real(launch: str):
        report = fidelity_reports.read(Path(_runtime_dir()), launch)
        found = fidelity_reports.video(report) if report else None
        if found is None:
            raise HTTPException(status_code=404)
        return FileResponse(found["path"], media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600"})

    @app.get(MEDIA + "/{launch}/sim.mp4")
    def film(launch: str):
        report = fidelity_reports.read(Path(_runtime_dir()), launch)
        found = fidelity_reports.film(Path(_runtime_dir()), report) if report else None
        if found is None:
            raise HTTPException(status_code=404)
        return FileResponse(found["path"], media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600"})

    @app.get(MEDIA + "/{launch}/overlap.json")
    def overlap(launch: str):
        scored = fidelity_reports.overlap(Path(_runtime_dir()), launch)
        if scored is None:
            raise HTTPException(status_code=404)
        return {key: scored[key].astype(float).round(4).tolist() for key in ("t", "iou", "dists") if key in scored}


def _uri(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def _when(t) -> str:
    try:
        return datetime.fromtimestamp(t).strftime("%b %d · %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _task(report: dict) -> str:
    return report.get("profile") or (report.get("task") or {}).get("collection_repo_id") or "unknown task"


def chunk(row: dict) -> dict:
    """One span of a measured rollout as the timeline shows it: when, what kind, and in a few words what happened."""
    label = f"Chunk {row['index'] + 1}: {row['kind']}"
    drift = row["table"].get("drifted")
    put = (f" {drift['blocks']} simulated block{'' if drift['blocks'] == 1 else 's'} had to be put right after it."
           if drift and drift["blocks"] else "")
    if row["kind"] != "grasp":
        return {"t0": row["t0"], "t1": row["t1"], "kind": "is-move", "label": label,
                "note": "The arms move between two grasps." + put}
    real, sim = row["jaw"]["real"], row["jaw"]["sim"]
    held = lambda jaw, key: _HOLDS.get(jaw[key], jaw[key])  # noqa: E731
    label += f", {row['side']} hand"
    if row["same_outcome"]:
        note = f"Both jaws close on {held(real, 'gripped')} and have {held(real, 'kept')} when they open."
    else:
        note = (f"The real jaw closes on {held(real, 'gripped')} and has {held(real, 'kept')} when it opens; "
                f"the simulated one closes on {held(sim, 'gripped')} and has {held(sim, 'kept')}.")
    return {"t0": row["t0"], "t1": row["t1"], "kind": "is-grasp",
            "label": label, "note": note + put}


def rollout_label(report: dict) -> str:
    """One measured rollout in the dropdown, with its mean overlap and picture difference once it is scored."""
    mean, apart = report.get("mean_iou"), report.get("mean_dists")
    return (f"{_when(report['recording'].get('started') or report['measured_at'])} · {report['launch'][:8]} · "
            f"{report['recording']['seconds'] / 60:.1f} min · " + ("not scored" if mean is None else f"mean IoU {mean:.2f}")
            + ("" if apart is None else f" · DISTS {apart:.2f}"))


def player_data(runtime: Path, report: dict) -> dict:
    """What the player needs of one measured rollout."""
    from dual_flexiv_control.real2sim import fidelity_reports

    video = fidelity_reports.video(report)
    film = None if video is None else fidelity_reports.film(runtime, report)
    return {"launch": report["launch"], "seconds": report["recording"]["seconds"],
            "spans": [chunk(row) for row in report["spans"]],
            "sim": fidelity_reports.bodies(runtime, report["launch"]) is not None,
            "overlap": None if report.get("mean_iou") is None else f"{MEDIA}/{report['launch']}/overlap.json?v={report['scored_at']}",
            "film": None if film is None else {
                "src": f"{MEDIA}/{report['launch']}/sim.mp4?v={film['path'].stat().st_mtime_ns}", "behind": film["behind"]},
            "video": None if video is None else {
                "src": f"{MEDIA}/{report['launch']}/real.mp4?v={int(report['measured_at'])}",
                "offsets": video["offsets"]}}


def _replays(runtime: Path, cache: dict) -> list:
    """Every measured rollout, newest rollout first. ``cache`` keeps the reports already read."""
    from dual_flexiv_control.real2sim import fidelity_reports

    # A report is read again when its launch is measured again or scored.
    listing = [(*key, fidelity_reports.overlap_at(runtime, key[0])) for key in fidelity_reports.index(runtime)]
    for key in set(cache) - set(listing):
        del cache[key]
    for key in listing:
        if key not in cache:
            report = cache[key] = fidelity_reports.read(runtime, key[0])
            scored = fidelity_reports.overlap(runtime, key[0]) if report else None
            if scored:
                report.update(mean_iou=float(scored["iou"].mean()), scored_at=key[2],
                              mean_dists=float(scored["dists"].mean()) if "dists" in scored else None)
    reports = [cache[key] for key in listing if cache[key] is not None]
    return sorted(reports, key=lambda report: report["recording"].get("started") or report["measured_at"], reverse=True)


def studio_port() -> int:
    return int(os.environ.get(STUDIO_PORT_ENV) or STUDIO_PORT)


def _studio_up() -> bool:
    """Whether the simulated table's page answers on this machine."""
    try:
        with socket.create_connection(("127.0.0.1", studio_port()), timeout=.3):
            return True
    except OSError:
        return False


def _snapshot(runtime: Path, task: str | None, cache: dict | None = None) -> dict:
    """Text only. Pictures are read when something changed."""
    from dual_flexiv_control.real2sim import layouts

    store = layouts.Store(runtime)
    rollouts = store.recent(40)
    measured = _replays(runtime, {} if cache is None else cache)
    tasks = sorted({*store.tasks(), *(row["task"] for row in rollouts), *(_task(report) for report in measured)})
    if task not in tasks:
        task = rollouts[0]["task"] if rollouts else _task(measured[0]) if measured else tasks[0] if tasks else None
    try:
        current = store.generator(task) if task else None
    except ValueError:   # a measured rollout's task under a name the sim agent's store does not take
        current = None
    rows = [row for row in rollouts if row["task"] == task]
    replays = [report for report in measured if _task(report) == task]
    key = [task, tasks,
           current and [current["revision"], [(a["name"], a["enabled"]) for a in current["axes"]]],
           [(row["launch_id"], row["status"].get("status")) for row in rows]]
    return {"task": task, "tasks": tasks, "generator": current, "rollouts": rows, "replays": replays,
            "signature": hashlib.sha256(json.dumps(key).encode()).hexdigest(),
            "replay_signature": hashlib.sha256(json.dumps(
                [task, [(report["launch"], report["measured_at"], report.get("scored_at")) for report in replays]]).encode()).hexdigest()}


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
        self.replay_signature = None
        self.cache: dict = {}
        self.replays: list = []
        self.launch: str | None = None
        self._link = None
        self._asked = None
        self._said = None
        with stx.el("div", "cap-review-picker") as self.actions:
            self.picker = ui.select({}, label="Task").props('outlined dense aria-label="Task"')
            self.picker.on_value_change(self._forget)
            self.rollout = ui.select({}, label="Real rollout").props('outlined dense aria-label="Real rollout"').classes(
                "cap-replay-rollout")
            self.rollout.on_value_change(lambda e: self._choose(e.value))
            self.older = ui.button(icon="chevron_left", on_click=lambda: self._neighbour(1)).props(
                'flat dense aria-label="Previous rollout" title="Previous rollout"')
            self.newer = ui.button(icon="chevron_right", on_click=lambda: self._neighbour(-1)).props(
                'flat dense aria-label="Next rollout" title="Next rollout"')
        # The simulator's own page, served by the world server, and the recording's video beside it. Both are
        # built once and never rebuilt, so the view, its camera and the video stay put while the tab refreshes.
        with stx.el("div", "cap-replay") as self.player:
            with stx.el("div", "cap-replay-views"):
                with stx.el("div", "cap-sim-studio") as self.studio:
                    stx.raw(f'<iframe title="Simulated table" src="{esc(skill_panel.sibling_url(studio_port()))}" '
                            'allow="fullscreen"></iframe>')
                    # The same replay as the simulator's camera draws it, which is what the scores are of.
                    stx.raw('<video class="cap-replay-film" playsinline muted preload="auto" aria-label="The simulated '
                            'replay, seen by the simulated static camera"></video>'
                            '<div class="cap-replay-switch" role="group" aria-label="How the simulation is shown">'
                            '<button type="button" data-view="film">Camera</button>'
                            '<button type="button" data-view="free">3D viewer</button></div>')
                with stx.el("div", "cap-replay-real") as self.real:
                    stx.raw('<video playsinline muted preload="metadata" aria-label="The real rollout, recorded by '
                            'the static camera"></video><p>The recording\'s video is not available here.</p>')
            self.transport = stx.raw(_TRANSPORT, "cap-replay-controls")
            self.data = stx.raw("", "cap-replay-data", hidden="hidden")
        self.studio.set_visibility(False)
        self.studio_note = ui.label().classes("cap-sim-note")
        self.replay_note = ui.label().classes("cap-sim-note")
        self.found = stx.raw("", "cap-review-content cap-variant-findings")
        self.found.set_visibility(False)
        with ui.expansion("Simulator variants", icon="account_tree", value=False).classes("cap-sim-generator"):
            self.family = stx.raw("", "cap-review-content")
        with ui.expansion("Environment generator", icon="tune", value=False).classes("cap-sim-generator"):
            self.note = ui.label().classes("cap-sim-note")
            self.body = stx.el("div", "cap-sim-body")
        ui.on("sim_replay", self._ask)

    def _forget(self) -> None:
        self.signature = self.replay_signature = None

    async def _toggle(self, task: str, name: str, enabled: bool) -> None:
        try:
            await run.io_bound(_set_enabled, Path(_runtime_dir()), task, name, enabled)
        except (OSError, ValueError):
            ui.notify("Could not change the axis.", type="negative")
        else:
            ui.notify(f"{name} switched {'on' if enabled else 'off'} for new simulated scenes.", type="positive")
        self.signature = None

    # The player ---------------------------------------------------------------

    def _ask(self, event) -> None:
        """The player shows a moment: have the simulator's viewer show the same one of the replay."""
        from dual_flexiv_control.real2sim import fidelity_reports, tower_world

        args = event.args if isinstance(event.args, dict) else {}
        launch, t = args.get("launch"), args.get("t")
        if launch != self.launch or not isinstance(t, (int, float)) or not 0 <= t < 1e6:
            return
        runtime = Path(_runtime_dir())
        path = fidelity_reports.bodies(runtime, launch)
        if path is None:
            return
        if not self._holds((launch, float(t))):
            return
        if self._link is None:
            self._link = tower_world.link().Replay(tower_world.replay_folder(runtime), create=True)
        self._link.ask(path, float(t))

    def _holds(self, moment: tuple) -> bool:
        """Whether this page has the simulated table for ``moment``.

        There is one table and any number of open pages. A page keeps the table while it asks (a
        paused player still asks once a second); another page takes it only by moving its own
        player while the holder's is still, or once the holder has gone quiet. Without this a second
        open page flashes its own moment into the first one's view.
        """
        now, moved = time.monotonic(), moment != self._asked
        self._asked = moment
        holder = _HOLDER["view"]
        if holder is not self and holder is not None and now - _HOLDER["asked"] < HOLD_S:
            if not moved or now - _HOLDER["moved"] < STILL_S:
                return False
        if holder is not self or moved:
            _HOLDER["moved"] = now
        _HOLDER.update(view=self, asked=now)
        return True

    async def _agent(self, runtime: Path) -> None:
        """What the variant agent made of the rollout shown, and its variants."""
        now = await run.io_bound(cap_variants.read, runtime, self.launch)
        found, family = cap_variants.findings(now["session"]), cap_variants.family(now["population"])
        if (found, family) != self._said:
            self._said = (found, family)
            self.found.set_content(found)
            self.found.set_visibility(bool(found))
            self.family.set_content(family)

    def _neighbour(self, by: int) -> None:
        launches = [report["launch"] for report in self.replays]
        if self.launch in launches:
            self._choose(launches[min(max(launches.index(self.launch) + by, 0), len(launches) - 1)])

    def _choose(self, launch: str | None) -> None:
        report = next((report for report in self.replays if report["launch"] == launch), None)
        if report is None:
            return
        self.launch = launch
        if self.rollout.value != launch:
            self.rollout.set_value(launch)
        launches = [each["launch"] for each in self.replays]
        self.older.set_enabled(launches.index(launch) < len(launches) - 1)
        self.newer.set_enabled(launches.index(launch) > 0)
        data = player_data(Path(_runtime_dir()), report)
        self.data.set_content(esc(json.dumps(data)))
        self.replay_note.set_text("" if data["sim"] else
                                  "This rollout was measured before replays were recorded: the simulated table "
                                  "does not follow it. Measure it again with scripts/sim_fidelity.py.")

    def _replay(self, snapshot: dict, studio: bool) -> None:
        """Show the player for the task's measured rollouts, or only the simulated table where there are none."""
        self.replays = snapshot["replays"]
        has = bool(self.replays)
        for element in (self.rollout, self.older, self.newer, self.real, self.transport):
            element.set_visibility(has)
        self.player.set_visibility(has or studio)
        self.player.classes(remove="is-alone" if has else "", add="" if has else "is-alone")
        if not has:
            self.launch = None
            self.data.set_content("")
            self.replay_note.set_text("No real rollout of this task has been measured against the simulator yet. "
                                      "Measure one with: scripts/sim_fidelity.py --blocks <how many> --launch <launch id>")
            return
        options = {report["launch"]: rollout_label(report) for report in self.replays}
        if options != self.rollout.options:
            self.rollout.set_options(options)
        self._choose(self.launch if self.launch in options else self.replays[0]["launch"])

    async def update(self, status: dict) -> None:
        if not local_runtime(self.base, status):
            for element in (self.picker, self.rollout, self.older, self.newer, self.body, self.player):
                element.set_visibility(False)
            self.studio_note.set_text("")
            self.replay_note.set_text("")
            self.note.set_text("The sim agent is available on the local DFC server.")
            return
        runtime = Path(_runtime_dir())
        up = await run.io_bound(_studio_up)
        self.studio.set_visibility(up)
        self.studio_note.set_text("" if up else "The simulated table is not running. Start it with: "
                                  "systemctl --user start dfc-sim-studio")
        selected = self.picker.value
        try:
            snapshot = await run.io_bound(_snapshot, runtime, selected, self.cache)
            if selected != self.picker.value:
                return
            if snapshot["replay_signature"] != self.replay_signature or self.player.visible != bool(
                    snapshot["replays"] or up):
                self.replay_signature = snapshot["replay_signature"]
                self._replay(snapshot, up)
            await self._agent(runtime)
            if snapshot["signature"] == self.signature:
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
