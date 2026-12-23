"""How closely the simulated table follows the real rig: the fidelity measurements of real rollouts.

Read-only. It shows what ``scripts/sim_fidelity.py`` wrote under the runtime folder
(``real2sim/fidelity_reports.py`` knows where): what a task's measured rollouts add up to, each
rollout, and within one rollout each span (a grasp, or the move between two) with the real and
the simulated numbers side by side and the table from above as the span began and ended.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from . import stx
from .cap_library import local_runtime
from .session import _runtime_dir
from .stx import esc

PICTURES = "/_dfc/fidelity"
_HOLDS = {"nothing": "nothing", "thickness": "a block by its thickness", "width": "a block by its width"}


def serve_pictures(app) -> None:
    """Serve a measured launch's pictures to the page. Only names a measurement writes are answered."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    from dual_flexiv_control.real2sim import fidelity_reports

    @app.get(PICTURES + "/{launch}/{name:path}")
    def picture(launch: str, name: str):
        path = fidelity_reports.picture(Path(_runtime_dir()), launch, name)
        if path is None:
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


def _when(t) -> str:
    try:
        return datetime.fromtimestamp(t).strftime("%b %d · %H:%M")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _n(value, unit: str = "", digits: int | None = None) -> str:
    """A number as text, or a dash where there is none."""
    if value is None:
        return "–"
    text = f"{value:.{digits}f}" if digits is not None else f"{value:g}"
    return f"{text} {unit}".strip()


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "–"


def _task(report: dict) -> str:
    return report.get("profile") or (report.get("task") or {}).get("collection_repo_id") or "unknown task"


def _snapshot(runtime: Path, task: str | None, cache: dict) -> dict:
    """Every measured rollout of one task, newest rollout first. ``cache`` keeps reports already read."""
    from dual_flexiv_control.real2sim import fidelity_reports

    listing = fidelity_reports.index(runtime)
    for key in set(cache) - set(listing):
        del cache[key]
    for key in listing:
        if key not in cache:
            cache[key] = fidelity_reports.read(runtime, key[0])
    reports = [cache[key] for key in listing if cache[key] is not None]
    tasks = sorted({_task(report) for report in reports})
    if task not in tasks:
        newest = max(reports, key=lambda report: report["measured_at"], default=None)
        task = _task(newest) if newest else None
    chosen = sorted((report for report in reports if _task(report) == task),
                    key=lambda report: report["recording"].get("started") or report["measured_at"], reverse=True)
    key = [task, tasks, [entry for entry in listing if cache[entry] is not None and _task(cache[entry]) == task]]
    return {"task": task, "tasks": tasks, "reports": chosen,
            "totals": fidelity_reports.totals(chosen) if chosen else None,
            "signature": hashlib.sha256(json.dumps(key).encode()).hexdigest()}


def _versus(rows: list) -> str:
    """A table of real against simulated: rows of (what, real, simulated, unit, digits)."""
    body = ""
    for what, real, sim, unit, digits in rows:
        apart = None if real is None or sim is None else sim - real
        body += (f"<tr><th scope='row'>{esc(what)}</th><td>{esc(_n(real, unit, digits))}</td>"
                 f"<td>{esc(_n(sim, unit, digits))}</td>"
                 f"<td>{'–' if apart is None else esc(f'{apart:+.{digits}f} {unit}')}</td></tr>")
    return ("<div class='cap-fid-scroll'><table class='cap-fid-table'><thead><tr><th scope='col'></th>"
            "<th scope='col'>Real</th><th scope='col'>Simulated</th><th scope='col'>Simulated − real</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>")


def _arm_and_jaw(arm: dict, jaw: dict) -> list:
    rows = [(f"{side.capitalize()} arm runs behind its targets by", values["behind_targets_ms"]["real"],
             values["behind_targets_ms"]["sim"], "ms", 0) for side, values in arm.items()]
    return rows + [
        ("Jaw closes on a block in", jaw["close_s"]["real"], jaw["close_s"]["sim"], "s", 2),
        ("Jaw opens again in", jaw["open_s"]["real"], jaw["open_s"]["sim"], "s", 2),
        ("Jaw stops on a block at", jaw["width_mm"]["real"], jaw["width_mm"]["sim"], "mm", 1),
        ("Jaw holds a block with", jaw["force_n"]["real"], jaw["force_n"]["sim"], "N", 1)]


def overview_html(task: str, reports: list, totals: dict) -> str:
    """What a task's measured rollouts add up to."""
    grasps, kept = totals["grasps"], totals["grasps_that_held"]
    blocks, rest = totals["start_blocks"], totals["starts_at_rest"]
    tiles = [
        (f"{kept['same']} of {kept['of']}", _share(kept["same"], kept["of"]),
         "grasps of a block end the same in the simulator",
         f"All grasps, empty ones too: {grasps['same']} of {grasps['of']}."),
        (f"{blocks['placed']} of {blocks['of']}", _share(blocks["placed"], blocks["of"]),
         "blocks placed from the start picture", "The rest wait until a later look shows them."),
        (f"{rest['rested']} of {rest['of']}", _share(rest["rested"], rest["of"]),
         "simulated starts stay at rest", "The others had blocks move before any arm did."),
        (_n(totals["table_apart_after_a_span"], "blocks", 2), "of the table",
         "differs after a span", "The middle rollout's middle span, simulated blocks put right before it."),
    ]
    newest = max(report["measured_at"] for report in reports)
    html = (f"<h3>{esc(task)}</h3><p>{totals['rollouts']} real rollouts measured, "
            f"{totals['seconds'] / 60:.0f} minutes of them · last measured {esc(_when(newest))}</p>"
            "<div class='cap-fid-tiles'>" + "".join(
                f"<div><strong>{esc(value)}</strong><span>{esc(share)}</span><p>{esc(label)}</p><small>{esc(note)}</small></div>"
                for value, share, label, note in tiles) + "</div>")
    html += ("<h3>Real against simulated</h3><p>Under the same recorded commands. Each number is the middle "
             "one of the rollouts' own.</p>" + _versus(_arm_and_jaw(totals["arm"], totals["jaw"])))
    return html


def rollout_cells(report: dict) -> list:
    """One rollout's cells in the list, after its launch id."""
    summary, start = report["summary"], report["start"]
    kept = [row for row in report["spans"] if row["kind"] == "grasp" and row["jaw"]["real"]["gripped"] != "nothing"]
    rest = summary.get("start_at_rest")
    return [
        _when(report["recording"].get("started")),
        f"{report['recording']['seconds'] / 60:.1f} min",
        f"{start['blocks']} of {start['of']}",
        "–" if rest is None else "yes" if not rest["blocks_moved"] else
        f"{rest['blocks_moved']} moved, {rest['furthest_mm']:.0f} mm",
        f"{sum(bool(row['same_outcome']) for row in kept)} of {len(kept)}",
        f"{summary['grasps_same_outcome']} of {summary['grasps']}",
        _n(summary["table_apart_blocks"]["after_a_span"], digits=2),
        f"{summary['blocks_drifted']['blocks']}",
    ]


ROLLOUT_COLUMNS = ["Rollout", "Recorded", "Length", "Start blocks placed", "Start at rest", "Block grasps the same",
                   "All grasps the same", "Table apart after a span", "Blocks put right"]


def span_label(row: dict) -> str:
    """One span in a few words, as its tooltip and accessible name."""
    text = f"Span {row['index']}, {row['kind']}"
    if row["kind"] == "grasp":
        text += f" with the {row['side']} hand, " + ("same outcome" if row["same_outcome"] else "outcome differs")
    return text + f", {row['t0']:.0f} to {row['t1']:.0f} s"


def span_class(row: dict) -> str:
    if row["kind"] != "grasp":
        return "is-move"
    return "is-same" if row["same_outcome"] else "is-differs"


def span_html(row: dict) -> str:
    """One span's numbers, real beside simulated."""
    html = f"<h4>Span {row['index']} · {esc(row['kind'])}"
    if row["kind"] == "grasp":
        html += f", {esc(row['side'])} hand"
    html += f" · {row['t0']:.1f} to {row['t1']:.1f} s</h4>"
    rows = []
    if row["kind"] == "grasp":
        real, sim = row["jaw"]["real"], row["jaw"]["sim"]
        verdict = "The same outcome" if row["same_outcome"] else "The outcome differs"
        html += (f"<p class='cap-fid-verdict {span_class(row)}'><b>{verdict}.</b> When the jaw stopped it had "
                 f"{esc(_HOLDS.get(real['gripped'], real['gripped']))} between its pads in the recording and "
                 f"{esc(_HOLDS.get(sim['gripped'], sim['gripped']))} in the simulator; just before it opened, "
                 f"{esc(_HOLDS.get(real['kept'], real['kept']))} and {esc(_HOLDS.get(sim['kept'], sim['kept']))}."
                 + (" The recording ends before the jaw opens again." if row.get("open_ended") else "") + "</p>")
        rows += [("Jaw stops at", real["width_mm"], sim["width_mm"], "mm", 1),
                 ("Jaw closes in", real["close_s"], sim["close_s"], "s", 2),
                 ("Jaw opens in", real["open_s"], sim["open_s"], "s", 2),
                 ("Jaw holds with", real["force_n"], sim["force_n"], "N", 1)]
    for side, arm in row["arm"].items():
        rows.append((f"{side.capitalize()} arm behind its targets", arm["behind_targets_ms"]["real"],
                     arm["behind_targets_ms"]["sim"], "ms", 0))
    html += _versus(rows)
    apart = "; ".join(f"{side} {_n(arm['tool_apart_mm']['rms'], 'mm', 1)} (at worst {_n(arm['tool_apart_mm']['max'], 'mm', 1)})"
                      for side, arm in row["arm"].items())
    table, drift = row["table"], row["table"]["drifted"]
    html += (f"<p>Tool points apart: {esc(apart)}.</p><p>Table apart: {_n(table['apart_before_blocks'], digits=2)} "
             f"blocks as the span began, {_n(table['apart_after_blocks'], digits=2)} as it ended. ")
    if drift is None:
        html += "No look during this span put blocks right.</p>"
    else:
        html += (f"{drift['blocks']} simulated block{'' if drift['blocks'] == 1 else 's'} had to be put right"
                 + (f", the furthest {drift['furthest_mm']:.0f} mm off" if drift["blocks"] else "")
                 + (f"; {drift['under_arm']} could not be judged under an arm" if drift["under_arm"] else "") + ".</p>")
    return html


def _image(report: dict, name: str, alt: str) -> str:
    url = f'{PICTURES}/{esc(report["launch"])}/{esc(name)}?v={int(report["measured_at"])}'
    return (f'<a href="{url}" target="_blank" rel="noopener" title="Open the picture at full size">'
            f'<img loading="lazy" alt="{esc(alt)}" src="{url}"></a>')


def start_html(report: dict) -> str:
    """How one rollout's simulated table was started."""
    start, summary = report["start"], report["summary"]
    rest = summary.get("start_at_rest")
    html = (f"<p><b>{start['blocks']} of {start['of']}</b> blocks placed from the last picture before an arm moved; "
            f"they account for {100 * start['wood_accounted_for']:.0f}% of the wood in it.")
    if start["blocks"] < start["of"]:
        html += f" The other {start['of'] - start['blocks']} wait off to the side until a later look shows them."
    html += "</p>"
    if rest is not None:
        html += ("<p>The simulated start stayed at rest until an arm moved.</p>" if not rest["blocks_moved"] else
                 f"<p>The simulated start did not rest: in the {rest['after_s']:.0f} s before an arm moved, "
                 f"{rest['blocks_moved']} blocks moved on their own, the furthest {rest['furthest_mm']:.0f} mm.</p>")
    if report.get("blocks_put_right") and not report["blocks_put_right"].startswith("at every look"):
        html += f"<p>Simulated blocks put right: {esc(report['blocks_put_right'])}.</p>"
    replaced = (report.get("sim") or {}).get("physics_replaced")
    if replaced:
        html += ("<p>Measured against a simulator changed on purpose: "
                 + esc(", ".join(f"{name} = {value}" for name, value in replaced.items())) + ".</p>")
    return html


class FidelityView:
    def __init__(self, base: str) -> None:
        self.base = base
        self.signature = None
        self.cache: dict = {}
        self.reports: list = []
        self.launch: str | None = None
        self.span: int | None = None
        with stx.el("div", "cap-review-picker") as self.actions:
            self.picker = ui.select({}, label="Task").props('outlined dense aria-label="Task"')
            self.picker.on_value_change(self._forget)
        self.note = ui.label().classes("cap-sim-note")
        self.body = stx.el("div", "cap-fid-body")
        with self.body:
            self.overview = stx.raw("", "cap-review-content cap-fid-wide")
            self.rollouts = stx.el("div", "cap-fid-rollouts")
            self.detail = stx.el("div", "cap-fid-detail")
        self.body.set_visibility(False)

    def _forget(self) -> None:
        self.signature = None

    async def update(self, status: dict) -> None:
        if not local_runtime(self.base, status):
            self.picker.set_visibility(False)
            self.body.set_visibility(False)
            self.note.set_text("Fidelity measurements are shown on the local DFC server.")
            return
        selected = self.picker.value
        try:
            snapshot = await run.io_bound(_snapshot, Path(_runtime_dir()), selected, self.cache)
        except (OSError, ValueError, KeyError, TypeError):
            self.note.set_text("Cannot read the fidelity measurements. Retrying…")
            return
        if snapshot["signature"] == self.signature or selected != self.picker.value:
            return
        if snapshot["tasks"] != list(self.picker.options):
            self.picker.set_options(snapshot["tasks"], value=snapshot["task"])
        self.picker.set_visibility(len(snapshot["tasks"]) > 1)
        self.signature = snapshot["signature"]
        self.reports = snapshot["reports"]
        if not self.reports:
            self.body.set_visibility(False)
            self.note.set_text("No real rollout has been measured against the simulator yet. "
                               "Measure one with: scripts/sim_fidelity.py --blocks <how many> --launch <launch id>")
            return
        self.note.set_text("")
        self.body.set_visibility(True)
        self.overview.set_content(overview_html(snapshot["task"], self.reports, snapshot["totals"]))
        if self.launch not in {report["launch"] for report in self.reports}:
            self.launch, self.span = self.reports[0]["launch"], None
        self._list()
        self._detail()

    def _choose(self, launch: str) -> None:
        if launch != self.launch:
            self.launch, self.span = launch, None
            self._list()
            self._detail()

    def _list(self) -> None:
        self.rollouts.clear()
        with self.rollouts:
            stx.raw("<h3>Rollouts</h3><p>Choose one to see it span by span.</p>", "cap-review-content")
            with stx.el("div", "cap-fid-scroll"), stx.el("table", "cap-fid-table"):
                with stx.el("thead"), stx.el("tr"):
                    for name in ROLLOUT_COLUMNS:
                        stx.raw(esc(name), tag="th", scope="col")
                with stx.el("tbody"):
                    for report in self.reports:
                        chosen = report["launch"] == self.launch
                        with stx.el("tr", "is-chosen" if chosen else ""):
                            with stx.el("th", scope="row"):
                                ui.button(report["launch"][:8],
                                          on_click=lambda _, launch=report["launch"]: self._choose(launch)).props(
                                    f'flat dense no-caps aria-pressed={"true" if chosen else "false"} '
                                    f'aria-label="Show rollout {report["launch"][:8]}"')
                            for cell in rollout_cells(report):
                                stx.raw(esc(cell), tag="td")

    def _pick(self, index: int) -> None:
        self.span = index
        self._detail()

    def _detail(self) -> None:
        from dual_flexiv_control.real2sim import fidelity_reports

        report = next(report for report in self.reports if report["launch"] == self.launch)
        spans = report["spans"]
        if self.span is None or self.span >= len(spans):
            # Open on what most needs looking at: the first grasp that came out differently.
            self.span = next((row["index"] for row in spans if row["kind"] == "grasp" and not row["same_outcome"]),
                             next((row["index"] for row in spans if row["kind"] == "grasp"), 0))
        self.detail.clear()
        with self.detail:
            stx.raw(f"<h3>Rollout {esc(report['launch'][:8])}</h3><p>Recorded "
                    f"{esc(_when(report['recording'].get('started')))} · {report['recording']['seconds'] / 60:.1f} min · "
                    f"measured {esc(_when(report['measured_at']))}</p>", "cap-review-content")
            with stx.el("div", "cap-fid-start"):
                stx.raw(start_html(report) + _versus(_arm_and_jaw(
                    report["summary"]["arm"], report["summary"]["jaw"])), "cap-review-content")
                if fidelity_reports.picture(Path(_runtime_dir()), report["launch"], "start.png"):
                    stx.raw("<figure>" + _image(report, "start.png", "The start picture with the blocks placed drawn on it")
                            + "<figcaption>The start picture. Outlines: blocks placed. Red: wood no block accounts for."
                            "</figcaption></figure>")
            if not spans:
                stx.raw("<p>No arm or jaw moved in this recording.</p>", "cap-review-content")
                return
            stx.raw("<h3>Span by span</h3><p>A grasp runs from the command that closes a jaw until it is open again; "
                    "a move is what lies between two grasps. Width is time.</p>"
                    "<p class='cap-fid-key'><span class='is-same'></span>grasp, same outcome "
                    "<span class='is-differs'></span>grasp, outcome differs <span class='is-move'></span>move</p>",
                    "cap-review-content cap-fid-wide")
            with stx.el("div", "cap-fid-strip", role="group", aria_label="Spans of this rollout"):
                for row in spans:
                    chosen = row["index"] == self.span
                    stx.el("button", span_class(row) + (" is-chosen" if chosen else ""), type="button",
                           title=span_label(row), aria_label=span_label(row),
                           aria_pressed="true" if chosen else "false").style(
                        f"flex-grow: {max(row['t1'] - row['t0'], .01):.2f}").on(
                        "click", lambda _, index=row["index"]: self._pick(index))
            with stx.el("div", "cap-fid-step"):
                ui.button("Previous", icon="chevron_left", on_click=lambda: self._pick(self.span - 1)).props(
                    "flat dense no-caps" + (" disable" if self.span == 0 else ""))
                ui.button("Next", icon="chevron_right", on_click=lambda: self._pick(self.span + 1)).props(
                    "flat dense no-caps" + (" disable" if self.span == len(spans) - 1 else ""))
                differing = [row["index"] for row in spans if row["kind"] == "grasp" and not row["same_outcome"]]
                later = next((index for index in differing if index > self.span), None)
                if differing:
                    ui.button("Next grasp that differs", on_click=lambda: self._pick(later)).props(
                        "flat dense no-caps" + (" disable" if later is None else ""))
            row = spans[self.span]
            stx.raw(span_html(row), "cap-review-content cap-fid-wide")
            names = fidelity_reports.span_pictures(Path(_runtime_dir()), report, row)
            if names:
                stx.raw(
                    "<div class='cap-fid-looks'>" + "".join(
                        f"<figure>{_image(report, names[key], alt)}<figcaption>{caption}</figcaption></figure>"
                        for key, alt, caption in (
                            ("before", "The table from above as the span began",
                             "As the span began, simulated blocks put right."),
                            ("after", "The table from above as the span ended",
                             "As the span ended, simulated blocks as the simulation left them."))
                        if key in names)
                    + "</div><p class='cap-sim-note'>Each picture is the table from above, three times: the recording, "
                      "the simulator (its arms tinted), and both with red where they differ by more than half a "
                      "block's thickness.</p>")
