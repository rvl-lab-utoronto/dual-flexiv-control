"""Read-only launch history from the local offline reviewer."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from nicegui import run, ui

from . import stx
from .cap_conversation import EpisodeContext, decision_cost, reasoning_summary, transcript_path
from .cap_cost import CostSummary, estimate_usd
from .cap_library import local_runtime
from .session import _runtime_dir
from .stx import esc


def _read(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 2 << 20:
        return {}
    obj = json.loads(path.read_bytes())
    return obj if isinstance(obj, dict) else {}


def _follow_up(folder):
    """Keep plain-language annotations separate from the archived grades."""
    try:
        data = _read(folder / "recommendations.json")
    except (OSError, ValueError):
        return {}, {}
    if data.get("launch_id") != folder.name:
        return {}, {}

    def sentences(key):
        fields = data.get(key)
        if not isinstance(fields, dict):
            return {}
        return {k: v.strip() for k, v in fields.items() if isinstance(v, str) and v.strip()}

    return sentences("observations"), sentences("recommendations")


def _review_label(status):
    kind = status.get("reviewer")
    who = "Local Codex" if kind == "codex" else "Model" if kind == "api" else "Review"
    return {
        "completed": f"{who} · completed", "local": "Local summary only", "preview": "Preview only",
        "reviewing": f"{who} · reviewing", "waiting": "Waiting for recording",
        "failed": f"{who} · failed", "skipped": "Skipped", "interrupted": f"{who} · interrupted",
    }.get(status.get("status"), "Unavailable")


def _api_cost(requests):
    estimates = [estimate_usd(r.get("model"), r.get("usage")) for r in requests]
    priced = [cost for cost, _ in estimates if cost is not None]
    return CostSummary(sum(priced) if priced else None, any(partial for _, partial in estimates),
                       len(requests), len(priced))


def _events(folder, result):
    """A writer may still be appending the final line when we poll."""
    path = folder / "trace.jsonl"
    if path.is_file() and not path.is_symlink():
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    continue
                try:
                    entry = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(entry, dict) and entry.get("launch_id") == folder.name:
                    yield entry
    else:
        # Older Codex reviews retained evidence references but no CLI commentary.
        for request in result.get("requests", []):
            for summary in request.get("summaries", []):
                yield {"kind": "summary", "text": summary}
            for i, tool in enumerate(request.get("tools", [])):
                reads = request.get("reads", [])
                loc = reads[i] if i < len(reads) else request
                yield {"kind": "tool", "request": {**loc, "tools": [tool]}}


def _step(request):
    tools = request.get("tools")
    if not isinstance(tools, list) or not tools or not isinstance(tools[0], str):
        return ""
    # Do not render arbitrary CLI arguments, code, or tool results.
    keys = ("call_id", "attempt", "camera", "index", "stream", "start", "count", "stride", "offset",
            "name", "simulation", "skill", "revision", "filename", "key", "evidence", "x", "y", "width", "height")
    fields = [f"{key.replace('_', ' ')} {request[key]}" for key in keys
              if isinstance(request.get(key), (str, int))]
    detail = " · ".join(fields)
    failed = ' <span class="cap-badge warning">Failed</span>' if request.get("ok") is False else ""
    if failed and tools[0] == "finish_review" and isinstance(request.get("reason"), str):
        detail = request["reason"]
    return f'<li><code>{esc(tools[0])}</code>{failed} <span>{esc(detail)}</span></li>'


def _timeline(folder, result, active):
    rows, tools = [], []
    count = 0

    def flush(*, latest=False):
        if tools:
            label = "tool call" if len(tools) == 1 else "tool calls"
            expanded = " open" if len(tools) <= 4 or (latest and (active or not count)) else ""
            rows.append(f'<details{expanded}><summary>{len(tools)} {label}</summary>'
                        f'<ol>{"".join(tools)}</ol></details>')
            tools.clear()

    for event in _events(folder, result):
        kind = event.get("kind")
        if kind == "tool" and isinstance(event.get("request"), dict):
            if step := _step(event["request"]):
                tools.append(step)
            continue
        text = event.get("text")
        if kind not in ("summary", "message") or not isinstance(text, str) or not text.strip():
            continue
        count += 1
        flush()
        body = reasoning_summary(text) if kind == "summary" else f'<strong>Codex</strong><p>{esc(text)}</p>'
        rows.append(f'<article>{body}</article>')
    flush(latest=True)
    if not rows and not active:
        return ""
    heading = "Review timeline · Live" if active else "Review timeline"
    hint = ""
    if not count:
        hint = ("Waiting for the reviewer’s first update…" if active else
                "Only tool activity was recorded for this review.")
    return (f'<section class="cap-review-timeline"><h3>{heading}</h3>'
            f'<div class="cap-muted">{hint}</div>{"".join(rows)}</section>')


def _content(folder, status):
    launch = folder.name
    evidence = _read(folder / "evidence.json")
    report = evidence.get("report", {})
    if report.get("launch_id", launch) != launch:
        raise ValueError("Mismatched review")
    summary = _read(folder / "summary.json")
    text = summary.get("summary") if summary.get("launch_id") == launch else None
    complete = status.get("status") == "completed"
    result = _read(folder / "review.json") if complete else {}
    assessment = result.get("review", {})
    episode = evidence.get("telemetry", {}).get("episode_index")
    title = f"Episode {episode}" if type(episode) is int else "Episode review"
    if profile := report.get("profile"):
        title += " · " + str(profile)
    outcome = {"success": "Success", "failure": "Failure", "unscored": "Unscored"}.get(evidence.get("task_outcome"))
    cost = decision_cost(folder.parent.parent / "transcripts" / f"{launch}.sqlite3")
    html = [f'<header><h2>{esc(title)}</h2><span class="cap-badge">{esc(_review_label(status))}</span>']
    if outcome:
        html.append(f'<span class="cap-badge">{outcome}</span>')
    html.append(f'</header><div class="cap-muted">Run <code>{esc(launch)}</code></div>')
    html.append(f'<div class="cap-review-cost">Est. decisions (USD) <b>{esc(cost.label)}</b>')
    if status.get("reviewer") == "codex":
        html.append(' · Codex uses your separate account allowance')
    elif result.get("requests"):
        html.append(f' · Est. review (USD) <b>{esc(_api_cost(result["requests"]).label)}</b>')
    html.append('</div>')
    if status.get("status") in ("failed", "interrupted", "skipped"):
        html.append('<p class="cap-notice">No review updates were published. '
                    'The worker recorded the status in this run’s review folder.</p>')
    grades = result.get("grades")
    instruction = report.get("instruction")
    if instruction and not grades:
        html.append(f'<h3>Task at launch</h3><p>{esc(instruction)}</p>')
    if grades:
        html.append('<h3>Rollout grades</h3>')
        observations, follow_up = _follow_up(folder)
        original = []
        # Keep historical three-axis reviews under their original labels.
        axes = ("precision",) if "precision" in grades else ("correctness", "generality")
        for axis in (*axes, "efficiency", "smoothness"):
            row = grades[axis]
            score = row.get("score")
            mark = "Unknown" if score is None else f"{score}/5"
            if score is not None and row.get("detail"):
                mark += f" · {row['detail']}"
            observation = row["evidence"]
            if axis in observations and not row.get("recommendation"):
                original.append(f'<p><strong>{axis.title()}</strong> · {esc(observation)}</p>')
                observation = observations[axis]
            html.append(f'<article><strong>{axis.title()} · {esc(mark)}</strong>'
                        f'<p>{esc(observation)}</p>')
            if recommendation := row.get("recommendation"):
                html.append(f'<p><strong>Recommendation</strong> · {esc(recommendation)}</p>')
            elif axis in follow_up:
                html.append(f'<p><strong>Recommendation (follow-up)</strong> · {esc(follow_up[axis])}</p>')
            html.append('</article>')
        html.append('<details class="cap-review-details"><summary>Review details</summary>')
        if instruction:
            html.append(f'<h3>Task at launch</h3><p>{esc(instruction)}</p>')
        if original:
            html.append('<h3>Original evidence</h3>')
            html.extend(original)
    if text and not assessment.get("summary"):
        html.append(f'<h3>Recorded facts</h3><p>{esc(text)}</p>')
    if complete:
        notes = assessment.get("notes", [])
        changes = result.get("changes", {})
        if notes:
            html.append(f'<h3>Lessons saved · {len(notes)}</h3>')
        for note in notes:
            refs = " · ".join(note["evidence"])
            html.append(f'<article><strong>{esc(note["key"])}</strong><p>{esc(note["text"])}</p>'
                        f'<div class="cap-muted">{esc(refs)}</div></article>')
        if status.get("reviewer") == "codex":
            if changes:
                html.append(f'<h3>Revisions published · {len(changes)}</h3>')
            for kind, revision in changes.items():
                number = (revision.get("revision") or 0) + 1
                html.append(f'<article><strong>{esc(kind.title())} · {esc(revision["name"])} r{number}</strong>'
                            f'<p>{esc(revision["summary"])}</p></article>')
            tools = [tool for request in result.get("requests", []) for tool in request.get("tools", [])]
            counts = [(tools.count("frame") + tools.count("read_image"), "image"),
                      (tools.count("read_stream"), "stream read"), (tools.count("replay"), "replay"),
                      (tools.count("run_experiment"), "experiment")]
            stats = " · ".join(f"{n} {label}{'' if n == 1 else 's'}" for n, label in counts)
            html.append(f'<div class="cap-muted">{stats}</div>')
    html.append(_timeline(folder, result, status.get("status") == "reviewing"))
    if grades:
        html.append('</details>')
    return "".join(html)


def _history(root, selected):
    choices = {"latest": "Latest review"}
    folder = root / "agent" / "reflections"
    if not folder.is_dir() or folder.resolve() != folder:
        return choices, ""
    rows = {}
    for job in sorted((p for p in folder.iterdir() if re.fullmatch("[0-9a-f]{32}", p.name) and not p.is_symlink()),
                      key=lambda p: p.stat().st_mtime_ns, reverse=True)[:100]:
        try:
            status = _read(job / "status.json")
            if status.get("launch_id") != job.name:
                continue
            date = datetime.fromtimestamp(status["updated_at"]).strftime("%b %d · %H:%M")
            choices[job.name] = f"{date} · {job.name[:8]} · {_review_label(status)}"
            rows[job.name] = status
        except (ValueError, OSError, KeyError, TypeError, OverflowError):
            continue
    if not rows:
        return choices, ""
    key = selected if selected in rows else next(iter(rows))
    try:
        return choices, _content(folder / key, rows[key])
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError):
        return choices, "Review details unavailable."


class ReviewsView:
    def __init__(self, base):
        self.base = base
        with stx.el("div", "cap-review-picker") as self.actions:
            self.picker = ui.select({"latest": "Latest review"}, value="latest", label="Episode reviews")
            self.picker.props('outlined dense popup-content-class=cap-request-menu aria-label="Episode reviews"')
            self.initial = EpisodeContext()
            self.picker.on_value_change(lambda: self.initial.point_at(None))
        self.panel = stx.raw("", "cap-review-content", tabindex="0")

    async def update(self, status):
        if not local_runtime(self.base, status):
            self.picker.set_visibility(False)
            self.initial.point_at(None)
            self.panel.set_content("Episode reviews are available on the local DFC server.")
            return
        selected = self.picker.value
        try:
            choices, html = await run.io_bound(_history, Path(_runtime_dir()), selected)
        except OSError:
            self.initial.point_at(None)
            self.panel.set_content("Cannot read the review history. Retrying…")
            return
        if selected != self.picker.value:
            return
        if choices != self.picker.options:
            self.picker.set_options(choices, value=selected if selected in choices else "latest")
        self.picker.set_visibility(len(choices) > 1)
        # _history orders the recorded launch IDs newest first after the "latest" option.
        launch = selected if selected in choices and selected != "latest" else next(
            (key for key in choices if key != "latest"), None)
        self.initial.point_at(transcript_path(self.base, launch))
        self.panel.set_content(html or "No episode reviews yet.")
