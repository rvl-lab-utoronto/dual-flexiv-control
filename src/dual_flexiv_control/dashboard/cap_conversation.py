"""Inspect a local decision transcript and steer its live conversation."""

from __future__ import annotations

from contextlib import closing, contextmanager
from datetime import datetime
from functools import lru_cache, partial
import json
from pathlib import Path
import re
import sqlite3
from typing import NamedTuple
from urllib.parse import urlsplit

from nicegui import run, ui

from . import stx
from .cap_cost import CostSummary, estimate_usd
from .cap_steering import SteeringBox, conversation_model
from .session import _runtime_dir
from .stx import esc


class _Request(NamedTuple):
    session: str
    decision: str
    stamp: str
    label: str
    cost: CostSummary


def transcript_path(base, launch):
    if urlsplit(base).hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None
    if not isinstance(launch, str) or not re.fullmatch("[a-f0-9]{32}", launch):
        return None
    return Path(_runtime_dir()) / "agent" / "transcripts" / f"{launch}.sqlite3"


@contextmanager
def _database(path):
    # A terminated writer can leave a hot journal. SQLite must roll back that
    # transaction before even a SELECT works. Keep viewer statements read-only.
    mode = "rw" if path.with_name(path.name + "-journal").is_file() else "ro"
    with closing(sqlite3.connect(path.as_uri() + "?mode=" + mode, uri=True, timeout=0.2)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


@lru_cache(maxsize=8)
def _prices(path):
    # A launch has one append-only transcript. Keep only numeric estimates for
    # finalized responses, never a request, camera frame, or database handle.
    return {}


def _price(db, prices, key, started, responded):
    if not responded:
        return CostSummary(calls=1)
    ref = key, started
    if ref not in prices:
        request, response = db.execute(
            "SELECT request, response FROM calls WHERE id=?", (key,)).fetchone()
        try:
            usd, partial = estimate_usd(json.loads(request)["model"], json.loads(response)["usage"])
        except (ValueError, TypeError, KeyError):
            usd, partial = None, True
        prices[ref] = CostSummary(usd, partial, 1, int(usd is not None))
    return prices[ref]


def _total(costs):
    calls = priced = 0
    usd = 0.0
    partial = False
    for cost in costs:
        calls += 1
        priced += cost.priced
        usd += cost.usd or 0
        partial |= cost.partial
    return CostSummary(usd if priced else None, partial or not priced, calls, priced)


@lru_cache(maxsize=8)
def _run_cost(path, modified_ns, size):
    with _database(path) as db:
        prices = _prices(path)
        rows = db.execute("SELECT id, started, response IS NOT NULL FROM calls ORDER BY id")
        return _total(_price(db, prices, *row) for row in rows)


def decision_cost(path: Path | None) -> CostSummary:
    """Estimate the whole local rollout across attachments, without resolving messages."""
    try:
        if path and path.is_file() and not path.is_symlink():
            stat = path.stat()
            return _run_cost(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, sqlite3.Error):
        pass
    return CostSummary()


def _request(db, raw):
    request = json.loads(raw)
    request["messages"] = [json.loads(db.execute(
        "SELECT body FROM messages WHERE digest=?", (ref,)).fetchone()[0])
        for ref in request["messages"]]
    return request


def _read(path, selected, previous):
    """Read one consistent snapshot. Don't fetch the repeated history on every poll."""
    if not path or not path.is_file() or path.is_symlink():
        return {}, None, None
    with _database(path) as db:
        rows = db.execute("""SELECT id, session, decision, started, label, failure,
                             response IS NOT NULL, result IS NOT NULL FROM calls ORDER BY id""").fetchall()
        if not rows:
            return {}, None, None
        sessions, decisions, options = {}, {}, {}
        prices = _prices(path)
        for key, session, decision, started, label, failure, responded, _ in rows:
            sid = sessions.setdefault(session, len(sessions) + 1)
            did = decisions.setdefault(decision, len(decisions) + 1)
            stamp = datetime.fromtimestamp(started).strftime("%H:%M:%S")
            options[key] = _Request(f"Session {sid}", f"Decision {did}", stamp, failure or label or "Waiting",
                                    _price(db, prices, key, started, responded))
        key = selected if selected in options else rows[-1][0]
        revision = (path, next(row for row in rows if row[0] == key))
        if revision == previous:
            return options, revision, None
        raw, response, result, failure = db.execute(
            "SELECT request, response, result, failure FROM calls WHERE id=?", (key,)).fetchone()
        return options, revision, dict(request=_request(db, raw), response=response and json.loads(response),
                                      result=result and json.loads(result), failure=failure)


def _json(value):
    return "<pre>" + esc(json.dumps(value, ensure_ascii=False, indent=2)) + "</pre>"


def _text(text):
    # Make nested source and multiline tool outputs readable. JSON mode retains the wire strings.
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return f'<div class="cap-prose">{esc(text)}</div>'
    if isinstance(value, dict) and any(isinstance(v, str) and "\n" in v for v in value.values()):
        return "".join(f'<div class="cap-kicker">{esc(k)}</div>' +
                       (f"<pre>{esc(v)}</pre>" if isinstance(v, str) else _json(v))
                       for k, v in value.items())
    return _json(value)


def _blocks(blocks):
    parts = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            parts.append(_text(block["text"]))
        elif kind == "tool_use":
            parts.append(f'<h3>Tool call · {esc(block["name"])}</h3>'
                         f'<div class="cap-muted">{esc(block["id"])}</div>'
                         + _text(json.dumps(block["input"])))
        elif kind == "tool_result":
            status = "Tool error" if block.get("is_error") else "Tool result"
            parts.append(f'<h3>{status} · {esc(block["tool_use_id"])}</h3>')
            content = block["content"]
            parts.append(_blocks(content) if isinstance(content, list) else _text(content))
        elif kind == "image" and (source := block.get("source") or {}).get("media_type") == "image/jpeg" \
                and re.fullmatch(r"[a-zA-Z0-9+/]+=*", source.get("data", "")):
            parts.append(f'<img alt="Image sent to agent" src="data:image/jpeg;base64,{source["data"]}">')
        elif kind in ("thinking", "redacted_thinking"):
            parts.append('<details><summary>Additional response block</summary>'
                         + _json(block) + '</details>')
        else:
            parts.append(_json(block))
    return "".join(parts)


def _disclosure(label, content, *, expanded=False):
    return f'<details{" open" if expanded else ""}><summary>{esc(label)}</summary>{content}</details>'


def _context_text(text):
    """Keep multiline instructions and the review readable inside the initial JSON envelope."""
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict) or "task" not in data:
        return f'<div class="cap-prose">{esc(text)}</div>'

    def value_html(value):
        return f'<div class="cap-prose">{esc(value)}</div>' if isinstance(value, str) else _json(value)

    fields = []
    for key, value in data.items():
        if key == "memory_index" and isinstance(value, list):
            fields.append(_disclosure(f"Memory index · {len(value)}", _json(value), expanded=True))
        elif key == "memories" and isinstance(value, list) and value:
            notes = []
            for note in value:
                if isinstance(note, dict) and ("key" in note or "launch_id" in note) and "text" in note:
                    metadata = {k: v for k, v in note.items() if k not in ("key", "text")}
                    label = note.get("key") or f"Earlier review · {str(note['launch_id'])[:8]}"
                    notes.append(_disclosure(str(label), value_html(note["text"])
                                             + (_json(metadata) if metadata else ""),
                                             expanded=label == "system.last_review"))
                else:
                    notes.append(_json(note))
            fields.append(_disclosure(f"Memories · {len(notes)}", "".join(notes), expanded=True))
        else:
            fields.append(_disclosure(key, value_html(value), expanded=key in ("task", "task_arguments")))
    return "".join(fields) + _disclosure("Original input text", value_html(text))


def _episode_context(path):
    """Resolve only the launch's first recorded input, even after a reconnect or history trim."""
    if path.is_symlink() or not path.is_file():
        return ""
    with _database(path) as db:
        row = db.execute("SELECT id, started, request FROM calls ORDER BY id LIMIT 1").fetchone()
        if not row:
            return ""
        key, started, raw = row
        request = _request(db, raw)
    stamp = datetime.fromtimestamp(started).strftime("%b %d, %Y · %H:%M:%S")
    parts = [f'<div class="cap-muted">Run {esc(path.stem)} · First recorded request #{key} · {stamp}'
             f' · {esc(request.get("model", ""))}</div>']
    if "system" in request:
        system = request["system"]
        parts.append('<h3>System prompt</h3>')
        parts.append(f'<div class="cap-prose">{esc(system)}</div>' if isinstance(system, str) else _blocks(system))
    for message in request["messages"]:
        parts.append(f'<h3>Initial message · {esc(message["role"])}</h3>')
        content = message["content"]
        if isinstance(content, str):
            parts.append(_context_text(content))
            continue
        for block in content:
            if block.get("type") == "text":
                parts.append(_context_text(block["text"]))
            else:
                parts.append(_blocks([block]))
    tools = request.get("tools", [])
    if tools:
        parts.append(f'<h3>Tool definitions · {len(tools)}</h3>')
        parts.extend(_disclosure(tool["name"], _json(tool)) for tool in tools)
    settings = {k: v for k, v in request.items() if k not in ("system", "messages", "tools")}
    parts.append(_disclosure("Recorded request settings", _json(settings)))
    return "".join(parts)


class EpisodeContext:
    """Load a local snapshot only when opened. Keep it independent of live polling."""

    def __init__(self):
        self.path = None
        self.button = ui.button("Episode context", icon="article", on_click=self.show).props(
            'outline dense no-caps aria-haspopup="dialog"').classes("cap-context-button")
        self.button.set_visibility(False)
        self.dialog = ui.dialog().props('aria-label="Episode context"')
        with self.dialog, ui.card().classes("cap cap-context-dialog"):
            with stx.el("header", "cap-reason-heading"):
                stx.raw("Episode context", tag="h2")
                ui.button("Close", on_click=self.dialog.close).props("flat dense no-caps")
            self.body = stx.raw("", "cap-transcript-body cap-transcript-details", tabindex="0")
        self.dialog.on("hide", lambda: self.body.set_content(""))

    def point_at(self, path):
        self.path = path
        self.button.set_visibility(path is not None)

    async def show(self):
        path = self.path
        if not path:
            return
        try:
            html = await run.io_bound(_episode_context, path)
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            html = "Could not read the first request for this episode."
        if path == self.path:
            self.body.set_content(html or "No initial request was recorded for this episode.")
            self.dialog.open()


def _icon(name):
    return f'<span class="material-icons" aria-hidden="true">{name}</span>'


def reasoning_summary(text):
    """One public summary, with a focused view shared by both timelines."""
    return (
        '<div class="cap-reason"><div class="cap-reason-heading">'
        f'<strong>{_icon("auto_awesome")}Reasoning summary</strong>'
        '<button type="button" class="cap-reason-open" aria-haspopup="dialog" '
        'title="View the full summary and related tool activity">'
        f'{_icon("open_in_full")}View full summary</button></div>'
        f'<div class="cap-reason-text">{esc(text.rstrip())}</div></div>'
    )


def _plan_card(plan):
    fields = (("priority", "Priority"), ("strategy", "Strategy"), ("variation", "Different starting configuration"),
              ("verification", "How to verify"))
    sections = "".join(f'<dt>{label}</dt><dd>{esc(plan[key])}</dd>' for key, label in fields if key in plan)
    return (f'<section class="cap-episode-plan"><strong>{_icon("route")}Episode plan</strong>'
            f'<dl>{sections}</dl></section>')


def _action(block, result):
    """One compact action row. Keep code, tool IDs and payloads behind the disclosure."""
    name = block["name"]
    args = block.get("input") or {}
    target = args.get("choice") or args.get("name") or args.get("skill") or args.get("topic") or args.get("keys")
    if isinstance(target, list):
        target = " → ".join(map(str, target))
    label = str(name)
    if target:
        label += " · " + str(target)[:120]
    elif name == "inspect" and "code" in args:
        label += " · Python"
    elif name == "simulate":
        label += " · Draft" if "source" in args else " · Scene preview"
    error = result and result.get("is_error")
    if error:
        label += " · Error"
    icon = {"inspect": "terminal", "docs": "menu_book", "design": "code",
            "check": "fact_check", "simulate": "view_in_ar", "choose": "alt_route"}.get(name, "build")
    status = _icon("error_outline" if error else "check_circle_outline") if result else ""
    # The model's operator update is displayed next to the action. It is stripped
    # before tool dispatch, so keep it out of the displayed command arguments too.
    inputs = {k: v for k, v in args.items() if k != "decision_note"}
    payload = _blocks([{**block, "input": inputs}]) + (_blocks([result]) if result else "")
    return (
        f'<details class="cap-action{" is-error" if error else ""}">'
        f'<summary>{_icon(icon)}<span>{esc(label)}</span>{status}</summary>'
        f'<div class="cap-payload">{payload}</div></details>'
    )


def _usage(usage):
    """Anthropic counts cached input separately. OpenAI includes it in input_tokens."""
    if not isinstance(usage, dict):
        return ""
    counts = {key: value for key, value in usage.items() if type(value) is int and value >= 0}
    if "input_tokens" not in counts:
        return ""
    total = (counts["input_tokens"] + counts.get("cache_read_input_tokens", 0)
             + counts.get("cache_creation_input_tokens", 0))
    details = usage.get("input_tokens_details")
    if isinstance(details, dict):
        for field, key in (("cached_tokens", "cache_read_input_tokens"),
                           ("cache_write_tokens", "cache_creation_input_tokens")):
            value = details.get(field)
            if type(value) is int and 0 <= value <= total:
                counts.setdefault(key, value)
    items = [f'<span title="Includes cache reads and writes">Input tokens <b>{total:,}</b></span>']
    for key, label in (("cache_read_input_tokens", "Cache read"),
                       ("cache_creation_input_tokens", "Cache written"),
                       ("output_tokens", "Output tokens")):
        if key in counts:
            items.append(f'<span>{label} <b>{counts[key]:,}</b></span>')
    output = usage.get("output_tokens_details")
    reasoning = output.get("reasoning_tokens") if isinstance(output, dict) else None
    if type(reasoning) is int and 0 <= reasoning <= counts.get("output_tokens", -1):
        items.append(f'<span title="Included in output tokens">Reasoning tokens <b>{reasoning:,}</b></span>')
    return '<div class="cap-usage">' + "".join(items) + '</div>'


def _operator_turns(turn):
    # Only the direct user text envelope can represent operator input. In
    # particular, never promote matching text from a tool result or checkpoint.
    for block in turn.get("content", []):
        text = block.get("text")
        if block.get("type") != "text" or not isinstance(text, str) or "operator_steering" not in text:
            continue
        try:
            data = json.loads(text)
        except ValueError:
            continue
        if not isinstance(data, dict) or data.keys() != {"operator_steering"}:
            continue
        items = data["operator_steering"]
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("message"), str):
                    yield ('<article class="cap-turn cap-operator"><div class="cap-prose">'
                           f'<strong>{_icon("person")}You</strong>{esc(item["message"])}</div></article>')


def _trace(call):
    messages = call["request"]["messages"]
    model = conversation_model(call["request"].get("model")) or "Agent"
    response = call["response"] or {}
    # A tool result belongs to the preceding response, even though the API
    # transports it in the next user message alongside a new checkpoint.
    results = {b["tool_use_id"]: b for m in messages for b in m["content"]
               if b["type"] == "tool_result"}
    if result := call["result"]:
        results[result["tool_use_id"]] = result
    rendered = []
    has_action = has_explanation = False
    for turn in [*messages, response]:
        if turn is not response and turn["role"] != "assistant":
            if turn["role"] == "user":
                rendered.extend(_operator_turns(turn))
            continue
        parts = []
        limit = turn.get("stop_reason") in ("max_tokens", "model_context_window_exceeded")
        for block in turn.get("content", []):
            kind = block["type"]
            if kind == "thinking" and block.get("thinking", "").strip():
                has_explanation = True
                parts.append(reasoning_summary(block["thinking"]))
            elif kind == "text" and block.get("text", "").strip():
                parts.append(f'<div class="cap-prose"><strong>{_icon("chat_bubble_outline")}{model}</strong>'
                             + esc(block["text"].rstrip()) + '</div>')
            elif kind == "tool_use":
                result = results.get(block.get("id"))
                if limit:
                    parts.append(_disclosure(f'Incomplete tool request · {block.get("name", "")}', _json(block)))
                elif block.get("name") == "plan" and result and not result.get("is_error"):
                    has_explanation = True
                    parts.append(_plan_card(block["input"]))
                else:
                    has_action = True
                    note = (block.get("input") or {}).get("decision_note")
                    if isinstance(note, str) and note.strip():
                        has_explanation = True
                        parts.append('<div class="cap-decision-note"><strong>'
                                     f'{_icon("chat_bubble_outline")}Decision note</strong>{esc(note.strip())}</div>')
                    parts.append(_action(block, result))
        if turn is response:
            heading = f"Selected response · {model}"
            if call["failure"]:
                heading = "Request failed"
                parts.append('<div class="cap-error">' + esc(call["failure"]) + '</div>')
            elif not response:
                heading = f"Waiting for {model}…"
            elif limit:
                heading = "Incomplete response"
                reason = "Output token limit" if response["stop_reason"] == "max_tokens" else "Context limit"
                parts.append(f'<div class="cap-error">{reason} reached. No tool ran for this response.</div>')
            elif not parts:
                parts.append('<div class="cap-muted">No reply or tool call in this response.</div>')
            rendered.append(f'<article class="cap-turn cap-current"><h3>{heading}</h3>'
                            + "".join(parts) + _usage(response.get("usage")) + '</article>')
        elif parts:
            rendered.append('<article class="cap-turn">' + "".join(parts) + '</article>')
    if has_action and not has_explanation:
        rendered.append('<div class="cap-muted">No decision notes or reasoning summaries were recorded '
                        'for the steps shown. Expand a tool call to see its inputs and result.</div>')
    return '<div class="cap-trace">' + "".join(rendered) + '</div>'


def format_call(call, raw=False):
    request, response, result = call["request"], call["response"], call["result"]
    if raw:
        return ("<h3>Request JSON</h3>" + _json(request)
                + "<h3>Response JSON</h3>" + _json(response or call["failure"])
                + ("<h3>Local result</h3>" + _json(result) if result else ""))
    messages = request["messages"]
    settings = {k: v for k, v in request.items() if k != "messages"}
    metadata = {k: v for k, v in (response or {}).items() if k != "content"}
    return (_trace(call)
            + '<details class="cap-transcript-details"><summary>Request details</summary>'
            + _disclosure("Input", _blocks(messages[-1]["content"]))
            + (_disclosure(f"Earlier messages in this request · {len(messages)-1}", _json(messages[:-1]))
               if len(messages) > 1 else "")
            + _disclosure("Tool definitions and request settings", _json(settings))
            + (_disclosure("Response metadata", _json(metadata)) if metadata else "")
            + '</details>')


def _last_transcript(base, runtime):
    # The skill server loses its in-memory last run on restart. Only recover a
    # file for the same local runtime, never a path supplied by another server.
    root = Path(_runtime_dir())
    if runtime != str(root) or not transcript_path(base, "0" * 32):
        return None
    files = (p for p in (root / "agent" / "transcripts").glob("*.sqlite3")
             if re.fullmatch("[a-f0-9]{32}", p.stem) and p.is_file() and not p.is_symlink())
    return max(files, key=lambda p: p.stat().st_mtime_ns, default=None)


class ConversationView:
    def __init__(self, base):
        self.base = base
        self.status = {}
        self.path = self.revision = self.call = None
        self.serial = 0
        self.rows = {}
        self.navigation = None
        self.actions = stx.el("div", "cap-decision-cost cap-agent-actions")
        with stx.el("div", "cap-transcript-empty", role="status") as self.empty:
            ui.icon("forum")
            self.title = ui.label("No local agent transcript").classes("cap-empty-title")
            ui.label("The conversation will appear here when Opus or Astra attaches to a local run.").classes("cap-muted")
        self.problem = ui.label("Transcript unavailable. Retrying…").classes("cap-notice")
        self.problem.set_visibility(False)
        # Keep the two-column grid limited to the request list and transcript.
        with self.actions, stx.el("div", "cap-agent-meta") as self.bar:
            self.costs = stx.raw("", "cap-cost-items", title=(
                "Standard token prices for decision requests across all sessions in this run. "
                "Episode reviews are separate. Partial estimates have missing usage, pricing or cache counts."))
            self.initial = EpisodeContext()
            self.plan_key = None
            self.view_plan = ui.button("View plan", icon="route", on_click=self._open_plan).props(
                'outline dense no-caps title="Go to the latest accepted episode plan"').classes("cap-plan-button")
            self.view_plan.set_visibility(False)
        self.bar.set_visibility(False)
        with stx.el("div", "cap-conversation") as self.reader:
            with stx.el("aside", "cap-requests"):
                with stx.el("div", "cap-requests-heading"):
                    stx.raw("API requests", tag="h2")
                    self.count = ui.label()
                with stx.el("button", "cap-follow", type="button") as self.follow:
                    ui.icon("sensors")
                    ui.label("Follow latest")
                self.follow.on("click", self._toggle_follow)
                self.requests = stx.el("nav", "cap-request-list", aria_label="API requests")
            with stx.el("div", "cap-reader"):
                with stx.el("header", "cap-transcript-nav"):
                    self.heading = ui.label().classes("cap-request-title")
                    self.picker = ui.select({0: "Follow latest"}, value=0, on_change=self.refresh).props(
                        'dense borderless popup-content-class=cap-request-menu aria-label="API request"')
                    self.context = ui.label().classes("cap-muted")
                    self.raw = ui.toggle({False: "Timeline", True: "JSON"}, value=False, on_change=self._render)
                    self.raw.props('no-caps unelevated aria-label="Transcript format"')
                self.body = stx.raw("", "cap-transcript-body", tabindex="0", role="region",
                                    aria_label="Agent transcript")
                self.body.on("toggle.capture", js_handler="""
                    ({target, currentTarget}) => {
                        if (target.open) target.scrollIntoView({
                            block: target.offsetHeight > currentTarget.clientHeight ? 'start' : 'nearest'
                        });
                    }
                """)
                self.steering = SteeringBox(base)
        self.reader.set_visibility(False)

    def _open_plan(self):
        if self.plan_key is not None:
            self.raw.set_value(False)
            self.picker.set_value(self.plan_key)

    def _toggle_follow(self):
        if self.revision:
            self.picker.set_value(0 if self.picker.value else self.revision[1][0])

    def _navigation(self, options, key):
        # The compact picker and the wide request list share one selection. Zero follows the latest.
        self.plan_key = next((k for k in reversed(options) if options[k].label == "Episode plan"), None)
        self.view_plan.set_visibility(self.plan_key is not None)
        choices = {0: f"Follow latest · #{max(options)}"}
        for i, item in reversed(options.items()):
            choices[i] = f"#{i} · {item.stamp} · {item.session} · {item.decision} · {item.label}"
        if self.picker.options != choices:
            self.picker.set_options(choices, value=self.picker.value if self.picker.value in choices else 0)
            self.count.set_text(str(len(options)))
            self.requests.clear()
            self.rows.clear()
            group = None
            with self.requests:
                for i, item in reversed(options.items()):
                    if group != (item.session, item.decision):
                        group = item.session, item.decision
                        ui.label(" · ".join(group)).classes("cap-kicker")
                    row = stx.raw(f'<span>#{i}</span><strong>{esc(item.label)}</strong><time>{item.stamp}</time>',
                                  "cap-request", tag="button", type="button", title=item.label)
                    row.on("click", partial(self.picker.set_value, i))
                    self.rows[i] = row
        if self.revision and (previous := self.rows.get(self.revision[1][0])):
            previous.props.pop("aria-current", None)
        self.rows[key].props["aria-current"] = "true"
        item = options[key]
        self.follow.props["aria-pressed"] = "false" if self.picker.value else "true"
        if not self.picker.value:
            self.requests.run_method("scrollTo", 0, 0)
        self.picker.props["display-value"] = f"Request #{key}" if self.picker.value else f"Latest · #{key}"
        self.heading.set_text(f"Request #{key}")
        self.context.set_text(f"{item.session} · {item.decision} · {item.stamp}")
        total = _total(row.cost for row in options.values())
        coverage = f"<span>{total.priced} of {total.calls} priced</span>" if total.priced < total.calls else ""
        self.costs.set_content(
            f'<strong>Est. decision cost (USD)</strong><span>This run <b>{esc(total.label)}</b></span>'
            f'<span>Request #{key} <b>{esc(item.cost.label)}</b></span>{coverage}')

    def _scroll_to_bottom(self):
        # Wait for NiceGUI to replace the transcript before measuring the new scroll height.
        self.body.client.run_javascript(f"""
            requestAnimationFrame(() => {{
                const body = getHtmlElement({self.body.id});
                if (body) body.scrollTop = body.scrollHeight;
            }});
        """)

    def _render(self, *, same_request=False):
        self.body.set_content(format_call(self.call, self.raw.value) if self.call else "")
        if not self.call:
            return
        if not self.picker.value and not self.raw.value:
            self._scroll_to_bottom()
        elif not same_request:
            # Start pinned requests at the selected reply and JSON at the top.
            self.body.client.run_javascript(f"""
                requestAnimationFrame(() => {{
                    const body = getHtmlElement({self.body.id});
                    if (!body) return;
                    const reply = body.querySelector('.cap-current');
                    let first = reply;
                    while (first?.previousElementSibling &&
                           reply.offsetTop + reply.offsetHeight - first.previousElementSibling.offsetTop
                               <= body.clientHeight - 96) {{
                        first = first.previousElementSibling;
                    }}
                    body.scrollTop = first ? first.offsetTop - 24 : 0;
                }});
            """)

    async def update(self, status):
        self.status = status
        item = status.get("current") or status.get("last_run") or {}
        path = transcript_path(self.base, item.get("launch_id"))
        if not item:
            path = _last_transcript(self.base, status.get("runtime_dir"))
        if self.path != path:
            self.path = path
            self.plan_key = None
            self.view_plan.set_visibility(False)
            self.revision = self.call = self.navigation = None
            self.reader.set_visibility(False)
            self.bar.set_visibility(False)
            self.initial.point_at(None)
            self._render()
            self.picker.set_options({0: "Follow latest"}, value=0)
        await self.refresh()

    async def refresh(self):
        self.serial += 1
        serial = self.serial
        await self.steering.update(self.status, self.path, bool(self.picker.value))
        if serial != self.serial:
            return
        try:
            options, revision, call = await run.io_bound(
                _read, self.path, self.picker.value, self.revision)
        except (sqlite3.Error, OSError, ValueError, TypeError, KeyError):
            if serial == self.serial:
                self.empty.set_visibility(False)
                self.problem.set_visibility(True)
            return
        if serial != self.serial:
            return
        self.problem.set_visibility(False)
        self.empty.set_visibility(not revision)
        self.reader.set_visibility(bool(revision))
        self.bar.set_visibility(bool(revision))
        self.initial.point_at(self.path if revision else None)
        resuming = self.navigation and self.navigation[1] and not self.picker.value
        if revision and self.navigation != (options, self.picker.value):
            self._navigation(options, revision[1][0])
            self.navigation = options, self.picker.value
        if revision != self.revision:
            same_request = revision and self.revision and revision[1][0] == self.revision[1][0]
            self.revision, self.call = revision, call
            self._render(same_request=same_request)
        elif resuming and revision and not self.raw.value:
            self._scroll_to_bottom()
