"""Read the public exchanges of one finished decision transcript.

Each Messages request replays prior exchanges, sometimes after a context trim.
The last user message contains the new observation and/or the previous tool
result. Read that delta and the independently recorded reply and result of
every call. Never reconstruct history from the last request alone.
"""

from __future__ import annotations

import base64
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat


# Project only visible output blocks. Provider request headers, system prompts,
# signed blocks, replayed assistant history and free-form failures stay out.
_CALLS = """
WITH safe AS (
    SELECT id, session, decision, result,
           CASE WHEN json_valid(request) THEN request END AS req,
           CASE WHEN json_valid(response) THEN response END AS res,
           CASE WHEN failure='Retried by SDK' THEN 'retry'
                WHEN failure IS NOT NULL THEN 'provider_failure' END AS failure
    FROM calls
)
SELECT id, session, decision, result, failure, json_extract(req, '$.messages[#-1]') AS ref,
       json_array_length(req, '$.messages') AS history,
       json_extract(res, '$.stop_reason') AS stop, res IS NULL AS missing_response,
       (SELECT json_group_array(json_object(
           'type', json_extract(b.value, '$.type'), 'name', json_extract(b.value, '$.name'),
           'input', json_extract(b.value, '$.input'), 'text', json_extract(b.value, '$.text')))
        FROM json_each(res, '$.content') b
        WHERE b.type='object' AND json_extract(b.value, '$.type') IN ('tool_use','text')) AS visible
FROM safe ORDER BY id
"""

_PRIVATE = re.compile(
    r"(?i)^(?:(?:redacted_)?thinking|reasoning(?:_content)?|signature|credentials|"
    r"(?:[a-z0-9]+[_-])*(?:headers|authorization|cookie|password|api[_-]?key|token|secret))$"
)
_TOKEN = re.compile(
    r"(?ia)\b(?:sk-[a-z0-9_-]{10,}|bearer\s+\S+|"
    r"(?:authorization|cookie|password|(?:[\w-]{1,40}[_-])?api[_-]?key|access_token)['\"]?\s*[:=]\s*[^\n]+)"
)


def clean_evidence(value):
    """Strip credential fields and known private block types from JSON-safe evidence."""
    if isinstance(value, dict):
        if value.get("type") in ("thinking", "redacted_thinking", "reasoning"):
            return None
        return {k: clean_evidence(v) for k, v in value.items() if not _PRIVATE.fullmatch(str(k))}
    if isinstance(value, (list, tuple)):
        return [clean_evidence(v) for v in value]
    if isinstance(value, str):
        return _TOKEN.sub("[redacted]", value)
    return value


def acting_tool_descriptions(tools):
    """Share only the acting model's public tool names and descriptions."""
    return {t["name"]: clean_evidence(t["description"]) for t in tools
            if isinstance(t, dict) and isinstance(t.get("name"), str)
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", t["name"])
            and isinstance(t.get("description"), str)}


def _text(text):
    # Checkpoints and tool results are usually JSON serialized as a text block.
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):
        return clean_evidence(text)
    return clean_evidence(parsed if isinstance(parsed, (dict, list)) else text)


def _json(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _hint(tools, visible, results):
    """Retain chosen names, diagnostics and observations even in a small timeline."""
    args = tools[0]["input"] if tools else {}
    action = next((args[k] for k in ("choice", "name", "skill", "topic", "code", "instruction")
                   if args.get(k)), "")
    value = next((v for v in results if not (isinstance(v, dict) and "image_index" in v)), "")
    if isinstance(value, dict):
        value = next((value[k] for k in ("error", "output", "submitted", "summary", "stage")
                      if value.get(k)), value)
    hint = [str(action)[:72], *visible[:1], str(value)[:200]]
    return " ".join(" ".join(hint).split())[:240]


def _open_transcript(path):
    path = Path(path).absolute()
    info, parent = path.lstat(), path.parent.lstat()
    if (not re.fullmatch(r"[a-f0-9]{32}\.sqlite3", path.name)
            or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path != path.resolve(strict=True)
            or parent.st_uid != os.getuid() or parent.st_mode & 0o077
            or info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ValueError
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    return closing(db)


class TranscriptEvidence:
    """A fixed snapshot of sanitized exchanges. Only integer handles are accepted by the tools."""

    def __init__(self, path: Path):
        self._pages = {}
        self._images = {}
        self._handles = {}
        self._timeline = []
        self._counts = Counter(images=0, errors=0, partial_calls=0, missing_call_ids=0,
                               duplicate_parts=0, history_trims=0)
        self._fragments = {}
        # Counted from the recorded tool calls alone. No task, threshold or score enters this.
        self._first_launch = None
        self._activity = Counter()
        self._after = Counter()
        try:
            with _open_transcript(path) as db:
                db.execute("BEGIN")
                self._load(db)
        except (OSError, sqlite3.Error, ValueError, TypeError, RecursionError, OverflowError):
            raise ValueError("unavailable or invalid decision transcript") from None

    @property
    def call_ids(self):
        return list(self._pages)

    @property
    def interventions(self):
        """How often the agent acted again after first launching a skill in this episode."""
        counts = self._activity
        return {
            "first_launch": self._first_launch,
            "skill_edits_before_first_launch": counts["edits_before"],
            "interventions": counts["relaunches"] + counts["resumes"],
            "relaunches": counts["relaunches"], "resumes": counts["resumes"],
            "skill_edits_after_first_launch": counts["edits_after"],
            "agent_calls_after_first_launch": dict(sorted(self._after.items())),
        }

    def _count(self, call_id, tools, outcome):
        for tool in tools:
            name, choice = tool["name"], tool["input"].get("choice")
            done = outcome == "ok"
            launch = done and (name == "run" or (name == "choose" and choice
                                                 and choice not in ("hold", "resume", "exit")))
            edit = done and name == "design"
            if self._first_launch is None:
                if launch:
                    self._first_launch = {"call_id": call_id, "skill": choice if name == "choose" else "run"}
                self._activity["edits_before"] += edit
                continue
            self._after[name] += 1
            self._activity["relaunches"] += bool(launch)
            self._activity["resumes"] += done and name == "choose" and choice == "resume"
            self._activity["edits_after"] += edit

    def _image(self, source, handles):
        data = source.get("data") if isinstance(source, dict) else None
        if (not isinstance(data, str) or len(data) > 8 << 20 or source.get("type") != "base64"
                or source.get("media_type") != "image/jpeg"):
            raise ValueError("unsupported image")
        raw = base64.b64decode(data, validate=True)
        if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
            raise ValueError("invalid JPEG")
        digest = hashlib.sha256(raw).hexdigest()
        self._images.setdefault(digest, data)
        handles.append(digest)
        return {"image_index": len(handles) - 1, "sha256": digest}

    def _content(self, content, handles, issues):
        out = []
        if isinstance(content, str):
            return [_text(content)]
        if not isinstance(content, list):
            issues.append("invalid_content")
            return out
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text" and isinstance(block.get("text"), str):
                out.append(_text(block["text"]))
            if kind == "image":
                try:
                    out.append(self._image(block.get("source"), handles))
                except ValueError:
                    issues.append("invalid_image")
        return out

    def _part(self, value, call_id, part):
        """Keep one original for large repeated source, checkpoint and result bodies."""
        data = _json(value).encode()
        if len(data) <= 512 or b'"image_index":' in data:
            return value
        digest = hashlib.sha256(data).hexdigest()
        first = self._fragments.setdefault(digest, (call_id, part))
        if first == (call_id, part):
            return value
        self._counts["duplicate_parts"] += 1
        return {"same_as_call": first[0], "part": first[1], "sha256": digest}

    def _load(self, db):
        # Use the actual offer, including optional tools, even when replaying an
        # older launch with a different client. Never copy the full request.
        row = db.execute("""
            SELECT json_extract(request, '$.tools') FROM calls
            WHERE json_valid(request) AND json_type(request, '$.tools') = 'array'
            ORDER BY id DESC LIMIT 1
        """).fetchone()
        self.acting_tools = acting_tool_descriptions(json.loads(row[0])) if row else {}
        sessions, decisions, prior, seen_results = {}, {}, {}, set()
        previous = 0
        for row in db.execute(_CALLS):
            key = row["id"]
            session = sessions.setdefault(row["session"], len(sessions) + 1)
            decision = decisions.setdefault((session, row["decision"]), len(decisions) + 1)
            handles, issues, user, results = [], [], [], []
            self._counts["missing_call_ids"] += max(0, key - previous - 1)
            previous = key
            history = row["history"] or 0
            if history < prior.get(session, 0):
                self._counts["history_trims"] += 1
            prior[session] = history
            message = db.execute("SELECT body FROM messages WHERE digest=?", (row["ref"],)).fetchone()
            if (not message or not isinstance(message[0], str)
                    or hashlib.sha256(message[0].encode()).hexdigest() != row["ref"]):
                issues.append("missing_checkpoint")
            else:
                try:
                    body = json.loads(message[0])
                except ValueError:
                    body = None
                if not isinstance(body, dict) or body.get("role") != "user":
                    issues.append("missing_checkpoint")
                else:
                    content = body.get("content")
                    user = self._content(content, handles, issues)
                    # A retry may be the only surviving copy of a tool response.
                    for block in content if isinstance(content, list) else ():
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            ref = (session, block.get("tool_use_id"))
                            if ref not in seen_results:
                                recovered = self._content(block.get("content"), handles, issues)
                                user.append({"prior_result": recovered})
                                seen_results.add(ref)
            tools, visible = [], []
            for block in json.loads(row["visible"]):
                if block["type"] == "tool_use":
                    if not isinstance(block["name"], str) or not isinstance(block["input"], dict):
                        issues.append("invalid_tool")
                        continue
                    tools.append({"name": clean_evidence(block["name"]),
                                  "input": clean_evidence(block["input"]) or {}})
                elif block["type"] == "text" and isinstance(block["text"], str):
                    visible.append(clean_evidence(block["text"]))
            try:
                result = json.loads(row["result"]) if row["result"] else {}
            except ValueError:
                result = {}
            if not isinstance(result, dict) or result.get("type") != "tool_result":
                result = {}
            else:
                results = self._content(result.get("content"), handles, issues)
                seen_results.add((session, result.get("tool_use_id")))
            if row["failure"]:
                outcome = row["failure"]
            elif row["missing_response"]:
                outcome = "missing_response"
            elif row["stop"] in ("max_tokens", "model_context_window_exceeded"):
                outcome = "incomplete"
            elif tools and not result:
                outcome = "missing_result"
            elif result.get("is_error") or any(
                    isinstance(v, dict) and (v.get("error") or v.get("ok") is False) for v in results):
                outcome = "error"
            else:
                outcome = "ok" if tools else "text"
            self._count(key, tools, outcome)
            item = {"call_id": key, "decision": decision, "tool": ",".join(t["name"] for t in tools),
                    "outcome": outcome, "images": len(handles)}
            if issues:
                item["issues"] = issues
            self._timeline.append({**item, "detail": _hint(tools, visible, results)})
            self._counts["images"] += len(handles)
            self._counts["errors"] += outcome in ("error", "provider_failure")
            incomplete = outcome in ("missing_response", "missing_result", "incomplete")
            self._counts["partial_calls"] += bool(issues or incomplete)
            self._handles[key] = handles
            self._pages[key] = _json({
                **item, "session": session,
                "user": [self._part(v, key, f"user[{i}]") for i, v in enumerate(user)],
                "text": self._part(visible, key, "text"), "tools": self._part(tools, key, "tools"),
                "result": [self._part(v, key, f"result[{i}]") for i, v in enumerate(results)],
            })
        self._counts.update(calls=len(self._pages), sessions=len(sessions), decisions=len(decisions),
                            unique_images=len(self._images))

    def overview(self, max_bytes=60000):
        """Prefer all call handles to longer excerpts. Include both ends when space is tight."""
        if type(max_bytes) is not int or max_bytes < 2:
            raise ValueError("invalid timeline byte limit")
        rows = self._timeline
        count = len(rows)
        for width in (240, 100, 60, 24, 0):
            items = []
            for row in rows:
                item = row.copy()
                detail = item.pop("detail")
                if width and detail:
                    item["detail"] = detail[:width]
                items.append(item)
            summary = {**self._counts, "omitted_calls": 0, "detail_chars": width, "timeline": items}
            if len(json.dumps(summary)) <= max_bytes:
                return summary
        while count:
            count //= 2
            summary["timeline"] = items[:count // 2] + items[len(rows) - (count + 1) // 2:]
            summary["omitted_calls"] = len(rows) - count
            if len(json.dumps(summary)) <= max_bytes:
                return summary
        minimal = {"calls": len(rows), "omitted_calls": len(rows)}
        return minimal if len(json.dumps(minimal)) <= max_bytes else {}

    def read(self, call_id: int, offset: int = 0, limit: int = 8000):
        if type(call_id) is not int or call_id not in self._pages:
            raise ValueError("unknown transcript call")
        text = self._pages[call_id]
        if (type(offset) is not int or not 0 <= offset <= len(text)
                or type(limit) is not int or not 1 <= limit <= 8000):
            raise ValueError("invalid transcript page")
        end = offset + limit
        return {"call_id": call_id, "offset": offset, "text": text[offset:end],
                "next_offset": end if end < len(text) else None, "images": len(self._handles[call_id])}

    def image(self, call_id: int, index: int):
        if (type(call_id) is not int or call_id not in self._handles
                or type(index) is not int or not 0 <= index < len(self._handles[call_id])):
            raise ValueError("unknown transcript image")
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                            "data": self._images[self._handles[call_id][index]]}}
