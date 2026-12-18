"""Project a read-only snapshot of DFC's call log to ATIF. Never replay tools."""

import base64
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from .verifier import execution_refs

EXT = "org.dfc.robotics"
# Only short, structural fields in the default export. Code, tool stdout, model text,
# sensor payloads and operator messages may contain private information.
FIELDS = {
    "name",
    "choice",
    "skill",
    "revision",
    "rows",
    "topic",
    "camera",
    "attempt",
    "priority",
    "simulation",
    "ok",
    "submitted",
    "digest",
    "plan_recorded",
    "image_omitted",
}
SECRET = re.compile(
    r"(?i)\b(?:sk-[a-z0-9_-]{12,}|AKIA[A-Z0-9]{16}|(?:Bearer|Basic)\s+\S+|"
    r"(?:[\w-]*(?:api[_-]?key|(?:access[_-]?)?token|password|secret|authorization))"
    r"""['"]?\s*[:=]\s*['"]?(?:(?:Bearer|Basic)\s+)?[^\s'",}]+)"""
)


def clean(value):
    if isinstance(value, dict):
        return {
            k: clean(v)
            for k, v in value.items()
            if not re.search(
                r"(?i)password|secret|authorization|api[_-]?key|token$|signature|reasoning|thinking|operator_steering",
                k,
            )
        }
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, str):
        return SECRET.sub("[redacted]", value)
    return value


def _public(data, content):
    if content:
        return clean(data)
    return clean(
        {
            k: v
            for k, v in data.items()
            if k in FIELDS
            and (
                isinstance(v, (int, float, bool))
                or isinstance(v, str)
                and len(v) <= 128
                or isinstance(v, list)
                and all(isinstance(x, str) and len(x) <= 128 for x in v)
            )
        }
    )


def _metrics(usage):
    details = usage.get("input_tokens_details") or {}
    read = usage.get("cache_read_input_tokens", details.get("cached_tokens"))
    writes = usage.get("cache_creation_input_tokens", details.get("cache_write_tokens"))
    total = usage.get("input_tokens")
    # Anthropic splits input into disjoint counters. Responses already includes cache hits.
    if total is not None:
        total += (usage.get("cache_read_input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
    fields = {
        "input_tokens": total,
        "output_tokens": usage.get("output_tokens"),
        "cache_read_tokens": read,
        "cache_write_tokens": writes,
    }
    return {k: n for k, n in fields.items() if type(n) is int and n >= 0}


def _text(s):
    return {"type": "text", "text": s}


def _images(blocks, media):
    if media is None:
        return []
    parts = []
    for block in blocks:
        if block["type"] != "image":
            continue
        source = block["source"]
        if source.get("media_type") != "image/jpeg" or source.get("type") != "base64":
            raise ValueError("expected base64 JPEG")
        raw = base64.b64decode(source["data"], validate=True)
        if not raw.startswith(b"\xff\xd8\xff"):
            raise ValueError("invalid JPEG")
        digest = hashlib.sha256(raw).hexdigest()
        media.mkdir(exist_ok=True)
        path = media / (digest + ".jpg")
        if not path.exists():
            path.write_bytes(raw)
        parts.append(
            {
                "type": "image",
                "source": {
                    "media_type": "image/jpeg",
                    "digest": "urn:sha256:" + digest,
                    "uri": "media/" + path.name,
                },
            }
        )
    return parts


def _checkpoint(db, request, media):
    # DFC replays history on every request. Only the final user message is new,
    # and it can start with the previous result, which already belongs to its call.
    digest = request["messages"][-1]
    row = db.execute("SELECT body FROM messages WHERE digest=?", (digest,)).fetchone()
    if not row or hashlib.sha256(row[0].encode()).hexdigest() != digest:
        raise ValueError("missing or corrupt transcript message")
    parts = []
    blocks = json.loads(row[0])["content"]
    for block in blocks:
        if block["type"] != "text":
            continue
        try:
            context = json.loads(block["text"])
        except ValueError:
            continue
        if isinstance(context, dict) and "task" in context:
            public = {
                k: context[k] for k in ("task", "choices", "last_skill", "planning_priority") if k in context
            }
            parts.append(_text(json.dumps(clean(public), ensure_ascii=False)))
    return parts + _images(blocks, media)


def _action(block, result, refs, decision, content, media):
    args = block.get("input") or {}
    if not isinstance(args, dict):
        args = {}
    action = {"action_id": block["id"], "name": block["name"], "arguments": _public(args, content)}
    if not result or result.get("tool_use_id") != block["id"]:
        return action
    parts = []
    for item in result["content"]:
        if item["type"] != "text":
            continue
        data = json.loads(item["text"])
        if isinstance(data, dict):
            parts.append(_text(json.dumps(_public(data, content), ensure_ascii=False)))
    action.update(errored=bool(result.get("is_error")), output=parts + _images(result["content"], media))
    if block["name"] == "choose" and not action["errored"] and decision in refs:
        choice, attempts = refs[decision]
        if args.get("choice") == choice:
            action["extensions"] = {EXT: {"attempts": attempts}}
    return action


def _steps(db, report, content, media):
    refs = execution_refs(report)
    decisions = {d["id"] for d in report.get("decisions", [])}
    seen = set()
    db.row_factory = sqlite3.Row
    for row in db.execute(
        "SELECT id, decision, started, request, response, result, failure FROM calls ORDER BY id"
    ):
        request = json.loads(row["request"])
        decision = row["decision"]
        if decision not in decisions:
            raise ValueError("transcript decision does not belong to this launch")
        stamp = datetime.fromtimestamp(row["started"], UTC).isoformat()
        if decision not in seen:
            parts = _checkpoint(db, request, media)
            if parts:
                yield {"source": "user", "content": parts, "start_time": stamp}
                seen.add(decision)
        response = json.loads(row["response"] or "{}")
        result = json.loads(row["result"] or "null")
        parts, actions = [], []
        for block in response.get("content", []):
            if block["type"] == "tool_use":
                actions.append(_action(block, result, refs, decision, content, media))
                parts.append({"type": "action", "action_id": block["id"]})
            elif content and block["type"] == "text":
                parts.append(_text(clean(block["text"])))
        info = {
            "call": row["id"],
            "decision": decision,
            "failed": bool(row["failure"]),
            "response_recorded": bool(response),
        }
        step = {
            "source": "agent",
            "start_time": stamp,
            "model": {"name": request["model"]},
            "content": parts or [_text("[text omitted]" if response else "[no response recorded]")],
            "actions": actions,
            "extensions": {EXT: info},
        }
        if metrics := _metrics(response.get("usage") or {}):
            step["metrics"] = metrics
        yield step


def _legacy_parts(parts):
    result = []
    for part in parts:
        if part["type"] == "image":
            result.append(
                {"type": "image", "source": {"media_type": "image/jpeg", "path": part["source"]["uri"]}}
            )
        elif part["type"] == "text":
            result.append(part)
    return result or ""


def _legacy_step(step):
    out = {
        "step_id": step["step_id"],
        "source": step["source"],
        "timestamp": step["start_time"],
        "message": _legacy_parts(step["content"]),
    }
    if step["source"] == "user":
        return out
    out.update(model_name=step["model"]["name"], extra=step["extensions"][EXT])
    if metrics := step.get("metrics"):
        names = {
            "input_tokens": "prompt_tokens",
            "output_tokens": "completion_tokens",
            "cache_read_tokens": "cached_tokens",
        }
        out["metrics"] = {v: metrics[k] for k, v in names.items() if k in metrics}
    for action in step["actions"]:
        call = {
            "tool_call_id": action["action_id"],
            "function_name": action["name"],
            "arguments": action["arguments"],
        }
        out.setdefault("tool_calls", []).append(call)
        if "output" in action:
            obs = {
                "source_call_id": action["action_id"],
                "content": _legacy_parts(action["output"]),
                "extra": {"errored": action["errored"], **action.get("extensions", {}).get(EXT, {})},
            }
            out.setdefault("observation", {"results": []})["results"].append(obs)
    return out


def write_trajectory(out, runtime, report, *, version=2, content=False, media=None, episode=None):
    launch = report["launch_id"]
    path = runtime / "agent/transcripts" / (launch + ".sqlite3")
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or invalid transcript")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        steps = list(_steps(db, report, content, media))
    if not steps:
        raise ValueError("empty transcript")
    for i, step in enumerate(steps, 1):
        step["step_id"] = i
    model = next(s["model"]["name"] for s in steps if s["source"] == "agent")
    info = {
        "task": report.get("task"),
        "recording": episode,
        "detailed_content": content,
        "agent_model": report.get("agent_model"),
    }
    ids = {"session_id": launch, "trajectory_id": launch}
    agent = {"name": "dfc-agent", "version": "0.1.0"}
    with out.open("x", encoding="utf-8") as stream:
        if version == 1:
            json.dump(
                dict(
                    schema_version="ATIF-v1.8",
                    **ids,
                    agent=dict(agent, model_name=model),
                    steps=[_legacy_step(s) for s in steps],
                    extra=info,
                ),
                stream,
                allow_nan=False,
            )
            return

        def emit(**row):
            stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")

        emit(type="meta", meta={"schema_version": "ATIF-v2.0", "document_type": "trajectories"})
        emit(type="session", session_id=launch, session={})
        emit(
            type="trajectory",
            **ids,
            trajectory={
                "agent": dict(agent, model={"name": model}),
                "step_count": len(steps),
                "first_step_id": 1,
                "extensions": {EXT: info},
            },
        )
        for step in steps:
            emit(type="step", **ids, step=step)
