"""Translate DFC conversation blocks to and from the OpenAI Responses API."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from types import SimpleNamespace

from .model import ModelError


class ReplyIssue(Enum):
    """Fixed diagnostics safe to store without provider text or tool arguments."""

    UNFINISHED = "Provider did not complete the decision"
    DECLINED = "Provider declined the decision"
    UNSUPPORTED = "Unsupported response item"
    PARTIAL = "Incomplete response item"
    MULTIPLE = "Multiple tool calls in one decision"
    MISSING_ID = "Tool call missing an identifier"
    DUPLICATE = "Duplicate tool argument"
    INVALID_JSON = "Invalid tool argument JSON"
    NON_OBJECT = "Tool arguments must be an object"
    EMPTY = "No message or tool call in the response"


class RejectedReply(ModelError):
    def __init__(self, issue: ReplyIssue):
        self.issue = issue
        super().__init__(issue.value)

    @property
    def retryable(self):
        return self.issue not in (ReplyIssue.UNFINISHED, ReplyIssue.DECLINED, ReplyIssue.UNSUPPORTED)


@dataclass
class _Block:
    """Expose the same fields as the Messages client while retaining stateless replay data."""

    type: str
    item: dict
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict | None = None

    def model_dump(self, *, mode):
        # Conversation counts the actual replay bytes, including encrypted reasoning.
        return self.item


def _content(block):
    if block["type"] == "text":
        return {"type": "input_text", "text": block["text"]}
    if block["type"] == "image":
        source = block["source"]
        return {"type": "input_image",
                "image_url": f"data:{source['media_type']};base64,{source['data']}"}
    raise ModelError("unsupported input block")


def _input(messages):
    for message in messages:
        blocks = message["content"]
        if message["role"] == "assistant":
            # Preserve item order, assistant phase, function arguments and encrypted reasoning.
            yield from (block.item for block in blocks)
            continue
        if isinstance(blocks, str):
            yield message
            continue
        content = []
        for block in blocks:
            if block["type"] == "tool_result":
                result = block["content"]
                yield {"type": "function_call_output", "call_id": block["tool_use_id"],
                       "output": result if isinstance(result, str) else [_content(part) for part in result]}
            else:
                content.append(_content(block))
        if content:
            yield {"role": "user", "content": content}


def _object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise RejectedReply(ReplyIssue.DUPLICATE)
    return obj


def _reply(response):
    usage = getattr(response, "usage", None)
    if response.status == "incomplete" and getattr(response.incomplete_details, "reason", None) == "max_output_tokens":
        return SimpleNamespace(stop_reason="max_tokens", content=[], usage=usage)
    if response.status != "completed" or getattr(response, "error", None):
        raise RejectedReply(ReplyIssue.UNFINISHED)
    blocks = []
    called = False
    for item in response.output:
        raw = item.model_dump(mode="json", exclude_none=True)
        if raw.get("status") not in (None, "completed"):
            raise RejectedReply(ReplyIssue.PARTIAL)
        if item.type == "reasoning":
            blocks.append(_Block("reasoning", raw))
        elif item.type == "message":
            if any(part.type != "output_text" for part in item.content):
                raise RejectedReply(ReplyIssue.DECLINED)
            blocks.append(_Block("text", raw, text="".join(part.text for part in item.content)))
        elif item.type == "function_call":
            if called:
                raise RejectedReply(ReplyIssue.MULTIPLE)
            if not isinstance(item.call_id, str) or not item.call_id:
                raise RejectedReply(ReplyIssue.MISSING_ID)
            try:
                args = json.loads(item.arguments, object_pairs_hook=_object)
                # Reject non-finite numbers (including overflow to infinity) before dispatch.
                json.dumps(args, allow_nan=False)
            except (TypeError, ValueError, RecursionError):
                raise RejectedReply(ReplyIssue.INVALID_JSON) from None
            if not isinstance(args, dict):
                raise RejectedReply(ReplyIssue.NON_OBJECT)
            blocks.append(_Block("tool_use", raw, id=item.call_id, name=item.name, input=args))
            called = True
        else:
            raise RejectedReply(ReplyIssue.UNSUPPORTED)
    if not called and not any(b.text for b in blocks):
        raise RejectedReply(ReplyIssue.EMPTY)
    return SimpleNamespace(stop_reason="tool_use" if called else "end_turn", content=blocks, usage=usage)


def create_reply(client, *, model, system, messages, tools, max_tokens, timeout,
                 transcript=None, required_tool=None):
    # Keep optional arguments and unions intact. The shared DFC validators check every call.
    functions = [{"type": "function", "name": t["name"], "description": t["description"],
                  "parameters": t["input_schema"], "strict": False} for t in tools]
    options = {}
    if transcript:
        # Astra can leave the summary empty with "auto" on tool turns.
        options["reasoning"] = {"summary": "detailed"}
        transcript.record_request(model=model, system=system, messages=messages, tools=tools,
                                  max_tokens=max_tokens)
    response = client.responses.create(
        model=model, instructions=system, input=list(_input(messages)), tools=functions,
        tool_choice={"type": "function", "name": required_tool} if required_tool else "auto",
        parallel_tool_calls=False, max_output_tokens=max_tokens, timeout=timeout,
        store=False, include=["reasoning.encrypted_content"], **options)
    reply = _reply(response)
    if transcript:
        transcript.record_response(reply)
    return reply
