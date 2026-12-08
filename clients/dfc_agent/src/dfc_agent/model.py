"""Model backends: turn the conversation so far into the next reply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ModelError(RuntimeError):
    """The model could not produce a reply (auth, network, refusal, truncation)."""


@dataclass
class Reply:
    text: str
    """What the model said."""
    content: Any
    """What to append as the assistant turn so the next request continues from it."""


class ScriptedModel:
    """Replies from a fixed list, for tests and rehearsals with no model."""

    def __init__(self, replies):
        self._replies = list(replies)
        self.requests: list[tuple[str, list]] = []

    def reply(self, system: str, messages: list[dict]) -> Reply:
        self.requests.append((system, [dict(m) for m in messages]))
        if not self._replies:
            raise ModelError("the scripted model has no more replies")
        text = self._replies.pop(0)
        return Reply(text, text)


class ClaudeModel:
    """Claude through the Anthropic SDK.

    Credentials come from the environment the SDK already reads
    (``ANTHROPIC_API_KEY``, or an ``ant auth login`` profile).
    """

    def __init__(self, model: str = "claude-opus-5-5", *, effort: str = "high",
                 max_tokens: int = 64000, fallback: bool = True):
        try:
            import anthropic
        except ImportError as exc:
            raise ModelError(
                "the anthropic package is not installed in this environment "
                "(pip install anthropic)"
            ) from exc
        self._anthropic = anthropic
        self._client = anthropic.Anthropic()
        self.model, self.effort, self.max_tokens = model, effort, int(max_tokens)
        self.fallback = bool(fallback)

    def reply(self, system: str, messages: list[dict]) -> Reply:
        anthropic = self._anthropic
        request = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The system prompt is identical on every turn of a session.
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": messages,
            "output_config": {"effort": self.effort},
        }
        try:
            if self.fallback:
                # A request the safety classifiers decline is re-run on another
                # model inside the same call instead of ending the session.
                stream = self._client.beta.messages.stream(
                    **request, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                stream = self._client.messages.stream(**request)
            with stream as events:
                message = events.get_final_message()
        except TypeError as exc:
            # What the SDK raises, at request time, when it finds no credentials at all.
            if "authentication" not in str(exc):
                raise
            raise ModelError("no Claude API credentials found: set ANTHROPIC_API_KEY, "
                             "or sign in with `ant auth login`") from exc
        except anthropic.AuthenticationError as exc:
            raise ModelError(f"not signed in to the Claude API: {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise ModelError(f"rate limited after retries: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise ModelError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ModelError(f"cannot reach the Claude API: {exc}") from exc
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            raise ModelError(f"the model declined the request (category: {category})")
        if message.stop_reason == "max_tokens":
            raise ModelError(f"the reply was cut off at max_tokens={self.max_tokens}")
        text = "".join(block.text for block in message.content if block.type == "text")
        return Reply(text, _echo(message.content))


def _echo(content: list) -> list:
    """The assistant turn to send back.

    Normally every block unchanged (thinking blocks included). After a fallback
    the blocks the declined model produced before the switch must not be replayed,
    except its text.
    """
    switches = [i for i, block in enumerate(content) if block.type == "fallback"]
    if not switches:
        return content
    return [block for i, block in enumerate(content) if i >= switches[-1] or block.type == "text"]
