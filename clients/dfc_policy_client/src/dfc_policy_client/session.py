"""Choose among the actions offered by an operator-started skill.

    with Session.attach(path) as session:
        for event in session.events():
            event.respond(my_agent.decide(event.data), model="my-agent")

This socket carries JSON decisions and replies. Only the skill server knows
how an offered choice is executed and whether the reply is still timely.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import uuid
from collections import deque
from collections.abc import Iterator
from threading import TIMEOUT_MAX
from urllib.parse import quote

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import unix_connect

from .protocol import ProtocolError

_CONTINUOUS_HISTORY_ENTRIES = 2048
_CONTINUOUS_HISTORY_BYTES = 64 << 20
CONTROL_CHOICES = ("hold", "resume", "exit")


def valid_steps(steps, choices) -> bool:
    """Only named skills may appear in a sequence. Controls are standalone replies."""
    return (isinstance(steps, list) and 1 <= len(steps) <= 8
            and all(isinstance(step, str) and step not in CONTROL_CHOICES and step in choices
                    for step in steps))


def update_design_offer(offer: dict, name: str, result: dict) -> None:
    """Apply the same public metadata on both peers, without copying the submitted program."""
    revision, summary, digest = result.get("revision"), result.get("summary"), result.get("digest")
    if (not isinstance(name, str) or not name.strip() or name in CONTROL_CHOICES
            or result.get("name") != name or type(revision) is not int or revision < 1
            or not isinstance(summary, str) or not isinstance(digest, str) or not 0 < len(digest) <= 64
            or any(c not in "0123456789abcdef" for c in digest)
            or not isinstance(offer["context"].get("options", {}), dict)):
        raise ProtocolError("invalid design metadata")
    option = {"summary": summary, "revision": revision, "digest": digest,
              "arguments": {}, "designed": True}
    if result.get("steps") is not None:
        if not valid_steps(result["steps"], offer["choices"]):
            raise ProtocolError("invalid design steps")
        option["steps"] = result["steps"].copy()
    choices = offer["choices"]
    if name not in choices:
        choices = [*choices, name]
    context = offer["context"]
    options = {**context.get("options", {}), name: option}
    skills = [skill for skill in choices if skill not in CONTROL_CHOICES]
    offer.update(choices=choices, context={**context, "skills": skills, "options": options})


class Decision:
    """A snapshot of one checkpoint. A response applies only to this checkpoint."""

    def __init__(self, session: Session, data: dict) -> None:
        self._session = session
        self._id = data["id"]
        self.data = data

    def respond(self, choice: str | list[str], *, model: str | None = None) -> None:
        self._session._respond(self._id, choice, model)

    def tool(self, tool_name: str | None = None, **kwargs) -> dict:
        """Inspect, design, or check skills while this offer is still pending."""
        if tool_name is None:
            tool_name = kwargs.pop("name", None)  # Legacy tool(name="python", ...).
        result = self._session._tool(self._id, tool_name, kwargs)
        if tool_name == "design" and result.get("ok") is True and not result.get("error"):
            self.data.update(self._session.observe())
        return result

    def run_program(self, digest: str, *, model: str | None = None) -> None:
        """Select the last successful check on this offer. The host rechecks the digest."""
        self._session._run_program(self._id, digest, model)

    def discard(self) -> None:
        """Leave the request unanswered. Continuous rollouts hold and offer a fresh choice."""
        self._session._pending(self._id)
        self._session._current = None


class Session:
    """Synchronous client for one execution session. Never starts a run."""

    @classmethod
    def attach(cls, socket_path: str | os.PathLike, *, timeout_s: float | None = None,
               model: str | None = None, launch_id: str | None = None) -> Session:
        """Connect once. An automatic client must name the specific rollout it serves."""
        if timeout_s is not None and not 0 < timeout_s <= TIMEOUT_MAX:
            raise ValueError("timeout_s must be positive and finite")
        if model is not None and (not isinstance(model, str) or not model):
            raise ValueError("model must be a nonempty string")
        if launch_id is not None and (not isinstance(launch_id, str) or not launch_id):
            raise ValueError("launch_id must be a nonempty string")
        headers = {}
        if model:
            headers["X-DFC-Agent-Model"] = quote(model[:150])
        if launch_id:
            headers["X-DFC-Launch-Id"] = quote(launch_id)
        try:
            ws = unix_connect(os.path.expanduser(socket_path), compression=None,
                              max_size=8 << 20, open_timeout=5, close_timeout=1,
                              additional_headers=headers or None)
        except WebSocketException as exc:
            raise ConnectionError(f"cannot attach to skill session: {exc}") from exc
        session = cls(ws, timeout_s)
        # Pin even the first offer, including with servers predating the header.
        session._run_id = launch_id
        return session

    def __init__(self, ws, timeout_s: float | None) -> None:
        self._ws = ws
        self._timeout_s = timeout_s
        self._current: dict | None = None
        self._queued: dict | None = None
        self._checked: str | None = None
        self._timed_out: str | None = None
        self._history: list[dict] = []
        self._sizes: deque[int] | None = None
        self._history_bytes = 0
        self._run_id: str | None = None
        self._seen: set[str] = set()
        self._closed = False
        self._cancelled = False

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        """Disconnect without choosing an action."""
        self._closed = True
        self._ws.close()

    def _receive(self, *, call_id: str | None = None, timeout_s: float | None = None) -> dict:
        if self._queued is not None:
            data, self._queued = self._queued, None
            return data
        try:
            raw = self._ws.recv(timeout=self._timeout_s if timeout_s is None else timeout_s)
        except ConnectionClosed as exc:
            raise ConnectionError("skill session disconnected before end") from exc
        if not isinstance(raw, str):
            raise ProtocolError("expected a JSON text frame")
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            raise ProtocolError("malformed skill session JSON") from exc
        if not isinstance(data, dict):
            raise ProtocolError("expected a skill session object")
        if self._run_id and data.get("run_id", self._run_id) != self._run_id:
            raise ProtocolError("skill session run_id changed")
        if data.get("type") == "end" and isinstance(data.get("reason"), str):
            return data
        if data.get("type") == "tool_result":
            if self._timed_out is not None and data.get("call_id") == self._timed_out:
                self._timed_out = None  # A local receive timeout can precede the host deadline.
                return self._receive(call_id=call_id, timeout_s=timeout_s)
            if (not call_id or data.get("call_id") != call_id or data.get("run_id") != self._run_id
                    or data.get("id") != (self._current or {}).get("id")
                    or not isinstance(data.get("result"), dict)):
                raise ProtocolError("unexpected tool result")
            return data
        choices = data.get("choices")
        timeout = data.get("timeout_s")
        deadline = data.get("deadline_ns", 1)
        if (data.get("type") != "decision"
                or not all(isinstance(data.get(k), str) and data[k] for k in ("run_id", "id", "question"))
                or type(timeout) not in (int, float) or not 0 < timeout <= TIMEOUT_MAX
                or type(deadline) is not int or deadline <= 0
                or not isinstance(choices, list) or not choices
                or not all(isinstance(c, str) and c for c in choices)
                or len(set(choices)) != len(choices)
                or not isinstance(data.get("context"), dict)
                or not isinstance(data.get("images"), dict)
                or not all(isinstance(v, str) for v in data["images"].values())):
            raise ProtocolError("invalid skill decision")
        if data["id"] in self._seen:
            raise ProtocolError("duplicate decision id")
        self._seen.add(data["id"])
        self._run_id = data["run_id"]
        return data

    def _remember(self, entry: dict) -> None:
        # A continuous rollout may renew an unanswered offer indefinitely.
        if not self._history and entry.get("mode") == "continuous":
            self._sizes = deque()
        if self._sizes is not None:
            size = len(json.dumps(entry))
            while self._history and (len(self._history) >= _CONTINUOUS_HISTORY_ENTRIES
                                     or self._history_bytes + size > _CONTINUOUS_HISTORY_BYTES):
                old = self._history.pop(0)
                self._history_bytes -= self._sizes.popleft()
                if old["type"] == "decision":
                    self._seen.discard(old["id"])
            self._sizes.append(size)
            self._history_bytes += size
        self._history.append(entry)

    def observe(self) -> dict:
        """Wait for a decision or end. Repeated reads return the same snapshot."""
        if self._closed or self._cancelled:
            raise RuntimeError("skill session is closed or cancelled")
        if self._current is None:
            try:
                self._current = self._receive()
            except (ProtocolError, ConnectionError):
                self.close()
                raise
            self._checked = None
            self._remember({k: v for k, v in self._current.items() if k != "images"})
        return copy.deepcopy(self._current)

    def events(self) -> Iterator[Decision]:
        """Yield one decision at a time until an end event or local cancellation."""
        while not self._cancelled:
            data = self.observe()
            if data["type"] == "end":
                return
            pending = self._current
            yield Decision(self, data)
            if self._current is pending:
                if pending.get("shadow") is True:
                    self._current = None
                    continue
                raise RuntimeError("respond to the pending decision before requesting another")

    def run(self, name: str | list[str], *, model: str | None = None) -> dict:
        """Select an offered step and wait for the next checkpoint or end."""
        data = self.observe()
        if data["type"] == "end":
            raise RuntimeError("skill session has ended")
        self._respond(data["id"], name, model)
        return self.observe()

    def _send(self, reply: dict, *, shadow: bool = False) -> None:
        raw = json.dumps(reply, allow_nan=False)
        if len(raw) > 64 << 10:
            raise ValueError("skill session reply exceeds 64 KiB")
        try:
            self._ws.send(raw)
        except ConnectionClosed as exc:
            if shadow:
                return  # the run may already have ended while the model was thinking
            raise ConnectionError("skill session disconnected before reply") from exc
        self._remember({key: value for key, value in reply.items() if key != "arguments"})

    def _pending(self, request_id: str) -> dict:
        current = self._current
        if self._closed or not current or current.get("id") != request_id:
            raise RuntimeError("decision is no longer pending")
        return current

    def _respond(self, request_id: str, choice: str | list[str], model: str | None) -> None:
        current = self._pending(request_id)
        if isinstance(choice, list):
            self._require_tool(request_id, "compose")
            if not valid_steps(choice, current["choices"]):
                raise ValueError("choice must contain 1 to 8 offered skill names")
            choice = choice.copy()
        elif choice not in current["choices"]:
            raise ValueError(f"choice must be one of {current['choices']}")
        self._finish({"type": "choice", "id": request_id, "choice": choice}, model,
                     shadow=current.get("shadow") is True)

    def _finish(self, reply, model, *, shadow=False):
        if model is not None:
            if not isinstance(model, str) or not model:
                raise ValueError("model must be a nonempty string")
            reply["model"] = model
        self._send(reply, shadow=shadow)
        self._current = None

    def _require_tool(self, request_id: str, name: str) -> float:
        current = self._pending(request_id)
        tools = current.get("tools")
        if (current.get("mode") != "continuous" or current.get("shadow") or current.get("notify")
                or not isinstance(tools, list) or name not in tools or "deadline_ns" not in current):
            raise ValueError("tool is not offered for this decision")
        remaining = (current["deadline_ns"] - time.monotonic_ns()) / 1e9
        if remaining <= 0 or self._queued is not None:
            raise TimeoutError("decision expired")
        return min(remaining, self._timeout_s or TIMEOUT_MAX)

    def _tool(self, request_id: str, name: str, args: dict) -> dict:
        if name not in ("python", "check", "design", "inspect", "docs"):
            raise ValueError("expected python, check, design, inspect or docs")
        timeout = self._require_tool(request_id, name)
        if name in ("check", "design"):
            self._checked = None
        if name == "check" and "choice" in args:
            self._require_tool(request_id, "compose")
        call_id = uuid.uuid4().hex
        self._send({"type": "tool", "id": request_id, "call_id": call_id,
                    "name": name, "arguments": args})
        try:
            data = self._receive(call_id=call_id, timeout_s=timeout)
        except TimeoutError:
            self._timed_out = call_id
            raise
        except (ConnectionError, ProtocolError):
            self.close()
            raise
        if data["type"] != "tool_result":
            # Leave the next offer (or end) for events() after the caller discards this one.
            self._queued = data
            raise TimeoutError("decision ended before the tool returned")
        self._require_tool(request_id, name)
        result = data["result"]
        success = result.get("ok") is True and not result.get("error")
        if name == "design" and success:
            try:
                update_design_offer(self._current, args.get("name"), result)
            except ProtocolError:
                self.close()
                raise
        if name == "check" and "choice" not in args and success:
            source = args.get("source")
            if (not isinstance(source, str)
                    or result.get("digest") != hashlib.sha256(source.encode()).hexdigest()):
                self.close()
                raise ProtocolError("check digest does not match source")
            self._checked = result["digest"]
        return result

    def _run_program(self, request_id: str, digest: str, model: str | None) -> None:
        self._require_tool(request_id, "run")
        if not isinstance(digest, str) or digest != self._checked:
            raise ValueError("run requires the digest of a successful check on this decision")
        self._finish({"type": "run", "id": request_id, "digest": digest}, model)

    def history(self) -> list[dict]:
        """Return recent exchanges without images. Continuous mode keeps 2048 entries or 64 MiB."""
        return copy.deepcopy(self._history)

    def cancel(self) -> None:
        """Detach from a continuous rollout, or request cancellation in assisted/directed mode."""
        if not self._closed and not self._cancelled and (self._current or {}).get("type") != "end":
            self._send({"type": "cancel"})
            self._cancelled = True
            self._current = None
