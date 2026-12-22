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
import re
import sys
import time
import uuid
from collections import deque
from collections.abc import Iterator
from threading import TIMEOUT_MAX
from typing import Literal
from urllib.parse import quote

from websockets.exceptions import ConnectionClosed, WebSocketException
from websockets.sync.client import unix_connect

from .declarations import normalize, validate_wiring
from .protocol import ProtocolError

_CONTINUOUS_HISTORY_ENTRIES = 2048
_CONTINUOUS_HISTORY_BYTES = 64 << 20
CONTROL_CHOICES = ("hold", "resume", "exit")
SIMULATION_LIBRARY_TOOLS = ("list_simulations", "inspect_simulation", "save_simulation", "simulation_job")
SIMULATION_TOOLS = ("simulate", *SIMULATION_LIBRARY_TOOLS, "develop_simulation")
DECISION_TOOLS = ("python", "check", "design", "inspect", "docs", "source", "remember", "recall", "replay",
                  "experiments", "skill_bank", "check_wiring", *SIMULATION_TOOLS)
EXPERIMENT_AXIS_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"
REPLAY_CAMERA_PATTERN = r"^cam/[A-Za-z0-9_-]{1,64}/[A-Za-z0-9_-]{1,64}$"
SIMULATION_NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,63}$"
SIMULATION_FILE_PATTERN = r"^[A-Za-z][A-Za-z0-9_]{0,62}\.(py|json|txt|xml|obj|csv)$"
# ASCII-escaped JSON can take up to six bytes per byte of simulator project text.
MAX_SIMULATION_REPLY_BYTES = 2 << 20


def reply_limit(reply: dict) -> int:
    if (reply.get("type") == "tool"
            and reply.get("name") in ("save_simulation", "develop_simulation", "simulate")):
        return MAX_SIMULATION_REPLY_BYTES
    return 64 << 10


def valid_steps(steps, choices) -> bool:
    """Only named skills may appear in a sequence. Controls are standalone replies."""
    return (isinstance(steps, list) and 1 <= len(steps) <= 8
            and all(isinstance(step, str) and step not in CONTROL_CHOICES and step in choices
                    for step in steps))


def validate_source_request(args: dict) -> None:
    """Accept a dotted topic such as robot.arm().action, never a filesystem path."""
    topic = args.get("topic")
    if (set(args) != {"topic"} or not isinstance(topic, str)
            or not all(part.removesuffix("()").isidentifier() for part in topic.split("."))):
        raise ValueError("source requires a single nonempty API topic name")


def validate_replay(args: dict) -> None:
    """Request metadata or up to eight frames from this launch's camera history."""
    fields = {"camera", "attempt", "timestamps_s", "start_s", "end_s", "count"}
    if not isinstance(args, dict) or args.keys() - fields:
        raise ValueError("replay accepts only camera, attempt, timestamps_s, start_s, end_s and count")
    if "camera" in args and (not isinstance(args["camera"], str)
                             or not re.fullmatch(REPLAY_CAMERA_PATTERN, args["camera"])):
        raise ValueError("camera must be a stream name such as cam/static/left")
    if "attempt" in args and (type(args["attempt"]) is not int or args["attempt"] < 1):
        raise ValueError("attempt must be a positive integer")

    def seconds(value):
        return type(value) in (int, float) and 0 <= value <= sys.float_info.max

    if "timestamps_s" in args:
        stamps = args["timestamps_s"]
        if args.keys() & {"start_s", "end_s", "count"}:
            raise ValueError("timestamps_s cannot be combined with start_s, end_s or count")
        if not isinstance(stamps, list) or not 1 <= len(stamps) <= 8 or not all(map(seconds, stamps)):
            raise ValueError("timestamps_s requires 1 to 8 finite nonnegative times in seconds")
    elif "start_s" in args or "end_s" in args:
        start, end = args.get("start_s"), args.get("end_s")
        if not seconds(start) or not seconds(end) or end < start:
            raise ValueError("supply finite times with 0 <= start_s <= end_s")
    elif "count" in args and "attempt" not in args:
        raise ValueError("count requires an attempt or a time range")
    if "count" in args and (type(args["count"]) is not int or not 1 <= args["count"] <= 8):
        raise ValueError("count must be an integer from 1 to 8")


def validate_skill_bank(args: dict) -> None:
    """Search metadata or open one profile-qualified definition."""
    if "profile" in args and (not isinstance(args["profile"], str)
                              or not re.fullmatch(r"[A-Za-z0-9_]{1,128}", args["profile"])):
        raise ValueError("skill_bank requires a valid profile name")
    if "skill" in args:
        if ("profile" not in args or args.keys() - {"profile", "skill", "revision", "declaration_only"}
                or type(args.get("declaration_only", False)) is not bool
                or not isinstance(args["skill"], str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", args["skill"])):
            raise ValueError("skill_bank lookup requires profile and skill, with optional revision and declaration_only")
        if "revision" in args and (type(args["revision"]) is not int or not 1 <= args["revision"] <= 256):
            raise ValueError("skill_bank revision must be an integer from 1 to 256")
        return
    if args.keys() - {"query", "profile", "offset"}:
        raise ValueError("skill_bank search accepts only query, profile and offset")
    if "query" in args and (not isinstance(args["query"], str) or not args["query"].strip()
                            or len(args["query"]) > 120):
        raise ValueError("skill_bank query must be 1 to 120 characters")
    if "offset" in args and (type(args["offset"]) is not int or not 0 <= args["offset"] <= 2**31 - 1):
        raise ValueError("skill_bank offset must be a nonnegative integer")


def validate_experiments(args: dict) -> None:
    """List scoped results or open a single returned launch ID."""
    if "launch_id" in args:
        launch = args["launch_id"]
        if set(args) != {"launch_id"} or not isinstance(launch, str) or not re.fullmatch("[0-9a-f]{32}", launch):
            raise ValueError("experiments requires a single launch_id from the index for a full review")
        return
    if args.keys() - {"query", "episode", "axis", "score", "offset"}:
        raise ValueError("unknown experiments filter")
    if "query" in args and (not isinstance(args["query"], str) or not args["query"].strip()
                            or len(args["query"]) > 120):
        raise ValueError("experiments query must be 1 to 120 characters")
    for key in ("episode", "offset"):
        if key in args and (type(args[key]) is not int or not 0 <= args[key] <= 2**31 - 1):
            raise ValueError(f"experiments {key} must be a nonnegative integer")
    if "axis" in args or "score" in args:
        if (not isinstance(args.get("axis"), str) or not re.fullmatch(EXPERIMENT_AXIS_PATTERN, args["axis"])
                or type(args.get("score")) not in (int, float) or not 0 <= args["score"] <= sys.float_info.max):
            raise ValueError("experiments requires both a grade axis and a nonnegative score")


def validate_recall(args: dict) -> None:
    """Only explicit note names. The connection determines the scope."""
    keys = args.get("keys") if isinstance(args, dict) else None
    if (not isinstance(keys, list) or set(args) != {"keys"} or not 1 <= len(keys) <= 17
            or not all(isinstance(k, str) and (k == "system.last_failure"
                       or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", k)) for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("recall requires a list of distinct keys from memory_index")


def validate_memory(args: dict) -> None:
    """A short, explicitly named note, scoped by the server to the active profile."""
    if not isinstance(args, dict) or set(args) != {"key", "text"}:
        raise ValueError("remember requires only key and text")
    key, text = args["key"], args["text"]
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", key):
        raise ValueError("memory key must start with a letter and use up to 64 ASCII letters, digits or _")
    if not isinstance(text, str) or not text.strip() or len(text.encode()) > 1024:
        raise ValueError("memory text must be nonblank and at most 1024 UTF-8 bytes")


def _validate_project(name, args):
    if not isinstance(name, str) or not re.fullmatch(SIMULATION_NAME_PATTERN, name):
        raise ValueError("simulation name must start with a letter and use up to 64 ASCII letters, digits or _")
    if "revision" in args and (type(args["revision"]) is not int or not 1 <= args["revision"] <= 2**63 - 1):
        raise ValueError("simulation revision must be a positive integer")


def _validate_filename(filename):
    if not isinstance(filename, str) or not re.fullmatch(SIMULATION_FILE_PATTERN, filename):
        raise ValueError("use a flat simulation filename with extension py, json, txt, xml, obj or csv")


def validate_simulation_files(files: dict) -> None:
    """Bound the entire text project before sending it to storage or the isolated worker."""
    if not isinstance(files, dict) or "simulator.py" not in files or len(files) > 32:
        raise ValueError("supply up to 32 files including simulator.py")
    size = 0
    for filename, text in files.items():
        _validate_filename(filename)
        if not isinstance(text, str) or "\0" in text or (filename == "simulator.py" and not text.strip()):
            raise ValueError("simulation files must contain text and simulator.py must be nonblank")
        size += len(text.encode())
    if size > 256 << 10:
        raise ValueError("simulation project exceeds 256 KiB")


def validate_simulation(args: dict, choices=None) -> None:
    """Validate a scene preview or one offline skill trial on either side of the socket."""
    if (not isinstance(args, dict)
            or args.keys() - {"simulation", "revision", "choice", "source", "blocks", "rows"}):
        raise ValueError("simulate accepts only simulation, revision, choice, source, blocks and rows")
    if "simulation" in args or "revision" in args:
        _validate_project(args.get("simulation"), args)
    if "choice" in args and "source" in args:
        raise ValueError("simulate accepts at most one of choice or source")
    if "choice" in args:
        choice = args["choice"]
        if (not isinstance(choice, str) or not choice.strip() or choice in CONTROL_CHOICES
                or (choices is not None and choice not in choices)):
            raise ValueError("simulate choice must be one offered skill name")
    if "source" in args:
        source = args["source"]
        if not isinstance(source, str) or not source.strip() or len(source.encode()) > 48 << 10:
            raise ValueError("simulate source must be a nonempty program up to 48 KiB")
    rows = args.get("rows", 10000)
    if type(rows) is not int or not 1 <= rows <= 10000:
        raise ValueError("simulate rows must be an integer from 1 to 10000")
    blocks = args.get("blocks", [])
    if not isinstance(blocks, list) or len(blocks) > 64:
        raise ValueError("simulate blocks must be an array of up to 64 block poses")
    for pose in blocks:
        # Check representability before converting arbitrarily large JSON integers to floats.
        if (not isinstance(pose, list) or len(pose) not in (4, 7)
                or not all(type(v) in (int, float) and abs(v) <= sys.float_info.max for v in pose)):
            raise ValueError("each simulated block needs finite [u,v,h_center,yaw_rad] or [u,v,h_center,qw,qx,qy,qz]")


def validate_simulation_call(tool: str, args: dict, offer: dict) -> None:
    """Apply the same operation and capability checks to model, SDK and wire requests."""
    if not isinstance(args, dict):
        raise ValueError("expected an object of tool arguments")
    context = offer["context"]
    if tool == "simulate":
        validate_simulation(args, offer["choices"])
        if "simulation" in args and "list_simulations" not in offer["tools"]:
            raise ValueError("saved simulations are unavailable for this decision")
        if "simulation" not in args and context.get("simulation_default", "jenga") is None:
            raise ValueError("select a saved simulation by name on this profile")
        return
    if tool == "list_simulations":
        if args:
            raise ValueError("list_simulations takes no arguments")
        return
    if tool == "simulation_job":
        job_id, wait = args.get("job_id"), args.get("wait_s", 0)
        if (args.keys() - {"job_id", "wait_s"} or not isinstance(job_id, str)
                or not re.fullmatch(r"[0-9a-f]{32}", job_id) or type(wait) is not int or not 0 <= wait <= 15):
            raise ValueError("simulation_job requires a job_id and optional integer wait_s from 0 to 15")
        return
    _validate_project(args.get("name"), args)
    extra = args.keys() - {"name", "revision"}
    if tool == "inspect_simulation":
        if extra - {"filename"}:
            raise ValueError("inspect_simulation accepts name and optional revision and filename")
        if "filename" in args:
            _validate_filename(args["filename"])
    elif tool == "save_simulation":
        summary = args.get("summary")
        if not isinstance(summary, str) or not summary.strip() or len(summary.encode()) > 4096:
            raise ValueError("save_simulation requires a nonblank summary up to 4096 UTF-8 bytes")
        if extra == {"summary", "files"}:
            validate_simulation_files(args["files"])
        elif extra == {"summary", "template"} and args["template"] in ("jenga", "empty"):
            return
        elif extra == {"summary", "template", "blocks"} and args["template"] == "jenga":
            validate_simulation({"blocks": args["blocks"]})
        else:
            raise ValueError("save_simulation requires files or a template with optional Jenga blocks")
    elif tool == "develop_simulation":
        agent, instruction = args.get("agent"), args.get("instruction")
        if agent not in ("codex", "fable") or agent not in context.get("simulation_coders", ()):
            raise ValueError("select an offered simulation coding agent")
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction.encode()) > 8192:
            raise ValueError("supply a nonblank instruction up to 8192 UTF-8 bytes")
        if "template" in args and ("revision" in args or args["template"] not in ("jenga", "empty")):
            raise ValueError("template must be jenga or empty and is only for new simulations")
        trial = extra - {"agent", "instruction", "template"}
        if trial - {"choice", "source", "blocks", "rows"}:
            raise ValueError("unexpected develop_simulation argument")
        validate_simulation({k: args[k] for k in trial}, offer["choices"])
    else:
        raise ValueError("unknown simulation tool")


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
        """Use an offered tool, including saving a note, while this decision is pending."""
        if tool_name is None:
            tool_name = kwargs.pop("name", None)  # Legacy tool(name="python", ...).
        result = self._session._tool(self._id, tool_name, kwargs)
        if tool_name == "design" and result.get("ok") is True and not result.get("error"):
            self.data.update(self._session.observe())
        return result

    def run_program(self, digest: str, *, model: str | None = None) -> None:
        """Select the last successful check on this offer. The host rechecks the digest."""
        self._session._run_program(self._id, digest, model)

    def wait_for_update(self, timeout_s: float) -> bool:
        """Wait without replying. False means the local wait timed out.

        On True, discard this decision and continue events() to consume the
        replacement or end. Waiting never extends the server's deadline.
        """
        return self._session._wait_for_update(self._id, timeout_s)

    def discard(self) -> None:
        """Leave the request unanswered. Continuous rollouts hold and offer a fresh choice."""
        self._session._pending(self._id)
        self._session._current = None


class Session:
    """Synchronous client for one execution session. Never starts a run."""

    @classmethod
    def attach(cls, socket_path: str | os.PathLike, *, timeout_s: float | None = None,
               model: str | None = None, launch_id: str | None = None, memories: bool | Literal["indexed"] = False,
               replay: bool = False) -> Session:
        """Connect once. Opt in to profile notes or temporary camera replay separately."""
        if timeout_s is not None and not 0 < timeout_s <= TIMEOUT_MAX:
            raise ValueError("timeout_s must be positive and finite")
        if model is not None and (not isinstance(model, str) or not model):
            raise ValueError("model must be a nonempty string")
        if launch_id is not None and (not isinstance(launch_id, str) or not launch_id):
            raise ValueError("launch_id must be a nonempty string")
        if not isinstance(memories, bool) and memories != "indexed":
            raise ValueError("memories must be a boolean or 'indexed'")
        if not isinstance(replay, bool):
            raise ValueError("replay must be a boolean")
        headers = {}
        if model:
            headers["X-DFC-Agent-Model"] = quote(model[:150])
        if launch_id:
            headers["X-DFC-Launch-Id"] = quote(launch_id)
        if memories:
            headers["X-DFC-Agent-Memories"] = "1"
            if memories == "indexed":
                headers["X-DFC-Memory-Index"] = "1"
        if replay:
            headers["X-DFC-Agent-Replay"] = "1"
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
            entry = {k: v for k, v in self._current.items() if k != "images"}
            if entry["type"] == "decision" and entry.get("mode") == "continuous":
                entry["context"] = {k: v for k, v in entry["context"].items() if k != "memories"}
            self._remember(entry)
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

    def interrupt(self) -> None:
        """Ask a continuous rollout to stop the skill it is running and hold where it is.

        May be called from another thread while ``run`` waits for the skill to return.
        The rollout stays active and makes a new offer once it holds.
        """
        try:
            self._ws.send(json.dumps({"type": "interrupt"}))
        except ConnectionClosed as exc:
            raise ConnectionError("skill session disconnected before reply") from exc

    def _send(self, reply: dict, *, shadow: bool = False) -> None:
        raw = json.dumps(reply, allow_nan=False)
        limit = reply_limit(reply)
        if len(raw) > limit:
            raise ValueError(f"skill session reply exceeds {limit // 1024} KiB")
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

    def _wait_for_update(self, request_id: str, timeout_s: float) -> bool:
        self._pending(request_id)
        if type(timeout_s) not in (int, float) or not 0 < timeout_s <= TIMEOUT_MAX:
            raise ValueError("timeout_s must be positive and finite")
        if self._queued is None:
            try:
                self._queued = self._receive(timeout_s=timeout_s)
            except TimeoutError:
                return False
            except (ProtocolError, ConnectionError):
                self.close()
                raise
        return True

    def _respond(self, request_id: str, choice: str | list[str], model: str | None) -> None:
        current = self._pending(request_id)
        if self._queued is not None:
            raise TimeoutError("decision expired")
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
        if name not in DECISION_TOOLS:
            raise ValueError(f"expected one of {', '.join(DECISION_TOOLS)}")
        timeout = self._require_tool(request_id, name)
        if name == "check_wiring":
            validate_wiring(args)
        if name == "design" and "declaration" in args:
            normalize(args["declaration"])
        if name == "source":
            validate_source_request(args)
        if name == "remember":
            validate_memory(args)
        if name == "recall":
            validate_recall(args)
        if name == "experiments":
            validate_experiments(args)
        if name == "skill_bank":
            validate_skill_bank(args)
        if name == "replay":
            validate_replay(args)
        if name in SIMULATION_TOOLS:
            validate_simulation_call(name, args, self._current)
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
