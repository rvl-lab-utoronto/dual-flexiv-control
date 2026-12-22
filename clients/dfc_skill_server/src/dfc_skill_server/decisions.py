"""One model-independent, local decision channel per operator-started episode."""

from __future__ import annotations

import base64
from collections import deque
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
import uuid
from urllib.parse import unquote

from websockets.exceptions import ConnectionClosed
from websockets.sync.server import unix_serve

from dfc_policy_client.declarations import SCHEMA, normalize, validate_inspect, validate_wiring
from dfc_policy_client.session import (
    CONTROL_CHOICES,
    DECISION_TOOLS,
    MAX_SIMULATION_REPLY_BYTES,
    SIMULATION_LIBRARY_TOOLS,
    SIMULATION_TOOLS,
    reply_limit,
    update_design_offer,
    valid_steps,
    validate_experiments,
    validate_memory,
    validate_recall,
    validate_replay,
    validate_simulation_call,
    validate_skill_bank,
    validate_source_request,
)

from .execute import jsonable
from .timeouts import timeout_setting

log = logging.getLogger(__name__)
_MAX_EVENT_BYTES = 8 << 20
_MAX_LOG_BYTES = 64 << 20
_MAX_EVENTS = 1024


_INSPECTION_FIELDS = (
    "id", "run_id", "question", "choices", "context", "timeout_s", "default",
    "notify", "shadow", "t_ns", "deadline_ns", "status", "selected", "reply", "model", "latency_ms",
    "tools", "tool_calls", "digest",
)


@dataclass
class _Pending:
    """Transient RPC data lives outside the report. Only one call can be outstanding."""

    record: dict
    ready: threading.Event = field(default_factory=threading.Event)
    call: dict | None = None
    checked: str | None = None


def _invoke(tool, call, offer, commit_guard):
    """Validate nonterminal requests against the current offer."""
    name, args = call["name"], call.get("arguments")
    if not isinstance(args, dict):
        return {"error": "expected an object of tool arguments"}
    try:
        if name == "check_wiring":
            try:
                validate_wiring(args)
            except ValueError as exc:
                return {"error": str(exc)}
        elif name == "docs":
            if args.keys() - {"topic"} or not isinstance(args.get("topic", ""), str):
                return {"error": "docs accepts only an optional topic name"}
        elif name == "replay":
            try:
                validate_replay(args)
            except ValueError as exc:
                return {"error": str(exc)}
        elif name in ("source", "remember", "recall", "experiments", "skill_bank") or name in SIMULATION_TOOLS:
            try:
                if name == "source":
                    validate_source_request(args)
                elif name == "remember":
                    validate_memory(args)
                elif name == "recall":
                    validate_recall(args)
                elif name == "experiments":
                    validate_experiments(args)
                elif name == "skill_bank":
                    validate_skill_bank(args)
                else:
                    validate_simulation_call(name, args, offer)
            except ValueError as exc:
                return {"error": str(exc)}
        elif name == "inspect":
            try:
                validate_inspect(args)
            except ValueError as exc:
                return {"error": str(exc)}
        elif name == "design":
            if "declaration" in args:
                try:
                    normalize(args["declaration"])
                except ValueError as exc:
                    return {"error": str(exc)}
            if (args.keys() - {"name", "summary", "revision", "source", "steps", "declaration"}
                    or not isinstance(args.get("name"), str) or not args["name"].strip()
                    or args["name"] in CONTROL_CHOICES or ("source" in args) == ("steps" in args)
                    or ("summary" in args and not isinstance(args["summary"], str))
                    or ("revision" in args and type(args["revision"]) is not int)):
                return {"error": "design requires a skill name and either source or steps"}
            if "steps" in args and not valid_steps(args["steps"], offer["choices"]):
                return {"error": "design requires 1 to 8 offered skill names"}
        elif name == "python":
            if set(args) != {"code"} or not isinstance(args["code"], str):
                return {"error": "python requires code"}
        elif name == "check":
            rows = args.get("rows", 1)
            if (args.keys() - {"source", "choice", "rows"} or ("source" in args) == ("choice" in args)
                    or type(rows) is not int or not 1 <= rows <= 10000):
                return {"error": "check requires source or choice and 1 to 10000 rows"}
            if "choice" in args:
                choice = args["choice"]
                steps = [choice] if isinstance(choice, str) else choice
                if "compose" not in offer["tools"] or not valid_steps(steps, offer["choices"]):
                    return {"error": "check requires 1 to 8 offered skill names"}
        else:
            return {"error": "unknown tool"}
        if name in ("design", "check") and "source" in args:
            source = args["source"]
            if not isinstance(source, str) or not source.strip() or len(source.encode()) > 48 << 10:
                return {"error": "source must be a nonempty program up to 48 KiB"}
        if name in ("design", "remember", "save_simulation", "develop_simulation"):
            # Only the host supplies this callback. Never put it in the wire request or log.
            result = tool(name, **args, commit_guard=commit_guard)
        else:
            result = tool(name, **args)
        if not isinstance(result, dict):
            return {"error": "invalid tool result"}
        if name == "design":
            result = {key: value for key, value in result.items() if key != "source"}
        if name == "check" and "source" in args and result.get("ok") is True:
            if result.get("digest") != hashlib.sha256(args["source"].encode()).hexdigest():
                return {"error": "check did not identify the submitted source"}
        if len(json.dumps(result, allow_nan=False)) > _MAX_EVENT_BYTES - 1024:
            return {"error": "tool result too large"}
        return result
    except Exception as exc:
        return {"error": f"tool failed ({type(exc).__name__})"}


def request_for(decision):
    """Take a snapshot. The agent never receives a stream or access to the controller."""
    images = {}
    source = decision.images
    items = source.items() if isinstance(source, dict) else enumerate(source)
    for name, rgb in items:
        import cv2

        ok, data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("could not encode decision image")
        images[str(name)] = base64.b64encode(data).decode("ascii")
    return {"question": decision.question, "choices": decision.choices,
            "context": jsonable(decision.context), "images": images,
            "timeout_s": decision.timeout_s, "default": decision.default,
            "notify": decision.notify}


class AgentChannel:
    """One peer at a time. Continuous rollouts can outlive any individual peer."""

    def __init__(self, path, mode, skill):
        self.path = Path(path).expanduser()
        self.mode, self.skill = mode, skill
        self.decision_timeout_s = (timeout_setting("DFC_CAP_DECISION_TIMEOUT_S", 600.0)
                                   if mode == "continuous" else 120.0)
        self.lock = threading.RLock()
        self.peer = self.active = self.server = None
        self.model = None

    def start(self):
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = self.path.parent.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError("the agent socket needs a private directory owned by this user (0700)")
        self.server = unix_serve(self.handle, str(self.path), compression=None,
                                 max_size=MAX_SIMULATION_REPLY_BYTES, close_timeout=1)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        if self.server:
            self.server.shutdown()
            self.path.unlink(missing_ok=True)
            self.server = None

    def metadata(self):
        active = self.active
        model = active.model if active else self.model
        attached = self.peer is not None
        return {"mode": self.mode, "skill": self.skill, "attached": attached,
                "model": model if attached else None}

    def handle(self, ws):
        with self.lock:
            launches = ws.request.headers.get_all("X-DFC-Launch-Id")
            stale = bool(launches) and (
                len(launches) != 1 or self.active is None
                or unquote(launches[0]) != self.active.launch_id)
            busy = self.peer is not None or (self.active is not None and self.mode != "continuous")
            if not stale and not busy:
                names = ws.request.headers.get_all("X-DFC-Agent-Model")
                self.model = unquote(names[0])[:150] if len(names) == 1 else None
                self.peer = ws
                if self.active is not None:
                    self.active.attach(ws)
        if stale or busy:
            ws.close(1008, "rollout is no longer active" if stale
                     else "agent already attached or episode in progress")
            return
        try:
            for raw in ws:
                reply = json.loads(raw)
                size = len(raw.encode() if isinstance(raw, str) else raw)
                if not isinstance(reply, dict) or size > reply_limit(reply):
                    break
                if self.mode == "continuous" and reply.get("type") == "cancel":
                    break  # Detaching leaves the continuous rollout active.
                with self.lock:
                    if self.active is not None and self.peer is ws:
                        self.active.receive(reply)
        except (ValueError, RecursionError, ConnectionClosed):
            pass
        finally:
            with self.lock:
                if self.peer is ws:
                    self.peer = self.model = None
                    if self.active is not None:
                        if self.mode == "continuous":
                            self.active.detach()
                        elif self.mode != "shadow":
                            self.active.cancel.set()

    def begin(self, launch_id, cancel):
        with self.lock:
            if self.peer is None and self.mode not in ("shadow", "continuous"):
                raise RuntimeError("attach the agent before launching this skill")
            self.active = Decisions(self, launch_id, cancel)
            return self.active


class Decisions:
    def __init__(self, channel, launch_id, cancel):
        self.channel, self.launch_id, self.cancel = channel, launch_id, cancel
        self.mode = channel.mode
        self.model = channel.model
        self.log = []
        self._large = set()
        self.pending = {}
        self.logged_bytes = 0
        self._sizes = deque()
        self.ws = self.out = None
        self.memories_enabled = False
        self.indexed_memories = False
        self.replay_enabled = False
        self.selected_peer = None
        self.interrupted = False
        if channel.peer is not None:
            self.attach(channel.peer)

    def attach(self, ws):
        """Called under the channel lock. Each connection has its own sender and queue."""
        self.ws = ws
        self.model = self.channel.model
        self.memories_enabled = ws.request.headers.get_all("X-DFC-Agent-Memories") == ["1"]
        self.indexed_memories = self.memories_enabled and ws.request.headers.get_all("X-DFC-Memory-Index") == ["1"]
        self.replay_enabled = ws.request.headers.get_all("X-DFC-Agent-Replay") == ["1"]
        self.out = queue.Queue(maxsize=8)
        threading.Thread(target=self._send, args=(ws, self.out), daemon=True).start()

    def detach(self):
        """Invalidate the disconnected peer's outstanding offers before allowing reattach."""
        for pending in self.pending.values():
            pending.record["status"] = "disconnected"
            pending.ready.set()
        self.pending.clear()
        if not self.out.full():
            self.out.put_nowait(None)
        self.ws = self.out = None
        self.memories_enabled = False
        self.indexed_memories = False
        self.replay_enabled = False

    def inspection(self):
        """Snapshot mutable replies under the channel lock. Never publish camera payloads."""
        with self.channel.lock:
            model = self.model
            attached = self.ws is not None and self.channel.peer is self.ws
            records = [entry.copy() for entry in self.log]
            large = self._large.copy()
        rows = []
        for record in records:
            row = {k: record[k] for k in _INSPECTION_FIELDS if k in record}
            for field_name in ("tools", "tool_calls", "selected", "reply"):
                if field_name in row:
                    row[field_name] = copy.deepcopy(row[field_name])
            if row["id"] in large:
                # Keep the question and outcome visible even with a huge context.
                row["truncated"] = True
                row["context"] = {}
                row["choices"] = [choice[:100] for choice in row["choices"][:20]]
                row["question"] = row["question"][:1000]
                for field in ("selected", "reply", "default"):
                    if isinstance(row.get(field), str):
                        row[field] = row[field][:150]
            else:
                row["choices"] = row["choices"].copy()
                row["context"] = copy.deepcopy(row["context"])
            rows.append(row)
        return {"agent_model": model, "agent_attached": attached, "decisions": rows}

    def _send(self, ws, out):
        try:
            while (event := out.get()) is not None:
                ws.send(json.dumps(event, allow_nan=False))
                if event["type"] == "end":
                    return
        except Exception:
            with self.channel.lock:
                if self.mode not in ("shadow", "continuous") and self.channel.active is self:
                    self.cancel.set()
        finally:
            ws.close()

    def take_interrupt(self):
        """True once for each stop the attached peer asked for since the last call."""
        with self.channel.lock:
            asked, self.interrupted = self.interrupted, False
            return asked

    def receive(self, reply):
        if reply.get("type") == "interrupt":
            # A person's Stop for the running skill. It can only end motion: the rollout holds.
            self.interrupted = self.mode == "continuous"
            return
        if reply.get("type") == "cancel" and self.mode not in ("shadow", "continuous"):
            self.cancel.set()
            return
        key = reply.get("id")
        kind = reply.get("type")
        if kind not in ("choice", "tool", "run") or not isinstance(key, str):
            return
        item = self.pending.get(key)
        if not item or item.call is not None:
            return
        record = item.record
        now = time.monotonic_ns()
        if kind in ("tool", "run"):
            if (self.mode != "continuous" or not record.get("tools")
                    or self.channel.active is not self or self.cancel.is_set()
                    or now >= record["deadline_ns"]):
                return
            if kind == "tool":
                if reply.get("name") in ("check", "design"):
                    item.checked = None
                call_id = reply.get("call_id")
                if (not isinstance(call_id, str) or not 0 < len(call_id) <= 64
                        or reply.get("name") not in DECISION_TOOLS
                        or reply.get("name") not in record["tools"]):
                    return
                item.call = reply
                item.ready.set()
                return
        self.pending.pop(key)
        choice = reply.get("choice")
        if kind == "run":
            accepted = item.checked is not None and reply.get("digest") == item.checked
            choice = "run"
            if accepted:
                record["digest"] = item.checked
        elif isinstance(choice, list):
            accepted = "compose" in record.get("tools", ()) and valid_steps(choice, record["choices"])
        else:
            accepted = choice in record["choices"]
        status = "late" if now >= record["deadline_ns"] else ("accepted" if accepted else "invalid")
        record.update(status=status, latency_ms=(now - record["t_ns"]) / 1e6,
                      model=str(reply.get("model", self.model or "unknown"))[:150])
        # Older peers may identify themselves only in a reply. A local notification
        # acknowledgement doesn't identify the agent making actual decisions.
        if not self.channel.model and not record.get("notify") and reply.get("model"):
            self.model = record["model"]
        if status == "accepted":
            record["reply"] = choice
        item.ready.set()

    def wait_for_skill(self, request, stopped, *, tool=None, designs=False,
                       source_enabled=False, simulate_enabled=False, skill_bank=False,
                       simulation_library=False, simulation_coders=()) -> str | list[str] | dict | None:
        """Hold until a peer explicitly selects an offered skill, or the host stops.

        A callable request builds a fresh snapshot for each connected peer and
        each retry. Every offer has a fresh id and deadline. Silence, including
        a dropped connection, never implicitly authorizes another attempt.
        """
        if self.mode != "continuous":
            raise RuntimeError("skill replacement requires continuous mode")
        retry_at = 0
        while self.channel.active is self and not self.cancel.is_set() and not stopped():
            peer = self.ws
            if peer is not None and time.monotonic() >= retry_at:
                try:
                    snapshot = request() if callable(request) else request
                    offer = {**snapshot, "mode": "continuous", "notify": False, "default": None}
                    choice = self.ask(offer, stopped, peer=peer, tool=tool, designs=designs,
                                      source_enabled=source_enabled, simulate_enabled=simulate_enabled,
                                      skill_bank=skill_bank,
                                      simulation_library=simulation_library, simulation_coders=simulation_coders)
                except Exception:
                    # A perception or serialization failure cannot authorize motion.
                    log.exception("Could not prepare skill offer. Continuing to hold")
                    retry_at = time.monotonic() + 1 if callable(request) else float("inf")
                else:
                    if choice is not None:
                        # The peer may have detached after its accepted reply
                        # left pending. A replacement cannot inherit the choice.
                        self.selected_peer = peer
                        return choice
            self.cancel.wait(0.05)  # Pace re-offers and remain interruptible without a peer.
        return None

    def ask(self, request, stopped, *, peer=None, tool=None, designs=False, source_enabled=False,
            simulate_enabled=False, simulation_library=False, simulation_coders=(), skill_bank=False):
        """Only the policy generator waits. The independent host sender keeps running."""
        now = time.monotonic_ns()
        key = uuid.uuid4().hex
        continuous = self.mode == "continuous"
        shadow = self.mode == "shadow" or request.get("notify", False)
        timeout = float(request["timeout_s"])
        choices = request["choices"]
        if (not isinstance(choices, list) or not choices
                or not all(isinstance(c, str) and c for c in choices) or len(set(choices)) != len(choices)
                or not isinstance(request["context"], dict) or not isinstance(request["images"], dict)
                or not isinstance(request["question"], str) or not request["question"]
                or not 0 < timeout <= self.channel.decision_timeout_s
                or (continuous and (shadow or request["default"] is not None))
                or (not continuous and request["default"] not in choices)):
            raise ValueError("invalid decision bounds")
        frame = {**request, "type": "decision", "run_id": self.launch_id, "id": key,
                 "shadow": shadow, "t_ns": now, "deadline_ns": now + int(timeout * 1e9)}
        for field_name in ("tools", "digest", "tool_calls", "reply"):
            frame.pop(field_name, None)
        if continuous and tool is not None:
            frame["tools"] = ["python", "check", "run"]
            if designs:
                frame["declaration_schema"] = SCHEMA
                frame["tools"].extend(["design", "inspect", "docs", "compose", "check_wiring"])
                if self.replay_enabled and frame["context"].get("replay"):
                    frame["tools"].append("replay")
                if self.memories_enabled:
                    frame["tools"].append("remember")
                    if self.indexed_memories:
                        frame["tools"].extend(["recall", "experiments"])
                        if skill_bank:
                            frame["tools"].append("skill_bank")
                if source_enabled:
                    frame["tools"].append("source")
                if simulate_enabled or simulation_library:
                    frame["tools"].append("simulate")
                if simulation_library:
                    frame["tools"].extend(SIMULATION_LIBRARY_TOOLS)
                    # The listener can start or expire between offers on one rollout.
                    enabled = frame["context"].get("simulation_coders", simulation_coders)
                    coders = [name for name in ("codex", "fable") if name in enabled]
                    frame["context"] = {**frame["context"], "simulation_coders": coders}
                    frame["context"].setdefault("simulation_default", "jenga" if simulate_enabled else None)
                    if coders:
                        frame["tools"].append("develop_simulation")
        if continuous:
            frame["mode"] = "continuous"
            if peer is None:
                peer = self.ws
        size = len(json.dumps(frame, allow_nan=False))
        if size > _MAX_EVENT_BYTES or (not continuous and (
                self.logged_bytes + size > _MAX_LOG_BYTES or len(self.log) >= _MAX_EVENTS)):
            if shadow:
                return frame["default"]
            raise ValueError("decision exceeds the per-event or per-episode budget")
        record = {**frame, "status": "pending", "selected": frame["default"]}
        if continuous and "memories" in frame["context"]:
            # Keep the notes on the opted-in peer's wire only. The report and
            # public inspection history both use this redacted record.
            record["context"] = {k: v for k, v in frame["context"].items() if k != "memories"}
            size -= len(json.dumps(frame["context"]["memories"]))
            if "remember" not in frame.get("tools", ()):
                frame["context"] = record["context"]
        text_size = size - sum(len(image) for image in request["images"].values()
                               if isinstance(image, str))
        pending = _Pending(record)
        with self.channel.lock:
            if continuous:
                if (self.channel.active is not self or self.ws is not peer
                        or self.cancel.is_set() or stopped()):
                    return None
                # Re-offers can continue indefinitely. Retain a bounded, recent history.
                while self.log and (
                        self.logged_bytes + size > _MAX_LOG_BYTES or len(self.log) >= _MAX_EVENTS):
                    self.logged_bytes -= self._sizes.popleft()
                    self._large.discard(self.log.pop(0)["id"])
                self._sizes.append(size)
            self.logged_bytes += size
            if text_size > 4096:
                self._large.add(key)
            self.log.append(record)
            if self.ws is None or self.out.full():
                record["status"] = "unavailable"
                if not shadow and not continuous:
                    raise RuntimeError("agent unavailable")
                return frame["default"]
            self.pending[key] = pending
            self.out.put_nowait(frame)
        if shadow:
            return frame["default"]

        def current():
            # Called under the channel lock for this offer's tool requests.
            return (self.pending.get(key) is pending and self.channel.active is self
                    and self.ws is peer and not stopped() and not self.cancel.is_set()
                    and time.monotonic_ns() < frame["deadline_ns"])

        @contextmanager
        def guard_commit():
            # SQLite has already acquired its locks. Serialize the final commit with detach/end.
            with self.channel.lock:
                if not current():
                    raise ValueError("decision offer is no longer active")
                yield

        while not stopped() and not self.cancel.is_set() and time.monotonic_ns() < frame["deadline_ns"]:
            if not pending.ready.wait(0.02):
                continue
            with self.channel.lock:
                call = pending.call
                if not call or not current():
                    break
            # Tool computation and waits for SQLite must leave the receiver free to detach.
            started = time.monotonic_ns()
            result = _invoke(tool, call, record, guard_commit)
            with self.channel.lock:
                finished = time.monotonic_ns()
                if not current():
                    break
                name, args = call["name"], call.get("arguments")
                ok = not result.get("error") and result.get("ok", name in ("python", "inspect")) is True
                if name == "design" and ok:
                    try:
                        update_design_offer(record, args["name"], result)
                    except (RuntimeError, TypeError, ValueError):
                        ok = False
                        result = {"error": "invalid design metadata"}
                trace = {"name": name, "latency_ms": (finished - started) / 1e6,
                         "status": "ok" if ok else "error"}
                if name == "check" and ok and "source" in args:
                    pending.checked = trace["digest"] = result["digest"]
                if name == "check" and isinstance(args, dict) and "choice" in args:
                    if isinstance(result.get("checked"), str):
                        trace["skill"] = result["checked"][:150]
                    if type(result.get("rows")) is int:
                        trace["rows"] = result["rows"]
                    if type(result.get("recheck_rows")) is int:
                        trace["recheck_rows"] = result["recheck_rows"]
                    if isinstance(result.get("stage"), str):
                        trace["stage"] = result["stage"][:100]
                if name == "design" and ok:
                    trace.update(skill=result["name"], revision=result["revision"], digest=result["digest"])
                if name == "skill_bank" and ok and "skill" in args:
                    trace.update(profile=args["profile"], skill=args["skill"], revision=result["revision"])
                record["tool_calls"] = [*record.get("tool_calls", [])[-19:], trace]
                pending.call = None
                pending.ready.clear()
                if self.out.full():
                    record["status"] = "unavailable"
                    break
                self.out.put_nowait({"type": "tool_result", "id": key, "run_id": self.launch_id,
                                     "call_id": call["call_id"], "result": result})
        with self.channel.lock:
            self.pending.pop(key, None)
            if self.cancel.is_set() or stopped() or self.channel.active is not self:
                record["status"] = "cancelled"
                if continuous:
                    return None
                raise RuntimeError("agent decision cancelled")
            if record["status"] == "pending":
                record["status"] = "timeout"
            record["selected"] = record.get("reply", frame["default"])
            if record.get("digest"):
                return {"digest": record["digest"]}
            return record["selected"]

    def end(self, reason, results=None):
        with self.channel.lock:
            for pending in self.pending.values():
                pending.record["status"] = "unanswered"
                pending.ready.set()
            self.pending.clear()
            self.channel.peer = self.channel.active = self.channel.model = None
            if self.ws:
                try:
                    frame = {"type": "end", "run_id": self.launch_id, "reason": reason}
                    if results is not None and len(json.dumps(results)) < 4 << 20:
                        frame["results"] = results
                    self.out.put_nowait(frame)
                except queue.Full:
                    self.ws.close()
