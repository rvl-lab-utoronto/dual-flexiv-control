"""One Claude conversation for one operator-started rollout."""

from __future__ import annotations

from collections import deque
import json
import time

from dfc_policy_client.session import CONTROL_CHOICES, valid_steps

from .model import ModelError


SYSTEM_PROMPT = (
    "You control a physical robot within a sandboxed environment including safety checks, "
    "constraints, and reliable tools. Your objective is to complete the operator's task. "
    "As of now, your decisions are streaming actions to the robot and controlling its motion.\n"
    "If you choose to, you can inspect live sensor data and skill code without moving. "
    "Sensor data, as well as rig calibration given to you, is authoritative and you should "
    "assume it is correct. "
    "You can create, revise, save and combine skills as needed.\n\n"
    "If a skill fails, investigate and adapt. If you need time to investigate sensors, "
    "Do not hold for extended periods of time. You are welcome to design new skills, custom "
    "motions, or any behaviours you need to assist you in your completion. You can assume "
    "any task the operator gives you is completable with the tools you have been given."
)

_LEGACY_SYSTEM_PROMPT = (
    "You control a physical robot. Complete the operator's task within the stated constraints.\n\n"
    "If a skill fails, investigate and adapt. Keep the robot still whenever you're unsure "
    "whether it's safe to move. If you need operator help, "
    "briefly explain what you observed and what you need."
)


def _tool(name, description, properties, required):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties,
                             "required": required, "additionalProperties": False}}


def _workspace_help(send_images):
    description = (
        "Persistent isolated Python for this rollout. Returns stdout and the last expression. "
        "Read-only streams.names(), streams.last(name, k).data and .t_ns, "
        "streams.image(name, max_age_s=None) for RGB or metric depth. Use the exact name "
        "listed by streams.names(), e.g. streams.image('cam/static/depth') for the "
        "skill camera view 'static/depth'. "
        "Read-only tools.sam3, tools.foundationstereo and tools.foundationstereo_fast "
        "accept uint8 RGB images up to 1280x720. See docs(topic='tools'). "
        "np, parameters and skills are available. Inspect skills.names(), skills.files(), "
        "or use docs for robot APIs when available. No motion. 10 s per cell.")
    if send_images:
        description += " show(rgb) returns one uint8 RGB image."
    return description


def _exit_help(choices):
    if "exit" not in choices:
        return ""
    return (" Choose exit alone to end this episode, discard queued steps and return control "
            "to the operator. Briefly explain why in your response.")


def _design_tools(data, send_images):
    # Signed thinking binds to the tool definitions. Choices change on save
    # and handoff, so expose them in messages and enforce them in _validate_call.
    skill = {"type": "string", "description": "An offered or newly saved skill name."}
    steps = {"type": "array", "items": skill, "minItems": 1, "maxItems": 8}
    return [
        _tool("design", "Save a named skill for this profile without moving. Use a public ASCII "
              "identifier. Supply exactly one of source or steps. Source is a full Python generator "
              "def run(robot) with np, cv2, math, skills and robot.parameters, no imports or workspace "
              "variables. Start at robot.target(side). yield from robot.handoff(reason) pauses for "
              "resume. Steps are offered skills in order, 1 to 8 after expansion, excluding controls. "
              "Edits require the current revision. The saved name is available immediately.",
              {"name": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,63}$"},
               "source": {"type": "string", "description": "Up to 48 KiB UTF-8."}, "steps": steps,
               "summary": {"type": "string", "description": "Up to 512 UTF-8 bytes."},
               "revision": {"type": "integer", "minimum": 0, "description": "Omit for a new skill."}},
              ["name"]),
        _tool("inspect", "Supply either skill to read a saved definition or library source, "
              "or code to run a read-only inspection. " + _workspace_help(send_images),
              {"code": {"type": "string"}, "skill": {"type": "string"}}, []),
        _tool("check", "Test a skill on a frozen observation without moving or authorizing execution. "
              "For a sequence only the first step is tested. Set rows to limit the tested prefix (default 1).",
              {"choice": {"oneOf": [skill, steps]},
               "rows": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 1}}, ["choice"]),
        _tool("choose", "Execute an offered skill or ordered sequence on the rig, or select hold or "
              "resume individually. Sequences allow 1 to 8 expanded steps. Each designed step is "
              "checked against a fresh frozen observation before it starts. A normal return advances "
              "on no status, ok, success or explicit profile success. Failure stops the sequence. "
              "A handoff pauses it, and resume continues the skill and remaining steps."
              + _exit_help(data["choices"]),
              {"choice": {"oneOf": [{"type": "string"}, steps]}}, ["choice"]),
    ]


def _tools(data, send_images):
    available = data.get("tools", [])
    if "design" in available:
        tools = _design_tools(data, send_images)
        if "docs" in available:
            tools.insert(2, _tool("docs", "Get public robot and sandbox API documentation. "
                "Omit topic to list groups. Pass a group such as tools (inspect), robot.tools (skills), robot.planning, "
                "robot.kinematics or streams to list members, or a name like robot.tools.sam3 "
                "to read its signature and documentation. No tool source.",
                {"topic": {"type": "string"}}, []))
        return tools
    tools = [_tool("choose", "Select an offered skill, hold, or resume a suspended skill."
                   + _exit_help(data["choices"]),
                   {"choice": {"type": "string", "enum": data["choices"]}}, ["choice"])]
    if "python" in available:
        tools.append(_tool("python", _workspace_help(send_images), {"code": {"type": "string"}}, ["code"]))
    if "check" in available:
        tools.append(_tool(
            "check", "Test a new Python generator def run(robot) on a frozen observation, "
            "without motion. A separate process supplies np, cv2, math, skills and "
            "robot.parameters. No imports or workspace variables. Start at robot.target(side). "
            "yield from robot.handoff(reason) suspends the generator. Each check replaces "
            "the previous one. rows limits the test prefix (default 1).",
            {"source": {"type": "string"}, "rows": {"type": "integer", "minimum": 1,
                                                     "maximum": 10000}}, ["source"]))
    if "check" in available and "run" in available:
        tools.append(_tool("run", "Execute the last successfully checked program from this "
                           "checkpoint on the rig. Replaces a suspended skill.", {}, []))
    return tools


def _validate_call(name, args, data):
    """Validate the model interface before forwarding a design-capable offer."""
    choices = data["choices"]
    if name == "docs":
        if args.keys() - {"topic"} or not isinstance(args.get("topic", ""), str):
            raise ValueError("docs accepts only an optional topic name")
    elif name == "inspect":
        if (set(args) not in ({"skill"}, {"code"})
                or not all(isinstance(v, str) and v.strip() for v in args.values())):
            raise ValueError("inspect requires either skill or code")
    elif name == "design":
        key = args.get("name")
        if (not isinstance(key, str) or not key.isascii() or not key.isidentifier()
                or key.startswith("_") or len(key) > 64 or key in CONTROL_CHOICES):
            raise ValueError("design requires a public ASCII identifier of up to 64 characters")
        if (args.keys() - {"name", "summary", "revision", "source", "steps"}
                or ("source" in args) == ("steps" in args)):
            raise ValueError("design requires a name and exactly one of source or steps")
        if "steps" in args and not valid_steps(args["steps"], choices):
            raise ValueError("steps must contain 1 to 8 offered skill names")
        if "source" in args and (not isinstance(args["source"], str) or not args["source"].strip()
                                 or len(args["source"].encode()) > 48 << 10):
            raise ValueError("source must be a nonempty program of at most 48 KiB")
        summary = args.get("summary", "")
        if not isinstance(summary, str) or len(summary.encode()) > 512:
            raise ValueError("summary must be a string of at most 512 UTF-8 bytes")
        current = data["context"].get("options", {}).get(key, {}).get("revision")
        if key in choices and current is None:
            raise ValueError("a library skill cannot be edited")
        if current is not None and (type(args.get("revision")) is not int or args["revision"] != current):
            raise ValueError(f"editing {key} requires revision {current}")
        if current is None and (type(args.get("revision", 0)) is not int or args.get("revision", 0) != 0):
            raise ValueError("omit revision when saving a new skill")
    else:
        choice = args.get("choice")
        if name == "check":
            rows = args.get("rows", 1)
            if (args.keys() - {"choice", "rows"} or type(rows) is not int or not 1 <= rows <= 10000
                    or choice in CONTROL_CHOICES):
                raise ValueError("check requires a skill or sequence and optional rows from 1 to 10000")
        elif set(args) != {"choice"}:
            raise ValueError("choose requires only choice")
        if choice not in choices and not valid_steps(choice, choices):
            raise ValueError("choice must be offered or contain 1 to 8 offered skill names")


def _text(data):
    return {"type": "text", "text": json.dumps(data, allow_nan=False, ensure_ascii=False)}


def _image(data):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def _checkpoint(data, send_images):
    context = data["context"]
    prompt = {"task": context.get("task", data["question"]), "choices": data["choices"],
              "skills": context.get("options", {})}
    if context.get("skill"):
        prompt.update(last_skill=context["skill"], result=context.get("reason"))
        if context.get("results"):
            prompt["results"] = context["results"]
    if context.get("remaining"):
        prompt["remaining"] = context["remaining"]
    if "check_error" in context:
        prompt["check_error"] = context["check_error"]
    images = data.get("images", {}) if send_images else {}
    if images:
        prompt["image_order"] = list(images)
    return [_text(prompt), *(_image(image) for image in images.values())]


def _remaining(deadline):
    timeout = (deadline - time.monotonic_ns()) / 1e9
    if timeout <= 0:
        raise TimeoutError("decision expired")
    return timeout


class Conversation:
    """Replay complete exchanges, retaining signed blocks while their prefix is intact."""

    def __init__(self, client, model, send_images, *, transcript=None):
        self.client, self.model, self.send_images = client, model, send_images
        self.transcript = transcript
        self.history = deque()
        self._prefix = None
        self._unsigned_turns = 0
        self.text_size = self.total_size = 0
        self.run_id = None

    def _remember(self, checkpoint, content, results):
        if self.transcript and results:
            self.transcript.result(results[0])
        turn = (checkpoint, content, results)
        size = len(json.dumps(turn, default=lambda block: block.model_dump(mode="json")))
        blocks = [*checkpoint, *(b for r in results for b in r["content"])]
        images = sum(len(b["source"]["data"]) for b in blocks if b["type"] == "image")
        self.history.append((turn, size - images, size))
        self.text_size += size - images
        self.total_size += size
        while (len(self.history) > 48 or self.text_size > 256_000 or self.total_size > 6 << 20):
            _, text, total = self.history.popleft()
            self._prefix = None
            self.text_size -= text
            self.total_size -= total

    def _messages(self, checkpoint, current, tools):
        # Trimming changes the prefix even when the new first prompt looks
        # identical. Keep the transcript intact and omit stale signatures only
        # on replay. New turns are signed against the new prefix.
        first = current
        if self.history:
            (prompt, _, _), _, _ = self.history[0]
            first = prompt or current[:1]
        prefix = (tools, first)
        if prefix != self._prefix:
            self._unsigned_turns = len(self.history)
            self._prefix = prefix
        messages = []
        pending = []
        for index, ((prompt, content, results), _, _) in enumerate(self.history):
            if index < self._unsigned_turns:
                content = [b for b in content if b.type not in ("thinking", "redacted_thinking")]
            # After trimming, the oldest exchange can start midway through
            # a checkpoint. Restore the task in the first user message.
            messages.append({"role": "user", "content": pending + prompt or current[:1]})
            messages.append({"role": "assistant", "content": content})
            pending = results
        messages.append({"role": "user", "content": pending + checkpoint or current})
        return messages

    def _reply(self, tools, messages, deadline):
        # Older servers may offer only a choice among existing skills.
        design = any(tool["name"] == "design" for tool in tools)
        system = SYSTEM_PROMPT if design else _LEGACY_SYSTEM_PROMPT
        try:
            response = self.client.messages.create(
                model=self.model, system=system, messages=messages, tools=tools, max_tokens=4096,
                thinking={"type": "adaptive", "display": "summarized"},
                tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                timeout=_remaining(deadline))
        except Exception as exc:
            if self.transcript:
                self.transcript.failure(exc)
            if isinstance(exc, TimeoutError) or time.monotonic_ns() >= deadline:
                raise TimeoutError("decision expired") from None
            # SDK exceptions can echo provider credentials or tool data.
            raise ModelError(f"decision request failed ({type(exc).__name__})") from None
        _remaining(deadline)
        return response

    def _result(self, call, result):
        result = dict(result)
        image = result.pop("image", None)
        if image and not self.send_images:
            result["image_omitted"] = True
        content = [_text(result)]
        if image and self.send_images:
            content.append(_image(image))
        return {"type": "tool_result", "tool_use_id": call.id, "content": content,
                "is_error": bool(result.get("error") or result.get("ok") is False)}

    def respond(self, request):
        """Work within this offer until an explicit terminal choice, silence or expiry."""
        data = request.data
        if self.run_id is not None and self.run_id != data["run_id"]:
            raise ModelError("conversation cannot move between rollouts")
        self.run_id = data["run_id"]
        if self.transcript:
            self.transcript.begin(self.run_id, data["id"])
        deadline = time.monotonic_ns() + int(data["timeout_s"] * 1e9)
        deadline = min(deadline, data.get("deadline_ns", deadline))
        current = checkpoint = _checkpoint(data, self.send_images)
        designs = "design" in data.get("tools", [])
        digest = None
        model = f"anthropic:{self.model}"
        while True:
            # Saving a design updates this same offer's choices and revisions in the SDK.
            tools = _tools(data, self.send_images)
            available = {tool["name"] for tool in tools}
            reply = self._reply(tools, self._messages(checkpoint, current, tools), deadline)
            calls = [block for block in reply.content if block.type == "tool_use"]
            if reply.stop_reason == "end_turn" and not calls:
                # Plain text never implies an action. Leave this offer unanswered.
                self._remember(checkpoint, reply.content, [])
                request.discard()
                return None
            if reply.stop_reason != "tool_use" or len(calls) != 1:
                raise ModelError("expected a single complete tool call")
            call, selected = calls[0], None
            name, args = call.name, call.input
            if name == "check":
                digest = None
            try:
                if not isinstance(name, str) or name not in available or not isinstance(args, dict):
                    raise ValueError("tool is unavailable or arguments are malformed")
                if designs:
                    _validate_call(name, args, data)
                if name == "choose":
                    if not designs and (set(args) != {"choice"} or args["choice"] not in data["choices"]):
                        raise ValueError("choose requires one offered choice")
                    _remaining(deadline)
                    request.respond(args["choice"], model=model)
                    selected = args["choice"]
                    result = {"submitted": selected}
                elif name == "run":
                    if args or not digest:
                        raise ValueError("run takes no arguments and requires a successful check here")
                    _remaining(deadline)
                    request.run_program(digest, model=model)
                    selected = "run"
                    result = {"submitted": selected, "digest": digest}
                elif designs:
                    result = request.tool(name, **args)
                else:
                    if (name == "python" and set(args) != {"code"}
                            or name == "check" and set(args) not in ({"source"}, {"source", "rows"})):
                        raise ValueError("invalid tool arguments")
                    result = request.tool(name, **args)
                    if name == "check" and result.get("ok") is True and not result.get("error"):
                        digest = result["digest"]
            except ValueError as exc:
                result = {"error": str(exc)[:500]}
            except TimeoutError:
                expired = self._result(call, {"error": "offer expired"})
                self._remember(checkpoint, reply.content, [expired])
                raise
            self._remember(checkpoint, reply.content, [self._result(call, result)])
            if selected:
                return selected
            checkpoint = []
