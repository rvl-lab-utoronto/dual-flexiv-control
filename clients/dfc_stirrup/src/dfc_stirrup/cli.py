"""Attach stock Stirrup to one operator-started DFC launch. A choice can cause motion."""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from dfc_policy_client.declarations import DECLARATION_SCHEMA
from dfc_policy_client.instructions import read_prompt
from dfc_policy_client.session import Session, valid_steps
from pydantic import BaseModel, ConfigDict, Field
from stirrup import (
    Agent,
    ImageContentBlock,
    Tool,
    ToolResult,
    UserMessage,
    tool_call_blocks,
)
from stirrup.utils.logging import AgentLogger

from .trace import Trace


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Inspect(Params):
    """Read skill source and declaration by skill name OR run code in the isolated read-only Python workspace.
    Use np, robot.q(side), robot.sensors, tools, parameters, skills. Import cv2 if needed.
    """

    skill: str | None = None
    code: str | None = None
    declaration_only: bool | None = Field(default=None, description="With skill, omit source and steps.")


class Docs(Params):
    """List documented Robot SDK topics or read a topic and its declaration."""

    topic: str | None = None


class Source(Params):
    """Read a public SDK implementation by exact API topic."""

    topic: str


class Design(Params):
    """Save a complete Python generator def run(robot) or a list of skill names.
    Include a declaration for new skills. Supply the current revision on updates.
    Same-kind changes inherit the authored declaration unless replaced.
    Source has np, cv2, math, skills and robot.target(side). No imports or workspace variables.
    """

    name: str
    source: str | None = None
    steps: list[str] | None = None
    summary: str | None = None
    declaration: dict | None = Field(default=None, json_schema_extra={"anyOf": [DECLARATION_SCHEMA, {"type": "null"}]})
    revision: int | None = None


class CheckWiring(Params):
    """Compare one declared output and input by SDK topic or skill:name. No execution or value transfer."""

    producer: str
    output: str
    consumer: str
    input: str


class Check(Params):
    """Check a saved skill or sequence on a frozen snapshot. No contact dynamics or motion."""

    choice: str | list[str]
    rows: int = Field(default=1, ge=1, le=10000)


class Simulate(Params):
    """Preview an offline scene, or simulate a saved choice or draft source. No motion."""

    choice: str | None = None
    source: str | None = None
    simulation: str | None = None
    revision: int | None = None
    rows: int | None = None
    blocks: list[list[float]] | None = None


class Replay(Params):
    """List replay availability or inspect camera frames from a previous attempt."""

    camera: str | None = None
    attempt: int | None = None
    timestamps_s: list[float] | None = None
    start_s: float | None = None
    end_s: float | None = None
    count: int | None = None


class Choose(Params):
    """Finish this decision by selecting one offered choice or ordered skill sequence.
    Call alone. This executes on the rig. Select hold when uncertain if offered.
    Never assume simulation confirms safety.
    """

    choice: str | list[str]


TOOLS = {
    "inspect": Inspect,
    "docs": Docs,
    "source": Source,
    "design": Design,
    "check_wiring": CheckWiring,
    "check": Check,
    "simulate": Simulate,
    "replay": Replay,
}


def _tool(request, name, schema, images):
    def execute(params):
        try:
            result = dict(request.tool(name, **params.model_dump(exclude_none=True)))
        except ValueError as exc:
            return ToolResult(content=str(exc), success=False)
        image = result.pop("image", None)
        # Stirrup's Responses client requires a string even for a single text block.
        if image and not images:
            result["image_omitted"] = True
        content = json.dumps(result, allow_nan=False)
        if images and image:
            content = [content, ImageContentBlock(data=image)]
        return ToolResult(
            content=content, success=not result.get("error") and result.get("ok") is not False
        )

    return Tool(name=name, parameters=schema, description=schema.__doc__, executor=execute)


def _tool_images(model, images):
    # Responses supports checkpoint images, but Stirrup 0.2.2 can only send
    # text back for function_call_output.
    return images and model.startswith("stirrup:anthropic:")


def _allowed(data, choice):
    if isinstance(choice, list):
        return "compose" in data.get("tools", []) and valid_steps(choice, data["choices"])
    return choice != "exit" and choice in data["choices"]


def _finish(request):
    def validate(params):
        if not _allowed(request.data, params.choice):
            return ToolResult(content="Select an offered choice.", success=False)
        # A finish callback may be part of a multi-call turn. Dispatch only after
        # the stock loop returns and the entire final turn has been validated.
        return ToolResult(content="Choice recorded.")

    return Tool(name="choose", parameters=Choose, description=Choose.__doc__, executor=validate)


async def respond(request, client, model, *, system_prompt, images=False, turns=32, trace=None):
    data = request.data
    now = time.monotonic_ns()
    deadline = min(now + int(data["timeout_s"] * 1e9), data.get("deadline_ns", 2**63))
    if deadline <= now:
        raise TimeoutError("expired decision")
    offered = (
        data.get("tools", [])
        if data.get("mode") == "continuous" and not (data.get("shadow") or data.get("notify"))
        else []
    )
    tool_images = _tool_images(model, images)
    tools = [
        _tool(request, name, schema, tool_images)
        for name, schema in TOOLS.items()
        if name in offered and (tool_images or name != "replay")
    ]
    context = {k: v for k, v in data["context"].items() if k not in ("memories", "simulation_coders")}
    views = data["images"] if images else {}
    prompt = {
        "question": data["question"],
        "context": context,
        "image_order": list(views),
        "choices": [c for c in data["choices"] if c != "exit"],
    }
    if not prompt["choices"]:
        request.discard()
        return
    content = [json.dumps(prompt, allow_nan=False), *(ImageContentBlock(data=v) for v in views.values())]
    agent = Agent(
        client=client,
        name="dfc-stirrup",
        tools=tools,
        finish_tool=_finish(request),
        max_turns=turns,
        run_sync_in_thread=False,
        logger=AgentLogger(show_spinner=False, level=logging.ERROR),
    )
    async with asyncio.timeout((deadline - time.monotonic_ns()) / 1e9):
        async with agent.session(cache_on_interrupt=False, clear_cache_on_success=False) as session:
            # Stirrup 0.2.2 prepends its own instructions to the system_prompt argument.
            # Customize this session alone so the dashboard text reaches the model verbatim.
            session._build_system_prompt = lambda: system_prompt
            answer, history, _ = await session.run([UserMessage(content=content)])
    if answer is None:
        request.discard()
        if trace:
            trace.record(data["id"], history, None)
        return
    final = next(m for m in reversed(history[-1]) if m.role == "assistant")
    calls = tool_call_blocks(final.blocks)
    if len(calls) != 1 or calls[0].name != "choose" or not _allowed(request.data, answer.choice):
        raise ValueError("ambiguous final decision")
    pairs = json.loads(calls[0].arguments, object_pairs_hook=list)
    if pairs != [("choice", answer.choice)]:
        raise ValueError("ambiguous choice arguments")
    if time.monotonic_ns() >= deadline:
        raise TimeoutError("expired decision")
    request.respond(answer.choice, model=model)
    if trace:
        trace.record(data["id"], history, answer.choice)


class ConfigurationError(ValueError):
    """Local diagnostics that contain no remote data."""


def _client(args):
    provider, _, name = args.model.partition(":")
    if not name or provider not in ("openai", "anthropic"):
        raise ConfigurationError("expected openai:<model> or anthropic:<model>")
    key = os.environ.get(provider.upper() + "_API_KEY")
    if not key:
        raise ConfigurationError(f"missing {provider.upper()}_API_KEY")
    if provider == "openai":
        from stirrup.clients.open_responses_client import OpenResponsesClient

        return OpenResponsesClient(
            model=name,
            api_key=key,
            context_window_tokens=args.context_tokens,
            encrypted_reasoning=True,
            kwargs={"parallel_tool_calls": False},
        )
    from stirrup.clients.litellm_client import LiteLLMClient

    return LiteLLMClient(model=f"anthropic/{name}", api_key=key, context_window_tokens=args.context_tokens)


async def attach(args):
    try:
        system = read_prompt(args.socket.parent)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from None
    client = _client(args)
    model = "stirrup:" + args.model
    output = Trace(args.trajectory, args.launch_id, args.model) if args.trajectory else nullcontext()
    with (
        output as trace,
        Session.attach(
            args.socket,
            model=model,
            launch_id=args.launch_id,
            replay=_tool_images(model, args.send_images),
        ) as session,
    ):
        for request in session.events():
            if request.data.get("notify") and request.data["choices"] == ["ack"]:
                request.respond("ack", model="local")
                continue
            try:
                await respond(
                    request, client, model, system_prompt=system, images=args.send_images,
                    turns=args.turns, trace=trace
                )
            except TimeoutError:
                request.discard()
                print("Decision expired", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dfc-stirrup", description=__doc__)
    parser.add_argument("--socket", type=Path, required=True, help="decision socket for the target runtime")
    parser.add_argument("--launch-id", required=True, help="attach to this launch only")
    parser.add_argument("--model", required=True, help="openai:<model> or anthropic:<model>")
    parser.add_argument(
        "--send-images",
        action="store_true",
        help="send checkpoint images, plus tool images and replay on Anthropic",
    )
    parser.add_argument("--turns", type=int, default=32, help="maximum turns per checkpoint")
    parser.add_argument("--context-tokens", type=int, required=True, help="model context window")
    parser.add_argument(
        "--trajectory", type=Path, help="new ATIF v2 summary file, omitting text and images"
    )
    args = parser.parse_args(argv)
    if not args.launch_id.strip() or args.turns < 1 or args.context_tokens <= 64000:
        parser.error("expected launch ID, positive turns and context above the 64k output budget")
    try:
        asyncio.run(attach(args))
    except ConfigurationError as exc:
        parser.error(str(exc))
    except Exception as exc:  # noqa: BLE001
        # Provider exceptions may include private data. Never retry a submitted choice.
        print(f"Stirrup stopped ({type(exc).__name__})", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
