"""Answer an operator-started skill's decision requests over its local socket."""

from __future__ import annotations

import argparse
import json
import os
import select
import stat
import sys
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from dfc_policy_client.instructions import read_prompt

from .model import ModelError
from .registry import PERSISTENT_MODELS, load_registry


def _anthropic(client, model, system, text, images, schema, timeout):
    content = [{"type": "text", "text": text}]
    for image in images:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg", "data": image}})
    response = client.messages.create(
        model=model, system=system, messages=[{"role": "user", "content": content}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
        max_tokens=4096, timeout=timeout,
    )
    if response.stop_reason != "end_turn":
        raise ModelError("Anthropic did not complete the decision")
    return "".join(block.text for block in response.content if block.type == "text")


def _openai(client, model, system, text, images, schema, timeout):
    content = [{"type": "input_text", "text": text}]
    for image in images:
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"})
    response = client.responses.create(
        model=model, instructions=system, input=[{"role": "user", "content": content}],
        text={"format": {"type": "json_schema", "name": "decision", "strict": True,
                         "schema": schema}},
        max_output_tokens=4096, timeout=timeout, store=False,
    )
    if response.status != "completed":
        raise ModelError("OpenAI did not complete the decision")
    return response.output_text


def _human(text, images, schema, timeout):
    print(text, flush=True)
    print("Enter one choice > ", end="", flush=True)
    if not select.select([sys.stdin], [], [], timeout)[0]:
        raise TimeoutError("decision expired")
    return json.dumps({"choice": sys.stdin.readline().strip()})


def _local_openai_key():
    """Only the bundled Astra agents can use this operator-managed credential."""
    path = Path.home() / ".config/dfc/openai.key"
    try:
        for entry, check in ((path.parent, stat.S_ISDIR), (path, stat.S_ISREG)):
            info = entry.lstat()
            if not check(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ModelError("DFC requires a private OpenAI key file and directory")
        return path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeError):
        raise ModelError("cannot read the local DFC OpenAI key") from None


@contextmanager
def _backend(spec: str, api_key_env: str | None = None, *, transcript=None, bundled=False):
    if spec == "human":
        yield _human, None
        return
    provider, _, model = spec.partition(":")
    if provider not in ("anthropic", "openai") or not model.strip():
        raise ModelError("use human, anthropic:<model> or openai:<model>")
    credentials = {}
    if api_key_env is not None:
        # A custom registry always requires its own environment variable.
        key = os.environ.get(api_key_env)
        if (bundled and provider == "openai" and api_key_env == "OPENAI_API_KEY"
                and key is None and spec in PERSISTENT_MODELS):
            key = _local_openai_key()
            credentials["base_url"] = "https://api.openai.com/v1"
        key = (key or "").strip()
        if not key:
            raise ModelError(f"missing {api_key_env} in the agent environment")
        credentials["api_key"] = key
    try:
        if provider == "anthropic":
            import anthropic
            from anthropic import Anthropic as Client
            adapter = _anthropic
            if transcript and hasattr(anthropic, "DefaultHttpxClient"):
                credentials["http_client"] = anthropic.DefaultHttpxClient(event_hooks={
                    "request": [transcript.request], "response": [transcript.response]})
        else:
            from openai import OpenAI as Client
            adapter = _openai
    except ImportError as exc:
        raise ModelError(f"install the {provider} SDK in the agent environment") from exc
    try:
        client = Client(max_retries=0, **credentials)
    except Exception as exc:
        raise ModelError(f"cannot configure {provider} ({type(exc).__name__})") from None
    with client:
        yield partial(adapter, client, model), client


def _choose(backend, data: dict, send_images: bool) -> str:
    deadline = time.monotonic_ns() + int(data["timeout_s"] * 1e9)
    if "deadline_ns" in data:
        deadline = min(deadline, data["deadline_ns"])
    images = data.get("images", {}) if send_images else {}
    context = data["context"]
    if (data.get("mode") == "continuous" and backend is not _human
            and "task" in context and "options" in context):
        # The response schema already asks for one choice. Leave the full
        # telemetry and operator-facing question in the local inspector.
        prompt = {"task": context["task"], "choices": data["choices"],
                  "skills": context["options"]}
        if context.get("skill"):
            prompt.update(last_skill=context["skill"], result=context.get("reason"))
    else:
        prompt = {"question": data["question"], "choices": data["choices"], "context": context}
    if images:
        prompt["image_order"] = list(images)
    text = json.dumps(prompt, allow_nan=False)
    schema = {"type": "object", "additionalProperties": False, "required": ["choice"],
              "properties": {"choice": {"type": "string", "enum": data["choices"]}}}
    remaining = (deadline - time.monotonic_ns()) / 1e9
    if remaining <= 0:
        raise TimeoutError("decision expired")
    try:
        raw = backend(text, images.values(), schema, remaining)
    except (ModelError, TimeoutError):
        raise
    except Exception as exc:
        if time.monotonic_ns() >= deadline:
            raise TimeoutError("decision expired") from None
        # A provider's exception can echo request data or credentials.
        raise ModelError(f"decision request failed ({type(exc).__name__})") from None
    try:
        # Preserve duplicate keys so an ambiguous reply cannot select the last choice.
        answer = json.loads(raw, object_pairs_hook=tuple)
    except (TypeError, ValueError) as exc:
        raise ModelError("invalid decision JSON") from exc
    if time.monotonic_ns() >= deadline:
        raise TimeoutError("decision expired")
    if isinstance(answer, tuple) and len(answer) == 1:
        key, choice = answer[0]
        if key == "choice" and choice in data["choices"]:
            return choice
    raise ModelError("the response must select exactly one offered choice")


def main(argv=None) -> int:
    from dfc_policy_client.session import Session

    parser = argparse.ArgumentParser(prog="dfc-agent attach", description=__doc__)
    runtime = Path(os.environ.get("DFC_RUNTIME_DIR", "runtime"))
    parser.add_argument("--socket", type=Path, default=runtime / "agent/agent.sock",
                        help="local session socket path (default: %(default)s)")
    parser.add_argument("--launch-id", help="attach only to this active rollout")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", default="human",
                           help="human (default), anthropic:<model> or openai:<model>. Remote "
                                "providers receive the question, offered choices and context.")
    selection.add_argument("--agent", help="decision agent alias from the registry")
    parser.add_argument("--registry", type=Path, help="YAML file replacing the bundled agent registry")
    parser.add_argument("--send-images", action="store_true",
                        help="send checkpoint images and Python show() output to the provider, "
                             "and enable recording replay for Opus and Astra")
    parser.add_argument("--sysid-outbox", type=Path, metavar="PATH",
                        help="let Opus or Astra queue local offline force replay requests in this directory")
    parser.add_argument("--design-reviewer", type=Path, metavar="PATH",
                        help="path to scripts/dfc-reflect to enable on-demand Codex design advice")
    args = parser.parse_args(argv)
    if args.registry is not None and args.agent is None:
        parser.error("--registry requires --agent")
    try:
        spec, api_key_env = args.model, None
        if args.agent is not None:
            agent = load_registry(args.registry).get(args.agent)
            if agent is None:
                raise ModelError(f"unknown agent alias {args.agent!r}")
            spec, api_key_env = agent.spec, agent.api_key_env
        persistent = spec in PERSISTENT_MODELS
        if args.sysid_outbox is not None and not persistent:
            raise ModelError("--sysid-outbox requires an Opus or Astra decision agent")
        if args.design_reviewer is not None and not persistent:
            raise ModelError("--design-reviewer requires an Opus or Astra decision agent")
        launch = {"launch_id": args.launch_id} if args.launch_id is not None else {}
        socket = args.socket.expanduser()
        system = read_prompt(socket.parent) if spec != "human" else None
        transcript = None
        if persistent:
            from .transcript import Transcript

            transcript = Transcript(socket)
            launch["memories"] = "indexed"
            if args.send_images:
                launch["replay"] = True
        with _backend(spec, api_key_env, transcript=transcript,
                      bundled=args.registry is None) as (backend, client), Session.attach(
                socket, model=spec, **launch) as session:
            if system is not None:
                backend = partial(backend, system)
            conversation = None
            if persistent:
                from .persistent import Conversation

                # Retry transient provider failures only. Local tools and robot
                # commands are outside the SDK's retry loop.
                outbox = args.sysid_outbox.expanduser() if args.sysid_outbox else None
                provider, _, model = spec.partition(":")
                conversation = Conversation(client.with_options(max_retries=2), model,
                                            args.send_images, provider=provider,
                                            transcript=transcript, sysid_outbox=outbox,
                                            design_reviewer=(args.design_reviewer.expanduser().absolute()
                                                             if args.design_reviewer else None),
                                            system_prompt=system)
            for request in session.events():
                if request.data.get("notify") is True and request.data["choices"] == ["ack"]:
                    # An informational event needs no remote inference or operator input.
                    print(json.dumps(request.data["question"]), flush=True)
                    request.respond("ack", model="local")
                    continue
                try:
                    if (conversation and request.data.get("mode") == "continuous"
                            and not request.data.get("shadow") and not request.data.get("notify")):
                        choice = conversation.respond(request)
                        if choice:
                            print(f"{request.data['id']} selected {choice}", flush=True)
                        continue
                    choice = _choose(backend, request.data, args.send_images and spec != "human")
                except TimeoutError:
                    # Stay attached. The host owns the deadline and may ask again.
                    request.discard()
                    print(f"{request.data['id']} timed out", file=sys.stderr)
                    continue
                request.respond(choice, model=spec)
                print(f"{request.data['id']} selected {choice}", flush=True)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[dfc-agent] stopped: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0
