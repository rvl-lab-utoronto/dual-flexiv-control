"""Answer an operator-started skill's decision requests over its local socket."""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from .model import ModelError


def _anthropic(client, model, text, images, schema, timeout):
    content = [{"type": "text", "text": text}]
    for image in images:
        content.append({"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg", "data": image}})
    response = client.messages.create(
        model=model, messages=[{"role": "user", "content": content}],
        output_config={"format": {"type": "json_schema", "schema": schema}},
        max_tokens=4096, timeout=timeout,
    )
    if response.stop_reason != "end_turn":
        raise ModelError("Anthropic did not complete the decision")
    return "".join(block.text for block in response.content if block.type == "text")


def _openai(client, model, text, images, schema, timeout):
    content = [{"type": "input_text", "text": text}]
    for image in images:
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{image}"})
    response = client.responses.create(
        model=model, input=[{"role": "user", "content": content}],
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


@contextmanager
def _backend(spec: str, api_key_env: str | None = None, *, transcript=None):
    if spec == "human":
        yield _human, None
        return
    provider, _, model = spec.partition(":")
    if provider not in ("anthropic", "openai") or not model.strip():
        raise ModelError("use human, anthropic:<model> or openai:<model>")
    credentials = {}
    if api_key_env is not None:
        # Never fall back to another account if a registry credential is missing.
        key = os.environ.get(api_key_env, "").strip()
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
                        help="also send checkpoint images and Python show() output to the provider")
    args = parser.parse_args(argv)
    if args.registry is not None and args.agent is None:
        parser.error("--registry requires --agent")
    try:
        spec, api_key_env = args.model, None
        if args.agent is not None:
            from .registry import load_registry

            agent = load_registry(args.registry).get(args.agent)
            if agent is None:
                raise ModelError(f"unknown agent alias {args.agent!r}")
            spec, api_key_env = agent.spec, agent.api_key_env
        launch = {"launch_id": args.launch_id} if args.launch_id is not None else {}
        transcript = None
        if spec == "anthropic:claude-opus-5-5":
            from .transcript import Transcript

            transcript = Transcript(args.socket.expanduser())
        with _backend(spec, api_key_env, transcript=transcript) as (backend, client), Session.attach(
                args.socket.expanduser(), model=spec, **launch) as session:
            conversation = None
            if spec == "anthropic:claude-opus-5-5":
                from .persistent import Conversation

                conversation = Conversation(client, spec.partition(":")[2], args.send_images,
                                            transcript=transcript)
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
