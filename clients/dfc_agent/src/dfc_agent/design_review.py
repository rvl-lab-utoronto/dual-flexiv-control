"""A single, explicitly requested design consultation, independent of episode grades."""

import hashlib
import json
import subprocess
import time

from .reflection_transcript import acting_tool_descriptions

QUESTION_LIMIT = 2000
EVIDENCE_LIMIT = 8000
ADVICE_LIMIT = 4000
MAX_TIMEOUT = 90


def _skill(request, name):
    data = request.data
    option = data["context"].get("options", {}).get(name, {})
    revision = option.get("revision")
    if ("inspect" not in data["tools"] or name not in data["choices"]
            or type(revision) is not int or not option.get("digest")):
        raise ValueError("Select a saved skill from the current offer or omit skill.")
    record = request.tool("inspect", skill=name)
    if (record.get("ok") is not True or record.get("error") or record.get("name") != name
            or record.get("revision") != revision or record.get("digest") != option["digest"]):
        raise ValueError("Could not verify the offered skill revision.")
    skill = {"name": name, "revision": revision}
    if "steps" in option:
        if record.get("steps") != option["steps"]:
            raise ValueError("Skill steps changed.")
        skill["steps"] = option["steps"]
    else:
        source = record.get("source")
        if not isinstance(source, str) or hashlib.sha256(source.encode()).hexdigest() != option["digest"]:
            raise ValueError("Skill source changed.")
        skill["source"] = source
    return skill


def request_review(reviewer, request, args, deadline, *, tools):
    limits = {"question": QUESTION_LIMIT, "evidence": EVIDENCE_LIMIT, "skill": 128}
    if ("question" not in args or args.keys() - limits.keys()
            or any(not isinstance(v, str) or not v.strip() or len(v) > limits[k] for k, v in args.items())):
        raise ValueError("Provide a focused question and optionally a saved skill name and brief evidence.")
    data = request.data
    context = {"task": data["context"].get("task", data["question"]),
               "question": args["question"], "acting_tools": acting_tool_descriptions(tools)}
    if "evidence" in args:
        context["designer_evidence"] = args["evidence"]
    if "skill" in args:
        context["skill"] = _skill(request, args["skill"])

    # Keep time for the worker to start and the designer to respond on the same offer.
    timeout = min(MAX_TIMEOUT, int((deadline - time.monotonic_ns()) / 1e9) - 15)
    if timeout < 1:
        raise ValueError("Too little time for a review on this decision.")
    try:
        result = subprocess.run(
            [str(reviewer), "--codex", "--design", str(timeout)],
            input=json.dumps(context, allow_nan=False).encode(), timeout=timeout + 5,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        reply = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise ValueError("Design review timed out.") from None
    except (OSError, subprocess.CalledProcessError, ValueError, RecursionError):
        raise ValueError("Design review unavailable. Check the local reviewer and Codex login.") from None
    advice = reply.get("advice") if isinstance(reply, dict) else None
    if not isinstance(advice, str) or not advice.strip() or len(advice) > ADVICE_LIMIT:
        raise ValueError("Invalid design review response.")
    answer = {"advice": advice.strip()}
    if "skill" in context:
        answer.update(skill=args["skill"], revision=context["skill"]["revision"])
    return answer
