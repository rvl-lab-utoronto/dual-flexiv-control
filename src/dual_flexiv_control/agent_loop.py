"""Whether an agent is in the loop of a continuous rollout, and the operator's own skill runs.

``<runtime>/agent/loop.json`` holds ``{"agent": true | false}``. A runtime
without the file has the agent in the loop. The control service reads the
switch while a rollout runs (``policy/auto_agent.py``): on, it attaches the
active profile's agent at the next hold; off, it ends that agent and the
rollout keeps holding. With the agent out, a person picks a skill in the Agent
Manager and :func:`run_skill` selects it on the rollout's decision channel, the
same way an agent would. The skill then runs closed loop as its own Python
program; nothing here decides or checks a target.
"""

from __future__ import annotations

import json
from pathlib import Path

from .review_status import private_directory, write_json

FILE = "loop.json"
#: What the decision channel records as the model of a skill a person started.
OPERATOR = "operator"


def path(runtime) -> Path:
    return Path(runtime) / "agent" / FILE


def enabled(runtime) -> bool:
    """True when the agent is in the loop. Raises ValueError for a file that does not say."""
    try:
        data = json.loads(path(runtime).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except (OSError, ValueError) as exc:
        raise ValueError(f"{FILE} cannot be read: {exc}") from None
    if not isinstance(data, dict) or set(data) != {"agent"} or type(data["agent"]) is not bool:
        raise ValueError(f'{FILE} must hold exactly {{"agent": true or false}}')
    return data["agent"]


def switch(runtime, agent: bool) -> None:
    if type(agent) is not bool:
        raise ValueError("agent must be true or false")
    private_directory(Path(runtime) / "agent")
    write_json(path(runtime), {"agent": agent})


def _session():
    try:
        from dfc_policy_client.session import Session
    except ModuleNotFoundError:  # a service started with only this package on its path
        import sys

        sys.path.append(str(Path(__file__).resolve().parents[2] / "clients/dfc_policy_client/src"))
        from dfc_policy_client.session import Session
    return Session


def stop_skill(socket, launch_id: str) -> None:
    """Stop the skill a rollout is running when nobody is attached to it: the rollout then holds.

    Raises ConnectionError when another peer holds the channel (an agent, or a
    skill started with :func:`run_skill`, which is stopped through its own session).
    """
    with _session().attach(socket, model=OPERATOR, launch_id=launch_id) as session:
        session.interrupt()
        session.observe()  # the hold's offer, or the end: the stop was read


def refresh_skills(socket, launch_id: str, timeout_s: float = 20.0) -> dict:
    """Have a holding rollout read its saved skills again; ``{name: revision}`` of what it now offers.

    A rollout makes a new offer for whoever attaches, from the skill bank as it
    is then, so a skill saved after the rollout began is offered at its new
    revision. Raises ConnectionError when another peer holds the channel and
    TimeoutError when the rollout makes no offer within ``timeout_s``.
    """
    with _session().attach(socket, model=OPERATOR, launch_id=launch_id, timeout_s=timeout_s) as session:
        offer = session.observe()
        options = (offer.get("context") or {}).get("options") or {}
        return {name: info.get("revision") for name, info in options.items()
                if isinstance(info, dict) and info.get("designed")}


def run_skill(socket, launch_id: str, skill: str, started=None) -> str:
    """Select ``skill`` on the rollout ``launch_id`` and wait until it returns; how it ended.

    ``started`` is called with the session once the skill is chosen; its
    ``interrupt()`` stops the skill from another thread.

    Stays attached while the skill runs, so no agent can take the rollout in
    the middle of it. Raises ConnectionError when another peer holds the
    channel and ValueError when the rollout does not offer the skill.
    """
    with _session().attach(socket, model=OPERATOR, launch_id=launch_id) as session:
        offer = session.observe()
        if offer["type"] == "end":
            return "The rollout ended before the skill started"
        if skill not in offer["choices"] or skill in ("hold", "resume", "exit"):
            raise ValueError(f"The rollout does not offer {skill!r} now")
        if started:
            started(session)
        reply = session.run(skill, model=OPERATOR)
        if reply["type"] == "end":
            return f"The rollout ended: {reply.get('reason') or 'done'}"[:300]
        context = reply.get("context") or {}
        return str(context.get("check_error") or context.get("reason") or "Skill returned")[:300]
