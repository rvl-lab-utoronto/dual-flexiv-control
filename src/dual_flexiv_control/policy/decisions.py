"""Decision points authored by the skill, independent of model and transport."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Decision:
    question: str
    choices: list[str]
    context: dict
    images: dict
    timeout_s: float
    default: str
    notify: bool = False


class Agent:
    """Optional collaborator for a generator policy at a stationary checkpoint."""

    def __init__(self, mode="off"):
        self.mode = mode

    @property
    def enabled(self):
        return self.mode != "off"

    def choose(self, question, choices, *, context=None, images=None, timeout_s=10, default="abort"):
        """Yield a bounded choice. The caller must check scene preconditions again afterwards."""
        options = list(choices)
        if (not isinstance(question, str) or not question or isinstance(choices, str)
                or not all(isinstance(c, str) and c for c in options)
                or len(options) != len(set(options)) or default not in options
                or not 0 < timeout_s <= 120):
            raise ValueError("choose needs a question, distinct choices including the default "
                             "and a timeout of at most 120 seconds")
        if not self.enabled:
            return default
        return (yield Decision(question, options, context or {}, images or {}, timeout_s, default))

    def notify(self, message, *, context=None, images=None):
        """Send a nonblocking observation. The response cannot affect the skill."""
        if self.enabled:
            yield Decision(message, ["ack"], context or {}, images or {}, 10, "ack", True)

    def compose(self, steps, *, max_steps, context=None, images=None, timeout_s=10):
        """Select bounded, reviewed generator calls. Only offer steps safe at this boundary.

        steps is a callable returning {name: zero-argument generator factory}. Recompute it
        after every decision to discard options which expired while the agent was thinking.
        """
        if self.mode != "directed" or not isinstance(max_steps, int) or not 1 <= max_steps <= 100:
            raise RuntimeError("composition requires directed mode and 1..100 steps")
        history = []
        for _ in range(max_steps):
            offered = steps()
            if not offered:
                break
            if "finish" in offered or "abort" in offered:
                raise ValueError("finish and abort are reserved")
            choice = yield from self.choose(
                "Select the next step, finish or abort", [*offered, "finish", "abort"],
                context={"state": context() if context else {}, "history": history},
                images=images() if images else {}, timeout_s=timeout_s)
            if choice == "finish":
                break
            if choice == "abort":
                raise RuntimeError("agent composition aborted")
            current = steps()
            if choice not in current:
                raise RuntimeError("step no longer available after refreshing the observation")
            result = yield from current[choice]()
            history.append({"step": choice, "result": result})
        return history
