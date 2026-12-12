"""An agent layer for dual-flexiv-control.

A model writes a ``run(robot)`` program for a task, the program is checked
offline, a person starts an eval run to execute it through the streaming policy
client, and the model revises it from the result. This package is a separate
program: the control service never imports it.
"""

from .model import ClaudeModel, ModelError, Reply, ScriptedModel

__all__ = ["Agent", "Outcome", "ClaudeModel", "ScriptedModel", "ModelError", "Reply"]


def __getattr__(name):
    # Attaching to a session needs only the decision client and selected model SDK.
    if name in ("Agent", "Outcome"):
        from . import loop

        return getattr(loop, name)
    raise AttributeError(name)
