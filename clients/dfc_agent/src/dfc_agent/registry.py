"""Resolve decision-agent aliases without loading any credentials."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import yaml

from .model import ModelError


# Only these model IDs opt in to continuous tools and scoped memories.
PERSISTENT_MODELS = (
    "anthropic:claude-opus-5-5",
    "openai:gpt-6-astra",
    "openai:gpt-6.2-astra",
    "openai:gpt-6.3-astra",
)


@dataclass(frozen=True)
class Agent:
    provider: str
    model: str
    api_key_env: str

    @property
    def spec(self) -> str:
        return f"{self.provider}:{self.model}"


class _RegistryLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        # A duplicate alias or field could silently change provider or account.
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ModelError("duplicate key in agent registry")
        return mapping


def load_registry(path: Path | None = None) -> dict[str, Agent]:
    """Read the packaged registry or a complete local replacement."""
    source = path.expanduser() if path is not None else files("dfc_agent").joinpath("agents.yaml")
    try:
        document = yaml.load(source.read_text(encoding="utf-8"), Loader=_RegistryLoader)
    except (yaml.YAMLError, ValueError, TypeError, OverflowError):
        # Parser diagnostics include excerpts of the file, which may contain secrets.
        raise ModelError("invalid YAML in agent registry") from None
    if not isinstance(document, dict) or document.keys() != {"agents"}:
        raise ModelError("agent registry must contain an agents mapping")
    entries = document["agents"]
    if not isinstance(entries, dict) or not entries:
        raise ModelError("agent registry must define at least one agent")
    agents = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ModelError("invalid agent alias")
        if not isinstance(entry, dict) or entry.keys() != {"provider", "model", "api_key_env"}:
            raise ModelError("each agent requires exactly provider, model and api_key_env")
        agent = Agent(**entry)
        if agent.provider not in ("anthropic", "openai"):
            raise ModelError("agent provider must be anthropic or openai")
        if not isinstance(agent.model, str) or not re.fullmatch(r"\S+", agent.model):
            raise ModelError("agent model must be a nonempty model ID")
        if not isinstance(agent.api_key_env, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", agent.api_key_env):
            raise ModelError("api_key_env must name an environment variable")
        agents[name] = agent
    return agents
