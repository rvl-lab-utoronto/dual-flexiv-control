"""Named agent profiles: which agent drives a run, and the cluster of saved skills it reads and grows.

``<runtime>/agent/profiles.json``::

    {"active": "<id>",
     "profiles": {"<id>": {"name": "...", "agent": "<agent registry alias>", "created_at": 1766200000.0}}}

Each profile is one agent with its own skill cluster: the saved skills, notes
and reviewed runs of every task, kept apart from every other profile's. The
skill server adds the active profile's id to a task's scope, so each profile's
banks are the branches ``<id>/<task>`` of the git skill store (see
``skill_bank``), and the run's decision agent is the active profile's agent.
The id is therefore permanent; the name is free to change.

A runtime without this file has no profiles: one unnamed cluster, and the agent
named in ``auto-attach.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from .review_status import private_directory, write_json

FILE = "profiles.json"
KEY = "agent_profile"  # The scope field that holds a profile's id.
_ID = re.compile(r"(?!unnamed$)[a-z0-9][a-z0-9-]{0,39}")  # "unnamed" is the branch prefix of no profile.
_ALIAS = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")  # The same aliases the automatic attachment accepts.
_NAME_LENGTH = 40


class Invalid(ValueError):
    """The profiles file, or a requested change to it, is not acceptable; the message says why."""


def path(runtime: Path) -> Path:
    return Path(runtime) / "agent" / FILE


def _name(value) -> str:
    name = " ".join(value.split()) if isinstance(value, str) else ""
    if not name or len(name) > _NAME_LENGTH:
        raise Invalid(f"a profile name has 1 to {_NAME_LENGTH} characters")
    return name


def _alias(value) -> str:
    alias = value.strip() if isinstance(value, str) else ""
    if not _ALIAS.fullmatch(alias):
        raise Invalid("a profile needs the alias of an agent, such as astra63 or fable")
    return alias


def read(runtime: Path) -> dict:
    """``{"active": id or None, "profiles": {id: {...}}}``; no profiles when the runtime has no file."""
    try:
        data = json.loads(path(runtime).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"active": None, "profiles": {}}
    except (OSError, ValueError) as exc:
        raise Invalid(f"{FILE} cannot be read: {exc}") from None
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict) or set(data) != {"active", "profiles"}:
        raise Invalid(f"{FILE} must hold exactly 'active' and 'profiles'")
    for ident, entry in profiles.items():
        if not _ID.fullmatch(ident) or not isinstance(entry, dict) or set(entry) != {"name", "agent", "created_at"}:
            raise Invalid(f"{FILE} has an invalid profile {ident!r}")
        _name(entry["name"]), _alias(entry["agent"])
    if data["active"] not in profiles if profiles else data["active"] is not None:
        raise Invalid(f"{FILE} must name one of its profiles as active")
    return {"active": data["active"], "profiles": profiles}


def active(runtime: Path) -> dict | None:
    """The profile runs use now, as ``{"id", "name", "agent"}``; None in a runtime without profiles."""
    data = read(runtime)
    if data["active"] is None:
        return None
    entry = data["profiles"][data["active"]]
    return {"id": data["active"], "name": entry["name"], "agent": entry["agent"]}


def scoped(fields: dict, ident: str | None) -> dict:
    """A task's scope fields inside the cluster of profile ``ident``; outside every profile for None."""
    rest = {key: value for key, value in fields.items() if key != KEY}
    return rest if ident is None else {**rest, KEY: ident}


def digest(fields: dict) -> bytes:
    """The store key of these scope fields: the same digest the skill server's design store makes."""
    return hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).digest()


def _write(runtime: Path, data: dict) -> dict:
    private_directory(Path(runtime) / "agent")
    write_json(path(runtime), data)
    path(runtime).chmod(0o600)
    return data


def _taken(data: dict, name: str, *, besides: str | None = None) -> None:
    if any(entry["name"].casefold() == name.casefold() for ident, entry in data["profiles"].items()
           if ident != besides):
        raise Invalid(f"there is already a profile named {name!r}")


def _known(data: dict, ident: str) -> dict:
    if ident not in data["profiles"]:
        raise Invalid(f"no profile {ident!r}")
    return data["profiles"][ident]


def create(runtime: Path, name: str, agent: str) -> str:
    """Add a profile with an empty cluster; its id. The first one becomes the active profile."""
    data, name, agent = read(runtime), _name(name), _alias(agent)
    _taken(data, name)
    ident = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    if not _ID.fullmatch(ident) or ident in data["profiles"]:
        raise Invalid(f"the name {name!r} gives the id {ident!r}, which is empty or already used; choose another")
    data["profiles"][ident] = {"name": name, "agent": agent, "created_at": time.time()}
    data["active"] = data["active"] or ident
    _write(runtime, data)
    return ident


def change(runtime: Path, ident: str, *, name: str | None = None, agent: str | None = None) -> None:
    """Rename a profile or give it another agent. Its id and its cluster stay."""
    data = read(runtime)
    entry = _known(data, ident)
    if name is not None:
        entry["name"] = _name(name)
        _taken(data, entry["name"], besides=ident)
    if agent is not None:
        entry["agent"] = _alias(agent)
    _write(runtime, data)


def activate(runtime: Path, ident: str) -> None:
    data = read(runtime)
    _known(data, ident)
    data["active"] = ident
    _write(runtime, data)


def delete(runtime: Path, ident: str) -> None:
    """Remove a profile from the file. The caller has checked that its cluster is empty."""
    data = read(runtime)
    _known(data, ident)
    if data["active"] == ident:
        raise Invalid("the active profile cannot be deleted; make another one active first")
    del data["profiles"][ident]
    _write(runtime, data)


# -- command line --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_profiles", description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", type=Path, default=Path(os.environ.get("DFC_RUNTIME_DIR") or "runtime"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every profile; the active one is marked")
    command = commands.add_parser("create", help="add a profile with an empty skill cluster")
    command.add_argument("name")
    command.add_argument("--agent", required=True, help="agent registry alias, such as astra63")
    commands.add_parser("activate", help="use this profile for future runs").add_argument("id")
    args = parser.parse_args(argv)
    runtime = args.runtime.resolve()
    try:
        if args.command == "list":
            data = read(runtime)
            for ident, entry in data["profiles"].items():
                print(f"{'*' if ident == data['active'] else ' '} {ident}  {entry['name']!r}  agent {entry['agent']}")
            return 0
        if args.command == "create":
            print("created", create(runtime, args.name, args.agent))
            return 0
        activate(runtime, args.id)
    except ValueError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
