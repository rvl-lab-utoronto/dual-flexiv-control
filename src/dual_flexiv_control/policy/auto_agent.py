"""Attach one external decision client to an operator-started local rollout.

The agent switch (``agent_loop``) is followed for the whole rollout: on attaches the
agent at the next hold, off ends it and leaves the rollout holding.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import yaml

from .. import agent_loop, agent_profiles

log = logging.getLogger(__name__)


def _command(directory: Path, launch_id: str, socket: Path | None = None) -> tuple[str, list[str]] | None:
    """Read only the local attachment settings. The agent resolves its own credentials.

    ``socket`` is where the decision channel listens when it is not this directory's own.
    """
    config = directory / "auto-attach.yaml"
    if not config.is_file():
        return None
    private = directory.stat()
    if private.st_uid != os.getuid() or private.st_mode & 0o077:
        raise ValueError("agent directory must be private")
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    allowed = {"agent", "registry", "login_shell", "send_images", "design_reviewer"}
    if not isinstance(settings, dict) or settings.keys() - allowed:
        raise ValueError("invalid attachment settings")
    profile = agent_profiles.active(directory.parent)
    if profile and "agent" in settings:
        # One place names the agent: its skills are saved in that profile's cluster.
        raise ValueError("the active agent profile names the agent; remove it from the attachment settings")
    alias = profile["agent"] if profile else settings.get("agent")
    if not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", alias):
        raise ValueError("invalid agent alias")
    socket = socket or directory / "agent.sock"
    if not socket.is_socket():
        raise FileNotFoundError("no local decision socket")
    executable = Path(os.environ.get("DFC_AGENT_BIN", "~/dfc-agent/decision-venv/bin/dfc-agent"))
    command = [str(executable.expanduser().absolute()), "attach", "--agent", alias,
               "--socket", str(socket), "--launch-id", launch_id]
    if "registry" in settings:
        registry = Path(settings["registry"]).expanduser()
        command.extend(["--registry", str(directory / registry)])
    if "design_reviewer" in settings:
        reviewer = settings["design_reviewer"]
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise ValueError("design_reviewer must be the path to scripts/dfc-reflect")
        command.extend(["--design-reviewer", str(directory / Path(reviewer).expanduser())])
    for option in ("login_shell", "send_images"):
        if type(settings.get(option, False)) is not bool:
            raise ValueError(f"{option} must be boolean")
    if settings.get("send_images"):
        command.append("--send-images")
    if settings.get("login_shell"):
        # Only the child loads the operator's login environment. All config and
        # server values stay in argv, outside the fixed shell program.
        command = ["/bin/bash", "-lc", 'exec "$@"', "dfc-auto-agent", *command]
    return alias, command


class AutoAgent:
    """Supervise the child off the command path. Never restart or pick a fallback."""

    def __init__(self, directory, launch_id, gateway, stop_event):
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(directory, launch_id, gateway, stop_event),
            name="dfc-auto-agent", daemon=True)

    @classmethod
    def start(cls, policy, gateway, stop_event):
        if policy.cfg.host not in ("127.0.0.1", "localhost", "::1"):
            return None
        agent = gateway.server_metadata.get("agent")
        if not isinstance(agent, dict) or agent.get("attached") is not False:
            return None  # A manual peer has priority.
        launch_id = (gateway.accepted_run or {}).get("launch_id")
        if not isinstance(launch_id, str) or not re.fullmatch(r"[a-f0-9]{32}", launch_id):
            return None
        directory = Path(policy.session.runtime_dir).absolute() / "agent"
        handle = cls(directory, launch_id, gateway, stop_event)
        try:
            handle._thread.start()
        except RuntimeError:
            log.exception("Could not start decision client supervisor. Manual attachment available")
            return None
        return handle

    def _run(self, directory, launch_id, gateway, stop_event):
        def stopping():
            return (self._closing.is_set() or stop_event.is_set()
                    or gateway.done is not None or gateway.lost is not None)

        child = alias = None
        first = True     # Until the first hold: an attempt someone else started keeps the agent out.
        spent = False    # One agent per time the switch is on. Never restart one that exited.
        wanted, check_at = False, 0.0
        try:
            while not stopping():
                now = time.monotonic()
                if now >= check_at:
                    check_at = now + 0.5
                    try:
                        wanted = agent_loop.enabled(directory.parent)
                    except ValueError as exc:
                        if wanted is not None:
                            log.error("Agent switch unreadable (%s). No agent is attached", exc)
                        wanted = None
                if child is not None and child.poll() is not None:
                    log.warning("Decision agent exited (%s). Switch the agent off and on to attach "
                                "again, or attach by hand", child.returncode)
                    child = None
                if not wanted:
                    if child is not None:
                        log.info("Agent switched off. Detaching %s from rollout %s", alias, launch_id)
                        self._end(child)
                        child = None
                    first = spent = False
                elif child is None and not spent:
                    # START alone doesn't mean the server has opened its decision channel.
                    # Wait for a hold and at least one accepted target.
                    state = (gateway.progress or {}).get("_rollout") or {}
                    if first and state.get("attempt", 0) != 0:
                        spent = True
                    elif state.get("state") == "holding" and gateway.accepted:
                        first, spent = False, True
                        config = _command(directory, launch_id)
                        if config:
                            alias, command = config
                            env = os.environ.copy()
                            for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "BASH_ENV"):
                                env.pop(name, None)
                            env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1")
                            log.info("Attaching decision agent %s to rollout %s", alias, launch_id)
                            child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL)
                self._closing.wait(0.05)
        except Exception as exc:  # Never forward config contents or credentials to logs.
            log.error("Automatic decision agent unavailable (%s). Check %s and the agent environment. "
                      "Manual attachment available", type(exc).__name__, directory / "auto-attach.yaml")
        finally:
            if child is not None:
                self._end(child)

    @staticmethod
    def _end(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                child.kill()

    def close(self):
        self._closing.set()
        self._thread.join(timeout=1.0)
