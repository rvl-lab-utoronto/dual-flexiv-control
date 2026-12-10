"""What the session daemon asks a skill server before a ``policy.kind=skills`` run.

The skill server (``clients/dfc_skill_server``) speaks the OpenPI convention
first: a client that connects receives one msgpack metadata frame. The daemon
then sends ``check`` with the skill and its arguments; the server resolves them
at its current library commit without running anything and answers
``resolved`` (with the skill's needs: task, arms, the perception streams the run
must start) or ``refused``. The eval run's own connection, made later by the
control service, repeats the commit so the server can refuse a run whose code
changed since this check (see :class:`.stream_gateway.SkillGateway`).
"""

from __future__ import annotations

from .stream_gateway import SKILL_BACKEND
from .stream_gateway import SKILL_PROTOCOL_VERSION

CHECK = "check"
RESOLVED = "resolved"
REFUSED = "refused"


class SkillCheckError(ValueError):
    """The server is unreachable, is not a skill server, or refused the skill."""


def is_skill_server(metadata: object) -> bool:
    return isinstance(metadata, dict) and metadata.get("serving_backend") == SKILL_BACKEND


def check_skill(host: str, port: int, skill: str, arguments: dict | None = None,
                timeout_s: float = 3.0) -> dict:
    """``(metadata, resolved)`` for ``skill`` with ``arguments`` on the server.

    ``resolved`` holds ``skill``, ``commit``, ``dirty``, ``source_sha``, the
    filled-in ``arguments`` and ``needs`` (``task``, ``sides``, ``streams``,
    ``cameras``). Raises :class:`SkillCheckError` with an operator-facing reason.
    """
    import msgpack
    from websockets.exceptions import WebSocketException
    from websockets.sync.client import connect

    endpoint = f"{host}:{port}"
    if not skill:
        raise SkillCheckError(f"choose a skill for the skill server at {endpoint}")
    try:
        ws = connect(f"ws://{endpoint}", compression=None, max_size=1 << 22,
                     open_timeout=timeout_s)
    except (OSError, TimeoutError, WebSocketException) as exc:
        raise SkillCheckError(f"the skill server at {endpoint} is not reachable ({exc}). "
                              "Start it: systemctl --user start dfc-skill-server") from exc
    try:
        try:
            metadata = msgpack.unpackb(ws.recv(timeout=timeout_s), raw=False,
                                       strict_map_key=False)
        except Exception as exc:  # noqa: BLE001 - one reason for the operator
            raise SkillCheckError(f"{endpoint} sent no metadata frame ({exc})") from exc
        if not is_skill_server(metadata):
            raise SkillCheckError(f"{endpoint} is not a skill server")
        if metadata.get("protocol") != SKILL_PROTOCOL_VERSION:
            raise SkillCheckError(f"the skill server at {endpoint} speaks protocol "
                                  f"{metadata.get('protocol')!r}, this platform "
                                  f"{SKILL_PROTOCOL_VERSION}")
        ws.send(msgpack.packb({"type": CHECK, "skill": str(skill),
                               "arguments": dict(arguments or {})}, use_bin_type=True))
        try:
            reply = msgpack.unpackb(ws.recv(timeout=max(timeout_s, 10.0)), raw=False,
                                    strict_map_key=False)
        except Exception as exc:  # noqa: BLE001
            raise SkillCheckError(f"the skill server at {endpoint} did not answer the "
                                  f"check ({exc})") from exc
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass
    if not isinstance(reply, dict) or reply.get("type") != RESOLVED:
        reason = reply.get("reason") if isinstance(reply, dict) else None
        raise SkillCheckError(f"the skill server refused {skill}: {reason or 'no reason given'}")
    return metadata, reply
