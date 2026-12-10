"""Pick the policy profile (Hydra ``policy=`` group) a server's handshake calls for.

Each profile YAML may declare ``server_match``: the handshake facts it serves
(``serving_backend``, ``robot``, ``control_kind``, ``rtc``, ``force_conditioning``).
The mapping therefore lives in the profiles, not here, and a new server type is
supported by adding a profile that names it. Ported from the jeju (Franka)
dashboard; ``rtc`` and ``force_conditioning`` are this rig's additions, because
its OpenPI profiles differ by exactly those two server options.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

from omegaconf import OmegaConf

POLICY_GROUP_DIR = Path(__file__).resolve().parents[1] / "conf" / "policy"
FACT_KEYS = ("serving_backend", "robot", "control_kind", "rtc", "force_conditioning")
AUTO = "auto"


@dataclass(frozen=True)
class ProfileChoice:
    """The selected profile, or ``None`` with the reason none could be chosen."""

    profile: str | None
    reason: str


def server_facts(metadata: object) -> dict[str, str]:
    """Handshake facts used for profile matching; absent facts are omitted."""
    if not isinstance(metadata, Mapping):
        return {}
    facts: dict[str, str] = {}
    # HTTP inspection wraps the server's own metadata under "server".
    for payload in (metadata, metadata.get("server")):
        if not isinstance(payload, Mapping):
            continue
        for key in ("serving_backend", "robot", "force_conditioning"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip() and key not in facts:
                facts[key] = value.strip()
        contract = payload.get("policy_contract")
        if not isinstance(contract, Mapping):
            artifact = payload.get("policy_artifact")
            contract = artifact.get("policy_contract") if isinstance(artifact, Mapping) else None
        if isinstance(contract, Mapping) and "control_kind" not in facts:
            kind = contract.get("control_kind")
            if isinstance(kind, str) and kind.strip():
                facts["control_kind"] = kind.strip()
        rtc = payload.get("rtc")
        if isinstance(rtc, Mapping) and "rtc" not in facts:
            facts["rtc"] = "true" if rtc.get("enabled") else "false"
    if facts:
        # A server that names itself but says nothing about these runs without them.
        facts.setdefault("rtc", "false")
        facts.setdefault("force_conditioning", "none")
    return facts


def profile_server_matches(
    policy_dir: Path = POLICY_GROUP_DIR,
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Each profile file's own ``server_match`` block (inherited blocks are ignored)."""
    matches: dict[str, dict[str, tuple[str, ...]]] = {}
    for path in sorted(Path(policy_dir).glob("*.yaml")):
        block = OmegaConf.to_container(OmegaConf.load(path)).get("server_match")
        if not block:
            continue
        unknown = sorted(set(block) - set(FACT_KEYS))
        if unknown:
            raise ValueError(f"{path.name}: unknown server_match keys {unknown}")
        matches[path.stem] = {
            key: tuple(str(value).lower() if isinstance(value, bool) else str(value)
                       for value in values)
            for key, values in block.items()
        }
    return matches


def infer_policy_profile(
    metadata: object, policy_dir: Path = POLICY_GROUP_DIR
) -> ProfileChoice:
    """The single most specific profile whose ``server_match`` fits the handshake."""
    facts = server_facts(metadata)
    if not facts:
        return ProfileChoice(None, "the server advertised no serving_backend, robot or contract")
    candidates = [
        (len(block), name)
        for name, block in profile_server_matches(policy_dir).items()
        if all(facts.get(key) in values for key, values in block.items())
    ]
    described = ", ".join(f"{key}={value}" for key, value in facts.items())
    if not candidates:
        return ProfileChoice(None, f"no policy profile declares server_match for {described}")
    best = max(size for size, _ in candidates)
    names = sorted(name for size, name in candidates if size == best)
    if len(names) > 1:
        return ProfileChoice(None, f"profiles {names} all match {described}")
    return ProfileChoice(names[0], described)


def probe_websocket(host: str, port: int, timeout_s: float) -> dict:
    """Read the initial metadata frame from an OpenPI-compatible server."""
    from .client import WebsocketTransport

    transport = WebsocketTransport(
        host,
        port,
        connect_timeout_s=0.0,  # one inspection attempt; never enter the eval retry loop
        infer_timeout_s=timeout_s,
    )
    try:
        metadata = transport.server_metadata
        return metadata if isinstance(metadata, dict) else {"metadata": metadata}
    finally:
        transport.close()


def probe_http(endpoint: str, timeout_s: float) -> dict:
    """Read ACME's root description and best-effort ``/conventions`` contract."""
    metadata: dict = {}
    root = _get_json(endpoint + "/", timeout_s, required=True)
    if root:
        metadata["server"] = root
    conventions = _get_json(endpoint + "/conventions", timeout_s, required=False)
    if conventions:
        metadata["conventions"] = conventions
    return metadata


def _get_json(url: str, timeout_s: float, *, required: bool) -> object | None:
    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=timeout_s) as response:  # noqa: S310 - operator-entered host
            body = response.read()
    except HTTPError:
        if not required:
            return None
        raise
    except URLError:
        raise
    if not body:
        return None
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        # A successful root response is enough to establish reachability even
        # when an older ACME server returns plain text.
        return None


def probe_server(host: str, port: int, timeout_s: float = 1.5) -> tuple[dict, str]:
    """Ask a policy server what it is, whatever it speaks: ``(metadata, transport)``.

    Tries the websocket handshake, then the HTTP description. Raises the first
    failure when neither answers.
    """
    errors: list[BaseException] = []
    for transport, probe in (
        ("websocket", lambda: probe_websocket(host, port, timeout_s)),
        ("http", lambda: probe_http(f"http://{host}:{port}", timeout_s)),
    ):
        try:
            return probe(), transport
        except Exception as exc:  # noqa: BLE001 - try the next transport
            errors.append(exc)
    raise errors[0]
