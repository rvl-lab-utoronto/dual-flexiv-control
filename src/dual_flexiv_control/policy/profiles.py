"""Pick the policy profile (Hydra ``policy=`` group) a server's handshake calls for.

Each profile YAML may declare ``server_match``: the handshake facts it serves
(``serving_backend``, ``robot``, ``control_kind``, ``rtc``, ``force_conditioning``).
The mapping therefore lives in the profiles, not here, and a new server type is
supported by adding a profile that names it. Ported from the jeju (Franka)
dashboard; ``rtc`` and ``force_conditioning`` are this rig's additions, because
its OpenPI profiles differ by exactly those two server options.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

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
