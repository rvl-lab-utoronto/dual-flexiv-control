"""Inspect policy servers for the dashboard's Eval launcher.

The launcher already asks for the policy type, host, and port.  Once all three
are explicit, this module makes the same lightweight handshake the eval client
will make and returns the server-provided metadata for a hover-help summary.
Inspection is deliberately informational: launch preflight remains the
authority on whether an eval may start.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen

from omegaconf import OmegaConf

from dual_flexiv_control.dashboard.tasks import POLICY_GROUP_DIR
from dual_flexiv_control.policy.cameras import required_cameras_from_metadata
from dual_flexiv_control.policy.profiles import AUTO
from dual_flexiv_control.policy.profiles import infer_policy_profile


@dataclass(frozen=True)
class PolicyServerInfo:
    """One policy-server inspection result, suitable for cached display."""

    policy_type: str
    adapter: str
    transport: str
    endpoint: str
    reachable: bool
    metadata: dict
    compatible: bool = True
    error: str | None = None
    picked_from: str | None = None
    """Set when the type was picked from the handshake (``auto``): the facts used."""

    @property
    def display_type(self) -> str:
        """Human-facing server family name."""
        return {
            "openpi": "OpenPI",
            "openpi_rtc": "OpenPI RTC",
            "auto": "Auto (task config)",
        }.get(self.policy_type.lower(), self.policy_type.upper())

    @property
    def checkpoint(self) -> str | None:
        """Best checkpoint/model identifier advertised by the server."""
        return _find_checkpoint(self.metadata)

    @property
    def required_camera_ids(self) -> tuple[str, ...] | None:
        """Rig cameras this endpoint says it needs, in its order.

        ``None`` means the server advertised nothing; an empty tuple is an
        explicit camera-free policy. Raises ``ValueError`` on a malformed
        ``camera_contract``.
        """
        if not self.reachable:
            return None
        return required_cameras_from_metadata(self.metadata)


def camera_requirement(
    info: PolicyServerInfo | None, rig_cameras: tuple[str, ...],
) -> tuple[tuple[str, ...] | None, str | None]:
    """``(cameras the server needs, why this rig cannot serve them or None)``.

    The rig's cameras are fixed by its config, so there is nothing to assign:
    the server's list is only checked against what the rig publishes.
    """
    if info is None:
        return None, None
    try:
        required = info.required_camera_ids
    except ValueError as exc:
        return None, f"Invalid policy camera contract: {exc}"
    if required is None:
        return None, None
    missing = [camera for camera in required if camera not in rig_cameras]
    if not missing:
        return required, None
    return required, (
        f"The policy server needs camera(s) {', '.join(f'`{c}`' for c in missing)} "
        f"that this rig does not have (rig cameras: "
        f"{', '.join(f'`{c}`' for c in rig_cameras) or 'none'})."
    )


def camera_requirement_label(info: PolicyServerInfo) -> str:
    """Caption suffix naming the cameras the server needs (empty if unstated)."""
    try:
        required = info.required_camera_ids
    except ValueError:
        return ""
    if required is None:
        return ""
    if not required:
        return " · no cameras"
    return " · cameras " + ", ".join(f"`{camera}`" for camera in required)


def inspect_policy_server(
    policy_type: str,
    host: str,
    port: int,
    *,
    timeout_s: float = 1.5,
    policy_dir: Path = POLICY_GROUP_DIR,
) -> PolicyServerInfo:
    """Probe a fully specified policy server and collect its handshake metadata.

    With ``policy_type="auto"`` the server is asked first and the profile is
    picked from what it advertises (see :mod:`dual_flexiv_control.policy.profiles`).
    """
    if policy_type == AUTO:
        return _inspect_auto(host, port, timeout_s, policy_dir)
    adapter, transport = _policy_protocol(policy_type, policy_dir)
    scheme = "http" if transport in ("http", "cosmos_http") else "ws"
    endpoint = f"{scheme}://{host}:{port}"
    try:
        if transport in ("http", "cosmos_http"):
            metadata = _probe_http(endpoint, timeout_s)
        elif transport == "websocket":
            metadata = _probe_websocket(host, port, timeout_s)
        else:
            raise ValueError(f"unsupported policy transport {transport!r}")
    except Exception as exc:  # noqa: BLE001 - inspection must never break the dashboard
        return PolicyServerInfo(
            policy_type=policy_type,
            adapter=adapter,
            transport=transport,
            endpoint=endpoint,
            reachable=False,
            metadata={},
            error=_short_error(exc),
        )
    compatibility_error = _compatibility_error(policy_type, metadata)
    return PolicyServerInfo(
        policy_type=policy_type,
        adapter=adapter,
        transport=transport,
        endpoint=endpoint,
        reachable=True,
        metadata=metadata,
        compatible=compatibility_error is None,
        error=compatibility_error,
    )


def _inspect_auto(host: str, port: int, timeout_s: float, policy_dir: Path) -> PolicyServerInfo:
    """Ask the server what it is, then pick the profile that serves it."""
    metadata, transport, errors = None, "websocket", []
    for transport, probe in (
        ("websocket", lambda: _probe_websocket(host, port, timeout_s)),
        ("http", lambda: _probe_http(f"http://{host}:{port}", timeout_s)),
    ):
        try:
            metadata = probe()
            break
        except Exception as exc:  # noqa: BLE001 - inspection must never break the dashboard
            errors.append(_short_error(exc))
    scheme = "http" if transport == "http" else "ws"
    endpoint = f"{scheme}://{host}:{port}"
    if metadata is None:
        return PolicyServerInfo(
            policy_type=AUTO, adapter="unknown", transport="websocket",
            endpoint=f"ws://{host}:{port}", reachable=False, metadata={}, error=errors[0],
        )
    choice = infer_policy_profile(metadata, policy_dir)
    if choice.profile is None:
        return PolicyServerInfo(
            policy_type=AUTO, adapter="unknown", transport=transport, endpoint=endpoint,
            reachable=True, metadata=metadata, compatible=False,
            error=f"No policy profile could be picked: {choice.reason}. "
            "Choose a policy type by hand in the Eval row.",
        )
    adapter, profile_transport = _policy_protocol(choice.profile, policy_dir)
    compatibility_error = _compatibility_error(choice.profile, metadata)
    return PolicyServerInfo(
        policy_type=choice.profile, adapter=adapter, transport=profile_transport,
        endpoint=endpoint, reachable=True, metadata=metadata,
        compatible=compatibility_error is None, error=compatibility_error,
        picked_from=choice.reason,
    )


def auto_policy_type(info: PolicyServerInfo | None) -> str | None:
    """The profile an ``auto`` inspection settled on, or ``None`` (task config)."""
    if info is None or info.picked_from is None:
        return None
    return info.policy_type


def auto_policy_problem(info: PolicyServerInfo) -> str | None:
    """Why an ``auto`` inspection could not settle on a profile, or ``None``."""
    if info.picked_from is not None:
        return None
    if not info.reachable:
        return (
            f"Could not pick a policy profile automatically: the policy server at "
            f"`{info.endpoint}` is not reachable. Start it, or choose a policy type "
            "by hand in the Eval row."
        )
    return info.error


def resolve_policy_endpoint(
    overrides: list[str],
    policy: str | None,
    host: str | None,
    port: int | None,
) -> tuple[str, str, int]:
    """Resolve launcher defaults using the same Hydra config as Eval."""
    if policy is not None and host is not None and port is not None:
        return policy, host, port
    from hydra import compose, initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from dual_flexiv_control.configs import register_configs

    overrides = list(overrides)
    if policy is not None:
        overrides.append(f"policy={policy}")
    if host is not None:
        overrides.append(f"policy.host={host}")
    if port is not None:
        overrides.append(f"policy.port={port}")
    register_configs()
    GlobalHydra.instance().clear()
    with initialize_config_module(version_base=None, config_module="dual_flexiv_control.conf"):
        cfg = compose(config_name="config", overrides=overrides, return_hydra_config=True)
    return str(cfg.hydra.runtime.choices.policy), str(cfg.policy.host), int(cfg.policy.port)


_ENDPOINT_TTL_S = 15.0
_endpoint_cache: dict[tuple, tuple[float, tuple[str, str, int]]] = {}


def eval_policy_endpoint(
    overrides: list[str], task: str | None, host: str | None, port: int | None,
) -> tuple[str, str, int]:
    """Where the next Eval of ``task`` connects: ``(config policy, host, port)``.

    Blank host/port come from the task's policy config, so ``auto`` can ask the
    server without anything typed in the Eval row. Briefly cached: both
    dashboards call this on every refresh.
    """
    overrides = [*overrides, "runtime.phase=eval"]
    if task is not None:
        overrides.append(f"task={task}")
    key = (tuple(overrides), host, port)
    hit = _endpoint_cache.get(key)
    now = time.monotonic()
    if hit is not None and now - hit[0] < _ENDPOINT_TTL_S:
        return hit[1]
    endpoint = resolve_policy_endpoint(overrides, None, host, port)
    _endpoint_cache[key] = (now, endpoint)
    return endpoint


def policy_server_help(info: PolicyServerInfo) -> str:
    """Markdown shown by Streamlit's hover-help affordance."""
    state = (
        "unreachable"
        if not info.reachable
        else "compatible"
        if info.compatible
        else "incompatible"
    )
    lines = [
        "**Policy server details**",
        "",
        f"- Status: **{state}**",
        f"- Type: **{info.display_type}**",
        *(
            [f"- Profile: `{info.policy_type}`, picked from the server ({info.picked_from})"]
            if info.picked_from else []
        ),
        f"- Adapter: `{info.adapter}`",
        f"- Transport: `{info.transport}`",
        f"- Address: `{info.endpoint}`",
    ]
    if info.checkpoint:
        lines.append(f"- Checkpoint/model: `{info.checkpoint}`")
    cameras = camera_requirement_label(info)
    if cameras:
        lines.append(f"- Cameras needed: {cameras.split(' · ', 1)[1].removeprefix('cameras ')}")
    if info.error:
        label = (
            "Compatibility check failed"
            if info.reachable and not info.compatible
            else "Inspection failed"
        )
        lines.extend(["", f"{label}: {info.error}"])
    elif info.metadata:
        rendered = json.dumps(info.metadata, indent=2, default=_json_default, sort_keys=True)
        if len(rendered) > 3500:
            rendered = rendered[:3500] + "\n…"
        lines.extend(["", "**Server metadata**", "", f"```json\n{rendered}\n```"])
    else:
        lines.extend(["", "The server did not advertise checkpoint metadata."])
    return "\n".join(lines)


def _compatibility_error(policy_type: str, metadata: dict) -> str | None:
    """Explain endpoint/profile mismatches visible from startup metadata."""
    if str(policy_type).lower() != "openpi_rtc":
        return None
    rtc = metadata.get("rtc") if isinstance(metadata, dict) else None
    if not isinstance(rtc, dict) or not rtc.get("enabled"):
        return (
            "Endpoint is standard OpenPI, not OpenPI RTC. Stop the local server "
            "and relaunch it from the Policies shelf with Server version "
            "'OpenPI RTC'."
        )
    try:
        protocol_version = int(rtc.get("protocol_version", 0))
    except (TypeError, ValueError):
        protocol_version = 0
    if protocol_version != 1:
        return (
            "Endpoint advertises unsupported OpenPI RTC protocol version "
            f"{rtc.get('protocol_version')!r}."
        )
    return None


def policy_is_local(policy_type: str, policy_dir: Path = POLICY_GROUP_DIR) -> bool:
    """Whether a selectable policy type runs without a server (``kind != remote``).

    Local kinds (e.g. ``stream``) ignore ``policy.host``/``policy.port``, so the
    eval launcher neither offers those overrides nor probes a server for them.
    Unknown types are treated as remote (the launcher's previous behaviour).
    """
    path = policy_dir / f"{policy_type}.yaml"
    if not path.is_file():
        return False
    return str(OmegaConf.load(path).get("kind", "remote")) != "remote"


def policy_local_note(policy_type: str, policy_dir: Path = POLICY_GROUP_DIR) -> str:
    """One line telling the operator what a serverless policy type needs.

    A ``stream`` policy is driven by a program the operator runs themselves; the
    eval run waits for it, so the launcher says to start it first.
    """
    path = policy_dir / f"{policy_type}.yaml"
    kind = str(OmegaConf.load(path).get("kind", "remote")) if path.is_file() else "remote"
    if kind == "stream":
        return (
            "your policy program drives the arm — start it first, it waits for the "
            "run; the run fails if none connects"
        )
    return "local, no server"


def _policy_protocol(policy_type: str, policy_dir: Path) -> tuple[str, str]:
    """Read adapter/transport overrides from one selectable policy group."""
    path = policy_dir / f"{policy_type}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown policy type {policy_type!r}")
    cfg = OmegaConf.load(path)
    return str(cfg.get("adapter", "openpi")), str(cfg.get("transport", "websocket"))


def _probe_websocket(host: str, port: int, timeout_s: float) -> dict:
    """Read the initial metadata frame from an OpenPI-compatible server."""
    from dual_flexiv_control.policy.client import WebsocketTransport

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


def _probe_http(endpoint: str, timeout_s: float) -> dict:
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


def _find_checkpoint(value: object) -> str | None:
    """Find a compact checkpoint/model name in heterogeneous server metadata."""
    preferred = (
        "checkpoint_dir",
        "checkpoint_path",
        "checkpoint",
        "policy_name",
        "model_name",
        "model_type",
    )
    if isinstance(value, dict):
        lowered = {str(key).lower(): item for key, item in value.items()}
        for key in preferred:
            candidate = lowered.get(key)
            if isinstance(candidate, (str, int, float)) and str(candidate):
                return _compact_identifier(str(candidate))
        for item in value.values():
            candidate = _find_checkpoint(item)
            if candidate:
                return candidate
    elif isinstance(value, (list, tuple)):
        for item in value:
            candidate = _find_checkpoint(item)
            if candidate:
                return candidate
    return None


def _compact_identifier(value: str) -> str:
    """Keep the useful tail of long checkpoint paths in the one-line summary."""
    stripped = value.rstrip("/")
    if len(stripped) <= 72:
        return stripped
    parts = Path(stripped).parts
    return "/".join(parts[-2:]) if len(parts) >= 2 else stripped[-72:]


def _short_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:300] or exc.__class__.__name__


def _json_default(value: object) -> object:
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else str(value)
