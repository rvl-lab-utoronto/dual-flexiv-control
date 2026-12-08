"""Canonical camera contract shared by robot clients and policy wrappers.

The robot publishes images under stable rig-owned identifiers. A policy server
advertises the ordered subset it needs, but policy-native names never cross the
wire: translating those canonical images into model inputs belongs to the
server wrapper.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re


CAMERA_CONTRACT_METADATA_KEY = "camera_contract"
CAMERA_CONTRACT_SCHEMA = "dual-flexiv-control.canonical-cameras"
CAMERA_CONTRACT_SCHEMA_VERSION = 1
CANONICAL_CAMERA_KEY_TEMPLATE = "observation.images.{camera_id}"
_CAMERA_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MAX_CAMERAS = 16


def canonical_camera_key(camera_id: str) -> str:
    """Return the stable request key for one validated rig camera ID."""
    normalized = _validate_camera_id(camera_id)
    return CANONICAL_CAMERA_KEY_TEMPLATE.format(camera_id=normalized)


@dataclass(frozen=True)
class CameraContract:
    """Ordered canonical camera IDs required by one policy endpoint."""

    required_camera_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        validated = _camera_ids(self.required_camera_ids)
        if validated != self.required_camera_ids:
            object.__setattr__(self, "required_camera_ids", validated)

    def to_metadata(self) -> dict[str, object]:
        return {
            "schema": CAMERA_CONTRACT_SCHEMA,
            "schema_version": CAMERA_CONTRACT_SCHEMA_VERSION,
            "key_template": CANONICAL_CAMERA_KEY_TEMPLATE,
            "required_camera_ids": list(self.required_camera_ids),
        }


def camera_contract_metadata(camera_ids: Iterable[str]) -> dict[str, object]:
    """Build the server-handshake camera contract for ``camera_ids``."""
    return CameraContract(tuple(camera_ids)).to_metadata()


def camera_contract_from_metadata(metadata: object) -> CameraContract | None:
    """Parse a server camera contract, returning ``None`` for legacy servers.

    Once a server advertises the field it is authoritative. Malformed and
    unsupported contracts raise instead of silently falling back to local
    policy-camera conventions.
    """
    if not isinstance(metadata, Mapping):
        return None
    payload = metadata.get(CAMERA_CONTRACT_METADATA_KEY)
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise ValueError("camera_contract metadata must be a mapping")
    if payload.get("schema") != CAMERA_CONTRACT_SCHEMA:
        raise ValueError(
            f"unsupported camera_contract schema {payload.get('schema')!r}"
        )
    try:
        version = int(payload["schema_version"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "camera_contract metadata requires an integer schema_version"
        ) from exc
    if version != CAMERA_CONTRACT_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported camera_contract schema version {version}; "
            f"client supports {CAMERA_CONTRACT_SCHEMA_VERSION}"
        )
    if payload.get("key_template") != CANONICAL_CAMERA_KEY_TEMPLATE:
        raise ValueError(
            "unsupported camera_contract key_template "
            f"{payload.get('key_template')!r}"
        )
    values = payload.get("required_camera_ids")
    if not isinstance(values, (list, tuple)):
        raise ValueError("camera_contract required_camera_ids must be an array")
    return CameraContract(tuple(values))


def required_cameras_from_metadata(metadata: object) -> tuple[str, ...] | None:
    """The rig cameras a policy server says it needs, or ``None`` if it says nothing.

    Two forms are understood. ``camera_contract`` is the canonical one: the
    client then sends exactly those cameras under their canonical keys. This
    repo's own servers list ``camera_keys`` instead; that names the cameras
    (already rig IDs such as ``static_left``) without changing the wire keys,
    which stay with the policy profile's YAML.
    """
    if not isinstance(metadata, Mapping):
        return None
    payloads = [metadata, *(metadata.get(key) for key in ("server", "conventions"))]
    for payload in payloads:
        contract = camera_contract_from_metadata(payload)
        if contract is not None:
            return contract.required_camera_ids
    for payload in payloads:
        if isinstance(payload, Mapping) and isinstance(payload.get("camera_keys"), (list, tuple)):
            try:
                return _camera_ids(payload["camera_keys"])
            except ValueError:
                return None
    return None


def rig_camera_ids(cameras: Mapping) -> tuple[str, ...]:
    """Canonical IDs of a rig's RGB views, as they appear in ``observation.images.*``.

    One RGB view per camera keeps the camera's name (``wrist_left``); a stereo
    camera gets one ID per view (``static_left``, ``static_right``). Depth
    views are not policy inputs.
    """
    from dual_flexiv_control.cameras import RGB_VIEWS  # noqa: PLC0415

    ids: list[str] = []
    for name, cam in cameras.items():
        views = cam["views"] if isinstance(cam, Mapping) else cam.views
        rgb = [view for view in views if view in RGB_VIEWS]
        ids.extend(name if len(rgb) == 1 else f"{name}_{view}" for view in rgb)
    return tuple(ids)


def _camera_ids(values: Iterable[object]) -> tuple[str, ...]:
    result = tuple(_validate_camera_id(value) for value in values)
    if len(result) > _MAX_CAMERAS:
        raise ValueError(f"camera_contract may require at most {_MAX_CAMERAS} cameras")
    if len(result) != len(set(result)):
        raise ValueError("camera_contract required_camera_ids contains duplicates")
    return result


def _validate_camera_id(value: object) -> str:
    if not isinstance(value, str) or _CAMERA_ID.fullmatch(value) is None:
        raise ValueError(f"invalid canonical camera ID {value!r}")
    return value
