"""The version-one per-arm controller protocol, shared by skills and eval.

The qpos mailbox retains its original layout. A second mailbox carries complete
profiles and desired WORLD-frame wrenches. The arm echoes the applied settings
with the same revision and its measured Cartesian anchor after a successful send.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

REQUEST = "controller"
APPLIED = "controller_applied"
REQUEST_DIM = 28
APPLIED_DIM = 35
JOINT = "joint_impedance"
FORCE = "cartesian_force"
MAX_K_X = [2000.0] * 3 + [200.0] * 3
MAX_FORCE_N = 10.0
MAX_TRAVEL_M = 0.03
MAX_ROTATION_RAD = 0.15
_MOTION_CAPS = dict(max_linear_vel=0.02, max_angular_vel=0.2,
                    max_linear_acc=0.2, max_angular_acc=1.0)


def force_limits(coeffs: dict) -> dict:
    """Resolve the motion limits shared by the arm and episode provenance."""
    contact = coeffs["max_contact_wrench"]
    return {
        "max_contact_wrench": [40.0] * 3 + [12.0] * 3 if contact is None else contact,
        **{name: min(coeffs[name], cap) for name, cap in _MOTION_CAPS.items()},
    }


def controller_specs(side: str, rate_hz: float, *, arm_rate_hz: float | None = None):
    from ..streams.spec import StreamSpec

    return {
        name: StreamSpec(name=f"cmd/{side}/{name}", dim=dim, capacity=4096,
                         dtype="float64", rate_hz=rate)
        for name, dim, rate in ((REQUEST, REQUEST_DIM, rate_hz),
                                (APPLIED, APPLIED_DIM, arm_rate_hz or rate_hz))
    }


def _vector(value, n, field, *, broadcast=False):
    if broadcast and isinstance(value, Real):
        value = [value] * n
    if (not isinstance(value, (tuple, list, np.ndarray)) or np.ndim(value) != 1
            or len(value) != n or any(isinstance(v, bool) or not isinstance(v, Real)
                                      or not math.isfinite(v) for v in value)):
        raise ValueError(f"{field} requires {n} finite numbers")
    return list(map(float, value))


def validate_profile(profile: dict) -> dict:
    """Return a detached, normalized copy. No field is silently ignored."""
    if not isinstance(profile, dict) or profile.get("mode") not in (JOINT, FORCE):
        raise ValueError("controller mode must be joint_impedance or cartesian_force")
    mode = profile["mode"]
    joint = mode == JOINT
    allowed = {"stiffness_scale"} if joint else {"axes", "wrench", "stiffness"}
    if set(profile) - allowed - {"mode", "damping_ratio"}:
        raise ValueError(f"unknown coefficient or target for {mode}")
    out = {"mode": mode}
    if "damping_ratio" in profile or not joint:
        ratio = _vector(profile.get("damping_ratio", 0.7), 7 if joint else 6,
                        "damping_ratio", broadcast=True)
        if not all(0.3 <= x <= 0.8 for x in ratio):
            raise ValueError("damping_ratio must be in [0.3, 0.8]")
        out["damping_ratio"] = ratio
    if joint:
        scale = _vector(profile.get("stiffness_scale", 1), 7, "stiffness_scale", broadcast=True)
        if not all(0 < x <= 1 for x in scale):
            raise ValueError("stiffness_scale must be in (0, 1] relative to startup gains")
        return dict(out, stiffness_scale=scale)
    k = _vector(profile.get("stiffness", MAX_K_X), 6, "stiffness")
    if not all(0 < x <= limit for x, limit in zip(k, MAX_K_X)):
        raise ValueError(f"Cartesian stiffness must be positive and at most {MAX_K_X}")
    axes = profile.get("axes", [False, False, True, False, False, False])
    if (not isinstance(axes, (tuple, list, np.ndarray)) or np.ndim(axes) != 1
            or len(axes) != 6 or not all(isinstance(b, (bool, np.bool_)) for b in axes)
            or not any(axes[:3]) or any(axes[3:])):
        raise ValueError("axes requires six booleans selecting one or more linear axes only")
    wrench = _vector(profile.get("wrench", [0.0] * 6), 6, "wrench")
    if math.hypot(*wrench) > MAX_FORCE_N or any(x and not enabled for x, enabled in zip(wrench, axes)):
        raise ValueError("wrench must be on enabled WORLD force axes and at most 10 N in total")
    return dict(out, stiffness=k, axes=list(map(bool, axes)), wrench=wrench)


def encode_request(revision: int, profile: dict) -> np.ndarray:
    """Encode a normalized profile. Zero joint damping means the startup vector."""
    row = np.zeros(REQUEST_DIM)
    row[0] = revision
    if profile["mode"] == JOINT:
        row[2:9] = profile["stiffness_scale"]
        row[9:16] = profile.get("damping_ratio", 0)
    else:
        row[1] = 1
        row[2:8] = profile["stiffness"]
        row[9:15] = profile["damping_ratio"]
        row[16:22] = profile["axes"]
        row[22:28] = profile["wrench"]
    return row


def decode_request(vector) -> tuple[int, dict]:
    row = np.asarray(vector, dtype=np.float64)
    if (row.shape != (REQUEST_DIM,) or not np.isfinite(row).all()
            or not 1 <= row[0] < 2**53 or row[0] != int(row[0]) or row[1] not in (0, 1)):
        raise ValueError("invalid controller request")
    if row[1] == 0:
        if row[16:].any():
            raise ValueError("unexpected force data for joint impedance")
        profile = {"mode": JOINT, "stiffness_scale": row[2:9]}
        if row[9:16].any():
            profile["damping_ratio"] = row[9:16]
    else:
        if row[8] or row[15] or not all(x in (0, 1) for x in row[16:22]):
            raise ValueError("invalid Cartesian padding or axes")
        profile = dict(mode=FORCE, stiffness=row[2:8], damping_ratio=row[9:15],
                       axes=row[16:22].astype(bool), wrench=row[22:28])
    return int(row[0]), validate_profile(profile)
