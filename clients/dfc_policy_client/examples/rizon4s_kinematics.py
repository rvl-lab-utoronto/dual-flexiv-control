"""Forward kinematics and Jacobian of the Flexiv Rizon 4s, in numpy.

The joint chain is copied from Flexiv's ``flexiv_Rizon4s_kinematics.urdf``.
Everything here is in the robot's *base* frame and ends at the flange; pass a
``tcp_offset`` (in the flange frame) to move the reference point to the tool.
"""

import numpy as np

# (xyz of the joint origin in the parent link [m], yaw of the origin [rad],
#  pitch of the origin [rad], joint axis in the child link)
_PI = np.pi
_CHAIN = (
    ((0.0, 0.0, 0.155), -_PI, 0.0, (0, 0, 1)),
    ((0.0, 0.03, 0.21), 0.0, 0.0, (0, 1, 0)),
    ((0.0, 0.035, 0.205), 0.0, 0.0, (0, 0, 1)),
    ((-0.02, -0.03, 0.19), -_PI, 0.0, (0, 1, 0)),
    ((-0.02, 0.025, 0.195), -_PI, 0.0, (0, 0, 1)),
    ((0.0, 0.03, 0.19), 0.0, 0.0, (0, 1, 0)),
    ((-0.015, 0.073, 0.11), 0.0, -1.5707963478683205, (0, 0, 1)),
)
_FLANGE_XYZ = (0.0, 0.0, 0.124)
_FLANGE_YAW = -_PI
DOF = len(_CHAIN)


def _rot(axis, angle: float) -> np.ndarray:
    """Rotation by ``angle`` about a unit ``axis`` (Rodrigues)."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)


def quat_to_rot(q) -> np.ndarray:
    """Rotation matrix of a ``[qw, qx, qy, qz]`` quaternion."""
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rot_to_vec(r: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix; fine below ~170 deg."""
    cos = np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if angle < 1e-9:
        return w / 2.0
    return w * angle / (2.0 * np.sin(angle))


def fk(q, tcp_offset=(0.0, 0.0, 0.0)):
    """Pose of the tool point in the base frame: ``(position [3], rotation [3x3])``."""
    return _chain(q, tcp_offset)[:2]


def jacobian(q, tcp_offset=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Geometric Jacobian [6 x 7] of the tool point: rows are ``[v; w]`` in the base frame."""
    p, _, origins, axes = _chain(q, tcp_offset)
    jac = np.zeros((6, DOF))
    for i in range(DOF):
        jac[:3, i] = np.cross(axes[i], p - origins[i])
        jac[3:, i] = axes[i]
    return jac


def _chain(q, tcp_offset):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (DOF,):
        raise ValueError(f"expected {DOF} joint positions, got shape {q.shape}")
    p = np.zeros(3)
    r = np.eye(3)
    origins, axes = [], []
    for (xyz, yaw, pitch, axis), angle in zip(_CHAIN, q):
        p = p + r @ np.asarray(xyz)
        r = r @ _rot((0, 0, 1), yaw) @ _rot((0, 1, 0), pitch)
        origins.append(p.copy())
        axes.append(r @ np.asarray(axis, dtype=np.float64))
        r = r @ _rot(axis, angle)
    p = p + r @ np.asarray(_FLANGE_XYZ)
    r = r @ _rot((0, 0, 1), _FLANGE_YAW)
    p = p + r @ np.asarray(tcp_offset, dtype=np.float64)
    return p, r, origins, axes
