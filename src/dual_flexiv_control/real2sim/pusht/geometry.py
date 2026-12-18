"""Jeju Franka, pinhole camera and a uniform 200 x 200 x 50 mm planar T."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Local +x points down the stem. Origin at the centroid of seven 50 mm squares.
BACK = -0.05 * (4 * 0.5 + 3 * 2.5) / 7
# Rectangles as (x_min, x_max, half-width). The stem overlaps the bar.
BOXES = ((BACK, BACK + 0.05, 0.10), (BACK, BACK + 0.20, 0.025))


def tool(eef, extension):
    """Recorded xyz, wxyz to center of the pusher end."""
    return eef[:, :3] + Rotation.from_quat(eef[:, 3:], scalar_first=True).apply([0, 0, extension])


def forward(q, extension):
    """Panda joint origins in the preceding frame, then Rx(alpha) Rz(q)."""
    xyz = np.zeros((len(q), 3))
    rot = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    offsets = (
        (0, 0, 0.333),
        (0, 0, 0),
        (0, -0.316, 0),
        (0.0825, 0, 0),
        (-0.0825, 0.384, 0),
        (0, 0, 0),
        (0.088, 0, 0),
    )
    for angle, offset, k in zip(q.T, offsets, (0, -1, 1, 1, -1, 1, 1), strict=True):
        xyz += rot @ offset
        rot = rot @ Rotation.from_euler("x", k * np.pi / 2).as_matrix()
        rot = rot @ Rotation.from_euler("z", angle[:, None]).as_matrix()
    return xyz + rot[:, :, 2] * (0.107 + 0.1034 + extension)


def project(matrix, points):
    homogeneous = points @ matrix[:, :-1].T + matrix[:, -1]
    return homogeneous[:, :2] / homogeneous[:, 2:]


def camera(params):
    x, y, z, u, v, focal, roll = params
    axis = np.array([u - x, v - y, -z])
    axis /= np.linalg.norm(axis)
    right = np.cross(axis, [0, 0, 1])
    right /= np.linalg.norm(right)
    frame = np.stack([right, np.cross(axis, right), axis])
    rot = Rotation.from_euler("z", roll).as_matrix() @ frame
    intrinsics = np.array([[focal, 0, 640], [0, focal, 360], [0, 0, 1]])
    return intrinsics @ rot @ np.column_stack((np.eye(3), [-x, -y, -z]))


def calibrate(config):
    """Fit the camera on the table plane, then project labels at T height."""
    anchors = np.array(config["corners"])
    xy = anchors[:, :2] * config["square_m"] + config["origin_xy_m"]
    xyz = np.column_stack((xy, np.zeros(len(xy))))
    pixels = anchors[:, 2:] * 2

    def residual(params):
        return (project(camera(params), xyz) - pixels).ravel()

    fit = least_squares(
        residual, [-0.12, -0.35, 0.74, 0.46, 0.08, 1040, 0], loss="soft_l1", f_scale=6
    )
    mat = camera(fit.x)
    plane = np.column_stack((mat[:, :2], mat[:, 3] + config["top_z_m"] * mat[:, 2]))
    errors = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    if not fit.success or np.median(errors) > 15:
        raise ValueError("training camera anchors do not match the recorded arm")
    return {
        "pixel_to_xy": np.linalg.inv(plane).tolist(),
        "median_error_px": float(np.median(errors)),
    }
