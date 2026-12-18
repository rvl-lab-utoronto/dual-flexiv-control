"""Offline measurements for reviewing a single wooden layer."""

import numpy as np


def target_reference(parameters, target_xy_mm):
    """Project the top of the desired layer into the calibrated static left image."""
    from dual_flexiv_control.tools.rig_model import base_in_mount

    base = base_in_mount(parameters["side"])
    table = parameters["table"]
    pose = base @ np.asarray(table["pose"])
    z = pose[:3, 2]
    x = np.array([1., 0., 0.]) - z * z[0]
    x /= np.linalg.norm(x)
    axes = np.column_stack((x, np.cross(z, x)))
    height = table["size"][2] / 2 + parameters["block_size_m"][2]
    # Tabletop origin is the mount origin projected onto the plane.
    center = z * (pose[:3, 3] @ z + height) + axes @ (np.asarray(target_xy_mm) / 1000)
    camera = np.linalg.inv(base @ parameters["T_base_camera"])
    projection = parameters["K"] @ camera[:3]

    def pixel(dx, dy):
        uvw = projection @ np.r_[center + axes @ [dx, dy], 1.]
        if not np.isfinite(uvw).all() or uvw[2] <= 0:
            raise ValueError("Invalid static view")
        return (uvw[:2] / uvw[2]).round(2).tolist()

    return {"camera": parameters["left_camera"], "image_size": parameters["image_size"],
            "top_face_target_px": pixel(0, 0), "plus_50mm_x_px": pixel(.05, 0),
            "plus_50mm_y_px": pixel(0, .05)}


def launch_reference(options, report, evidence):
    """Require the same calibration and committed profile as the physical run."""
    from .library import LibraryError
    from .reflection_replay import _snapshot

    try:
        _, _, parameters = _snapshot(options.runtime, options.skills_dir, report)
        return target_reference(parameters, evidence["report"]["arguments"]["target_xy_mm"])
    except (LibraryError, KeyError, TypeError, ValueError, OSError, np.linalg.LinAlgError):
        return {"unavailable": "Could not verify the launch calibration and target."}


def motion_summary(chunks):
    """Summarize measured TCP twist. Treat missing intervals as unknown, never as rests."""
    if not chunks:
        return None
    bins, twists = map(np.concatenate, zip(*chunks))
    # Average in 100 ms windows to suppress sensor noise and rate-dependent differences.
    ids, first, counts = np.unique(bins, return_index=True, return_counts=True)
    means = np.add.reduceat(twists, first, axis=0) / counts[:, None]
    linear = np.linalg.norm(means[:, :3], axis=1)
    angular = np.linalg.norm(means[:, 3:], axis=1)
    moving = (linear >= .005) | (angular >= .05)
    active = np.flatnonzero(moving)
    # A pause needs motion on both sides and no missing windows in between.
    idle = np.diff(active) - 1
    pauses = idle[(idle >= 5) & (np.diff(ids[active]) == idle + 1)]
    adjacent = (np.diff(ids) == 1) & (moving[1:] | moving[:-1])
    changes = np.linalg.norm(np.diff(means[:, :3], axis=0)[adjacent], axis=1)
    return {"active_s": round(len(active) / 10, 1), "internal_pauses_ge_0_5s": len(pauses),
            "paused_s": round(int(pauses.sum()) / 10, 1),
            "missing_windows": int(ids[-1] - ids[0] + 1 - len(ids)),
            "p95_linear_velocity_change_m_s_per_100ms": (
                round(float(np.percentile(changes, 95)), 4) if changes.size else None)}
