"""Register wooden tower probes from DFC's pre-sweep geometry and qpos commands."""

import numpy as np

from ..tools.rig_model import base_in_mount
from . import servo
from .records import segments

PREFIX = 4
HORIZON = 16


def tip_path(model, tool, track, center, joints):
    mount = base_in_mount(track.side)[:3, :3]
    tcp = np.array([model.fk(q, tool=tool) for q in joints])
    return (tcp[:, :3, 3] - center) @ mount.T, tcp[:, :3, 2] @ mount.T


def register(track, result, model, tool, config, weights):
    """One crossing of the approach corridor per visit, including re-pushes.

    Only initial geometry and the height reference are context. No final skill result,
    ranking, peak, or reported contact distance goes to the candidate.
    """
    tower = result.get("tower", {})
    top = result.get("top", {})
    # Earlier policies touched the top. The new turn measures height before
    # contact from the calibrated tabletop and records no synthetic touch.
    gap = tower.get("gap_m", 0.0)
    if not top.get("felt"):
        if (top.get("reference") != "calibrated_table" or top.get("offset_m") != 0.0
                or not tower.get("layers") or not isinstance(top.get("height_m"), (float, int))
                or not abs(top["height_m"] - tower["layers"] * config["block_size"][2]) <= .006):
            return [], None
    if gap not in (0.0, 0.002) or not tower.get("end_on_layers"):
        return [], None
    # The modeled orientation and camera measurement assume even layers face the poker.
    if any(layer % 2 for layer in tower["end_on_layers"]):
        return [], None
    side = result.get("poker", "right")
    if side != track.side or result.get("approach") not in ("left_arm_handoff", "right_arm"):
        return [], None
    length, width, height = config["block_size"]
    pitch = width + gap
    center = np.array(tower["center_base"])
    xyz, axes = tip_path(model, tool, track, center, track.target)
    sign = 1 if side == "left" else -1
    # Express both approaches as +x, +y toward skill slot +1.
    xyz[:, :2] *= sign
    axes[:, :2] *= sign
    xyz[:, 2] -= top["offset_m"]
    x, _y, z = xyz.T
    near = (
        (x > -length / 2 - 0.029)
        & (x < -0.015)
        & (axes[:, 0] > 0.92)
        & (z > 0)
        & (z < tower["layers"] * height - 0.012)
    )
    events = []
    stop = 0
    for span in segments(near):
        i, end = span.start, span.stop
        if end - i < 10 or i < 5:
            continue
        # Use the approach direction to correct the small tower yaw.
        direction = axes[i, :2] / np.linalg.norm(axes[i, :2])
        lateral = xyz[i, :2] @ [-direction[1], direction[0]]
        slot = round(lateral / pitch)
        layer = int(np.floor(z[i] / height)) + 1
        if abs(slot) > 1 or layer not in tower["end_on_layers"]:
            continue
        stop = end
        if not np.isfinite(track.axial[i - 4 : end]).all():
            continue
        baseline = np.median(track.axial[i - 4 : i + 2])
        load = track.axial - baseline
        distance = xyz[:, :2] @ direction
        hits = np.flatnonzero((distance[i:end] > -length / 2 - 0.019) & (load[i:end] >= 0.22))
        if not len(hits):
            continue
        contact = int(i + hits[0])
        if contact + HORIZON >= len(x) or not np.isfinite(load[contact : contact + HORIZON + 1]).all():
            continue
        window = slice(contact - PREFIX + 1, contact + 1 + HORIZON)
        # Ragged controller ticks are replayed on the recorder's nominal 15 Hz grid.
        if np.max(np.abs(np.diff(track.time[window]) - 1 / 15)) > 0.025:
            continue
        events.append(
            {
                "frame": track.start + contact,
                "layer": layer,
                "slot": slot,
                "above": tower["layers"] - layer,
                "start": track.start + i,
                "end": track.start + end,
                "face_mm": float(1000 * (distance[contact] + length / 2)),
                "force": load[window].copy(),
                "travel": (distance[window] - distance[contact]) * 1000,
            }
        )
    if not events:
        return [], None

    # A second, independent check: one continuous physical rollout after the
    # FIRST touch. No subsequent measured state, wrench or contact resets.
    first = events[0]
    start = first["frame"] - track.start
    prediction = servo.predict(weights, track.target)
    path, _ = tip_path(model, tool, track, center, prediction[start:stop])
    path[:, :2] *= sign
    axis = axes[start, :2] / np.linalg.norm(axes[start, :2])
    path[:, :2] = path[:, :2] @ np.array([[axis[0], -axis[1]], [axis[1], axis[0]]])
    origin = path[0] - [-length / 2, first["slot"] * pitch, (first["layer"] - 0.5) * height]
    path -= origin
    probe = {
        "layers": tower["layers"],
        "gap_m": gap,
        "tip": path,
        "times": track.time[start:stop] - track.time[start],
        "frame": first["frame"],
        "origin": origin,
        "yaw": np.arctan2(axis[1], axis[0]),
        "poker": side,
        "center_base": center,
        "history": track.target[start - servo.TAPS : start],
        "commands": track.target[start:stop],
    }
    return events, probe
