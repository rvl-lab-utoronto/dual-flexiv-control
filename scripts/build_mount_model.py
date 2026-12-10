"""Build the rig mount's collision model: the pedestal and the static camera on it.

Writes ``assets/robot/mount_collision.json``: boxes in the mount frame (the
viewer's world: origin midway between the two arm bases, z up). The planner
checks every arm link against them (``tools/rig_model.py``) and the viewer
draws them (the "Mount collision boxes" layer).

    python scripts/build_mount_model.py [--calibration runtime/calibrations/static_stereo.json]

Pedestal: one box per part of the Vention CAD (``pedestal.glb``, git-ignored;
see the assets README), each the part's own bounding box in its own frame, so
tilted plates stay thin. Parts no arm can reach are left out.

Static camera: the ZED 2i's body at the calibrated left-eye pose
(``T_base_camera`` of the calibration file, in that file's arm base frame),
grown by ``CAMERA_PAD_M``, plus a column down to the pedestal top standing in
for its bracket, which is in no CAD we have. Rebuild after the camera is moved
or recalibrated.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from dual_flexiv_control.visualization import geometry
from dual_flexiv_control.tools.rig_model import CAMERA_PAD_M, camera_boxes

OUT = geometry.ASSETS / "mount_collision.json"
#: A part is kept when it comes this close to either arm base (reach with gripper, plus slack).
REACH_M = 1.15
#: Parts thinner than this are given this thickness (plates exported as zero-thickness sheets).
MIN_SIZE_M = 0.002


def pose(rotation=np.eye(3), translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, translation
    return out


def box_distance(box_pose: np.ndarray, size: np.ndarray, point) -> float:
    local = np.linalg.inv(box_pose) @ np.r_[np.asarray(point, dtype=float), 1.0]
    return float(np.linalg.norm(np.maximum(np.abs(local[:3]) - size / 2, 0.0)))


def pedestal_boxes() -> list[dict]:
    scene = trimesh.load(str(geometry.PEDESTAL_GLB))
    placed = pose(Rotation.from_quat(geometry.PED_QUAT_XYZW).as_matrix(), geometry.PED_TRANSLATION)
    bases = [geometry.MOUNTS[side]["translation"] for side in ("left", "right")]
    boxes = []
    for node in sorted(scene.graph.nodes_geometry):
        transform, name = scene.graph[node]
        lo, hi = scene.geometry[name].bounds
        size = np.maximum(hi - lo, MIN_SIZE_M)
        box_pose = placed @ transform @ pose(translation=(lo + hi) / 2)
        if min(box_distance(box_pose, size, base) for base in bases) > REACH_M:
            continue
        boxes.append({"name": f"pedestal:{name}", "part": "pedestal",
                      "pose": box_pose.tolist(), "size": size.tolist()})
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration",
                        default="/home/flexiv/dual-flexiv-control/runtime/calibrations/static_stereo.json")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    calibration = json.loads(Path(args.calibration).read_text())
    boxes = pedestal_boxes()
    corners = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    top_z = max(float(((corners * b["size"]) @ np.asarray(b["pose"])[:3, :3].T
                       + np.asarray(b["pose"])[:3, 3])[:, 2].max()) for b in boxes)
    boxes.extend({"name": name, "part": part, "pose": pose.tolist(), "size": size.tolist()}
                 for name, part, pose, size in camera_boxes(
                     calibration["side"], calibration["T_base_camera"], top_z))
    model = {
        "frame": "mount: origin midway between the two arm bases, z up (the viewer's world)",
        "built": datetime.date.today().isoformat(),
        "sources": {
            "pedestal": "pedestal.glb (Vention CAD), parts within %.2f m of an arm base" % REACH_M,
            "static_camera": f"T_base_camera of {args.calibration} (side {calibration['side']}); "
                             f"ZED 2i body grown {CAMERA_PAD_M * 1e3:.0f} mm",
            "static_camera_stand": "assumed: a column from the camera down to the pedestal top; "
                                   "the bracket is in no CAD",
        },
        "boxes": boxes,
    }
    Path(args.out).write_text(json.dumps(model, indent=1) + "\n")
    print(f"{len(boxes)} boxes -> {args.out} (pedestal top z {top_z:.3f} m)")


if __name__ == "__main__":
    main()
