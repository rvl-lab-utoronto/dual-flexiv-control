"""Generate a host-only Rizon4s cuRobo model from DFC's URDF and collision hulls."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from dual_flexiv_control.tools.kinematics import DEFAULT_URDF, ArmKinematics
from dual_flexiv_control.tools.mesh_collision import Tool, load_library, tool_parts
from dual_flexiv_control.tools.rig_model import base_in_mount


def spheres(vertices, pitch):
    """Cover a convex hull with balls. Preserve the free space between the two fingers."""
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    counts = np.maximum(1, np.ceil((hi - lo) / pitch).astype(int))
    if pitch > .05:
        longest = np.argmax(counts)
        counts[np.arange(3) != longest] = 1
    step = (hi - lo) / counts
    radius = float(np.linalg.norm(step) / 2)
    for idx in product(*(range(n) for n in counts)):
        center = lo + (np.array(idx) + .5) * step
        yield dict(center=center.tolist(), radius=radius)


def fitted(vertices, pitch, swell):
    """Cover a convex hull with balls that stand out of it by about ``swell`` at most.

    The jaw works among the things it grips: balls on the hull's bounding box (``spheres``) make a 9 mm
    finger a 3 cm one, and a planner then finds no room beside a block whose neighbours lie a finger's
    width away. Here the grid follows the hull's own axes, cells that lie outside it are dropped, and
    each ball's middle is moved inside until the ball stands out by ``swell`` (a thin hull: until it
    sits on the hull's middle)."""
    hull = ConvexHull(vertices)
    normals, offsets = hull.equations[:, :3], hull.equations[:, 3]
    corners = vertices[hull.vertices]
    middle = corners.mean(axis=0)
    axes = np.linalg.svd(corners - middle)[2]
    own = (corners - middle) @ axes.T
    lo, hi = own.min(axis=0), own.max(axis=0)
    counts = np.maximum(1, np.ceil((hi - lo) / pitch).astype(int))
    step = (hi - lo) / counts
    radius = float(np.linalg.norm(step) / 2)
    depth = max(0., min(radius - swell, float((hi - lo).min()) / 2))
    kept = []
    for idx in product(*(range(n) for n in counts)):
        center = middle + (lo + (np.array(idx) + .5) * step) @ axes
        if (normals @ center + offsets).max() > radius:
            continue  # the whole cell lies outside the hull
        for _ in range(12):
            out = normals @ center + offsets
            worst = int(out.argmax())
            if out[worst] <= -depth + 1e-6:
                break
            center = center - normals[worst] * (out[worst] + depth)
        if all(np.linalg.norm(center - other) > pitch / 4 for other in kept):
            kept.append(center)
    return [dict(center=center.tolist(), radius=radius) for center in kept]


def model(side, wrist, width, tcp_z):
    lib = load_library()
    arm = ArmKinematics()
    names = ["link" + str(i) for i in range(1, 8)]
    # The fixed base belongs to the static rig, not the moving chain.
    bodies = {name: [s for h in lib[name]["hulls"] for s in spheres(np.array(h["vertices"]), .065)]
              for name in names}
    parts = tool_parts(lib, Tool(gripper_width_m=width, wrist_camera=wrist), side)
    # The jaw's moving parts are fitted closely (see ``fitted``); the rest keeps its coarse cover.
    bodies["flange"] = [s for name, hulls in parts for v in hulls
                        for s in (fitted(np.asarray(v), .02 if "bar" in name else .012 if "mount" in name else .008, .002)
                                  if "bar" in name or "finger" in name else spheres(v, .04))]
    links = [*names, "flange", "attached_object"]
    ignore = {name: links[i + 1:i + 3] for i, name in enumerate(links)}
    # Tool bracket and cable stubs are rigidly mounted over the wrist.
    ignore["link5"].append("flange")
    attach = dict(parent_link_name="flange", link_name="attached_object",
                  fixed_transform=[0, 0, 0, 1, 0, 0, 0], joint_type="FIXED", joint_name="attach_joint")
    q = [0., 0., 0., 1.5707963, 0., 0., 0.]
    space = dict(joint_names=[f"joint{i}" for i in range(1, 8)], retract_config=q,
                 null_space_weight=[1.] * 7, cspace_distance_weight=[1.] * 7,
                 max_acceleration=5., max_jerk=100.)
    kin = dict(urdf_path=str(DEFAULT_URDF), asset_root_path=str(DEFAULT_URDF.parent),
               base_link="base_link", ee_link="flange", collision_link_names=links,
               collision_spheres=bodies, collision_sphere_buffer=0., self_collision_ignore=ignore,
               self_collision_buffer=dict.fromkeys(links, 0.), extra_links={"attached_object": attach},
               extra_collision_spheres={"attached_object": 64}, cspace=space)
    return dict(robot_cfg=dict(kinematics=kin), side=side, width=width, tcp_z=tcp_z,
                test_q=q, test_fk=arm.fk(q).tolist())


def level(spec, side, urdf):
    """Root the model in the rig's mount frame, whose z axis is up, in place of the arm's own base
    frame: on this rig the bases are tilted, and cuTAMP takes "up" to be its world's z. ``urdf`` is
    written as the arm's URDF with its base placed in that frame."""
    from scipy.spatial.transform import Rotation

    base = base_in_mount(side)
    text = DEFAULT_URDF.read_text()
    start = text.index('<joint name="base_joint" type="fixed">')
    old = '<origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>'
    at = text.index(old, start)
    if at > text.index("</joint>", start):
        raise SystemExit("the URDF's base joint is not where this script expects it")
    rpy = Rotation.from_matrix(base[:3, :3]).as_euler("xyz")
    new = '<origin rpy="{} {} {}" xyz="{} {} {}"/>'.format(*(repr(float(v)) for v in (*rpy, *base[:3, 3])))
    urdf.write_text(text[:at] + new + text[at + len(old):])
    kin = spec["robot_cfg"]["kinematics"]
    kin["urdf_path"], kin["base_link"] = str(urdf), "world"
    spec["world_from_base"] = base.tolist()
    spec["test_fk"] = (base @ np.array(spec["test_fk"])).tolist()
    return spec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--wrist-camera", action="store_true")
    parser.add_argument("--width", type=float, default=.05, help="fixed GN01 jaw opening in metres")
    parser.add_argument("--tcp-z", type=float, required=True, help="cuTAMP grasp center along flange Z in m")
    parser.add_argument("--level", action="store_true",
                        help="root the model in the mount frame (z up), as cuTAMP needs; writes OUTPUT.urdf beside it")
    args = parser.parse_args()
    if not (0 < args.width <= .1 and 0 < args.tcp_z <= .3):
        parser.error("check jaw opening and grasp center")
    spec = model(args.side, args.wrist_camera, args.width, args.tcp_z)
    if args.level:
        spec = level(spec, args.side, args.output.with_suffix(".urdf").resolve())
    args.output.write_text(json.dumps(spec, indent=2))
