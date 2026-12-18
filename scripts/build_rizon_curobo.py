"""Generate a host-only Rizon4s cuRobo model from DFC's URDF and collision hulls."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from dual_flexiv_control.tools.kinematics import DEFAULT_URDF, ArmKinematics
from dual_flexiv_control.tools.mesh_collision import Tool, load_library, tool_parts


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


def model(side, wrist, width, tcp_z):
    lib = load_library()
    arm = ArmKinematics()
    names = ["link" + str(i) for i in range(1, 8)]
    # The fixed base belongs to the static rig, not the moving chain.
    bodies = {name: [s for h in lib[name]["hulls"] for s in spheres(np.array(h["vertices"]), .065)]
              for name in names}
    parts = tool_parts(lib, Tool(gripper_width_m=width, wrist_camera=wrist), side)
    bodies["flange"] = [s for name, hulls in parts for v in hulls
                        for s in spheres(v, .02 if "bar" in name or "finger" in name else .04)]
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--wrist-camera", action="store_true")
    parser.add_argument("--width", type=float, default=.05, help="fixed GN01 jaw opening in metres")
    parser.add_argument("--tcp-z", type=float, required=True, help="cuTAMP grasp center along flange Z in m")
    args = parser.parse_args()
    if not (0 < args.width <= .1 and 0 < args.tcp_z <= .3):
        parser.error("check jaw opening and grasp center")
    args.output.write_text(json.dumps(model(args.side, args.wrist_camera, args.width, args.tcp_z), indent=2))
