"""Offline smoke tests for a running local tool server. No DFC launch or robot is needed."""

import argparse
import json
from pathlib import Path

import numpy as np

from dual_flexiv_control.tools import CuRobo, CuTAMP, Molmo, SAM3


def box(xyz, size):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    return dict(pose=pose, size=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ports = dict(sam3=28191, molmo=28194, curobo=28195, cutamp=28196)
    parser.add_argument("tool", choices=ports)
    parser.add_argument("--port", type=int)
    parser.add_argument("--model", type=Path, default=Path.home() / "dfc-gpu/open.json")
    parser.add_argument("--image", type=Path,
                        default=Path.home() / "dfc-perception/repos/sam3/assets/images/truck.jpg")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port or ports[args.tool]}"
    if args.tool in ("sam3", "molmo"):
        from PIL import Image

        rgb = np.asarray(Image.open(args.image).convert("RGB").resize((480, 320)))
        if args.tool == "sam3":
            sam = SAM3(url)
            assert sam.segment_point(rgb, 240, 160).masks.any()
            assert sam.segment_box(rgb, [30, 40, 440, 280]).masks.any()
            result = sam.track((np.roll(rgb, i, axis=1) for i in range(36)), "truck")
            print(result.boxes, result.scores)
            assert result.masks.any()
        else:
            molmo = Molmo(url, timeout_s=120)
            point = molmo.point_prompt(rgb, "the truck")
            print("Truck point", point)
            assert point and molmo.query_yes_no("Is there a truck?", rgb)
        return

    spec = json.loads(args.model.read_text())
    side = spec["side"]
    if args.tool == "cutamp":
        q = [.6747961, -.34336057, -.33904409, 1.92398345, .09854607, .63566744, -1.07569933]
        result = CuTAMP(url).plan(side, q, [box([.43, .10, .035], [.025, .025, .05])],
                                  [box([.44, -.15, .005], [.22, .2, .01])], {0: 0}, steps=350)
        print("Satisfying particles", result["satisfying"])
        assert result["satisfying"] > 0
        assert result["ends"][-1] == len(result["q"])
        assert result["events"][:, 1].tolist() == [1, 0]
        return

    c = CuRobo(url)
    q = np.asarray(spec["test_q"])
    flange = np.asarray(spec["test_fk"])
    obs = box(flange[:3, 3] + flange[:3, 2] * .26, [.02] * 3)
    held = {"spheres": [[0, 0, .26, .02]]}
    assert c.validate_joint_trajectory_robot(side, [q], obstacles=[obs])[0]
    assert not c.validate_joint_trajectory_grasped(side, [q], held, obstacles=[obs])[0]
    assert c.validate_joint_trajectory_robot(side, [q], obstacles=[obs])[0]
    target = flange.copy()
    target[2, 3] += .03
    print("IK", c.solve_ik(side, q, target, obstacles=[]))
    print("Linear samples", len(c.plan_directed_linear(side, q, target, [0, 0, 1], obstacles=[])["q"]))
    print("Planned samples", len(c.plan_to_pose(side, q, target, obstacles=[])["q"]))


if __name__ == "__main__":
    main()
