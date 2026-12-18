"""Compare frozen Jeju policies on the same training-derived hardware resets.

Prediction does not require a hardware rollout for the candidate policy.
The hardware metrics, observed duration and outcome never enter the panel.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_closed_loop as loop
import numpy as np

from dual_flexiv_control.real2sim.pusht.closed_loop import controller
from dual_flexiv_control.real2sim.pusht.closed_loop.data import groups
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition

CONDITIONS = ("nominal", "easy", "medium", "hard")
SLOTS = {
    "nominal": "high_right",
    "easy": "aug_right",
    "medium": "aug_left",
    "hard": "aug_left",
}
RESET = (
    "at",
    "condition",
    "position",
    "initial",
    "q0",
    "goal",
    "home",
    "source",
    "initial_source",
)


def reference_resets(plan, condition):
    """Pick a real reset closest to the other resets at this position.

    Distance sums over the T, fitted goal and orientation. No access to
    outcomes. Restrict the common arm protocol to the post-Nov-18 rigs.
    """
    pool = [
        e
        for (_, c), g in plan.items()
        if c == condition and g["settings"]["camera"] == SLOTS[c]
        for e in g["cases"]
        if e["split"] == "train"
        and e["at"][:10] >= "2026-11-18"
        # Nov 19 nominal used a distinct request cadence. All 20 members
        # of one batch must share a timing distribution and prefix length.
        and not (condition == "nominal" and e["at"][:10] == "2026-11-19")
    ]
    cases = []
    for i in range(20):
        options = sorted([e for e in pool if e["position"] == i], key=lambda e: e["id"])
        if not options:
            raise ValueError(f"no training reset for {condition}/{i}")
        pose = np.asarray([e["initial"] for e in options])
        goal = np.asarray([e["goal"] for e in options])
        angle = pose[:, 2] - goal[:, 2]
        feature = np.c_[
            pose[:, :2] - goal[:, :2],
            goal[:, :2],
            0.1 * np.cos(angle),
            0.1 * np.sin(angle),
        ]
        distance = np.linalg.norm(feature[:, None] - feature[None, :], axis=2).sum(1)
        best = min(
            range(len(options)),
            key=lambda j: (
                options[j]["initial_source"] == "training_position",
                distance[j],
            ),
        )
        case = options[best]
        cases.append(
            {**{k: case[k] for k in RESET}, "reset_source": case["id"], "budget": 1500}
        )
    return cases


def panel_groups(plan, bank):
    """Use a policy's weights and instruction, with a shared task setting."""
    candidates = {}
    for g in plan.values():
        ck = g["settings"]["checkpoint"]
        if (
            ck in candidates
            and candidates[ck]["settings"]["prompt"] != g["settings"]["prompt"]
        ):
            raise ValueError("inconsistent prompt")
        if ck not in candidates or candidates[ck]["server"] is None:
            candidates[ck] = g
    return {
        (ck, cond): {
            "server": g["server"],
            "settings": {**g["settings"], "camera": SLOTS[cond]},
            "cases": [
                dict(e, id=f"{ck}/{cond}/{e['position']:02d}.npz") for e in cases
            ],
        }
        for ck, g in candidates.items()
        for cond, cases in bank.items()
    }


def read_snapshot(root, cam, part):
    revision = json.loads((root / "current.json").read_text())["revision"]
    m = json.loads((root / "snapshots" / revision / "manifest.json").read_text())
    base = root / "closed_loop" / revision
    training = partition(m, "train")
    return training, base, groups(training, cam), groups(partition(m, part), cam)


def select(candidates, selectors):
    keys = []
    for item in selectors:
        prefix, _, condition = item.partition("/")
        matches = [
            k
            for k in candidates
            if k[0].startswith(prefix) and (not condition or k[1] == condition)
        ]
        if len({k[0] for k in matches}) != 1:
            raise ValueError(f"missing or ambiguous policy {item}")
        keys.extend(k for k in matches if k not in keys)
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument(
        "--camera", type=Path, default=loop.BASE / "datasets/jeju_pusht/camera"
    )
    p.add_argument("--run", required=True)
    p.add_argument("--partition", choices=("train", "holdout"), default="train")
    p.add_argument(
        "--select",
        nargs="+",
        required=True,
        help="checkpoint prefix, optionally /condition",
    )
    p.add_argument("--seed", type=int, default=571)
    p.add_argument("--control", choices=["modal", "sampled"], default="sampled")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    m, base, plan, targets = read_snapshot(args.root, args.camera, args.partition)
    bank = {c: reference_resets(plan, c) for c in CONDITIONS}
    candidates = panel_groups(targets, bank)
    keys = select(candidates, args.select)
    args.control_fit = loop.load_control(base, m)
    args.positions = 20
    args.limit = None
    args.wrist = "color"
    args.track_wrist = True
    out = base / "panels" / args.run
    out.mkdir(parents=True, exist_ok=True)
    weights = base / "wrist" / "color.safetensors"
    sources = [
        Path(__file__),
        Path(loop.__file__),
        *sorted(Path(controller.__file__).parent.glob("*.py")),
    ]
    config = {
        "revision": base.name,
        "partition": args.partition,
        "seed": args.seed,
        "control": args.control,
        "control_sha256": loop.hash_file(base / "control_fit.json"),
        "assets": {
            f.name: loop.hash_file(f)
            for f in sorted((base / "assets").iterdir())
            if f.is_file()
        },
        "wrist_sha256": loop.hash_file(weights),
        "source": {p.name: loop.hash_file(p) for p in sources},
        "rule": m["scoring"]["rules"]["calibrated"],
        "cases": bank,
        "policy_settings": {
            k[0]: g["settings"]["prompt"] for k, g in candidates.items()
        },
    }
    record = out / "panel.json"
    if record.exists() and json.loads(record.read_text()) != config:
        raise ValueError("panel settings changed, choose a fresh run name")
    record.write_text(json.dumps(config, indent=2))
    print(record, keys, flush=True)
    if args.prepare_only:
        return
    loop.cv2.setNumThreads(1)
    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    args.adapter = WristRGB.load(weights, base.name)
    net = JejuPolicy()
    for key in keys:
        loop.run_group(args, m, key, candidates[key], net, base / "assets", out)


if __name__ == "__main__":
    main()
