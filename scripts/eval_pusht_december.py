"""Evaluate the December Extra hard scene separately from the November panel.

Use --also-hard to fill missing Plot Designer Hard (dashboard medium) cells.
Resets, simulation, scoring and noise are identical to the original panel. Only
the two camera views for Extra hard change. No refitting or hardware outcomes.
"""

import argparse
import json
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_candidates as candidates

from dual_flexiv_control.real2sim.pusht.closed_loop import camera

rank, loop = candidates.rank, candidates.loop
ASSETS = ("hard.npz", "wrist_texture.npy", "wrist.png", "static_top.npy")


# Manually sampled swatches in the December training videos. The six
# static exposure clusters form three repeating LED phases. Compare the same
# frame in each wrist clip to estimate its independent auto exposure.
LIGHT = np.array(
    [[1, 53, 170], [1, 96, 127], [65, 18, 26], [1, 83, 45], [1, 85, 84], [83, 4, 6]]
)
CAP = [(0, 129, 249), (0, 120, 151), (25, 5, 1), (0, 110, 39), (0, 101, 86), (47, 2, 0)]
SIDE = [(0, 84, 140), (0, 73, 65), (54, 7, 2), (8, 61, 2), (4, 55, 23), (70, 2, 0)]
WRIST = np.array([[0, 73, 250], [0, 129, 181], [101, 12, 24]], dtype=np.float32)
PHASE = np.array([0, 1, 2, 1, 1, 2])
BASE_BLOCK = camera.block


def light_phase(seed, position, tick):
    """Roughly 47 ticks per phase, with the same start phase across policies."""
    offset = np.random.default_rng([seed, position, 173]).integers(3 * 47)
    return ((tick + offset) // 47) % 3


def colored_block(img, hs, xy, color, *, wrist=False):
    if wrist:
        return BASE_BLOCK(img, hs, xy, color, wrist=True)
    mean = img[::4, ::4].mean(axis=(0, 1))
    palette = np.linalg.norm(LIGHT - mean, axis=1).argmin()
    top, base = [camera.polygon(h, xy) for h in hs]
    cv2 = loop.cv2
    cv2.fillPoly(img, [base], SIDE[palette], cv2.LINE_AA)
    for i in range(8):
        cv2.fillConvexPoly(
            img,
            np.array([top[i - 1], top[i], base[i], base[i - 1]]),
            SIDE[palette],
            cv2.LINE_AA,
        )
    cv2.fillPoly(img, [top], CAP[palette], cv2.LINE_AA)


class PhaseIndex:
    """Restrict the original nearest-arm lookup to the current light phase."""

    def __init__(self, tree, members):
        self.indices = np.flatnonzero(members)
        if not len(self.indices):
            raise ValueError("no references for lighting phase")
        self.tree = camera.cKDTree(tree.data[self.indices])

    def query(self, pt):
        d, i = self.tree.query(pt)
        return d, self.indices[i]


class DecemberCameras(camera.Cameras):
    def __init__(self, path, name, trials=None):
        if name != "hard":
            raise ValueError("December scene only applies to Extra hard")
        top = np.load(path / "static_top.npy", allow_pickle=False)
        if top.shape != (3, 3) or not np.isfinite(top).all():
            raise ValueError("invalid static projection")
        with patch.dict(camera.TOP, hard=top):
            super().__init__(path, name)
        texture = np.load(path / "wrist_texture.npy", allow_pickle=False)
        if self.texture.shape != texture.shape or texture.dtype != np.uint8:
            raise ValueError("invalid wrist texture")
        self.texture = texture
        self.trials = trials
        mean = self.images[:, ::4, ::4].mean(axis=(1, 2))
        palette = np.linalg.norm(mean[:, None] - LIGHT, axis=2).argmin(axis=1)
        self.lookup = [PhaseIndex(self.tree, PHASE[palette] == i) for i in range(3)]
        self.fabric = texture[::10, ::10].mean(axis=(0, 1)) * 0.85

    def draw(self, pose, tip, goal, *, wrist_state=None, phase=None):
        if phase is None:
            trial, seed = self.trials[id(goal)]
            phase = light_phase(seed, trial.case["position"], trial.env.frame)
        self.tree = self.lookup[phase]
        _, idx = self.tree.query(np.r_[tip - goal[:2], 0.32 * goal[:2]])
        # Undo the generic, bounded tint and apply the synchronized wrist
        # measurement. Never derive exposure from the rendered T position.
        white = self.images[idx, ::9, ::9].mean(axis=(0, 1))
        tint = np.clip((white + 10) / (white.mean() + 10), 0.65, 1.35)
        gain = np.maximum(WRIST[phase], 2) / (self.fabric * tint)
        with patch.object(camera, "block", colored_block):
            pair = super().draw(pose, tip, goal, wrist_state=wrist_state)
        pair[1] = np.clip(pair[1] * np.float32(gain), 0, 255).astype(np.uint8)
        return pair


@contextmanager
def december_scene():
    """Expose each trial's simulated clock to its camera, never hardware timing."""
    original = loop.Trial
    trials = {}

    def register(m, case, seed, limit):
        trial = original(m, case, seed, limit)
        # The rollout passes each trial's unique goal array to draw by reference.
        trials[id(trial.env.goal)] = trial, seed
        return trial

    with (
        patch.object(loop, "Trial", register),
        patch.object(loop, "Cameras", partial(DecemberCameras, trials=trials)),
    ):
        yield


def signature(base, frozen, prompt):
    return {
        "revision": base.name,
        "frozen": rank.digest(frozen),
        "panel": frozen["settings"]["panel"],
        "prompt": prompt,
        "wrapper_sha256": loop.hash_file(Path(__file__)),
        "candidate_sha256": loop.hash_file(Path(candidates.__file__)),
        "december_assets": {
            f: loop.hash_file(base / "december/assets" / f) for f in ASSETS
        },
    }


def prepare(base, frozen, common, items, conditions):
    for name, item in items.items():
        if (
            item["input"].get("recorded_norm", item["sha256"]["normalization"])
            != item["sha256"]["normalization"]
        ):
            raise ValueError(f"recorded normalization mismatch for {name}")
        if (
            item["input"].get("converted_sha256", item["sha256"]["weights"])
            != item["sha256"]["weights"]
        ):
            raise ValueError(f"converted weights mismatch for {name}")
        for seed in frozen["settings"]["seeds"]:
            path = base / "december" / str(seed) / name
            record = path / "info.json"
            if path.exists() and not record.exists() and any(path.iterdir()):
                raise ValueError(f"missing provenance in {path}")
            rank.write(
                record,
                {**common, "seed": seed, "item": item, "conditions": conditions},
                immutable=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument("--candidates", type=Path, nargs="+", required=True)
    p.add_argument("--also-hard", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    base = args.root / "closed_loop" / revision
    frozen = json.loads((base / "ranking/stable.json").read_text())
    template, prompt = candidates.training_template(base, frozen)
    common = signature(base, frozen, prompt)
    conditions = ["medium", "hard"] if args.also_hard else ["hard"]
    items = {}
    for src in args.candidates:
        batch = candidates.candidates(src)
        if items.keys() & batch.keys():
            raise ValueError("duplicate candidate")
        items.update(batch)
    prepare(base, frozen, common, items, conditions)
    print("December", list(items), conditions, flush=True)
    if args.prepare_only:
        return

    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    m = candidates.runner.partition(manifest, "train")
    if (
        m["revision"] != revision
        or m["scoring"]["rules"]["calibrated"] != template["rule"]
    ):
        raise ValueError("snapshot mismatch")
    loop.cv2.setNumThreads(1)
    opt = SimpleNamespace(
        positions=20,
        limit=None,
        control=template["control"],
        control_fit=loop.load_control(base, m),
        wrist="color",
        track_wrist=True,
        adapter=WristRGB.load(base / "wrist/color.safetensors", revision),
    )
    del m["episodes"]
    net = JejuPolicy()
    groups = candidates.candidate_groups(items, prompt, template["cases"])
    for key, group in groups.items():
        _, cond = key
        if cond not in conditions:
            continue
        # The frozen rollout module binds its camera class at import. Scope
        # the substitution to this condition and restore it even on failure.
        scene = cond == "hard"
        assets = base / "december/assets" if scene else base / "assets"
        with december_scene() if scene else nullcontext():
            for opt.seed in frozen["settings"]["seeds"]:
                dest = base / "december" / str(opt.seed)
                loop.run_group(opt, m, key, group, net, assets, dest)


if __name__ == "__main__":
    main()
