"""Run the offline converted Jeju policies with closed-loop visual feedback."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
for site in (BASE / "outputs/real2sim/pusht-venv/lib").glob("python*/site-packages"):
    if site.parent.name == f"python{sys.version_info.major}.{sys.version_info.minor}":
        sys.path.append(str(site))

import cv2
import numpy as np

from dual_flexiv_control.real2sim.pusht import identify, physics, policy, success
from dual_flexiv_control.real2sim.pusht.closed_loop import controller
from dual_flexiv_control.real2sim.pusht.closed_loop.camera import Cameras, view
from dual_flexiv_control.real2sim.pusht.closed_loop.data import groups
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


class Trial:
    def __init__(self, m, e, seed, limit):
        self.env = policy.Environment(m, e, mode="qpos")
        self.case = e
        self.rule = m["scoring"]["rules"]["calibrated"]
        self.limit = min(limit or e["budget"], e["budget"])
        self.rng = np.random.default_rng([seed, e["position"]])
        self.posture = e["at"][:10] >= "2026-11-18"
        # The most common request stride and actual handover differ by one tick.
        self.stride, self.handover = (12, 3) if self.posture else (11, 4)
        if e["at"][:10] == "2026-11-19" and e["condition"] == "default":
            self.handover = 4
        self.home = (
            np.array(e["home"], dtype=float)
            if e.get("home") is not None
            else controller.HOME
        )
        self.pose = [self.env.pose.copy()]
        self.q = [self.env.q.copy()]
        self.tip = [self.env.tip.copy()]
        self.eef = [self.env.eef_y_m()]
        self.ious = [success.overlaps(self.pose, self.env.goal)[0]]
        self.previous = self.pending = None
        self.done = success.passed(self.ious, self.eef, self.rule)

    def configure_control(self, fit, seed, sampled=True):
        """Calibrate a next-tick response and the request/handover schedule."""
        self.env.weights = np.asarray(fit["servo" if self.posture else "early_servo"])
        if self.posture:
            # Observation q0 and the target about which the first velocity
            # chunk is integrated are distinct on Jeju.
            self.env.history[:] = self.home
        mode = "early" if not self.posture else "standard"
        if self.case["at"][:10] == "2026-11-19" and self.case["condition"] == "default":
            mode = "nov19_nominal"
        self.schedule = fit["timing"][mode]
        # All policies and all starts in a batch share the timing trace.
        # Keep timing separate from the per-position diffusion noise stream.
        self.timing_rng = np.random.default_rng([seed, 8509]) if sampled else None
        self.stride, self.handover = self.next_timing(first=True)

    def next_timing(self, first=False):
        s = self.schedule
        if self.timing_rng is None:
            prefix = "initial_" if first else ""
            return s[prefix + "stride"], s[prefix + "handover"]
        rows = (
            s["first"]
            if first
            else s["conditional"].get(f"{self.stride},{self.handover}", s["steady"])
        )
        weights = np.asarray([r[2] for r in rows], dtype=float)
        stride, handover, _ = rows[
            self.timing_rng.choice(len(rows), p=weights / weights.sum())
        ]
        if not 0 < handover <= 16 - stride or stride < handover:
            raise ValueError("invalid recorded RTC overlap")
        return stride, handover

    def advance(self, norm, actions):
        env = self.env
        targets = controller.integrate(
            env.history[-1],
            np.ascontiguousarray(actions[:, :7], dtype=float),
            self.posture,
            self.home,
        )
        n = (
            16
            if hasattr(self, "schedule") and env.frame + 16 >= self.limit
            else self.stride
        )
        committed = targets[:n].copy()
        if self.pending is not None:
            count = len(self.pending) if hasattr(self, "schedule") else self.handover
            committed[:count] = self.pending[:count]
        self.pending = targets[self.stride :]
        self.previous = norm[self.stride :].copy()
        if hasattr(self, "schedule"):
            # The tail and its handover belong to this request. The new
            # stride governs when to ask again, after committing that tail.
            self.pending = self.pending[: self.handover].copy()
            self.stride, self.handover = self.next_timing()
        self.commit(committed)

    def commit(self, committed):
        env = self.env
        before = len(self.pose)
        for target in committed[: self.limit - env.frame]:
            # Same fitted FIR and contact law as the generic environment. Reuse
            # the analytic FK here to also compute the return test at each tick.
            env.history[:-1] = env.history[1:]
            env.history[-1] = target
            env.q = target + np.einsum(
                "kj,jk->j", np.diff(env.history, axis=0), env.weights
            )
            p, r, _ = controller.forward(env.q)
            new = identify.transform(
                p[:2] + (0.0004 + env.extension) * r[:2, 2], env.correction
            )
            env.pose = np.array(
                physics._step(*env.pose, *env.tip, *(new - env.tip), *env.params)
            )
            env.tip = new
            env.frame += 1
            self.q.append(env.q)
            self.pose.append(env.pose)
            self.tip.append(env.tip)
            self.eef.append(p[1] + 0.0004 * r[1, 2])
        overlap = success.overlaps(self.pose[before:], env.goal)
        self.ious.extend(overlap)
        self.done = env.frame >= self.limit or success.passed(
            overlap, self.eef[before:], self.rule
        )

    def save(self, path):
        e = success.evidence(self.ious, self.eef, self.rule)
        count = (
            None if e["first_success_frame"] is None else e["first_success_frame"] + 1
        )
        arrays = {
            k: np.asarray(getattr(self, k)[:count])
            for k in ("q", "pose", "tip", "eef", "ious")
        }
        if not all(np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("nonfinite trajectory")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial.npz")
        np.savez(
            tmp, **arrays, goal=self.env.goal, budget=self.limit, case=self.case["id"]
        )
        tmp.replace(path)


def run_group(args, m, key, g, net, assets, out):
    ds, condition = key
    settings = g["settings"]
    cases = g["cases"][: args.positions]
    pending = [e for e in cases if not (out / e["id"]).exists()]
    if not pending:
        return
    if g["server"] is None:
        raise FileNotFoundError(settings["checkpoint"])
    print(ds, condition, len(pending), flush=True)
    net.load(g["server"], settings["prompt"])
    cam = Cameras(assets, view(condition, settings["camera"]))
    start = time.monotonic()
    active = [Trial(m, e, args.seed, args.limit) for e in pending]
    if getattr(args, "control_fit", None) is not None:
        for t in active:
            t.configure_control(args.control_fit, args.seed, args.control == "sampled")
    iteration = 0
    while active:
        for t in active:
            if t.done:
                t.save(out / t.case["id"])
        active = [t for t in active if not t.done]
        if not active:
            break
        imgs = []
        for t in active:
            state = None
            if getattr(args, "track_wrist", False):
                # The physical wrist frame is one tick older than proprioception.
                k = -2 if len(t.q) > 1 else -1
                state = t.pose[k], t.tip[k], t.q[k]
            imgs.append(cam.draw(t.env.pose, t.env.tip, t.env.goal, wrist_state=state))
        if getattr(args, "adapter", None) is not None:
            imgs = np.stack(imgs)
            velocity = None
            if args.wrist == "motion":
                velocity = np.concatenate(
                    [
                        controller.wrist_motion(t.q[-3:], [min(2, len(t.q) - 1)])
                        for t in active
                    ]
                )
            imgs[:, 1] = args.adapter.apply_rgb(imgs[:, 1].copy(), velocity)
        state = np.array([np.r_[t.env.q, 0.0] for t in active])
        noise = np.stack(
            [t.rng.standard_normal((16, 32), dtype=np.float32) for t in active]
        )
        prev = None if not iteration else np.stack([t.previous for t in active])
        norm, act = net.predict(imgs, state, prev, noise)
        if not np.isfinite(act).all():
            raise ValueError("nonfinite prediction")
        for t, n, a in zip(active, norm, act, strict=True):
            t.advance(n, a)
        iteration += 1
        if iteration % 25 == 0 or iteration == 1:
            print(
                active[0].env.frame,
                len(active),
                "active",
                round(time.monotonic() - start, 1),
                "s",
                "placement",
                np.round(np.percentile([max(t.ious) for t in active], [25, 50, 75]), 2),
                "sample tip",
                active[0].env.tip.round(3),
                flush=True,
            )
    print("finished", ds, condition, round(time.monotonic() - start, 1), flush=True)


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_control(path, m):
    fit = json.loads((path / "control_fit.json").read_text())
    expected = sorted(e["id"] for e in m["episodes"] if e["split"] == "train")
    if fit["revision"] != path.name or sorted(fit["training_episodes"]) != expected:
        raise ValueError("control calibration does not match the training split")
    return fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "outputs/real2sim/pusht")
    parser.add_argument(
        "--camera", type=Path, default=BASE / "datasets/jeju_pusht/camera"
    )
    parser.add_argument("--run", required=True)
    parser.add_argument(
        "--partition",
        choices=("train", "holdout", "all"),
        default="train",
        help="training by default. Reserve holdout for the final frozen evaluation",
    )
    parser.add_argument(
        "--wrist",
        choices=("raw", "color", "motion"),
        default="raw",
        help="training-split wrist calibration",
    )
    parser.add_argument(
        "--track-wrist",
        action="store_true",
        help="project from measured-model joints one tick before the request",
    )
    parser.add_argument(
        "--control", choices=["legacy", "modal", "sampled"], default="legacy"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--positions", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--select",
        nargs="*",
        help="checkpoint prefix or prefix/condition, in evaluation order",
    )
    args = parser.parse_args()
    if not 1 <= args.positions <= 20 or args.limit is not None and args.limit < 1:
        parser.error("positions must be in [1,20] and limit must be positive")
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    m = json.loads((args.root / "snapshots" / revision / "manifest.json").read_text())
    path = args.root / "closed_loop" / revision
    out = path / args.run
    out.mkdir(parents=True, exist_ok=True)
    m_selected = partition(m, args.partition)
    plan = groups(m_selected, args.camera)
    keys = []
    for prefix in args.select or [""]:
        ckpt, _, cond = prefix.partition("/")
        matches = [
            k
            for k, g in plan.items()
            if g["settings"]["checkpoint"].startswith(ckpt)
            and (not cond or k[1] == cond)
        ]
        if not matches:
            raise ValueError(prefix)
        keys.extend(k for k in matches if k not in keys)
    files = [Path(__file__), *sorted(Path(controller.__file__).parent.glob("*.py"))]
    config = {
        "revision": revision,
        "partition": args.partition,
        "seed": args.seed,
        "limit": args.limit,
        "assets": {
            f.name: hash_file(f)
            for f in sorted((path / "assets").iterdir())
            if f.is_file()
        },
        "plan": {f"{d}/{c}": g["settings"] for (d, c), g in plan.items()},
        "source": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
    if args.wrist != "raw":
        from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import (
            MovingWrist,
            WristRGB,
        )

        weights = path / "wrist" / f"{args.wrist}.safetensors"
        cls = MovingWrist if args.wrist == "motion" else WristRGB
        config["wrist"] = args.wrist
        config["wrist_sha256"] = hash_file(weights)
    if args.control != "legacy":
        args.control_fit = load_control(path, m)
        config["control"] = args.control
        config["control_sha256"] = hash_file(path / "control_fit.json")
    if args.track_wrist:
        config["wrist_lag_ticks"] = 1
        config["track_wrist"] = True
    record = out / "run.json"
    if record.exists() and config != json.loads(record.read_text()):
        raise ValueError("choose a fresh run name for new settings")
    if args.wrist != "raw":
        weights_copy = out / weights.name
        if not weights_copy.exists():
            weights_copy.write_bytes(weights.read_bytes())
        if hash_file(weights_copy) != config["wrist_sha256"]:
            raise ValueError("choose a fresh run name for new wrist weights")
        args.adapter = cls.load(weights_copy, revision)
    record.write_text(json.dumps(config, indent=2))
    cv2.setNumThreads(1)
    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy

    net = JejuPolicy()
    for key in keys:
        run_group(args, m_selected, key, plan[key], net, path / "assets", out)


if __name__ == "__main__":
    main()
