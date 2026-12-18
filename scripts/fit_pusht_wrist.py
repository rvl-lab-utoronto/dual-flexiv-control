"""Paired wrist calibration from the training portion of the Jeju camera cache."""

import argparse
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
site = (
    BASE
    / "outputs/real2sim/pusht-venv/lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
)
if site.exists():
    sys.path.append(str(site))
import cv2
import numpy as np

from dual_flexiv_control.real2sim.pusht import success
from dual_flexiv_control.real2sim.pusht.closed_loop import camera, controller, data
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


def prepare(root, base, plan):
    cv2.setNumThreads(1)
    dest = base / "wrist" / "pairs"
    dest.mkdir(parents=True, exist_ok=True)
    for (_, cond), g in plan.items():
        if any(e["split"] != "train" for e in g["cases"]):
            continue
        ckpt = g["settings"]["checkpoint"]
        key = cond + "_" + g["settings"]["camera"] + "_" + ckpt
        folder = base / "frames" / key
        records = {int(Path(e["id"]).stem[2:]): e for e in g["cases"]}
        rig = None
        for i, wrist in enumerate(sorted(folder.glob("wrist-*.npz"))):
            out = dest / (key + "_" + wrist.name)
            if out.is_file():
                continue
            e = records[int(wrist.stem.split("-")[1])]
            if rig is None:
                rig = camera.Cameras(
                    base / "assets", camera.view(cond, g["settings"]["camera"])
                )
            with np.load(wrist) as w:
                frames = w["frame"]
                poses = w["pose"]
                tips = w["xy"]
                images = w["rgb"]
            if not len(frames):
                continue
            with np.load(root / "observations" / e["file"]) as raw:
                joints = raw["q"][frames]
            goal = np.asarray(e["goal"])
            rendered = np.stack(
                [rig.draw(p, t, goal) for p, t in zip(poses, tips, strict=True)]
            )
            measured = np.stack(
                [
                    cv2.resize(im, (224, 126), interpolation=cv2.INTER_AREA)
                    for im in images
                ]
            )
            # Hold out whole recordings for the sensor diagnostic.
            np.savez(
                out,
                sim=rendered,
                real=measured,
                q=joints,
                frame=frames,
                episode=e["id"],
                iou=success.overlaps(poses, goal),
                check=(i == 0),
                checkpoint=ckpt,
            )
        print(key, flush=True)


def recordings(base, plan, check):
    training = {
        e["id"]: g["settings"]["checkpoint"]
        for g in plan.values()
        for e in g["cases"]
        if e["split"] == "train"
    }
    for path in sorted((base / "wrist" / "pairs").glob("*.npz")):
        with np.load(path) as z:
            if training.get(str(z["episode"])) != str(z["checkpoint"]):
                raise ValueError(f"unexpected calibration input {path}")
            if bool(z["check"]) == check:
                yield z


def fit(base, plan, epochs):
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F

    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    torch.manual_seed(17)
    data = {}
    info = {"revision": base.name}
    for check in (False, True):
        records = []
        for z in recordings(base, plan, check):
            records.append(
                (str(z["episode"]), np.stack([z["sim"][:, 1], z["real"]], axis=1))
            )
        info["check" if check else "fit"] = [name for name, _ in records]
        data[check] = torch.from_numpy(np.concatenate([x for _, x in records])).cuda()
        print("check" if check else "fit", len(records), data[check].shape)
    ref = next(
        g
        for g in plan.values()
        if g["settings"]["checkpoint"].startswith("cba3")
        and all(e["split"] == "train" for e in g["cases"])
    )
    info["encoder"] = ref["settings"]["checkpoint"]
    policy = JejuPolicy()
    policy.load(ref["server"], ref["settings"]["prompt"])
    tower = policy.policy.model.paligemma_with_expert.paligemma.model.vision_tower
    del policy
    tower.eval().requires_grad_(False).to(dtype=torch.bfloat16)
    torch.cuda.empty_cache()

    def features(rgb):
        x = F.pad(rgb, (0, 0, 49, 49)) * 2 - 1
        tokens = tower(pixel_values=x.bfloat16()).last_hidden_state
        return F.normalize(tokens[:, 48:208].float(), dim=-1)

    net = WristRGB().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    size = 32

    def inputs(arr):
        return (arr.permute(1, 0, 4, 2, 3).float() / 255).unbind(0)

    ref_features = {}
    for check, arr in data.items():
        ref_features[check] = torch.cat(
            [features(inputs(batch)[1]).bfloat16() for batch in arr.split(size)]
        )
    info["epochs"] = []
    best = float("inf")
    for epoch in range(epochs + 1):
        stats = {"epoch": epoch}
        if epoch:
            lr = 0.002 if epoch <= epochs * 0.6 else 0.0005
            opt.param_groups[0]["lr"] = lr
            arr = data[False]
            for indices in torch.randperm(len(arr), device="cuda").split(size):
                x, y = inputs(arr[indices])
                pred = net(x)
                err = 1 - (features(pred) * ref_features[False][indices]).sum(-1).mean()
                loss = (
                    err
                    + 0.50 * (y - pred).abs().mean()
                    + 0.15 * (x - pred).abs().mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        errors = []
        with torch.no_grad():
            for batch, target in zip(
                data[True].split(size), ref_features[True].split(size), strict=True
            ):
                x, y = inputs(batch)
                out = (net(x) * 255).round() / 255
                errors.append(
                    torch.stack(
                        [
                            1 - (features(out) * target).sum(-1).mean(1),
                            (y - out).abs().mean((1, 2, 3)),
                            (x - out).abs().mean((1, 2, 3)),
                        ],
                        1,
                    )
                )
        stats.update(
            zip(
                ("feature", "rgb", "change"),
                torch.cat(errors).mean(0).tolist(),
                strict=True,
            )
        )
        print(stats, flush=True)
        info["epochs"].append(stats)
        if stats["feature"] < best:
            best = stats["feature"]
            info["selected"] = epoch
            save_file(
                {k: v.contiguous() for k, v in net.state_dict().items()},
                base / "wrist" / "color.safetensors",
                metadata={"revision": base.name, "epoch": str(epoch)},
            )
        (base / "wrist" / "fit.json").write_text(json.dumps(info, indent=2))


def velocities(root, case, frames):
    with np.load(root / "observations" / case["file"]) as obs:
        return controller.wrist_motion(obs["q"], frames)


def fit_motion(root, base, plan, steps):
    """Match the response of one frozen training policy to paired sensor inputs."""
    import torch
    from safetensors.torch import save_file
    from torch.nn import functional as F

    from dual_flexiv_control.real2sim.pusht.closed_loop import pi05
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import (
        MovingWrist,
        WristRGB,
    )

    torch.manual_seed(39)
    rng = np.random.default_rng(39)
    cfg = json.loads((base / "wrist" / "fit.json").read_text())
    cases = {e["id"]: e for g in plan.values() for e in g["cases"]}
    records = []
    for z in recordings(base, plan, False):
        ep = str(z["episode"])
        if ep not in cfg["fit"]:
            raise ValueError(ep)
        v = velocities(root, cases[ep], z["frame"])
        records.append(
            (z["sim"], z["real"], np.column_stack((z["q"], np.zeros(len(v)))), v)
        )
    imgs, real, states, vel = (np.concatenate(xs) for xs in zip(*records, strict=True))
    ref = next(
        g
        for g in plan.values()
        if g["settings"]["checkpoint"].startswith("bf71")
        and all(e["split"] == "train" for e in g["cases"])
    )
    policy = pi05.JejuPolicy()
    policy.load(ref["server"], ref["settings"]["prompt"])
    model = policy.policy.eval().requires_grad_(False)
    net = MovingWrist().cuda()
    net.color.load_state_dict(
        WristRGB.load(
            base / "wrist" / "color.safetensors", base.name
        ).color.state_dict()
    )
    opt = torch.optim.AdamW(net.motion.parameters(), lr=0.004)
    # A shared noise vector at the start of a denoising trajectory is
    # sufficient to probe the policy. No recorded actions are used.
    projection = []
    hook = model.model.action_out_proj.register_forward_hook(
        lambda m, i, out: projection.append(out)
    )
    size = 4
    history = []
    # Emphasize motions that are rare in the many nearly stationary frames.
    mass = 0.03 + np.clip(np.linalg.norm(vel[:, :2], axis=1), 0, 0.2)
    for step in range(1, steps + 1):
        idx = rng.choice(len(vel), size, replace=False, p=mass / mass.sum())
        batch = policy.batch(imgs[idx], states[idx])
        x = batch[pi05.IMAGES[1]][:, :, 49:-49, :]
        y = torch.as_tensor(real[idx], device="cuda").permute(0, 3, 1, 2).float() / 255
        v = torch.as_tensor(vel[idx], device="cuda")
        pred = net(x, v)
        noise = torch.randn(size, 16, 32, device="cuda")
        time = torch.ones(size, device="cuda")

        def response(rgb, batch, noise, time):
            batch[pi05.IMAGES[1]] = F.pad(rgb, (0, 0, 49, 49))
            images, masks = model._preprocess_images(batch)
            model.model(
                images,
                masks,
                batch[pi05.OBS_LANGUAGE_TOKENS],
                batch[pi05.OBS_LANGUAGE_ATTENTION_MASK],
                torch.zeros_like(noise),
                noise,
                time,
            )
            return projection.pop()[:, :, :7]

        target = response(y, batch, noise, time)
        actual = response(pred, batch, noise, time)
        distance = F.smooth_l1_loss(actual, target, beta=0.05)
        delta = pred - WristRGB.forward(net, x)
        change = delta.abs().mean()
        loss = distance + 0.65 * delta.square().mean() + 0.10 * (pred - y).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.motion.parameters(), 0.5)
        opt.step()
        history.append([float(distance.detach()), float(change.detach())])
        if step % 25 == 0 or step == 1 or step == steps:
            print(
                step,
                np.mean(history[-25:], axis=0),
                torch.cuda.max_memory_allocated() / 1e9,
                flush=True,
            )
            save_file(
                net.state_dict(),
                base / "wrist" / "motion.safetensors",
                metadata={
                    "revision": base.name,
                    "step": str(step),
                    "policy": ref["settings"]["checkpoint"],
                },
            )
            (base / "wrist" / "motion.json").write_text(
                json.dumps(
                    {
                        "steps": step,
                        "losses": history,
                        "policy": ref["settings"]["checkpoint"],
                    },
                    indent=2,
                )
            )
    hook.remove()


def frame_path(base, e, g):
    settings = g["settings"]
    cond = "nominal" if e["condition"] == "default" else e["condition"]
    folder = cond + "_" + settings["camera"] + "_" + settings["checkpoint"]
    i = int(Path(e["id"]).stem[2:])
    return base / "frames" / folder / f"wrist-{i}.npz"


def audit_lag(root, base, plan):
    """Measure table phase stability across a recording for six camera models."""
    from dual_flexiv_control.real2sim.pusht import geometry, render

    rng = np.random.default_rng(66)
    # This mask and wrist calibration are shared across camera positions.
    rig = camera.Cameras(base / "assets", "nominal")
    cases = {e["id"]: (e, g) for g in plan.values() for e in g["cases"]}
    period = 0.075
    residuals = {(delay, track): [] for delay in range(3) for track in (False, True)}
    for recording in recordings(base, plan, False):
        e, g = cases[str(recording["episode"])]
        with np.load(root / "observations" / e["file"]) as obs:
            q = obs["q"]
        xy = geometry.forward(q, 0.25)[:, :2]
        goal = np.asarray(e["goal"])
        c, s = np.cos(goal[2]), np.sin(goal[2])
        axes = np.array([[c, -s], [s, c]])
        phases = {key: [] for key in residuals}
        with np.load(frame_path(base, e, g)) as z:
            for img, pose, tip, k in zip(
                z["rgb"], z["pose"], z["xy"], z["frame"], strict=True
            ):
                # Mask the hand and an expanded footprint of the T on both planes.
                keep = np.uint8(rig.mask == 0)
                if np.linalg.norm(tip - pose[:2]) < 0.4:
                    for plane in rig.wrist:
                        cv2.fillPoly(
                            keep, [camera.polygon(plane, render.world(pose) - tip)], 0
                        )
                y, x = np.where(cv2.erode(keep, np.ones((17, 17), np.uint8)))
                if len(x) < 6000:
                    continue
                chosen = rng.integers(0, len(x), size=1900)
                pixels = np.column_stack((x[chosen], y[chosen]))
                grey = img[y[chosen], x[chosen]].mean(1)
                contrast = (grey - np.median(grey)) / max(40, grey.std())
                for (delay, track), values in phases.items():
                    previous = max(0, k - delay)
                    planes = (
                        camera.wrist_planes(rig.wrist, q[previous])
                        if track
                        else rig.wrist
                    )
                    offset = tip - goal[:2] + xy[previous] - xy[k]
                    table = (
                        geometry.project(np.linalg.inv(planes[1]), pixels) + offset
                    ) @ axes
                    values.append(
                        np.mean(
                            contrast[:, None] * np.exp(2j * np.pi * table / period),
                            axis=0,
                        )
                    )
        for key, values in phases.items():
            if values:
                # Center per recording as the cloth was moved between setups.
                wave = np.asarray(values)
                relative = np.angle(wave * np.conj(wave.mean(0)))
                residuals[key].extend(relative * period * 1000 / (2 * np.pi))
    stats = []
    for (delay, track), values in residuals.items():
        if not values:
            raise ValueError("no eligible wrist frames")
        stats.append(
            {
                "delay_ticks": delay,
                "track_rotation": track,
                "frames": len(values),
                "phase_std_mm": np.std(values, axis=0).tolist(),
            }
        )
    print(json.dumps(stats, indent=2))
    (base / "wrist" / "lag.json").write_text(json.dumps(stats, indent=2))


def tracked_images(root, base, e, g, frames):
    """Match sensor time. The T is already observed in the captured frame."""
    from dual_flexiv_control.real2sim.pusht import geometry

    settings = g["settings"]
    cond = "nominal" if e["condition"] == "default" else e["condition"]
    with np.load(frame_path(base, e, g)) as z:
        sample = np.searchsorted(z["frame"], frames)
        if not np.array_equal(z["frame"][sample], frames):
            raise ValueError("frame mismatch")
        poses, tips = z["pose"][sample], z["xy"][sample]
    with np.load(root / "observations" / e["file"]) as obs:
        q = obs["q"]
    xy = geometry.forward(q, 0.25)[:, :2]
    goal = np.asarray(e["goal"])
    prev = np.maximum(0, frames - 1)
    rig = camera.Cameras(base / "assets", camera.view(cond, settings["camera"]))
    return np.stack(
        [
            rig.draw(p, t, goal, wrist_state=(p, t + xy[l] - xy[k], q[l]))[1]
            for p, t, k, l in zip(poses, tips, frames, prev, strict=True)
        ]
    )


def check_actions(root, base, plan, rule, motion):
    """One request from a shared state, varying only the wrist observation."""
    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    cv2.setNumThreads(1)
    policy = JejuPolicy()
    cfg = json.loads((base / "wrist" / "fit.json").read_text())
    adapter = WristRGB.load(base / "wrist" / "color.safetensors", base.name)
    if motion:
        from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import MovingWrist

        dynamic = MovingWrist.load(base / "wrist" / "motion.safetensors", base.name)
    cases = {e["id"]: (e, g) for g in plan.values() for e in g["cases"]}
    rng = np.random.default_rng(42)
    rows = []
    for z in recordings(base, plan, True):
        episode = str(z["episode"])
        if episode in cfg["fit"] or episode not in cfg["check"]:
            raise ValueError("unexpected check recording")
        e, g = cases[episode]
        policy.load(g["server"], g["settings"]["prompt"])
        aligned = z["iou"] >= rule["iou_threshold"]
        # Sample up to 16 states each side of the threshold per recording.
        indices = np.concatenate(
            [
                rng.choice(a, min(len(a), 16), replace=False)
                for a in (np.flatnonzero(aligned), np.flatnonzero(~aligned))
            ]
        )
        states = np.column_stack((z["q"][indices], np.zeros(len(indices))))
        images = z["sim"][indices]
        real = z["real"]
        options = {
            "real": real[indices],
            "render": images[:, 1],
            "corrected": adapter.apply_rgb(images[:, 1].copy()),
            "shifted": real[(indices + len(real) // 2) % len(real)],
        }
        tracked = tracked_images(root, base, e, g, z["frame"][indices])
        options["tracked"] = tracked
        options["tracked_color"] = adapter.apply_rgb(tracked)
        if motion:
            velocities_xy = velocities(root, e, z["frame"][indices])
            options["motion"] = dynamic.apply_rgb(images[:, 1].copy(), velocities_xy)
        noise = rng.standard_normal((len(indices), 16, 32), dtype=np.float32)
        home = (
            np.array(e["home"], dtype=float)
            if e.get("home") is not None
            else controller.HOME
        )
        posture = e["at"][:10] >= "2026-11-18"
        for key, wrist in options.items():
            inp = images.copy()
            inp[:, 1] = wrist
            _, action = policy.predict(inp, states, None, noise)
            # Measure where one request would send the arm. The comparison
            # uses no recorded future action, return time or outcome.
            horizon = 12 if posture else 11
            vel = action[:, :horizon, :7].astype(float)
            command = np.stack(
                [
                    controller.integrate(q[:7], a, posture, home)[-1]
                    for q, a in zip(states, vel, strict=True)
                ]
            )
            xy = np.stack([controller.forward(q)[0][:2] for q in command])
            if key == "real":
                real_vel = vel
                real_xy = xy
                continue
            for k, i in enumerate(indices):
                y = controller.forward(states[k, :7])[0][1]
                rows.append(
                    {
                        "episode": episode,
                        "frame": int(z["frame"][i]),
                        "view": key,
                        "aligned": bool(aligned[i]),
                        "pre_return": bool(y < rule["min_eef_y_m"]),
                        "velocity": float(
                            np.linalg.norm(vel[k] - real_vel[k], axis=1).mean()
                        ),
                        "xy_mm": float(np.linalg.norm(xy[k] - real_xy[k]) * 1000),
                        "real_dy_mm": float(1000 * (real_xy[k, 1] - y)),
                        "dy_mm": float(1000 * (xy[k, 1] - y)),
                    }
                )
        print(g["settings"]["checkpoint"], len(indices), flush=True)
    metrics = {}
    for phase in ("all", "aligned_before_return"):
        metrics[phase] = {}
        for view in dict.fromkeys(r["view"] for r in rows):
            sample = [
                r
                for r in rows
                if r["view"] == view
                and (phase == "all" or r["aligned"] and r["pre_return"])
            ]
            metrics[phase][view] = {
                "n": len(sample),
                **{
                    k: float(np.mean([r[k] for r in sample]))
                    for k in ("velocity", "xy_mm", "real_dy_mm", "dy_mm")
                    if sample
                },
            }
    print(json.dumps(metrics, indent=2))
    (base / "wrist" / "actions.json").write_text(
        json.dumps({"metrics": metrics, "rows": rows}, indent=2)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "outputs/real2sim/pusht")
    p.add_argument("--camera", type=Path, default=BASE / "datasets/jeju_pusht/camera")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--fit", action="store_true")
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--check-actions", action="store_true")
    p.add_argument("--fit-motion", type=int, default=0)
    p.add_argument("--check-motion", action="store_true")
    p.add_argument("--audit-lag", action="store_true")
    args = p.parse_args()
    if not (
        args.fit
        or args.audit_lag
        or args.prepare
        or args.check_actions
        or args.fit_motion
        or args.check_motion
    ):
        p.error("choose a preparation, fitting or check step")
    if args.epochs < 1 or args.fit_motion < 0:
        p.error("epochs must be positive and motion steps nonnegative")
    rev = json.loads((args.root / "current.json").read_text())["revision"]
    m = json.loads((args.root / "snapshots" / rev / "manifest.json").read_text())
    base = args.root / "closed_loop" / rev
    plan = data.groups(partition(m, "train"), args.camera)
    if args.prepare:
        prepare(args.root, base, plan)
    if args.audit_lag:
        audit_lag(args.root, base, plan)
    if args.fit:
        fit(base, plan, args.epochs)
    if args.fit_motion:
        fit_motion(args.root, base, plan, args.fit_motion)
    if args.check_actions or args.check_motion:
        check_actions(
            args.root,
            base,
            plan,
            m["scoring"]["rules"]["calibrated"],
            args.check_motion,
        )


if __name__ == "__main__":
    main()
