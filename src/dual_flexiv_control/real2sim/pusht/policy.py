"""Closed-loop trials initialized from hardware cases. No replay of future commands."""

from collections import defaultdict

import numpy as np

from . import geometry, identify, physics, render, success, target


def median_pose(values):
    values = np.array(values)
    xy = np.median(values[:, :2], axis=0)
    angles = values[:, 2]
    center = np.angle(np.mean(np.exp(1j * angles)))
    yaw = center + np.median(np.angle(np.exp(1j * (angles - center))))
    return np.r_[xy, yaw]


def initialize_cases(root, manifest):
    entries = manifest["episodes"]
    target.assign(root, entries, manifest["config"]["calibration"])
    starts = defaultdict(list)
    for e in entries:
        with np.load(root / "observations" / e["file"]) as z:
            pose, scores = z["pose"], z["confidence"]
            e["colors"] = render.palette(z["first"]).tolist()
            e["q0"] = z["q"][0].tolist()
            e["initial"] = pose[0].tolist() if scores[0] >= 0.72 else None
        if e["split"] != "train":
            continue
        if e["initial"] is not None:
            starts[e["position"]].append(e["initial"])
    for e in entries:
        e["initial_source"] = "camera" if e["initial"] else "training_position"
        if not e["initial"]:
            if not starts[e["position"]]:
                raise ValueError(f"position {e['position']} has no training reference")
            prior = median_pose(starts[e["position"]])
            with np.load(root / "observations" / e["file"]) as z:
                confidence, pose = render.locate(
                    z["first"], manifest["camera"]["pixel_to_xy"], prior
                )
            e["template_score"] = float(confidence)
            if confidence >= (0.075 if "hard" in e["conditions"] else 0.135):
                e["initial_source"] = "image_template"
                e["initial"] = pose
            else:
                e["initial"] = prior.tolist()

        # A bad template can put the pusher center inside the object.
        # Prefer the training reset for that position in this case.
        env = Environment(manifest, e)
        if clearance(env.pose, env.tip)[0] < 0 and e["initial_source"] == "image_template":
            env.pose = median_pose(starts[e["position"]])
            e["initial_source"] = "training_position"
        initial = env.pose.copy()
        for _ in range(4):
            d, normal = clearance(env.pose, env.tip)
            if d >= env.params[0]:
                break
            env.pose[:2] += (env.params[0] - d + 1e-8) * normal
        if clearance(env.pose, env.tip)[0] < env.params[0] - 1e-6:
            raise ValueError(f"could not resolve initial overlap for {e['id']}")
        e["initial"] = env.pose.tolist()
        e["reset_adjustment_mm"] = float(np.linalg.norm(initial[:2] - env.pose[:2]) * 1000)


def clearance(pose, tip):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    rot = np.array([[c, -s], [s, c]])
    d, nx, ny = physics._contact(*((tip - pose[:2]) @ rot))
    return d, rot @ [nx, ny]


class Environment:
    """One Jeju trial. Actions are 2D tip velocities or Panda joint commands."""

    def __init__(self, manifest, case, mode="tip", rgb=False):
        if mode not in ("tip", "qpos", "qvel"):
            raise ValueError("choose tip, qpos or qvel")
        self.mode = mode
        config, model = manifest["config"], manifest["model"]
        self.dt = 1 / config["fps"]
        self.frame = 0
        self.params = np.asarray(model["parameters"])
        key = identify.era(case, config) + "_" + case["source"]
        self.correction = model["registration"][key]["correction"]
        self.extension = config["calibration"]["tool_extension_m"]
        self.weights = np.asarray(model["servo"])
        self.q = np.array(case["q0"])
        self.history = np.tile(self.q, (identify.TAPS + 1, 1))
        self.tip = self._fk()
        self.initial_tip = self.tip.copy()
        self.pose = np.array(case["initial"])
        self.goal = np.array(case["goal"])
        self.renderer = (
            render.Renderer(
                manifest["camera"]["pixel_to_xy"], case["colors"], case["conditions"], self.goal
            )
            if rgb
            else None
        )

    def _fk(self):
        tip = geometry.forward(self.q[None], self.extension)[0, :2]
        return identify.transform(tip, self.correction)

    def eef_y_m(self):
        """EEF origin in robot base coordinates, before camera registration."""
        y = geometry.forward(self.q[None], 0.0)[0, 1]
        if self.mode == "tip":
            # Tip control holds orientation fixed. Unregister the displacement
            # and add it to the starting EEF origin, preserving the tool offset.
            _, _, theta, scale, _ = self.correction
            dx, dy = self.tip - self.initial_tip
            y += ((1 + scale) * dy - theta * dx) / ((1 + scale) ** 2 + theta**2)
        return float(y)

    def observe(self):
        obs = {
            "frame": self.frame,
            "dt": self.dt,
            "tip": self.tip.copy(),
            "pose": self.pose.copy(),
            "goal": self.goal.copy(),
        }
        if self.mode != "tip":
            obs["q"] = self.q.copy()
        if self.renderer:
            # With RGB enabled, hide object and goal state from the policy.
            del obs["pose"], obs["goal"]
            obs["rgb"] = self.renderer.draw(self.pose, self.tip)
        return obs

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != ((2,) if self.mode == "tip" else (7,)) or not np.isfinite(action).all():
            raise ValueError(f"invalid {self.mode} action")
        if self.mode == "tip":
            if np.linalg.norm(action) > 1:
                raise ValueError("tip policy exceeds 1 m/s")
            new = self.tip + action * self.dt
        else:
            target = action if self.mode == "qpos" else self.history[-1] + self.dt * action
            self.history[:-1] = self.history[1:]
            self.history[-1] = target
            self.q = target + np.einsum("kj,jk->j", np.diff(self.history, axis=0), self.weights)
            new = self._fk()
        self.pose = np.array(physics._step(*self.pose, *self.tip, *(new - self.tip), *self.params))
        self.tip = new
        self.frame += 1


def evaluate(
    manifest,
    factory,
    *,
    split="test",
    conditions=None,
    positions=None,
    steps=300,
    mode="tip",
    rgb=False,
    dataset=None,
    threshold=None,
    iou_threshold=None,
    min_eef_y_m=None,
    save=None,
    variants=None,
):
    """Factory produces a fresh callable for every trial. Policy never sees the outcome."""
    rule = manifest["scoring"]["rules"]["calibrated"].copy()
    if threshold is not None:
        if iou_threshold is not None:
            raise ValueError("choose either coverage or IoU for the placement threshold")
        iou_threshold = success.iou(threshold)
    if iou_threshold is not None:
        rule["iou_threshold"] = iou_threshold
    if min_eef_y_m is not None:
        rule["min_eef_y_m"] = min_eef_y_m
    if not 0 < rule["iou_threshold"] <= 1 or not np.isfinite(rule["min_eef_y_m"]) or steps < 1:
        raise ValueError("invalid success threshold or step budget")
    cases = [
        e
        for e in manifest["episodes"]
        if (split == "all" or e["split"] == split)
        and (not conditions or e["condition"] in conditions)
        and (not positions or e["position"] in positions)
        and (not dataset or e["id"].split("/")[0] == dataset)
    ]
    missing = set(conditions or ()) - {e["condition"] for e in cases}
    if not cases or missing:
        raise ValueError(f"no matching trials for requested filters {sorted(missing)} in {split}")
    if variants:
        if not rgb:
            raise ValueError("a visual sweep needs RGB observations")
        cases = sweep_cases(manifest, cases, variants)
    rows = []
    for case in cases:
        env = Environment(manifest, case, mode, rgb)
        policy = factory()
        trajectory = [np.r_[env.pose, env.tip]]
        y = [env.eef_y_m()]
        for _ in range(steps):
            action = policy(env.observe())
            if action is None:
                break
            env.step(action)
            trajectory.append(np.r_[env.pose, env.tip])
            y.append(env.eef_y_m())
        overlap = success.overlaps(np.asarray(trajectory)[:, :3], env.goal)
        evidence = success.evidence(overlap, y, rule)
        score = render.coverage(env.pose, env.goal)
        if save:
            np.save(save / f"trial_{len(rows):05d}.npy", np.array(trajectory))
        rows.append(
            {
                "id": case["id"],
                "base_condition": case.get("base_condition"),
                "condition": case["condition"],
                "position": case["position"],
                "split": case["split"],
                "initial_source": case["initial_source"],
                "initial_iou": float(overlap[0]),
                "passing_reset": evidence["first_success_frame"] == 0,
                "steps": env.frame,
                "hardware_success": case["success"],
                "coverage": score,
                "iou": float(overlap[-1]),
                "eef_y_m": y[-1],
                **evidence,
                "placed": float(overlap.max()) >= rule["iou_threshold"],
                "returned_left": max(y) >= rule["min_eef_y_m"],
                "success": evidence["first_success_frame"] is not None,
            }
        )

    def aggregate(seq):
        real = [r["hardware_success"] for r in seq if r["hardware_success"] is not None]
        nonpassing = [r["success"] for r in seq if not r["passing_reset"]]
        rates = defaultdict(list)
        for r in seq:
            rates[r["position"]].append(r["success"])
        return {
            "trials": len(seq),
            "positions": len(rates),
            "imputed_starts": sum(r["initial_source"] == "training_position" for r in seq),
            "template_starts": sum(r["initial_source"] == "image_template" for r in seq),
            "coverage": float(np.mean([r["coverage"] for r in seq])),
            "iou": float(np.mean([r["iou"] for r in seq])),
            "placement_rate": float(np.mean([r["placed"] for r in seq])),
            "return_rate": float(np.mean([r["returned_left"] for r in seq])),
            "success_rate": float(np.mean([r["success"] for r in seq])),
            "passing_resets": len(seq) - len(nonpassing),
            "success_rate_excluding_passing_resets": float(np.mean(nonpassing))
            if nonpassing
            else None,
            "position_balanced_success": float(np.mean([np.mean(v) for v in rates.values()])),
            "hardware_labels": len(real),
            "hardware_success_rate": float(np.mean(real)) if real else None,
        }

    return {
        "variants": variants,
        "revision": manifest["revision"],
        "split": split,
        "steps": steps,
        "mode": mode,
        "rgb": rgb,
        **rule,
        "threshold": 2 * rule["iou_threshold"] / (1 + rule["iou_threshold"]),
        "timing": "any_same_frame",
        "threshold_source": "override"
        if iou_threshold is not None or min_eef_y_m is not None
        else "calibrated",
        "overall": aggregate(rows),
        "conditions": {
            c: aggregate([r for r in rows if r["condition"] == c])
            for c in sorted({r["condition"] for r in rows})
        },
        "trials": rows,
    }


def sweep_cases(manifest, cases, variants):
    """Apply each appearance to the same resets. Borrow only training palettes."""
    library = defaultdict(list)
    for e in manifest["episodes"]:
        if e["split"] == "train":
            library[e["condition"]].append(e["colors"])
    for name in variants:
        if name not in library and name not in (
            "novel_view",
            "distractor",
            "black_curtains",
            "relighting",
            "background_replacement",
            "novel_view+relighting",
        ):
            raise ValueError(f"unknown appearance {name}")
        colors = library.get(name, library["default"])
        for i, case in enumerate(cases):
            yield dict(
                case,
                condition=name,
                conditions=[] if name == "default" else name.split("+"),
                colors=colors[i % len(colors)],
                success=None,
                base_condition=case["condition"],
            )
