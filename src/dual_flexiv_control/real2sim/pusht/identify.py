"""Train-only registration, arm response, and contact system identification."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import least_squares, minimize

from . import geometry, physics

TAPS = 18
NOMINAL = [0.012, 0.0, 0.075, 0.0]
PARAMETERS = ("radius_m", "friction", "limit_surface_radius_m", "pressure_offset_m")


def era(entry, config):
    return max(date for date in config["rig_starts"] if date <= entry["at"][:10])


def load(root, entry):
    with np.load(root / "observations" / entry["file"]) as data:
        return {k: data[k] for k in ("target", "q", "tip", "pose", "confidence", "eef_y_m")}


def design(target):
    # Causal FIR like Jenga, with a longer history for these Franka commands.
    diff = np.diff(target, axis=0, prepend=target[:1])
    padded = np.pad(diff, ((TAPS - 1, 0), (0, 0)))
    return np.lib.stride_tricks.sliding_window_view(padded, TAPS, axis=0)


def arm(weights, commands):
    return commands + np.einsum("njk,jk->nj", design(commands), weights)


def moving(data):
    """Geometrically independent labels for aligning camera and pusher."""
    poses = data["pose"]
    valid = data["confidence"] >= 0.75
    travel = np.linalg.norm(poses[4:, :2] - poses[:-4, :2], axis=1)
    idx = (
        np.flatnonzero(valid[4:] & valid[:-4] & valid[2:-2] & (travel > 0.012) & (travel < 0.09))
        + 2
    )
    tip = data["tip"][:, :2]
    return np.column_stack((poses[idx], tip[idx], (tip[idx + 1] - tip[idx - 1]) / 2))


def register(samples):
    """Small similarity correction. Robustly align moving T edges to a 10 mm tip."""
    pose, xy, velocity = samples[:, :3], samples[:, 3:5], samples[:, 5:7]
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])

    def residual(params):
        u, v, theta, scale, shift = params
        tip = xy + [u, v] + (xy - [0.475, 0]) @ [[scale, theta], [-theta, scale]]
        dx, dy = (tip + shift * velocity - pose[:, :2]).T
        x, y = c * dx + s * dy - geometry.BACK, abs(-s * dx + c * dy)
        return (
            np.maximum(
                -x, np.minimum(np.maximum(x - 0.05, y - 0.10), np.maximum(x - 0.2, y - 0.025))
            )
            - 0.010
        )

    limit = np.array([0.06, 0.06, 0.10, 0.08, 1.5])
    res = least_squares(residual, np.zeros(5), bounds=(-limit, limit), loss="cauchy", f_scale=0.006)
    return {
        "correction": res.x.tolist(),
        "samples": len(samples),
        "median_residual_mm": float(np.median(abs(res.fun)) * 1000),
    }


def transform(tip, correction):
    """Map robot XY into the reference camera plane."""
    u, v, theta, scale, _ = correction
    return tip + [u, v] + (tip - [0.475, 0]) @ [[scale, theta], [-theta, scale]]


def align(tip, correction):
    """Time-align the prescribed path during offline replay only."""
    xy = transform(tip[:, :2], correction)
    frames = np.arange(len(xy))
    return np.column_stack([np.interp(frames + correction[4], frames, a) for a in xy.T])


def fit_rig(root, manifest):
    from collections import defaultdict

    groups = defaultdict(list)
    xx = np.zeros((7, TAPS, TAPS))
    xy = np.zeros((7, TAPS))
    config = manifest["config"]
    for e in manifest["episodes"]:
        if e["split"] != "train":
            continue
        data = load(root, e)
        groups[era(e, config), e["source"]].append(moving(data))
        x = design(data["target"])[TAPS:]
        y = (data["q"] - data["target"])[TAPS:]
        for j in range(7):
            a = np.ascontiguousarray(x[:, j])
            xx[j] += a.T @ a
            xy[j] += a.T @ y[:, j]
    weights = np.linalg.solve(xx + 1e-5 * np.eye(TAPS), xy[..., None])[..., 0]
    batches = {key: np.concatenate(seq) for key, seq in groups.items()}
    models = {}
    for date in config["rig_starts"]:
        by_date = [v for (d, _), v in batches.items() if d == date]
        if not by_date or sum(map(len, by_date)) < 50:
            raise ValueError(f"insufficient training motion for camera period {date}")
        for source in ("live", "static"):
            values = batches.get((date, source), [])
            models[date + "_" + source] = register(
                values if len(values) >= 150 else np.concatenate(by_date)
            )
    return {"registration": models, "servo": weights.tolist()}


def paths(data, model, config, entry):
    k = era(entry, config) + "_" + entry["source"]
    correction = model["registration"][k]["correction"]
    q = arm(model["servo"], data["target"])
    predicted = geometry.forward(q, config["calibration"]["tool_extension_m"])
    return q, align(predicted, correction), align(data["tip"], correction)


def windows(data, tip, config):
    # Score possible pushes, including misses. Selection uses only the initial T,
    # prescribed path and label availability, never future T displacement.
    h = config["horizon"]
    valid = data["confidence"] >= 0.72
    starts = np.arange(TAPS, len(valid) - h)
    keep = []
    for i in starts[valid[starts] & valid[starts + h]]:
        if keep and i - keep[-1] < config["stride"]:
            continue
        path = tip[i : i + h + 1]
        center = data["pose"][i, :2]
        if (
            np.min(np.linalg.norm(path - center, axis=1)) < 0.155
            and np.linalg.norm(np.ptp(path, axis=0)) >= 0.025
        ):
            keep.append(i)
    return np.array(keep, dtype=int)


def training_pairs(root, manifest, model):
    config = manifest["config"]
    starts, paths_xy, ends = [], [], []
    for e in manifest["episodes"]:
        if e["split"] != "train":
            continue
        data = load(root, e)
        correction = model["registration"][era(e, config) + "_" + e["source"]]["correction"]
        tip = align(data["tip"], correction)
        i = windows(data, tip, config)
        starts.extend(data["pose"][i])
        paths_xy.extend(tip[i[:, None] + np.arange(config["horizon"] + 1)])
        ends.extend(data["pose"][i + config["horizon"]])
    if not starts:
        raise ValueError("no usable training windows")
    return tuple(np.array(a) for a in (starts, paths_xy, ends))


def simulate(initial, paths_xy, params):
    return np.array(
        [physics._rollout(x, y, params)[-1] for x, y in zip(initial, paths_xy, strict=True)]
    )


def fit_contacts(pairs, jobs):
    initial, tips, target = pairs
    # Bounded, deterministic multistart search on a fixed subsample. Optimize
    # endpoint surface displacement, robust to occasional tracker failures.
    idx = np.random.default_rng(23).permutation(len(initial))[:2000]
    x, u, y = initial[idx], tips[idx], target[idx]

    def objective(raw):
        params = raw * np.array([0.01, 1.0, 0.1, 0.01])
        error = physics.errors(simulate(x, u, params), y)[2]
        return float(np.mean(np.minimum(error, 0.10)))

    def solve(seed):
        return minimize(
            objective,
            seed,
            method="Powell",
            bounds=[(0.5, 2.0), (0.0, 1.2), (0.3, 1.3), (-2.0, 2.0)],
            options={"xtol": 0.003, "ftol": 0.0005, "maxiter": 8},
        )

    seeds = [[1.0, 0.25, 0.7, 0.0], [1.5, 0.6, 0.45, -0.5], [0.8, 0.1, 1.0, 0.5]]
    with ThreadPoolExecutor(max_workers=min(jobs, len(seeds))) as pool:
        best = min(pool.map(solve, seeds), key=lambda r: r.fun)
    return (best.x * [0.01, 1.0, 0.1, 0.01]).tolist()
