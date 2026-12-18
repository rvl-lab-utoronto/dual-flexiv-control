"""Estimate Jeju hardware performance from paired closed-loop rollouts.

The unit of calibration is a checkpoint and condition with 20 human outcomes.
Simulation seeds repeat the inputs, never the number of human observations.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import success

FEATURES = (
    "sim_sr",
    "placement",
    "aligned_gain",
    "early_placement",
    "peak_iou",
    "tight",
    "mean_peak_iou",
)
# Each row in a panel has shape [seed, position, feature].
RECIPES = {
    "strict": ("sim_sr",),
    "placement": ("placement",),
    "return": ("sim_sr", "placement", "aligned_gain", "early_placement"),
    "progress": ("sim_sr", "mean_peak_iou"),
    "area": ("mean_peak_iou",),
    "precision": ("sim_sr", "tight", "mean_peak_iou"),
    "robust": ("sim_sr", "tight", "mean_peak_iou", "easy_tight"),
    "stress": (
        "sim_sr",
        "placement",
        "aligned_gain",
        "early_placement",
        "easy_placement",
    ),
}


def features(iou, y, rule, budget):
    """Keep partial progress distinct from actual simultaneous success."""
    aligned = np.flatnonzero(iou >= rule["iou_threshold"])
    gain = early = 0.0
    if len(aligned):
        # Distance advanced to the left, in units of one T width. Ignore
        # any crossings while the block is off the target.
        gain = min(1.0, (y[aligned].max() - y[aligned[0]]) / 0.20)
        early = 1.0 - aligned[0] / budget
    # A uniformly sampled deadline gives the mean best IoU achieved by
    # that time. A successful early stop retains its best observation.
    running = np.maximum.accumulate(iou)
    mean_peak = (running.sum() + (budget + 1 - len(iou)) * running[-1]) / (budget + 1)
    return np.array(
        [
            success.passed(iou, y, rule),
            bool(len(aligned)),
            gain,
            early,
            running[-1],
            running[-1] >= 0.80,
            mean_peak,
        ],
        dtype=float,
    )


def design(panel, key, recipe):
    columns = []
    for name in RECIPES[recipe]:
        if name.startswith("easy_"):
            # Under a nearly saturated nominal view, probe robustness to
            # the same camera and lighting shift for every candidate.
            col = (
                panel[key[0], "easy"][..., FEATURES.index(name.removeprefix("easy_"))]
                if key[1] == "nominal"
                else np.zeros(panel[key].shape[:-1])
            )
        else:
            col = panel[key][..., FEATURES.index(name)]
        columns.append(col)
    return np.stack(columns, axis=-1)


def fit(panel, labels, recipe):
    """Ridge-regularized binomial model with nonnegative slopes.

    A weak Gaussian prior with SD 2 on each slope (log odds for a unit
    change) damps unstable fits to the few available policy means.
    """
    x = np.stack([design(panel, k, recipe).mean(axis=(0, 1)) for k in labels])
    x = np.column_stack((np.ones(len(x)), x))
    y = np.asarray(list(labels.values()))
    if y.shape != (len(x), 20) or not np.isin(y, [0, 1]).all():
        raise ValueError("expected 20 binary hardware observations per cell")
    hits = y.sum(axis=1)

    def loss(w):
        z = x @ w
        penalty = w.copy()
        penalty[0] = 0
        objective = (20 * np.logaddexp(0, z) - hits * z).sum() + penalty @ penalty / 8
        grad = x.T @ (20 * expit(z) - hits) + penalty / 4
        return objective, grad

    result = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] + [(0, None)] * (x.shape[1] - 1),
    )
    if not result.success:
        raise ValueError(result.message)
    return {
        "recipe": recipe,
        "features": list(RECIPES[recipe]),
        "intercept": float(result.x[0]),
        "weights": result.x[1:].tolist(),
    }


def predict(panel, key, model, draws=None):
    """Estimate human SR using only the candidate's simulated trajectories."""
    values = design(panel, key, model["recipe"])
    if draws is not None:
        seeds, positions = draws
        values = values[seeds[:, :, None], positions[:, None, :]]
    return expit(model["intercept"] + values.mean(axis=(-3, -2)) @ model["weights"])


def pairs(labels):
    """Compare only distinct human success counts under the same condition."""
    for a, b in combinations(labels, 2):
        if a[1] != b[1] or sum(labels[a]) == sum(labels[b]):
            continue
        yield (a, b) if sum(labels[a]) > sum(labels[b]) else (b, a)


def cross_validate(panel, labels, recipe, *, resampling=False):
    """Refit calibration without the policy or pair of policies being scored.

    The shared simulator and its training resets remain fixed. In pair
    comparisons a single model must score both sides on the same scale.
    """
    policies = sorted({k[0] for k in labels})
    pred = {}
    for policy in policies:
        model = fit(panel, {k: y for k, y in labels.items() if k[0] != policy}, recipe)
        for key in labels:
            if key[0] == policy:
                pred[key] = float(predict(panel, key, model))
    comparisons = []
    models = {}
    for a, b in pairs(labels):
        omit = frozenset((a[0], b[0]))
        if omit not in models:
            models[omit] = fit(
                panel, {k: y for k, y in labels.items() if k[0] not in omit}, recipe
            )
        delta = predict(panel, a, models[omit]) - predict(panel, b, models[omit])
        if resampling:
            # Score with the same pair-excluded calibration on every draw.
            # This measures how often start and noise variation flips a pick.
            error = float(stability(panel, [a, b], models[omit])[0][1])
        comparisons.append(
            {
                "condition": a[1],
                "better": a[0],
                "worse": b[0],
                "human_gap": float(np.mean(labels[a]) - np.mean(labels[b])),
                "predicted_gap": float(delta),
                **({"resampled_error": error} if resampling else {}),
            }
        )
    return {
        "leave_policy_out_mae": float(
            np.mean([abs(pred[k] - np.mean(y)) for k, y in labels.items()])
        ),
        "leave_policy_out": [
            {"checkpoint": ck, "condition": c, "sr": v} for (ck, c), v in pred.items()
        ],
        "leave_pair_out": comparisons,
        "correct": sum(c["predicted_gap"] > 1e-12 for c in comparisons),
        "ties": sum(abs(c["predicted_gap"]) <= 1e-12 for c in comparisons),
        "pairs": len(comparisons),
        "resampled_pair_regret": (
            float(np.mean([c["human_gap"] * c["resampled_error"] for c in comparisons]))
            if resampling and comparisons
            else None
        ),
        # Expected hardware cost of selecting from one of the observed
        # unequal pairs uniformly at random. Break simulation ties fairly.
        "pair_regret": (
            sum(
                c["human_gap"]
                * (
                    1
                    if c["predicted_gap"] < -1e-12
                    else 0.5
                    if abs(c["predicted_gap"]) <= 1e-12
                    else 0
                )
                for c in comparisons
            )
            / len(comparisons)
            if comparisons
            else None
        ),
    }


def winner_support(values):
    """Fractional credit for tied maxima, one column per candidate."""
    wins = np.isclose(values, values.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    return (wins / wins.sum(axis=1, keepdims=True)).mean(axis=0)


def resample(panel, keys, model, repeats=5000, seed=428):
    """Resample entire seeds and start positions, paired across policies."""
    rng = np.random.default_rng(seed)
    n, p = panel[keys[0]].shape[:2]
    draws = rng.integers(n, size=(repeats, n)), rng.integers(p, size=(repeats, p))
    return np.column_stack([predict(panel, k, model, draws) for k in keys])


def stability(panel, keys, model, repeats=5000, seed=428):
    scores = resample(panel, keys, model, repeats, seed)
    return winner_support(scores), np.percentile(scores, [2.5, 97.5], axis=0).T
