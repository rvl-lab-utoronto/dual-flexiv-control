"""Budgeted minimizers over a unit box, independent of the replay and scoring code."""

from collections.abc import Callable
from itertools import count

import numpy as np

from .core import Knob, normalize


def _pattern(score, center, loss, _rng):
    """Poll both endpoints first, then refine about each successful coordinate."""
    step = 1.0
    seen = {tuple(center)}
    while step >= np.finfo(float).eps:
        for i, origin in enumerate(center.copy()):
            for sign in (-1, 1):
                trial = center.copy()
                trial[i] = np.clip(origin + sign * step, 0, 1)
                if tuple(trial) in seen:
                    continue
                seen.add(tuple(trial))
                value = score(trial)
                if value < loss:
                    center, loss = trial, value
        step *= 0.5


def _reflect(x):
    """Mirror out-of-bounds samples at the unit box faces."""
    return 1 - np.abs(1 - np.remainder(x, 2))


def _de(score, start, loss, rng):
    """DE/rand/1/bin with immediate selection and mutation factor dithering."""
    n = len(start)
    size = max(5, 4 * n)
    population = rng.random((size, n))
    population[0] = start
    costs = np.array([loss, *(score(x) for x in population[1:])])
    indices = np.arange(size)
    while True:
        for i in indices:
            a, b, c = population[rng.choice(indices[indices != i], 3, replace=False)]
            donor = a + rng.uniform(0.5, 1.0) * (b - c)
            mask = rng.random(n) < 0.8
            mask[rng.integers(n)] = True
            trial = np.where(mask, _reflect(donor), population[i])
            value = score(trial)
            if value <= costs[i]:
                population[i], costs[i] = trial, value


def _cmaes(score, mean, _loss, rng):
    """Positive-weight CMA-ES, adapting full covariance in the unreflected space."""
    n = len(mean)
    size = 4 + int(3 * np.log(n))
    weights = np.log((size + 1) / 2) - np.log(np.arange(1, size // 2 + 1))
    weights /= weights.sum()
    mu = 1 / (weights @ weights)
    # Standard cumulative step size and rank-one / rank-mu learning rates.
    cs = (mu + 2) / (n + mu + 5)
    damp = 1 + cs + 2 * max(0, np.sqrt((mu - 1) / (n + 1)) - 1)
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
    cc = (4 + mu / n) / (n + 4 + 2 * mu / n)
    c1 = 2 / ((n + 1.3)**2 + mu)
    cmu = min(1 - c1, 2 * (mu - 2 + 1 / mu) / ((n + 2)**2 + mu))
    sigma, cov = 0.25, np.eye(n)
    ps, pc = np.zeros(n), np.zeros(n)
    for generation in count(1):
        eigenvalues, axes = np.linalg.eigh(cov)
        root = (axes * np.sqrt(np.maximum(eigenvalues, 1e-24))) @ axes.T
        z = rng.standard_normal((size, n))
        steps = z @ root
        costs = [score(x) for x in _reflect(mean + sigma * steps)]
        top = np.argsort(costs)[:len(weights)]
        selected = steps[top]
        shift = weights @ selected
        mean += sigma * shift
        # The symmetric square root makes z the whitened step in global coordinates.
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mu) * (weights @ z[top])
        path = np.linalg.norm(ps) / chi
        sigma *= np.exp((cs / damp) * (path - 1))
        active = path / np.sqrt(1 - (1 - cs)**(2 * generation)) < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + active * np.sqrt(cc * (2 - cc) * mu) * shift
        decay = 1 - c1 - cmu + (0 if active else c1 * cc * (2 - cc))
        cov = decay * cov + c1 * np.outer(pc, pc) + cmu * (selected.T * weights) @ selected
        if sigma * np.sqrt(np.max(np.diag(cov))) < np.finfo(float).eps:
            break


# A backend calls score(unit_vector) until it converges or the shared budget stops it.
OPTIMIZERS = {"pattern": _pattern, "de": _de, "cmaes": _cmaes}


class _BudgetReached(Exception):
    pass


def search(
    method: str,
    objective: Callable[[dict[str, float]], float],
    initial: dict[str, float],
    knobs: dict[str, Knob],
    *,
    budget: int,
    seed: int = 0,
) -> dict[str, float]:
    """Return the best observed parameters. The initial evaluation counts toward budget."""
    if method not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer {method!r}")
    if type(budget) is not int or budget < 1:
        raise ValueError("budget must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not knobs or initial.keys() != knobs.keys():
        raise ValueError("initial values must match a nonempty set of knobs")
    low = np.array([k.low for k in knobs.values()], float)
    high = np.array([k.high for k in knobs.values()], float)
    span = high - low
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("knobs require finite, increasing bounds")
    original = np.array(list(normalize(knobs, initial).values()))
    start = (original - low) / span
    best, minimum, calls = {}, np.inf, 0

    def score(x):
        nonlocal best, minimum, calls
        if calls >= budget:
            raise _BudgetReached
        if np.shape(x) != start.shape or not np.isfinite(x).all():
            raise ValueError("invalid optimizer proposal")
        x = np.clip(x, 0, 1)
        values = np.clip(low + x * span, low, high)
        # Avoid small round-trip changes to the baseline and untouched coordinates.
        values = np.where(x == start, original, np.where(x == 1, high, values))
        candidate = dict(zip(knobs, values.tolist(), strict=True))
        calls += 1
        loss = float(objective(candidate.copy()))
        if not np.isfinite(loss):
            raise ValueError("objective must return a finite loss")
        if loss < minimum:
            best, minimum = candidate, loss
        if calls == budget:
            raise _BudgetReached
        return loss

    try:
        OPTIMIZERS[method](score, start.copy(), score(start), np.random.default_rng(seed))
    except _BudgetReached:
        pass
    return best
