"""Finite impulse response model of the sampled DFC qpos tracking loop."""

import numpy as np

TAPS = 5


def design(target):
    # Joint error from past command increments. Unit DC gain, no drift at rest.
    du = np.diff(target, axis=0, prepend=target[:1])
    return np.stack([np.roll(du, i, axis=0) for i in range(TAPS)], axis=-1)[TAPS:]


def fit(tracks):
    x = np.concatenate([design(t.target) for t in tracks])
    y = np.concatenate([(t.q - t.target)[TAPS:] for t in tracks])
    return np.array([np.linalg.lstsq(x[:, j], y[:, j], rcond=None)[0] for j in range(7)])


def predict(coefficients, commands):
    """Measured joint angles estimated from q_d, including a five-frame warmup."""
    target = np.concatenate([np.repeat(commands[:1], TAPS, axis=0), commands])
    return commands + np.einsum("njk,jk->nj", design(target), coefficients)


def score(coefficients, tracks):
    truth = np.concatenate([t.q[TAPS:] for t in tracks])
    direct = np.concatenate([t.target[TAPS:] for t in tracks])
    predicted = np.concatenate([predict(coefficients, t.target)[TAPS:] for t in tracks])
    return {
        "arm_frames": len(truth),
        "command_rmse_rad": float(np.sqrt(np.mean((truth - direct) ** 2))),
        "sim_rmse_rad": float(np.sqrt(np.mean((truth - predicted) ** 2))),
    }
