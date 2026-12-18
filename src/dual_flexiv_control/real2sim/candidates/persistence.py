"""Repeat the most recent measured force for the entire horizon."""

import numpy as np


def rollout(data, scalars, dt, n_steps):
    return np.repeat(data[-1:], n_steps, axis=0)
