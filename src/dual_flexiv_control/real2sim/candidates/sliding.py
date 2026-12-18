"""Axial elastic loading with irreversible sliding and a fitted Coulomb limit."""

import numpy as np

# Scale per equivalent supported block (N), effective stiffness (N/mm).
load_n, stiffness = 0.2, 1.0


def parameters():
    return {"load_n": float(load_n), "stiffness_n_mm": float(stiffness)}


def rollout(data, scalars, dt, n_steps):
    above = scalars[0]
    x = scalars[2 + len(data) - 1 :]
    cap = load_n * (1 + 2 * above)
    spring = max(0.0, float(data[-1, 0]))
    forces = []
    for dx in np.diff(x)[:n_steps]:
        spring = max(0.0, min(cap, spring + stiffness * dx))
        forces.append(spring)
    return np.array(forces)[:, None]


def fit(train):
    global load_n, stiffness
    # Robust sliding plateaux, ignoring reversals and sub-millimetre probes.
    ratios = []
    for sample in train:
        s = sample["scalars"]
        x = s[2 + len(sample["data_in"]) :]
        moving = (x > 1) & (np.diff(x, prepend=0) > 0)
        if moving.sum() >= 3:
            ratios.append(np.median(sample["data_out"][moving, 0]) / (1 + 2 * s[0]))
    if not ratios:
        raise ValueError("no sliding probes to identify friction")
    load_n = max(0.01, float(np.median(ratios)))

    def error(k):
        global stiffness
        stiffness = k
        return np.mean(
            [
                np.mean(
                    (rollout(s["data_in"], s["scalars"], s["dt"], len(s["data_out"])) - s["data_out"])
                    ** 2
                )
                for s in train
            ]
        )

    stiffness = min(np.geomspace(0.05, 5, 20), key=error)
    return parameters()
