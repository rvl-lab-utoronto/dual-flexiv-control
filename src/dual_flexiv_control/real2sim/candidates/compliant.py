"""Load-dependent resistance and a transient wrist response at load and release."""

import numpy as np

coefficients = None


def features(data, scalars, dt, steps):
    above, slot = scalars[:2]
    f0 = data[-1, 0]
    # Travelling into the tower increases compression. Sliding is irreversible.
    x = scalars[2 + len(data) - 1 : 2 + len(data) + steps]
    withdrawal = np.maximum.accumulate(x) - x
    age = dt * np.arange(1, steps + 1)
    impact = np.exp(-age / 0.10)
    # Two bases for unloading over the stroke of the compliant tip.
    soft = np.clip(1 - withdrawal[1:] / 1.8, 0, 1)
    hard = np.clip(1 - withdrawal[1:] / 0.6, 0, 1)
    sliding = np.minimum(1, np.maximum.accumulate(x)[1:] / 1.6)
    center = float(slot == 0)
    return np.column_stack(
        [
            soft,
            hard,
            soft * f0,
            hard * f0,
            soft * center,
            soft * above,
            soft * center * above,
            soft * sliding,
            soft * sliding * f0,
            impact,
            impact * f0,
            impact * center,
            impact * above * center,
            # Filter lag and acceleration artifact in the *measured* load on release.
            np.minimum(0, np.diff(x)),
            np.diff(soft, prepend=1),
            np.diff(hard, prepend=1),
        ]
    )


def fit(train):
    global coefficients
    design = np.vstack(
        [features(s["data_in"], s["scalars"], s["dt"], len(s["data_out"])) for s in train]
    )
    target = np.concatenate([s["data_out"].ravel() for s in train])
    # Shrink weak directions in the contact basis, especially rare center-slot probes.
    coefficients = np.linalg.solve(design.T @ design + np.eye(design.shape[1]) * 0.8, design.T @ target)
    return parameters()


def parameters():
    return {"coefficients": coefficients.tolist()}


def rollout(data, scalars, dt, n_steps):
    return (features(data, scalars, dt, n_steps) @ coefficients)[:, None]
