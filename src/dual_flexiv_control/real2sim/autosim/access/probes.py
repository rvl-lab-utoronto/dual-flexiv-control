"""AutoSim prepends DATA_ROOT, N_STEPS_INPUT and HORIZON to this loader."""

import os

import numpy as np


def load_samples():
    result = {}
    k = N_STEPS_INPUT  # noqa: F821
    h = int(os.environ.get("AUTOSIM_INTERNAL_RP_HORIZON") or HORIZON)  # noqa: F821
    with np.load(os.path.join(DATA_ROOT, "probes.npz"), allow_pickle=False) as z:  # noqa: F821
        for split in os.environ.get("AUTOSIM_INTERNAL_EVAL_SPLITS", "train,val,test").split(","):
            if split + "_force" not in z:
                continue
            forces = z[split + "_force"]
            scalars = z[split + "_scalars"]
            result[split] = [
                {
                    "data_in": f[:k, None],
                    "data_out": f[k : k + h, None],
                    "scalars": s[: 2 + k + h],
                    "dt": 1 / 15,
                    "meta": {"index": i},
                }
                for i, (f, s) in enumerate(zip(forces, scalars, strict=True))
            ]
    return result
