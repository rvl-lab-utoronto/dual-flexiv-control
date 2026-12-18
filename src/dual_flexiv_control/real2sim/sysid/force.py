"""A causal spring/slider observation model for the DFC axial contact probes."""

import hashlib
import json
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..contacts import HORIZON, PREFIX
from .core import Knob
from .probes import manifest_from


def predict(parameters, initial_force, scalars):
    """Batch spring/slider with an optional first-order sensor lag at 15 Hz.

    Only force at first touch and the prescribed displacement history enter.
    At nominal parameters this matches the original unfitted sliding candidate.
    """
    above, slot = scalars[:, :2].T
    travel = scalars[:, PREFIX + 1:]  # touch + all following travel in mm
    cap = parameters["load_n"] * (1 + 2 * above)
    cap *= np.where(slot == 0, parameters["center_ratio"], 1)
    tau = parameters["lag_s"]
    retain = np.exp(-1 / (15 * tau)) if tau else 0
    spring = np.maximum(initial_force, 0)
    measured = initial_force
    result = []
    for dx in np.diff(travel, axis=1).T:
        spring = np.clip(spring + parameters["stiffness_n_mm"] * dx, 0, cap)
        measured = retain * measured + (1 - retain) * spring
        result.append(measured)
    return np.column_stack(result)


class Force:
    title = "Jenga axial force forecast after touch, spring/slider with sensor lag"
    unit = "N"
    knobs: ClassVar[dict[str, Knob]] = {
        "load_n": Knob(0.20, 0.01, 0.61, "Outer slot sliding resistance per supported block, N"),
        "stiffness_n_mm": Knob(1.0, 0.05, 3.05, "Effective axial stiffness, N/mm"),
        "center_ratio": Knob(1.0, 0.5, 6.5, "Center to outer slot resistance ratio"),
        "lag_s": Knob(0.0, 0.0, 0.24, "First-order sensor time constant, seconds"),
    }

    def __init__(self, snapshot: Path):
        manifest = manifest_from(snapshot)
        partitions = {p["name"]: (p["split"], p["episode"]) for p in manifest["probes"]}
        self.data = {}
        digest = hashlib.sha256(Path(__file__).read_bytes())
        with np.load(snapshot / "probes.npz", allow_pickle=False) as archive:
            for split in ("train", "val"):
                events = manifest["events"][split]
                if not events or any(partitions[e["probe"]] != (split, e["episode"]) for e in events):
                    raise ValueError(f"missing or misassigned {split} contacts")
                forces = archive[f"{split}_force"].astype(float)
                scalars = archive[f"{split}_scalars"].astype(float)
                for a, extra in ((forces, 0), (scalars, 2)):
                    if a.shape != (len(events), PREFIX + HORIZON + extra) or not np.isfinite(a).all():
                        raise ValueError(f"invalid {split} probe arrays")
                    digest.update(str(a.shape).encode())
                    digest.update(a.tobytes())
                self.data[split] = forces, scalars
        self.fingerprint = digest.hexdigest()

    def evaluate(self, parameters, split):
        if split not in self.data:
            raise ValueError("force split must be train or val")
        forces, scalars = self.data[split]
        return forces[:, PREFIX:], predict(parameters, forces[:, PREFIX - 1], scalars)

    def export(self, parameters, folder):
        (folder / "force_model.json").write_text(json.dumps(parameters, indent=2) + "\n")
