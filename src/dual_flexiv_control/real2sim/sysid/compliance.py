"""Tune and export DFC's existing compliant predictor, fitting only on train rows."""

import hashlib
import json
from pathlib import Path
from typing import ClassVar

import numpy as np

from ..candidates import compliant
from ..contacts import HORIZON, PREFIX
from .core import Knob
from .force import Force


def _design(parameters, prefix, scalars):
    # In compliant.features dt enters only the exp(-age / 0.10) basis.
    # Rescaling its age changes that decay while keeping the data sampled at 15 Hz.
    dt = (1 / 15) * (0.10 / parameters["impact_s"])
    inputs = scalars.copy()
    inputs[:, 2:] /= parameters["stroke_scale"]
    return np.stack([
        compliant.features(f[:, None], s, dt, HORIZON)
        for f, s in zip(prefix, inputs, strict=True)
    ])


def forecast(model, prefix, scalars):
    """Use an exported compliant.json with a batch of force prefixes and prescribed inputs."""
    return _design(model["parameters"], prefix, scalars) @ np.asarray(model["coefficients"])


class Compliant(Force):
    title = "Jenga axial force forecast after touch, fitted DFC compliant contact model"
    knobs: ClassVar[dict[str, Knob]] = {
        "impact_s": Knob(0.10, 0.025, 0.325, "Time constant of transient impact terms, seconds"),
        "stroke_scale": Knob(1.0, 0.5, 2.5, "Multiplier on unloading and sliding travel scales"),
        "ridge": Knob(0.8, 0.05, 3.05, "Regularization of training coefficients"),
    }

    def __init__(self, snapshot: Path):
        super().__init__(snapshot)
        digest = hashlib.sha256(self.fingerprint.encode())
        for path in (__file__, compliant.__file__):
            digest.update(Path(path).read_bytes())
        self.fingerprint = digest.hexdigest()

    def model(self, parameters):
        forces, scalars = self.data["train"]
        basis = _design(parameters, forces[:, :PREFIX], scalars)
        x = basis.reshape(-1, basis.shape[-1])
        y = forces[:, PREFIX:].ravel()
        weights = np.linalg.solve(x.T @ x + parameters["ridge"] * np.eye(x.shape[1]), x.T @ y)
        return {"parameters": parameters, "coefficients": weights.tolist()}

    def evaluate(self, parameters, split):
        if split not in self.data:
            raise ValueError("compliant split must be train or val")
        forces, scalars = self.data[split]
        return forces[:, PREFIX:], forecast(self.model(parameters), forces[:, :PREFIX], scalars)

    def export(self, parameters, folder):
        (folder / "compliant.json").write_text(json.dumps(self.model(parameters), indent=2) + "\n")
