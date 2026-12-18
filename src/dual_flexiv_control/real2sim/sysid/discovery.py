"""Model search. Agents supply equations, the host owns fitting and replay."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import equations, optimizers
from .core import Knob, normalize, score
from .force import Force
from .probes import manifest_from

COMPLIANT = """soft = clip(1 - (x_max - x) / 1.8, 0, 1)
hard = clip(1 - (x_max - x) / 0.6, 0, 1)
slide = min(1, x_max / 1.6)
impact = exp(-t / 0.10)
feature_0 = soft
feature_1 = hard
feature_2 = soft * f0
feature_3 = hard * f0
feature_4 = soft * center
feature_5 = soft * above
feature_6 = soft * center * above
feature_7 = soft * slide
feature_8 = soft * slide * f0
feature_9 = impact
feature_10 = impact * f0
feature_11 = impact * center
feature_12 = impact * center * above
feature_13 = min(0, dx)
feature_14 = soft - 1 - s0
feature_15 = hard - 1 - s1
s0 = soft - 1
s1 = hard - 1"""

SLIDER = """spring = where(t <= dt, max(0, f0), s0)
s0 = clip(spring + dx, 0, 0.2 * (1 + 2 * above))
feature_0 = s0"""

FORCE_GUIDE = """Forecast wrist axial force in N at 15 Hz after contact with a Jenga block.
Travel from touch is prescribed, positive into tower. Above is layers above the
probed block, slot is -1, 0 or 1. f_prev is the constant sample BEFORE touch.
An unloading wrist can measure negative force. Direct readout predicts force as
feature_0 alone. Ridge readout linearly combines all features without extra intercept.
Training predictions use leave-one-recording-session-out ridge regression.
Final coefficients fit all training sessions. Default L2 penalty is 0.8, optionally
supply a positive parameter named ridge. Diagnostics are signed prediction minus
measurement and absolute errors by phase. Peak MAE compares per-trace maxima."""


def _object(properties):
    return {"type": "object", "additionalProperties": False,
            "required": list(properties), "properties": properties}


def schema(tower):
    def choice(options):
        return {"type": "string", "enum": options}

    return _object({
        "reason": {"type": "string"},
        "source": {"type": "string"},
        "parameters": {"type": "array", "items": _object({
            "name": {"type": "string"}, "low": {"type": "number"},
            "high": {"type": "number"}, "initial": {"type": "number"}})},
        "optimizer": choice(list(optimizers.OPTIMIZERS)),
        "loss": choice(["mae", "rmse"] if tower else ["mae", "rmse", "peak_mae"]),
        "readout": choice(["direct"] if tower else ["ridge", "direct"]),
    })


def compile_proposal(proposal, tower=False):
    spec = schema(tower)["properties"]
    if not isinstance(proposal, dict) or proposal.keys() != spec.keys():
        raise ValueError("expected exactly the required proposal fields")
    for key in ("readout", "optimizer", "loss"):
        if proposal[key] not in spec[key]["enum"]:
            raise ValueError(f"invalid {key}")
    reason = proposal["reason"]
    if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
        raise ValueError("expected a reason of 1–500 characters")
    params = proposal["parameters"]
    if not isinstance(params, list) or len(params) > 12:
        raise ValueError("expected a list of up to 12 parameters")
    knobs = {}
    for item in params:
        if not isinstance(item, dict) or item.keys() != {"name", "low", "high", "initial"}:
            raise ValueError("expected name, low, high and initial per parameter")
        name = item["name"]
        if not isinstance(name, str) or name in knobs:
            raise ValueError("expected distinct parameter names")
        lo, hi, initial = (item[k] for k in ("low", "high", "initial"))
        if (any(type(v) not in (int, float) for v in (lo, hi, initial))
                or not -1e5 <= lo <= initial <= hi <= 1e5 or lo == hi):
            raise ValueError("require -1e5 <= low <= initial <= high <= 1e5 and low < high")
        if name == "ridge" and proposal["readout"] == "ridge" and lo <= 0:
            raise ValueError("ridge penalty must be positive throughout its range")
        knobs[name] = Knob(initial, lo, hi, "agent")
    equation = equations.Equation(proposal["source"], list(knobs))
    if proposal["readout"] == "direct" and equation.n_features != (3 if tower else 1):
        raise ValueError("direct readout needs three tower outputs or one force output")
    return equation, knobs


def _ridge(features, target, penalty):
    x = features.reshape(-1, features.shape[-1])
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ target.ravel())


def forecast(model, prefix, scalars):
    """Replay an exported force candidate without the fitting data or model CLI."""
    eq, knobs = compile_proposal(model["proposal"])
    features = eq.run(normalize(knobs, model["parameters"]), prefix, scalars)
    if model["proposal"]["readout"] == "direct":
        return features[:, :, 0]
    return features @ np.asarray(model["coefficients"])


def _diagnostics(actual, predicted, scalars):
    dx = np.diff(scalars[:, 5:], axis=1)
    first = np.broadcast_to(np.arange(16) < 2, actual.shape)
    masks = {"impact": first, "push_after_impact": ~first & (dx > 0.01),
             "withdrawal": dx < -0.01, "hold": abs(dx) <= 0.01,
             "center": scalars[:, 1] == 0, "outer": scalars[:, 1] != 0}
    result = {}
    for name, mask in masks.items():
        if mask.any():
            y, error = actual[mask], (predicted - actual)[mask]
            result[name] = {k: round(float(v), 5) for k, v in {
                "samples": y.size, "mean_force": y.mean(), "bias": error.mean(),
                "mae": abs(error).mean()}.items()}
    return result


class Replay:
    """A fixed host for evaluating causal contact dynamics or MuJoCo material laws."""

    def __init__(self, snapshot: Path, task: str, jobs=3):
        self.tower = task == "tower"
        self.schema = schema(self.tower)
        self.task = task
        if self.tower:
            from . import designed_tower
            self.problem = designed_tower.DesignedTower(snapshot, jobs)
            self.guide = designed_tower.GUIDE
            source = designed_tower.SOURCE
            groups = []
        else:
            self.problem = Force(snapshot)
            self.guide = FORCE_GUIDE
            source = COMPLIANT if task == "compliant" else SLIDER
            manifest = manifest_from(snapshot)
            sessions = {e["id"]: e["run_id"] for e in manifest.get("episodes", []) if e.get("run_id")}
            groups = [sessions[e["episode"]] for e in manifest["events"]["train"]
                      if e["episode"] in sessions]
            if len(groups) != len(self.problem.data["train"][0]) or len(set(groups)) < 2:
                raise ValueError("force discovery needs at least two identified training sessions")
            self.groups = np.unique(groups, return_inverse=True)[1]
        self.unit = self.problem.unit
        self.fingerprint = hashlib.sha256(json.dumps(
            [self.problem.fingerprint, groups, self.task]).encode()).hexdigest()
        self.reference = {
            "reason": "Fixed DFC reference", "source": source, "parameters": [],
            "optimizer": "pattern", "loss": "mae",
            "readout": "ridge" if task == "compliant" else "direct",
        }

    def evaluate(self, equation, params, readout, split):
        if split not in ("train", "val"):
            raise ValueError("expected train or val")
        if self.tower:
            self.problem.equation = equation
            actual, pred = self.problem.evaluate(params, split)
            return actual, pred, None

        forces, scalars = self.problem.data[split]
        actual = forces[:, 4:]
        basis = equation.run(params, forces[:, :4], scalars)
        if readout == "direct":
            return actual, basis[:, :, 0], None

        penalty = params.get("ridge", 0.8)
        if split == "train":
            prediction = np.empty_like(actual)
            for group in np.unique(self.groups):
                mask = self.groups == group
                weights = _ridge(basis[~mask], actual[~mask], penalty)
                prediction[mask] = basis[mask] @ weights
            return actual, prediction, None
        train, inputs = self.problem.data["train"]
        design = equation.run(params, train[:, :4], inputs)
        weights = _ridge(design, train[:, 4:], penalty)
        return actual, basis @ weights, weights.tolist()

    def fit(self, proposal, budget, seed):
        eq, knobs = compile_proposal(proposal, self.tower)
        best, history = {}, []

        def objective(params):
            try:
                actual, pred, _ = self.evaluate(eq, params, proposal["readout"], "train")
                metrics = score(actual, pred)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                history.append({"parameters": params, "error": str(exc)[:180]})
                return 1e100
            history.append({"parameters": params, "train": metrics})
            loss = metrics[proposal["loss"]]
            if not best or loss < best["train"][proposal["loss"]]:
                best.update(parameters=params, train=metrics)
                if not self.tower:
                    best["diagnostics"] = _diagnostics(actual, pred, self.problem.data["train"][1])
            return loss

        if knobs:
            optimizers.search(proposal["optimizer"], objective, normalize(knobs, {}), knobs,
                              budget=budget, seed=seed)
        else:
            objective({})
        if not best:
            raise ValueError(history[0]["error"])
        return {"proposal": proposal, **best, "calls": len(history)}, history
