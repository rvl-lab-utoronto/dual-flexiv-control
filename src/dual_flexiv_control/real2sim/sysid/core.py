"""A replay adapter owns the simulator. A proposer can only suggest bounded values."""

import fcntl
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Knob:
    default: float
    low: float
    high: float
    description: str


class Problem(Protocol):
    title: str
    unit: str
    knobs: dict[str, Knob]
    fingerprint: str

    def evaluate(self, parameters: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
        """Return observations then predictions, one row per case."""
        ...

    def export(self, parameters: dict, folder: Path) -> None:
        """Write standalone, reusable simulator inputs into a fresh folder."""
        ...


def normalize(knobs, overrides):
    """Partial local edits start at defaults. Always validate even with structured output."""
    if not isinstance(overrides, dict) or not overrides.keys() <= knobs.keys():
        raise ValueError(f"expected a parameter object with keys from {sorted(knobs)}")
    values = {}
    for name, knob in knobs.items():
        value = overrides.get(name, knob.default)
        if type(value) not in (int, float) or not knob.low <= value <= knob.high:
            raise ValueError(f"{name} must be a number in [{knob.low}, {knob.high}]")
        values[name] = float(value)
    return values


def score(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    if actual.shape != predicted.shape or not actual.size or actual.ndim not in (1, 2):
        raise ValueError("need matching nonempty [cases] or [cases, steps] arrays")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("nonfinite observation or prediction")
    with np.errstate(over="raise", invalid="raise"):
        error = predicted - actual
        result = {
            "cases": len(actual),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "bias": float(error.mean()),
            "max_abs": float(np.abs(error).max()),
        }
        if actual.ndim == 2:
            result["peak_mae"] = float(np.abs(predicted.max(axis=1) - actual.max(axis=1)).mean())
        return result


def _write(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


@contextmanager
def study(problem: Problem, output: Path):
    """One writer per dataset and evaluator. New inputs get a separate trial history."""
    identity = {
        "task": problem.title, "unit": problem.unit,
        "knobs": {k: asdict(v) for k, v in problem.knobs.items()},
        "fingerprint": problem.fingerprint,
        "scoring": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    folder = output / key
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "study.json"
        data = json.loads(path.read_text()) if path.exists() else {"identity": identity, "trials": []}
        if data["identity"] != identity:
            raise ValueError("study belongs to different data or simulator")
        yield Study(problem, folder, data)


class Study:
    def __init__(self, problem: Problem, folder: Path, data: dict):
        self.problem = problem
        self.folder = folder
        self.data = data
        self.trials = data["trials"]

    @property
    def best(self):
        return min(self.trials, key=lambda t: (t["train"]["mae"], t["train"]["rmse"]))

    def trial(self, overrides, reason, source="manual"):
        params = normalize(self.problem.knobs, overrides)
        if not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 500:
            raise ValueError("expected 1–500 characters explaining the trial")
        for old in self.trials:
            if old["parameters"] == params:
                return old
        if not self.trials and params != normalize(self.problem.knobs, {}):
            self.trial({}, "Unmodified reference", "baseline")
        actual, predicted = self.problem.evaluate(params, "train")
        metrics = score(actual, predicted)
        if self.trials:
            with np.load(self.folder / self.trials[0]["id"] / "train.npz") as baseline:
                if not np.array_equal(actual, baseline["actual"]):
                    raise ValueError("training observations changed between trials")
        # Publish the reusable model and predictions before updating the index.
        with tempfile.TemporaryDirectory(dir=self.folder, prefix="trial-") as tmp:
            draft = Path(tmp)
            self.problem.export(params, draft)
            np.savez_compressed(draft / "train.npz", actual=actual, predicted=predicted)
            row = {"id": f"{len(self.trials):03d}-{draft.name}", "parameters": params, "train": metrics,
                   "source": source, "reason": reason}
            _write(draft / "trial.json", row)
            draft.rename(self.folder / row["id"])
        self.trials.append(row)
        _write(self.folder / "study.json", self.data)
        return row

    def context(self):
        """Only structured, numerical training history leaves the experiment."""
        def summary(t):
            return {"parameters": t["parameters"], "train": t["train"]}

        return {
            "task": self.problem.title, "unit": self.problem.unit,
            "instructions": (
                "Minimize training mean absolute error. Bias is predicted minus measured. "
                "Suggest one new complete parameter vector within the bounds and a short reason. "
                "Prefer changing a single parameter when observations are scarce."
            ),
            "knobs": self.data["identity"]["knobs"],
            "best": summary(self.best) if self.trials else None,
            "recent": [summary(t) for t in self.trials[-12:]],
        }

    def proposal_schema(self):
        props = {k: {"type": "number"} for k in self.problem.knobs}
        return {
            "type": "object", "additionalProperties": False, "required": ["parameters", "reason"],
            "properties": {
                "parameters": {"type": "object", "additionalProperties": False,
                               "required": list(props), "properties": props},
                "reason": {"type": "string"},
            },
        }

    def ask(self, propose):
        self.trial({}, "Unmodified reference", "baseline")
        request = propose(deepcopy(self.context()), self.proposal_schema())
        if (not isinstance(request, dict) or request.keys() != {"parameters", "reason"}
                or not isinstance(request["parameters"], dict)
                or request["parameters"].keys() != self.problem.knobs.keys()):
            raise ValueError("expected a complete parameter proposal and reason")
        return self.trial(request["parameters"], request["reason"], "agent")

    def fit(self, names, rounds):
        """Pattern search, halve the step after sweeping the selected coordinates."""
        if not names or not set(names) <= self.problem.knobs.keys() or not 1 <= rounds <= 12:
            raise ValueError("choose known parameters and 1–12 rounds")
        self.trial({}, "Unmodified reference", "baseline")
        for i in range(rounds):
            for name in names:
                center = self.best["parameters"]
                knob = self.problem.knobs[name]
                step = (knob.high - knob.low) / 2 ** (i + 2)
                for sign in (-1, 1):
                    value = min(knob.high, max(knob.low, center[name] + sign * step))
                    self.trial({**center, name: value}, f"Sweep {name} by {sign * step:+.6g}", "local")
        return self.best

    def validate(self):
        """Only the training winner and unchanged reference see validation observations."""
        if not self.trials:
            raise ValueError("run a trial or fit first")
        baseline, candidate = self.trials[0], self.best
        for t in (baseline, candidate):
            if "val" not in t:
                actual, predicted = self.problem.evaluate(t["parameters"], "val")
                metrics = score(actual, predicted)
                if t is not baseline:
                    with np.load(self.folder / baseline["id"] / "val.npz") as reference:
                        if not np.array_equal(actual, reference["actual"]):
                            raise ValueError("validation observations changed between trials")
                np.savez_compressed(self.folder / t["id"] / "val.npz", actual=actual, predicted=predicted)
                t["val"] = metrics
                _write(self.folder / "study.json", self.data)
        a, b = baseline["val"], candidate["val"]
        improved = (b["mae"] < a["mae"] and b["rmse"] <= a["rmse"]
                    and b.get("peak_mae", 0) <= a.get("peak_mae", 0))
        result = {"unit": self.problem.unit, "baseline": baseline, "candidate": candidate,
                  "improved": improved, "recommended": candidate["id"] if improved else baseline["id"]}
        _write(self.folder / "comparison.json", result)
        return result
