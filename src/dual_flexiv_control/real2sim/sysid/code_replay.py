"""Host-side data partitioning and measurements for editable Python simulators.

Only the supplied disposable worker imports edited sources. The host sends JSON
inputs, checks numerical predictions, and computes metrics against its own labels.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import core, discovery

_ROOT = Path(__file__).resolve().parents[1]

_FORCE_GUIDE = """Edit compliant.py directly and optionally add Python modules.
Implement fit(train), then rollout(data, scalars, dt, n_steps) -> [16,1] force in N.
fit receives a list of dicts. Each has data_in [4,1] forces ending at first touch,
data_out [16,1] future forces, scalars [22] and dt=1/15 s. Arrays are NumPy floats.
scalars contains layers above, slot (-1,0,1), then 20 prescribed tip positions in mm
relative to first touch. Travel into the tower is positive. rollout gets data_in,
scalars, dt and n_steps=16. A fresh worker fits once per held-out session on the
other training sessions, then predicts each excluded trace without force labels.
Keep rollouts independent and causal. Validation refits on all training sessions.
Experiment inputs['train'] has all training rows in the same format as JSON lists.
inputs['folds'] gives lists of zero-based row indexes to hold out together.
Report aggregate diagnostics only. Bias means predicted minus measured force."""

_TOWER_GUIDE = """Edit scene.py directly and optionally add Python modules.
Implement build_xml(config, layers, friction, by_slot, gap_m=...) and
replay(xml, config, probe) -> [frames,3*layers,7] block poses (xyz m, quaternion wxyz).
Order blocks by increasing layer and then slot -1, 0, 1. probe contains NumPy
tip [frames,3] in meters and times [frames] in seconds. The host measures final
protrusion against camera labels in mm. Preserve physical, finite rigid poses.
Experiment inputs have config (block_size, block_mass_kg, finger_size), friction,
by_slot and probes. Each training probe has layers, gap_m, tip, times as JSON
data and a camera dict (layer, slot, out_mm) available only in experiments.
Report aggregate diagnostics only. Bias means predicted minus measured protrusion."""

# These snippets run inside the worker. Never import candidate files on the host.
_SEED = """
import random
import numpy as np

random.seed(0)
np.random.seed(0)
"""

_FORCE_PROGRAM = _SEED + """
import compliant

train = [{k: np.asarray(v, dtype=float) if k != "dt" else v for k, v in row.items()}
         for row in inputs["train"]]
compliant.fit(train)
predictions = []
for row in inputs["queries"]:
    data = np.asarray(row["data_in"], dtype=float)
    scalars = np.asarray(row["scalars"], dtype=float)
    y = np.asarray(compliant.rollout(data, scalars, row["dt"], 16))
    if y.shape != (16, 1):
        raise ValueError("expected rollout output [16,1]")
    predictions.append(y[:, 0].tolist())
result = {"predictions": predictions}
"""

_TOWER_PROGRAM = _SEED + """
import scene

final = []
for row in inputs["probes"]:
    xml = scene.build_xml(inputs["config"], row["layers"], inputs["friction"],
                          inputs["by_slot"], gap_m=row["gap_m"])
    motion = {k: np.asarray(row[k]) for k in ("tip", "times")}
    poses = np.asarray(scene.replay(xml, inputs["config"], motion))
    if poses.shape != (len(row["times"]), 3 * row["layers"], 7):
        raise ValueError("expected replay output [frames,3*layers,7]")
    final.append(poses[-1].tolist())
result = {"poses": final}
"""


def _rows(forces, scalars, labels):
    rows = []
    for force, x in zip(forces, scalars, strict=True):
        row = {"data_in": force[:4, None].tolist(), "scalars": x.tolist(), "dt": 1 / 15}
        if labels:
            row["data_out"] = force[4:, None].tolist()
        rows.append(row)
    return rows


def _output(reply, key, count):
    if not isinstance(reply, dict) or reply.keys() != {key} or not isinstance(reply[key], list):
        raise ValueError(f"worker must return a list named {key}")
    if len(reply[key]) != count:
        raise ValueError(f"expected {count} rows of {key}")
    return reply[key]


def _matrix(values, shape):
    try:
        data = np.asarray(values)
        if data.shape == shape and data.dtype.kind in "iuf" and np.isfinite(data).all():
            return data.astype(float)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"expected a finite numeric matrix of shape {shape}")


class CodeReplay:
    def __init__(self, snapshot: Path, task: str):
        if task not in ("compliant", "tower"):
            raise ValueError("editable Python replay supports compliant and tower")
        # Use exactly the same manifest checks, data, folds and measurement units
        # as the equation competition. No equations are run in this mode.
        replay = discovery.Replay(snapshot, task)
        self.task, self.unit, self._problem = task, replay.unit, replay.problem
        if task == "compliant":
            source = _ROOT / "candidates" / "compliant.py"
            self.guide = _FORCE_GUIDE
            self._folds = [replay.groups == k for k in np.unique(replay.groups)]
        else:
            source = _ROOT / "scene.py"
            self.guide = _TOWER_GUIDE
        self.guide += "\nUse deterministic code. Seed any new random generators explicitly."
        self.sources = {source.name: source.read_text(encoding="utf-8")}
        digest = hashlib.sha256(json.dumps([replay.fingerprint, self.sources]).encode())
        for path in (__file__, core.__file__, discovery.__file__):
            digest.update(Path(path).read_bytes())
        self.fingerprint = digest.hexdigest()

    def experiment_inputs(self) -> dict:
        if self.task == "tower":
            return self._tower_inputs("train", labels=True)
        return {
            "train": _rows(*self._problem.data["train"], labels=True),
            "folds": [np.flatnonzero(mask).tolist() for mask in self._folds],
        }

    def evaluate(self, sources: dict[str, str], split: str, run):
        if split not in ("train", "val"):
            raise ValueError("expected train or val")
        if self.task == "tower":
            return self._tower(sources, split, run)

        train, inputs = self._problem.data["train"]
        forces, scalars = self._problem.data[split]
        actual = forces[:, 4:].copy()
        predictions = np.empty_like(actual)
        masks = self._folds if split == "train" else [np.ones(len(actual), dtype=bool)]
        for mask in masks:
            fit = ~mask if split == "train" else slice(None)
            # One invocation per fold keeps labels from all other invocations
            # (and any mutable state in the simulator) out of this worker.
            payload = {
                "train": _rows(train[fit], inputs[fit], labels=True),
                "queries": _rows(forces[mask], scalars[mask], labels=False),
            }
            reply = run(sources, _FORCE_PROGRAM, payload)
            count = len(payload["queries"])
            predictions[mask] = _matrix(_output(reply, "predictions", count), (count, 16))
        core.score(actual, predictions)
        return actual, predictions, discovery._diagnostics(actual, predictions, scalars)

    def _tower_inputs(self, split, *, labels=False):
        problem = self._problem
        probes = []
        for layout, motion, camera in problem.probes[split]:
            layers, gap = problem.layouts[layout]
            row = {"layers": layers, "gap_m": gap, "tip": motion["tip"].tolist(),
                   "times": motion["times"].tolist()}
            if labels:
                row["camera"] = {k: camera[k] for k in ("layer", "slot", "out_mm")}
            probes.append(row)
        config = {k: list(map(float, problem.config[k])) for k in ("block_size", "finger_size")}
        config["block_mass_kg"] = float(problem.config["block_mass_kg"])
        return {
            "config": config,
            "friction": float(problem.friction),
            "by_slot": {k: float(v) for k, v in problem.slots.items()
                        if re.fullmatch(r"[0-9]+:(?:-1|0|1)", k)},
            "probes": probes,
        }

    def _tower(self, sources, split, run):
        from ..validation import protrusion_mm

        probes = self._problem.probes[split]
        reply = run(sources, _TOWER_PROGRAM, self._tower_inputs(split))
        final = _output(reply, "poses", len(probes))
        actual, predictions, center = [], [], []
        for (layout, _, camera), values in zip(probes, final, strict=True):
            layers, _ = self._problem.layouts[layout]
            poses = _matrix(values, (3 * layers, 7))
            if (np.max(abs(poses[:, :3])) > 2 or np.max(abs(poses[:, 3:])) > 1.001
                    or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-4)):
                raise ValueError("expected bounded block positions and unit quaternions")
            predictions.append(protrusion_mm(poses[None], camera, self._problem.config["block_size"]))
            actual.append(camera["out_mm"])
            center.append(camera["slot"] == 0)
        y, pred, center = np.asarray(actual, float), np.asarray(predictions, float), np.asarray(center)
        diagnostics = {k: core.score(y[m], pred[m]) for k, m in (("center", center), ("outer", ~center))
                       if m.any()}
        return y, pred, diagnostics
