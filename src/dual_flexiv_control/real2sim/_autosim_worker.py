"""Adapter launched with the pinned AutoSim py/ directory on PYTHONPATH."""

import json
import sys
from pathlib import Path

import seed_kb
from autosim_eval import sandbox
from autosim_eval.runner import run_eval

# Keep every rollout for physical-unit diagnostics alongside AutoSim's native metrics.
# This runs in the trusted evaluator, never in the candidate.
CAPTURE = """
_upstream = score_splits

def score_splits(splits, *args, **kwargs):
    arrays = {}
    for name, (rollouts, samples) in splits.items():
        if all(r["shape_ok"] and r["finite"] for r in rollouts):
            arrays[name] = np.stack([r["preds"] for r in rollouts])
    np.savez_compressed("predictions.npz", **arrays)
    return _upstream(splits, *args, **kwargs)
"""


if __name__ == "__main__":
    spec = seed_kb.BUILTIN["jenga_probe"]
    response = run_eval(
        {
            "datasetId": spec.problem_id,
            "fieldNames": spec.field_names,
            "accessCode": seed_kb.rollout_access(spec),
            "comparisonCode": (seed_kb.SEED / "rollout_rmse.py").read_text() + CAPTURE,
            "runCode": Path("candidate.py").read_text(),
            "rolloutHorizon": spec.rollout_horizon,
            "splits": ["train", sys.argv[1]],
        }
    )
    response["sandbox"] = "bwrap" if sandbox.bwrap_available() else "audit hook"
    Path("evaluation.json").write_text(json.dumps(response, indent=2))
