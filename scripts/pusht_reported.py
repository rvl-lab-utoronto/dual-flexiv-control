"""Join the reported Plot Designer Push T comparison to matched simulations.

The figure is the authority for hardware totals. Its cells are never used
to fit the predictor. Checkpoint IDs come from the Jeju deployment metadata.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_december as december

rank = december.rank
LEVELS = dict(
    zip(
        december.candidates.runner.CONDITIONS,
        ("Nominal", "Easy", "Hard", "Extra hard"),
        strict=True,
    )
)
PLOT = {
    "id": "mug_ours_auxq2_levels_short",
    "figure": "figures/evals/mug_baselines_comparison.pdf",
    "panel": "Push T",
    "sha256": "7d7332dafab305ecf3a5898812c804f123fc4e86a4e1a1b9c7d016b5416518e4",
    "views_sha256": "d10e7d98ed56a3bcc0e7ae1d94494f55aba97778ff56d81acef4353b65eb4a4b",
    "levels": list(LEVELS.values()),
    "n": 20,
    "hits": {
        "π₀.₅": [18, 3, 2, 0],
        "RoboEngine": [15, 3, 1, 0],
        "RoViAug": [16, 7, 0, 0],
        "Ours": [20, 16, 9, 0],
    },
}
# A method may use a different checkpoint on the left camera. Keep the
# identity of every simulated cell, including the two RoboEngine deployments.
CHECKPOINTS = {
    "π₀.₅": ["cba3186e4ef876d2"] * 4,
    "RoboEngine": ["7fe273b13dfdb278"] * 2 + ["20c34ad1869db824"] * 2,
    "RoViAug": ["653033ed174b6cba"] * 4,
    "Ours": ["bf713330bb932ee9"] * 4,
}


def hardware(method, condition):
    if method not in PLOT["hits"]:
        return None, None, None
    hit = PLOT["hits"][method]
    n = PLOT["n"]
    if condition == "mean":
        return sum(hit), n * len(hit), sum(hit) / (n * len(hit))
    hits = hit[list(LEVELS).index(condition)]
    return hits, n, hits / n


def read(path):
    return json.loads(path.read_text())


def check_original(paths, frozen, checkpoint, prompt, partition):
    for path, seed in zip(paths, frozen["settings"]["seeds"], strict=True):
        cfg = read(path / "panel.json")
        if (
            cfg.pop("policy_settings").get(checkpoint) != prompt
            or cfg.pop("partition") != partition
            or cfg.pop("seed") != seed
            or rank.digest(cfg) != frozen["settings"]["panel"]
        ):
            raise ValueError(f"wrong panel or policy at {path}")


def check_december(paths, frozen, common, checkpoint, conditions, expected_hashes):
    items = []
    for path, seed in zip(paths, frozen["settings"]["seeds"], strict=True):
        cfg = read(path / checkpoint / "info.json")
        item = cfg.pop("item")
        if (
            cfg != {**common, "seed": seed, "conditions": conditions}
            or item["input"]["name"] != checkpoint
            or (expected_hashes is not None and item["sha256"] != expected_hashes)
            or (items and item != items[0])
        ):
            raise ValueError(f"December inputs or panel changed for {checkpoint}")
        items.append(item)
    return items[0]["sha256"]


def complete(base, frozen, bank, rule, prompt, candidates, panel):
    """Replace all old November hard results, then verify the complete panel."""
    seeds = frozen["settings"]["seeds"]
    common = december.signature(base, frozen, prompt)
    paths = [base / "december" / str(s) for s in seeds]
    sources = {}
    hashes = {}
    for method in [*CHECKPOINTS, *candidates]:
        candidate = candidates.get(method)
        ids = CHECKPOINTS.get(method, [method] * len(LEVELS))
        required = ["medium", "hard"] if method in ("π₀.₅", "RoboEngine") else ["hard"]
        hashes[method] = check_december(
            paths,
            frozen,
            common,
            ids[-1],
            required,
            candidate["sha256"] if candidate else None,
        )
        sources[method] = {}
        for cond, ck in zip(LEVELS, ids, strict=True):
            if cond in required:
                roots = paths
            elif candidate:
                # Already independently verified by load_run.
                roots = [base / "candidates" / f"{candidate['run']}-{s}" for s in seeds]
            else:
                reserved = method == "RoViAug"
                runs = (
                    [f"frozen-{s}" for s in seeds] if reserved else frozen["train_runs"]
                )
                roots = [base / "panels" / run for run in runs]
                check_original(
                    roots, frozen, ck, prompt, "holdout" if reserved else "train"
                )
            sources[method][cond] = [str(p.relative_to(base) / ck) for p in roots]
            if candidate and cond not in required:
                continue
            cell = rank.extract(roots, bank, [(ck, cond)], rule)[ck, cond]
            if (
                (method, cond) in panel
                and cond != "hard"
                and not np.array_equal(panel[method, cond], cell)
            ):
                raise ValueError(f"reference differs from frozen features for {cond}")
            panel[method, cond] = cell
    return {
        "figure": PLOT,
        "checkpoints": CHECKPOINTS,
        "sources": sources,
        "december": common,
        "december_hashes": hashes,
    }


def annotate(rows):
    for row in rows:
        policy, cond = row["policy"], row["condition"]
        k, n, real = hardware(policy, cond)
        size = (40 if row["seed"] == "pooled" else 20) * (4 if cond == "mean" else 1)
        yield {
            "method": policy if policy in CHECKPOINTS else "Curriculum",
            "variant": None if policy in CHECKPOINTS else policy.split("_", 1)[0],
            "level": "Mean" if cond == "mean" else LEVELS[cond],
            "reported_hits": k,
            "reported_n": n,
            "reported_sr": real,
            "sim_hits": round(row["sim_sr"] * size),
            "sim_n": size,
            **row,
        }


def agreement(rows):
    result = {}
    for cond in [*LEVELS, "mean"]:
        arm = [
            row
            for row in rows
            if row["seed"] == "pooled"
            and row["condition"] == cond
            and row["reported_sr"] is not None
        ]
        if {r["method"] for r in arm} != set(CHECKPOINTS) or len(arm) != len(
            CHECKPOINTS
        ):
            raise ValueError("expected exactly the four reported arms")
        real = np.array([r["reported_sr"] for r in arm])
        forecasts = np.array([r["predicted_sr"] for r in arm])
        result[arm[0]["level"]] = {
            "n_methods": len(arm),
            "pearson_r": rank.score.pearson(real, forecasts),
            "mae": float(np.mean(abs(real - forecasts))),
        }
    return result
