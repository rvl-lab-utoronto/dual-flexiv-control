"""Compare complete prospective runs on the frozen Jeju panel.

Writes summary.csv and summary.json. Each draw resamples the same positions
and seeds across policies and conditions. The mean weights the four condition
forecasts equally. Support describes simulator variability at fixed calibration.
Win support splits ties and includes all selected references. Candidate win
support is computed over new policies alone. The probability ahead counts only strict wins.
Intervals give 2.5th and 97.5th percentiles for the calibrated forecast.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_candidates as candidates
import pusht_reported as reported

rank = candidates.rank
ranking = rank.ranking
CONDITIONS = candidates.runner.CONDITIONS
REFERENCE = "Ours"
REPEATS = 5000
RNG_SEED = 428


def read(path):
    return json.loads(path.read_text())


def reference(base, frozen):
    """Recover the signed reset bank without opening hardware or policy files."""
    seeds = frozen["settings"]["seeds"]
    if (
        frozen["source"] != rank.source_signature()
        or frozen["fit"] != "stable"
        or len(seeds) != 2
        or len(set(seeds)) != 2
    ):
        raise ValueError("expected the frozen stable method and two seeds")
    paths = [
        base / "panels" / candidates.safe_name(run) for run in frozen["train_runs"]
    ]
    prompts = set()
    for path, seed in zip(paths, seeds, strict=True):
        cfg = read(path / "panel.json")
        settings = cfg.pop("policy_settings")
        (ck,) = [key for key in settings if key.startswith("bf71")]
        prompts.add((ck, settings[ck]))
        if (
            cfg.pop("partition") != "train"
            or cfg.pop("seed") != seed
            or cfg["revision"] != base.name
            or rank.digest(cfg) != frozen["settings"]["panel"]
        ):
            raise ValueError(f"training signature mismatch at {path}")
    if len(prompts) != 1:
        raise ValueError("inconsistent Ours checkpoint or prompt")
    ck, prompt = prompts.pop()
    bank, rule = cfg["cases"], cfg["rule"]
    if set(bank) != set(CONDITIONS) or any(
        [e["position"] for e in bank[c]] != list(range(20)) for c in CONDITIONS
    ):
        raise ValueError("expected four ordered 20-position panels")

    panel = {}
    for row in frozen["training_panel"]:
        if row["checkpoint"] != ck:
            continue
        key = REFERENCE, row["condition"]
        x = np.asarray(row["features"], dtype=float)
        if (
            key in panel
            or key[1] not in CONDITIONS
            or x.shape != (len(seeds), 20, len(ranking.FEATURES))
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"invalid frozen Ours features for {key}")
        panel[key] = x
    # The original freeze omitted hard. Only add it on exactly the same panel.
    if any((REFERENCE, c) not in panel for c in CONDITIONS if c != "hard"):
        raise ValueError("missing frozen Ours features")
    source = "frozen"
    if (REFERENCE, "hard") not in panel:
        files = [
            path / ck / "hard" / f"{i:02d}.npz" for path in paths for i in range(20)
        ]
        n = sum(p.is_file() for p in files)
        source = "missing" if n == 0 else "partial"
        if n == len(files):
            panel[REFERENCE, "hard"] = rank.extract(paths, bank, [(ck, "hard")], rule)[
                ck, "hard"
            ]
            source = "trajectories"
    return panel, bank, rule, prompt, {"checkpoint": ck, "hard_source": source}


def load_run(root, run, common, seeds, model, bank, rule, designer=False):
    """Check the run and both seed manifests, then re-score every trajectory."""
    # A new run need only simulate the three unchanged views. The initial
    # sweep also contains the previous November hard view. Validate those
    # files too, but never display them as December Extra hard.
    source = root / f"{candidates.safe_name(run)}.json"
    conditions = CONDITIONS
    if designer and not source.exists():
        source = root / f"{run}.nominal-easy-medium.json"
        conditions = CONDITIONS[:-1]
    doc = read(source)
    cells = doc.pop("cells")
    items = doc["candidates"]
    if len(items) != 1:
        raise ValueError(f"expected one candidate in {run}")
    name = candidates.safe_name(next(iter(items)))
    hashes = items[name]["sha256"]
    if (
        items[name]["input"]["name"] != name
        or set(hashes) != {"weights", "tokenizer", "normalization"}
        or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes.values())
    ):
        raise ValueError(f"invalid candidate identity in {run}")
    config = {**common, "candidates": items}
    if doc != {**config, "seeds": seeds, "recipe": model["recipe"]}:
        raise ValueError(f"forecast signature or seed order changed in {run}")
    paths = [root / f"{run}-{s}" for s in seeds]
    expected = {Path(name) / c / f"{i:02d}.npz" for c in conditions for i in range(20)}
    for p, s in zip(paths, seeds, strict=True):
        if read(p / "panel.json") != {**config, "seed": s}:
            raise ValueError(f"incorrect seed or inputs in {p}")
        if {f.relative_to(p) for f in p.rglob("*.npz")} != expected:
            raise ValueError(f"incomplete or mixed trajectories in {p}")

    keys = [(name, c) for c in conditions]
    stored = {(row["checkpoint"], row["condition"]): row for row in cells}
    if len(cells) != len(keys) or set(stored) != set(keys):
        raise ValueError(f"incomplete or mixed forecasts in {run}")
    panel = rank.extract(paths, bank, keys, rule)
    fields = [*ranking.FEATURES, "predicted_sr", "by_seed", "sim_by_seed"]
    for key, row in rank.predictions(panel, keys, model).items():
        saved = stored[key]
        row["sim_by_seed"] = panel[key][:, :, 0].mean(axis=1)
        if saved["policy"] != name or any(
            np.shape(saved[k]) != np.shape(row[k])
            or not np.allclose(saved[k], row[k], rtol=0, atol=1e-10)
            for k in fields
        ):
            raise ValueError(f"forecast does not match trajectories for {key}")
    return name, hashes, panel


def comparisons(panel, model, names, seed, repeats=REPEATS):
    """Use one bootstrap draw matrix for the entire comparison, including all reported methods."""
    keys = list(panel)
    draws = ranking.resample(panel, keys, model, repeats, RNG_SEED)
    samples = dict(zip(keys, draws.T, strict=True))
    # Use the same paired draws for the return-aware binary success rate.
    rng = np.random.default_rng(RNG_SEED)
    n, p = panel[keys[0]].shape[:2]
    boot_seeds = rng.integers(n, size=(repeats, n))
    positions = rng.integers(p, size=(repeats, p))
    strict = {
        k: x[boot_seeds[:, :, None], positions[:, None, :], 0].mean(axis=(1, 2))
        for k, x in panel.items()
    }
    rates = {
        k: [x[..., 0].mean(), ranking.predict(panel, k, model)]
        for k, x in panel.items()
    }
    for name in dict.fromkeys(p for p, _ in panel):
        group = [(name, c) for c in CONDITIONS]
        if all(k in panel for k in group):
            samples[name, "mean"] = np.mean([samples[k] for k in group], axis=0)
            strict[name, "mean"] = np.mean([strict[k] for k in group], axis=0)
            rates[name, "mean"] = np.mean([rates[k] for k in group], axis=0)
    for cond in (*CONDITIONS, "mean"):
        keys = [(n, cond) for n in names]
        ref = REFERENCE, cond
        keys.extend((m, cond) for m in reported.CHECKPOINTS if (m, cond) in samples)
        values = np.column_stack([samples[k] for k in keys])
        support = ranking.winner_support(values)
        candidate_support = ranking.winner_support(values[:, : len(names)])
        for i in sorted(range(len(keys)), key=lambda i: -rates[keys[i]][1]):
            key = keys[i]
            raw, estimate = rates[key]
            lo, hi = np.percentile(samples[key], [2.5, 97.5])
            gap = samples[key] - samples[ref] if ref in samples else None
            sim_lo, sim_hi = (
                np.percentile(strict[key] - strict[ref], [2.5, 97.5])
                if ref in strict
                else (None, None)
            )
            lower, upper = (
                np.percentile(gap, [2.5, 97.5]) if gap is not None else (None, None)
            )
            yield {
                "policy": key[0],
                "condition": cond,
                "seed": seed,
                "sim_sr": float(raw),
                "predicted_sr": float(estimate),
                "interval_low": float(lo),
                "interval_high": float(hi),
                "win_support": float(support[i]),
                "candidate_win_support": float(candidate_support[i])
                if key[0] in names
                else None,
                "sim_delta_ours": float(raw - rates[ref][0]) if ref in strict else None,
                "sim_delta_low": float(sim_lo) if sim_lo is not None else None,
                "sim_delta_high": float(sim_hi) if sim_hi is not None else None,
                "delta_ours": float(estimate - rates[ref][1])
                if gap is not None
                else None,
                "delta_interval_low": float(lower) if lower is not None else None,
                "delta_interval_high": float(upper) if upper is not None else None,
                "p_ahead_ours": float(np.mean(gap > 1e-12))
                if gap is not None
                else None,
                "p_tie_ours": float(np.mean(abs(gap) <= 1e-12))
                if gap is not None
                else None,
            }


def summarize(root, runs, designer=False):
    revision = read(root / "current.json")["revision"]
    base = root / "closed_loop" / revision
    frozen = read(base / "ranking/stable.json")
    seeds, model = frozen["settings"]["seeds"], frozen["model"]
    panel, bank, rule, prompt, reference_info = reference(base, frozen)
    common = {
        "revision": revision,
        "partition": "prospective",
        "frozen": rank.digest(frozen),
        "wrapper_sha256": candidates.loop.hash_file(Path(candidates.__file__)),
        "panel": frozen["settings"]["panel"],
        "prompt": prompt,
    }
    inputs = {}
    weights = set()
    for run in runs:
        name, hashes, features = load_run(
            base / "candidates",
            run,
            common,
            seeds,
            model,
            bank,
            rule,
            designer=designer,
        )
        if (
            name in inputs
            or name in reported.CHECKPOINTS
            or name in (k for ids in reported.CHECKPOINTS.values() for k in ids)
            or name == reference_info["checkpoint"]
            or hashes["weights"] in weights
        ):
            raise ValueError(f"duplicate candidate or weights in {run}")
        weights.add(hashes["weights"])
        inputs[name] = {"run": run, "sha256": hashes}
        panel.update(features)
    metadata = {}
    if designer:
        metadata = reported.complete(base, frozen, bank, rule, prompt, inputs, panel)
        reference_info["hard_source"] = "december"
    rows = list(comparisons(panel, model, inputs, "pooled"))
    for i, seed in enumerate(seeds):
        one = {k: x[i : i + 1] for k, x in panel.items()}
        rows.extend(comparisons(one, model, inputs, seed))
    if designer:
        rows = list(reported.annotate(rows))
        metadata["agreement"] = reported.agreement(rows)
    return {
        **common,
        **metadata,
        "seeds": seeds,
        "model": model,
        "reference": reference_info,
        "candidates": inputs,
        "bootstrap": {"repeats": REPEATS, "seed": RNG_SEED},
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=candidates.loop.BASE / "outputs/real2sim/pusht"
    )
    parser.add_argument("--runs", nargs="+", required=True, type=candidates.safe_name)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--designer",
        action="store_true",
        help="Use the four published methods and replace November hard with December Extra hard",
    )
    args = parser.parse_args()
    result = summarize(args.root, args.runs, designer=args.designer)
    rank.write(args.output / "summary.json", result)
    with (args.output / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result["rows"][0])
        writer.writeheader()
        writer.writerows(result["rows"])
    if args.designer:
        pooled = [r for r in result["rows"] if r["seed"] == "pooled"]
        winner = max(
            (r for r in pooled if r["method"] == "Curriculum" and r["level"] == "Mean"),
            key=lambda r: r["predicted_sr"],
        )["policy"]
        lookup = {(r["policy"], r["condition"]): r for r in pooled}
        fields = (
            "method",
            "variant",
            "level",
            "reported_hits",
            "reported_n",
            "reported_sr",
            "predicted_sr",
            "sim_hits",
            "sim_n",
            "sim_sr",
            "delta_ours",
            "delta_interval_low",
            "delta_interval_high",
            "sim_delta_ours",
            "sim_delta_low",
            "sim_delta_high",
        )
        with (args.output / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for policy in [*reported.CHECKPOINTS, winner]:
                writer.writerows(lookup[policy, c] for c in (*CONDITIONS, "mean"))


if __name__ == "__main__":
    main()
