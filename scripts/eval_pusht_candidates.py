"""Run new converted Jeju pi0.5 checkpoints without a hardware evaluation.

Use one candidate object or a list of objects in candidates.json. Required
fields are name, checkpoint (absolute converted directory), and normalization
(absolute norm_stats.json path). Extra provenance fields are kept verbatim.

    py=$HOME/lerobot-rtc/.venv/bin/python
    for s in 571 9901; do
        "$py" scripts/eval_pusht_candidates.py --candidates candidates.json --run new --seed "$s"
    done
    "$py" scripts/eval_pusht_candidates.py --candidates candidates.json --run new --score

The output directory is closed_loop/<revision>/candidates under the benchmark
root. Each seed has its own resumable NAME-SEED directory. NAME.json contains
the forecasts. Restrict both commands with --conditions for a smaller panel.
Nominal may require extra easy rollouts for the frozen calibration.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import rank_pusht_panel as rank

runner = rank.runner
loop = runner.loop


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name
    ):
        raise ValueError(f"invalid run or candidate name {name!r}")
    return name


def candidates(path):
    """Pin the weights, tokenizer, normalization, and user-supplied provenance."""
    items = json.loads(path.read_text())
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, list) or not items:
        raise ValueError("expected a candidate or nonempty candidate list")
    result = {}
    seen = set()
    for item in items:
        name = safe_name(item["name"])
        ckpt, stats = Path(item["checkpoint"]), Path(item["normalization"])
        if name in result or ckpt.resolve() in seen:
            raise ValueError(f"duplicate candidate name or directory for {name}")
        if not ckpt.is_absolute() or not stats.is_absolute():
            raise ValueError("checkpoint and normalization paths must be absolute")
        seen.add(ckpt.resolve())
        norm = json.loads(stats.read_text())["norm_stats"]
        for field in ("state", "actions"):
            quantiles = np.asarray(
                [norm[field][q] for q in ("q01", "q99")], dtype=float
            )
            if (
                quantiles.shape != (2, 8)
                or not np.isfinite(quantiles).all()
                or np.any(quantiles[1] < quantiles[0])
            ):
                raise ValueError(f"bad {field} normalization for {name}")
        files = {
            "normalization": stats,
            "weights": ckpt / "model.safetensors",
            "tokenizer": ckpt / "paligemma_tokenizer.model",
        }
        if not all(p.is_file() and p.stat().st_size for p in files.values()):
            raise ValueError(f"missing or empty converted files for {name}")
        result[name] = {
            "input": item,
            "sha256": {k: loop.hash_file(p) for k, p in files.items()},
        }
    return result


def training_template(base, frozen):
    """Recreate the original panel digest, including all simulator code and assets."""
    if frozen["source"] != rank.source_signature():
        raise ValueError("ranking code changed after calibration")
    settings = frozen["settings"]
    seeds = settings["seeds"]
    if len(seeds) != 2 or len(set(seeds)) != 2:
        raise ValueError("expected two distinct frozen seeds")
    sources = [
        Path(runner.__file__),
        Path(loop.__file__),
        *sorted(Path(runner.controller.__file__).parent.glob("*.py")),
    ]
    current = {
        "revision": base.name,
        "source": {p.name: loop.hash_file(p) for p in sources},
        "control_sha256": loop.hash_file(base / "control_fit.json"),
        "assets": {
            p.name: loop.hash_file(p)
            for p in sorted((base / "assets").iterdir())
            if p.is_file()
        },
        "wrist_sha256": loop.hash_file(base / "wrist/color.safetensors"),
    }
    prompts = set()
    for run, seed in zip(frozen["train_runs"], seeds, strict=True):
        config = json.loads((base / "panels" / run / "panel.json").read_text())
        if config.pop("partition") != "train" or config.pop("seed") != seed:
            raise ValueError("wrong reference panel or seed")
        (prompt,) = [
            v for k, v in config.pop("policy_settings").items() if k.startswith("bf71")
        ]
        prompts.add(prompt)
        if rank.digest(config) != settings["panel"] or any(
            config[k] != v for k, v in current.items()
        ):
            raise ValueError(
                "simulator, reset bank or calibration differs from the frozen panel"
            )
    if len(prompts) != 1:
        raise ValueError("inconsistent reference prompt")
    return config, prompts.pop()


def candidate_groups(items, prompt, bank):
    plan = {}
    for name, record in items.items():
        obj = record["input"]
        plan[name] = {
            "settings": {"checkpoint": name, "prompt": prompt},
            "server": {
                "checkpoint": obj["checkpoint"],
                "normalization": obj["normalization"],
                "policy_artifact": {
                    "normalization": {"sha256": record["sha256"]["normalization"]}
                },
            },
        }
    return runner.panel_groups(plan, bank)


def forecasts(paths, config, keys, frozen, bank, rule):
    """Only compare fully evaluated panels with identical candidate fingerprints."""
    seeds = frozen["settings"]["seeds"]
    for p, seed in zip(paths, seeds, strict=True):
        if json.loads((p / "panel.json").read_text()) != {**config, "seed": seed}:
            raise ValueError(f"wrong seed or candidate inputs for {p}")
    model = frozen["model"]
    panel = rank.extract(paths, bank, rank.requirements(keys, model["recipe"]), rule)
    rows = rank.predictions(panel, keys, model)
    for k, row in rows.items():
        row["policy"] = k[0]
        row["sim_by_seed"] = panel[k][:, :, 0].mean(axis=1).tolist()
    for cond in runner.CONDITIONS:
        subset = [k for k in keys if k[1] == cond]
        if not subset:
            continue
        wins, intervals = rank.ranking.stability(panel, subset, model)
        for k, win, interval in zip(subset, wins, intervals, strict=True):
            rows[k]["sim_interval"] = interval.tolist()
            if len(subset) > 1:
                rows[k]["win_support"] = float(win)
    return {
        **config,
        "seeds": seeds,
        "recipe": model["recipe"],
        "cells": list(rows.values()),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht"
    )
    parser.add_argument("--run", required=True, type=safe_name)
    parser.add_argument("--candidates", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--score", action="store_true")
    parser.add_argument(
        "--conditions", nargs="+", choices=runner.CONDITIONS, default=runner.CONDITIONS
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="validate inputs and pin the seed panel without CUDA",
    )
    args = parser.parse_args()
    if args.score and args.prepare_only:
        parser.error("--prepare-only needs --seed")
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    base = args.root / "closed_loop" / revision
    frozen = json.loads((base / "ranking/stable.json").read_text())
    seeds = frozen["settings"]["seeds"]
    if not args.score and args.seed not in seeds:
        parser.error(f"--seed must be one of {seeds}")
    template, prompt = training_template(base, frozen)
    bank = template["cases"]
    rule = template["rule"]
    items = candidates(args.candidates)
    config = {
        "revision": revision,
        "partition": "prospective",
        "frozen": rank.digest(frozen),
        "wrapper_sha256": loop.hash_file(Path(__file__)),
        "panel": frozen["settings"]["panel"],
        "prompt": prompt,
        "candidates": items,
    }
    root = base / "candidates"
    paths = [root / f"{args.run}-{s}" for s in seeds]
    # Reject a changed candidate before spending another seed's GPU time.
    for path, seed in zip(paths, seeds, strict=True):
        record = path / "panel.json"
        if record.exists() and json.loads(record.read_text()) != {
            **config,
            "seed": seed,
        }:
            raise ValueError(f"candidate inputs changed for {path}, use a new run name")
    conditions = [c for c in runner.CONDITIONS if c in args.conditions]
    keys = [(ck, c) for ck in items for c in conditions]
    if args.score:
        output = forecasts(paths, config, keys, frozen, bank, rule)
        stem = (
            args.run
            if len(conditions) == len(runner.CONDITIONS)
            else f"{args.run}.{'-'.join(conditions)}"
        )
        target = root / f"{stem}.json"
        rank.write(target, output, immutable=True)
        print(target)
        for row in sorted(
            output["cells"], key=lambda r: (r["condition"], -r["predicted_sr"])
        ):
            print(
                f"{row['condition']:8} {row['policy']}   strict {row['sim_sr']:.1%}   calibrated {row['predicted_sr']:.1%}"
            )
        return
    # Use only the fitted simulator and training membership. Neither the old
    # policy outcomes nor new hardware recordings are needed for a forecast.
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    m = runner.partition(manifest, "train")
    if m["revision"] != revision or m["scoring"]["rules"]["calibrated"] != rule:
        raise ValueError("snapshot mismatch")
    opts = SimpleNamespace(
        seed=args.seed,
        positions=20,
        limit=None,
        control=template["control"],
        control_fit=loop.load_control(base, m),
        wrist="color",
        track_wrist=True,
    )
    del m["episodes"]
    out = paths[seeds.index(args.seed)]
    record = out / "panel.json"
    if out.exists() and not record.exists() and any(out.iterdir()):
        raise ValueError(f"refusing to reuse unidentified files in {out}")
    rank.write(record, {**config, "seed": args.seed}, immutable=True)
    groups = candidate_groups(items, prompt, bank)
    required = rank.requirements(keys, frozen["model"]["recipe"])
    print(record, sorted(required), flush=True)
    if args.prepare_only:
        return
    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    loop.cv2.setNumThreads(1)
    opts.adapter = WristRGB.load(base / "wrist/color.safetensors", revision)
    net = JejuPolicy()
    for k, group in groups.items():
        if k in required:
            loop.run_group(opts, m, k, group, net, base / "assets", out)


if __name__ == "__main__":
    main()
