"""Calibrate a policy ranker on complete training panels, then test a frozen fit."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pusht_panel as runner
import score_pusht_closed_loop as score

from dual_flexiv_control.real2sim.pusht import ranking
from dual_flexiv_control.real2sim.pusht.closed_loop.data import groups
from dual_flexiv_control.real2sim.pusht.closed_loop.partition import partition


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def source_signature():
    return {
        p.name: runner.loop.hash_file(p)
        for p in (
            Path(__file__),
            Path(score.__file__),
            *sorted(Path(ranking.__file__).parent.glob("*.py")),
        )
    }


def human(plan):
    labels, matched = {}, set()
    for (_, c), g in plan.items():
        ck = g["settings"]["checkpoint"]
        key = ck, c
        if key in labels:
            raise ValueError(f"duplicate policy and condition {key}")
        cases = g["cases"]
        if [e["position"] for e in cases] != list(range(20)) or not all(
            e["success"] in (True, False) for e in cases
        ):
            raise ValueError("expected 20 ordered hardware outcomes")
        labels[key] = [int(e["success"]) for e in cases]
        if g["settings"]["camera"] == runner.SLOTS[c] and all(
            e["budget"] == 1500
            and e["at"][:10] >= "2026-11-18"
            and not (c == "nominal" and e["at"][:10] == "2026-11-19")
            for e in cases
        ):
            matched.add(key)
    return labels, matched


def panel_inputs(paths, part, training, manifest):
    """Require an identical trial bank, simulator and policy set across seeds."""
    bank = {c: runner.reference_resets(training, c) for c in runner.CONDITIONS}
    expected = {
        g["settings"]["checkpoint"]: g["settings"]["prompt"] for g in training.values()
    }
    signatures, seeds = [], []
    policies = None
    for path in paths:
        cfg = json.loads((path / "panel.json").read_text())
        candidates = cfg.pop("policy_settings")
        if cfg.pop("partition") != part or cfg["revision"] != manifest["revision"]:
            raise ValueError("wrong panel partition or snapshot")
        if (
            cfg["cases"] != bank
            or cfg["rule"] != manifest["scoring"]["rules"]["calibrated"]
        ):
            raise ValueError("resets or scoring rule changed")
        if part == "train" and candidates != expected:
            raise ValueError("training policy set changed")
        if part == "holdout" and set(candidates) & set(expected):
            raise ValueError("training and reserved policies overlap")
        if signatures and candidates != policies:
            raise ValueError("policy settings changed between seeds")
        policies = candidates
        seeds.append(cfg.pop("seed"))
        signatures.append(digest(cfg))
    if len(set(seeds)) != len(paths) or len(set(signatures)) != 1:
        raise ValueError("need distinct seeds with the same simulator")
    return {"panel": signatures[0], "seeds": seeds}, policies, bank


def extract(paths, bank, keys, rule):
    panel = {}
    for ck, c in sorted(keys):
        seeds = []
        for path in paths:
            rows = []
            for e in bank[c]:
                case = dict(e, id=f"{ck}/{c}/{e['position']:02d}.npz")
                iou, y, _, _, budget = score.read_trajectory(path, case, rule, None)
                rows.append(ranking.features(iou, y, rule, budget))
            seeds.append(rows)
        panel[ck, c] = np.array(seeds)
    return panel


def requirements(keys, recipe):
    return set(keys) | (
        {(ck, "easy") for ck, c in keys if c == "nominal"}
        if any(f.startswith("easy_") for f in ranking.RECIPES[recipe])
        else set()
    )


def raw(panel):
    return {key: float(x[..., 0].mean()) for key, x in panel.items()}


def predictions(panel, keys, model):
    rows = {}
    for k in keys:
        rows[k] = {
            "checkpoint": k[0],
            "policy": score.LABELS.get(k[0][:4], k[0]),
            "condition": k[1],
            **dict(
                zip(ranking.FEATURES, panel[k].mean(axis=(0, 1)).tolist(), strict=True)
            ),
            "predicted_sr": float(ranking.predict(panel, k, model)),
            "by_seed": [
                float(
                    ranking.predict(
                        {key: x[i : i + 1] for key, x in panel.items()}, k, model
                    )
                )
                for i in range(len(panel[k]))
            ],
        }
    return rows


def centered(labels, pred):
    """Remove between-condition differences from pooled correlation."""
    x, y = [], []
    for c in sorted({k[1] for k in labels}):
        keys = [k for k in labels if k[1] == c]
        if len(keys) > 1:
            a = np.array([np.mean(labels[k]) for k in keys])
            b = np.array([pred[k] for k in keys])
            x.extend(a - a.mean())
            y.extend(b - b.mean())
    return score.pearson(x, y)


def hardware_support(labels, repeats=5000, seed=139):
    """Resample the 20 named hardware positions, paired across policies."""
    outcomes = np.asarray(list(labels.values()))
    draws = np.random.default_rng(seed).integers(20, size=(repeats, 20))
    return ranking.winner_support(outcomes[:, draws].mean(axis=-1).T)


def quality(labels, pred):
    keys = list(labels)
    truth = np.array([np.mean(labels[k]) for k in keys])
    values = np.array([pred[k] for k in keys])
    diffs = np.array([pred[a] - pred[b] for a, b in ranking.pairs(labels)])
    return {
        "n": len(keys),
        "r": score.pearson(truth, values),
        "condition_centered_r": centered(labels, pred),
        "mae": float(np.mean(abs(truth - values))),
        "pairs": len(diffs),
        "correct": int((diffs > 1e-12).sum()),
        "ties": int((abs(diffs) <= 1e-12).sum()),
    }


def winners(keys, values):
    best = max(values[k] for k in keys)
    return [k for k in keys if abs(values[k] - best) <= 1e-12]


def condition_metrics(labels, pred):
    metrics = quality(labels, pred)
    if len(labels) < 2:
        return metrics
    truth = {k: float(np.mean(v)) for k, v in labels.items()}
    picks = winners(labels, pred)
    return {
        **metrics,
        "hardware_best": [k[0] for k in winners(labels, truth)],
        "picked": [k[0] for k in picks],
        "regret": float(max(truth.values()) - np.mean([truth[k] for k in picks])),
        "mmrv": score.mmrv(list(truth.values()), [pred[k] for k in truth]),
    }


def balanced(panel, labels, rows, model):
    """A separate, equally weighted nominal/easy comparison on common policies."""
    conditions = ("nominal", "easy")
    ids = sorted(
        set.intersection(
            *({ck for ck, cond in labels if cond == c} for c in conditions)
        )
    )
    if len(ids) < 2:
        return None
    # Use the same seed and position draws for both conditions.
    samples = np.mean(
        [ranking.resample(panel, [(ck, c) for ck in ids], model) for c in conditions],
        axis=0,
    )
    support = ranking.winner_support(samples)
    truth = {
        (ck, "balanced"): np.mean([labels[ck, c] for c in conditions], axis=0)
        for ck in ids
    }
    observed = hardware_support(truth)
    metrics = {}
    values = {}
    for field in ("sim_sr", "predicted_sr", "by_seed"):
        scores = {
            (ck, "balanced"): np.mean([rows[ck, c][field] for c in conditions], axis=0)
            for ck in ids
        }
        values[field] = scores
        if field != "by_seed":
            metrics[field] = condition_metrics(truth, scores)
    metrics["cells"] = [
        {
            "checkpoint": ck,
            "policy": rows[ck, "easy"]["policy"],
            "human_sr": float(np.mean(truth[ck, "balanced"])),
            **{
                field: scores[ck, "balanced"].tolist()
                for field, scores in values.items()
            },
            "win_support": float(win),
            "hardware_win_support": float(real),
        }
        for ck, win, real in zip(ids, support, observed, strict=True)
    ]
    return metrics


def report(panel, labels, matched, model):
    rows = predictions(panel, labels, model)
    pred = {k: r["predicted_sr"] for k, r in rows.items()}
    by_condition = {}
    for c in runner.CONDITIONS:
        subset = {k: v for k, v in labels.items() if k[1] == c}
        if not subset:
            continue
        stat = {
            "strict": condition_metrics(subset, raw(panel)),
            "calibrated": condition_metrics(subset, pred),
        }
        same = {k: v for k, v in subset.items() if k in matched}
        if same:
            stat["same_protocol"] = condition_metrics(same, pred)
        if len(subset) >= 2:
            support, intervals = ranking.stability(panel, list(subset), model)
            for k, s, (lo, hi) in zip(subset, support, intervals, strict=True):
                rows[k].update(
                    win_support=float(s), sim_interval=[float(lo), float(hi)]
                )
            for k, s in zip(subset, hardware_support(subset), strict=True):
                rows[k]["hardware_win_support"] = float(s)
            stat["picks_by_seed"] = [
                [
                    k[0]
                    for k in winners(
                        subset, {k: r["by_seed"][i] for k, r in rows.items()}
                    )
                ]
                for i in range(len(next(iter(panel.values()))))
            ]
        by_condition[c] = stat
    for k, v in labels.items():
        rows[k].update(human_sr=float(np.mean(v)), same_protocol=k in matched)
    return {
        "cells": list(rows.values()),
        "balanced_nominal_easy": balanced(panel, labels, rows, model),
        "by_condition": by_condition,
        "strict": quality(labels, raw(panel)),
        "calibrated": quality(labels, pred),
    }


def write(path, obj, immutable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"refusing to change frozen artifact {path}")
        return
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def freeze(paths, training, m, recipe, target):
    settings, _, bank = panel_inputs(paths, "train", training, m)
    labels, matched = human(training)
    rule = m["scoring"]["rules"]["calibrated"]
    required = requirements(
        labels, "robust" if recipe in ("select", "stable") else recipe
    )
    panel = extract(paths, bank, required, rule)
    choices = [
        name for name in ranking.RECIPES if requirements(labels, name) <= panel.keys()
    ]
    cv = {
        name: ranking.cross_validate(panel, labels, name, resampling=recipe == "stable")
        for name in choices
    }
    selected = recipe
    if recipe in ("select", "stable"):
        metric = "resampled_pair_regret" if recipe == "stable" else "pair_regret"
        # Count the cost of misranking, then prefer better rate calibration
        # for methods with the same cost at the 20-trial resolution.
        selected = min(
            cv,
            key=lambda k: (
                round(cv[k][metric], 12),
                cv[k]["leave_policy_out_mae"],
            ),
        )
    model = ranking.fit(panel, labels, selected)
    results = report(panel, labels, matched, model)
    out = {
        "version": 1,
        "fit": recipe,
        "source": source_signature(),
        "settings": settings,
        "model": model,
        "train_runs": [p.name for p in paths],
        "training": results,
        "validation_on_training": cv,
        "training_panel": [
            {"checkpoint": ck, "condition": c, "features": x.tolist()}
            for (ck, c), x in panel.items()
        ],
    }
    for name, stats in cv.items():
        print(
            name,
            stats["correct"],
            "/",
            stats["pairs"],
            "pair regret",
            round(stats["pair_regret"], 4)
            if stats["pair_regret"] is not None
            else None,
            "resampled pair regret",
            round(stats["resampled_pair_regret"], 4)
            if stats["resampled_pair_regret"] is not None
            else None,
            "leave-policy-out MAE",
            round(stats["leave_policy_out_mae"], 3),
        )
    print("frozen model", selected)
    write(target, out, immutable=True)
    return results


def forecast(paths, training, m, frozen, target, selectors):
    """Compare selected simulated policies even with no hardware trials in a condition."""
    if frozen["source"] != source_signature():
        raise ValueError("scoring code changed after freeze")
    part = json.loads((paths[0] / "panel.json").read_text())["partition"]
    if part not in ("train", "holdout"):
        raise ValueError("unsupported candidate panel")
    settings, candidates, bank = panel_inputs(paths, part, training, m)
    if settings != frozen["settings"]:
        raise ValueError("candidate panels differ from frozen panels")
    keys = runner.select([(ck, c) for ck in candidates for c in bank], selectors)
    model = frozen["model"]
    panel = extract(
        paths,
        bank,
        requirements(keys, model["recipe"]),
        m["scoring"]["rules"]["calibrated"],
    )
    rows = predictions(panel, keys, model)
    for c in runner.CONDITIONS:
        group = [k for k in keys if k[1] == c]
        if len(group) < 2:
            continue
        support, intervals = ranking.stability(panel, group, model)
        for k, w, ends in zip(group, support, intervals, strict=True):
            rows[k].update(win_support=float(w), sim_interval=ends.tolist())
    out = {
        "frozen": digest(frozen),
        "runs": [p.name for p in paths],
        "cells": list(rows.values()),
    }
    write(target, out, immutable=True)
    return out


def validate(paths, training, m, reserved, frozen, target):
    """Do not fit anything here. Score candidates before joining human outcomes."""
    if frozen["source"] != source_signature():
        raise ValueError("scoring code changed after freeze")
    settings, candidates, bank = panel_inputs(paths, "holdout", training, m)
    if settings != frozen["settings"]:
        raise ValueError("test panels differ from frozen panels")
    if {d for d, _ in reserved} != set(m["config"]["val"] + m["config"]["test"]):
        raise ValueError("missing reserved dataset")
    contract = {
        g["settings"]["checkpoint"]: g["settings"]["prompt"] for g in reserved.values()
    }
    if candidates != contract:
        raise ValueError("unexpected reserved policy")
    keys = [(g["settings"]["checkpoint"], c) for (_, c), g in reserved.items()]
    model = frozen["model"]
    rule = m["scoring"]["rules"]["calibrated"]
    panel = extract(paths, bank, requirements(keys, model["recipe"]), rule)
    pred = predictions(panel, keys, model)
    write(
        target.with_suffix(".predictions.json"),
        {"frozen": digest(frozen), "predictions": list(pred.values())},
        immutable=True,
    )
    held, match = human(reserved)
    train, match_train = human(training)
    train_panel = {
        (r["checkpoint"], r["condition"]): np.array(r["features"])
        for r in frozen["training_panel"]
    }
    if report(train_panel, train, match_train, model) != frozen["training"]:
        raise ValueError("training reference changed")
    all_labels = {**train, **held}
    all_panels = {**train_panel, **panel}
    combined = report(all_panels, all_labels, match | match_train, model)
    rows = {(r["checkpoint"], r["condition"]): r for r in combined["cells"]}
    pairs = []
    for a, b in ranking.pairs(all_labels):
        if a in held or b in held:
            pairs.append(
                {
                    "condition": a[1],
                    "both_reserved": a in held and b in held,
                    "better": a[0],
                    "worse": b[0],
                    **{
                        k: rows[a][k] - rows[b][k]
                        for k in ("human_sr", "sim_sr", "predicted_sr")
                    },
                }
            )
    result = {
        "frozen": digest(frozen),
        "runs": [p.name for p in paths],
        "held_out": report(panel, held, match, model),
        "comparisons_with_held_out": pairs,
        "combined": combined,
    }
    write(target, result, immutable=True)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=runner.loop.BASE / "outputs/real2sim/pusht"
    )
    parser.add_argument(
        "--camera", type=Path, default=runner.loop.BASE / "datasets/jeju_pusht/camera"
    )
    parser.add_argument(
        "--runs", nargs="+", required=True, help="one complete panel per seed"
    )
    parser.add_argument(
        "--frozen", type=Path, required=True, help="write on fit or read on validation"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--fit",
        choices=["select", "stable", *ranking.RECIPES],
        help="select minimizes pair regret on training, stable does so over paired bootstrap draws",
    )
    mode.add_argument(
        "--validate",
        type=Path,
        help="explicitly open the reserved cohort and save the validation report here",
    )
    mode.add_argument(
        "--predict",
        type=Path,
        help="compare candidates without joining labels and save forecasts here",
    )
    parser.add_argument(
        "--select",
        nargs="+",
        help="for --predict only, checkpoint prefixes and optional /condition",
    )
    args = parser.parse_args()
    if bool(args.select) != bool(args.predict):
        parser.error("--select and --predict must be used together")
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    m = partition(manifest, "train")
    training = groups(m, args.camera)
    paths = [
        args.root / "closed_loop" / revision / "panels" / name for name in args.runs
    ]
    if args.fit:
        output = freeze(paths, training, m, args.fit, args.frozen)
    elif args.predict:
        output = forecast(
            paths,
            training,
            m,
            json.loads(args.frozen.read_text()),
            args.predict,
            args.select,
        )
    else:
        frozen = json.loads(args.frozen.read_text())
        reserved = groups(partition(manifest, "holdout"), args.camera)
        output = validate(paths, training, m, reserved, frozen, args.validate)
    for r in sorted(
        output["cells"], key=lambda r: (r["condition"], -r["predicted_sr"])
    ):
        observed = f"human {r['human_sr']:.2f} " if "human_sr" in r else ""
        print(
            f"{r['condition']:9} {r['policy']:12} {observed}sim {r['sim_sr']:.2f} estimated {r['predicted_sr']:.3f}"
        )


if __name__ == "__main__":
    main()
