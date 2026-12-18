"""Evaluate the contact refit and estimate human rates with family-held-out calibration."""

from collections import defaultdict

import numpy as np
from pusht_family_replay import (
    BASE,
    FAMILIES,
    LEVELS,
    OUT,
    RUN,
    SEEDS,
    read,
    rows,
    write_csv,
)
from scipy.optimize import minimize
from scipy.special import expit


def calibrate(x, y):
    # A binomial model for 20 trials per cell. Constrain progress and successful
    # return to be favorable signals, with the original Gaussian prior on slopes.
    x = np.column_stack((np.ones(len(y)), x))

    def loss(w):
        penalty = w.copy()
        penalty[0] = 0.0
        z = x @ w
        return (
            20 * np.sum(np.logaddexp(0, z) - y * z) + penalty @ penalty / 8,
            20 * x.T @ (expit(z) - y) + penalty / 4,
        )

    fit = minimize(
        loss,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] + [(0, None)] * (x.shape[1] - 1),
    )
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def fit_models(groups):
    rates = {
        (r["checkpoint"], r["condition"]): float(r["hardware_sr"])
        for r in rows(BASE / "ranking/rates.csv")
    }
    models = {}
    records = []
    for held in (*FAMILIES, "Curriculum"):
        X, Y, old = [], [], []
        for (kind, policy, c, model), a in groups.items():
            if kind != "calibration" or held != model:
                continue
            assert len(a) == 40 and all(t["family"] != held for t in a)
            X.append([np.mean([float(t[k]) for t in a]) for k in ("progress", "auc")])
            old.append([np.mean([float(t["old_progress"]) for t in a])])
            Y.append(rates[policy, c])
            records.append(
                {
                    "excluded": held,
                    "training_family": a[0]["family"],
                    "checkpoint": policy,
                    "condition": c,
                }
            )
        models[held] = (
            calibrate(np.array(X), np.array(Y)),
            calibrate(np.array(old), np.array(Y)),
        )
    write_csv(OUT / "training.csv", records)
    write_csv(
        OUT / "calibration.csv",
        [
            {
                "held_out": k,
                "intercept": w[0],
                "progress": w[1],
                "return_auc": w[2],
                "old_intercept": b[0],
                "old_progress": b[1],
            }
            for k, (w, b) in models.items()
        ],
    )
    return models


def corr(x, y):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize(groups, models):
    report = read(RUN / "summary.json")
    hardware = {
        (k, c): v[i] / 20
        for k, v in report["figure"]["hits"].items()
        for i, c in enumerate(LEVELS)
    }
    results = []
    for (kind, name, c, model), a in groups.items():
        if kind == "calibration":
            continue
        seeds = SEEDS if kind == "original" else (14488,)
        if len(a) != 20 * len(seeds) or {
            (int(t["seed"]), int(t["position"])) for t in a
        } != {(s, i) for s in seeds for i in range(20)}:
            raise ValueError("incomplete or duplicated panel")
        avg = {
            k: np.mean([float(t[k]) for t in a])
            for k in (
                "auc",
                "strict",
                "progress",
                "placement",
                "old_auc",
                "old_strict",
                "old_progress",
                "censored",
            )
        }
        r = dict(
            policy=name,
            level=LEVELS[c],
            renderer=kind,
            excluded=model,
            n=len(a),
            hardware=hardware.get((name, c)),
            **avg,
        )
        if model != "shared":
            new, old = models[model]
            r.update(
                estimated_sr=expit(new @ [1.0, r["progress"], r["auc"]]),
                old_estimated_sr=expit(old @ [1.0, r["old_progress"]]),
            )
        else:
            r.update(estimated_sr=None, old_estimated_sr=None)
        results.append(r)
    return results


def comparisons(summary):
    out = []
    for kind in ("original", "mesh"):
        for shared in (False, True):
            for level in LEVELS.values():
                data = [
                    r
                    for r in summary
                    if r["renderer"] == kind
                    and r["level"] == level
                    and r["policy"] in FAMILIES
                    and r["excluded"] == ("shared" if shared else r["policy"])
                ]
                assert len(data) == 4 and len({r["policy"] for r in data}) == 4
                y = np.array([r["hardware"] for r in data])
                line = {
                    "renderer": kind,
                    "holdout": "all four" if shared else "one family",
                    "level": level,
                }
                for k in (
                    "old_auc",
                    "auc",
                    "old_strict",
                    "strict",
                    "old_estimated_sr",
                    "estimated_sr",
                ):
                    if shared and "estimated" in k:
                        line[k] = line[k + "_mae"] = None
                    else:
                        x = np.array([r[k] for r in data])
                        line[k] = corr(x, y)
                        line[k + "_mae"] = np.mean(abs(x - y))
                out.append(line)
    write_csv(OUT / "correlations.csv", out)
    for r in out:
        if r["renderer"] == "original":
            print(
                r["holdout"],
                r["level"],
                {
                    k: round(v, 3) if v is not None else None
                    for k, v in list(r.items())[3:]
                },
            )


def rankings(summary):
    records = []
    for kind in ("original", "mesh"):
        for model in ("Curriculum", "shared"):
            for level in ("All", *LEVELS.values()):
                subset = [
                    r
                    for r in summary
                    if r["renderer"] == kind
                    and r["excluded"] == model
                    and level in ("All", r["level"])
                ]
                cells = defaultdict(list)
                for r in subset:
                    cells[r["policy"]].append(r)
                assert len(cells) == 13
                agg = []
                for policy, a in cells.items():
                    assert len(a) == (4 if level == "All" else 1)
                    avg = {
                        k: np.mean([r[k] for r in a]) if a[0][k] is not None else None
                        for k in (
                            "old_auc",
                            "auc",
                            "strict",
                            "estimated_sr",
                            "censored",
                        )
                    }
                    agg.append(
                        dict(
                            renderer=kind,
                            model=model,
                            level=level,
                            policy=policy,
                            **avg,
                        )
                    )
                for i, r in enumerate(sorted(agg, key=lambda r: -r["auc"])):
                    r["rank"] = 1 + sum(q["auc"] > r["auc"] for q in agg)
                    records.append(r)
                    if kind == "original" and model == "Curriculum" and level == "All":
                        print(
                            r["policy"],
                            *(
                                round(r[k], 4)
                                for k in (
                                    "old_auc",
                                    "auc",
                                    "strict",
                                    "estimated_sr",
                                    "censored",
                                )
                            ),
                        )
    write_csv(OUT / "rankings.csv", records)


if __name__ == "__main__":
    groups = defaultdict(list)
    for r in rows(OUT / "trials.csv"):
        groups[r["kind"], r["policy"], r["condition"], r["model"]].append(r)
    summary = summarize(groups, fit_models(groups))
    write_csv(OUT / "cells.csv", summary)
    comparisons(summary)
    rankings(summary)
