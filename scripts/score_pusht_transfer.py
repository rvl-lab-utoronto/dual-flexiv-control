"""Post-placement transfer using the empirical distribution of real return delays.

No donor policy weights, action swapping or generated robot frames. Retain the
simulator until first placement plus two seconds, then estimate the *distribution*
of the remaining best simultaneous return IoU using extra hardware trajectories.
"""

from collections import defaultdict

import numpy as np
from pusht_family_replay import (
    FAMILIES,
    LEVELS,
    OUT,
    RUN,
    SEEDS,
    archived_panels,
    read,
    rows,
    write_csv,
)
from score_pusht_families import corr

from dual_flexiv_control.real2sim.pusht.transfer import Transfer, landmark


def bank():
    result = []
    for row in rows(OUT / "camera.csv"):
        with np.load(OUT / "camera" / row["file"]) as z:
            iou, y = z["iou"], z["y"]
        x, idx, _ = landmark(iou, y)
        if x is None or idx + 1 >= len(y):
            continue
        tail = np.where((y >= 0.17) & np.isfinite(iou), iou, 0.0)[idx + 1 :]
        # Right-pad with the last observed maximum. A missing or unobserved
        # return is never treated as a successful return.
        hit = np.flatnonzero(tail >= 0.59)
        if len(hit):
            tail = tail[: hit[0] + 1]
        peaks = np.maximum.accumulate(tail)
        result.append((row, x, peaks))
    return result


def predictions():
    donors = bank()
    estimates = {
        key: Transfer(donors, (key,) if key != "shared" else FAMILIES)
        for key in (*FAMILIES, "Curriculum", "shared")
    }
    for name, model in estimates.items():
        model.save(OUT / f"transfer-{name}.npz")
    write_csv(
        OUT / "donors.csv",
        [{"excluded": k, "episode": e} for k, d in estimates.items() for e in d.ids],
    )
    print("Donor counts", {k: len(v.ids) for k, v in estimates.items()})
    result = []
    for folder, policy, _, c, seed, kind, choices in archived_panels():
        for p in range(20):
            with np.load(folder / c / f"{p:02d}.npz") as data:
                iou, y = data["ious"], data["eef"]
                assert int(data["budget"]) == 1500
            for model in choices:
                auc, prob = estimates[model].estimate(iou, y)
                result.append(
                    {
                        "renderer": kind,
                        "policy": policy,
                        "condition": c,
                        "seed": seed,
                        "position": p,
                        "excluded": model,
                        "expected_return_iou": auc,
                        "estimated_sr": prob,
                    }
                )
    write_csv(OUT / "transfer_trials.csv", result)
    return result


def aggregate(data):
    grouped = defaultdict(list)
    for row in data:
        grouped[
            row["renderer"], row["policy"], row["condition"], row["excluded"]
        ].append(row)
    truth = read(RUN / "summary.json")["figure"]["hits"]
    cells = []
    for (kind, policy, c, excluded), a in grouped.items():
        seeds = SEEDS if kind == "original" else (14488,)
        assert len(a) == 20 * len(seeds) and len(
            {(t["seed"], t["position"]) for t in a}
        ) == len(a)
        human = truth[policy][list(LEVELS).index(c)] / 20 if policy in truth else None
        avg = {
            k: np.mean([r[k] for r in a])
            for k in ("expected_return_iou", "estimated_sr")
        }
        cells.append(
            dict(
                renderer=kind,
                policy=policy,
                level=LEVELS[c],
                excluded=excluded,
                n=len(a),
                hardware=human,
                **avg,
            )
        )
    write_csv(OUT / "transfer_cells.csv", cells)
    tests = []
    ranking = []
    for kind in ("original", "mesh"):
        for level in LEVELS.values():
            for split in ("family", "shared"):
                sub = [
                    t
                    for t in cells
                    if t["renderer"] == kind
                    and t["level"] == level
                    and t["policy"] in FAMILIES
                    and t["excluded"]
                    == (t["policy"] if split == "family" else "shared")
                ]
                assert len(sub) == 4
                actual = np.array([r["hardware"] for r in sub])
                result = {"renderer": kind, "holdout": split, "level": level}
                for k in ("estimated_sr", "expected_return_iou"):
                    x = np.array([r[k] for r in sub])
                    result[k + "_r"] = corr(x, actual)
                    if k == "estimated_sr":
                        result["mae"] = np.mean(abs(x - actual))
                tests.append(result)
                print(*result.values())
        for split in ("Curriculum", "shared"):
            for level in ("All", *LEVELS.values()):
                sub = [
                    t
                    for t in cells
                    if t["renderer"] == kind
                    and t["excluded"] == split
                    and level in ("All", t["level"])
                ]
                scores = []
                for policy in sorted({r["policy"] for r in sub}):
                    group = [r for r in sub if r["policy"] == policy]
                    assert len(group) == (4 if level == "All" else 1)
                    avg = {
                        k: np.mean([r[k] for r in group])
                        for k in ("expected_return_iou", "estimated_sr")
                    }
                    scores.append(
                        dict(
                            renderer=kind,
                            excluded=split,
                            level=level,
                            policy=policy,
                            **avg,
                        )
                    )
                for r in sorted(scores, key=lambda t: -t["estimated_sr"]):
                    r["sr_rank"] = 1 + sum(
                        t["estimated_sr"] > r["estimated_sr"] for t in scores
                    )
                    r["auc_rank"] = 1 + sum(
                        t["expected_return_iou"] > r["expected_return_iou"]
                        for t in scores
                    )
                    ranking.append(r)
                    if split == "Curriculum" and kind == "original" and level == "All":
                        print(*r.values())
    write_csv(OUT / "transfer_correlations.csv", tests)
    write_csv(OUT / "transfer_ranking.csv", ranking)


if __name__ == "__main__":
    aggregate(predictions())
