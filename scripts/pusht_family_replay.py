"""Replay overlapping two-second physical branches from archived closed-loop states.

Actions/EEF are frozen. A branch never conditions on the future policy state or
hardware labels. After warm-up use only its second second for scoring. This
bounds open-loop drift while retaining a contact history across scoring blocks.
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numba import njit
from pusht_family_fit import BASE, FAMILIES, HORIZON, OUT, family, read, write_csv

from dual_flexiv_control.real2sim.pusht import physics, success

RUN = BASE / "candidates/perclip-20261212"
LEVELS = {"nominal": "Nominal", "easy": "Easy", "medium": "Hard", "hard": "Extra hard"}
SEEDS = (571, 9901, 79475, 14488, 32622)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@njit(cache=True)
def branch(pose, tip, params):
    out = pose.copy()
    step = HORIZON // 2
    for start in range(0, len(pose) - 1, step):
        anchor = max(0, start - step)
        end = min(len(pose), start + step + 1)
        x = physics._rollout(pose[anchor], tip[anchor:end], params)
        out[start + 1 : end] = x[start + 1 - anchor :]
    return out


def metrics(iou, y, budget):
    if len(iou) != len(y) or len(y) > budget + 1 or not np.isfinite(iou + y).all():
        raise ValueError("invalid rollout")
    returned = np.where(y >= 0.17, iou, 0.0)
    hit = np.flatnonzero(returned >= 0.59)
    end = hit[0] + 1 if len(hit) else len(y)
    peaks = np.maximum.accumulate(iou[:end])
    area = (peaks.sum() + (budget + 1 - end) * peaks[-1]) / (budget + 1)
    return {
        "auc": returned[:end].max(),
        "strict": int(bool(len(hit))),
        "progress": area,
        "placement": int(peaks[-1] >= 0.59),
        "ticks": end - 1,
    }


def score(job):
    folder, policy, fam, condition, seed, kind, params = job
    result = []
    for pos in range(20):
        path = folder / condition / f"{pos:02d}.npz"
        with np.load(path) as z:
            pose, tip, iou, y, goal = (
                z[k] for k in ("pose", "tip", "ious", "eef", "goal")
            )
            budget = int(z["budget"])
        old = metrics(iou, y, budget)
        if old["ticks"] != len(y) - 1 or (not old["strict"] and len(y) != budget + 1):
            raise ValueError(f"unexpected horizon {path}")
        info = {
            "policy": policy,
            "family": fam,
            "condition": condition,
            "seed": seed,
            "position": pos,
            "kind": kind,
        }
        for model, p in params.items():
            new = branch(pose, tip, np.asarray(p))
            diff = np.any(np.abs(new - pose) > 1e-10, axis=1)
            revised = iou.copy()
            if np.any(diff):
                revised[diff] = success.overlaps(new[diff], goal)
            values = metrics(revised, y, budget)
            result.append(
                dict(
                    **info,
                    model=model,
                    **values,
                    **{"old_" + k: v for k, v in old.items()},
                    censored=int(
                        old["strict"] and not values["strict"] and len(y) < budget + 1
                    ),
                )
            )
    return result


def models():
    params = {}
    for i, name in enumerate((*FAMILIES, "Curriculum", "shared")):
        m = read(OUT / f"model{i}.json")
        assert tuple(m["excluded"]) == (FAMILIES if name == "shared" else (name,))
        assert not {r["family"] for r in rows(OUT / f"fit{i}.csv")} & set(m["excluded"])
        params[name] = m["parameters"]
    return params


def archived_panels():
    report = read(RUN / "summary.json")
    for key, src in report["sources"].items():
        candidate = key not in FAMILIES
        name = "Curriculum " + key[:2] if candidate else key
        fam = "Curriculum" if candidate else key
        choices = (
            ("Curriculum", "shared") if candidate else (fam, "Curriculum", "shared")
        )
        for cond, paths in src.items():
            ck = Path(paths[0]).name
            for i, seed in enumerate(SEEDS):
                folder = (
                    BASE / paths[i]
                    if i < 2
                    else RUN / "replicates/rollouts" / str(seed) / ck
                )
                yield folder, name, fam, cond, seed, "original", choices
            yield (
                BASE / "mesh/rollouts/iou09/14488" / ck,
                name,
                fam,
                cond,
                14488,
                "mesh",
                choices,
            )


def jobs():
    params = models()
    for *key, choices in archived_panels():
        yield (*key, {k: params[k] for k in choices})
    # Recompute every calibration input with that fold's physics. No held-out
    # deployment can influence the inputs to the other families' regressions.
    seen = {
        r["checkpoint"]: family(r["dataset"]) for r in rows(BASE / "jeju-v4/trials.csv")
    }
    for r in rows(BASE / "ranking/rates.csv"):
        ck, cond = r["checkpoint"], r["condition"]
        tag = "train" if r["partition"] == "train" else "frozen"
        selected = {k: v for k, v in params.items() if k not in (seen[ck], "shared")}
        for seed in SEEDS[:2]:
            yield (
                BASE / f"panels/{tag}-{seed}" / ck,
                ck,
                seen[ck],
                cond,
                seed,
                "calibration",
                selected,
            )


if __name__ == "__main__":
    tasks = list(jobs())
    score(tasks[0])
    data = []
    with ProcessPoolExecutor(max_workers=8) as pool:
        for num, batch in enumerate(pool.map(score, tasks)):
            data.extend(batch)
            if num % 50 == 0:
                print(num, len(tasks), flush=True)
    write_csv(OUT / "trials.csv", data)
