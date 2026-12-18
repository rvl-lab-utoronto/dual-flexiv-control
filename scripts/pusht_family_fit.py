"""Refit Push T contact dynamics from additional Jeju trials, excluding whole families.

The historical archives supply observations and a coordinate system. Neither trial
success nor policy rank enters registration or the mechanical objective.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize

from dual_flexiv_control.real2sim.pusht import identify, physics

ROOT = Path("outputs/real2sim/pusht")
BASE = ROOT / "closed_loop/1fcac7ed9149d815"
OUT = BASE / "family-20261217"
FAMILIES = ("π₀.₅", "RoboEngine", "RoViAug", "Ours")
HORIZON = 30


def family(dataset):
    name = dataset.lower()
    if "perclip" in name or "curriculum" in name:
        return "Curriculum"
    for match, group in [
        ("roboengine", "RoboEngine"),
        ("viaug", "RoViAug"),
        ("ours-", "Ours"),
        ("new122", "Ours"),
        ("uniform-", "Uniform"),
        ("cosmos", "Cosmos"),
        ("pi05-droid", "π₀.₅"),
        ("-all276-", "π₀.₅"),
        ("-all327-from-droid", "π₀.₅"),
        ("-pruned156", "π₀.₅"),
        ("-nominal170", "π₀.₅"),
    ]:
        if match in name:
            return group
    raise ValueError(f"Unassigned policy family: {name}")


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def snapshot(rev):
    return read(ROOT / "snapshots" / rev / "manifest.json")


def additional():
    master = snapshot("ac725a9a5eaed568")
    previous = snapshot(BASE.name)
    used = {e["id"] for e in previous["episodes"]}
    extra = []
    for e in master["episodes"]:
        if (
            e["id"] in used
            or e["at"][:7] not in ("2026-11", "2026-12")
            or e["success"] is None
            or "gr00t" in e["id"].lower()
        ):
            continue
        group = family(e["id"])
        if group == "Curriculum":
            continue
        with np.load(ROOT / "observations" / e["file"]) as data:
            z = {k: data[k] for k in ("tip", "confidence", "pose")}
        extra.append(
            (group, identify.era(e, master["config"]), e, z, identify.moving(z))
        )
    assert len(extra) == len({e["id"] for _, _, e, _, _ in extra}) == 235
    return extra


def training_windows(extra, excluded):
    # Registration uses moving edges in the training portion only. Live camera
    # and static camera timestamps have different offsets.
    samples = defaultdict(list)
    for group, date, e, _, batch in extra:
        if group not in excluded:
            samples[date, e["source"]].append(batch)
    registration = {}
    for key, batches in samples.items():
        points = np.concatenate(batches)
        if len(points) >= 100:
            registration[key] = identify.register(points)
    by_trial, blocks = [], []
    for group, date, e, z, _ in extra:
        if group in excluded:
            continue
        key = date, e["source"]
        reg = registration.get(key)
        n = 0
        if reg is not None:
            tip = identify.align(z["tip"], reg["correction"])
            idx = identify.windows(z, tip, {"horizon": HORIZON, "stride": 15})
            n = len(idx)
            if n:
                blocks.append(
                    (
                        z["pose"][idx],
                        tip[idx[:, None] + np.arange(HORIZON + 1)],
                        z["pose"][idx + HORIZON],
                    )
                )
        by_trial.append(
            {
                "episode": e["id"],
                "family": group,
                "rig": date,
                "source": e["source"],
                "windows": n,
            }
        )
    pairs = tuple(np.concatenate(a) for a in zip(*blocks, strict=True))
    return pairs, by_trial, {"/".join(k): v for k, v in registration.items()}


@njit(cache=True, nogil=True)
def endpoints(starts, tips, params):
    result = np.empty_like(starts)
    for j in range(len(starts)):
        result[j] = physics._rollout(starts[j], tips[j], params)[-1]
    return result


def fit(pairs):
    # Robust RMS surface displacement. Use the same unit system as the original
    # optimizer, with a bounded sample for an affordable refit in every fold.
    idx = np.random.default_rng(777).permutation(len(pairs[0]))[:3000]
    x, tip, y = [a[idx] for a in pairs]
    scale = np.array([0.01, 1.0, 0.1, 0.01])

    def loss(w):
        d = physics.errors(endpoints(x, tip, w * scale), y)[2]
        return np.mean(np.minimum(d, 0.10))

    results = [
        minimize(
            loss,
            start,
            method="Powell",
            bounds=[(0.5, 2), (0, 1.2), (0.3, 1.3), (-2, 2)],
            options={"xtol": 0.003, "ftol": 0.0005, "maxiter": 8},
        )
        for start in ([1.0, 0.25, 0.7, 0.0], [1.5, 0.6, 0.45, -0.5])
    ]
    return (min(results, key=lambda r: r.fun).x * scale).tolist()


def benchmark(m, group, params):
    """Compare old/new 2-second predictions on the same held-out camera windows."""
    result = []
    for e in m["episodes"]:
        if family(e["id"]) != group:
            continue
        data = identify.load(ROOT, e)
        key = identify.era(e, m["config"]) + "_" + e["source"]
        tip = identify.align(data["tip"], m["model"]["registration"][key]["correction"])
        ix = identify.windows(data, tip, m["config"])
        if not len(ix):
            continue
        x = data["pose"][ix]
        p = tip[ix[:, None] + np.arange(HORIZON + 1)]
        y = data["pose"][ix + HORIZON]
        row = {"episode": e["id"], "family": group, "windows": len(ix)}
        for name, values in [("archived", m["model"]["parameters"]), ("refit", params)]:
            error = physics.errors(endpoints(x, p, np.array(values)), y)[2]
            row[name + "_mm"] = np.mean(error) * 1000
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    extra = additional()
    m = snapshot(BASE.name)
    results = []
    for i, held in enumerate((*FAMILIES, "Curriculum", "shared")):
        # A shared model for the four-method comparison excludes all four
        # families at once. The subsequent curriculum sweep is never fitted.
        excluded = FAMILIES if held == "shared" else (held,)
        pairs, trials, registration = training_windows(extra, excluded)
        assert not set(excluded).intersection(r["family"] for r in trials)
        params = fit(pairs)
        config = {
            "excluded": excluded,
            "parameters": params,
            "registration": registration,
            "trials": sum(t["windows"] > 0 for t in trials),
            "windows": len(pairs[0]),
        }
        print(held, config["trials"], config["windows"], params, flush=True)
        (args.out / f"model{i}.json").write_text(json.dumps(config, indent=2))
        write_csv(args.out / f"fit{i}.csv", trials)
        if held in FAMILIES:
            results.extend(benchmark(m, held, params))
    write_csv(args.out / "dynamics.csv", results)
    for k in ("archived_mm", "refit_mm"):
        print(
            k,
            np.average(
                [r[k] for r in results], weights=[r["windows"] for r in results]
            ),
        )


if __name__ == "__main__":
    main()
