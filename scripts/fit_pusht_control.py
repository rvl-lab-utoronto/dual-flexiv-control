"""Fit Jeju's command-to-observation response and RTC timing on training logs only.

At hardware tick t the controller samples q[t] before issuing target u[t].
The closed-loop simulator has already applied u[t] when it requests q[t+1].
No command or measurement from t+1 may enter the predictor as an input.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
from dual_flexiv_control.real2sim.pusht.closed_loop import controller, data

TAPS = 18
FOLDS = 5
HORIZON = 16


def timing_key(case):
    if case["at"][:10] < "2026-11-18":
        return "early"
    if case["at"][:10] == "2026-11-19" and case["condition"] == "default":
        return "nov19_nominal"
    return "standard"


def request_pairs(inference, step):
    """Recover consecutive request intervals and incoming chunk offsets.

    Installed row k of a 16-action response at time t implies a request at
    t-k. A (13,3) interval leaves three prior actions to execute *after*
    the next request. Delay and prefix length can differ, e.g. (12,3).
    """
    inference = np.asarray(inference)
    step = np.asarray(step)
    if (
        step.ndim != 1
        or step.shape != inference.shape
        or not len(step)
        or step[0] != 0
        or not np.all(np.isfinite(inference))
        or not np.all((step >= 0) & (step < HORIZON) & (step == np.floor(step)))
        or np.any(np.diff(inference) < 0)
        or np.any(np.diff(step)[np.diff(inference) == 0] != 1)
    ):
        raise ValueError("invalid RTC log")
    installed = np.r_[0, np.flatnonzero(np.diff(inference)) + 1]
    offsets = step[installed].astype(int)
    stride = np.diff(installed - offsets)
    if np.any((stride <= 0) | (stride >= HORIZON) | (stride + offsets[1:] > HORIZON)):
        raise ValueError("invalid RTC overlap")
    return list(zip(stride.tolist(), offsets[1:].tolist(), strict=True))


def distribution(pairs):
    counts = Counter(pairs)
    return [
        [s, h, n]
        for (s, h), n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def schedule(sequences):
    """Count transitions within each episode, never across a reset."""
    first = distribution(seq[0] for seq in sequences if seq)
    following = defaultdict(list)
    for seq in sequences:
        for (s, h), pair in pairwise(seq):
            following[f"{s},{h}"].append(pair)
    steady = distribution(pair for seq in sequences for pair in seq[1:])
    if not first or not steady:
        raise ValueError("insufficient RTC requests")
    return {
        "initial_stride": first[0][0],
        "initial_handover": first[0][1],
        "stride": steady[0][0],
        "handover": steady[0][1],
        "first": first,
        "steady": steady,
        "conditional": {
            k: distribution(pairs) for k, pairs in sorted(following.items())
        },
    }


def design(q, command):
    """Return command differences, same-tick residual and next-tick residual."""
    if q.shape != command.shape or q.ndim != 2 or q.shape[1] != 7 or len(q) <= TAPS + 1:
        raise ValueError("invalid arm history")
    if not np.isfinite(q).all() or not np.isfinite(command).all():
        raise ValueError("nonfinite arm state")
    delta = np.diff(command, axis=0)
    # First row contains u[1]-u[0] ... u[18]-u[17], paired to q[19]-u[18].
    windows = np.lib.stride_tricks.sliding_window_view(delta, TAPS, axis=0)[:-1]
    targets = command[TAPS:-1]
    return windows, q[TAPS:-1] - targets, q[TAPS + 1 :] - targets


def fit_servo(samples):
    """One finite impulse response per joint, with independent reset histories."""
    commands, same_tick, next_tick = map(np.concatenate, zip(*samples, strict=True))

    def estimate(y):
        return np.array(
            [np.linalg.lstsq(commands[:, j], y[:, j], rcond=None)[0] for j in range(7)]
        )

    return estimate(same_tick), estimate(next_tick)


def cross_validate(samples):
    """Keep each reset position in a single fold across all training policies."""
    errors = defaultdict(list)
    for fold in range(FOLDS):
        fit = [obs for pos, obs in samples if pos % FOLDS != fold]
        check = [obs for pos, obs in samples if pos % FOLDS == fold]
        if not check or not fit:
            raise ValueError("incomplete training folds")
        same, after = fit_servo(fit)
        for commands, _, actual in check:
            for name, w in (("same_tick", same), ("next_tick", after)):
                pred = np.einsum("ijk,jk->ij", commands, w)
                errors[name].append(actual - pred)
    return {
        name: {
            "frames": sum(map(len, values)),
            "rmse_rad": float(np.sqrt(np.mean(np.concatenate(values) ** 2))),
        }
        for name, values in errors.items()
    }


def training_plan(manifest, camera):
    selected = [e for e in manifest["episodes"] if e["split"] == "train"]
    if not selected or len({e["id"] for e in selected}) != len(selected):
        raise ValueError("missing or duplicate training episodes")
    if {e["id"].split("/")[0] for e in selected} & {
        e["id"].split("/")[0] for e in manifest["episodes"] if e["split"] != "train"
    }:
        raise ValueError("policy appears in both training and held-out data")
    return data.groups({"episodes": selected}, camera)


def files(directory):
    # Camera exports can reindex files independently of the episode ID.
    columns = ["episode_index", "data/chunk_index", "data/file_index"]
    rows = pq.read_table(
        sorted((directory / "meta/episodes").glob("*/*.parquet")), columns=columns
    ).to_pylist()
    return {
        r["episode_index"]: directory
        / "data"
        / f"chunk-{r['data/chunk_index']:03}"
        / f"file-{r['data/file_index']:03}.parquet"
        for r in rows
    }


def load_training(case, path, root):
    if case["split"] != "train":
        raise ValueError("unexpected held-out case")
    index = int(Path(case["id"]).stem[2:])
    table = pq.read_table(
        path,
        columns=[
            "episode_index",
            "observation.state",
            "eval.controller_action.left",
            "eval.inference_index",
            "eval.chunk_step",
            "action",
        ],
    )
    if set(table["episode_index"].to_pylist()) != {index}:
        raise ValueError(f"wrong RTC episode {path}")
    with np.load(root / "observations" / case["file"]) as z:
        q, command = z["q"], z["target"]
    for k, x in (("observation.state", q), ("eval.controller_action.left", command)):
        logged = np.asarray(table[k].to_pylist())
        if logged.shape != x.shape or not np.allclose(logged, x):
            raise ValueError(f"misaligned {k} for {case['id']}")
    pairs = request_pairs(
        table["eval.inference_index"].to_numpy(), table["eval.chunk_step"].to_numpy()
    )
    first_velocity = np.array(table["action"][0].as_py(), dtype=float)[None, :7].copy()
    anchor_errors = {}
    if timing_key(case) != "early":
        home = np.asarray(
            case["home"] if case.get("home") is not None else controller.HOME
        )
        for key, anchor in (("measured", q[0]), ("configured", home)):
            target = controller.integrate(anchor, first_velocity, True, home)[0]
            anchor_errors[key] = np.linalg.norm(target - command[0])
    return design(q, command), pairs, anchor_errors


def calibrate(manifest, root, camera):
    plan = training_plan(manifest, camera)
    fit = defaultdict(list)
    timing = defaultdict(list)
    anchors = defaultdict(list)
    ids = []
    for (dataset, _), group in plan.items():
        paths = files(camera / dataset)
        for case in group["cases"]:
            index = int(Path(case["id"]).stem[2:])
            obs, pairs, errors = load_training(case, paths[index], root)
            key = timing_key(case)
            fit["early_servo" if key == "early" else "servo"].append(
                (case["position"], obs)
            )
            timing[key].append(pairs)
            for name, value in errors.items():
                anchors[name].append(value)
            ids.append(case["id"])
    result = {
        "revision": manifest["revision"],
        "training_episodes": sorted(ids),
        "timing": {k: schedule(seqs) for k, seqs in sorted(timing.items())},
        "validation": {
            "folds_by_position": FOLDS,
            "posture_initial_command_median_l2_rad": {
                k: float(np.median(v)) for k, v in anchors.items()
            },
        },
    }
    for k in ("servo", "early_servo"):
        result["validation"][k] = cross_validate(fit[k])
        _, w = fit_servo([obs for _, obs in fit[k]])
        result[k] = w.tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "outputs/real2sim/pusht")
    parser.add_argument(
        "--camera", type=Path, default=BASE / "datasets/jeju_pusht/camera"
    )
    args = parser.parse_args()
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    if manifest["revision"] != revision:
        raise ValueError("unexpected snapshot revision")
    result = calibrate(manifest, args.root, args.camera)
    dest = args.root / "closed_loop" / revision / "control_fit.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".partial.json")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
    print(dest)
    print(json.dumps(result["validation"], indent=2))


if __name__ == "__main__":
    main()
