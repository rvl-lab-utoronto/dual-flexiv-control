"""Score synchronized T IoU and robot-base EEF Y on each Jeju frame."""

import numpy as np

from . import render


def iou(coverage):
    """The T and its target have the same area A, so union = 2 A - intersection."""
    if not 0 <= coverage <= 1:
        raise ValueError("expected finite target coverage in [0, 1]")
    return float(coverage / (2 - coverage))


def overlaps(poses, goal, valid=None):
    """Return camera-frame IoUs and leave unobserved frames missing."""
    poses = np.asarray(poses)
    if valid is None:
        valid = np.ones(len(poses), dtype=bool)
    result = np.full(len(poses), np.nan)
    c = render.coverages(poses[valid], goal)
    result[valid] = c / (2 - c)
    return result


def hits(overlap, eef_y_m, rule):
    """A placement and a return must occur on the same frame."""
    a, y = np.asarray(overlap), np.asarray(eef_y_m)
    if a.shape != y.shape:
        raise ValueError("IoU and EEF Y must have matching frame indices")
    passed = np.isfinite(a) & (a >= rule["iou_threshold"])
    minimum = rule["min_eef_y_m"]
    return passed if minimum is None else passed & (y >= minimum)


def passed(overlap, eef_y_m, rule):
    return bool(np.any(hits(overlap, eef_y_m, rule)))


def evidence(overlap, eef_y_m, rule):
    """Indices of the first simultaneous success and the best observed return frame."""
    a, y = np.asarray(overlap), np.asarray(eef_y_m)
    passing = np.flatnonzero(hits(a, y, rule))
    valid = np.isfinite(a)
    if rule["min_eef_y_m"] is not None:
        valid &= y >= rule["min_eef_y_m"]
    candidates = np.flatnonzero(valid)
    best = int(candidates[np.argmax(a[candidates])]) if len(candidates) else None
    return {
        "first_success_frame": int(passing[0]) if len(passing) else None,
        "passing_frames": len(passing),
        "observed_return_frames": len(candidates),
        "best_frame": best,
        "best_iou": float(a[best]) if best is not None else None,
        "best_eef_y_m": float(y[best]) if best is not None else None,
    }


def classification(rows, rule):
    """Confusion counts for matched (hardware label, IoU, end effector Y) triples."""
    tp = fp = fn = tn = 0
    for real, overlap, y in rows:
        if (
            real is None
            or not np.all((np.asarray(overlap) >= 0) & (np.asarray(overlap) <= 1))
            or not np.isfinite(y).all()
        ):
            raise ValueError("expected a hardware label, finite IoU and finite EEF Y")
        if passed(overlap, y, rule):
            if real:
                tp += 1
            else:
                fp += 1
        elif real:
            fn += 1
        else:
            tn += 1
    n = tp + fp + fn + tn
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "real_sr": (tp + fn) / n if n else None,
        "predicted_sr": (tp + fp) / n if n else None,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2
        if recall is not None and specificity is not None
        else None,
    }


def select(train, val, baseline):
    """Maximize training balanced accuracy. Reserve validation for checking the fit."""
    reference = {"iou_threshold": iou(baseline), "min_eef_y_m": None}
    if classification(train, reference)["balanced_accuracy"] is None:
        raise ValueError("need both success and failure labels on training trials")
    positives = np.array([bool(label) for label, _, _ in train])

    def best(ious, boundaries):
        # For each Y cutoff, keep the highest IoU observed on a qualifying
        # frame. A long episode still has exactly one vote in each grid cell.
        bounds = np.asarray(boundaries)
        maxima = np.full((len(train), len(bounds)), -1.0)
        for i, (_, a, y) in enumerate(train):
            buckets = np.searchsorted(bounds, np.atleast_1d(y), side="right") - 1
            keep = buckets >= 0
            np.maximum.at(maxima[i], buckets[keep], np.atleast_1d(a)[keep])
        maxima = np.maximum.accumulate(maxima[:, ::-1], axis=1)[:, ::-1]
        predictions = maxima[:, None, :] >= np.asarray(ious)[None, :, None]
        tp = predictions[positives].sum(axis=0)
        fp = predictions[~positives].sum(axis=0)
        # Proportional to balanced accuracy minus 1/2. Exact integer ties.
        scores = tp * (~positives).sum() - fp * positives.sum()
        i, j = np.argwhere(scores == scores.max())[-1]
        return {"iou_threshold": float(ious[i]), "min_eef_y_m": float(boundaries[j])}

    # Compare against an IoU-only rule on the same sequences.
    previous = best([iou(k / 100) for k in range(1, 101)], [-np.inf])
    previous["min_eef_y_m"] = None
    rules = {
        "reference": reference,
        "placement_only": previous,
        "calibrated": best(np.arange(1, 101) / 100, np.arange(1, 41) / 100),
    }
    return {
        "rules": rules,
        "selection": "train_balanced_accuracy",
        "timing": "any_same_frame",
        "metrics": {
            split: {name: classification(rows, rule) for name, rule in rules.items()}
            for split, rows in (("train", train), ("val", val))
        },
    }


def calibrate(root, manifest):
    rows = {"train": [], "val": []}
    for e in manifest["episodes"]:
        if e["split"] not in rows or e["success"] is None:
            continue
        with np.load(root / "observations" / e["file"]) as z:
            a = overlaps(z["pose"], e["goal"], z["confidence"] >= 0.72)
            valid = np.isfinite(a)
            if valid.any():
                rows[e["split"]].append((e["success"], a[valid], z["eef_y_m"][valid]))
    return select(rows["train"], rows["val"], manifest["config"]["coverage_threshold"])
