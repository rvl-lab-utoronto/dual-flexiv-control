"""Policy-disjoint tuning and final evaluation of complete Jeju cells."""

from collections import defaultdict


def partition(manifest, part):
    """Combine the old validation and test sets into a single reserved set.

    Enforce the snapshot's policy membership before opening any recordings.
    The old generic benchmark chose a contact model on validation. Use its
    training-only parameter estimate directly, regardless of that choice.
    """
    if part not in ("train", "holdout", "all"):
        raise ValueError(f"unknown partition {part}")
    cfg = manifest["config"]
    val, test = set(cfg["val"]), set(cfg["test"])
    if val & test:
        raise ValueError("overlapping validation and test policies")
    cells = defaultdict(list)
    episodes = []
    seen = set()
    for case in manifest["episodes"]:
        dataset = case["id"].split("/")[0]
        expected = "val" if dataset in val else "test" if dataset in test else "train"
        if case["split"] != expected or case["id"] in seen:
            raise ValueError(f"unexpected split or duplicate episode {case['id']}")
        seen.add(case["id"])
        cells[dataset, case["condition"]].append(case["position"])
        if part == "all" or (part == "train") == (expected == "train"):
            episodes.append(case)
    if not episodes or any(sorted(ids) != list(range(20)) for ids in cells.values()):
        raise ValueError("expected complete 20-position cells")
    model = manifest["model"]
    if model["parameters"] != model["fitted"]:
        # The initial overlap correction depends on the contact radius.
        raise ValueError("regenerate resets with the training-only contact fit")
    return {
        "config": cfg,
        "revision": manifest["revision"],
        "episodes": episodes,
        "model": {k: model[k] for k in ("servo", "registration")}
        | {"parameters": model["fitted"]},
        "scoring": {
            "rules": {"calibrated": manifest["scoring"]["rules"]["calibrated"]}
        },
    }
