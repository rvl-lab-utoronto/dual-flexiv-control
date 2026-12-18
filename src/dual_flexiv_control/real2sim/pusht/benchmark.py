"""Fit on train, select on validation, then replay the frozen model on request."""

import json
import tempfile
from pathlib import Path

import numba
import numpy as np
import scipy

from .. import records
from ..pipeline import digest, save_json, source_hash
from . import dataset, geometry, identify, physics, success

HERE = Path(__file__).parent


def summarize(rows):
    def errors(key):
        values = [r[key] for r in rows if len(r[key])]
        if not values:
            return None
        x, a, surface = np.concatenate(values).T
        return {
            "n": len(x),
            "xy_mm": float(1000 * x.mean()),
            "yaw_deg": float(np.degrees(a.mean())),
            "surface_mm": float(1000 * surface.mean()),
            "p90_mm": float(1000 * np.percentile(surface, 90)),
        }

    frames = sum(r["arm_frames"] for r in rows)
    summary = {
        "episodes": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "labels": sum(r["labels"] for r in rows),
        "with_windows": sum(bool(len(r["command"])) for r in rows),
        "arm_frames": frames,
    }
    for key in ("servo", "direct"):
        summary[key + "_rmse_rad"] = (
            float(np.sqrt(sum(r[key] for r in rows) / (7 * frames))) if frames else None
        )
    for key in ("persistence", "nominal", "fitted", "command", "full_command", "full_persistence"):
        summary[key] = errors(key)
    return summary


def score(root, manifest, split, folder=None):
    model, config = manifest["model"], manifest["config"]
    rows, episodes = [], []
    if folder:
        folder.mkdir(exist_ok=True, parents=True)
    h = config["horizon"]
    for entry in manifest["episodes"]:
        if entry["split"] != split:
            continue
        data = identify.load(root, entry)
        q, commanded, measured = identify.paths(data, model, config, entry)
        pose = data["pose"]
        valid = data["confidence"] >= 0.72
        i = identify.windows(data, measured, config)
        t = i[:, None] + np.arange(h + 1)
        row = {k: entry[k] for k in ("condition", "frames", "labels")}
        row["arm_frames"] = max(0, len(q) - identify.TAPS)
        for key, values in (("servo", q), ("direct", data["target"])):
            row[key] = np.sum((values - data["q"])[identify.TAPS :] ** 2)
        forecasts = {"persistence": pose[i]}
        for key, tip, params in (
            ("nominal", measured, identify.NOMINAL),
            ("fitted", measured, model["fitted"]),
            ("command", commanded, model["parameters"]),
        ):
            forecasts[key] = (
                identify.simulate(pose[i], tip[t], np.array(params)) if len(i) else np.empty((0, 3))
            )
        for key, pred in forecasts.items():
            row[key] = np.column_stack(physics.errors(pred, pose[i + h]))

        # One initialization per long replay, with no pose corrections. Report
        # its endpoint only when both ends of the recording are observed.
        full = np.full_like(pose, np.nan)
        ends = np.flatnonzero(valid)
        row["full_command"] = row["full_persistence"] = []
        if len(ends):
            first, last = ends[0], ends[-1]
            full[first:] = physics.rollout(pose[first], commanded[first:], model["parameters"])
            if first <= h and last >= len(q) - 1 - h and last - first >= h:
                for key, pred in (("full_command", full[last]), ("full_persistence", pose[first])):
                    row[key] = [physics.errors(pred, pose[last])]
        rows.append(row)
        episodes.append(
            {
                "id": entry["id"],
                "position": entry["position"],
                "condition": entry["condition"],
                "file": entry["file"],
                "windows": len(i),
                "labels": entry["labels"],
                "endpoints": [int(ends[0]), int(ends[-1])] if len(ends) else None,
            }
        )
        if folder:
            np.savez_compressed(
                folder / entry["file"],
                pose=pose,
                valid=valid,
                tip=measured,
                predicted_tip=commanded,
                predicted_q=q,
                eef_y_m=data["eef_y_m"],
                predicted_eef_y_m=geometry.forward(q, 0.0)[:, 1],
                final_eef_y_m=data["eef_y_m"][-1],
                predicted_final_eef_y_m=geometry.forward(q[-1:], 0.0)[0, 1],
                full=full,
                starts=i,
                actual=pose[i + h],
                **forecasts,
            )
    return {
        "split": split,
        "overall": summarize(rows),
        "episodes": episodes,
        "conditions": {
            c: summarize([r for r in rows if r["condition"] == c])
            for c in sorted({r["condition"] for r in rows})
        },
    }


def sources():
    paths = sorted(HERE.glob("*.py")) + [Path(records.__file__)]
    return {p.name: source_hash(p) for p in paths}


def update(root, raw, config, jobs):
    from .policy import initialize_cases

    manifest = dataset.prepare(raw, root, config, jobs)
    manifest.update(
        code=sources(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__
    )
    revision = digest(manifest)[:16]
    parent = root / "snapshots"
    parent.mkdir(exist_ok=True)
    target = parent / revision
    if not target.exists():
        model = identify.fit_rig(root, manifest)
        pairs = identify.training_pairs(root, manifest, model)
        model.update(
            fitted=identify.fit_contacts(pairs, jobs),
            training_windows=len(pairs[0]),
            nominal=identify.NOMINAL,
            parameter_names=identify.PARAMETERS,
        )
        manifest.update(model=model, revision=revision)
        model["parameters"] = model["fitted"]
        report = score(root, manifest, "val")
        results = report["overall"]
        if not results["fitted"]:
            raise ValueError("no usable validation windows")
        model["winner"] = min(("nominal", "fitted"), key=lambda k: results[k]["surface_mm"])
        model["parameters"] = model[model["winner"]]
        initialize_cases(root, manifest)
        manifest["scoring"] = success.calibrate(root, manifest)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            folder = Path(tmp)
            save_json(folder / "manifest.json", manifest)
            save_json(folder / "val.json", score(root, manifest, "val"))
            folder.rename(target)
    manifest = json.loads((target / "manifest.json").read_text())
    result = {
        "revision": revision,
        "model": manifest["model"],
        "scoring": manifest["scoring"],
        "validation": json.loads((target / "val.json").read_text())["overall"],
    }
    save_json(root / "current.json", result)
    return result


def current(root):
    revision = json.loads((root / "current.json").read_text())["revision"]
    manifest = json.loads((root / "snapshots" / revision / "manifest.json").read_text())
    if manifest["code"] != sources():
        raise ValueError("Push T source changed since fit. Run update before replay.")
    return manifest


def replay(root, split):
    manifest = current(root)
    folder = root / "replays" / manifest["revision"] / split
    result = score(root, manifest, split, folder)
    save_json(folder / "report.json", result)
    return result
