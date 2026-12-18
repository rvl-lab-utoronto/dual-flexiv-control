"""DFC experiment history. Every challenger goes through the same AutoSim evaluator."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .contacts import HORIZON, PREFIX
from .pipeline import HERE, digest, save_json, source_hash

AUTOSIM_REV = "9768e5f9ea6cf35c747b14e3e0a916a09da0c7ba"
CANDIDATES = HERE / "candidates"
BASELINE = CANDIDATES / "persistence.py"


def check_engine(engine):
    if not (engine / "py/seed_kb.py").is_file():
        raise ValueError(f"AutoSim absent at {engine}. See docs/real2sim.md for the pinned checkout.")
    rev = subprocess.check_output(["git", "-C", engine, "rev-parse", "HEAD"], text=True).strip()
    if rev != AUTOSIM_REV:
        raise ValueError(f"expected AutoSim {AUTOSIM_REV}, found {rev}")


def diagnostics(snapshot, folder, split):
    """Physical units. Compute from raw predictions before the upstream divergence clamp."""
    with np.load(snapshot / "probes.npz") as z:
        real = z[split + "_force"][:, PREFIX:]
    with np.load(folder / "predictions.npz") as z:
        predicted = z[split].reshape(real.shape)
    if not np.isfinite(predicted).all():
        raise ValueError("non-finite AutoSim predictions")
    diff = predicted - real
    events = json.loads((snapshot / "manifest.json").read_text())["events"][split]
    errors = np.sqrt(np.mean(diff**2, axis=1))
    worst = [dict(events[i], rmse_n=float(errors[i])) for i in np.argsort(-errors)[:5]]
    return {
        "mae_n": float(np.mean(abs(diff))),
        "rmse_n": float(np.sqrt(np.mean(diff**2))),
        "peak_mae_n": float(np.mean(abs(predicted.max(axis=1) - real.max(axis=1)))),
        "worst": worst,
    }


def evaluate(engine, snapshot, raw, program, split, parent=None, note=""):
    """Run only explicitly selected, trusted programs. AutoSim spawns its own child."""
    code = program.read_text()
    identity = {
        "revision": snapshot.name,
        "engine": AUTOSIM_REV,
        "app": {str(p.relative_to(HERE)): source_hash(p) for p in (HERE / "autosim").rglob("*.py")},
        "program": digest(code),
        "split": split,
    }
    key = digest(identity)[:16]
    root = snapshot.parents[1] / "experiments"
    root.mkdir(exist_ok=True)
    target = root / key
    if target.exists():
        return json.loads((target / "score.json").read_text())
    with tempfile.TemporaryDirectory(dir=root) as directory:
        tmp = Path(directory)
        (tmp / "candidate.py").write_text(code)
        # The agent sees the prefix, prescribed travel and training targets only.
        env = dict(
            os.environ,
            PYTHONPATH=str(engine.resolve() / "py"),
            AUTOSIM_APP_DIR=str(HERE / "autosim"),
            DFC_JENGA_SNAPSHOT=str(snapshot.resolve()),
            AUTOSIM_INTERNAL_SANDBOX_BLOCK=os.pathsep.join([str(raw.resolve()), str(root.resolve())]),
        )
        run = subprocess.run(
            [sys.executable, HERE / "_autosim_worker.py", split],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        (tmp / "evaluator.log").write_text(run.stdout + run.stderr)
        if run.returncode:
            raise RuntimeError(run.stderr[-2000:])
        result = json.loads((tmp / "evaluation.json").read_text())
        valid = (
            result["ran"]
            and result["finite"]
            and result["shapeOk"]
            and result["rolloutHorizon"] == HORIZON
            and (not result.get("fitDefined") or result.get("fitExecuted"))
        )
        score = {
            "id": key,
            **identity,
            "name": program.name,
            "parent": parent,
            "note": note,
            "ok": valid,
            "sandbox": result["sandbox"],
        }
        if valid:
            score.update(diagnostics(snapshot, tmp, split))
            score["parameters"] = result.get("fitParameters")
        else:
            score["error"] = result.get("message", "invalid rollout")
        save_json(tmp / "score.json", score)
        tmp.rename(target)
    return score


def better(challenger, incumbent):
    if (
        challenger["revision"] != incumbent["revision"]
        or challenger["split"] != "val"
        or incumbent["split"] != "val"
    ):
        raise ValueError("compare validation on one revision only")
    return (
        challenger["ok"]
        and challenger["mae_n"] < incumbent["mae_n"]
        and challenger["rmse_n"] <= incumbent["rmse_n"]
        and challenger["peak_mae_n"] <= incumbent["peak_mae_n"]
    )


def incoming(engine, snapshot, raw, previous, source):
    """Refit the previous program on the previous train partition only.

    Evaluate on genuinely new training episodes. Neither corrections to existing
    episodes nor held-out trials should be reported as new training evidence.
    """
    old = snapshot.parent / previous["revision"]
    prior = json.loads((old / "manifest.json").read_text())
    now = json.loads((snapshot / "manifest.json").read_text())
    known = {e["id"] for e in prior["episodes"]}
    events = now["events"]["train"]
    indices = [i for i, ev in enumerate(events) if ev["episode"] not in known]
    if not indices:
        return None
    folder = snapshot.parents[1] / "incoming" / digest([old.name, snapshot.name])[:16]
    folder.mkdir(exist_ok=True, parents=True)
    with np.load(old / "probes.npz") as before, np.load(snapshot / "probes.npz") as after:
        np.savez_compressed(
            folder / "probes.npz",
            train_force=before["train_force"],
            train_scalars=before["train_scalars"],
            val_force=after["train_force"][indices],
            val_scalars=after["train_scalars"][indices],
        )
    save_json(
        folder / "manifest.json",
        {
            "contact_counts": {
                "train": prior["contact_counts"]["train"],
                "val": len(indices),
                "test": 0,
            },
            "events": {"val": [events[i] for i in indices]},
            "from": old.name,
            "to": snapshot.name,
        },
    )
    return evaluate(engine, folder, raw, source, "val", previous["winner"]["id"], "before refitting")


def select(engine, snapshot, raw, custom=None, note=""):
    root = snapshot.parents[1]
    current = root / "current.json"
    previous = json.loads(current.read_text()) if current.exists() else None
    forecast = None
    options = [BASELINE, CANDIDATES / "sliding.py", CANDIDATES / "compliant.py"]
    if previous:
        previous_source = root / "experiments" / previous["winner"]["id"] / "candidate.py"
        if digest(previous_source.read_text()) != previous["winner"]["program"]:
            raise ValueError("archived incumbent changed")
        if previous["revision"] != snapshot.name:
            forecast = incoming(engine, snapshot, raw, previous, previous_source)
        # Compare against the refitted incumbent before considering other challengers.
        prior = next(
            (p for p in options if p.read_bytes() == previous_source.read_bytes()), previous_source
        )
        if prior == previous_source:
            options.insert(1, prior)
    if custom and custom not in options:
        options.append(custom)
    results = []
    winner = None
    for path in options:
        score = evaluate(
            engine, snapshot, raw, path, "val", winner and winner["id"], note if path == custom else ""
        )
        if winner is None and not score["ok"]:
            raise RuntimeError(f"persistence failed: {score['error']}")
        if winner is None or better(score, winner):
            winner = score
        results.append(score)
    manifest = json.loads((snapshot / "manifest.json").read_text())
    summary = {
        "revision": snapshot.name,
        "winner": winner,
        "results": results,
        "servo": manifest["servo"],
        "contact_counts": manifest["contact_counts"],
    }
    if previous and previous["revision"] != snapshot.name:
        old = root / "snapshots" / previous["revision"] / "manifest.json"
        known = {entry["id"]: entry.get("sha256") for entry in json.loads(old.read_text())["episodes"]}
        summary["previous_revision"] = previous["revision"]
        summary["incoming"] = forecast
        summary["changed"] = [
            e["id"]
            for e in manifest["episodes"]
            if e["id"] not in known or known[e["id"]] != e.get("sha256")
        ]
    elif previous:
        for key in ("previous_revision", "changed", "incoming"):
            if key in previous:
                summary[key] = previous[key]
    if not any(s["ok"] for s in results[1:]):
        raise RuntimeError("all fitted candidates failed, see the experiment score files")
    save_json(current, summary)
    return summary
