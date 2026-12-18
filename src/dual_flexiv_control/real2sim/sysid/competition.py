"""Independent model-design loops sharing only the evaluator and initial brief."""

import hashlib
import json
import math
import re
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import claude, codex, equations
from .core import _write, normalize, score
from .discovery import Replay, compile_proposal
from .handoff import read_handoff

FABLE = "claude-fable-5-2"


def add_commands(commands):
    for name, help_text in (("brief", "Preview first model request locally"),
                            ("compare", "Ask Codex and Fable to design models or replay saved proposals")):
        p = commands.add_parser(name, help=help_text)
        p.add_argument("--handoff", type=Path, help="Opus queue_sysid request")
        p.add_argument("--share-hypothesis", action="store_true", help="Include Opus text with focus")
        p.add_argument("--rounds", type=int, default=2)
        p.add_argument("--budget", type=int, help="Train evaluations per round (24 force, 3 tower)")
        if name == "compare":
            p.add_argument("--runtime", type=Path, default=Path("runtime"))
            p.add_argument("--seed", type=int, default=0)
            g = p.add_mutually_exclusive_group()
            g.add_argument("--agents", nargs="+", choices=("codex", "fable"))
            g.add_argument("--submissions", type=Path, help="Offline JSON object of named proposal lists")
            p.add_argument("--codex-model", help="Codex CLI model override")
            p.add_argument("--budget-usd", type=float, default=0.50, help="Claude CLI cap per proposal")
            p.add_argument("--timeout-s", type=int, default=180)
    check = commands.add_parser("verify", help="Recompute a saved comparison locally")
    check.add_argument("folder", type=Path)


def _brief(replay, reference, handoff, budget, rounds):
    return {
        "task": ("Predict final Jenga block protrusion from robot motion in MuJoCo."
                 if replay.tower else "Predict Jenga axial contact force from prescribed motion."),
        "goal": (
            f"Design a new causal model to minimize replay MAE ({replay.unit}) on unseen sessions. "
            "You may replace the reference equations, introduce physical state or features, "
            "choose tunable parameters and bounds, optimizer and inner training loss. "
            "Each round submit a complete candidate. Best training MAE across rounds advances, "
            "RMSE breaks ties. No validation feedback. Lower peak error is also desirable. "
            "Use 0–12 parameters, -1e5 <= low <= initial <= high <= 1e5 and low < high. "
            "Empty parameters evaluates once. Give a reason in up to 500 characters."
        ),
        "language": equations.GUIDE.replace("up to 32 parameters", "up to 12 parameters"),
        "replay": replay.guide, "training_evaluations_per_round": budget,
        "rounds": rounds, "round": 1, "reference": reference,
        **({"opus": handoff} if handoff else {}),
    }


def _providers(args):
    if args.submissions is not None:
        submitted = json.loads(args.submissions.read_text())
        if not isinstance(submitted, dict) or not 1 <= len(submitted) <= 16:
            raise ValueError("expected 1–16 named proposal lists")
        for name, proposals in submitted.items():
            if (not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,31}", name) or name == "reference"
                    or not isinstance(proposals, list) or len(proposals) != args.rounds):
                raise ValueError("use simple names other than reference and one proposal per round")
        return {k: (lambda ctx, schema, usage, rows=v: rows[ctx["round"] - 1])
                for k, v in submitted.items()}
    if (not math.isfinite(args.budget_usd) or args.budget_usd <= 0 or args.timeout_s <= 0
            or len(set(args.agents or [])) != len(args.agents or [])):
        raise ValueError("use positive provider limits and distinct agents")
    providers = {
        "codex": lambda ctx, schema, usage: codex.propose(
            ctx, schema, model=args.codex_model, timeout_s=args.timeout_s, usage=usage),
        "fable": lambda ctx, schema, usage: claude.propose(
            ctx, schema, model=FABLE, budget_usd=args.budget_usd, timeout_s=args.timeout_s, usage=usage),
    }
    return {k: providers[k] for k in args.agents} if args.agents else providers


def _rank(metrics):
    return metrics["mae"], metrics["rmse"]


def _search(folder, replay, brief, provider, seed):
    folder.mkdir()
    best, last, attempts = None, None, []
    for i in range(brief["rounds"]):
        ctx = deepcopy(brief)
        ctx["round"] = i + 1
        if i:
            ctx.update(previous=last)
            if best is not last and best is not None:
                ctx["best"] = best
        usage = {}
        row = {"round": i + 1, "usage": usage, "seed": seed + i}
        attempts.append(row)
        path = folder / f"round-{i + 1}.json"
        _write(path, {"context": ctx, "status": "requesting"})
        try:
            proposal = provider(ctx, deepcopy(replay.schema), usage)
        except RuntimeError as exc:
            row["provider_error"] = str(exc)
            _write(path, {"context": ctx, **row})
            break  # Never retry paid calls automatically.
        try:
            result, history = replay.fit(proposal, brief["training_evaluations_per_round"], seed + i)
            last = {"round": i + 1, **result}
            if best is None or _rank(last["train"]) < _rank(best["train"]):
                best = last
            row.update(calls=last["calls"], train=last["train"])
            _write(path, {"context": ctx, **row, "result": last, "history": history})
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            last = {"error": str(exc)[:200]}
            row.update(last)
            _write(path, {"context": ctx, **row, "proposal": proposal})
    if best:
        _write(folder / "selected.json", best)
    return best, attempts


def _replay_selected(replay, selected):
    proposal = selected["proposal"]
    equation, knobs = compile_proposal(proposal, replay.tower)
    params = normalize(knobs, selected["parameters"])
    if params != selected["parameters"]:
        raise ValueError("incomplete selected parameters")
    return replay.evaluate(equation, params, proposal["readout"], "val")


def _publish(replay, folder, selected, attempts):
    final = {}
    for name, candidate in selected.items():
        dest = folder / name
        try:
            observed, prediction, weights = _replay_selected(replay, candidate)
            metrics = score(observed, prediction)
            if replay.tower:
                replay.problem.export(candidate["parameters"], dest)
            else:
                _write(dest / "model.json", {**candidate, "coefficients": weights})
            np.savez_compressed(dest / "val.npz", actual=observed, predicted=prediction)
            final[name] = {"round": candidate["round"], "train": candidate["train"], "val": metrics}
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            if name == "reference":
                raise
            attempts[name][-1]["validation_error"] = str(exc)[:200]
    entrants = {k: v for k, v in final.items() if k != "reference"}
    complete = len(entrants) == len(attempts) and all(
        "provider_error" not in rows[-1] for rows in attempts.values())
    ranked = sorted(entrants, key=lambda k: _rank(entrants[k]["val"]))
    reference = final["reference"]["val"]
    for row in entrants.values():
        val = row["val"]
        row["improved"] = (val["mae"] < reference["mae"] and val["rmse"] <= reference["rmse"]
                           and val.get("peak_mae", 0) <= reference.get("peak_mae", 0))
    return {"complete": complete, "attempts": attempts, "scores": final,
            "ranking": ranked if complete else []}


def _identity(replay):
    files = ["equations", "discovery", "optimizers", "core", "competition"]
    if replay.tower:
        files.append("designed_tower")
    digest = hashlib.sha256()
    for name in files:
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return {"task": replay.task, "unit": replay.unit, "fingerprint": replay.fingerprint,
            "evaluator": digest.hexdigest()}


def verify(folder, snapshot, jobs):
    report = json.loads((folder / "comparison.json").read_text())
    replay = Replay(snapshot, report["task"], jobs)
    if any(report[k] != v for k, v in _identity(replay).items()):
        raise ValueError("comparison dataset or evaluator changed")
    verified = {}
    for name, row in report["scores"].items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,31}", name):
            raise ValueError("invalid entrant")
        dest = folder / name
        selected = json.loads((dest / "selected.json").read_text())
        actual, pred, weights = _replay_selected(replay, selected)
        metrics = score(actual, pred)
        with np.load(dest / "val.npz", allow_pickle=False) as data:
            if (not np.array_equal(data["actual"], actual)
                    or not np.allclose(data["predicted"], pred, rtol=1e-10, atol=1e-10)
                    or any(not math.isclose(v, row["val"][k], rel_tol=1e-10, abs_tol=1e-10)
                           for k, v in metrics.items())):
                raise ValueError(f"replay mismatch for {name}")
        if not replay.tower:
            model = json.loads((dest / "model.json").read_text())
            if model != {**selected, "coefficients": weights}:
                raise ValueError(f"model mismatch for {name}")
        verified[name] = metrics
    return {"verified": verified, "unit": replay.unit}


def run(args, snapshot):
    if args.command == "verify":
        return verify(args.folder, snapshot, args.jobs)
    preview = args.command == "brief"
    if args.share_hypothesis and not args.handoff:
        raise ValueError("--share-hypothesis needs --handoff")
    handoff = read_handoff(args.handoff, runtime=None if preview else args.runtime,
                           share_hypothesis=args.share_hypothesis) if args.handoff else None
    budget = args.budget if args.budget is not None else (3 if args.task == "tower" else 24)
    if not 1 <= args.rounds <= 10 or not 1 <= budget <= 512 or (not preview and args.seed < 0):
        raise ValueError("use 1–10 rounds, 1–512 evaluations and a nonnegative seed")
    providers = {} if preview else _providers(args)
    replay = Replay(snapshot, args.task, args.jobs)
    baseline, _ = replay.fit(replay.reference, 1, 0)
    brief = _brief(replay, baseline, handoff, budget, args.rounds)
    if preview:
        return {"context": brief, "schema": replay.schema}

    base = args.output / args.task / "comparisons"
    base.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(dir=base, prefix="match-"))
    settings = {**_identity(replay), "folder": str(folder), "rounds": args.rounds,
                "budget": budget, "seed": args.seed, "offline": args.submissions is not None,
                "agents": list(providers)}
    if not settings["offline"]:
        settings.update(codex_model=args.codex_model or "CLI default", fable_model=FABLE,
                        claude_budget_usd=args.budget_usd, timeout_s=args.timeout_s)
    _write(folder / "settings.json", settings)
    _write(folder / "brief.json", {"context": brief, "schema": replay.schema})
    selected = {"reference": {"round": 0, **baseline}}
    (folder / "reference").mkdir()
    _write(folder / "reference" / "selected.json", selected["reference"])
    attempts = {}
    for name, provider in providers.items():
        candidate, attempts[name] = _search(folder / name, replay, brief, provider, args.seed)
        if candidate:
            selected[name] = candidate
    # No provider calls or selection after opening validation.
    report = {**settings, **_publish(replay, folder, selected, attempts)}
    _write(folder / "comparison.json", report)
    return report
