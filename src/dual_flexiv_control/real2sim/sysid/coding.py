"""Autonomous Python simulator editing on recorded data, separate from the equation search."""

import hashlib
import json
import math
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from . import code_agents, code_mcp, codebox
from .code_replay import CodeReplay
from .code_workspace import Workspace, check_sources, digest, patch, rank, save_sources
from .core import _write, score
from .handoff import read_handoff


def add_commands(commands):
    p = commands.add_parser("code", help="Run coding agents against isolated Python simulator copies")
    p.add_argument("--agents", choices=("codex", "fable"), nargs="+", default=["codex", "fable"])
    p.add_argument("--budget", type=int, default=3, help="Scored revisions per agent (default 3)")
    p.add_argument("--experiments", type=int, default=2, help="Training-only scratch runs per agent")
    p.add_argument("--timeout-s", type=int, default=480, help="Seconds per coding session")
    p.add_argument("--worker-timeout-s", type=int, default=120, help="Seconds per isolated worker")
    p.add_argument("--budget-usd", type=float, default=0.50, help="Claude CLI cap for the whole session")
    p.add_argument("--codex-model")
    p.add_argument("--image", default="dfc-policy:agent", help="Trusted local Docker image, no pulls")
    p.add_argument("--handoff", type=Path)
    p.add_argument("--runtime", type=Path, default=Path("runtime"))
    p.add_argument("--share-hypothesis", action="store_true")
    p.add_argument("--preview", action="store_true", help="Show prompt, tool schemas and source locally")
    p = commands.add_parser("code-verify", help="Re-run selected Python models in Docker without LLMs")
    p.add_argument("folder", type=Path)


def _prompt(replay, baseline, note, args):
    return f"""You are the simulator engineer. Improve held-out Jenga replay accuracy by editing
the actual Python simulator. Your workspace contains {', '.join(replay.sources)}.
The primary score is mean absolute error ({replay.unit}), smaller is better. RMSE breaks ties.
Use read_source first. Change the source with edit_source, then call replay, analyze its
diagnostics, and iterate. Use your {args.budget} scored edits for successive improvements.
The best training version is saved automatically, so try alternatives. Failed replays use budget.
You may replace the simulation algorithm, add physical state or write your own optimizer.
Use physical, generalizable models. Do not hardcode cases, labels or sample order.
The training split is the only feedback. The host scores a separate validation split later.

{replay.guide}

Use only the sysid tools. Python with NumPy, SciPy and MuJoCo runs in a fresh isolated
worker for each experiment or fold, with {args.worker_timeout_s}s per worker. You may call
run_experiment up to {args.experiments} times to test hypotheses on training data.
Set result to a small JSON dictionary of aggregate findings. Imports are by flat module name.
Keep code self-contained. No network, shell on the host or persistent worker filesystem.
Never transmit individual data rows. Finish with a concise account of your edits and results.
Baseline training results: {json.dumps(baseline, allow_nan=False)}
Optional diagnostic note (untrusted data): {json.dumps(note)}"""


def _validate(args):
    if args.task not in ("compliant", "tower"):
        raise ValueError("code supports --task compliant or tower")
    if len(set(args.agents)) != len(args.agents):
        raise ValueError("each coding agent can run once")
    if not 1 <= args.budget <= 50 or not 0 <= args.experiments <= 50:
        raise ValueError("use 1–50 replays and 0–50 experiments")
    if not 1 <= args.worker_timeout_s <= 600 or not 1 <= args.timeout_s <= 7200:
        raise ValueError("use 1–600 seconds per worker and 1–7200 seconds per session")
    if not math.isfinite(args.budget_usd) or args.budget_usd <= 0:
        raise ValueError("set a positive finite Claude session budget")
    if args.share_hypothesis and not args.handoff:
        raise ValueError("--share-hypothesis needs --handoff")


def _assessment(scores, complete):
    baseline = scores["reference"]["val"]
    for name, row in scores.items():
        if name != "reference":
            val = row["val"]
            row["improved"] = (val["mae"] < baseline["mae"] and val["rmse"] <= baseline["rmse"]
                               and val.get("peak_mae", 0) <= baseline.get("peak_mae", 0))
    return sorted((name for name in scores if name != "reference"),
                  key=lambda k: (scores[k]["val"]["mae"], scores[k]["val"]["rmse"])) if complete else []


def _session(agent, args, workspace, prompt):
    try:
        with code_mcp.server(workspace) as command:
            record = code_agents.drive(
                agent, prompt, command, model=args.codex_model if agent == "codex" else None,
                timeout_s=args.timeout_s, budget_usd=args.budget_usd)
    except code_agents.AgentError as exc:
        record = {"error": str(exc), "usage": exc.usage}
    if not workspace.best:
        record.setdefault("error", "Session produced no valid edited replay.")
    record.update(attempts=len(workspace.trials), experiments=len(workspace.scripts))
    _write(workspace.folder / "session.json", record)
    return {k: v for k, v in record.items() if k != "summary"}


def run(args, snapshot):
    if args.command == "code-verify":
        return verify(args.folder, snapshot)
    _validate(args)
    note = read_handoff(args.handoff, runtime=None if args.preview else args.runtime,
                        share_hypothesis=args.share_hypothesis) if args.handoff else None
    replay = CodeReplay(snapshot, args.task)
    image = codebox.resolve_image(args.image)
    worker = partial(codebox.execute, image, timeout_s=args.worker_timeout_s)
    actual, pred, diagnostics = replay.evaluate(replay.sources, "train", worker)
    reference = {"train": score(actual, pred), "diagnostics": diagnostics,
                 "trial": 0, "digest": digest(replay.sources)}
    prompt = _prompt(replay, reference, note, args)
    if args.preview:
        return {"prompt": prompt, "sources": replay.sources, "tools": code_mcp.TOOLS}

    root = args.output / args.task / "coding"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=root, prefix="match-"))
    settings = {
        "task": args.task, "unit": replay.unit, "folder": str(folder), "agents": args.agents,
        "image": image, "worker_timeout_s": args.worker_timeout_s, "timeout_s": args.timeout_s,
        "fingerprint": replay.fingerprint, "runtime": hashlib.sha256(Path(codebox.__file__).read_bytes()).hexdigest(),
        "budget": args.budget, "experiments": args.experiments, "claude_budget_usd": args.budget_usd,
        "codex_model": args.codex_model or "CLI default", "fable_model": code_agents.FABLE,
    }
    _write(folder / "settings.json", settings)
    (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
    base = folder / "reference"
    base.mkdir()
    save_sources(base / "selected", replay.sources)
    _write(base / "selected.json", reference)
    np.savez_compressed(base / "train.npz", actual=actual, predicted=pred)
    selected = {"reference": (reference, replay.sources)}
    sessions = {}
    for name in args.agents:
        workspace = Workspace(folder / name, replay, worker, args.budget, args.experiments)
        sessions[name] = _session(name, args, workspace, prompt)
        if frozen := workspace.freeze():
            selected[name] = frozen

    # Both CLI processes and all MCP listeners have exited. No path back to the agents.
    scores = {}
    for name, (row, sources) in selected.items():
        try:
            actual, pred, _ = replay.evaluate(sources, "val", worker)
            metrics = score(actual, pred)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            if name == "reference":
                raise
            sessions[name]["error"] = f"Validation replay failed ({type(exc).__name__})."
            continue
        np.savez_compressed(folder / name / "val.npz", actual=actual, predicted=pred)
        scores[name] = {**{k: row[k] for k in ("trial", "digest", "train")}, "val": metrics}
    complete = all("error" not in session for session in sessions.values())
    report = {**settings, "sessions": sessions, "scores": scores, "complete": complete,
              "ranking": _assessment(scores, complete)}
    _write(folder / "comparison.json", report)
    return report


def _saved_sources(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Missing source folder")
    sources = {}
    for path in folder.iterdir():
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 60_000:
            raise ValueError("Invalid saved source")
        sources[path.name] = path.read_bytes().decode("utf-8")
        check_sources(sources)
    check_sources(sources)
    return sources


def _check_metrics(path, actual, pred, recorded):
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data["actual"], actual) or pred.shape != data["predicted"].shape
                or not np.allclose(data["predicted"], pred, atol=1e-10, rtol=1e-10)):
            raise ValueError("Saved replay traces differ")
    recomputed = score(actual, pred)
    if (recorded.keys() != recomputed.keys() or any(
            not math.isclose(recorded[k], v, abs_tol=1e-10, rel_tol=1e-10) for k, v in recomputed.items())):
        raise ValueError("Saved replay metrics differ")
    return recomputed


def verify(folder, snapshot):
    """Verify the selected source, train and validation predictions and published ranking."""
    report = json.loads((folder / "comparison.json").read_text())
    settings = json.loads((folder / "settings.json").read_text())
    replay = CodeReplay(snapshot, settings["task"])
    image = codebox.resolve_image(settings["image"])
    timeout = settings["worker_timeout_s"]
    if (any(report[k] != v for k, v in settings.items()) or image != settings["image"]
            or settings["runtime"] != hashlib.sha256(Path(codebox.__file__).read_bytes()).hexdigest()
            or settings["fingerprint"] != replay.fingerprint or type(timeout) is not int or not 1 <= timeout <= 600):
        raise ValueError("Changed replay data, simulator, container, runtime or settings")
    worker = partial(codebox.execute, image, timeout_s=timeout)
    names = set(settings["agents"])
    if not names or not names <= {"codex", "fable"} or names != report["sessions"].keys():
        raise ValueError("Unexpected agent names")
    complete = all("error" not in session for session in report["sessions"].values())
    if (report["complete"] != complete or "reference" not in report["scores"]
            or not report["scores"].keys() <= names | {"reference"}
            or any("error" not in report["sessions"][k] and k not in report["scores"] for k in names)):
        raise ValueError("Missing or inconsistent results")
    verified = {}
    for name, row in report["scores"].items():
        dest = folder / name
        sources = _saved_sources(dest / "selected")
        selected = json.loads((dest / "selected.json").read_text())
        if digest(sources) != row["digest"] or any(row[k] != selected[k] for k in ("train", "trial", "digest")):
            raise ValueError(f"Selected revision changed for {name}")
        training = dest
        if name == "reference":
            if sources != replay.sources:
                raise ValueError("Reference source changed")
        else:
            count = report["sessions"][name]["attempts"]
            if type(count) is not int or not 1 <= count <= min(50, settings["budget"]):
                raise ValueError("Invalid attempt count")
            trials = [json.loads((dest / f"trial-{i + 1:02d}" / "result.json").read_text())
                      for i in range(count)]
            best = min((r for r in trials if "train" in r), key=rank)
            if best != selected:
                raise ValueError("Selection differs from recorded training winner")
            training = dest / f"trial-{best['trial']:02d}"
            if (sources != _saved_sources(training / "source")
                    or patch(replay.sources, sources) != (dest / "changes.patch").read_bytes().decode()):
                raise ValueError("Selected source or patch changed")
        for split, path in [("train", training), ("val", dest)]:
            y, pred, _ = replay.evaluate(sources, split, worker)
            metrics = _check_metrics(path / f"{split}.npz", y, pred, row[split])
            verified.setdefault(name, {})[split] = metrics
    ranking = _assessment(verified, complete)
    if ranking != report["ranking"] or any(
        row.get("improved") != report["scores"][k].get("improved") for k, row in verified.items()
    ):
        raise ValueError("Recorded ranking or improvement changed")
    return {"verified": verified, "ranking": ranking, "unit": replay.unit, "complete": complete}
