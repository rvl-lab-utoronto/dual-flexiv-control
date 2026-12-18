r"""Run frozen Push T replicates with 3D cameras in mesh/rollouts/<run>.

    ~/lerobot-rtc/.venv/bin/python scripts/eval_pusht3d.py --run smoke09 \
        --checkpoint 09_progress_high --seed 14488 --condition nominal --position 03

Omit --position to run all 20 resets. Use a new run name when changing the
reset subset, assets, code or plan. --prepare-only verifies inputs without
creating output or loading a policy.
"""

import argparse
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import eval_pusht_replicates as replicas

loop, rank = replicas.loop, replicas.rank
candidates, december = replicas.candidates, replicas.december


@contextmanager
def mesh_scene():
    """Associate each unique goal array with its live robot state and clock."""
    from pusht3d import MeshCameras

    original = loop.Trial
    trials = {}

    def register(model, case, seed, limit):
        trial = original(model, case, seed, limit)
        trials[id(trial.env.goal)] = trial, seed
        return trial

    def cameras(base, name):
        renderer = MeshCameras(base, name)

        def draw(pose, tip, goal, *, wrist_state):
            trial, seed = trials[id(goal)]
            phase = 0
            if name == "hard":
                phase = december.light_phase(
                    seed, trial.case["position"], trial.env.frame
                )
            return renderer.draw(
                pose, tip, goal, q=trial.env.q, wrist_state=wrist_state, phase=phase
            )

        return SimpleNamespace(draw=draw)

    with patch.object(loop, "Trial", register), patch.object(loop, "Cameras", cameras):
        yield


def mesh_signature(base):
    assets = sorted(p for p in (base / "mesh/assets").rglob("*") if p.is_file())
    if not assets:
        raise ValueError("missing mesh assets")
    assets += [
        base / "assets/wrist.png",
        base / "wrist/color.safetensors",
        *(base / "december/assets" / name for name in december.ASSETS),
    ]
    sources = [
        Path(__file__),
        Path(replicas.__file__),
        *sorted(SCRIPTS.glob("pusht3d*.py")),
    ]
    return {
        "source": {p.name: loop.hash_file(p) for p in sources},
        "assets": {str(p.relative_to(base)): loop.hash_file(p) for p in assets},
    }


def validate(work, cases, rule):
    target = (work / cases[0]["id"]).parent
    if set(target.glob("*.npz")) != {work / e["id"] for e in cases}:
        raise ValueError(f"unexpected or missing reset in {target}")
    hits = 0
    for case in cases:
        _, _, _, ev, _ = rank.score.read_trajectory(work, case, rule, None)
        hits += int(ev["first_success_frame"] is not None)
    return hits


def evaluate(opt, model, group, job, cond, net, base, out, config):
    ck = job["checkpoint"]
    bank = group["cases"]
    if len(bank) != 20 or any(
        e["position"] != i or e["budget"] != 1500 for i, e in enumerate(bank)
    ):
        raise ValueError("wrong reset count, order or horizon")
    cases = [bank[i] for i in config["positions"]]
    expected = {
        **replicas.metadata(config["benchmark"], job, cond, opt.seed),
        "mesh_run": rank.digest(config),
        "positions": config["positions"],
    }
    seed_dir = out / str(opt.seed)
    target = seed_dir / ck / cond
    rule = model["scoring"]["rules"]["calibrated"]
    if target.exists():
        if json.loads((target / "run.json").read_text()) != expected:
            raise ValueError(f"mismatched batch {target}")
        hits = validate(seed_dir, cases, rule)
        print("Verified", target, f"{hits}/{len(cases)}", flush=True)
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    print("Starting", ck, cond, opt.seed, config["positions"], flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp, mesh_scene():
        work = Path(tmp)
        loop.run_group(
            opt, model, (ck, cond), dict(group, cases=cases), net, base, work
        )
        hits = validate(work, cases, rule)
        if mesh_signature(base) != config["mesh"]:
            raise ValueError("mesh code or assets changed during rollout")
        result = work / ck / cond
        rank.write(result / "run.json", expected)
        result.rename(target)
    print("Complete", target, f"{hits}/{len(cases)}", flush=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--root", type=Path, default=loop.BASE / "outputs/real2sim/pusht")
    p.add_argument("--plan", type=Path, help="defaults to the perclip replicate plan")
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--condition", nargs="+", help="default all planned conditions")
    p.add_argument("--seed", nargs="+", type=int, help="default all planned seeds")
    p.add_argument(
        "--position", nargs="+", type=int, help="zero-based reset IDs 00 to 19"
    )
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    revision = json.loads((args.root / "current.json").read_text())["revision"]
    base = args.root / "closed_loop" / revision
    out = base / "mesh/rollouts" / candidates.safe_name(args.run)
    path = args.plan or base / "candidates/perclip-20261212/replicates/plan.json"
    plan = json.loads(path.read_text())
    jobs = [j for j in plan["jobs"] if j["checkpoint"] == args.checkpoint]
    if len(jobs) != 1:
        p.error("expected one matching checkpoint in the plan")
    job = jobs[0]
    seeds = args.seed or plan["seeds"]
    conditions = args.condition or job["conditions"]
    positions = sorted(args.position or range(20))
    for flag, values, choices in (
        ("seed", seeds, plan["seeds"]),
        ("condition", conditions, job["conditions"]),
        ("position", positions, range(20)),
    ):
        if len(set(values)) != len(values) or not set(values).issubset(choices):
            p.error(f"--{flag} expects distinct values from {list(choices)}")

    frozen = json.loads((base / "ranking/stable.json").read_text())
    replicas.check_seeds(plan["seeds"], frozen["settings"]["seeds"])
    template, prompt = candidates.training_template(base, frozen)
    benchmark = december.signature(base, frozen, prompt)
    if benchmark != plan["benchmark"]:
        raise ValueError("frozen benchmark or December assets changed")
    config = {
        "benchmark": benchmark,
        "plan": rank.digest(plan),
        "mesh": mesh_signature(base),
        "positions": positions,
    }
    if out.exists() and json.loads((out / "run.json").read_text()) != config:
        raise ValueError(f"inputs changed for {out}, use a fresh --run")
    manifest = json.loads(
        (args.root / "snapshots" / revision / "manifest.json").read_text()
    )
    model = candidates.runner.partition(manifest, "train")
    if (
        model["revision"] != revision
        or model["scoring"]["rules"]["calibrated"] != template["rule"]
    ):
        raise ValueError("snapshot mismatch")
    loop.cv2.setNumThreads(1)
    opt = SimpleNamespace(
        positions=len(positions),
        limit=None,
        control=template["control"],
        control_fit=loop.load_control(base, model),
        wrist="color",
        track_wrist=True,
    )
    del model["episodes"]
    ck = job["checkpoint"]
    items = candidates.candidates(Path(job["descriptor"]))
    if list(items) != [ck] or items[ck]["sha256"] != job["sha256"]:
        raise ValueError(f"wrong policy artifact for {ck}")
    groups = candidates.candidate_groups(items, prompt, template["cases"])
    if args.prepare_only:
        print("Prepared", ck, conditions, seeds, positions, out, flush=True)
        return

    from dual_flexiv_control.real2sim.pusht.closed_loop.pi05 import JejuPolicy
    from dual_flexiv_control.real2sim.pusht.closed_loop.wrist import WristRGB

    rank.write(out / "run.json", config, immutable=True)
    opt.adapter = WristRGB.load(base / "wrist/color.safetensors", revision)
    net = JejuPolicy()
    for opt.seed in seeds:
        for cond in conditions:
            evaluate(opt, model, groups[ck, cond], job, cond, net, base, out, config)


if __name__ == "__main__":
    main()
