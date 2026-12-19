"""Export portable tasks and archived launches locally. No model, robot or network access."""

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from . import task, verifier
from .trajectory import clean, write_trajectory


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def write_bundle(
    out, runtime, report, episode, *, atif_version=2, include_content=False, include_images=False
):
    launch = report["launch_id"]
    unscored = []
    reward, reason = verifier.scores(runtime, launch, unscored=unscored)
    agent, results, snapshot = out / "agent", out / "verifier", out / "task"
    for folder in (agent, results, snapshot):
        folder.mkdir()
    name = "trajectory.atif.jsonl" if atif_version == 2 else "trajectory.json"
    write_trajectory(
        agent / name,
        runtime,
        report,
        version=atif_version,
        content=include_content,
        media=agent / "media" if include_images else None,
        episode=episode,
    )
    if "reward" in reward:
        _json(results / "reward.json", reward)
    _json(
        results / "report.json",
        {
            "launch_id": launch,
            "source": reason,
            "primary": "normalized correctness",
            "scores": reward,
            "unscored_axes": unscored,
        },
    )
    # Physical launches do not have an equivalent runnable Harbor environment.
    # Keep the original task distinct from the synthetic reset decision task.
    instruction = next(
        (
            d["context"]["task"]
            for d in report.get("decisions", [])
            if isinstance(d.get("context", {}).get("task"), str)
        ),
        None,
    )
    (snapshot / "instruction.md").write_text(clean(instruction or report["task"]) + "\n")
    (snapshot / "task.toml").write_text(
        'schema_version = "1.4"\n\n[metadata]\narchive_only = true\n'
        f'dfc_task = {json.dumps(report["task"])}\nlaunch_id = "{launch}"\n'
    )
    fields = (
        "launch_id",
        "task",
        "profile",
        "agent_model",
        "seconds",
        "commit",
        "dirty",
        "worker_image",
        "agent_image",
        "library_sha",
        "parameters_sha256",
        "dry_run",
    )
    files = {
        p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    _json(
        out / "manifest.json",
        {
            "format": "dfc-launch-v1",
            "runnable": False,
            "launch": {k: report[k] for k in fields if k in report},
            "recording": episode,
            "attempts": [verifier.attempt_ref(a) for a in report.get("attempts", [])],
            "atif_version": atif_version,
            "images": include_images,
            "detailed_content": include_content,
            "sha256": files,
        },
    )


def _export(args, target):
    if args.command == "skills":
        try:
            from dfc_skill_server.skill_packs import export_skills
        except ImportError as exc:
            raise ValueError("Install the matching DFC clients or use scripts/dfc harbor skills") from exc
        runtime = args.runtime_dir.expanduser()
        report = verifier.launch_report(runtime, args.launch) if args.launch else None
        export_skills(target, runtime, report)
        return
    if args.command == "task":
        task.export_task(target)
        return
    report = verifier.launch_report(args.runtime_dir, args.launch)
    if args.command == "reward":
        reward, reason = verifier.scores(args.runtime_dir, args.launch)
        if "reward" not in reward:
            raise ValueError(f"cannot export a primary reward: {reason}")
        _json(target, reward)
        return
    episode = verifier.recording(args.datasets, report) if args.datasets else None
    if args.command == "trajectory":
        write_trajectory(
            target,
            args.runtime_dir,
            report,
            version=args.atif_version,
            content=args.include_content,
            episode=episode,
        )
    else:
        write_bundle(
            target,
            args.runtime_dir,
            report,
            episode,
            atif_version=args.atif_version,
            include_content=args.include_content,
            include_images=args.include_images,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dfc harbor", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    auto = commands.add_parser("sync", help="Update private local ZIPs for finished native agent launches")
    auto.add_argument("--runtime-dir", type=Path, default=Path("runtime"))
    auto.add_argument("--datasets", type=Path, default=Path("datasets"))
    auto.add_argument("--out", type=Path, default=Path("outputs/harbor/auto"))
    for cmd, help_text in (
        ("task", "Package the synthetic Jenga reset decision benchmark"),
        ("skills", "Export reference-only SKILL.md folders from the SDK or a launch's saved skills"),
        ("trajectory", "Export a launch transcript as ATIF"),
        ("reward", "Export normalized scores from a completed review"),
        ("export", "Archive one launch with its task snapshot, ATIF, scores and checksums"),
    ):
        p = commands.add_parser(cmd, help=help_text, description=help_text)
        p.add_argument("--out", type=Path, required=True, help="new file or directory, never overwritten")
        if cmd == "task":
            p.add_argument("name", choices=[task.NAME, "jenga_reset"])
            continue
        p.add_argument("--launch", required=cmd != "skills")
        p.add_argument("--runtime-dir", type=Path, default=Path("runtime"))
        if cmd == "skills":
            continue
        if cmd != "reward":
            p.add_argument("--atif-version", type=int, choices=(1, 2), default=2)
            p.add_argument(
                "--datasets", type=Path, help="link the unique LeRobot episode in this dataset root"
            )
            p.add_argument(
                "--include-content",
                action="store_true",
                help="include model text, tool inputs and outputs, potentially sensitive",
            )
        if cmd == "export":
            p.add_argument(
                "--include-images", action="store_true", help="include transcript JPEGs in agent/media"
            )
    args = parser.parse_args(argv)
    out = args.out.expanduser()
    try:
        if args.command == "sync":
            from .sync import sync

            return sync(args.runtime_dir.expanduser(), args.datasets.expanduser(), out)
        if out.exists() or out.is_symlink():
            raise ValueError("output already exists")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            target = Path(temp) / "export"
            if args.command in ("task", "export", "skills"):
                target.mkdir(mode=0o700)
            _export(args, target)
            if target.is_dir():
                target.rename(out)
            else:
                target.chmod(0o600)
                os.link(target, out)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(out)
    return 0
