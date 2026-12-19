"""Read one archived launch and its independent review without invoking a reviewer."""

import json
from pathlib import Path

from ..review_status import LAUNCH_ID



def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid file: {path}")
    data = json.loads(path.read_bytes())
    if not isinstance(data, dict):
        raise TypeError(f"expected an object in {path}")
    return data


def launch_report(runtime: Path, launch: str):
    if not LAUNCH_ID.fullmatch(launch):
        raise ValueError("expected a 32-character lowercase hexadecimal launch ID")
    path = runtime / "skill_runs" / launch / "report.json"
    report = read(path)
    if report.get("launch_id") != launch:
        raise ValueError("launch report ID mismatch")
    return report


def scores(runtime: Path, launch: str, *, unscored=None):
    """Normalize published scores for export. Historical reviews used a five-point scale."""
    job = runtime / "agent/reflections" / launch
    if not (job / "status.json").is_file():
        return {}, "no review"
    status = read(job / "status.json")
    if status.get("launch_id") != launch:
        raise ValueError("review status ID mismatch")
    if status.get("status") != "completed":
        return {}, "review incomplete or skipped"
    if read(job / "evidence.json").get("report", {}).get("launch_id") != launch:
        raise ValueError("review evidence ID mismatch")
    grades = read(job / "review.json").get("grades") or {}
    if "correctness" not in grades:
        return {}, "review has no correctness rubric"
    reward = {}
    for axis, row in grades.items():
        if not isinstance(row, dict):
            raise TypeError(f"invalid {axis} grade")
        score = row.get("score")
        if score in (None, "unknown"):
            if unscored is not None:
                unscored.append(axis)
            continue
        scale = row.get("out_of", 5)
        if (type(score) not in (int, float) or type(scale) not in (int, float)
                or not 0 < scale < float("inf") or not 0 <= score <= scale):
            raise ValueError(f"invalid {axis} grade")
        reward[axis] = score / scale
    if "correctness" not in reward:
        return reward, "correctness unknown"
    return {**reward, "reward": reward["correctness"]}, "completed review"


def recording(datasets: Path, report: dict):
    """Only link episodes for which launch and recorded run identities agree."""
    if not datasets.is_dir():
        raise ValueError("expected a dataset root directory")
    match = None
    for path in datasets.glob("**/meta/dfc.json"):
        if not path.resolve().is_relative_to(datasets.resolve()):
            continue
        data = read(path)
        for index, row in data.get("episodes", {}).items():
            skill = row.get("policy", {}).get("server", {}).get("skill") or {}
            if skill.get("launch_id") != report["launch_id"]:
                continue
            if match is not None:
                raise ValueError("ambiguous launch in datasets")
            if (
                row.get("run_id") != report.get("run_id")
                or not report.get("run_id")
                or any(skill.get(k) != report.get(k) for k in ("profile", "commit"))
            ):
                raise ValueError("dataset and launch report disagree")
            repo = row.get("repositories", {}).get("dual-flexiv-control", {})
            match = {
                "dataset": path.parent.parent.relative_to(datasets).as_posix(),
                "episode_index": int(index),
                "dfc": {k: repo[k] for k in ("commit", "dirty", "version") if k in repo},
            }
    return match


def attempt_ref(attempt):
    fields = (
        "skill",
        "design_revision",
        "program_sha256",
        "start_row",
        "end_row",
        "started_ns",
        "ended_ns",
        "started",
        "ended",
        "success",
    )
    return {k: attempt[k] for k in fields if k in attempt}


def execution_refs(report):
    """Match only accepted choices to matching attempts within their decision window."""
    refs = {}
    decisions = report.get("decisions", [])
    for i, decision in enumerate(decisions):
        start = decision.get("t_ns")
        choice = decision.get("selected")
        if decision.get("status") != "accepted" or not start or not choice:
            continue
        stop = decisions[i + 1].get("t_ns") if i + 1 < len(decisions) else float("inf")
        names = choice if isinstance(choice, list) else [choice]
        attempts = [
            a for a in report.get("attempts", []) if stop and start <= (a.get("started_ns") or 0) < stop
        ]
        if not attempts or [a.get("skill") for a in attempts] != names[: len(attempts)]:
            continue
        refs[decision["id"]] = (choice, [attempt_ref(a) for a in attempts])
    return refs
