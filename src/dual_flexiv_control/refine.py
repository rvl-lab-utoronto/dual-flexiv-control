"""Compare frozen skill snapshots on a reviewed decision probe inside Docker."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path


def _git(repo, *args):
    result = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args],
                            capture_output=True, timeout=15)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def _skill(name):
    if not name.endswith(".py") or name.startswith("_"):
        return False
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.py", name):
        raise ValueError(f"unsupported skill name {name!r}")
    return True


def _committed(repo, revision):
    """Read git objects directly. Avoid checkout, filters and execution on the host."""
    commit = _git(repo, "rev-parse", "--verify", "--end-of-options",
                  f"{revision}^{{commit}}").decode().strip()
    files = {}
    for record in _git(repo, "ls-tree", "-z", f"{commit}:skills").split(b"\0"):
        if not record:
            continue
        header, name = record.decode().split("\t", 1)
        if not _skill(name):
            continue
        mode, _, blob = header.split()
        if mode not in ("100644", "100755"):
            raise ValueError(f"{name} must be a regular file")
        files["skills/" + name] = _git(repo, "cat-file", "blob", blob)
    return commit, files


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file at {path}")
    return path.read_bytes()


def _diff(original, candidate):
    lines = []
    for key in sorted(original.keys() | candidate.keys()):
        for line in difflib.unified_diff(
            original.get(key, b"").decode().splitlines(keepends=True),
            candidate.get(key, b"").decode().splitlines(keepends=True),
            fromfile="a/" + key if key in original else "/dev/null",
            tofile="b/" + key if key in candidate else "/dev/null",
        ):
            lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(lines)


def _freeze(folder, files):
    hashes = {}
    for key, raw in files.items():
        path = folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(raw)
        hashes[key] = hashlib.sha256(raw).hexdigest()
    return hashes


def _cases(data):
    cases = json.loads(data)
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases.json must be a nonempty list")
    seen = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get("protected"), bool)
                or not all(isinstance(case.get(k), str) and case[k].strip()
                           for k in ("id", "expected"))):
            raise ValueError("each case needs id and expected strings and a protected boolean")
        if case["id"] in seen:
            raise ValueError(f"duplicate case ID {case['id']!r}")
        seen.add(case["id"])
    return cases


def _run(image, files, timeout_s):
    from dual_flexiv_control.sandbox import offline

    return offline(image, files, "probe", timeout_s)


def _score(cases, results):
    rows = []
    fixes, regressions, uncertain = [], [], []
    for case in cases:
        key, expected = case["id"], case["expected"]
        actual = {version: output[key] for version, output in results.items()}
        base, candidate = actual["baseline"], actual["candidate"]
        before, after = base == expected, candidate == expected
        rows.append({"id": key, "source": case.get("source"), "protected": case["protected"],
                     "expected": expected, **actual, "changed": base != candidate,
                     "baseline_pass": before, "candidate_pass": after})
        if before and not after:
            regressions.append(key)
        if not before and after:
            fixes.append(key)
        if expected != "unknown" and "unknown" in (base, candidate):
            uncertain.append(key)

    protected = [row["id"] for row in rows if row["protected"] and not row["candidate_pass"]]
    if regressions or protected:
        recommendation = "keep_baseline"
        next_step = "Resolve the failing cases and repeat the offline comparison."
    elif uncertain or (fixes and all(row["expected"] == "unknown" for row in rows
                                     if row["id"] in fixes)):
        recommendation = "collect_evidence"
        next_step = "Recover the missing decision inputs and recheck the uncertain cases."
    elif fixes:
        recommendation = "controlled_comparison"
        next_step = ("Review the labels and diff. Compare reviewed revisions in matched, "
                     "operator-started trials with independent scoring and a fixed trial budget.")
    else:
        recommendation = "keep_baseline"
        next_step = "No new passing cases. Retain the decision probe for regression tests."
    return {"cases": rows, "fixes": fixes, "regressions": regressions, "uncertain": uncertain,
            "protected_failures": protected, "recommendation": recommendation,
            "next_step": next_step}


def _compare(args, argv):
    if not args.hypothesis.strip() or not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        raise ValueError("a nonempty hypothesis and a finite positive timeout are required")
    baseline, candidate, suite, out = (p.expanduser().resolve() for p in
                                      (args.baseline, args.candidate, args.suite, args.out))
    if (candidate.is_relative_to(baseline) or baseline.is_relative_to(candidate)
            or (candidate / "skills").is_symlink()):
        raise ValueError("use a separate candidate checkout with its own skills/ directory")
    if any(out.is_relative_to(root) for root in (baseline, candidate, suite)):
        raise ValueError("choose an output directory outside the input trees")
    versions, commits = {}, {}
    if args.history_revision:
        commits["history"], versions["history"] = _committed(baseline, args.history_revision)
    commits["baseline"], versions["baseline"] = _committed(baseline, args.revision)
    versions["candidate"] = {"skills/" + path.name: _read(path)
                             for path in sorted((candidate / "skills").iterdir())
                             if _skill(path.name)}
    if not all(versions.values()):
        raise ValueError("every skill snapshot must include at least one public *.py file")
    shared = {name: _read(suite / name) for name in ("probe.py", "cases.json")}
    cases = _cases(shared["cases.json"])
    # Keep scoring labels on the host. Both workers get the exact same frozen inputs.
    inputs = [{k: v for k, v in case.items() if k not in ("expected", "protected")}
              for case in cases]
    worker = {**shared, "cases.json": json.dumps(inputs, allow_nan=False).encode()}
    diff = _diff(versions["baseline"], versions["candidate"])
    evidence = _read(args.evidence) if args.evidence else None
    if evidence is not None and not isinstance(json.loads(evidence), dict):
        raise ValueError("--evidence must name a manifest JSON object")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    hashes = {version: _freeze(out / version, files) for version, files in versions.items()}
    hashes["suite"] = _freeze(out / "suite", shared)
    if evidence is not None:
        hashes["evidence"] = _freeze(out, {"evidence.json": evidence})
    (out / "skills.diff").write_text(diff)
    report = {
        "hypothesis": args.hypothesis, "falsifier": args.falsifier,
        "command": shlex.join(["dfc", "refine", *argv]), "cwd": str(Path.cwd()),
        "commits": commits, "rollback": commits["baseline"], "sha256": hashes,
        "image": args.image, "timeout_s": args.timeout_s,
        "evidence": str(args.evidence.resolve()) if evidence is not None else None,
        "limitations": [
            "This test compares decisions on fixed inputs. It cannot establish physical success.",
            "The evidence manifest is provenance only. Probe inputs come from cases.json.",
            "Stop replay at the first changed action or missing observation.",
            "Review fixture labels independently. An unknown outcome is not a successful action.",
        ],
    }
    results = {}
    image = args.image
    for version, files in versions.items():
        try:
            response = _run(image, {**files, **worker}, args.timeout_s)
            actual = response.get("results") if isinstance(response, dict) else None
            if (not isinstance(actual, dict) or set(actual) != {c["id"] for c in cases}
                    or any(not isinstance(v, str) or not v.strip() for v in actual.values())):
                raise ValueError("expected one decision string per case ID")
            digest = response.get("image_id")
            if not isinstance(digest, str) or not digest.startswith("sha256:"):
                raise ValueError("missing worker image ID")
            if results and image != digest:
                raise ValueError("worker image changed during the comparison")
            results[version] = actual
            image = report["image_id"] = digest
        except (RuntimeError, OSError, ValueError, ImportError, subprocess.SubprocessError) as exc:
            report.update(error=f"{version}: {exc}", partial_results=results,
                          recommendation="collect_evidence",
                          next_step="Fix the worker or probe and repeat the same comparison.")
            break
    else:
        report.update(_score(cases, results))
        if not diff and results["candidate"] != results["baseline"]:
            report.update(recommendation="collect_evidence",
                          next_step="Resolve inconsistent decisions for identical source files.")

    replay = ["dfc", "refine", "--baseline", str(baseline), "--revision", commits["baseline"],
              "--candidate", str(out / "candidate"), "--suite", str(out / "suite"),
              "--hypothesis", args.hypothesis, "--image", image,
              "--timeout-s", str(args.timeout_s), "--out", str(out.with_name(out.name + "-replay"))]
    if "history" in commits:
        replay.extend(["--history-revision", commits["history"]])
    if args.falsifier:
        replay.extend(["--falsifier", args.falsifier])
    if evidence is not None:
        replay.extend(["--evidence", str(out / "evidence.json")])
    report["replay_command"] = shlex.join(replay)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dfc refine", description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="served skill git repository")
    parser.add_argument("--revision", default="HEAD", help="committed baseline revision")
    parser.add_argument("--history-revision", help="optional earlier revision from the same repo")
    parser.add_argument("--candidate", type=Path, required=True, help="separate tree with skills/")
    parser.add_argument("--suite", type=Path, required=True, help="folder with cases.json and probe.py")
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--falsifier", help="outcome that would disprove the hypothesis")
    parser.add_argument("--evidence", type=Path, help="optional episodes inspect manifest.json")
    parser.add_argument("--image", default="dfc-policy:local")
    parser.add_argument("--timeout-s", type=float, default=60, help="per worker")
    parser.add_argument("--out", type=Path, required=True)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    try:
        report = _compare(args, argv)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(args.out / "report.json", report["recommendation"])
    if "error" in report:
        print(report["error"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
