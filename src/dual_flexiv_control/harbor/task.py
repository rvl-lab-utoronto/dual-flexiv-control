"""Materialize the portable decision benchmark from the reviewed DFC fixtures."""

import hashlib
import json
import shutil
import tomllib
from pathlib import Path

from ..refine import _cases

ROOT = Path(__file__).resolve().parents[3]
NAME = "jenga-reset-decision"
PACKAGED = Path(__file__).with_name("templates")
if PACKAGED.is_dir():
    TEMPLATE = PACKAGED / NAME
    CASES = PACKAGED / "cases.json"
else:
    TEMPLATE = ROOT / "benchmarks/tasks" / NAME
    CASES = ROOT / "examples/refinement/wood_reset/cases.json"


def export_task(out: Path):
    """Copy only the task contract, never a workspace, image cache or previous run."""
    raw = CASES.read_bytes()
    cases = _cases(raw)
    public, labels = [], {}
    for index, case in enumerate(cases, 1):
        # Even the original human-readable IDs (e.g. 'complete') can leak the answer.
        key = f"scene-{index:02d}"
        public.append(
            {"id": key, "layers": case["layers"], "empty": case["empty"], "hidden": case.get("hidden", [])}
        )
        if case["expected"] not in ("built", "incomplete"):
            raise ValueError("unrecognized reset decision")
        labels[key] = case["expected"]
    for rel in (
        "instruction.md",
        "environment/Dockerfile",
        "solution/solve.sh",
        "tests/test.sh",
        "tests/verify.py",
    ):
        target = out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(TEMPLATE / rel, target)
    config = (TEMPLATE / "task.toml").read_text()
    old = tomllib.loads(config)["metadata"]["fixture_sha256"]
    (out / "task.toml").write_text(config.replace(old, hashlib.sha256(raw).hexdigest()))
    for rel, data in (("environment/scenes.json", public), ("tests/expected.json", labels)):
        (out / rel).write_text(json.dumps(data, indent=2) + "\n")
