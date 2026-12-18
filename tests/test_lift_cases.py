"""The frozen Jenga lift suite must catch an always-retained policy."""

import json
import runpy
from pathlib import Path

import pytest

from dual_flexiv_control.policy.code import SkillLibrary
from legacy_jenga import skill

SUITE = Path(__file__).resolve().parents[1] / "examples" / "refinement" / "jenga_lift"
CASES = json.loads((SUITE / "cases.json").read_text())
decide = runpy.run_path(str(SUITE / "probe.py"))["decide"]


@pytest.fixture(scope="module")
def sweep():
    return skill("jenga_sweep")


def evaluate(source):
    skills = SkillLibrary(load=False)
    skills.add_source(source, "skills/jenga_sweep.py")
    return {case["id"]: decide(skills, case) for case in CASES}


def test_archived_lift_branch(sweep):
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert evaluate(sweep) == {case["id"]: case["expected"] for case in CASES}


def test_always_retained_fails_every_protected_loss(sweep):
    assert sweep.count("if gone:") == 1
    result = evaluate(sweep.replace("if gone:", "if False:"))
    regressions = {case["id"] for case in CASES
                   if case["protected"] and result[case["id"]] != case["expected"]}
    assert regressions == {
        "lost", "force-lost-width-held", "force-missing-width-lost", "stale-force-width-lost",
    }
    assert result["both-stale"] == result["both-missing"] == "unknown"


def test_a_moved_branch_cannot_pass_silently(sweep):
    with pytest.raises(ValueError, match="unsupported"):
        evaluate(sweep.replace('finish("dropped",', 'finish("lost",'))
