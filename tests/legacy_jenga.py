"""Run the retired wooden policy's regressions on its last source pair.

Read pinned objects without checking them out into the live catalog. Shallow clones
can still run the current policy tests without the historical source.
"""

import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from dual_flexiv_control.policy import code

SKILLS = "aae03f5e43235e10150091d0c94db1e727a19f35"
PLATFORM = "ea3c31171bf0c8d057cf7c60c83686fa83f08fe5"


@lru_cache(maxsize=None)
def _source(repo, revision, path):
    command = ["git", "-C", str(repo)]
    if subprocess.run([*command, "cat-file", "-e", revision], capture_output=True).returncode:
        pytest.skip(f"requires archived {repo.name} revision {revision}", allow_module_level=True)
    return subprocess.check_output([*command, "show", f"{revision}:{path}"], text=True)


def program(name):
    return _source(Path(__file__).resolve().parents[1], PLATFORM,
                   f"src/dual_flexiv_control/policy/programs/{name}.py")


def skill(name):
    return _source(code.SKILLS_DIR.parent, SKILLS, f"skills/{name}.py")


def load_skill_library():
    library = code.SkillLibrary(load=False)
    for name in ("geometry", "grasp", "motion", "perception", "jenga", "jenga_reset",
                 "jenga_rounds", "jenga_sweep"):
        library.add_source(skill(name), f"skills/{name}.py")
    return library


def compile_program(source, filename="<legacy wooden program>"):
    return code.compile_program(source, filename, skills=load_skill_library())
