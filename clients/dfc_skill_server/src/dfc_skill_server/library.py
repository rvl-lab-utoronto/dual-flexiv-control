"""The skill repository at a commit: what the server loads and what it reports.

Skills are loaded from the commit at ``HEAD`` with ``git show``, never from the
files on disk, so a run always executes code that can be checked out again.
Uncommitted edits make the checkout ``dirty``: reported, never run.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

SKILLS_SUBDIR = "skills"


class LibraryError(RuntimeError):
    """The repository cannot be read (not a git checkout, no commit, a broken file)."""


@dataclass(frozen=True)
class LibraryState:
    """Where the checkout stands: ``HEAD`` and whether skill files differ from it."""

    repo: str
    commit: str
    dirty: bool
    branch: str = ""

    @property
    def short(self) -> str:
        return self.commit[:7]

    def to_json(self) -> dict:
        return {"repo": self.repo, "commit": self.commit, "short": self.short,
                "dirty": self.dirty, "branch": self.branch}


def _git(repo: str | Path, *args: str) -> str:
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LibraryError(f"git {' '.join(args)} failed in {repo}: {exc}") from exc
    if done.returncode != 0:
        raise LibraryError(f"git {' '.join(args)} failed in {repo}: {done.stderr.strip()}")
    return done.stdout


def repo_root(skills_dir: str | Path) -> Path:
    """The repository holding ``skills_dir`` (``~/cijntje-skills/skills`` → ``~/cijntje-skills``)."""
    path = Path(skills_dir).expanduser()
    return Path(_git(path if path.is_dir() else path.parent, "rev-parse", "--show-toplevel").strip())


def state(repo: str | Path) -> LibraryState:
    commit = _git(repo, "rev-parse", "HEAD").strip()
    dirty = bool(_git(repo, "status", "--porcelain", "--", SKILLS_SUBDIR).strip())
    try:
        branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip()
    except LibraryError:
        branch = ""
    return LibraryState(str(Path(repo)), commit, dirty, branch)


def profiles_at(repo: str | Path, commit: str) -> dict:
    """Optional task profiles live alongside the Python files, outside the skill namespace."""
    path = f"{SKILLS_SUBDIR}/profiles.json"
    if not _git(repo, "ls-tree", "--name-only", commit, "--", path).strip():
        return {}
    specs = json.loads(_git(repo, "show", f"{commit}:{path}"))
    if not isinstance(specs, dict):
        raise LibraryError(f"{path} must map profile names to task declarations")
    return specs


def files_at(repo: str | Path, commit: str) -> dict[str, str]:
    """``{path inside the repo: source}`` of every skill file at ``commit``."""
    listing = _git(repo, "ls-tree", "--name-only", f"{commit}:{SKILLS_SUBDIR}")
    out = {}
    for name in sorted(listing.split()):
        if not name.endswith(".py") or name.startswith("_"):
            continue
        path = f"{SKILLS_SUBDIR}/{name}"
        out[path] = _git(repo, "show", f"{commit}:{path}")
    return out


def load_at(repo: str | Path, commit: str):
    """The :class:`SkillLibrary` exactly as it was at ``commit``.

    Each file keeps its real path as its filename, so tracebacks and the
    library digest read the same as a library loaded from that checkout.
    """
    from dual_flexiv_control.policy.code import SkillLibrary

    library = SkillLibrary(Path(repo) / SKILLS_SUBDIR, load=False)
    for path, source in files_at(repo, commit).items():
        library.add_source(source, str(Path(repo) / path))
    return library
