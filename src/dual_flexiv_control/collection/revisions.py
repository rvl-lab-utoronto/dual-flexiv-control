"""Local source revisions sampled once when a recording run starts."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata, util
import json
import os
from pathlib import Path
import re
import subprocess


_COMMIT = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def _checkout(path: str | Path, *, parents: int = 0) -> dict:
    """Inspect only the expected checkout, including linked Git worktrees."""
    unknown = {"commit": None, "dirty": None}
    try:
        source = Path(path).expanduser().resolve(strict=True)
        # FACTR runs from a subdirectory. Python packages can live in src/.
        # Never climb out of a wheel installation into its host project.
        for root in (source, *source.parents[:parents]):
            if root == Path.home() or root.name in {"site-packages", "dist-packages"}:
                return unknown
            if (root / ".git").exists():
                break
        else:
            return unknown

        # One local, time-bounded query. Ignore Git environment overrides
        # inherited from a launcher, and never write to the checkout's index.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
        result = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain=v2", "--branch",
             "--no-ahead-behind", "--untracked-files=normal"],
            cwd=root, env=env, capture_output=True, check=True, timeout=1,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return unknown
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith(b"# branch.oid "):
            commit = line.removeprefix(b"# branch.oid ").decode("ascii", "replace")
            if _COMMIT.fullmatch(commit):
                return {"commit": commit, "dirty": any(not s.startswith(b"# ") for s in lines)}
    return unknown


def _package(name: str) -> dict:
    """Prefer the checkout providing the import, then installed VCS metadata."""
    revision = {"commit": None, "dirty": None, "version": None}
    try:
        spec = util.find_spec(name.replace("-", "_"))
        if spec and spec.origin:
            revision.update(_checkout(Path(spec.origin).parent, parents=2))
        dist = metadata.distribution(name)
        revision["version"] = dist.version
        if revision["commit"] is None:
            # PEP 610 can identify a Git install with no local source tree.
            # Never copy the URL, which can contain private paths or credentials.
            source = json.loads(dist.read_text("direct_url.json") or "{}")
            vcs = source.get("vcs_info", {})
            commit = vcs.get("commit_id")
            if vcs.get("vcs") == "git" and isinstance(commit, str) and _COMMIT.fullmatch(commit):
                revision["commit"] = commit
    except (ImportError, OSError, ValueError, AttributeError, TypeError):
        pass
    return revision


def recording_revisions(
    *,
    factr_workdir: str | Path | None = None,
    repository_paths: Mapping[str, str | Path] | None = None,
) -> dict:
    """Get revision IDs without importing the optional recording dependencies.

    Extra repositories are explicitly named checkout roots. Missing Git, an
    inaccessible checkout, or a wheel without Git provenance yield null fields.
    """
    revisions = {
        name: _package(name) for name in ("dual-flexiv-control", "lerobot", "flexivrdk")
    }
    if factr_workdir:
        revisions["FACTR-Server"] = _checkout(factr_workdir, parents=1)
    for name, path in (repository_paths or {}).items():
        if name not in revisions and re.fullmatch(r"[\w.-]+", name):
            revisions[name] = _checkout(path) if path else {"commit": None, "dirty": None}
    return revisions
