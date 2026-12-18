"""Revision snapshots use the loaded code and configured local checkouts."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from dual_flexiv_control.collection import revisions


@pytest.fixture
def checkout(tmp_path):
    if not shutil.which("git"):
        pytest.skip("requires git")
    root = tmp_path / "checkout"
    root.mkdir()
    git = ["git", "-C", str(root)]
    subprocess.run([*git, "init", "-q"], check=True)
    (root / "file").write_text("committed")
    subprocess.run([*git, "add", "file"], check=True)
    subprocess.run([
        *git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "core.hooksPath=/dev/null", "commit", "--no-gpg-sign", "-qm", "fixture",
    ], check=True)
    return root, subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()


def test_worktree_reports_full_commit_and_dirty_state(checkout, monkeypatch):
    root, commit = checkout
    monkeypatch.setenv("GIT_DIR", str(root / "unrelated"))
    assert revisions._checkout(root) == {"commit": commit, "dirty": False}
    (root / "new").write_text("untracked")
    assert revisions._checkout(root) == {"commit": commit, "dirty": True}
    (root / "new").unlink()
    (root / "file").write_text("modified")
    assert revisions._checkout(root) == {"commit": commit, "dirty": True}


def test_snapshot_uses_only_declared_repositories(checkout, monkeypatch):
    root, commit = checkout
    workdir = root / "FACTR_Teleop"
    workdir.mkdir()
    monkeypatch.setattr(revisions, "_package", lambda name: {"version": "1"})
    assert "FACTR-Server" not in revisions.recording_revisions()
    saved = revisions.recording_revisions(
        factr_workdir=workdir,
        repository_paths={
            "depth": root,
            "subdir": workdir,
            "missing": root / "missing",
            "lerobot": root,
            str(root): root,
        },
    )
    assert saved["depth"] == saved["FACTR-Server"] == {"commit": commit, "dirty": False}
    assert saved["missing"] == saved["subdir"] == {"commit": None, "dirty": None}
    assert saved["lerobot"] == {"version": "1"}
    assert str(root) not in json.dumps(saved)


def test_wheel_does_not_inherit_enclosing_repo_and_never_saves_install_url(checkout, monkeypatch):
    root, _ = checkout
    wheel = root / "site-packages" / "demo"
    wheel.mkdir(parents=True)
    spec = SimpleNamespace(origin=str(wheel / "__init__.py"))
    dist = SimpleNamespace(version="1.2", read_text=lambda name: None)
    monkeypatch.setattr(revisions.util, "find_spec", lambda name: spec)
    monkeypatch.setattr(revisions.metadata, "distribution", lambda name: dist)
    unknown = {"version": "1.2", "commit": None, "dirty": None}
    assert revisions._package("demo") == unknown
    dist.read_text = lambda name: "broken json"
    assert revisions._package("demo") == unknown
    dist.read_text = lambda name: json.dumps({
        "url": "https://private@example.invalid/demo",
        "vcs_info": {"vcs": "git", "commit_id": "a" * 40},
    })
    assert revisions._package("demo") == {**unknown, "commit": "a" * 40}
    source = root / "src" / "demo"
    source.mkdir(parents=True)
    spec.origin = str(source / "__init__.py")
    assert revisions._package("demo") == {"version": "1.2", **revisions._checkout(root)}


@pytest.mark.parametrize("error", [FileNotFoundError(), subprocess.TimeoutExpired("git", 1)])
def test_git_unavailable_or_slow_is_nonfatal(tmp_path, monkeypatch, error):
    (tmp_path / ".git").mkdir()

    def fail(*args, **kwargs):
        assert 0 < kwargs["timeout"] <= 1
        raise error

    monkeypatch.setattr(revisions.subprocess, "run", fail)
    assert revisions._checkout(tmp_path) == {"commit": None, "dirty": None}
