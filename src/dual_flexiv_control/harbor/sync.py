"""Reconcile private ATIF archives after DFC has saved a launch. No live session access."""

import fcntl
import hashlib
import json
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

from ..review_status import LAUNCH_ID, private_directory, write_json
from . import verifier
from .cli import write_bundle


def _stamp(path):
    try:
        stat = path.lstat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def _fingerprint(paths):
    return hashlib.sha256(json.dumps([_stamp(p) for p in paths]).encode()).hexdigest().encode()


def _update(runtime, datasets, out, report_path, transcript, dataset_stamp):
    launch = report_path.parent.name
    review = runtime / "agent/reflections" / launch
    paths = [
        report_path,
        transcript,
        Path(str(transcript) + "-wal"),
        review / "status.json",
        review / "review.json",
        review / "evidence.json",
    ]
    # The producer saves the report, episode index and review independently.
    # A later change to any of them can complete a previously ungraded ZIP.
    owner = f"dfc-auto-v1:{launch}:".encode()
    stamp = owner + _fingerprint(paths)
    target = out / f"{launch}.zip"
    if target.is_symlink():
        raise ValueError("symlink at archive path")
    if target.exists():
        with ZipFile(target) as previous:
            if not previous.comment.startswith(owner):
                raise ValueError("refusing to replace an unmanaged archive")
            if previous.comment == stamp or previous.comment == stamp + dataset_stamp():
                return
    report = verifier.launch_report(runtime, launch)
    if not report.get("decisions"):
        return
    before = dataset_stamp()
    episode = verifier.recording(datasets, report) if datasets.is_dir() else None
    with tempfile.TemporaryDirectory(dir=out) as staging:
        root = Path(staging)
        bundle = root / "bundle"
        bundle.mkdir()
        write_bundle(bundle, runtime, report, episode)
        archive = root / "archive.zip"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
            # Once a recording is linked, unrelated future episodes in the
            # same dataset shouldn't force an export of every past transcript.
            z.comment = stamp if episode else stamp + before
            for item in sorted(bundle.rglob("*")):
                if item.is_file():
                    z.write(item, item.relative_to(bundle))
        archive.chmod(0o600)
        archive.replace(target)
    print(target)


def sync(runtime, datasets, out):
    """Start with the newest recorded transcript, then catch up across timer restarts."""
    private_directory(out)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = time.time_ns()
        launches = []
        for folder in (runtime / "skill_runs").glob("*"):
            if not LAUNCH_ID.fullmatch(folder.name) or folder.is_symlink():
                continue
            path = folder / "report.json"
            db = runtime / "agent/transcripts" / (folder.name + ".sqlite3")
            if path.is_file() and db.is_file() and not db.is_symlink():
                launches.append((path.stat().st_mtime_ns, path, db))
        marker = out / ".start.json"
        if not marker.exists():
            write_json(marker, {"since_ns": max((t for t, _, _ in launches), default=now)})
        since = verifier.read(marker)["since_ns"]
        index_stamp = None

        def dataset_stamp():
            nonlocal index_stamp
            if index_stamp is None:
                index_stamp = _fingerprint(sorted(datasets.glob("**/meta/dfc.json")))
            return index_stamp

        failed = False
        for modified, path, db in sorted(launches):
            if modified < since:
                continue
            try:
                _update(runtime, datasets, out, path, db, dataset_stamp)
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, BadZipFile) as exc:
                print(f"Harbor export failed for {path.parent.name}: {exc}", file=sys.stderr)
                failed = True
        return int(failed)
