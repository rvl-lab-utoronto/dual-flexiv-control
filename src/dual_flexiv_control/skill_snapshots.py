"""Saved copies of one task's skill bank, and starting that task over.

A task's skill bank is everything the skill loop has learned for one rig and
launch profile: the saved skills with every revision, the agent's notes, the
reviewed runs and the simulation projects. It lives in two SQLite files under
``<runtime>/agent/designs``, in rows keyed by the profile's scope digest, next
to the rows of other tasks.

A snapshot is a folder ``<runtime>/agent/snapshots/<id>``:

``snapshot.json``
    What it is: label, note, task, when, what it holds, the platform commit and
    the digests of the operator prompts in force. The index is these files.
``designs.sqlite3``, ``simulations.sqlite3``
    This task's rows only, in the live schema, so a ``DesignStore`` opens them.
``skills/``
    The newest revision of each skill as a file, to read.
``system_prompt.txt``, ``reviewer_prompt.txt``
    The prompts the loop ran under.

``save`` copies, ``start_fresh`` saves and then empties the task's rows, and
``restore`` saves what is there and puts a snapshot back. Nothing is removed
from the live store unless a snapshot with the same content exists.

    python -m dual_flexiv_control.skill_snapshots --server http://127.0.0.1:28100 list
    python -m dual_flexiv_control.skill_snapshots --server ... save <profile> --label "loop A"
    python -m dual_flexiv_control.skill_snapshots --server ... fresh <profile> --label "loop A"
    python -m dual_flexiv_control.skill_snapshots --server ... restore <snapshot id>

The skill server names the scope of a profile (``/profiles/<profile>/scope``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from .review_status import private_directory, write_json

STORES = ("designs.sqlite3", "simulations.sqlite3")
PROMPTS = ("system_prompt.txt", "reviewer_prompt.txt")
# A queue of simulation-coder jobs, not something the loop has learned.
_NOT_BANK = {"jobs"}
_ID = re.compile(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}")
_FILE_NAME = re.compile(r"[A-Za-z0-9_]{1,80}")
_REVIEWING = {"reviewing", "waiting"}
_REPO = Path(__file__).resolve().parents[2]


class Refused(ValueError):
    """The request is understood and will not be done; the message says why."""


def _open(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    # Always a URI, so that another store file can be attached read-only.
    db = sqlite3.connect(path.absolute().as_uri() + ("?mode=ro" if read_only else ""), uri=True, timeout=5,
                         isolation_level=None)
    db.row_factory = sqlite3.Row
    return db


def _tables(db: sqlite3.Connection, schema: str = "main") -> dict[str, dict]:
    """Every table of the bank in ``schema`` that keeps rows per scope: its columns and how it is made."""
    found = {}
    for name, sql in db.execute(f"SELECT name, sql FROM {schema}.sqlite_master WHERE type='table'").fetchall():
        columns = [row["name"] for row in db.execute(f"PRAGMA {schema}.table_info({json.dumps(name)})")]
        if "scope" in columns and name not in _NOT_BANK:
            indexes = [row["sql"] for row in db.execute(
                f"SELECT sql FROM {schema}.sqlite_master WHERE type='index' AND tbl_name=? AND sql IS NOT NULL",
                (name,))]
            found[name] = {"columns": columns, "sql": sql, "indexes": indexes}
    return found


def _digest(db: sqlite3.Connection, scope: bytes, schema: str = "main") -> tuple[str, dict[str, int]]:
    """A digest of every row of this scope, and how many rows each table holds."""
    total, counts = hashlib.sha256(), {}
    for name, table in sorted(_tables(db, schema).items()):
        columns = sorted(column for column in table["columns"] if column != "scope")
        listed = ", ".join(json.dumps(column) for column in columns)
        rows = db.execute(f"SELECT {listed} FROM {schema}.{json.dumps(name)} WHERE scope=? ORDER BY {listed}", (scope,))
        counts[name] = 0
        for row in rows:
            counts[name] += 1
            values = [value.hex() if isinstance(value, bytes) else value for value in row]
            total.update(json.dumps([name, columns, values], ensure_ascii=False).encode())
    return total.hexdigest(), counts


def contents(folder: Path, scope: bytes) -> dict:
    """What one scope holds in the store files under ``folder``. Reads only."""
    result = {"skills": {}, "notes": 0, "runs": [], "simulations": {}, "rows": {}, "digests": {}}
    for store in STORES:
        path = Path(folder) / store
        if not path.is_file():
            continue
        with closing(_open(path, read_only=True)) as db:
            db.execute("BEGIN")
            digest, counts = _digest(db, scope)
            tables = _tables(db)
            if sum(counts.values()):
                result["digests"][store] = digest
                result["rows"].update({name: count for name, count in counts.items() if count})
            if "designs" in tables:
                for row in db.execute("""
                        SELECT name, revision, summary, digest, source IS NULL AS composed,
                               (SELECT count(*) FROM designs AS d WHERE d.scope=designs.scope AND d.name=designs.name)
                                   AS revisions
                        FROM designs WHERE scope=? AND revision=(
                            SELECT max(revision) FROM designs AS d WHERE d.scope=designs.scope AND d.name=designs.name)
                        ORDER BY name""", (scope,)):
                    result["skills"][row["name"]] = {
                        "revision": row["revision"], "revisions": row["revisions"], "summary": row["summary"],
                        "digest": row["digest"], "kind": "steps" if row["composed"] else "source"}
            if "memories" in tables:
                result["notes"] = db.execute("SELECT count(*) FROM memories WHERE scope=?", (scope,)).fetchone()[0]
            if "experiments" in tables:
                for row in db.execute("SELECT launch_id, ended, episode, scores FROM experiments WHERE scope=? "
                                      "ORDER BY ended, launch_id", (scope,)):
                    try:
                        scores = json.loads(row["scores"]) if row["scores"] else None
                    except ValueError:
                        scores = None
                    result["runs"].append({"launch_id": row["launch_id"], "ended": row["ended"],
                                           "episode": row["episode"], "scores": scores})
            if "simulations" in tables:
                for row in db.execute("SELECT name, max(revision) AS revision FROM simulations WHERE scope=? "
                                      "GROUP BY name ORDER BY name", (scope,)):
                    result["simulations"][row["name"]] = row["revision"]
    result["digest"] = hashlib.sha256(json.dumps(result["digests"], sort_keys=True).encode()).hexdigest() \
        if result["digests"] else None
    return result


def _root(runtime: Path) -> Path:
    return private_directory(private_directory(Path(runtime) / "agent") / "snapshots")


def listing(runtime: Path) -> list[dict]:
    """Every snapshot under this runtime, newest first. The index is the snapshots' own files."""
    root = Path(runtime) / "agent" / "snapshots"
    found = []
    for path in root.glob("*/snapshot.json") if root.is_dir() else ():
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(item, dict) and item.get("id") == path.parent.name and _ID.fullmatch(item["id"]):
            found.append({**item, "folder": str(path.parent)})
    return sorted(found, key=lambda item: (item.get("created_at") or 0, item["id"]), reverse=True)


def saved_as(runtime: Path, scope: bytes, digest: str | None) -> dict | None:
    """The newest snapshot holding exactly this content for this scope."""
    if digest is None:
        return None
    return next((item for item in listing(runtime)
                 if item.get("scope_sha256") == scope.hex() and item.get("digest") == digest), None)


def _commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _fill(db: sqlite3.Connection, scope: bytes) -> None:
    """Insert one scope's rows from the attached store ``source``, inside the caller's transaction."""
    there, here = _tables(db, "source"), _tables(db)
    for name, table in there.items():
        if name not in here:
            db.execute(table["sql"])
            for index in table["indexes"]:
                db.execute(index)
            here[name] = table
        missing = set(table["columns"]) - set(here[name]["columns"])
        if missing:
            raise Refused(f"the live store has no column {sorted(missing)[0]!r} in {name}; "
                          "this snapshot is from a newer platform")
        listed = ", ".join(json.dumps(column) for column in table["columns"])
        db.execute(f"INSERT INTO main.{json.dumps(name)} ({listed}) "
                   f"SELECT {listed} FROM source.{json.dumps(name)} WHERE scope=?", (scope,))


def _swap(path: Path, scope: bytes, expected: str | None, source: Path | None) -> dict[str, int]:
    """In one transaction on the store file ``path``: remove this scope's rows, then insert those of ``source``.

    Rows are removed only when they are the ones a snapshot holds: their digest
    must be ``expected``. Returns how many rows each table lost.
    """
    with closing(_open(path)) as db:
        if source is not None:
            db.execute("ATTACH DATABASE ? AS source", (source.absolute().as_uri() + "?mode=ro",))
        db.execute("BEGIN IMMEDIATE")
        try:
            digest, counts = _digest(db, scope)
            if sum(counts.values()) and digest != expected:
                raise Refused("the live bank changed while it was being saved; try again")
            for name in counts:
                db.execute(f"DELETE FROM main.{json.dumps(name)} WHERE scope=?", (scope,))
            if source is not None:
                _fill(db, scope)
            db.execute("COMMIT")
        except BaseException:
            db.execute("ROLLBACK")
            raise
    return {name: count for name, count in counts.items() if count}


def save(runtime: Path, scope_fields: dict, scope: bytes, *, label: str, note: str = "", reason: str = "saved",
         source: Path | None = None) -> dict:
    """Copy this scope's bank into a new snapshot under ``runtime``. ``source`` is another runtime to copy from."""
    label, note = (label or "").strip(), (note or "").strip()
    if not label:
        raise Refused("a snapshot needs a label")
    origin = Path(source) if source else Path(runtime)
    if contents(origin / "agent/designs", scope)["digest"] is None:
        raise Refused("this task has nothing saved to copy")
    root = _root(runtime)
    now = time.time()
    ident = time.strftime("%Y%m%d-%H%M%S", time.localtime(now)) + "-" + secrets.token_hex(2)
    work = root / f".{ident}.tmp"
    work.mkdir(mode=0o700)
    try:
        for store in STORES:
            if (origin / "agent/designs" / store).is_file():
                _swap(work / store, scope, None, origin / "agent/designs" / store)
                (work / store).chmod(0o600)
        held = contents(work, scope)
        if held["digest"] is None:
            raise Refused("this task has nothing saved to copy")
        (work / "skills").mkdir(mode=0o700)
        with closing(_open(work / "designs.sqlite3", read_only=True)) as db:
            for name, skill in held["skills"].items():
                if not _FILE_NAME.fullmatch(name):
                    continue
                row = db.execute("SELECT source, steps FROM designs WHERE scope=? AND name=? AND revision=?",
                                 (scope, name, skill["revision"])).fetchone()
                suffix, text = (".py", row["source"]) if row["source"] is not None else (".json", row["steps"])
                (work / "skills" / f"{name}.r{skill['revision']}{suffix}").write_text(text, encoding="utf-8")
        prompts = {}
        for name in PROMPTS:
            path = origin / "agent" / name
            if path.is_file():
                data = path.read_bytes()
                (work / name).write_bytes(data)
                (work / name).chmod(0o600)
                prompts[name] = hashlib.sha256(data).hexdigest()
        meta = {"id": ident, "label": label, "note": note, "reason": reason, "created_at": now,
                "profile": scope_fields.get("profile"), "task": scope_fields.get("task"), "scope": scope_fields,
                "scope_sha256": scope.hex(), "platform_commit": _commit(), "prompts": prompts,
                "source_runtime": str(origin.resolve()) if source else None, **held}
        write_json(work / "snapshot.json", meta)
        (work / "snapshot.json").chmod(0o600)
        work.rename(root / ident)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {**meta, "folder": str(root / ident)}


def reviewing(runtime: Path, profile: str) -> list[str]:
    """Launches of this profile whose review is still under way; its notes would land in whatever is live then."""
    found = []
    for path in (Path(runtime) / "agent" / "reflections").glob("*/status.json"):
        try:
            if json.loads(path.read_text()).get("status") not in _REVIEWING:
                continue
            report = json.loads((Path(runtime) / "skill_runs" / path.parent.name / "report.json").read_text())
        except (OSError, ValueError, AttributeError):
            continue
        if report.get("profile") == profile:
            found.append(path.parent.name)
    return found


def _replace(runtime: Path, scope: bytes, expected: dict, snapshot: Path | None) -> dict[str, int]:
    """Empty this scope in the live store, then fill it from the snapshot folder if one is given.

    ``expected`` is the per-file digest of what a snapshot already holds; see ``_swap``.
    """
    folder = private_directory(Path(runtime) / "agent" / "designs")
    removed = {}
    for store in STORES:
        source = snapshot / store if snapshot is not None and (snapshot / store).is_file() else None
        if source is not None or (folder / store).is_file():
            removed.update(_swap(folder / store, scope, expected.get(store), source))
    return removed


def _keep(runtime: Path, scope_fields: dict, scope: bytes, *, label: str, note: str, reason: str) -> dict | None:
    """Make sure what is live is in a snapshot; the snapshot, or None when the task has nothing saved."""
    held = contents(Path(runtime) / "agent/designs", scope)
    if held["digest"] is None:
        return None
    return saved_as(runtime, scope, held["digest"]) or save(runtime, scope_fields, scope, label=label, note=note,
                                                            reason=reason)


def start_fresh(runtime: Path, scope_fields: dict, scope: bytes, *, label: str, note: str = "") -> dict:
    """Save this task's bank, then empty it. Other tasks' rows stay."""
    profile = scope_fields.get("profile")
    busy = reviewing(runtime, profile)
    if busy:
        raise Refused(f"a review of run {busy[0][:8]} is still under way; its notes would land in the new bank")
    kept = _keep(runtime, scope_fields, scope, label=label, note=note, reason="before starting fresh")
    if kept is None:
        raise Refused("this task has nothing saved; it is already fresh")
    removed = _replace(runtime, scope, kept["digests"], None)
    return {"snapshot": kept, "removed": removed}


def restore(runtime: Path, ident: str, scope_fields: dict, scope: bytes) -> dict:
    """Put a snapshot back as this task's live bank, after saving what is there now."""
    chosen = next((item for item in listing(runtime) if item["id"] == ident), None)
    if chosen is None:
        raise Refused(f"no snapshot {ident!r}")
    if chosen.get("scope_sha256") != scope.hex():
        raise Refused("this snapshot was saved for a different rig, profile, arm or camera set than the task has now")
    busy = reviewing(runtime, scope_fields.get("profile"))
    if busy:
        raise Refused(f"a review of run {busy[0][:8]} is still under way; its notes would land in the restored bank")
    if contents(Path(runtime) / "agent/designs", scope)["digest"] == chosen.get("digest"):
        raise Refused("the live bank already holds exactly this snapshot")
    kept = _keep(runtime, scope_fields, scope, label=f"before restoring {chosen.get('label') or ident}", note="",
                 reason=f"before restoring {ident}")
    _replace(runtime, scope, kept["digests"] if kept else {}, Path(chosen["folder"]))
    return {"snapshot": chosen, "kept": kept}


# -- command line --------------------------------------------------------------------------


def server_scope(server: str, profile: str) -> tuple[dict, bytes, str | None]:
    """The scope the skill server keys this profile's bank by, and the profile that is running now."""
    from urllib.error import HTTPError, URLError
    from urllib.parse import quote
    from urllib.request import urlopen

    def get(path):
        try:
            with urlopen(server + path, timeout=5) as reply:
                return json.loads(reply.read())
        except HTTPError as exc:
            try:
                message = json.loads(exc.read()).get("error")
            except (OSError, ValueError, AttributeError):
                message = str(exc)
            raise Refused(f"the skill server refused {path}: {message}") from None
        except (URLError, OSError, ValueError) as exc:
            raise Refused(f"cannot reach the skill server at {server}: {exc}") from None

    body = get("/profiles/" + quote(profile, safe="") + "/scope")
    current = (get("/status").get("current") or {}).get("profile")
    return body["scope"], bytes.fromhex(body["scope_sha256"]), current


def _line(item: dict) -> str:
    skills = ", ".join(f"{name} r{skill['revision']}" for name, skill in item["skills"].items()) or "no skills"
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item["created_at"]))
    return (f"{item['id']}  {when}  {item.get('profile')}  {item['label']!r}: {skills}; "
            f"{item['notes']} notes, {len(item['runs'])} reviewed runs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skill_snapshots", description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", type=Path, default=Path(os.environ.get("DFC_RUNTIME_DIR") or "runtime"))
    parser.add_argument("--server", default="http://127.0.0.1:28100", help="the skill server, for a profile's scope")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every snapshot, newest first")
    for name, text in (("save", "copy a task's bank into a snapshot"),
                       ("fresh", "save a task's bank, then empty it")):
        command = commands.add_parser(name, help=text)
        command.add_argument("profile")
        command.add_argument("--label", required=True)
        command.add_argument("--note", default="")
    commands.choices["save"].add_argument("--from", dest="source", type=Path,
                                          help="another runtime to copy this task's bank from")
    commands.add_parser("restore", help="put a snapshot back, after saving what is live").add_argument("id")
    args = parser.parse_args(argv)
    runtime = args.runtime.resolve()
    try:
        if args.command == "list":
            print("\n".join(map(_line, listing(runtime))) or "no snapshots")
            return 0
        if args.command == "restore":
            chosen = next((item for item in listing(runtime) if item["id"] == args.id), None)
            if chosen is None:
                raise Refused(f"no snapshot {args.id!r}")
            profile = chosen["profile"]
        else:
            profile = args.profile
        fields, scope, running = server_scope(args.server, profile)
        if args.command == "save":
            print("saved", _line(save(runtime, fields, scope, label=args.label, note=args.note, source=args.source)))
            return 0
        if running == profile:
            raise Refused(f"{profile} is running; stop the run first")
        if args.command == "fresh":
            done = start_fresh(runtime, fields, scope, label=args.label, note=args.note)
            print("saved as", _line(done["snapshot"]))
            print("removed", done["removed"])
        else:
            done = restore(runtime, args.id, fields, scope)
            print("restored", _line(done["snapshot"]))
            if done["kept"]:
                print("what was live is", _line(done["kept"]))
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
