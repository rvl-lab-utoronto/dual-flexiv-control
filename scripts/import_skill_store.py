#!/usr/bin/env python3
"""One-off: turn the SQLite skill store and its snapshot folders into the git skill store.

Before the git store, a task's saved skills, notes, reviews and simulation
projects were rows of ``<runtime>/agent/designs/{designs,simulations}.sqlite3``
under an opaque scope digest, and a snapshot was a folder holding a copy of
those rows. This writes each of them as a bank of ``bank.git`` (see
``dual_flexiv_control.skill_bank``): one commit per saved revision and per
reviewed run, in the order the reviews imply, and each snapshot folder as a tag.

    scripts/import_skill_store.py --runtime runtime \\
        --assign jenga_layer_bimanual=astra --assign jenga_reset=claude

``--assign task=profile`` names the agent profile whose branch receives a task's
rows; a task without one goes to ``unnamed/<task>``. Nothing old is changed or
removed. A bank that already holds something is refused, so a rerun is safe.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "clients/dfc_skill_server/src"), str(REPO / "clients/dfc_policy_client/src")]

from dfc_skill_server.designs import _review_file  # noqa: E402
from dual_flexiv_control import agent_profiles, skill_bank  # noqa: E402


def _rows(path: Path, table: str, scope: bytes) -> list[dict]:
    if not path.is_file():
        return []
    db = sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return []
        return [dict(row) for row in db.execute(f"SELECT * FROM {table} WHERE scope=?", (scope,))]
    finally:
        db.close()


def read(folder: Path, scope: bytes) -> dict:
    """Everything the old store kept for one scope."""
    designs, projects = folder / "designs.sqlite3", folder / "simulations.sqlite3"
    return {"designs": sorted(_rows(designs, "designs", scope), key=lambda row: (row["name"], row["revision"])),
            "declarations": {(row["name"], row["revision"]): row for row in _rows(designs, "design_declarations", scope)},
            "notes": _rows(designs, "memories", scope), "receipts": _rows(designs, "reflection_receipts", scope),
            "reviews": sorted(_rows(designs, "experiments", scope), key=lambda row: (row["ended"], row["launch_id"])),
            "simulations": sorted(_rows(projects, "simulations", scope), key=lambda row: (row["name"], row["revision"]))}


def write(draft, old: dict) -> dict:
    """Replay one scope's rows into a draft of its bank as commits. The caller holds the store's lock."""
    reviews = [{**row, "skills": json.loads(row["skills"]), "scores": json.loads(row["scores"])} for row in old["reviews"]]
    times = [row["ended"] for row in reviews] + [row["updated_at"] for row in old["notes"] + old["receipts"]]
    last = max(times, default=None)
    # The store never dated a revision. A run that used revision N ended after N was saved, which bounds it.
    seen: dict[tuple, float] = {}
    for row in reviews:
        for skill in row["skills"]:
            if "revision" in skill:
                key = (skill["name"], skill["revision"])
                seen[key] = min(seen.get(key, row["ended"]), row["ended"])
    events, bound = [], {}
    for row in reversed(old["designs"]):
        at = min(filter(None, (seen.get((row["name"], row["revision"])), bound.get(row["name"]), last)), default=None)
        bound[row["name"]] = at
        events.append(((at or 0) - 1, 0, row["name"], row["revision"], "skill", row))
    events += [(row["ended"], 1, row["launch_id"], 0, "review", row) for row in reviews]
    events += [(last or 0, 2, row["name"], row["revision"], "simulation", row) for row in old["simulations"]]
    skills, projects, order = {}, {}, 0
    for at, _, _, _, kind, row in sorted(events, key=lambda event: event[:4]):
        if kind == "skill":
            entry = {"revision": row["revision"], "summary": row["summary"], "digest": row["digest"]}
            if row["steps"] is not None:
                entry["steps"] = json.loads(row["steps"])
            declared = old["declarations"].get((row["name"], row["revision"]))
            if declared:
                entry.update(declaration=json.loads(declared["declaration"]),
                             declaration_revision=declared["authored_revision"])
            skills[row["name"]] = entry
            draft.put("skills.json", skills)
            draft.write(f"skills/{row['name']}.py", row["source"])
            first = row["summary"].strip().splitlines()[0] if row["summary"].strip() else ""
            draft.commit(f"{row['name']} r{row['revision']}" + (f": {first}" if first else ""), when=at or None,
                         trailers=[(skill_bank.SKILL, f"{row['name']} r{row['revision']}"), ("Imported", "sqlite")])
        elif kind == "review":
            item = {key: row[key] for key in ("launch_id", "ended", "episode", "skills", "scores", "review")}
            if row.get("plan"):
                item["plan"] = row["plan"]  # A column of an earlier store. Kept; nothing reads it.
            draft.put(_review_file(row["launch_id"]), item)
            draft.commit(f"Review of run {row['launch_id'][:8]}", when=at, trailers=[("Imported", "sqlite")])
        else:
            files, prefix = json.loads(row["files"]), f"simulations/{row['name']}/"
            for path in draft.paths(prefix):
                if path[len(prefix):] not in files:
                    draft.write(path, None)
            for filename, text in files.items():
                draft.write(prefix + filename, text)
            order += 1
            projects[row["name"]] = {"revision": row["revision"], "summary": row["summary"], "digest": row["digest"],
                                     "order": order}
            draft.put("simulations.json", projects)
            draft.commit(f"Simulation {row['name']} r{row['revision']}: {row['summary'].strip().splitlines()[0]}",
                         when=at or None, trailers=[(skill_bank.SIMULATION, f"{row['name']} r{row['revision']}"),
                                                    ("Imported", "sqlite")])
    if old["notes"]:
        draft.put("notes.json", {row["key"]: {"text": row["text"], "updated_at": row["updated_at"],
                                              "launch_id": row["launch_id"]} for row in old["notes"]})
    if old["receipts"]:
        draft.put("receipts.json", {row["launch_id"]: {"updated_at": row["updated_at"],
                                                       "keys": json.loads(row["keys_json"])} for row in old["receipts"]})
    draft.commit("Notes and review receipts", when=last, trailers=[("Imported", "sqlite")])
    return {key: len(value) for key, value in old.items() if value}


def verify(repo, sha: str, old: dict) -> None:
    """Read everything back from git and compare it with the rows it came from. Raises on any difference."""
    def same(what, new, was):
        if new != was:
            raise RuntimeError(f"{what} differs after the import")

    head = skill_bank.View(repo, sha)
    commits = {value: commit for commit, value in repo.trailers(sha, skill_bank.SKILL)}
    for row in old["designs"]:
        name, at = row["name"], skill_bank.View(repo, commits[f"{row['name']} r{row['revision']}"])
        entry = at.json("skills.json", {})[name]
        same(f"{name} r{row['revision']}", [entry["revision"], entry["summary"], entry["digest"], entry.get("steps"),
                                            at.text(f"skills/{name}.py")],
             [row["revision"], row["summary"], row["digest"], row["steps"] and json.loads(row["steps"]), row["source"]])
        declared = old["declarations"].get((name, row["revision"]))
        same(f"declaration of {name} r{row['revision']}",
             [entry.get("declaration"), entry.get("declaration_revision")],
             [json.loads(declared["declaration"]), declared["authored_revision"]] if declared else [None, None])
    same("the latest skills", {name: entry["revision"] for name, entry in head.json("skills.json", {}).items()},
         {row["name"]: row["revision"] for row in old["designs"]})
    same("notes", head.json("notes.json", {}), {row["key"]: {"text": row["text"], "updated_at": row["updated_at"],
                                                             "launch_id": row["launch_id"]} for row in old["notes"]})
    same("receipts", head.json("receipts.json", {}),
         {row["launch_id"]: {"updated_at": row["updated_at"], "keys": json.loads(row["keys_json"])}
          for row in old["receipts"]})
    same("the reviewed runs", sorted(head.paths("reviews/")), sorted(_review_file(row["launch_id"]) for row in old["reviews"]))
    for row in old["reviews"]:
        new = head.json(_review_file(row["launch_id"]), {})
        same(f"review {row['launch_id'][:8]}", [new.get(key) for key in ("ended", "episode", "skills", "scores", "review")],
             [row["ended"], row["episode"], json.loads(row["skills"]), json.loads(row["scores"]), row["review"]])
    commits = {value: commit for commit, value in repo.trailers(sha, skill_bank.SIMULATION)}
    for row in old["simulations"]:
        at, prefix = skill_bank.View(repo, commits[f"{row['name']} r{row['revision']}"]), f"simulations/{row['name']}/"
        same(f"simulation {row['name']} r{row['revision']}",
             {path[len(prefix):]: data.decode() for path, data in at.many(at.paths(prefix)).items()},
             json.loads(row["files"]))


def bank_of(runtime: Path, old: dict, fields: dict) -> dict | None:
    """Import one scope's rows as the bank of ``fields``; what was written, or None when there was nothing."""
    if not any(old.values()):
        return None
    bank = skill_bank.Bank(runtime / "agent/designs", fields)
    with bank.write() as draft:
        if draft.sha is not None:
            raise skill_bank.Refused(f"{bank.name} already holds something")
        written = write(draft, old)
        verify(bank.repo, draft.sha, old)
        return {"branch": bank.name, **written, "verified": True}


def snapshot(runtime: Path, folder: Path, profile: str | None) -> dict | None:
    """Import a snapshot folder as a tag: its rows as history that no branch points at."""
    meta = json.loads((folder / "snapshot.json").read_text())
    fields = agent_profiles.scoped(meta["scope"], profile)
    bank = skill_bank.Bank(runtime / "agent/designs", fields)
    if any(item.get("imported_from") == meta["id"] for item in skill_bank.listing(runtime)):
        raise skill_bank.Refused(f"snapshot {meta['id']} is already imported")
    old = read(folder, bytes.fromhex(meta["scope_sha256"]))
    with bank.repo.lock():
        bank.repo.init()
        draft = skill_bank.Draft(bank.repo, f"refs/dfc/import/{meta['id']}", None, fields)
        written = write(draft, old)
        verify(bank.repo, draft.sha, old)
        name = skill_bank._tag(bank.repo, bank, draft.sha, label=meta["label"], note=meta.get("note") or "",
                               reason=meta.get("reason") or "saved", origin=folder, source=None,
                               created_at=meta["created_at"], platform_commit=meta.get("platform_commit"),
                               source_runtime=meta.get("source_runtime"), imported_from=meta["id"])
        bank.repo.git("update-ref", "-d", draft.ref)
    return {"tag": name, **written, "verified": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:28100", help="the skill server, for each task's scope")
    parser.add_argument("--assign", action="append", default=[], metavar="TASK=PROFILE")
    parser.add_argument("--tasks", nargs="*", help="task profiles to import; all the server lists by default")
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    assigned = dict(item.split("=", 1) for item in args.assign)
    known = agent_profiles.read(runtime)["profiles"]
    if set(assigned.values()) - set(known):
        parser.error(f"no agent profile {sorted(set(assigned.values()) - set(known))} in {agent_profiles.path(runtime)}")
    from urllib.request import urlopen

    tasks = args.tasks or [item["name"] for item in json.load(urlopen(args.server + "/catalog", timeout=5))["profiles"]]
    try:
        for task in tasks:
            fields, _running = skill_bank.server_scope(args.server, task)
            plain = agent_profiles.scoped(fields, None)
            done = bank_of(runtime, read(runtime / "agent/designs", skill_bank.digest(plain)),
                           agent_profiles.scoped(plain, assigned.get(task)))
            print(task, "->", done or "nothing saved")
        for path in sorted((runtime / "agent/snapshots").glob("*/snapshot.json")):
            task = json.loads(path.read_text()).get("profile")
            print("snapshot", path.parent.name, "->", snapshot(runtime, path.parent, assigned.get(task)))
    except skill_bank.Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
