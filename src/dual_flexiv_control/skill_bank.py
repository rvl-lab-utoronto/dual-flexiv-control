"""Learned skills live in a git repository: a branch per bank, a commit per change, a tag per snapshot.

``<runtime>/agent/designs/bank.git`` is a bare repository. A *bank* is what one
agent profile has learned for one task on one rig configuration: its saved
skills, the notes, the reviewed runs and the simulation projects. Each bank is a
branch, ``<agent profile>/<task profile>`` (``unnamed/...`` in a runtime without
agent profiles), whose tree is::

    bank.json                  the scope: rig, task, arms, cameras, agent profile
    skills.json                per skill: revision, summary, digest, steps or declaration
    skills/<name>.py           the latest source of each program skill
    notes.json                 the agent's and the reviewer's notes
    reviews/<launch>.json      each reviewed run: scores, skills used, the review
    receipts.json              which reviews have been applied
    simulations.json           per simulation project: revision, summary, digest
    simulations/<name>/...     its files

Every saved revision is one commit, named in a ``Skill:`` or ``Simulation:``
trailer, so an old revision is read from history. A snapshot is an annotated
tag. Starting a task fresh points its branch at a new, empty history; restoring
points it at a snapshot. Nothing is ever deleted from the repository by this
module, and all of it is ordinary git::

    git --git-dir runtime/agent/designs/bank.git log astra/jenga_reset
    git --git-dir runtime/agent/designs/bank.git diff astra/jenga_reset claude/jenga_reset
    git clone runtime/agent/designs/bank.git      # plain files, any branch
"""

from __future__ import annotations

import argparse
import fcntl
import functools
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from . import agent_profiles

REPO = "bank.git"
PROMPTS = ("system_prompt.txt", "reviewer_prompt.txt")
SKILL, SIMULATION = "Skill", "Simulation"  # Commit trailers naming the revision a commit saved.
_NONE = "0" * 40
_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,63}")
_REVIEWING = {"reviewing", "waiting"}
_IDENTITY = {"GIT_AUTHOR_NAME": "DFC skill bank", "GIT_AUTHOR_EMAIL": "dfc@localhost",
             "GIT_COMMITTER_NAME": "DFC skill bank", "GIT_COMMITTER_EMAIL": "dfc@localhost"}
_PLATFORM = Path(__file__).resolve().parents[2]


class Refused(ValueError):
    """The request is understood and will not be done; the message says why."""


def digest(fields: dict) -> bytes:
    """The identity of a scope: the same digest for the same rig, task, arms, cameras and agent profile."""
    return agent_profiles.digest(fields)


def _dump(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1, sort_keys=True) + "\n").encode()


class Repo:
    """Plumbing on the bare repository under one store directory. No work tree and no shared index."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.path = self.directory / REPO

    def exists(self) -> bool:
        return (self.path / "HEAD").is_file()

    def private(self) -> None:
        info = self.directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("skill designs require a private directory owned by this user (0700)")

    def git(self, *args, data: bytes | None = None, env: dict | None = None, check: bool = True) -> bytes:
        try:
            done = subprocess.run(["git", "--git-dir", str(self.path), *args], input=data, capture_output=True,
                                  env={**os.environ, **_IDENTITY, "GIT_CONFIG_NOSYSTEM": "1", **(env or {})},
                                  timeout=60)
        except subprocess.TimeoutExpired:
            raise OSError(f"git {args[0]} timed out") from None
        if check and done.returncode:
            raise OSError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()[:300]}")
        return done.stdout

    def init(self) -> None:
        if not self.exists():
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.private()
            subprocess.run(["git", "init", "--bare", "-q", "--initial-branch=main", str(self.path)], check=True,
                           capture_output=True, timeout=60)

    @contextmanager
    def lock(self):
        """One writer at a time over every bank of this store. Readers never wait."""
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.private()
        with open(self.directory / "bank.lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def objects(self, names: list[str]) -> list[tuple[str, bytes] | None]:
        """``(object id, content)`` for each of ``<rev>`` or ``<rev>:<path>``; None for what does not exist."""
        if not names or not self.exists():
            return [None] * len(names)
        out = self.git("cat-file", "--batch", data="".join(name + "\n" for name in names).encode())
        found, at = [], 0
        for _ in names:
            end = out.index(b"\n", at)
            head = out[at:end].split(b" ")
            if head[-1] in (b"missing", b"ambiguous"):
                found.append(None)
                at = end + 1
                continue
            size = int(head[2])
            found.append((head[0].decode(), out[end + 1:end + 1 + size]))
            at = end + 1 + size + 1
        return found

    def sha(self, rev: str) -> str | None:
        found = self.objects([rev + "^{commit}"])[0]
        return found[0] if found else None

    def paths(self, sha: str, prefix: str = "") -> list[str]:
        out = self.git("ls-tree", "-r", "--name-only", "-z", sha, *(["--", prefix] if prefix else []))
        return [name.decode() for name in out.split(b"\0") if name]

    def commit(self, parent: str | None, changes: dict[str, bytes | None], message: str, *, when: float | None = None,
               tree_of: str | None = None) -> str:
        """A commit on ``parent`` with these files written or (None) removed. ``tree_of`` starts from another tree."""
        work = tempfile.mkdtemp(prefix="index-", dir=self.path)
        env = {"GIT_INDEX_FILE": str(Path(work) / "index")}
        if when is not None:
            env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = f"{int(when)} +0000"
        try:
            base = tree_of or parent
            if base:
                self.git("read-tree", base, env=env)
            lines = []
            for name, data in changes.items():
                oid = _NONE if data is None else self.git("hash-object", "-w", "--stdin", data=data).decode().strip()
                lines.append(f"{'0' if data is None else '100644'} {oid}\t{name}\n")
            self.git("update-index", "--index-info", data="".join(lines).encode(), env=env)
            tree = self.git("write-tree", env=env).decode().strip()
            return self.git("commit-tree", tree, *(["-p", parent] if parent else []), data=message.encode(),
                            env=env).decode().strip()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def update(self, ref: str, new: str, old: str | None) -> None:
        """Move ``ref`` only if it still is ``old`` (None: it must not exist yet)."""
        self.git("update-ref", ref, new, old or _NONE)

    def state(self) -> str:
        """Changes whenever any branch or tag of the store moves."""
        if not self.exists():
            return ""
        return hashlib.sha256(self.git("for-each-ref", "--format=%(refname) %(objectname)")).hexdigest()

    def trailers(self, sha: str, key: str) -> list[tuple[str, str]]:
        """``(commit, value)`` for every ``key`` trailer in the history of ``sha``, newest first."""
        out = self.git("log", f"--format=%H%x09%(trailers:key={key},valueonly=true,separator=%x1f)", sha).decode()
        return [(line[:40], value) for line in out.splitlines() if "\t" in line
                for value in line.split("\t", 1)[1].split("\x1f") if value]


class View:
    """One bank at one commit. Reads are from that commit however the branch moves meanwhile."""

    def __init__(self, repo: Repo, sha: str | None):
        self.repo, self.sha = repo, sha
        self._read: dict[str, bytes | None] = {}

    def many(self, names: list[str]) -> dict[str, bytes | None]:
        missing = [name for name in names if name not in self._read]
        if missing:
            found = self.repo.objects([f"{self.sha}:{name}" for name in missing]) if self.sha else [None] * len(missing)
            self._read.update({name: item[1] if item else None for name, item in zip(missing, found)})
        return {name: self._read[name] for name in names}

    def text(self, name: str) -> str | None:
        data = self.many([name])[name]
        return None if data is None else data.decode()

    def json(self, name: str, default):
        data = self.many([name])[name]
        return default if data is None else json.loads(data)

    def paths(self, prefix: str = "") -> list[str]:
        return self.repo.paths(self.sha, prefix) if self.sha else []

    def at(self, key: str, value: str) -> "View | None":
        """The bank as the commit that saved this revision left it, or None."""
        commit = next((commit for commit, found in self.repo.trailers(self.sha, key) if found == value), None) \
            if self.sha else None
        return View(self.repo, commit) if commit else None


class Draft(View):
    """Changes to one bank, made under the store's lock and published as a single commit."""

    def __init__(self, repo: Repo, ref: str, sha: str | None, fields: dict):
        super().__init__(repo, sha)
        self.ref, self.fields = ref, fields
        self.changes: dict[str, bytes | None] = {}

    def write(self, name: str, data: bytes | str | None) -> None:
        data = data.encode() if isinstance(data, str) else data
        self.changes[name] = self._read[name] = data

    def put(self, name: str, value) -> None:
        self.write(name, _dump(value))

    def paths(self, prefix: str = "") -> list[str]:
        known = {name for name in super().paths(prefix) if self.changes.get(name, b"") is not None}
        return sorted(known | {name for name, data in self.changes.items()
                               if data is not None and name.startswith(prefix)})

    def commit(self, subject: str, *, trailers: list[tuple[str, str]] = (), guard=nullcontext,
               when: float | None = None) -> str | None:
        """Publish the changes. ``guard`` is entered around the moment the branch moves."""
        if not self.changes:
            with guard():
                return self.sha
        if self.sha is None:
            self.changes.setdefault("bank.json", _dump(self.fields))
        message = subject.strip().splitlines()[0][:200] + "\n"
        if trailers:
            message += "\n" + "".join(f"{key}: {value}\n" for key, value in trailers)
        new = self.repo.commit(self.sha, self.changes, message, when=when)
        with guard():
            self.repo.update(self.ref, new, self.sha)
        self.sha, self.changes = new, {}
        return new


class Bank:
    """The branch that holds one scope's learned skills, notes, reviews and simulation projects."""

    def __init__(self, directory: Path, fields: dict):
        self.repo, self.fields = Repo(directory), fields
        agent = fields.get(agent_profiles.KEY)
        task = fields.get("profile")
        first = agent if isinstance(agent, str) and _SEGMENT.fullmatch(agent) and agent != "unnamed" else "unnamed"
        second = task if isinstance(task, str) and _SEGMENT.fullmatch(task) else "bank"
        self.name = f"{first}/{second}"
        self._other = f"{self.name}.{digest(fields).hex()[:8]}"

    def head(self) -> tuple[str, str | None]:
        """This scope's branch and its commit; the branch to create, and None, when the bank does not exist yet.

        The plain name belongs to the first rig configuration saved under it.
        Another configuration of the same task gets the name with a digest suffix.
        """
        names = [self.name, self._other]
        found = self.repo.objects([item for name in names for item in
                                   (f"refs/heads/{name}^{{commit}}", f"refs/heads/{name}:bank.json")])
        for index, name in enumerate(names):
            commit, scope = found[2 * index], found[2 * index + 1]
            if commit and scope and json.loads(scope[1]) == self.fields:
                return "refs/heads/" + name, commit[0]
        return "refs/heads/" + (self._other if found[0] else self.name), None

    def view(self) -> View | None:
        """The bank now, or None when nothing has been saved for this scope."""
        if not self.repo.exists():
            return None
        self.repo.private()
        _ref, sha = self.head()
        return View(self.repo, sha) if sha else None

    @contextmanager
    def write(self):
        with self.repo.lock():
            self.repo.init()
            ref, sha = self.head()
            yield Draft(self.repo, ref, sha, self.fields)


# -- what a bank holds, snapshots, starting fresh and restoring ----------------------------


@functools.lru_cache(maxsize=256)
def _summary(repo_path: str, sha: str) -> dict:
    view = View(Repo(Path(repo_path).parent), sha)
    skills = view.json("skills.json", {})
    reviews = view.many(view.paths("reviews/"))
    runs = sorted(({"launch_id": item.get("launch_id"), "ended": item["ended"], "episode": item.get("episode"),
                    "scores": item.get("scores")} for item in map(json.loads, reviews.values())),
                  key=lambda run: (run["ended"], str(run["launch_id"])))
    tree = view.repo.git("rev-parse", sha + "^{tree}").decode().strip()
    held = {
        "skills": {name: {"revision": entry["revision"], "summary": entry.get("summary", ""),
                          "digest": entry["digest"], "kind": "steps" if "steps" in entry else "source"}
                   for name, entry in sorted(skills.items())},
        "notes": len(view.json("notes.json", {})), "runs": runs,
        "simulations": {name: entry["revision"] for name, entry in sorted(view.json("simulations.json", {}).items())},
        "commit": sha}
    empty = not (held["skills"] or held["notes"] or held["runs"] or held["simulations"]
                 or view.json("receipts.json", {}))
    return {**held, "digest": None if empty else tree}


def contents(directory: Path, fields: dict) -> dict:
    """What one bank holds now: skills, the number of notes, the reviewed runs, simulation projects.

    ``digest`` is the git tree of the bank, or None when it holds nothing.
    """
    view = Bank(directory, fields).view()
    if view is None:
        return {"skills": {}, "notes": 0, "runs": [], "simulations": {}, "commit": None, "digest": None}
    return dict(_summary(str(view.repo.path), view.sha))


def _store(runtime: Path) -> Path:
    return Path(runtime) / "agent" / "designs"


def same_task(first: dict, second: dict) -> bool:
    """The same task on the same rig, arms and cameras, whichever agent profile learned it."""
    return agent_profiles.scoped(first or {}, None) == agent_profiles.scoped(second or {}, None)


def listing(runtime: Path) -> list[dict]:
    """Every snapshot of this runtime's store, newest first. A snapshot is an annotated tag."""
    repo = Repo(_store(runtime))
    if not repo.exists():
        return []
    out = repo.git("for-each-ref", "refs/tags", "--format=%(refname:short)%00%(*objectname)%00%(contents)%1e").decode()
    found = []
    for record in out.split("\x1e"):
        parts = record.strip("\n").split("\0")
        if len(parts) != 3 or not parts[1]:
            continue
        body, _, meta = parts[2].rpartition("\ndfc-snapshot: ")
        try:
            meta = json.loads(meta)
        except ValueError:
            continue
        label, _, note = body.strip().partition("\n")
        found.append({"id": parts[0], "label": label, "note": note.strip(), **meta,
                      **_summary(str(repo.path), parts[1])})
    return sorted(found, key=lambda item: (item.get("created_at") or 0, item["id"]), reverse=True)


def _platform() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(_PLATFORM), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def _prompts(repo: Repo, folder: Path) -> tuple[str | None, dict]:
    """Keep the operator's prompts in ``folder`` on the ``prompts`` branch; its commit and the file digests."""
    files = {name: (folder / name).read_bytes() for name in PROMPTS if (folder / name).is_file()}
    if not files:
        return None, {}
    head = repo.sha("refs/heads/prompts")
    now = dict(zip(PROMPTS, repo.objects([f"{head}:{name}" for name in PROMPTS]))) if head else {}
    if any((now.get(name) or (None, None))[1] != files.get(name) for name in PROMPTS):
        changes = {name: files.get(name) for name in PROMPTS if name in files or now.get(name)}
        new = repo.commit(head, changes, "Prompts when a snapshot was saved\n")
        repo.update("refs/heads/prompts", new, head)
        head = new
    return head, {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def _tag(repo: Repo, bank: Bank, sha: str, *, label: str, note: str, reason: str, origin: Path,
         source: Path | None, **recorded) -> str:
    """Tag ``sha`` as a snapshot of ``bank``. ``origin`` holds the prompts in force; ``recorded`` overrides
    what an earlier save already wrote down, such as ``created_at``."""
    now = recorded.get("created_at") or time.time()
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40] or "snapshot"
    name = f"{bank.name}/{time.strftime('%Y%m%d-%H%M%S', time.localtime(now))}-{slug}"
    if repo.git("rev-parse", "-q", "--verify", f"refs/tags/{name}", check=False).strip():
        name += f"-{os.urandom(2).hex()}"
    prompts_commit, prompts = _prompts(repo, origin)
    meta = {"reason": reason, "created_at": now, "profile": bank.fields.get("profile"),
            "task": bank.fields.get("task"), "scope": bank.fields,
            agent_profiles.KEY: bank.fields.get(agent_profiles.KEY), "platform_commit": _platform(),
            "prompts": prompts, "prompts_commit": prompts_commit,
            "source_runtime": str(source.resolve()) if source else None, **recorded}
    message = f"{label}\n\n{note}\n\ndfc-snapshot: {json.dumps(meta, ensure_ascii=False, sort_keys=True)}\n"
    repo.git("tag", "-a", "--cleanup=verbatim", name, sha, "-F", "-", data=message.encode())
    return name


def saved_as(runtime: Path, commit: str | None) -> dict | None:
    """The newest snapshot that is exactly this commit."""
    return next((item for item in listing(runtime) if item["commit"] == commit), None) if commit else None


def save(runtime: Path, fields: dict, *, label: str, note: str = "", reason: str = "saved",
         source: Path | None = None) -> dict:
    """Tag this bank as a snapshot. ``source`` is another runtime whose bank of the same task is copied in."""
    label, note = " ".join((label or "").split()), (note or "").strip()
    if not label:
        raise Refused("a snapshot needs a label")
    bank = Bank(_store(runtime), fields)
    with bank.repo.lock():
        bank.repo.init()
        if source:
            there = agent_profiles.active(Path(source))
            other = Bank(_store(source), agent_profiles.scoped(fields, there["id"] if there else None))
            ref, sha = other.head() if other.repo.exists() else (None, None)
            if sha:
                bank.repo.git("fetch", "-q", "--no-tags", str(other.repo.path), ref)
        else:
            _ref, sha = bank.head()
        if not sha or _summary(str(bank.repo.path), sha)["digest"] is None:
            raise Refused("this task has nothing saved to copy")
        name = _tag(bank.repo, bank, sha, label=label, note=note, reason=reason,
                    origin=Path(source or runtime) / "agent", source=Path(source) if source else None)
    return next(item for item in listing(runtime) if item["id"] == name)


def reviewing(runtime: Path, profile: str) -> list[str]:
    """Launches of this task whose review is still under way; its notes would land in whatever is live then."""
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


def _keep(runtime: Path, bank: Bank, sha: str | None, *, label: str, note: str, reason: str) -> dict | None:
    """Make sure the bank as it is now has a snapshot; that snapshot, or None when the bank holds nothing."""
    if not sha or _summary(str(bank.repo.path), sha)["digest"] is None:
        return None
    kept = saved_as(runtime, sha)
    if kept is None:
        name = _tag(bank.repo, bank, sha, label=label, note=note, reason=reason, origin=Path(runtime) / "agent",
                    source=None)
        kept = next(item for item in listing(runtime) if item["id"] == name)
    return kept


def start_fresh(runtime: Path, fields: dict, *, label: str, note: str = "") -> dict:
    """Snapshot this bank, then point its branch at a new, empty history. Other banks stay."""
    busy = reviewing(runtime, fields.get("profile"))
    if busy:
        raise Refused(f"a review of run {busy[0][:8]} is still under way; its notes would land in the new bank")
    bank = Bank(_store(runtime), fields)
    with bank.repo.lock():
        ref, sha = bank.head() if bank.repo.exists() else (None, None)
        label = " ".join((label or "").split())
        if sha and not label and saved_as(runtime, sha) is None:
            raise Refused("a snapshot needs a label")
        kept = _keep(runtime, bank, sha, label=label, note=note, reason="before starting fresh")
        if kept is None:
            raise Refused("this task has nothing saved; it is already fresh")
        bank.repo.update(ref, bank.repo.commit(None, {"bank.json": _dump(fields)}, "Start fresh\n"), sha)
    return {"snapshot": kept}


def restore(runtime: Path, ident: str, fields: dict) -> dict:
    """Point this bank at a snapshot, after making sure what is there now has one.

    The snapshot may be another agent profile's bank of the same task; its history comes with it.
    """
    chosen = next((item for item in listing(runtime) if item["id"] == ident), None)
    if chosen is None:
        raise Refused(f"no snapshot {ident!r}")
    if not same_task(chosen.get("scope"), fields):
        raise Refused("this snapshot was saved for a different rig, task, arm or camera set than the task has now")
    busy = reviewing(runtime, fields.get("profile"))
    if busy:
        raise Refused(f"a review of run {busy[0][:8]} is still under way; its notes would land in the restored bank")
    bank = Bank(_store(runtime), fields)
    with bank.repo.lock():
        ref, sha = bank.head()
        if sha and _summary(str(bank.repo.path), sha)["digest"] == chosen["digest"]:
            raise Refused("the live bank already holds exactly this snapshot")
        kept = _keep(runtime, bank, sha, label=f"before restoring {chosen['label']}", note="",
                     reason=f"before restoring {ident}")
        new = chosen["commit"]
        if chosen.get("scope") != fields:
            new = bank.repo.commit(new, {"bank.json": _dump(fields)}, f"Restore {ident}\n")
        bank.repo.update(ref, new, sha)
    return {"snapshot": chosen, "kept": kept}


# -- command line --------------------------------------------------------------------------


def server_scope(server: str, profile: str) -> tuple[dict, str | None]:
    """The scope the skill server keys this task's bank by, and the task that is running now."""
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
    return body["scope"], (get("/status").get("current") or {}).get("profile")


def _line(item: dict) -> str:
    skills = ", ".join(f"{name} r{skill['revision']}" for name, skill in item["skills"].items()) or "no skills"
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(item["created_at"]))
    return f"{item['id']}  {when}  {item['label']!r}: {skills}; {item['notes']} notes, {len(item['runs'])} reviewed runs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skill_bank", description=__doc__.split("\n")[0])
    parser.add_argument("--runtime", type=Path, default=Path(os.environ.get("DFC_RUNTIME_DIR") or "runtime"))
    parser.add_argument("--server", default="http://127.0.0.1:28100", help="the skill server, for a task's scope")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every snapshot, newest first")
    for name, text in (("save", "tag a task's bank as a snapshot"), ("fresh", "snapshot a task's bank, then empty it")):
        command = commands.add_parser(name, help=text)
        command.add_argument("profile", help="task profile, such as jenga_reset")
        command.add_argument("--label", required=True)
        command.add_argument("--note", default="")
    commands.choices["save"].add_argument("--from", dest="source", type=Path,
                                          help="another runtime to copy this task's bank from")
    command = commands.add_parser("restore", help="point a task's bank at a snapshot, keeping what is live")
    command.add_argument("id")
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
        fields, running = server_scope(args.server, profile)
        if args.command == "save":
            print("saved", _line(save(runtime, fields, label=args.label, note=args.note, source=args.source)))
            return 0
        if running == profile:
            raise Refused(f"{profile} is running; stop the run first")
        if args.command == "fresh":
            print("saved as", _line(start_fresh(runtime, fields, label=args.label, note=args.note)["snapshot"]))
        else:
            done = restore(runtime, args.id, fields)
            print("restored", _line(done["snapshot"]))
            if done["kept"]:
                print("what was live is", _line(done["kept"]))
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
