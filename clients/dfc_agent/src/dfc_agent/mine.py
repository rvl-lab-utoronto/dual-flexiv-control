"""``dfc-agent-skills``: grow the skill library from programs that worked.

The skill library (its own repository, ``~/cijntje-skills/skills`` or ``DFC_SKILLS_DIR``) is the set of
reviewed functions every program can call as ``skills.<name>``. This command
proposes additions to it, after the way CaP-X builds its library: take programs
that succeeded, have a model pull out the logic that recurs and does not depend
on the task, and check the result.

    dfc-agent-skills propose      # successful sessions -> candidate skill files
    dfc-agent-skills check FILE   # does a candidate load next to the library?
    dfc-agent-skills accept FILE  # copy a reviewed candidate into the library
    dfc-agent-skills list         # what the library has

Nothing reaches the library without a person: ``propose`` only writes
candidates under ``~/dfc-agent/skill_candidates/``; ``accept`` is run by hand
after reading them, and leaves an ordinary change in the source tree to test
and commit. A candidate that loads is well formed, not proven: the review and
the tests are the verification.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_FILE = re.compile(r"^FILE:\s*`?([A-Za-z][A-Za-z0-9_]*\.py)`?\s*$", re.MULTILINE)
_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
_NONE = re.compile(r"^\s*NONE:\s*(.*)", re.MULTILINE | re.DOTALL)
_USES = re.compile(r"\bskills\.([A-Za-z_][A-Za-z0-9_]*)")

SYSTEM = """\
You maintain the skill library of a robot rig's control programs. Programs are \
Python generators `run(robot)` that drive Flexiv Rizon arms; the skill library \
is a set of reviewed functions every program can call as `skills.<name>(...)`.

You are shown the library as it is and programs that succeeded on the rig. \
Find logic that recurs across programs, or that a future program for a \
different task would clearly need, and that is not yet in the library. Propose \
it as skill files.

Rules for a skill file:
- Restricted code like a program: no imports. `np`, `cv2`, `math` and `skills` \
are supplied, with a small set of builtins (no print, open, getattr, set).
- Public functions (no leading underscore) become skills; give each a \
docstring saying what it takes, returns and raises. Helpers private to the \
file start with an underscore. A skill may call other skills as `skills.<name>`.
- Task-agnostic: no object names, colours, prompts, poses or thresholds of one \
task baked in. Those become parameters, with defaults only where a default is \
right for any task.
- Keep the verified behaviour of the code you take: same arithmetic, same \
checks, same error conditions. Generalise the interface, not the logic.
- Raise ValueError with a reason when an input does not fit.
- Do not duplicate an existing skill. A file with the name of an existing file \
replaces it: only do that to extend it compatibly (new optional parameters, \
new functions); every existing public function must keep working as before.
- Fewer, solid skills beat many thin wrappers. Proposing nothing is a fine answer.

Reply format, for each proposed file:

FILE: <name>.py
<two or three sentences: what it does and which programs it was taken from>
```python
<the whole file>
```

Or, if nothing is worth adding, one line: `NONE: <why>`."""


@dataclass
class Check:
    ok: bool
    error: str = ""
    added: list[str] = field(default_factory=list)
    """Public functions the candidate defines that the library lacks."""
    replaced: str | None = None
    """The library file the candidate would replace, if any."""
    removed: list[str] = field(default_factory=list)
    """Public functions of the replaced file the candidate no longer defines."""
    users: dict[str, list[str]] = field(default_factory=dict)
    """For each removed function, the files that call it."""


def _library_dir(path=None) -> Path:
    from dual_flexiv_control.policy.code import SKILLS_DIR

    return Path(path).expanduser() if path else SKILLS_DIR


def _callers(directories, names, *, skip=None) -> dict[str, list[str]]:
    """Which ``.py`` files under ``directories`` call ``skills.<name>``, per name."""
    found: dict[str, list[str]] = {}
    for directory in directories:
        for path in sorted(Path(directory).glob("*.py")):
            if skip is not None and path == Path(skip):
                continue
            used = set(_USES.findall(path.read_text()))
            for name in names:
                if name in used:
                    found.setdefault(name, []).append(str(path))
    return found


def check_candidate(source: str, filename: str, library_dir=None, *, program_dirs=()) -> Check:
    """Load ``source`` as skill file ``filename`` next to the library in ``library_dir``.

    A candidate named like an existing library file is checked as its
    replacement. Fails if it does not load, defines ``run``, lacks a docstring
    on a public function, redefines a skill another file has, or drops a public
    function that the library or a program in ``program_dirs`` still calls.
    """
    from dual_flexiv_control.policy.code import CodePolicyError, SkillLibrary

    directory = _library_dir(library_dir)
    name = Path(filename).name
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*\.py", name):
        return Check(False, f"{name!r} is not a valid skill file name")
    library = SkillLibrary(directory, load=False)
    existing = directory / name
    replaced_names: list[str] = []
    try:
        for path in sorted(directory.glob("*.py")):
            if path.stem.startswith("_"):
                continue
            if path.name == name:  # the file the candidate would replace
                replaced_names = SkillLibrary(directory, load=False).add_source(
                    path.read_text(), str(path))
            else:
                library.add_source(path.read_text(), str(path))
    except CodePolicyError as exc:
        return Check(False, f"the library itself does not load: {exc}")
    before = set(library.names())
    try:
        defined = library.add_source(source, str(existing))
    except CodePolicyError as exc:
        return Check(False, str(exc))
    if not defined:
        return Check(False, f"{name} defines no public function")
    check = Check(True, added=sorted(set(defined) - before - set(replaced_names)),
                  replaced=str(existing) if existing.exists() else None)
    if check.replaced:
        check.removed = sorted(set(replaced_names) - set(defined))
        # The replaced file's own calls do not count: it is going away.
        users = _callers((directory, *program_dirs), check.removed, skip=existing)
        if users:
            check.ok = False
            check.users = users
            check.error = "it drops skills still in use: " + "; ".join(
                f"{n} (called in {', '.join(Path(p).name for p in paths)})"
                for n, paths in users.items())
    return check


def parse_candidates(text: str) -> list[tuple[str, str, str]]:
    """``(filename, rationale, source)`` for each ``FILE:`` section of a reply."""
    marks = list(_FILE.finditer(text))
    out = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        section = text[mark.end():end]
        block = _BLOCK.search(section)
        if not block:
            continue
        rationale = section[:block.start()].strip()
        out.append((mark.group(1), rationale, block.group(1).rstrip() + "\n"))
    return out


def successful_programs(sessions_dir) -> dict[str, str]:
    """``final.py`` of every agent session whose verdict was success, by session."""
    programs = {}
    root = Path(sessions_dir).expanduser()
    if not root.is_dir():
        return programs
    for outcome in sorted(root.glob("*/outcome.json")):
        try:
            status = json.loads(outcome.read_text()).get("status")
        except (OSError, ValueError):
            continue
        final = outcome.parent / "final.py"
        if status == "success" and final.is_file():
            programs[f"{outcome.parent.name}/final.py"] = final.read_text()
    return programs


def builtin_programs() -> dict[str, str]:
    from dual_flexiv_control.policy.code import PROGRAMS_DIR

    return {f"built-in {p.name}": p.read_text() for p in sorted(PROGRAMS_DIR.glob("*.py"))
            if not p.stem.startswith("_")}


def library_text(library_dir=None) -> str:
    directory = _library_dir(library_dir)
    files = [p for p in sorted(directory.glob("*.py")) if not p.stem.startswith("_")]
    if not files:
        return "The library is empty."
    return "\n\n".join(f"### {p.name}\n```python\n{p.read_text().rstrip()}\n```" for p in files)


def propose(model, programs: dict[str, str], out_dir, *, library_dir=None, say=print) -> Path:
    """Ask ``model`` for candidate skill files from ``programs``; write and check them.

    Returns the directory written: each candidate ``<name>.py`` and
    ``report.md`` (rationale, check result and sources), plus the transcript.
    """
    from dual_flexiv_control.policy.code import PROGRAMS_DIR

    if not programs:
        raise ValueError("no programs to learn from")
    out = Path(out_dir).expanduser() / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    text = "The skill library now:\n\n" + library_text(library_dir)
    for name, source in programs.items():
        text += f"\n\nA program that succeeded (`{name}`):\n```python\n{source.rstrip()}\n```"
    text += "\n\nPropose skill files, or NONE."
    messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
    reply = model.reply(SYSTEM, messages)
    with open(out / "transcript.jsonl", "w") as f:
        f.write(json.dumps({"role": "system", "text": SYSTEM}) + "\n")
        f.write(json.dumps({"role": "user", "text": text}) + "\n")
        f.write(json.dumps({"role": "assistant", "text": reply.text}) + "\n")
    candidates = parse_candidates(reply.text)
    report = [f"# Skill candidates {out.name}", "",
              "Sources: " + ", ".join(f"`{n}`" for n in programs), ""]
    if not candidates:
        none = _NONE.search(reply.text)
        reason = none.group(1).strip() if none else "the reply held no FILE: section"
        report += ["No candidates: " + reason]
        say(f"[dfc-agent-skills] no candidates: {reason}")
    for filename, rationale, source in candidates:
        path = out / filename
        path.write_text(source)
        check = check_candidate(source, filename, library_dir, program_dirs=(PROGRAMS_DIR,))
        verdict = "loads" if check.ok else f"REJECTED: {check.error}"
        say(f"[dfc-agent-skills] {path}: {verdict}")
        report += [f"## {filename}", "", rationale, "",
                   f"- Check: {verdict}",
                   f"- Adds: {', '.join(check.added) or 'nothing new'}"]
        if check.replaced:
            report.append(f"- Replaces `{Path(check.replaced).name}`"
                          + (f", dropping {', '.join(check.removed)}" if check.removed else ""))
        report.append("")
    report += ["To add one after reading it: `dfc-agent-skills accept <file>`, then run the "
               "tests and commit the change it makes in the cijntje-skills repository."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    return out


def accept(candidate, library_dir=None, *, replace: bool = False, say=print) -> Path:
    """Copy a reviewed candidate file into the library; return where it went."""
    from dual_flexiv_control.policy.code import PROGRAMS_DIR

    candidate = Path(candidate).expanduser()
    source = candidate.read_text()
    directory = _library_dir(library_dir)
    target = directory / candidate.name
    if target.exists() and not replace:
        raise ValueError(f"{target} exists; pass --replace to replace it")
    check = check_candidate(source, candidate.name, directory, program_dirs=(PROGRAMS_DIR,))
    if not check.ok:
        raise ValueError(f"{candidate.name} does not pass the check: {check.error}")
    directory.mkdir(parents=True, exist_ok=True)
    target.write_text(source)
    say(f"[dfc-agent-skills] {target} written; adds {', '.join(check.added) or 'no new names'}. "
        "Run the tests, then commit it.")
    return target


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dfc-agent-skills", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skills", help="skill library directory (default: ~/cijntje-skills/skills or DFC_SKILLS_DIR)")
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("propose", help="candidate skill files from programs that succeeded")
    pr.add_argument("--sessions", default="~/dfc-agent/sessions",
                    help="agent sessions to take successful final.py programs from")
    pr.add_argument("--builtins", action="store_true", help="also learn from the built-in programs")
    pr.add_argument("--program", action="append", default=[], help="another program file (repeatable)")
    pr.add_argument("--out", default="~/dfc-agent/skill_candidates")
    pr.add_argument("--model", default="claude-opus-5-5")
    pr.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    pr.add_argument("--no-fallback", action="store_true")
    ch = sub.add_parser("check", help="does a candidate load next to the library?")
    ch.add_argument("file")
    ac = sub.add_parser("accept", help="copy a reviewed candidate into the library")
    ac.add_argument("file")
    ac.add_argument("--replace", action="store_true", help="replace a library file of the same name")
    sub.add_parser("list", help="the library's skills")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "list":
        from dual_flexiv_control.policy.code import load_skill_library

        library = load_skill_library(_library_dir(args.skills))
        print(f"{library.directory} ({library.digest()})")
        for name in library.names():
            doc = (getattr(library, name).__doc__ or "").strip().splitlines()[0]
            print(f"  {name}: {doc}")
        return 0
    if args.command == "check":
        from dual_flexiv_control.policy.code import PROGRAMS_DIR

        path = Path(args.file).expanduser()
        check = check_candidate(path.read_text(), path.name, args.skills,
                                program_dirs=(PROGRAMS_DIR,))
        print(f"{path.name}: " + ("loads; adds " + (", ".join(check.added) or "no new names")
                                  if check.ok else f"rejected: {check.error}"))
        return 0 if check.ok else 1
    if args.command == "accept":
        try:
            accept(args.file, args.skills, replace=args.replace)
        except ValueError as exc:
            print(f"[dfc-agent-skills] {exc}", file=sys.stderr)
            return 1
        return 0
    from .model import ClaudeModel, ModelError

    programs = successful_programs(args.sessions)
    if args.builtins:
        programs.update(builtin_programs())
    for spec in args.program:
        path = Path(spec).expanduser()
        programs[path.name] = path.read_text()
    if not programs:
        print("[dfc-agent-skills] no programs to learn from: no successful sessions under "
              f"{args.sessions} (use --builtins or --program)", file=sys.stderr)
        return 1
    try:
        model = ClaudeModel(args.model, effort=args.effort, fallback=not args.no_fallback)
        out = propose(model, programs, args.out, library_dir=args.skills)
    except ModelError as exc:
        print(f"[dfc-agent-skills] stopped: {exc}", file=sys.stderr)
        return 2
    print(f"[dfc-agent-skills] candidates and report in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
