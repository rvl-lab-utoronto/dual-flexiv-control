"""The Skills view: what the skill library offers to ``run(robot)`` programs.

A read-only list of the functions programs call as ``skills.<name>``, taken from
the skill library's own repository (``policy.code.SKILLS_DIR``). The files are
parsed, never executed or loaded here: this lists what is on disk now, which is
what a program started now would get.

These are not the taught, teach-and-repeat skills of :mod:`.skills`.
"""

from __future__ import annotations

import ast
import html
import re
import subprocess
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    signature: str
    summary: str


@dataclass(frozen=True)
class SkillFile:
    name: str
    skills: tuple[Skill, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class SkillBank:
    directory: Path
    files: tuple[SkillFile, ...] = field(default=())
    revision: str | None = None
    """Short commit of the library's repository, with ``+changes`` if it has uncommitted edits."""
    error: str | None = None

    @property
    def count(self) -> int:
        return sum(len(f.skills) for f in self.files)


def library_dir() -> Path:
    from dual_flexiv_control.policy.code import SKILLS_DIR

    return Path(SKILLS_DIR)


def _skills_of(source: str) -> tuple[Skill, ...]:
    found = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        doc = (ast.get_docstring(node) or "").strip()
        summary = doc.splitlines()[0].strip() if doc else ""
        found.append(Skill(node.name, f"{node.name}({ast.unparse(node.args)})", summary))
    return tuple(sorted(found, key=lambda s: s.name))


def _revision(directory: Path) -> str | None:
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", "-C", str(directory), *args],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "--short", "HEAD")
    if not commit:
        return None
    dirty = git("status", "--porcelain", "--", ".")
    return commit + (" +changes" if dirty else "")


def scan(directory: str | Path | None = None) -> SkillBank:
    """The skills in ``directory`` (default: the library programs run with)."""
    directory = Path(directory) if directory is not None else library_dir()
    if not directory.is_dir():
        return SkillBank(directory, error=f"The skill library is not at `{directory}`.")
    files = []
    for path in sorted(directory.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        try:
            files.append(SkillFile(path.name, _skills_of(path.read_text())))
        except (OSError, SyntaxError, ValueError) as exc:
            files.append(SkillFile(path.name, error=str(exc)))
    return SkillBank(directory, tuple(files), _revision(directory))


def _inline(text: str) -> str:
    """Escaped text, with ``code`` and `code` spans as <code>."""
    return re.sub(r"``?([^`]+)``?", r"<code>\1</code>", html.escape(text, quote=False))


def render(bank: SkillBank) -> str:
    """The list itself as HTML: one line per skill, grouped by file."""
    parts = []
    for f in bank.files:
        note = f" · could not be read: {html.escape(f.error)}" if f.error else ""
        parts.append(f"<p><strong>{html.escape(f.name)}</strong>{note}</p>")
        if f.skills:
            rows = "".join(
                f'<li title="{html.escape(skill.signature)}"><code>{html.escape(skill.name)}</code>'
                + (f" — {_inline(skill.summary)}" if skill.summary else "") + "</li>"
                for skill in f.skills
            )
            parts.append(f'<ul style="margin:0 0 0.75rem 1.25rem;padding:0">{rows}</ul>')
    return "".join(parts)


class SkillBankPanel:
    def __init__(self) -> None:
        self.holder = None

    def build(self) -> None:
        from . import stx  # NiceGUI: only the panel needs it, not scan()

        self.holder = stx.el("div", "stx-slot").style("display:contents")
        self.refresh()

    def refresh(self) -> None:
        if self.holder is None:
            return
        from . import stx

        bank = scan()
        self.holder.clear()
        with self.holder:
            top = stx.columns([3, 1])
            with top[0]:
                stx.caption(
                    f"{bank.count} skills in {len(bank.files)} files · `{bank.directory}`"
                    + (f" · commit `{bank.revision}`" if bank.revision else " · not a git checkout")
                    + "  \nFunctions a program calls as `skills.<name>`. "
                    "Not the taught (teach-and-repeat) skills."
                )
            with top[1]:
                stx.button(
                    "🔄 Refresh", key="skill_bank_refresh", on_click=lambda _e: self.refresh(),
                    help="Re-read the skill library from disk.",
                )
            if bank.error:
                stx.alert("error", bank.error, "🛑")
            elif not bank.files:
                stx.alert("info", "The skill library has no skill files.")
            else:
                stx.markdown(render(bank), is_html=True)
