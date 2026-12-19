"""Read operator-authored prompts from the local Agent Manager runtime."""

import os
import stat
from pathlib import Path


def read_prompt(directory: Path, *, reviewer: bool = False, sim: bool = False) -> str:
    """Take one snapshot per attachment, review or sim analysis. Never substitute instructions."""
    role = "Sim" if sim else "Reviewer" if reviewer else "Agent"
    path = directory / ("sim_prompt.txt" if sim else "reviewer_prompt.txt" if reviewer else "system_prompt.txt")
    try:
        for entry, check in ((directory, stat.S_ISDIR), (path, stat.S_ISREG)):
            info = entry.lstat()
            if not check(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError(f"{role} prompt requires a private local file and directory.")
        prompt = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        prompt = ""
    except (OSError, UnicodeError):
        raise ValueError(f"Cannot read the {role} system prompt.") from None
    if not prompt.strip() or "\x00" in prompt:
        raise ValueError(f"Save a system prompt in Agent Manager → {role} before starting.")
    return prompt
