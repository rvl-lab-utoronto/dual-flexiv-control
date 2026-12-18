"""Discover the tasks and rigs the dashboard can launch.

A **task** is a Hydra config file in the ``conf/task`` group (selected at runtime
with ``task=<name>``): the natural-language goal, its dataset, and per-phase
counts. A **rig** is a file in the ``conf/rig`` group (selected with
``rig=<name>``): which hardware exists — arms/cameras/FACTR servers + serials.
The dashboard shows a Task dropdown, is pinned to one rig at launch
(``dfc-dashboard --rig <name>``), and launches
``dual-flexiv-control task=<t> rig=<r> …``.

We read the YAML directly with OmegaConf (already a project dependency; cheap and
cwd-independent) rather than composing through Hydra. That is sufficient because
task files carry their fields inline and a rig's entry only needs its
name + description. If tasks ever grow ``defaults`` that must be merged to
resolve these values, swap :func:`discover_tasks` to use ``hydra.compose``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading

from omegaconf import OmegaConf
import yaml

import dual_flexiv_control

#: The ``conf`` root and its groups, shipped inside the installed package.
CONF_DIR = Path(dual_flexiv_control.__file__).resolve().parent / "conf"
TASK_GROUP_DIR = CONF_DIR / "task"
RIG_GROUP_DIR = CONF_DIR / "rig"
POLICY_GROUP_DIR = CONF_DIR / "policy"
_write_lock = threading.Lock()


@dataclass(frozen=True)
class TaskInfo:
    """One task in the dashboard's Task dropdown (a ``conf/task`` file)."""

    name: str
    """Config stem, passed as ``task=<name>``."""

    language_instruction: str
    """Natural-language goal, shared by collection and eval."""

    num_episodes: int | None
    """``collection.num_episodes`` (demonstrations to teleoperate), if declared."""

    num_timesteps: int | None
    """``eval.num_timesteps`` (rollout horizon), if declared."""

    path: Path
    """The source YAML, for display / click-through."""

    collection_repo_id: str | None = None
    """Demonstration recording repo configured for this task, if declared."""

    eval_repo_id: str | None = None
    """Legacy/default eval repo; session launches use a policy-specific suffix."""

    reset_skill: str | None = None
    """Taught skill that restores this task's physical scene, if configured."""


@dataclass(frozen=True)
class RigInfo:
    """One launchable rig (a ``conf/rig`` file, picked via ``--rig <name>``)."""

    name: str
    """Config stem, passed as ``rig=<name>``."""

    description: str
    """First descriptive comment line of the file (what hardware this is)."""

    path: Path
    """The source YAML, for display / click-through."""


def discover_tasks(task_dir: Path = TASK_GROUP_DIR) -> list[TaskInfo]:
    """Every task in the ``conf/task`` group, sorted by name.

    A file qualifies only if it declares a ``language_instruction`` (the one
    field every task shares), which keeps the dropdown to real tasks and skips
    any non-task YAML that might land in the group.
    """
    tasks: list[TaskInfo] = []
    for path in sorted(task_dir.glob("*.yaml")):
        cfg = OmegaConf.load(path)
        instruction = _maybe_str(cfg, "language_instruction")
        if instruction is None:
            continue
        # A task may leave either section to its defaults.
        collection = cfg.get("collection") or OmegaConf.create({})
        evaluation = cfg.get("eval") or OmegaConf.create({})
        collection_repo_id = _maybe_str(collection, "repo_id")
        eval_repo_id = _maybe_str(evaluation, "repo_id")
        if eval_repo_id is None and collection_repo_id is not None:
            eval_repo_id = f"{collection_repo_id}_eval"
        tasks.append(
            TaskInfo(
                name=path.stem,
                language_instruction=instruction,
                num_episodes=_maybe_int(collection, "num_episodes"),
                num_timesteps=_maybe_int(evaluation, "num_timesteps"),
                path=path,
                collection_repo_id=collection_repo_id,
                eval_repo_id=eval_repo_id,
                reset_skill=_maybe_str(cfg, "reset_skill"),
            )
        )
    return tasks


def discover_rigs(rig_dir: Path = RIG_GROUP_DIR) -> list[RigInfo]:
    """Every rig in the ``conf/rig`` group, sorted by name.

    The description is the file's first descriptive comment line (skipping the
    ``@package`` directive) — rig files lead with a one-line summary of the
    hardware by convention.
    """
    return [
        RigInfo(name=path.stem, description=_head_comment(path), path=path)
        for path in sorted(rig_dir.glob("*.yaml"))
    ]


def policy_file_kind(path: Path, _seen: frozenset = frozenset()) -> str:
    """A ``conf/policy`` file's ``kind``, following its ``defaults`` parents."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(path)
    if "kind" in cfg:
        return str(cfg.kind)
    for parent in reversed(list(cfg.get("defaults") or [])):
        name = parent if isinstance(parent, str) else None
        if not name or name == "_self_" or name in _seen:
            continue
        candidate = path.parent / f"{name}.yaml"
        if candidate.is_file():
            return policy_file_kind(candidate, _seen | {path.stem})
    return "remote"


def discover_policies(policy_dir: Path = POLICY_GROUP_DIR) -> list[str]:
    """Every selectable policy type in the ``conf/policy`` group, sorted by name.

    These are the eval launcher's ``policy=<name>`` choices (which endpoint adapter
    talks to the policy server — e.g. acme's multipart HTTP vs openpi's
    websocket). ``base_policy`` (the config parent the real entries extend) is
    not selectable and is skipped. So are per-task streaming configs (a
    ``kind: stream`` file that is not ``stream`` itself, such as
    ``wooden_jenga``): they name a program's depth streams, not a server, and
    those programs are launched from the skill server (``skills``) now.
    """
    def selectable(path: Path) -> bool:
        if path.stem in ("base_policy", "skills"):
            # skills: chosen through "code as policy" (stream) with a skill, or by
            # auto when the server says it is the skill server; not listed itself.
            return False
        if path.stem == "stream":
            return True
        try:
            return policy_file_kind(path) != "stream"
        except Exception:  # noqa: BLE001 - a broken file still shows, and fails visibly on use
            return True

    return [path.stem for path in sorted(policy_dir.glob("*.yaml")) if selectable(path)]


def task_path(task: str) -> Path | None:
    """Resolve a catalog task to a regular file directly in the local task group."""
    if not isinstance(task, str) or not re.fullmatch(r"[a-zA-Z0-9_]+", task):
        return None
    path = TASK_GROUP_DIR / f"{task}.yaml"
    return path if path.is_file() and path.resolve() == path else None


def _prompt_source(task: str) -> tuple[Path, str, yaml.ScalarNode]:
    path = task_path(task)
    if path is None:
        raise ValueError("Local task file unavailable.")
    source = path.read_bytes().decode("utf-8")
    root = yaml.compose(source, Loader=yaml.SafeLoader)
    if isinstance(root, yaml.MappingNode):
        fields = [(key, value) for key, value in root.value if key.value == "language_instruction"]
        if len(fields) == 1:
            key, node = fields[0]
            if (isinstance(node, yaml.ScalarNode) and node.tag == "tag:yaml.org,2002:str"
                    and node.start_mark.index > key.end_mark.index):
                return path, source, node
    raise ValueError("The task needs one explicit text field named language_instruction.")


def read_task_prompt(task: str) -> str:
    return _prompt_source(task)[2].value


def save_task_prompt(task: str, prompt: str, *, expected: str) -> None:
    """Update only the instruction, retaining comments and unrelated edits."""
    if not isinstance(prompt, str) or not prompt.strip() or "\x00" in prompt:
        raise ValueError("Enter a non-empty text prompt.")
    if "${" in prompt or prompt == "???":
        raise ValueError("Use plain text. Hydra reserves ${…} and ??? for configuration.")
    path, source, node = _prompt_source(task)
    if node.value != expected:
        raise ValueError("The prompt changed elsewhere. Copy your draft and reopen the editor.")
    start, end = node.start_mark.index, node.end_mark.index
    # A YAML block scalar can consume the newline before the next key.
    newline = ""
    if source[end - 1] == "\n":
        newline = "\r\n" if source[end - 2:end] == "\r\n" else "\n"
    rendered = source[:start] + json.dumps(prompt, ensure_ascii=False) + newline + source[end:]
    if yaml.safe_load(rendered) != {**yaml.safe_load(source), "language_instruction": prompt}:
        raise ValueError("Could not preserve the task settings. No changes saved.")
    _write_task(path, source, rendered)


def save_start_qpos(
    path: str | Path,
    start_qpos: dict[str, object],
    start_eef_pose: dict[str, object] | None = None,
) -> Path:
    """Atomically save measured qpos and RDK TCP pose into one task YAML.

    Only ``collection.start_qpos`` is rewritten, so task comments and formatting
    outside that small block survive a dashboard capture. Sides not included in
    ``start_qpos`` retain their previously configured pose.
    """
    path = Path(path)
    if path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError(f"task config must be YAML, got {path}")
    if not start_qpos:
        raise ValueError("at least one arm pose is required")

    source = path.read_bytes().decode("utf-8")
    data = yaml.safe_load(source) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"task config {path.name} is not a YAML object")
    collection = data.get("collection")
    if not isinstance(collection, dict):
        raise RuntimeError(f"no `collection` object in {path.name}")
    existing = collection.get("start_qpos") or {}
    if not isinstance(existing, dict):
        raise RuntimeError(f"`collection.start_qpos` is not an object in {path.name}")

    poses = dict(existing)
    for side, values in start_qpos.items():
        if not isinstance(side, str) or not side:
            raise ValueError(f"invalid arm side {side!r}")
        try:
            q = [float(value) for value in values]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"home pose for {side} must be a numeric vector") from exc
        if not q or not all(math.isfinite(value) for value in q):
            raise ValueError(f"home pose for {side} must contain finite joint values")
        poses[side] = [round(value, 10) for value in q]

    rendered = _replace_start_qpos_block(source, poses, path.name)
    eef_poses = None
    if start_eef_pose is not None:
        existing_eef = collection.get("start_eef_pose") or {}
        if not isinstance(existing_eef, dict):
            raise RuntimeError(
                f"`collection.start_eef_pose` is not an object in {path.name}"
            )
        eef_poses = dict(existing_eef)
        for side, values in start_eef_pose.items():
            if side not in start_qpos:
                raise ValueError(
                    f"RDK TCP pose for {side} has no matching captured qpos"
                )
            try:
                pose = [float(value) for value in values]
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"RDK TCP pose for {side} must be a numeric vector"
                ) from exc
            if len(pose) != 7 or not all(math.isfinite(value) for value in pose):
                raise ValueError(
                    f"RDK TCP pose for {side} must be 7 finite values"
                )
            quat_norm = math.sqrt(sum(value * value for value in pose[3:]))
            if quat_norm <= 1e-12:
                raise ValueError(f"RDK TCP pose for {side} has a zero quaternion")
            eef_poses[side] = [round(value, 10) for value in pose]
        rendered = _replace_collection_pose_block(
            rendered, "start_eef_pose", eef_poses, path.name
        )
    reparsed = yaml.safe_load(rendered) or {}
    saved = (reparsed.get("collection") or {}).get("start_qpos")
    if saved != poses:
        raise RuntimeError(
            f"write-back validation failed for collection.start_qpos in {path.name}"
        )
    if eef_poses is not None:
        saved_eef = (reparsed.get("collection") or {}).get("start_eef_pose")
        if saved_eef != eef_poses:
            raise RuntimeError(
                f"write-back validation failed for collection.start_eef_pose "
                f"in {path.name}"
            )

    _write_task(path, source, rendered)
    return path


def _write_task(path: Path, source: str, rendered: str) -> None:
    """Atomically replace a task unless another dashboard edit landed first."""
    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as tmp:
            temp_path = tmp.name
            os.fchmod(tmp.fileno(), path.stat().st_mode & 0o777)
            tmp.write(rendered)
            tmp.flush()
            os.fsync(tmp.fileno())
        with _write_lock:
            if path.is_symlink() or path.read_bytes() != source.encode("utf-8"):
                raise ValueError("Task settings changed during save. Reopen the task and try again.")
            os.replace(temp_path, path)
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)


def _replace_start_qpos_block(source: str, poses: dict[str, list[float]], name: str) -> str:
    """Render just the conventional top-level ``collection.start_qpos`` block."""
    return _replace_collection_pose_block(source, "start_qpos", poses, name)


def _replace_collection_pose_block(
    source: str, key: str, poses: dict[str, list[float]], name: str
) -> str:
    """Render one conventional side-keyed pose block under ``collection``."""
    lines = source.splitlines(keepends=True)
    collection_index = next(
        (
            index
            for index, line in enumerate(lines)
            if re.match(r"^collection:\s*(?:#.*)?(?:\r?\n)?$", line)
        ),
        None,
    )
    if collection_index is None:
        raise RuntimeError(f"no top-level `collection` block in {name}")
    collection_end = next(
        (
            index
            for index in range(collection_index + 1, len(lines))
            if lines[index].strip()
            and not lines[index].lstrip().startswith("#")
            and not lines[index][0].isspace()
        ),
        len(lines),
    )
    start_index = None
    child_indent = "  "
    for index in range(collection_index + 1, collection_end):
        match = re.match(
            rf"^(\s+){re.escape(key)}:\s*(?:#.*)?(?:\r?\n)?$", lines[index]
        )
        if match:
            start_index = index
            child_indent = match.group(1)
            break

    block = [f"{child_indent}{key}:\n"]
    for side, q in poses.items():
        vector = yaml.safe_dump(q, default_flow_style=True, width=10_000).strip()
        block.append(f"{child_indent}  {side}: {vector}\n")

    if start_index is None:
        insert_at = collection_end
        while insert_at > collection_index + 1 and not lines[insert_at - 1].strip():
            insert_at -= 1
        lines[insert_at:insert_at] = block
    else:
        start_indent = len(child_indent)
        block_end = next(
            (
                index
                for index in range(start_index + 1, collection_end)
                if lines[index].strip()
                and not lines[index].lstrip().startswith("#")
                and len(lines[index]) - len(lines[index].lstrip()) <= start_indent
            ),
            collection_end,
        )
        # Comments immediately preceding the next collection key belong to that
        # key, not to start_qpos; retain them along with blank separators.
        replace_end = block_end
        while replace_end > start_index + 1 and (
            not lines[replace_end - 1].strip()
            or lines[replace_end - 1].lstrip().startswith("#")
        ):
            replace_end -= 1
        lines[start_index:replace_end] = block
    return "".join(lines)


def _head_comment(path: Path) -> str:
    """First descriptive ``#`` comment line of ``path`` ('' if none)."""
    try:
        for line in path.read_text().splitlines():
            text = line.strip()
            if not text.startswith("#"):
                break  # past the header comment block
            text = text.lstrip("#").strip()
            if text and not text.startswith("@package"):
                return text
    except OSError:
        pass
    return ""


def _maybe_str(cfg, key: str) -> str | None:
    """``cfg[key]`` as ``str``, or ``None`` if absent / unresolved (MISSING)."""
    if not OmegaConf.is_missing(cfg, key) and key in cfg:
        value = cfg.get(key)
        if value is not None:
            return str(value)
    return None


def _maybe_int(cfg, key: str) -> int | None:
    """``cfg[key]`` as ``int``, or ``None`` if absent / non-numeric / MISSING."""
    try:
        if OmegaConf.is_missing(cfg, key):
            return None
        value = cfg.get(key)
    except Exception:  # noqa: BLE001 - plain dict or anything without OmegaConf API
        value = cfg.get(key) if hasattr(cfg, "get") else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)
