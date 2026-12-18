"""Evaluate only the post-lift drop decision in the supplied skill snapshot."""

import ast
from functools import lru_cache
from pathlib import Path


def _one(items, label):
    matches = list(items)
    if len(matches) != 1:
        raise ValueError(f"unsupported jenga_take_out layout: expected one {label}")
    return matches[0]


@lru_cache(maxsize=2)
def _branch(source):
    """Keep the skill's threshold calculations and condition, excluding motion."""
    tree = ast.parse(source)
    take = _one((node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "jenga_take_out"),
                "jenga_take_out")
    loop = _one((node for node in take.body if isinstance(node, ast.For)
                 and ast.unparse(node.iter) == "('lift', 'carry')"), "lift loop")
    start = _one((i for i, node in enumerate(loop.body)
                  if ast.unparse(node) == "yield from follow(moves[name], g_closed)"),
                 "lift motion")
    drop = _one((node for node in loop.body if isinstance(node, ast.If)
                 and isinstance(node.body[-1], ast.Return)
                 and ast.unparse(node.body[-1]).startswith("return finish('dropped',")),
                "post-lift dropped branch")
    if loop.body[-1] is not drop or drop.orelse:
        raise ValueError("unsupported control flow after the drop check")
    # Older revisions only read width. Newer ones set up a force threshold
    # before lifting, then read both sensors immediately after the lift.
    setup = [node for node in take.body if isinstance(node, ast.Assign)
             and ast.unparse(node.targets[0]) in ("squeeze_n", "squeeze_held_n")]
    check = loop.body[start + 1:-1]
    result = ast.Assign(targets=[ast.Name(id="dropped", ctx=ast.Store())], value=drop.test)
    module = ast.Module(body=[*setup, *check, result], type_ignores=[])
    return compile(ast.fix_missing_locations(module), "<post-lift decision>", "exec")


def decide(skills, case) -> str:
    """Return 'dropped', 'continue' or 'unknown' for one frozen observation."""
    source = _one((text for path, text in skills.files().items()
                   if Path(path).name == "jenga_sweep.py"), "jenga_sweep.py")
    branch = _branch(source)
    width = None if case.get("width_stale") else case["width_mm"]
    force = None if case.get("force_stale") else case["force_n"]
    if ((width is None or "width_now" not in branch.co_names)
            and (force is None or "squeeze_now" not in branch.co_names)):
        return "unknown"
    env = {
        "__builtins__": {"float": float, "min": min, "round": round},
        "name": "lift",
        "take": {"grip_width_mm": case.get("held_mm")},
        "grip_m": case["grip_mm"] / 1000,
        "options": case.get("options", {}),
        "width_now": lambda: None if width is None else width / 1000,
        "squeeze_now": lambda: force,
    }
    exec(branch, env)
    return "dropped" if env["dropped"] else "continue"
