"""On-demand declarations for rollout skills. Never execute saved code."""

import ast
import re

from dfc_policy_client.declarations import normalize
from dual_flexiv_control.tools.declarations import contract, describe_arguments, port


def _infer(decl, record, entry):
    """Best-effort hints for pre-declaration programs. Never execute untrusted source."""
    designed = "revision" in record
    needs = decl["preconditions"]
    if designed or entry:
        decl["inputs"]["robot"] = port("Robot")
        decl["outputs"]["commands"] = port("CommandStream")
        needs.append("Active compatible rollout with a fresh observation and held targets")
    if "steps" in record:
        needs.extend(f"Step available: {step}" for step in dict.fromkeys(record["steps"]))
        return
    tree = ast.parse(record["source"])
    name = "run" if designed else record["name"]
    fn = next((f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == name), None)
    if fn is None:
        return
    if not designed:
        describe_arguments(decl, fn)
        if "robot" in decl["inputs"]:
            decl["inputs"]["robot"] = port("Robot")
        if not entry:
            decl["outputs"]["result"] = port(ast.unparse(fn.returns) if fn.returns else "unknown")
    if entry:
        needs.extend(f"Arm available: {side}" for side in entry.sides)
        needs.extend(f"Camera stream available: {view}" for view in entry.cameras)
        for key, arg in entry.arguments.items():
            spec = arg.spec
            decl["inputs"].pop(key, None)
            decl["parameters"][key] = port(spec.get("type", "unknown"), spec.get("unit"),
                                           **{k: spec[k] for k in ("default",) if k in spec})
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args:
            base = node.func.value
            if (isinstance(base, ast.Name) and base.id == "robot"
                    and node.func.attr in ("stream", "camera", "stream_age")
                    and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                condition = f"Stream referenced: {node.args[0].value[:128]}"
                if condition not in needs and len(needs) < 24:
                    needs.append(condition)
        if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name) and node.value.value.id == "robot"
                and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
                and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", node.slice.value)):
            key = node.slice.value
            if node.value.attr == "parameters" and key not in decl["inputs"] and len(decl["parameters"]) < 24:
                decl["parameters"].setdefault(key, port("unknown"))
            elif node.value.attr == "results" and isinstance(node.ctx, ast.Store) and len(decl["outputs"]) < 24:
                decl["outputs"].setdefault(key, port("unknown", optional=True))


def describe(record, entry=None):
    if "declaration" in record:
        inherited = record["declaration_revision"] != record["revision"]
        return {**record, "declaration_origin": "inherited" if inherited else "declared"}
    if entry and entry.declaration is not None:
        return {**record, "declaration": entry.declaration, "declaration_origin": "declared"}
    decl = contract()
    try:
        _infer(decl, record, entry)
        decl = normalize(decl)
    except (SyntaxError, ValueError, RecursionError, TypeError):
        decl = contract()
        decl["preconditions"].append("Unable to infer contract. Inspect the definition before use")
    return {**record, "declaration": decl, "declaration_origin": "inferred"}
