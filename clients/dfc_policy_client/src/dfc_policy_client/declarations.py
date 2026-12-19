"""DFC's MORSL-style metadata. No skill imports, evaluation or execution."""

import json
import re

SCHEMA = "dfc.morsl.v1"
_PORT = {
    "type": "object", "required": ["type"], "additionalProperties": False,
    "properties": {
        "type": {"type": "string", "description": "Data type, e.g. PointCloud, Pose, JointVector, unknown."},
        "description": {"type": "string"}, "frame": {"type": "string"}, "unit": {"type": "string"},
        "optional": {"type": "boolean"}, "default": {},
    },
}
_PORT_NAME = r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$"
_GROUPS = ("inputs", "outputs", "parameters")
DECLARATION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "description": "Describe data inputs, named results, semantic parameters (tuning/intent) and "
                   "preconditions to verify before use. Use empty maps/lists where appropriate. "
                   "Describe actual behavior only. This metadata does not bind arguments or authorize motion.",
    "required": [*_GROUPS, "preconditions"],
    "properties": {
        "schema": {"type": "string", "enum": [SCHEMA]},
        **{k: {"type": "object", "propertyNames": {"pattern": _PORT_NAME},
               "additionalProperties": _PORT} for k in _GROUPS},
        "preconditions": {"type": "array", "items": {"type": "string"}},
    },
}
WIRING_FIELDS = ("producer", "output", "consumer", "input")


def normalize(value):
    """Validate at both sides of the wire and detach any caller-owned containers."""
    if (not isinstance(value, dict) or value.get("schema", SCHEMA) != SCHEMA
            or value.keys() - DECLARATION_SCHEMA["properties"].keys()
            or not set(DECLARATION_SCHEMA["required"]) <= value.keys()):
        raise ValueError("declaration requires inputs, outputs, parameters and preconditions")
    try:
        encoded = json.dumps({"schema": SCHEMA, **value}, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("declaration must contain finite JSON data") from exc
    if len(encoded) > 12288:
        raise ValueError("declaration exceeds 12 KiB of JSON")

    def text(s):
        return isinstance(s, str) and s.strip() and len(s) <= 512

    conditions = value["preconditions"]
    if not isinstance(conditions, list) or not all(text(c) for c in conditions):
        raise ValueError("preconditions must be a list of nonempty strings up to 512 characters")
    for section in _GROUPS:
        if not isinstance(value[section], dict):
            raise ValueError(f"declaration.{section} must map names to typed ports")
        for key, port in value[section].items():
            if (not isinstance(key, str) or not re.fullmatch(_PORT_NAME, key)
                    or not isinstance(port, dict) or not text(port.get("type"))
                    or port.keys() - _PORT["properties"].keys()
                    or not all(text(port[k]) for k in ("description", "frame", "unit") if k in port)
                    or type(port.get("optional", False)) is not bool):
                raise ValueError(f"invalid declaration.{section} port {key!r}")
    if value["inputs"].keys() & value["parameters"].keys():
        raise ValueError("inputs and parameters must use distinct names")
    return json.loads(encoded)


def validate_inspect(args):
    if (set(args) == {"code"} and isinstance(args["code"], str) and args["code"].strip()
            or set(args) in ({"skill"}, {"skill", "declaration_only"})
            and isinstance(args["skill"], str) and args["skill"].strip()
            and type(args.get("declaration_only", False)) is bool):
        return
    raise ValueError("inspect requires either skill or code")


def validate_wiring(args):
    if set(args) != set(WIRING_FIELDS) or not all(
        isinstance(s, str) and s.strip() and len(s) <= 256 for s in args.values()
    ):
        raise ValueError("check_wiring requires producer, output, consumer and input names")


def check_edge(producer, output, consumer, input):
    """Conservative compatibility of a single declared edge. Never runs a graph."""
    src = producer["outputs"].get(output)
    dst = consumer["inputs"].get(input)
    if src is None or dst is None:
        raise ValueError("unknown output or input port")
    reasons = []
    if src["type"].lower() in {"unknown", "any", "object"}:
        reasons.append("unresolved output type")
    for key in ("type", "frame", "unit"):
        if src.get(key) != dst.get(key):
            reasons.append(f"{key} mismatch ({src.get(key)!r} -> {dst.get(key)!r})")
    if src.get("optional") and not dst.get("optional"):
        reasons.append("optional output requires a presence check")
    return {"compatible": not reasons, "reasons": reasons,
            "preconditions": {"producer": producer["preconditions"], "consumer": consumer["preconditions"]}}
