"""Expand small Claude edits locally, using the server's revision-checked save."""

from __future__ import annotations

import hashlib

MAX_EDITS = 32
_MAX_SUMMARY = 512


def validate_source(source):
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 48 << 10:
        raise ValueError("source must be a nonempty program of at most 48 KiB")


def validate_edits(edits):
    if not isinstance(edits, list) or not 1 <= len(edits) <= MAX_EDITS:
        raise ValueError(f"supply 1 to {MAX_EDITS} replacements in edits")
    for index, edit in enumerate(edits, 1):
        if (not isinstance(edit, dict) or set(edit) != {"old", "new"}
                or not isinstance(edit["old"], str) or not edit["old"]
                or not isinstance(edit["new"], str)):
            raise ValueError(f"edit {index} requires nonempty old text and a new string")


def apply_edits(source, edits):
    """Locate every replacement in the same original before changing anything."""
    spans = []
    for index, edit in enumerate(edits, 1):
        old = edit["old"]
        start = source.find(old)
        if start < 0:
            raise ValueError(f"edit {index} has no exact match. Inspect the current source and retry.")
        if source.find(old, start + 1) >= 0:
            raise ValueError(f"edit {index} matches multiple places. Include more surrounding text.")
        spans.append((start, start + len(old), index, edit["new"]))

    parts = []
    cursor = 0
    for start, end, index, new in sorted(spans):
        if start < cursor:
            raise ValueError(f"edit {index} overlaps another edit. Combine them into one replacement.")
        parts.extend((source[cursor:start], new))
        cursor = end
    parts.append(source[cursor:])
    updated = "".join(parts)
    if updated == source:
        raise ValueError("edits leave the source unchanged")
    validate_source(updated)
    return updated


def save_design(request, **args):
    """Keep expanded source out of model history and leave the original tool input intact."""
    if "edits" in args:
        name = args["name"]
        option = request.data["context"]["options"][name]
        record = request.tool("inspect", skill=name)
        source = record.get("source")
        if (record.get("ok") is not True or record.get("error") or record.get("read_only")
                or record.get("name") != name or type(record.get("revision")) is not int
                or record["revision"] != args["revision"]
                or not isinstance(source, str) or record.get("digest") != option.get("digest")
                or hashlib.sha256(source.encode()).hexdigest() != option.get("digest")):
            raise ValueError(f"could not verify {name} revision {args['revision']}. Inspect it before retrying.")
        args["source"] = apply_edits(source, args.pop("edits"))

    summary = args.get("summary", "").encode()
    truncated = len(summary) > _MAX_SUMMARY
    if truncated:
        suffix = "…"
        prefix = summary[:_MAX_SUMMARY - len(suffix.encode())].decode(errors="ignore")
        args["summary"] = prefix.rstrip() + suffix
    result = request.tool("design", **args)
    if truncated and result.get("ok") is True:
        result = {**result, "summary_truncated": True}
    return result
