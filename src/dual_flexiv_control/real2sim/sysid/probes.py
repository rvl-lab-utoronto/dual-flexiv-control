"""Read a frozen Jenga manifest, preserving the DFC recording partitions."""

import json


def manifest_from(snapshot):
    manifest = json.loads((snapshot / "manifest.json").read_text())
    sessions, episodes, names = {}, {}, set()
    for entry in manifest.get("episodes", []):
        if run := entry.get("run_id"):
            split = entry["split"]
            if sessions.setdefault(run, split) != split:
                raise ValueError("session overlap between splits")
            if episodes.setdefault(entry["id"], split) != split:
                raise ValueError("episode overlap between splits")
    for info in manifest["probes"]:
        name, split = info["name"], info["split"]
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown probe split {split!r}")
        if name in names or episodes.setdefault(info["episode"], split) != split:
            raise ValueError(f"duplicate probe or episode overlap at {name}")
        names.add(name)
    return manifest
