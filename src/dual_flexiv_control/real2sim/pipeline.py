"""Stage reproducible data revisions and fit the DFC replay model."""

import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from .. import rig_calibration
from ..tools.kinematics import DEFAULT_URDF, ArmKinematics
from ..tools.rig_model import base_in_mount
from . import contacts, records, scene, servo

HERE = Path(__file__).parent
SPLITS = ("train", "val", "test")


def save_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def effective_friction(events, mass):
    """F = mu * (1 + 2 * layers above) * mg under equal load sharing.

    Slot differences absorb uneven loading and binding. For aborted pushes
    the peak only gives a lower bound on static resistance.
    """
    groups = defaultdict(list)
    for event in events:
        travel = event["travel"][contacts.PREFIX :]
        advancing = (travel > 1) & (np.diff(travel, prepend=0) > 0)
        force = event["force"][contacts.PREFIX :]
        if advancing.sum() >= 3:
            load = np.median(force[advancing])
        else:
            load = max(event["force"])
        above = event["above"]
        groups[f"{above}:{event['slot']}"].append(load / ((1 + 2 * above) * 9.81 * mass))
    mu = {k: float(np.clip(np.median(v), 0.02, 0.65)) for k, v in groups.items()}
    return {"friction": float(np.median(list(mu.values()))), "by_slot": mu}


def observation(result):
    """Use the first independent wrist measurement, never the commanded distance."""
    block = result.get("block") or {}
    take = result.get("take") or {}
    if not block or not take.get("measured"):
        return None
    attempts = result.get("take_attempts") or [take]
    first = attempts[0]
    if first.get("slot") != block["slot"] or not first.get("out_m"):
        return None
    return {"layer": block["layer"], "slot": block["slot"], "out_mm": 1000 * first["out_m"]}


def stage(root, output, config, calibration):
    if config["block_mass_kg"] <= 0:
        raise ValueError("block mass must be positive")
    rig = rig_calibration.read(calibration)
    tool = np.array(rig["T_flange_tcp"])
    corpus = list(records.discover(root, config))
    if not corpus:
        raise ValueError(f"No committed Jenga episodes under {root}")
    entries = [item[0] for item in corpus]
    if any(e.get("excluded") == "pending metadata" for e in entries):
        raise ValueError("DFC commit in progress or missing sidecar. Retry after recording finishes.")
    manifest = {
        "episodes": entries,
        "config": config,
        "calibration_sha256": source_hash(calibration),
        "tool": tool.tolist(),
        "urdf_sha256": source_hash(DEFAULT_URDF),
        "mounts": {s: base_in_mount(s).tolist() for s in ("left", "right")},
        "code": {p.name: source_hash(p) for p in sorted(HERE.glob("*.py"))},
        "mujoco": mujoco.__version__,
    }
    revision = digest(manifest)[:16]
    parent = output / "snapshots"
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / revision
    if path.exists():
        return path
    grouped = {s: [t for e, tracks, _ in corpus if e["split"] == s for t in tracks] for s in SPLITS}
    if not grouped["train"] or not grouped["val"]:
        raise ValueError("need moving train and validation sessions, check config run IDs")
    weights = servo.fit(grouped["train"])
    manifest["servo"] = {s: servo.score(weights, grouped[s]) for s in ("train", "val")}
    model = ArmKinematics()
    windows = {s: [] for s in SPLITS}
    probes = []
    for entry, tracks, result in corpus:
        entry["contacts"] = 0
        for track in tracks:
            events, probe = contacts.register(track, result, model, tool, config, weights)
            if probe is None:
                continue
            name = f"probe_{len(probes):03d}"
            entry["contacts"] += len(events)
            windows[entry["split"]].extend(dict(ev, episode=entry["id"], probe=name) for ev in events)
            probes.append((name, entry, probe, observation(result)))
    counts = {s: len(events) for s, events in windows.items()}
    if min(counts["train"], counts["val"]) < 2:
        raise ValueError(f"need at least two train and validation contacts each, found {counts}")
    contact_model = effective_friction(windows["train"], config["block_mass_kg"])
    manifest.update(
        revision=revision,
        contact_counts=counts,
        probes=[],
        model={"servo": weights.tolist(), **contact_model},
    )
    arrays = {}
    manifest["events"] = {}
    for split, events in windows.items():
        if events:
            arrays[split + "_force"] = np.stack([ev["force"] for ev in events])
            arrays[split + "_scalars"] = np.stack(
                [np.r_[ev["above"], ev["slot"], ev["travel"]] for ev in events]
            )
        manifest["events"][split] = [
            {k: v for k, v in ev.items() if k not in ("force", "travel")} for ev in events
        ]
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        folder = Path(tmp)
        np.savez_compressed(folder / "probes.npz", **arrays)
        for name, entry, probe, target in probes:
            layers = probe["layers"]
            gap = probe["gap_m"]
            xml = scene.build_xml(config, layers, **contact_model, gap_m=gap)
            (folder / scene.tower_file(layers, gap)).write_text(xml)
            np.savez_compressed(folder / f"{name}.npz", **probe)
            manifest["probes"].append(
                {
                    "name": name,
                    "episode": entry["id"],
                    "split": entry["split"],
                    "layers": layers,
                    "camera": target,
                    "gap_m": gap,
                }
            )
        # Test qpos errors are computed only on an explicit test request.
        if grouped["test"]:
            np.savez_compressed(
                folder / "test_motion.npz",
                **{
                    f"{i}_{field}": getattr(t, field)
                    for i, t in enumerate(grouped["test"])
                    for field in ("q", "target")
                },
            )
        save_json(folder / "manifest.json", manifest)
        folder.rename(path)
    return path
