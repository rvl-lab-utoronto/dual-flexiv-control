"""The rig interface: what a skill may rely on, derived from the rig's own files.

A rig's configuration answers two questions in the same entries: what the rig
offers (which arms and cameras, the shape and rate of every stream, how depth
is made, where things are) and how this machine provides it (serials, ports,
driver flags, model servers). Only the first is a contract. ``derive`` projects
it out of a composed configuration as plain data:

- ``arms``, ``cameras``, ``depth``: the devices and their skill-visible settings;
- ``streams``: every stream the arms, cameras and depth nodes publish, built by
  the same functions the nodes declare them with, so there is no second
  definition; element names and units come from the recorder's table. The
  teleoperation leaders (``factr/...``) are the operator's input device, not
  something a skill is offered, and are left out;
- ``commands``: the action row of a joint-position run, from the layout class;
- ``models``: the robot model files the planner and workspace gate load, by
  content hash, and where each arm is mounted;
- ``calibration``: the facts of the rig's one calibration file.

Two digests name that content. ``contract`` covers the structure a skill is
written against: devices, streams, the action row, the models, and which
calibration facts exist. Two backends with the same contract offer a skill the
same interface. ``digest`` also covers the calibration's values, so it changes
when the rig is recalibrated: a simulation of this rig is current only while
it was built from this digest. ``gaps`` lists what a skill relies on that no
rig file declares yet. Nothing here changes how a run behaves.

    python -m dual_flexiv_control.rig_interface bimanual --runtime runtime
    python -m dual_flexiv_control.rig_interface bimanual --runtime runtime --live
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

VERSION = 1
# Labels and notes: they describe the document, not the rig.
_UNHASHED = ("rig", "gaps", "contract", "digest")


class InterfaceError(ValueError):
    """The rig's files do not add up to an interface; the message says why."""


def _plain(value):
    """Config and NumPy values as the JSON they are written as."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    raise InterfaceError(f"cannot write {type(value).__name__} in a rig interface")


def _file(path: Path, root: Path) -> dict:
    return {"file": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _tree(folder: Path) -> str:
    """One hash for every file under ``folder``, by relative name and content."""
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        total.update(str(path.relative_to(folder)).encode() + b"\0")
        total.update(hashlib.sha256(path.read_bytes()).digest())
    return total.hexdigest()


def _stream(spec, source: str) -> dict:
    from .collection.full_rate import value_metadata

    stream = {"shape": list(spec.sample_shape), "dtype": spec.dtype,
              "rate_hz": None if spec.rate_hz is None else float(spec.rate_hz), "of": source}
    if len(spec.sample_shape) == 1:  # a vector: the recorder's table names its elements
        names, units = value_metadata(spec.name, spec.dim)
        if "unknown" not in units:
            stream.update(names=names, units=units)
    elif source.startswith("depth."):
        stream.update(units="m")  # StereoDepthInterface publishes metres
    return stream


def _streams(config) -> dict:
    from .cameras import camera_specs
    from .interfaces.flexiv.interface import arm_stream_specs
    from .interfaces.stereo_depth import depth_stream_spec

    found: dict[str, dict] = {}

    def add(specs, source):
        for spec in specs:
            if spec.name in found:
                raise InterfaceError(f"{source} and {found[spec.name]['of']} both publish {spec.name}")
            found[spec.name] = _stream(spec, source)

    for side in sorted(config.arms):
        add(arm_stream_specs(side, config.arms[side]), f"arms.{side}")
    for name in sorted(config.cameras):
        add(camera_specs(name, config.cameras[name]), f"cameras.{name}")
    for name in sorted(config.depth or {}):
        if name in config.cameras:
            add([depth_stream_spec(config.cameras[name], config.depth[name].stream(name))], f"depth.{name}")
    return dict(sorted(found.items()))


def _commands(config) -> dict:
    """The action row a joint-position run fills, one block per arm the rig lets a run drive."""
    from .collection.full_rate import value_metadata
    from .layout import DFCStateActionLayout

    sides = [side for side in sorted(config.arms) if config.arms[side].control_enabled]
    if not sides:
        return {"row": [], "size": 0}
    layout = DFCStateActionLayout.from_arms(config.arms, ["q"], sides)
    row = []
    for side in layout.sides:
        field, size = layout.field(side), layout.action_dof(side)
        row.append({"side": side, "control": str(config.arms[side].control.kind), "field": field,
                    "at": layout.primary_slice(side).start, "size": size,
                    "units": value_metadata(field, size)[1],
                    "gripper_at": layout.gripper_index(side),
                    "gripper_units": value_metadata(f"cmd/{side}/gripper", 1)[1][0]})
    return {"row": row, "size": int(layout.action_dim), "names": list(layout.action_names)}


def _models(config) -> dict:
    from .tools import mesh_collision, rig_model
    from .tools.kinematics import DEFAULT_URDF
    from .visualization import geometry

    root = geometry.ASSETS
    placements = {str(cam.placement) for cam in config.cameras.values()}
    models = {
        "arm_urdf": _file(DEFAULT_URDF, root),
        "collision_hulls": _file(mesh_collision.HULLS, root),
        "mount_collision": _file(rig_model.MOUNT_MODEL, root),
        "meshes_sha256": _tree(root / "meshes"),
        "mounts": {side: {"translation": _plain(geometry.MOUNTS[side]["translation"]),
                          "rot": _plain(geometry.MOUNTS[side]["rot"])}
                   for side in sorted(config.arms) if side in geometry.MOUNTS},
    }
    if any(arm.gripper.enabled or arm.tool_name for arm in config.arms.values()):
        models["gripper_urdf"] = _file(geometry.GRIPPER_URDF, root)
    wrists = {side: _file(geometry.WRIST_CAMERA_URDFS[side], root)
              for side in sorted(geometry.WRIST_CAMERA_URDFS) if f"wrist_{side}" in placements}
    if wrists:
        models["wrist_camera_urdfs"] = wrists
    if "static" in placements:
        models["static_camera_urdf"] = _file(geometry.STATIC_CAMERA_URDF, root)
    return models


def _calibration(config):
    """The facts of the rig's one calibration file, without its provenance or any task settings left in it."""
    from . import rig_calibration
    from .scene_depth import scene_calibration_path, scene_camera

    path = scene_calibration_path(config)
    if path is None:
        return None
    try:
        data = rig_calibration.read(path)
    except rig_calibration.CalibrationError as exc:
        raise InterfaceError(str(exc)) from None
    facts = {key: data[key] for key in sorted(rig_calibration.CALIBRATION_KEYS - {"calibration_sources"})
             if key in data}
    return {"file": str(config.depth[scene_camera(config.depth)].calibration_file), "facts": _plain(facts)}


def _gaps(config, interface) -> list[str]:
    unnamed = sorted({name.split("/", 1)[1] if spec["of"].startswith("arms.") else name.rsplit("/", 1)[1]
                      for name, spec in interface["streams"].items()
                      if "units" not in spec and spec["dtype"] != "uint8"})
    gaps = [
        "frames: no stream declares the frame it is expressed in; that is in comments and documentation only",
        *([f"units: the recorder's table has none for {', '.join(unnamed)}"] if unnamed else []),
        "command rate and joint speed limit: the skill server runs skills at its own defaults in code, and "
        "the control service takes its speed limit from the task (task.eval.coeffs.max_joint_vel); "
        "no rig file states either",
        "time: every reader uses the wall clock; a backend cannot supply its own",
        "arm and gripper model: the rig file names a controller tool profile, not a model; "
        "the code loads one arm model and one gripper model for every arm",
        "gripper width and force range: read from the device at run time",
        "streams a skill may read that no rig node publishes: <side>/wrench_tcp_j7, j7_drift and j7_load "
        "come from the optional dfc-j7-drift service",
    ]
    if interface["calibration"] is None:
        gaps.append("calibration: this rig names no calibration file, so it has no camera, tool or scene facts")
    missing = [side for side in config.arms if side not in interface["models"]["mounts"]]
    if missing:
        gaps.append(f"mounts: no mount pose is known for {', '.join(sorted(missing))}")
    return gaps


def _hash(content) -> str:
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def digest(interface: dict) -> str:
    """Names everything, calibration values included: the same rig facts always give the same digest."""
    return _hash({key: value for key, value in interface.items() if key not in _UNHASHED})


def contract(interface: dict) -> str:
    """Names the structure a skill is written against: a recalibration leaves it unchanged."""
    content = {key: value for key, value in interface.items() if key not in _UNHASHED}
    if content.get("calibration") is not None:
        content["calibration"] = sorted(content["calibration"]["facts"])
    return _hash(content)


def derive(config, rig: str = "") -> dict:
    """The interface of a composed configuration (see the module docstring)."""
    arms = {}
    for side in sorted(config.arms):
        arm = config.arms[side]
        grip = arm.gripper
        arms[side] = {
            "dof": int(arm.dof), "rate_hz": float(arm.rate_hz), "wrench_frame": str(arm.wrench_frame),
            "controlled": bool(arm.control_enabled),
            "gripper": None if not grip.enabled else {
                "velocity_m_s": float(grip.velocity), "default_force_n": float(grip.force),
                "move_rate_hz": float(grip.move_rate_hz), "deadband": float(grip.deadband),
                **{f"{key}_m": float(value) for key in ("open_width", "closed_width")
                   if (value := getattr(grip, key)) is not None}},
        }
    cameras = {name: {"placement": str(cam.placement), "width": int(cam.width), "height": int(cam.height),
                      "fps": float(cam.fps), "views": [str(view) for view in cam.views]}
               for name, cam in sorted(config.cameras.items())}
    depth = {name: {"left": str(cfg.left), "right": str(cfg.right), "rate_hz": float(cfg.rate_hz),
                    "during_runs": bool(cfg.during_runs), "min_depth_m": float(cfg.min_depth_m),
                    "max_depth_m": float(cfg.max_depth_m)}
             for name, cfg in sorted((config.depth or {}).items()) if name in config.cameras}
    interface = {
        "version": VERSION, "rig": str(rig), "arms": arms, "cameras": cameras, "depth": depth,
        "streams": _streams(config), "commands": _commands(config), "models": _models(config),
        "calibration": _calibration(config),
    }
    interface["gaps"] = _gaps(config, interface)
    interface["contract"] = contract(interface)
    interface["digest"] = digest(interface)
    return interface


def load(rig: str, runtime_dir=None, overrides=()) -> dict:
    """The interface of ``conf/rig/<rig>.yaml`` as a skill run composes it."""
    from .session import compose_config

    selected = [f"rig={rig}", "policy=skills", *overrides]
    if runtime_dir is not None:
        selected.append(f"runtime.runtime_dir={Path(runtime_dir).absolute()}")
    return derive(compose_config(selected), rig)


def stream_differences(interface: dict, entries) -> dict:
    """How published streams differ from the declared ones.

    ``entries``: what a stream registry discovers. ``missing``: declared and not
    published. ``different``: published with another shape or dtype.
    ``undeclared``: published and not part of the interface (the leaders, other services).
    """
    published = {entry.name: entry for entry in entries}
    declared = interface["streams"]
    different = []
    for name in sorted(declared.keys() & published.keys()):
        want, have = declared[name], published[name]
        if list(have.sample_shape) != want["shape"] or have.dtype != want["dtype"]:
            different.append(f"{name}: declared {want['dtype']} {want['shape']}, "
                             f"published {have.dtype} {list(have.sample_shape)}")
    return {"missing": sorted(declared.keys() - published.keys()), "different": different,
            "undeclared": sorted(published.keys() - declared.keys())}


def _live(runtime: Path):
    from .streams.registry import StreamRegistry

    try:
        session = json.loads((runtime / "session.json").read_text())
    except (OSError, ValueError) as exc:
        raise InterfaceError(f"no session is described under {runtime}: {exc}") from None
    entries = StreamRegistry(str(runtime), session["run_id"]).discover()
    return session, list(entries.values() if isinstance(entries, dict) else entries)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rig_interface", description=__doc__.split("\n")[0])
    parser.add_argument("rig", help="rig name, as in conf/rig/<rig>.yaml")
    parser.add_argument("--runtime", type=Path, default=Path("runtime"),
                        help="runtime directory the rig's calibration file is under")
    parser.add_argument("--json", action="store_true", help="print the whole interface as JSON")
    parser.add_argument("--live", action="store_true",
                        help="compare with the streams the session under --runtime publishes now")
    args = parser.parse_args(argv)
    try:
        interface = load(args.rig, args.runtime)
        if args.json:
            print(json.dumps(interface, indent=1, sort_keys=True))
            return 0
        calibration = interface["calibration"]
        print(f"rig {args.rig}  contract {interface['contract'][:12]}  "
              f"with calibration values {interface['digest'][:12]}")
        for side, arm in interface["arms"].items():
            print(f"  arm {side}: {arm['dof']} joints at {arm['rate_hz']:g} Hz, "
                  f"{'driven' if arm['controlled'] else 'read only'}, "
                  f"{'gripper' if arm['gripper'] else 'no gripper'}")
        for name, cam in interface["cameras"].items():
            made = f", depth at {interface['depth'][name]['rate_hz']:g} Hz" if name in interface["depth"] else ""
            print(f"  camera {name}: {cam['width']}x{cam['height']} at {cam['fps']:g} Hz, "
                  f"views {', '.join(cam['views'])}{made}")
        print(f"  streams: {len(interface['streams'])}   action row: {interface['commands']['size']} values")
        print("  calibration: " + (f"{calibration['file']} ({', '.join(calibration['facts'])})"
                                   if calibration else "none"))
        print("  not declared by any rig file yet:")
        for gap in interface["gaps"]:
            print(f"    - {gap}")
        if args.live:
            session, entries = _live(args.runtime.absolute())
            if session.get("rig") != args.rig:
                raise InterfaceError(f"the session under {args.runtime} runs rig {session.get('rig')!r}")
            found = stream_differences(interface, entries)
            print(f"  live session {session['run_id']}: {len(entries)} streams published")
            for kind in ("missing", "different"):
                print(f"    {kind}: {len(found[kind])}" + ("".join(f"\n      {item}" for item in found[kind])))
            leaders = [name for name in found["undeclared"] if name.startswith("factr/")]
            others = [name for name in found["undeclared"] if not name.startswith("factr/")]
            print(f"    outside the interface: {len(leaders)} teleoperation leader streams"
                  + (f", and {', '.join(others)}" if others else ""))
    except InterfaceError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
