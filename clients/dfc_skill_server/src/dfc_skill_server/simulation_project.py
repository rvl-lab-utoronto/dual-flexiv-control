"""A simulation project is a set of text files. Only the disposable check worker loads it."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

from dfc_policy_client.session import validate_simulation_files as validate_files


def digest(files):
    """Identify the complete source and asset snapshot independent of file order."""
    validate_files(files)
    content = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


_EMPTY = '''"""Ideal joint tracking on an empty rig. No contact or force model.

Replace build and the simulation class to define your own world. Import helpers
with 'from .physics import ...'. Load assets relative to Path(__file__).parent.
Use the observation passed to advance for feedback to the next skill step.
"""
import numpy as np


def build(rig, obs, held, blocks, sensors):
    # obs seeds the measured state. held["q"] is the commanded position.
    return Tracking(rig, obs, sensors)


class Tracking:
    def __init__(self, rig, obs, sensors):
        self.rig, self.sensors = rig, sensors
        self.ticks = 0
        self.publish(obs["observation.state"])

    def publish(self, state):
        self.state = np.array(state, copy=True)
        self.sensors.append({s + "/q": self.state[sl] for s, sl in self.rig.q_slices.items()})

    def advance(self, commands, robot, obs):
        # One interval of 1 / self.rig.rate_hz seconds per call.
        q = {s: cmd[self.rig.layout.field(s)] for s, cmd in commands.items()}
        obs["observation.state"] = self.rig.pack_q(q)
        self.ticks += 1
        self.publish(obs["observation.state"])

    def metrics(self):
        return {"model": "ideal joints only", "ticks": self.ticks, "final_q": self.state.tolist()}
'''


_JENGA = '''"""Editable Jenga world. All coordinates are in the tabletop frame.

Explicit poses override scene.json. Without either, detection uses the fresh
observation and may miss occluded and stacked blocks.
"""
import json
from pathlib import Path

from .manipulation import Simulation
from .preview import preview
from .registration import detect_blocks


def _offline(side, request):
    # ArmDynamics falls back to the local URDF model. No external endpoints.
    raise RuntimeError("offline project")


def build(rig, obs, held, blocks, sensors):
    rgb = obs.get("scene.left", obs.get("observation.images.static_left"))
    origin = "provided"
    scene = Path(__file__).with_name("scene.json")
    if blocks is None and scene.exists():
        blocks = json.loads(scene.read_text())["blocks"]
        origin = "saved_scene"
    if blocks is None:
        depth = obs.get("scene.depth_m")
        origin = "static_rgb" if depth is None else "static_rgb_depth"
        blocks = detect_blocks(rig.parameters, rgb, depth)
        if not len(blocks):
            raise ValueError("No flat blocks detected. Supply poses or [] for an empty table.")
    if "left" in rig.sides:
        obs["observation.gripper.left"] = 0.
    sim = Jenga(rig, obs, held, blocks, sensors=sensors, model_query=_offline)
    sim.rgb, sim.origin = rgb, origin
    return sim


class Jenga(Simulation):
    def metrics(self):
        return {**self.world.metrics(), "registration": self.origin,
                "initial_xyz_wxyz": self.world.initial.round(8).tolist(),
                "final_xyz_wxyz": self.world.blocks.round(8).tolist(),
                "dynamics": {s: arm.report for s, arm in self.arms.items()}}

    def image(self):
        w = self.world
        return preview(self.rig.parameters, self.rgb, w.initial, w.blocks, w.paths)
'''


def template_files(name, blocks=None):
    """Snapshot the host's editable physics at creation. Never load project code here."""
    if name == "empty":
        return {"simulator.py": _EMPTY}
    if name != "jenga":
        raise ValueError("expected a jenga or empty simulation template")
    from dual_flexiv_control import real2sim

    directory = Path(real2sim.__file__).parent
    files = {"simulator.py": _JENGA}
    if blocks is not None:
        files["scene.json"] = json.dumps({"blocks": blocks}, allow_nan=False)
    for part in ("manipulation", "registration", "scene", "servo", "preview", "dynamics", "urdf_dynamics"):
        path = directory / f"{part}.py"
        # A bytecode-only install can still use its bundled implementation.
        if not path.exists():
            files["simulator.py"] = _JENGA.replace("from .", "from dual_flexiv_control.real2sim.")
            return files
        files[path.name] = path.read_text(encoding="utf-8")
    validate_files(files)
    return files


@contextmanager
def _project(files):
    """Load under a unique package in worker scratch space, without changing sys.path."""
    validate_files(files)
    with tempfile.TemporaryDirectory(prefix="simulation_") as tmp:
        root = Path(tmp)
        for name, text in files.items():
            (root / name).write_text(text, encoding="utf-8")
        # Like real2sim, projects are a child of dual_flexiv_control so the
        # original physics modules' parent-relative framework imports still work.
        package = "dual_flexiv_control." + root.name
        spec = importlib.util.spec_from_file_location(package, root / "simulator.py",
                                                     submodule_search_locations=[tmp])
        module = importlib.util.module_from_spec(spec)
        sys.modules[package] = module
        try:
            spec.loader.exec_module(module)
            yield module
        finally:
            for key in tuple(sys.modules):
                if key == package or key.startswith(package + "."):
                    sys.modules.pop(key, None)


def _diagnostic(exc):
    """Report the nearest editable line without forwarding the worker traceback."""
    import traceback

    location = ""
    for frame, line in traceback.walk_tb(exc.__traceback__):
        filename = Path(frame.f_code.co_filename)
        if filename.name == "<experiment>" or filename.parent.name.startswith("simulation_"):
            location = f"{filename.name}:{line} "
    return f"{location}{type(exc).__name__}: {exc}"[:3000]


def run(rig, obs, spec, program, options):
    """Worker only. Project code receives a frozen snapshot and local simulated feedback."""
    import numpy as np

    from .execute import jsonable, preflight
    from .frozen_sensors import load_sensors
    from .sim_sensors import SimSensors
    from .workspace import _jpeg

    blank = np.zeros((32, 32, 3), np.uint8)
    try:
        obs = {k: v for k, v in obs.items()
               if not k.startswith(("observation.wrench.", "observation.gripper_force."))}
        sensors = SimSensors(rig.rate_hz, load_sensors(obs))
        with _project(spec["files"]) as module:
            sim = module.build(rig, obs, options["held"], spec.get("blocks"), sensors)
            if not callable(getattr(sim, "advance", None)) or not callable(getattr(sim, "metrics", None)):
                raise ValueError("build must return a simulation with advance and metrics methods")
            report = {"ok": True, "rows": 0}
            if program.exists():
                report = preflight(rig, program.read_text(), "program.py", obs,
                                   simulation=sim, sensors=sensors.streams,
                                   model_query=getattr(sim, "query", None), **options)
                if "controller_preview" in report:
                    report["controller_preview"] = (
                        "Controller requests validated. Their simulated effect depends on this project."
                    )
            metrics = sim.metrics()
            if not isinstance(metrics, dict):
                raise ValueError("metrics() must return a dictionary")
            if "experiment" in spec:
                scope = {"__package__": module.__package__, "__file__": module.__file__,
                         "rig": rig, "obs": obs, "sim": sim, "np": np}
                exec(compile(spec["experiment"], "<experiment>", "exec"), scope)
                if not isinstance(scope.get("result"), dict):
                    raise ValueError("experiment must set result to a dictionary")
                metrics = {**metrics, "experiment": scope["result"]}
            report["simulation"] = jsonable(metrics)
            if len(json.dumps(report, allow_nan=False)) > (64 << 10) - 128:
                raise ValueError("reduce simulation report to under 64 KiB")
            rgb = sim.image() if hasattr(sim, "image") else None
            report["image"] = _jpeg(blank if rgb is None else rgb)
    except (Exception, SystemExit) as exc:
        report = {"ok": False, "rows": 0, "stage": "simulation_project",
                  "error": _diagnostic(exc),
                  "simulation": {}, "image": _jpeg(blank)}
    report["project_version"] = 1
    return report
