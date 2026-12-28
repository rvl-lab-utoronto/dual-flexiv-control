"""A simulated Jenga table for hardware-free sessions.

The table itself is simulated by RoboSimStudio in a program of its own
(``clients/dfc_sim_world``, under the interpreter in ``~/dfc-sim/.venv``): the
blocks, both arms with their hands, and the static stereo pair rendered through
the rig calibration, so a skill that measures the table from images sees what
its commands did. This module is the rig's side of it: what the world is built
from, and what a session's camera and arm nodes read and write.

A session opts in with ``DFC_SIM_WORLD=<folder>/world.json`` and
``runtime.sim=true`` while a world server serves that folder. The static camera
node then reports the arms' joints to the world and reads its frames, and the
fake arm whose hand opens reads the jaw from the state file beside the spec.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ENV = "DFC_SIM_WORLD"
PYTHON_ENV = "DFC_SIM_PYTHON"
REPO = Path(__file__).resolve().parents[3]
CLIENT = REPO / "clients" / "dfc_sim_world" / "src"
ASSETS = Path(__file__).resolve().parents[1] / "dashboard" / "assets" / "robot"
START_Q = {  # where the arms rested when the last recorded tower episode began
    "left": [-1.0249, -1.0548, 1.1691, 2.0099, -0.2166, 0.9276, -1.4958],
    "right": [0.9383, -0.6913, -0.5466, 2.2607, -0.5628, 0.8706, -0.6193],
}


class SimulatorMissing(RuntimeError):
    """RoboSimStudio is not installed where this rig looks for it."""


def link():
    """The file contract shared with the world server (``dfc_sim_world.link``)."""
    if str(CLIENT) not in sys.path:
        sys.path.append(str(CLIENT))
    from dfc_sim_world import link as module

    return module


def replay_folder(runtime) -> Path:
    """Where a page leaves its request for the served table to show a recorded run (``link().Replay``)."""
    return Path(runtime) / "agent" / "sim" / "replay"


def sim_python() -> Path:
    """The interpreter that has RoboSimStudio."""
    path = Path(os.environ.get(PYTHON_ENV) or Path.home() / "dfc-sim" / ".venv" / "bin" / "python")
    if not path.exists():
        raise SimulatorMissing(f"no simulator interpreter at {path}; install RoboSimStudio there or set {PYTHON_ENV}")
    return path


def sim_env() -> dict:
    """The environment of a simulator process: the client package and nothing of the rig's own."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    return {**env, "PYTHONPATH": str(CLIENT), "PYTHONUNBUFFERED": "1"}


def spec_path():
    path = os.environ.get(ENV)
    return Path(path) if path else None


def load_spec(path=None):
    path = Path(path) if path else spec_path()
    spec = json.loads(path.read_text())
    spec["dir"] = path.parent
    return spec


def open_state(spec, *, create=False):
    """The jaw command and measurement shared by the arm and the world."""
    return link().open_state(spec["dir"], float(spec.get("width", spec["parameters"]["gripper_max_open_m"])),
                             create=create)


class Scene:
    """The simulated table a run is on, for putting it back to how the run found it."""

    def __init__(self, world=None):
        self.folder = Path(world or os.environ[ENV]).parent

    def reset(self, stopped=lambda: False, timeout_s=30., settle_s=1.5):
        """Blocks back to the starting layout; returns once cameras have seen them at rest there."""
        shared = link()
        if shared.server(self.folder) is None:
            raise RuntimeError("no simulated table is being served")
        token = shared.request_reset(self.folder)
        deadline = time.monotonic() + timeout_s
        while (done := shared.reset_done(self.folder, token)) is None:
            if stopped():
                return
            if time.monotonic() > deadline:
                raise TimeoutError("the simulated table did not reset")
            time.sleep(.02)
        while time.time() < done + settle_s and not stopped():
            time.sleep(.02)


def rig_parameters(runtime, name="wooden_jenga_right"):
    """The static camera calibration and one task's parameters file, as a skill launch merges them."""
    runtime = Path(runtime)
    parameters = json.loads((runtime / "calibrations" / "static_stereo.json").read_text())
    parameters.update(json.loads((runtime / "calibrations" / f"{name}.parameters.json").read_text()))
    return parameters


def rig_arms(rig="bimanual"):
    """Each arm of the rig by serial, which is how a session's arm node finds its own entry."""
    from omegaconf import OmegaConf

    conf = OmegaConf.load(Path(__file__).resolve().parents[1] / "conf" / "rig" / f"{rig}.yaml")
    return {str(conf.arms[side].serial): {"side": side, "q": START_Q[side], "jaw": side == "right"} for side in START_Q}


#: A wrist camera's second imager, as the world names it, and how far right of the first it sits. The
#: rig's wrist cameras are D405s: 18 mm between the imagers by the datasheet. On the rig each camera
#: reports its own focal length and baseline (``cam/<camera>/stereo``); the simulated one has these.
WRIST_RIGHT_IMAGER = "_right_imager"
WRIST_BASELINE_M = 0.018


def wrist_camera(parameters, name, side, size):
    """One wrist camera as the world builds it: the rig's calibrated pose on the flange and its intrinsics."""
    calibrated = parameters["wrist_cameras"][name]
    width, height = (int(v) for v in size)
    focal = (width / 2) / np.tan(np.radians(float(calibrated["hfov_deg"])) / 2)
    cx, cy = (float(v) for v in calibrated["principal_point"])
    return {"side": side, "size": [width, height], "T_flange_camera": calibrated["T_flange_camera"],
            "K": [[focal, 0., cx], [0., focal, cy], [0., 0., 1.]]}


def look() -> Path | None:
    """The photographs the simulator's pictures are drawn with, when ``scripts/sim_look.py`` has made
    them. ``DFC_SIM_LOOK`` names another file, or none at all (empty)."""
    from .look import LOOK

    named = os.environ.get("DFC_SIM_LOOK")
    path = Path(named) if named else None if named == "" else REPO / "runtime" / LOOK
    return path.resolve() if path is not None and path.is_file() else None


#: Names a file with a simulator variant's numbers (``variants``): what every world of this process and its
#: children is built with. Without it the simulator is as its code has it.
SETTINGS_ENV = "DFC_SIM_SETTINGS"


def settings() -> dict:
    """The variant's numbers this process builds its worlds with: ``physics`` and ``light``."""
    named = os.environ.get(SETTINGS_ENV)
    return json.loads(Path(named).read_text())["settings"] if named else {}


def world_spec(parameters, blocks, arms=None, jaws=None, wrists=None, **extra):
    """Everything the world server builds a table from. ``arms`` maps a serial to side, start joints and jaw.

    ``jaws`` names the arms whose hand opens and closes (None: the task's own arm only, as on the rig
    while its other gripper is stuck shut). ``wrists`` maps a wrist camera's name to its arm and picture
    size, for the world to build it too; with ``pair`` true its second imager is built beside it.
    """
    if arms is None:
        jaws = [parameters["side"]] if jaws is None else list(jaws)
        arms = {side: {"side": side, "q": START_Q[side], "jaw": side in jaws} for side in START_Q}
    frames = bases(parameters)
    camera = frames[parameters["side"]] @ np.array(parameters["T_base_camera"], dtype=float)
    if (photographs := look()) is not None:
        extra.setdefault("look", str(photographs))
    chosen = settings()
    if physics := {**chosen.get("physics", {}), **(extra.get("physics") or {})}:
        extra["physics"] = physics
    if light := chosen.get("light"):
        extra.setdefault("light", light)
    spec = {"camera": "static", "parameters": parameters, "width": 0., "arms": arms, "blocks": blocks,
            "bases": {side: pose.tolist() for side, pose in frames.items()}, "camera_pose": camera.tolist(),
            "assets": str(ASSETS), **extra}
    if wrists:
        spec["wrist_cameras"] = {name: wrist_camera(parameters, name, wrist["side"], wrist["size"])
                                 for name, wrist in wrists.items()}
        for name, wrist in wrists.items():
            if not wrist.get("pair"):
                continue
            # The second imager of the pair the rig makes this camera's depth from: the same camera,
            # one baseline along its own x axis.
            right = dict(spec["wrist_cameras"][name])
            pose = np.array(right["T_flange_camera"], dtype=float)
            pose[:3, 3] += WRIST_BASELINE_M * pose[:3, 0]
            spec["wrist_cameras"][name + WRIST_RIGHT_IMAGER] = {**right, "T_flange_camera": pose.tolist()}
    return spec


def drop(parameters, layouts, *, picture=False, timeout_s=600., device=None):
    """Let each layout fall and come to rest in the simulator, with no page and no session.

    One entry per layout: the resting ``blocks`` and a ``report``, with ``picture`` also
    the left camera's view as ``jpeg`` bytes, or ``error`` when it cannot come to rest.
    ``device`` is where the physics runs (``"cpu"`` gives the same result every time).
    """
    with tempfile.TemporaryDirectory(prefix="dfc-sim-") as folder:
        request, reply = Path(folder) / "request.json", Path(folder) / "reply.json"
        request.write_text(json.dumps({"spec": world_spec(parameters, layouts[0]), "layouts": layouts,
                                       "picture": bool(picture), **({"device": device} if device else {})}))
        done = subprocess.run([str(sim_python()), "-m", "dfc_sim_world.sample", str(request), str(reply)],
                              env=sim_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout_s)
        if done.returncode or not reply.exists():
            raise RuntimeError("the simulator failed: " + (done.stderr or done.stdout).strip()[-600:])
        rows = json.loads(reply.read_text())
        for row in rows:
            if "jpeg" in row:
                row["jpeg"] = (Path(folder) / row["jpeg"]).read_bytes()
    return rows


def bases(parameters):
    """Each arm base in the tabletop frame, as ``manipulation.Simulation`` derives it."""
    from ..tools.rig_model import base_in_mount

    table = np.array(parameters["table"]["pose"], dtype=float)
    table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
    mount = np.linalg.inv(base_in_mount(parameters["side"]) @ table)
    return {s: mount @ base_in_mount(s) for s in ("left", "right")}


def site(parameters, x=-.011, y=.529):
    """A point given on the mount's projected axes, as tabletop u and v."""
    from ..tools.rig_model import base_in_mount

    table = np.array(parameters["table"]["pose"], dtype=float)
    table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
    point = np.linalg.inv(base_in_mount(parameters["side"]) @ table) @ [x, y, 0., 1.]
    return point[:2]


def tower(parameters, center, yaw=0., layers=3):
    """Poses of a finished tower, bottom layer first."""
    length, width, height = parameters["block_size_m"]
    blocks = []
    for layer in range(layers):
        a = yaw + layer * np.pi / 2
        across = np.array([-np.sin(a), np.cos(a)])
        for slot in (-1, 0, 1):
            u, v = np.asarray(center) + slot * width * across
            blocks.append([u, v, height * (layer + .5), a])
    return blocks


def pile(parameters, seed, center=None, device=None, layers=3):
    """A knocked-over tower of ``layers`` layers near the site, settled. Returns xyz + wxyz per block."""
    rng = np.random.default_rng(seed)
    center = site(parameters) if center is None else np.asarray(center, dtype=float)
    height = parameters["block_size_m"][2]
    candidates = []
    for _ in range(8):
        # The bottom layer stays put. The upper blocks tumble from where a push left them in the air.
        start = center + rng.uniform(-.05, .05, size=2)
        layout = [[*block[:3], *_yaw_quat(block[3])]
                  for block in tower(parameters, start, yaw=rng.uniform(0, np.pi), layers=1)]
        push = rng.uniform(0, 2 * np.pi)
        for i in range(3 * (layers - 1)):
            # Six blocks fall on one side of the bottom layer, as a three-layer tower's do. The blocks of a
            # taller tower fall six at a time on other sides: all in one column they burst apart on landing
            # and none of twelve tries came to rest within reach.
            wave, i = divmod(i, 6)
            reach = rng.uniform(.03, .12) * (1.4 if i >= 3 else 1.)
            angle = push + wave * 2.2 + rng.normal(0, .5)
            quat = rng.normal(size=4)
            layout.append([*(start + reach * np.array([np.cos(angle), np.sin(angle)])),
                           2 * height + .06 * (i + 1), *(quat / np.linalg.norm(quat))])
        candidates.append(layout)
    for row in drop(parameters, candidates, device=device):
        if "error" in row:
            continue
        final = np.array(row["blocks"])
        spread = np.linalg.norm(final[:, :2] - center, axis=1).max()
        if row["report"]["came_to_rest"] and not row["report"]["off_table"] and spread < (.25 if layers <= 3 else .28):
            return final.round(6).tolist()
    raise RuntimeError("no settled pile near the site")


def _yaw_quat(yaw):
    return [float(np.cos(yaw / 2)), 0., 0., float(np.sin(yaw / 2))]


def block_masks(parameters, blocks, depth, margin_m=.002, K=None, camera=None):
    """One mask per block a camera sees, from the simulator's own block poses.

    ``blocks`` are ground-truth poses on the tabletop and ``depth`` is the camera's
    depth image: the static camera's, or with ``K`` and ``camera`` (its pose on the
    tabletop) any other's. A pixel belongs to the block whose box its point lies
    in, and to one block only. A stand-in for a segmenter while a skill is being developed: it knows what
    no camera does, so it never merges two blocks or misses one, and a result
    with it says nothing about the segmenter the rig runs.
    """
    depth = np.asarray(depth, dtype=float)
    if camera is None:
        K = np.array(parameters["K"], dtype=float)
        table = np.array(parameters["table"]["pose"], dtype=float)
        table[:3, 3] += table[:3, 2] * (parameters["table"]["size"][2] / 2)
        camera = np.linalg.inv(table) @ np.array(parameters["T_base_camera"], dtype=float)
    K, camera = np.array(K, dtype=float), np.array(camera, dtype=float)
    v, u = np.indices(depth.shape)
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(depth.shape)], -1)
    seen = np.isfinite(depth)
    points = (rays * np.where(seen, depth, 0.)[..., None]) @ camera[:3, :3].T + camera[:3, 3]
    half = np.array(parameters["block_size_m"], dtype=float) / 2
    blocks = np.asarray(blocks, dtype=float).reshape(-1, 7)
    outside = np.full((len(blocks), *depth.shape), np.inf)   # how far outside each block's box a pixel's point is
    for index, block in enumerate(blocks):
        w, i, j, k = block[3:]
        turn = np.array([[1 - 2 * (j * j + k * k), 2 * (i * j - k * w), 2 * (i * k + j * w)],
                         [2 * (i * j + k * w), 1 - 2 * (i * i + k * k), 2 * (j * k - i * w)],
                         [2 * (i * k - j * w), 2 * (j * k + i * w), 1 - 2 * (i * i + j * j)]])
        outside[index] = (np.abs((points - block[:3]) @ turn) - half).max(axis=2)
    if not len(blocks):
        return np.zeros((0, *depth.shape), dtype=bool)
    # On a shared edge the point is within the margin of two boxes: it goes to the one it is deepest in.
    owner = outside.argmin(axis=0)
    return (outside < margin_m) & seen & (owner == np.arange(len(blocks))[:, None, None])


def score(parameters, blocks, center=None, layers=3):
    """How close ground-truth block poses are to the task's tower of ``layers`` layers of three."""
    blocks = np.asarray(blocks, dtype=float)
    length, width, height = parameters["block_size_m"]
    center = site(parameters) if center is None else np.asarray(center, dtype=float)
    w, i, j, k = blocks[:, 3:].T
    yaw = np.arctan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (i * i + j * j), -1, 1)))
    tilt = np.minimum(tilt, 180 - tilt)  # a block lying on its other broad face is just as flat
    layer = np.rint(blocks[:, 2] / height - .5).astype(int)
    flat = (tilt < 5) & (np.abs(blocks[:, 2] - height * (layer + .5)) < .006)
    report = {"blocks": len(blocks), "flat": int(flat.sum()),
              "per_layer": [int(((layer == n) & flat).sum()) for n in range(layers)],
              "max_tilt_deg": round(float(tilt.max()), 1)}
    ok = report["per_layer"] == [3] * layers
    axes, offsets = [], []
    for n in range(layers):
        members = blocks[(layer == n) & flat]
        if len(members) != 3:
            continue
        angle = yaw[(layer == n) & flat]
        # A block's long axis has no direction. Average on the doubled angle.
        mean = .5 * np.arctan2(np.sin(2 * angle).mean(), np.cos(2 * angle).mean())
        spread = np.degrees(np.abs((angle - mean + np.pi / 2) % np.pi - np.pi / 2).max())
        across = np.array([-np.sin(mean), np.cos(mean)])
        along = np.array([np.cos(mean), np.sin(mean)])
        gaps = np.diff(np.sort(members[:, :2] @ across))
        stagger = np.ptp(members[:, :2] @ along)
        axes.append(mean)
        offsets.append(members[:, :2].mean(0) - center)
        report[f"layer{n}"] = {"yaw_spread_deg": round(float(spread), 1),
                               "pitch_mm": (1000 * gaps).round(1).tolist(),
                               "end_stagger_mm": round(float(1000 * stagger), 1),
                               "center_offset_mm": (1000 * offsets[-1]).round(1).tolist()}
        ok &= spread < 6 and (np.abs(gaps - width) < .008).all() and stagger < .012
    if len(axes) == layers:
        turns = [float(np.degrees(abs((axes[n + 1] - axes[n] + np.pi / 2) % np.pi - np.pi / 2))) for n in range(layers - 1)]
        report["turn_from_right_angle_deg"] = [round(90 - t, 1) for t in turns]
        ok &= all(t > 80 for t in turns) and max(np.linalg.norm(o) for o in offsets) < .03
    report["tower"] = bool(ok)
    return report


class WorldCamera:
    """What the static camera node reads in a simulated session with a world.

    The world runs in its own program at its own pace. Each poll reports where the
    session's arms are and returns the newest stereo pair, if there is a new one.
    """

    def __init__(self, cam, spec, runtime_dir, run_id):
        self.cam = cam
        self.spec = spec
        self.runtime_dir = runtime_dir
        self.run_id = run_id
        self._readers = {}

    def _joints(self, side):
        """The arm's newest measured joints, or the last known ones before it publishes."""
        from ..streams.registry import StreamRegistry
        from ..streams.stream import StreamReader

        reader = self._readers.get(side)
        if reader is None:
            entry = StreamRegistry(self.runtime_dir, self.run_id).get(f"{side}/q")
            if entry is None:
                return self._q[side]
            reader = self._readers[side] = StreamReader.attach(entry)
        sample = reader.latest()
        return self._q[side] if sample.n == 0 else np.asarray(sample.newest, dtype=float).reshape(-1)[:7]

    def open(self):
        shared, folder = link(), self.spec["dir"]
        if shared.server(folder) is None:
            raise RuntimeError(f"no simulated table is being served for {folder}; start one with scripts/sim_studio.py")
        self._q = {arm["side"]: np.array(arm["q"], dtype=float) for arm in self.spec["arms"].values()}
        self._frames = shared.Frames(folder, self.spec["parameters"]["image_size"])
        self._out = shared.Joints(folder)

    def read(self):
        for side in self._q:
            self._q[side] = self._joints(side)
        self._out.write(self._q)
        pair = self._frames.read()
        if pair is None:
            return None
        return {view: pair[view] for view in self.cam.views if view in pair}

    def close(self):
        for reader in self._readers.values():
            reader.close()
        self._readers = {}
