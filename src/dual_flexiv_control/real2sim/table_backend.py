"""The simulated table as a backend of the rig interface.

A skill check (``dfc_skill_server.backend_sim``) sends one action row at a time.
``TableBackend`` answers as the rig would one period later: it passes the row
through the workspace gate, has the table (``dfc_sim_world.table``, a program
of the simulator's own interpreter) advance, and returns the arm streams of
that moment. Camera streams are made when a skill reads them, from the moment
each frame was due. Time is the table's: nothing here reads a clock.

The rig interface (:mod:`dual_flexiv_control.rig_interface`) says which streams
exist and their shapes. A stream this backend produces that the interface does
not declare, or declares with another shape, stops it from being built;
``missing`` lists the declared streams it cannot produce, which a skill that
reads them will find absent.

What it does not model: contact forces at the wrist (the wrench streams hold
the arm's own dynamics only), a grip force below the jaw's 25 N, and the
controller's joint limits where they are tighter than the robot model's.

``device`` picks the physics engine with it: ``"cpu"`` is MuJoCo's C library,
one core a table, the same result every time, as many tables at once as there
are cores. ``"cuda"`` is MuJoCo Warp, the engine the Sim tab shows: one table
runs as fast, but tables in separate processes share the card's time, so
together they are no faster than one.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import tower_world

FRAMES_KEPT = 8  # as the table remembers them (dfc_sim_world.table.KEEP)
# numpy's and scipy's OpenBLAS start a busy thread per core at import. With many tables at once that
# alone fills the machine, and nothing here multiplies anything large.
ONE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


class InterfaceMismatch(ValueError):
    """The backend would publish something the rig interface does not declare that way."""


def _wire():
    tower_world.link()  # puts the simulator's client package on the path
    from dfc_sim_world import wire

    return wire


def stereo_depth(arrays: dict, stereo) -> dict:
    """``arrays`` of one fetch with its depth pictures made from the left and right ones by ``stereo``,
    as the rig makes them, in place of the simulator's exact depth."""
    made = [np.asarray(stereo(left, right), dtype=np.float32) for left, right in zip(arrays["left"], arrays["right"])]
    if any(depth.shape != arrays["depth"].shape[1:] for depth in made):
        raise RuntimeError("the stereo model's depth is not the size of the camera's pictures")
    return {**arrays, "depth": np.stack(made)}


class shared_tables:
    """One simulator holding ``count`` tables for the trials of a set, stepped together on a GPU.

    ``with shared_tables(parameters, blocks, count) as address:`` and give each trial's
    :class:`TableBackend` ``table=address``. ``blocks`` is any one layout: every trial brings its own.
    """

    def __init__(self, parameters: dict, blocks, count: int, *, rates=(30., 2.), device: str = "cuda", log=None,
                 **world):
        """``world``: what :func:`world_options` gives for the set (which hands open, which wrist cameras)."""
        self._wire = _wire()
        self._folder = tempfile.TemporaryDirectory(prefix="dfc-tables-")
        path = Path(self._folder.name) / "world.json"
        path.write_text(json.dumps(tower_world.world_spec(parameters, blocks, **world)))
        self.address = str(Path(self._folder.name) / "tables.sock")
        self._proc = subprocess.Popen(
            [str(tower_world.sim_python()), "-m", "dfc_sim_world.tables", str(path), "--worlds", str(int(count)),
             "--socket", self.address, "--device", device, "--rates", ",".join(f"{rate:g}" for rate in rates)],
            env={**tower_world.sim_env(), **ONE_THREAD}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=log if log is not None else subprocess.DEVNULL)
        try:
            ready, _ = self._wire.read(self._proc.stdout)
        except EOFError:
            ready = {"error": f"it ended at once (exit {self._proc.wait()})"}
        if "error" in ready:
            self.close()
            raise RuntimeError(f"the simulated tables did not start: {ready['error']}")
        self.physics = {"device": device, "control_hz": round(1. / ready["dt"]),
                        "physics_hz": round(ready["substeps"] / ready["dt"]), "tables": ready["worlds"]}

    def __enter__(self) -> str:
        return self.address

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            try:
                proc.stdin.close()      # its sign that the set is over
                proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
        self._folder.cleanup()


def world_options(interface: dict, cameras=(), jaws=None, pairs: bool = False) -> dict:
    """What a set's table is built with beyond the rig's stuck-shut default: ``jaws``, the arms whose
    hand opens (None: the task's own arm only), and the wrist cameras among ``cameras`` (stream names
    as a launch lists them, ``cam/wrist_right/depth``), each on its arm at the rig's picture size.

    ``pairs``: each wrist camera is built with both imagers, for a set whose depth is made by the
    stereo model as the rig makes it."""
    wrists = {}
    for name in sorted({str(camera).split("/")[-2] for camera in cameras}):
        camera = interface["cameras"].get(name)
        if camera is None or not str(camera["placement"]).startswith("wrist_"):
            continue
        wrists[name] = {"side": str(camera["placement"])[len("wrist_"):], "size": [camera["width"], camera["height"]]}
        if pairs:
            wrists[name]["pair"] = True
    return {"jaws": None if jaws is None else list(jaws), "wrists": wrists}


#: The table's arm position control (``dfc_sim_world.world``: stiffness and damping of every arm joint).
ARM_KP, ARM_KD = 4000., 300.

#: Per engine, what the contact estimate takes off the arm's damping (see ``TableBackend._contact``).
CONTACT_LAG = {"cuda": 2.7}

#: A wrist camera's streams, and which of the table's arrays each is made from.
WRIST_VIEWS = {"color": ("{}", [3], "uint8"), "ir_left": ("{}", [], "uint8"), "depth": ("{}_depth", [], "float32")}


class TableBackend:
    def __init__(self, interface: dict, parameters: dict, blocks, *, sides, rate_hz: float,
                 workspace_file=None, device: str = "cpu", log=None, stereo=None, table=None, contact=False,
                 **world) -> None:
        """``stereo``: a function of (left, right) pictures giving metric depth, for the static pair
        unless ``focal_length_px`` and ``baseline_m`` say another camera's. With it the static
        camera's depth is computed from the drawn pair, as on the rig; without it the depth is the
        simulator's own, exact to the surface.

        ``table``: the socket of tables already running (:func:`shared_tables`). This backend then takes
        one of those instead of starting a simulator of its own.

        ``world``: what :func:`world_options` gives (which hands open, which wrist cameras). A wrist
        camera's depth is the simulator's own; with ``stereo`` it is made from the camera's two imagers
        as the rig makes it, and left out where the table draws only one of them.

        ``contact``: the wrench streams carry what the hand touches, estimated from how far the arm's
        position control is pushed off its target (see :meth:`_contact`). Without it they hold the
        arm's own dynamics only."""
        from ..tools.kinematics import ArmKinematics
        from .dynamics import ArmDynamics, controller_world_from_base

        self.interface, self.parameters = interface, parameters
        self._stereo = stereo
        self.sides, self.rate_hz = list(sides), float(rate_hz)
        self.rows = 0
        self.refused = None
        self._held: dict = {}  # the targets the gate last passed
        declared = interface["streams"]
        camera = "static"
        width, height = (int(v) for v in parameters["image_size"])
        self._on_demand = {}
        for view, shape, dtype in (("left", [height, width, 3], "uint8"), ("right", [height, width, 3], "uint8"),
                                   ("depth", [height, width], "float32")):
            name = f"cam/{camera}/{view}"
            if name not in declared:
                continue
            if declared[name]["shape"] != shape or declared[name]["dtype"] != dtype:
                raise InterfaceMismatch(f"{name}: the rig declares {declared[name]['dtype']} "
                                        f"{declared[name]['shape']}, the table draws {dtype} {shape}")
            self._on_demand[name] = (view, float(declared[name]["rate_hz"]))
        self._depth_range = ((interface["depth"].get(camera) or {}).get("min_depth_m", 0.),
                             (interface["depth"].get(camera) or {}).get("max_depth_m", 0.))
        self._wrists = dict(world.get("wrists") or {})
        for wrist, placed in self._wrists.items():
            width, height = (int(v) for v in placed["size"])
            for view, (_, channels, dtype) in WRIST_VIEWS.items():
                name = f"cam/{wrist}/{view}"
                if name not in declared or (view == "depth" and stereo is not None and not placed.get("pair")):
                    continue
                if declared[name]["shape"] != [height, width, *channels] or declared[name]["dtype"] != dtype:
                    raise InterfaceMismatch(f"{name}: the rig declares {declared[name]['dtype']} "
                                            f"{declared[name]['shape']}, the table draws {dtype} "
                                            f"{[height, width, *channels]}")
                self._on_demand[name] = (f"{wrist}/{view}", float(declared[name]["rate_hz"]))
        self._contact_on = bool(contact)
        self.poses: dict = {}  # camera name to its 4x4 pose on the tabletop in the frame last read

        self._wire = _wire()
        self._folder = tempfile.TemporaryDirectory(prefix="dfc-table-")
        spec = tower_world.world_spec(parameters, blocks, **world)
        path = Path(self._folder.name) / "world.json"
        path.write_text(json.dumps(spec))
        rates = sorted({rate for _, rate in self._on_demand.values()}) or [30.]
        self._proc = self._socket = None
        if table:
            import socket

            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._socket.connect(str(table))
            self._to, self._from = self._socket.makefile("wb"), self._socket.makefile("rb")
            self._wire.write(self._to, {"op": "attach", "blocks": spec["blocks"]})
        else:
            self._proc = subprocess.Popen(
                [str(tower_world.sim_python()), "-m", "dfc_sim_world.table", str(path), "--device", device,
                 "--rates", ",".join(f"{rate:g}" for rate in rates),
                 # On a CPU the table takes targets at the row rate: its cost is per control step there. On a
                 # GPU the engine's 500 Hz is not a whole even number of steps per row, so it keeps its own rate.
                 *(["--control-hz", f"{self.rate_hz:g}"] if device == "cpu" else [])],
                env={**tower_world.sim_env(), **ONE_THREAD}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log if log is not None else subprocess.DEVNULL)
            self._to, self._from = self._proc.stdin, self._proc.stdout
        try:
            ready, _ = self._wire.read(self._from)
            if "error" in ready:
                raise RuntimeError(f"the simulated table did not start: {ready['error']}")
            self._jaws = [side for side in ready["jaws"] if side in self.sides]
            self.physics = {"device": device, "control_hz": round(1. / ready["dt"]),
                            "physics_hz": round(ready["substeps"] / ready["dt"])}
            self._frames: dict = {}  # the pictures last fetched, by camera rate
            missing = [side for side in self.sides if side not in ready["sides"]]
            if missing:
                raise InterfaceMismatch(f"the table has no arm {missing}")

            kin = self._kin = ArmKinematics()
            tool = np.array(parameters["T_flange_tcp"], dtype=float)
            bases = tower_world.bases(parameters)
            self.arms = {side: ArmDynamics(side, kin, tool, bases[side], 1. / self.rate_hz,
                                           wrench_frame=interface["arms"][side]["wrench_frame"],
                                           world_from_base=controller_world_from_base(side))
                         for side in self.sides}
            self._dq, self._q, self._t = {}, {}, 0.
            if self._contact_on and device not in CONTACT_LAG:
                raise ValueError(f"the contact estimate has not been measured on the {device} engine")
            self._lag = CONTACT_LAG.get(device, 0.)
            self._target = {side: np.array(ready["q"][side], dtype=float) for side in self.sides}
            self._gripper, self._force = {}, {}
            self._streams = self._arm_streams(ready)
            for name, value in self._streams.items():
                if name not in declared or declared[name]["shape"] != [len(value)]:
                    raise InterfaceMismatch(f"{name}: the rig does not declare this stream with {len(value)} values")
            self.supplied = sorted([*self._streams, *self._on_demand])
            self.missing = sorted(name for name in declared
                                  if name not in self.supplied and name.split("/")[0] in ("cam", *self.sides))

            self.gate = None
            if workspace_file:
                from ..policy.workspace_gate import WorkspaceGate, load_scene

                # As the control service builds it, with the robot model's own joint limits.
                self.gate = WorkspaceGate(self.sides, load_scene(workspace_file), rig_sides=list(ready["sides"]))
                self.gate.observe = lambda side: np.array(self._state["q"][side], dtype=float)
        except BaseException:
            self.close()
            raise

    # The table ---------------------------------------------------------------

    def _call(self, request: dict) -> tuple[dict, dict]:
        try:
            self._wire.write(self._to, request)
            head, arrays = self._wire.read(self._from)
        except (EOFError, OSError) as exc:
            code = self._proc.poll() if self._proc is not None else "shared"
            raise RuntimeError(f"the simulated table stopped (exit {code}): {exc}") from None
        if "error" in head:
            raise RuntimeError(f"the simulated table refused: {head['error']}")
        return head, arrays

    def _arm_streams(self, state: dict) -> dict:
        """Every arm stream of this moment, as the rig names them."""
        if not state["finite"]:
            raise RuntimeError("the simulation became unstable")
        self._state = state
        streams = {}
        for side in self.sides:
            q, dq = (np.array(state[key][side], dtype=float) for key in ("q", "dq"))
            ddq = (dq - self._dq[side]) * self.rate_hz if side in self._dq else np.zeros_like(dq)
            if self._contact_on and side in self._dq and state["t"] > self._t:
                # The table's own clock: a GPU table takes two or three of its steps a row, and the
                # contact estimate is the small difference of two torques that both follow the acceleration.
                ddq = (dq - self._dq[side]) / (state["t"] - self._t)
            self._dq[side] = dq
            flange = self._kin.fk(q)
            contact = self._contact(side, q, dq, ddq, flange, state["t"]) if self._contact_on else np.zeros(6)
            self._q[side] = q
            sample = self.arms[side].sample(q, dq, ddq, flange, contact)
            jaw = (state.get("jaws") or {}).get(side) if side in self._jaws else None
            if jaw is None and side in self._jaws:  # a table that reports its one jaw alone
                jaw = state
            sample["gripper"] = np.array([jaw["width"], jaw["force"], float(jaw["moving"])] if jaw
                                         else [0., 0., 0.])
            streams.update({f"{side}/{name}": np.asarray(value, dtype=float).ravel().tolist()
                            for name, value in sample.items()})
        self._t = state["t"]
        return streams

    def _contact(self, side: str, q, dq, ddq, flange, t: float) -> np.ndarray:
        """What the hand touches, as the load at the grasp point in the table's frame.

        The table's arms are position controlled with gravity compensated, so the torque their control
        applies at each joint is known from how far the joint is off its target. What that torque does
        not spend on moving the arm, something outside the arm takes. The rig's own wrench is an
        estimate of the same kind (joint torques against a model), not a reading of the contact.

        The torque is the mean over the row, since the acceleration it is set against is: the target
        moves in steps, a row at a time, so the torque at the end of a row is the low point of a
        sawtooth (at 0.5 rad/s the two differ by about 10 N m, which read as 15 to 40 N of contact on
        an arm touching nothing). ``CONTACT_LAG`` is what a free arm still showed after that, per unit
        of joint speed, the same on every joint (measured 2026-12-22, GPU engine: 2.6 to 2.9 N m s/rad;
        with it a free arm at full speed reads under 0.75 N m on any joint, and a held block its weight)."""
        before, span = self._q.get(side), t - self._t
        if before is None or not 0 < span < 2.5 / self.rate_hz:   # the first row, or after a long hold
            motor = ARM_KP * (self._target[side] - q) - ARM_KD * dq
        else:
            motor = ARM_KP * (self._target[side] - (before + q) / 2) - (ARM_KD - self._lag) * (q - before) / span
        return self.arms[side].contact(q, dq, ddq, flange, motor)

    @property
    def t_ns(self) -> int:
        return round(self.rows * 1e9 / self.rate_hz)

    @property
    def blocks(self) -> list:
        """Where every block is: the ground truth a check scores, never given to a skill."""
        return self._state["blocks"]

    def held(self) -> dict:
        """The last accepted command, which the next program of a sequence starts from."""
        return {"q": {side: q.tolist() for side, q in self._target.items()},
                "gripper": dict(self._gripper) or None, "gripper_force": dict(self._force) or None}

    # What a check asks for -----------------------------------------------------

    def step(self, q: dict, gripper: dict, gripper_force: dict) -> dict:
        targets = {side: np.asarray(q[side], dtype=float) for side in self.sides if side in q}
        # A row that repeats the targets the gate last passed (an arm waiting, a jaw closing) is the same
        # question with the same answer, as long as every arm of the rig is commanded.
        repeat = (set(targets) == set(self.sides) == set(getattr(self.gate, "rig_sides", ())) == set(self._held)
                  and all(np.array_equal(targets[side], self._held[side]) for side in targets))
        if self.gate is not None and not repeat:
            reason = self.gate.check(targets, {side: self._target[side] for side in targets})
            if reason:
                # The control service ends a run here: the arm holds the last accepted target.
                self.refused = str(reason)
                return {"refused": self.refused}
        self._held = {side: target.copy() for side, target in targets.items()}
        grip = {side: float(gripper[side]) for side in self._jaws if side in gripper} or None
        self.rows += 1
        state, _ = self._call({"op": "step", "t": self.rows / self.rate_hz, "grip": grip,
                               "q": {side: target.tolist() for side, target in targets.items()}})
        self._target.update(targets)
        self._gripper.update({side: float(value) for side, value in gripper.items()})
        self._force.update({side: float(value) for side, value in gripper_force.items()})
        self._streams = self._arm_streams(state)
        return {"streams": self._streams}

    def hold(self, seconds: float) -> None:
        """Let time pass with every arm where it was last sent."""
        self.rows += round(seconds * self.rate_hz)
        state, _ = self._call({"op": "step", "t": self.rows / self.rate_hz, "grip": None,
                               "q": {side: target.tolist() for side, target in self._target.items()}})
        self._streams = self._arm_streams(state)

    def samples(self, name: str, count: int, payload: bool) -> dict:
        if name not in self._on_demand:
            raise KeyError(f"the table has no stream {name!r}")
        view, rate = self._on_demand[name]
        head, _ = self._call({"op": "frames", "rate": rate, "count": int(count), "draw": False})
        reply = {"t_ns": [round(t * 1e9) for t in head["t"]], "seq": head["index"]}
        wrist = view.split("/")[0] if "/" in view else None
        for camera, poses in (head.get("poses") or {}).items():
            self.poses[(camera, rate)] = np.array(poses[-1], dtype=float)
        if payload and wrist is not None:
            # A wrist camera: one drawing gives its picture and the exact depth of that same moment.
            kept = self._frames.get(rate)
            if kept is None or kept[0] != head["index"]:
                kept = self._frames[rate] = (head["index"], {})
            array = WRIST_VIEWS[view.split("/")[1]][0].format(wrist)
            modelled = view.endswith("/depth") and self._stereo is not None
            if modelled:
                array = f"{wrist}_stereo_depth"
            if array not in kept[1]:
                right = wrist + tower_world.WRIST_RIGHT_IMAGER
                drawn, arrays = self._call({"op": "frames", "rate": rate, "count": int(count), "draw": True,
                                            "views": [wrist, right] if modelled else [wrist]})
                if drawn["index"] != head["index"]:
                    raise RuntimeError("the simulated table moved between two reads of one frame")
                if modelled:
                    # As the rig makes it: the stereo model on the two imagers' pictures, which have no
                    # colour, with this camera's own focal length and baseline.
                    grey = {eye: np.repeat(np.rint(np.asarray(arrays[eye]).mean(axis=-1, keepdims=True)), 3, axis=-1)
                            .astype(np.uint8) for eye in (wrist, right)}
                    focal = float(self.wrist_K(wrist)[0, 0])
                    arrays[array] = np.stack([
                        np.asarray(self._stereo(left, other, focal_length_px=focal,
                                                baseline_m=tower_world.WRIST_BASELINE_M), dtype=np.float32)
                        for left, other in zip(grey[wrist], grey[right])])
                kept[1].update(arrays)
            data = kept[1][array]
            if view.endswith("/ir_left"):   # the imager the depth belongs to: the picture, without colour
                data = np.ascontiguousarray(np.rint(data.mean(axis=-1)), dtype=np.uint8)
            elif modelled:
                low, high = ((self.interface["depth"].get(wrist) or {}).get(key, 0.) for key in ("min_depth_m", "max_depth_m"))
                if low or high:  # outside the range the rig's depth keeps, as its producer marks it
                    with np.errstate(invalid="ignore"):
                        outside = (data < low) | ((data > high) if high else False)
                    data = np.where(outside, np.float32(np.nan), data).astype(np.float32)
            elif view.endswith("/depth"):   # a ray that meets nothing is 0 in the drawing, no reading on the rig
                data = np.where(data > 0, data, np.float32(np.nan)).astype(np.float32)
            reply["data"] = data.tobytes()
        elif payload:
            # A camera is drawn when one of its streams is read, and then kept for the moment: the
            # left one for its picture and the exact depth, both for depth worked out from the pair.
            wanted = ["left", "right"] if view == "depth" and self._stereo is not None else \
                ["left"] if view == "depth" else [view]
            kept = self._frames.get(rate)
            if kept is None or kept[0] != head["index"]:
                kept = self._frames[rate] = (head["index"], {})
            if view not in kept[1]:
                drawn, arrays = self._call({"op": "frames", "rate": rate, "count": int(count), "draw": True,
                                            "views": wanted})
                if drawn["index"] != head["index"]:
                    raise RuntimeError("the simulated table moved between two reads of one frame")
                if view == "depth" and self._stereo is not None:
                    arrays = stereo_depth(arrays, self._stereo)
                elif self._stereo is not None:
                    arrays.pop("depth", None)  # the exact depth is not what this rig's depth stream carries
                kept[1].update(arrays)
            data = kept[1][view]
            if view == "depth":
                low, high = self._depth_range
                if low or high:  # outside the range the rig's depth keeps, as its producer marks it
                    with np.errstate(invalid="ignore"):
                        outside = (data < low) | ((data > high) if high else False)
                    data = np.where(outside, np.float32(np.nan), data).astype(np.float32)
            reply["data"] = data.tobytes()
        return reply

    def place(self, blocks) -> None:
        """Put every block at the given pose, at rest, with the arms and the clock as they are (a table
        of its own only: shared tables take their blocks when a trial attaches)."""
        if self._proc is None:
            raise RuntimeError("blocks cannot be placed on a shared table")
        state, _ = self._call({"op": "place", "blocks": [list(map(float, block)) for block in blocks]})
        self._state = state

    def record(self, hz: float, path) -> None:
        """From now on have the table keep every body's pose ``hz`` times a second, for :meth:`save`
        to write to ``path`` (a table of its own only). A viewer of the same scene can show the run
        from that file (``dfc_sim_world.server --replay``)."""
        if self._proc is None:
            raise RuntimeError("a shared table does not record")
        self._call({"op": "record", "hz": float(hz)})
        self._recording = (str(path), float(self._state["t"]))

    def save(self) -> dict:
        """Write what :meth:`record` asked for, timed from the moment it was asked. How much was written."""
        path, since = self._recording
        written, _ = self._call({"op": "save", "path": path, "since": since})
        return written

    def static_depth(self) -> tuple[np.ndarray, float]:
        """The table as the static camera's left eye has it at its newest moment: the simulator's own
        depth, exact to the surface (nan where a ray meets nothing), and the time of that moment. Not a
        stream a skill reads: what a check compares a recording's depth with."""
        _, rate = self._on_demand["cam/static/left"]
        head, arrays = self._call({"op": "frames", "rate": rate, "count": 1, "draw": True, "views": ["left"]})
        depth = np.asarray(arrays["depth"][-1], dtype=np.float32)
        return np.where(depth > 0, depth, np.float32(np.nan)), float(head["t"][-1])

    def camera_pose(self, name: str) -> np.ndarray:
        """Where the camera of stream ``name`` was, on the tabletop, in that stream's frame last read."""
        view, rate = self._on_demand[name]
        return self.poses[(view.split("/")[0] if "/" in view else "left", rate)]

    @property
    def wrists(self) -> list:
        """The wrist cameras this table draws."""
        return [wrist for wrist in self._wrists if f"cam/{wrist}/color" in self._on_demand]

    def wrist_shot(self, wrist: str) -> tuple[np.ndarray, np.ndarray]:
        """The exact depth and the camera's tabletop pose of the wrist colour picture last read."""
        _, rate = self._on_demand[f"cam/{wrist}/color"]
        depth = self._frames[rate][1][f"{wrist}_depth"]
        depth = depth[-1] if depth.ndim == 3 else depth
        return np.where(depth > 0, depth, np.nan), self.poses[(wrist, rate)]

    def wrist_K(self, wrist: str) -> np.ndarray:
        placed = self._wrists[wrist]
        return np.array(tower_world.wrist_camera(self.parameters, wrist, placed["side"], placed["size"])["K"])

    def picture(self, name: str) -> np.ndarray:
        """The newest frame of one camera stream, shaped as the interface declares it."""
        declared = self.interface["streams"][name]
        data = self.samples(name, 1, payload=True)["data"]
        return np.frombuffer(data, dtype=declared["dtype"]).reshape(declared["shape"])

    def serve(self, message: dict) -> dict:
        """The reply to one ``backend`` message of a check (see ``dfc_skill_server.backend_sim``)."""
        op = message.get("op")
        if op == "step":
            return self.step(message["q"], message.get("gripper") or {}, message.get("gripper_force") or {})
        if op == "samples":
            return self.samples(message["name"], message["count"], message["payload"])
        if op == "start":
            declared = self.interface["streams"]
            return {"t_ns": self.t_ns, "streams": self._streams,
                    "on_demand": {name: {"shape": declared[name]["shape"], "dtype": declared[name]["dtype"],
                                         "rate_hz": rate, "capacity": FRAMES_KEPT}
                                  for name, (_, rate) in self._on_demand.items()}}
        if op == "metrics":
            return {"seconds": self.rows / self.rate_hz, "rows": self.rows, "refused": self.refused,
                    **self.physics}
        raise ValueError(f"unknown backend request {op!r}")

    def model(self, side: str, request: dict):
        """A skill's ``robot.model`` query, answered by the same dynamics the streams come from."""
        return self.arms[side].query(request)

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                self._wire.write(proc.stdin, {"op": "close"})
                proc.wait(timeout=10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
        if proc is not None:
            for stream in (proc.stdin, proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        if getattr(self, "_socket", None) is not None:
            try:
                self._wire.write(self._to, {"op": "close"})
                self._wire.read(self._from)
            except (EOFError, OSError, ValueError):
                pass
            self._socket.close()
        self._folder.cleanup()
        if getattr(self, "gate", None) is not None:
            self.gate.close()
