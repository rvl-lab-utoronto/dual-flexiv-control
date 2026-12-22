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

    def __init__(self, parameters: dict, blocks, count: int, *, rates=(30., 2.), device: str = "cuda", log=None):
        self._wire = _wire()
        self._folder = tempfile.TemporaryDirectory(prefix="dfc-tables-")
        path = Path(self._folder.name) / "world.json"
        path.write_text(json.dumps(tower_world.world_spec(parameters, blocks)))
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


class TableBackend:
    def __init__(self, interface: dict, parameters: dict, blocks, *, sides, rate_hz: float,
                 workspace_file=None, device: str = "cpu", log=None, stereo=None, table=None) -> None:
        """``stereo``: a function of (left, right) pictures giving metric depth. With it the static
        camera's depth is computed from the drawn pair, as on the rig; without it the depth is the
        simulator's own, exact to the surface.

        ``table``: the socket of tables already running (:func:`shared_tables`). This backend then takes
        one of those instead of starting a simulator of its own."""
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

        self._wire = _wire()
        self._folder = tempfile.TemporaryDirectory(prefix="dfc-table-")
        spec = tower_world.world_spec(parameters, blocks)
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
            self._dq = {}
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
            self._dq[side] = dq
            sample = self.arms[side].sample(q, dq, ddq, self._kin.fk(q), np.zeros(6))
            jaw = side in self._jaws
            sample["gripper"] = np.array([state["width"], state["force"], float(state["moving"])] if jaw
                                         else [0., 0., 0.])
            streams.update({f"{side}/{name}": np.asarray(value, dtype=float).ravel().tolist()
                            for name, value in sample.items()})
        return streams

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
        grip = next((float(gripper[side]) for side in self._jaws if side in gripper), None)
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
        if payload:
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
