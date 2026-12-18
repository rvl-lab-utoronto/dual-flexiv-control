"""Code as policy: the ``run(robot)`` program library used by policy programs.

A program defines a generator::

    def run(robot):
        yield from robot.hold_home()

that yields one canonical action row (``(layout.dim,)``, the same 16-wide
``[q_d, gripper]`` per side vector a model server returns) per tick.
:class:`CodePolicy` pulls rows from it, refreshing the program's view of the
robot every ``chunk_steps`` rows.

Programs run outside the control service: an external process
(``examples/run_code_policy_stream.py``, ``clients/dfc_agent``) loads them with
this module and sends their rows as joint targets to a ``policy.kind=stream``
eval. The control service never imports this module.

Programs see :class:`Robot`, its camera snapshots and tool library (plus ``np``,
``cv2``, ``math`` and ``skills``, the shared :class:`SkillLibrary` of reviewed
functions kept in its own repository, see ``SKILLS_DIR``), and run with a
restricted set of builtins (no ``import``, ``open``, ``eval``…). That keeps
programs to the primitive API; it is a guard against mistakes, not a security
sandbox for untrusted code.

Primitives currently emit absolute joint targets.
"""

from __future__ import annotations

import builtins
import copy
import inspect
import json
import logging
import math
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .decisions import Agent, Decision

log = logging.getLogger(__name__)

#: Built-in programs shipped with the package, selectable by bare name.
PROGRAMS_DIR = Path(__file__).with_name("programs")

_NAME = re.compile(r"^[A-Za-z0-9_]+$")

_SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "float", "int",
        "isinstance", "len", "list", "max", "min", "range", "reversed", "round",
        "sorted", "str", "sum", "tuple", "zip",
        "ArithmeticError", "Exception", "KeyError", "RuntimeError",
        "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
    )
}


def _unavailable_builtins(source: str, filename: str) -> list[str]:
    """Python builtins ``source`` reads that the restricted namespace does not give
    (``getattr``, ``open``, ...), unless the file binds the name itself. Found at load
    time, so the mistake is a load error, not a NameError halfway through a run."""
    import ast

    tree = ast.parse(source, filename)
    bound, read = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    given = set(_SAFE_BUILTINS) | set(_namespace("check", None))
    return sorted(name for name in read - bound - given if hasattr(builtins, name))


def _numpy_internal_import(name, globals=None, locals=None, fromlist=(), level=0):
    """NumPy ndarray reductions lazily import this helper using caller builtins.

    Keep ordinary program imports disabled while allowing .all()/.any()/etc.
    This namespace, including np/cv2, remains an API guard, not a security sandbox.
    """
    if level or name not in {"numpy._core._methods", "numpy.core._methods"}:
        raise ImportError("imports are unavailable in code policies; use the supplied APIs")
    return builtins.__import__(name, globals, locals, fromlist, level)


class CodePolicyError(RuntimeError):
    """A program failed to load or run.

    Deliberately *not* a :class:`~.client.PolicyError`: the eval loop retries
    those as transient server faults. Never automatically retry a broken program.
    """


class SkillError(CodePolicyError):
    """An exception from skill code. A continuous rollout can discard that skill."""


@dataclass(frozen=True)
class _Handoff:
    reason: str


class _ActionRow(np.ndarray):
    """Keep explicit gripper requests attached to the row actually yielded."""

    def __array_finalize__(self, source):
        self.grippers = getattr(source, "grippers", frozenset())


# --------------------------------------------------------------------------- #
# Program loading
# --------------------------------------------------------------------------- #


def builtin_programs() -> list[str]:
    """Names of the built-in programs (``policy/programs/<name>.py``)."""
    return sorted(
        path.stem for path in PROGRAMS_DIR.glob("*.py") if not path.stem.startswith("_")
    )


def resolve_program(spec: str) -> Path:
    """Map a program name or path to a source file.

    A bare name selects a built-in program; anything with a ``.py`` suffix or a
    path separator is a file path (``~`` expanded, relative to the cwd).
    """
    spec = str(spec).strip()
    if spec.endswith(".py") or "/" in spec or "\\" in spec:
        path = Path(spec).expanduser()
        if not path.is_file():
            raise CodePolicyError(f"code policy program file not found: {path}")
        return path
    if not _NAME.match(spec):
        raise CodePolicyError(f"invalid code policy program name {spec!r}")
    path = PROGRAMS_DIR / f"{spec}.py"
    if not path.is_file():
        raise CodePolicyError(
            f"unknown built-in code policy program {spec!r}; "
            f"available: {builtin_programs()}"
        )
    return path


def program_name(spec: str) -> str:
    """Stable, filename-safe identity of a program (its file stem)."""
    stem = Path(str(spec).strip()).stem
    return re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_") or "program"


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise CodePolicyError(
            "code policies require OpenCV; install opencv-python-headless "
            "in the session daemon's Python environment (included in .[policy])"
        ) from exc
    return cv2


def _namespace(name: str, skills) -> dict:
    """What program and skill source runs with: restricted builtins and the APIs."""
    return {
        "__builtins__": {**_SAFE_BUILTINS, "__import__": _numpy_internal_import},
        "__name__": name,
        "np": np,
        "cv2": _cv2(),
        "math": math,
        "skills": skills,
    }


# --------------------------------------------------------------------------- #
# The skill library
# --------------------------------------------------------------------------- #

#: Shared, reviewed functions every program can call as ``skills.<name>``.
#: (Not to be confused with teach-and-repeat skills in :mod:`dual_flexiv_control.skills`.)
#: The library is not part of this package: it is its own git repository
#: (``~/cijntje-skills``, github.com/rvl-lab-utoronto/cijntje-skills), so that it is versioned apart from the platform.
#: ``DFC_SKILLS_DIR`` names another checkout's ``skills`` directory.
SKILLS_DIR = Path(os.environ.get("DFC_SKILLS_DIR") or "~/cijntje-skills/skills").expanduser()


class SkillLibrary:
    """The functions of a skill-library directory, as one namespace.

    Each ``*.py`` file in the directory is restricted code like a program (no
    imports; ``np``, ``cv2``, ``math`` and ``skills`` are supplied). Its public
    functions — names without a leading underscore — become attributes of the
    library; its private helpers stay inside the file. A skill may call another
    as ``skills.<name>``: lookups happen at call time, after every file loaded.
    """

    def __init__(self, directory: str | Path | None = None, *, load: bool = True) -> None:
        self.directory = Path(directory).expanduser() if directory is not None else SKILLS_DIR
        if directory is None and load and not self.directory.is_dir():
            # An empty library would let a program fail later with "no skill named ...".
            raise CodePolicyError(
                f"the skill library is not at {self.directory}: check out the cijntje-skills "
                "repository there or set DFC_SKILLS_DIR to its skills directory")
        self._functions: dict = {}
        self._files: dict[str, str] = {}
        self._origin: dict[str, str] = {}
        if not load or not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.py")):
            if path.stem.startswith("_"):
                continue
            self.add_source(path.read_text(), str(path))

    def add_source(self, source: str, filename: str) -> list[str]:
        """Load one skill file's source; return the public functions it adds."""
        missing = _unavailable_builtins(source, filename)
        if missing:
            raise CodePolicyError(f"skill file {filename} uses {', '.join(missing)}, which skills "
                                  "do not have (the restricted builtins)")
        namespace = _namespace("dfc_skill_library", self)
        try:
            exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - by design
        except Exception as exc:
            raise CodePolicyError(f"skill file {filename} failed to load: {exc}") from exc
        if "run" in namespace:
            raise CodePolicyError(f"skill file {filename} defines run(); skills are not programs")
        added = []
        for name, value in namespace.items():
            if name.startswith("_") or not inspect.isfunction(value):
                continue
            if value.__code__.co_filename != filename:
                continue  # not defined here
            if name in self._functions:
                raise CodePolicyError(
                    f"skill {name!r} is defined in both {self._origin[name]} and {filename}")
            if not (value.__doc__ or "").strip():
                raise CodePolicyError(f"skill {name!r} in {filename} has no docstring")
            self._functions[name] = value
            self._origin[name] = filename
            added.append(name)
        self._files[filename] = source
        return added

    def __getattr__(self, name: str):
        functions = self.__dict__.get("_functions", {})
        try:
            return functions[name]
        except KeyError:
            raise AttributeError(
                f"no skill named {name!r}; the skill library has: {sorted(functions)}") from None

    def __dir__(self):
        return sorted(self._functions)

    def names(self) -> list[str]:
        return sorted(self._functions)

    def files(self) -> dict[str, str]:
        """Source of every loaded file, keyed by path."""
        return dict(self._files)

    def digest(self) -> str:
        """Short hash of the library's source, to tell which version a program ran with."""
        import hashlib

        h = hashlib.sha256()
        for filename in sorted(self._files):
            h.update(Path(filename).name.encode() + b"\0" + self._files[filename].encode() + b"\0")
        return h.hexdigest()[:12]


def load_skill_library(directory: str | Path | None = None) -> SkillLibrary:
    """The skill library in ``directory`` (default: ``SKILLS_DIR``, the cijntje-skills checkout)."""
    return SkillLibrary(directory)


def compile_program(source: str, filename: str = "<code policy>", *, skills=None, robot=None):
    """Execute program source in a restricted namespace; return its ``run``.

    ``skills`` is the :class:`SkillLibrary` the program sees as ``skills``;
    by default the library in ``SKILLS_DIR``, loaded fresh.
    """
    if skills is None:
        skills = load_skill_library()
    namespace = _namespace("dfc_code_policy", skills)
    try:
        exec(compile(source, filename, "exec"), namespace)  # noqa: S102 - by design
    except Exception as exc:
        raise CodePolicyError(f"code policy program {filename} failed to load: {exc}") from exc
    run = namespace.get("run")
    if not callable(run):
        raise CodePolicyError(f"code policy program {filename} defines no run(robot)")
    if not inspect.isgeneratorfunction(run):
        raise CodePolicyError(
            f"code policy program {filename}: run(robot) must be a generator "
            "(yield action rows, e.g. `yield from robot.hold_home()`)"
        )
    if robot is not None:
        # A copied inspect cell may use the existing shorthand names. Each
        # program gets its own bindings, never the persistent inspection state.
        namespace.setdefault("streams", robot._sensors)
        namespace.setdefault("tools", robot.tools)
        namespace.setdefault("parameters", robot.parameters)
    return run


# --------------------------------------------------------------------------- #
# The primitive API a program sees
# --------------------------------------------------------------------------- #


class ReadOnlyRobot:
    """Observation, perception, planning and numerical models shared by inspect and run."""

    def __init__(
        self,
        layout,
        q_slices: dict[str, slice],
        home_q: dict[str, np.ndarray],
        frequency_hz: float,
        *,
        tools=None,
        kinematics_urdf="",
    ) -> None:
        self._layout = layout
        self._q_slices = dict(q_slices)
        self._home = {side: np.asarray(q, dtype=np.float64).ravel().copy()
                      for side, q in home_q.items()}
        self._state: np.ndarray | None = None
        self._task = ""
        self._images: dict[str, np.ndarray] = {}
        self._depth_source = None
        self._depth_shot = None
        self._depth_asked = False
        self._observed_ns = 0
        self._looked = False
        self._last_look_ns = -1
        self._wrench: dict[str, np.ndarray] = {}
        self._gripper: dict[str, float] = {}
        self._grip_force: dict[str, float] = {}
        self.tools = tools
        self._policy_streams = None
        self._sensors = None
        self._model_query = None
        self._kinematics_urdf = kinematics_urdf
        self._kinematics = None
        self._planning = None
        self.parameters: dict = {}
        self.results: dict = {}
        #: Driven sides, in canonical action order.
        self.sides: tuple[str, ...] = tuple(layout.sides)
        #: Seconds per action row (one eval tick).
        self.dt = 1.0 / float(frequency_hz)

    # -- state -----------------------------------------------------------------

    @property
    def sensors(self):
        """Read-only Streams shared by inspection and execution. Use names(), value(),
        last(name, k), timestamps() or image(). Example: robot.sensors.last("right/tau", 50).
        Live reads are independent of the current observation. Checks use frozen data.
        Jenga simulations publish synthetic arm data each tick and freeze camera views.
        """
        if self._sensors is None:
            raise CodePolicyError("no sensor history in this environment")
        return self._sensors

    @property
    def model(self):
        """Read-only RDK predictions. Use robot.model.studio for the virtual Rizon."""
        from .flexiv_model import FlexivModel

        return FlexivModel(self.sides, self._sensors, self._model_query)

    @property
    def kinematics(self):
        """Local base-frame FK, Jacobian and bounded IK; no hardware access."""
        if self._kinematics is None:
            from ..tools.kinematics import ArmKinematics, DEFAULT_URDF, RobotKinematics

            model = ArmKinematics(self._kinematics_urdf or DEFAULT_URDF)
            if any(self._layout.action_dof(side) != model.dof for side in self.sides):
                raise CodePolicyError("kinematics model DOF does not match the driven arms")
            self._kinematics = RobotKinematics(self, model)
        return self._kinematics

    @property
    def curve(self):
        """Fit and track the 3D centerline of a cable, rope or hose locally."""
        from ..tools.curve import RobotCurve

        return RobotCurve()

    @property
    def geometry(self):
        """Local point clouds, feature fits, grasp proposals and collision geometry."""
        from ..tools.geometry import RobotGeometry

        return RobotGeometry(self)

    @property
    def planning(self):
        """Offline joint-space planning against an explicit collision scene."""
        if self._planning is None:
            from ..tools.planning import RobotPlanning

            self._planning = RobotPlanning(self.kinematics)
        return self._planning

    def _observe(self, obs: dict) -> None:
        self._state = np.asarray(obs["observation.state"], dtype=np.float64).ravel()
        self._task = str(obs.get("task", ""))
        prefix = "observation.images."
        self._images = {
            key[len(prefix):]: np.asarray(value).copy()
            for key, value in obs.items() if key.startswith(prefix)
        }
        prefix = "observation.wrench."
        self._wrench = {
            key[len(prefix):]: np.asarray(value, dtype=np.float64).ravel().copy()
            for key, value in obs.items() if key.startswith(prefix)
        }
        prefix = "observation.gripper."
        self._gripper = {key[len(prefix):]: float(value)
                         for key, value in obs.items() if key.startswith(prefix)}
        prefix = "observation.gripper_force."
        self._grip_force = {key[len(prefix):]: float(value)
                            for key, value in obs.items() if key.startswith(prefix)}
        if self._looked:  # the program looked at the previous observation
            self._last_look_ns = self._observed_ns
        self._observed_ns, self._looked = time.monotonic_ns(), False
        self._depth_source = obs.get("scene_depth")
        self._depth_shot, self._depth_asked = None, False

    @property
    def streams(self) -> tuple[str, ...]:
        """Names of the extra streams this policy asked for (``policy.streams``)."""
        return () if self._policy_streams is None else self._policy_streams.keys

    def stream_age(self, name: str) -> float | None:
        """Seconds since the newest sample of a requested stream was captured.

        None until the stream has published its first sample. Use it to wait
        for a stream without raising.
        """
        return self._stream_call("age_s", name)

    def stream(self, name: str, max_age_s: float = 1.0) -> np.ndarray:
        """Newest sample of a requested stream, in its published shape.

        Unlike ``camera()``, this reads the live stream when called: it is not
        tied to the chunk's observation. A depth stream is float32 ``(H, W)``
        metres aligned to its left view, NaN where nothing was matched. Raises
        if the stream was not requested, has not started, or its newest sample
        is older than ``max_age_s``.
        """
        return self._stream_call("read", name, max_age_s)

    def _stream_call(self, method: str, name: str, *args):
        from ..policy_streams import PolicyStreamError

        if self._policy_streams is None:
            raise CodePolicyError(
                f"stream {name!r} unavailable: no streams in this run. Request it "
                "under policy.streams, and note streams only run in a live eval."
            )
        try:
            return getattr(self._policy_streams, method)(name, *args)
        except PolicyStreamError as exc:
            raise CodePolicyError(str(exc)) from None

    @property
    def cameras(self) -> tuple[str, ...]:
        """Available RGB view names in the current observation."""
        return tuple(self._images)

    def camera(self, name: str) -> np.ndarray:
        """Copy of a uint8 RGB image from this inference chunk's observation.

        Names are canonical feature suffixes (e.g. ``static_left``). This does
        not capture a new frame; images refresh together with joint state.
        """
        self._looked = True
        try:
            return self._images[name].copy()
        except KeyError:
            raise CodePolicyError(
                f"camera {name!r} unavailable; available: {self.cameras}. "
                "Enable the camera/view and recording.video in the eval configuration."
            ) from None

    def scene_depth(self):
        """The session's stereo depth for this observation, or ``None``.

        A shot (``left``, ``depth_m``, ``valid``) from the rig's depth stream:
        the left image and the metric depth computed from that same capture,
        taken with the arm where it is now. ``None`` when the rig publishes no
        depth, the frame is too old, the arm has moved since, or the frame was
        captured before the program's previous look — a second look is always
        of a later moment than the first. Fall back to
        ``robot.tools.foundationstereo`` on ``robot.camera`` then.
        """
        self._looked = True
        if not self._depth_asked:
            self._depth_asked = True
            source = self._depth_source
            shot = source() if callable(source) else source
            if shot is not None and int(shot.t_ns) > self._last_look_ns:
                self._depth_shot = shot
        return self._depth_shot

    def _camera_models(self) -> dict:
        """The camera models in ``parameters``: the skill server fills it from the rig's one
        calibration file at launch (``rig_calibration``), so this is that file's content."""
        from ..camera_geometry import CameraGeometryError, cameras_from

        try:
            return cameras_from(self.parameters, "rig calibration")
        except CameraGeometryError as exc:
            raise CodePolicyError(str(exc)) from None

    def camera_model(self, name: str, shape=None, q=None) -> dict:
        """Where camera ``name`` is and how it sees: ``{"name", "side", "K", "image_size",
        "T_base_camera"}``, with ``T_base_camera`` in ``side``'s arm base frame.

        ``name`` is a camera of the rig calibration (``"static"``, ``"wrist_right"``,
        ``"wrist_left"``). ``shape`` is the image or depth the pixels belong to
        (``K`` is for that size; default the calibrated one). A wrist camera is
        placed by the arm's joints ``q`` (default: measured now; give the joints
        of the frame's capture time when the arm moved since). The 3D viewer
        reads the same file through the same ``camera_geometry`` models.
        """
        from ..camera_geometry import CameraGeometryError

        models = self._camera_models()
        model = models.get(str(name))
        if model is None:
            raise CodePolicyError(f"camera {name!r} has no calibration; calibrated: {sorted(models)}")
        if shape is not None and not isinstance(shape, tuple):
            shape = tuple(np.shape(shape))           # an image or depth array
        if shape is None:
            if model.image_size is None:
                raise CodePolicyError(f"camera {name!r}: give the image shape (no calibrated size)")
            shape = (model.image_size[1], model.image_size[0])
        shape = shape[:2]
        flange = None
        if model.on_arm:
            joints = self.q(model.side) if q is None else np.asarray(q, dtype=float)
            flange = self.kinematics.model.fk(joints)
        try:
            return model.view(shape, flange)
        except CameraGeometryError as exc:
            raise CodePolicyError(str(exc)) from None

    @property
    def task(self) -> str:
        """The run's language instruction."""
        return self._task

    def q(self, side: str) -> np.ndarray:
        """Latest measured joint positions of ``side``."""
        if self._state is None:
            raise CodePolicyError("no observation yet")
        try:
            q = self._state[self._q_slices[side]]
            if not np.isfinite(q).all():
                raise CodePolicyError(f"joint telemetry for {side} is missing, stale or nonfinite")
            return q.copy()
        except KeyError:
            raise CodePolicyError(
                f"unknown side {side!r}; driven sides: {list(self.sides)}"
            ) from None

    def wrench(self, side: str) -> np.ndarray:
        """Latest external wrench at the TCP of ``side``: ``[fx, fy, fz, mx, my, mz]``.

        Forces [N] and moments [Nm] as the arm estimates them, in its world
        frame (RDK ``ext_wrench_in_world``). On the inclined Jenga mounts the
        controller world is level and joint-angle FK uses the tilted base.
        Hardware readings can carry a bias of several newtons. Use the change
        from a stationary, contact-free baseline. Simulated readings have no
        bias. Refreshes with the joint state. Raises if no wrench is available.
        """
        try:
            return self._wrench[side].copy()
        except KeyError:
            raise CodePolicyError(
                f"no wrench reading for {side!r}: this run does not supply one"
            ) from None

    def wrench_tcp_j7(self, side: str, *, require_quiet: bool = False) -> np.ndarray:
        """Experimental TCP wrench in local axes, [Fx,Fy,Fz,Mx,My,Mz] in N and Nm.

        Each arm has its own 600 s exponential average of J7 temperature.
        The host corrects only Fz for estimated drift since that arm's last
        successful force zero. This reads <side>/wrench_tcp_j7 independently
        of the observation. The original <side>/wrench_tcp and world-frame
        wrench() remain available. Raises if the arm is absent, the reference
        is invalid, or aligned samples are missing or older than 250 ms.

        By default this preserves contact readings. Set require_quiet=True
        to accept only a quiet <side>/j7_load reading at the same instant.
        Its fields are [state, median_z_N, step_N, settled_s]. State 0 means
        unknown, 1 quiet, 2 disturbed and 3 persistent load suspected. Quiet
        cannot prove absence of contact. Simulation returns the synthetic
        TCP wrench unchanged and raises if require_quiet is requested.
        """
        if side not in ("left", "right") or side not in self.sides:
            raise CodePolicyError(f"arm {side!r} is unavailable in this launch")
        sensors = self.sensors
        simulated = getattr(sensors, "_simulated_j7", False) is True
        if require_quiet and simulated:
            raise CodePolicyError(f"require_quiet needs the physical {side}/j7_load monitor")

        def recent(signal, width):
            name = f"{side}/{signal}"
            try:
                batch = sensors.last(name, 64)
            except KeyError:
                raise CodePolicyError(f"{name} is unavailable in this run") from None
            if not batch.n:
                raise CodePolicyError(f"{name} has no sample with a valid force-zero reference")
            if batch.newest.shape != (width,) or not np.isfinite(batch.newest).all():
                raise CodePolicyError(f"invalid {name} sample")
            now = getattr(sensors, "snapshot_ns", time.monotonic_ns())
            if not 0 <= now - batch.newest_t_ns <= 250_000_000:
                raise CodePolicyError(f"{name} sample is stale or has a future timestamp")
            return batch

        # Both a live publish and a frozen snapshot can straddle adjacent
        # ticks. Keep the latest common tick, then check newer flags too.
        samples = recent("wrench_tcp_j7", 6)
        if simulated:
            return samples.newest.copy()
        load = recent("j7_load", 4) if require_quiet else None
        status = recent("j7_drift", 4)
        stamps = np.intersect1d(samples.t_ns, status.t_ns)
        if load is not None:
            stamps = np.intersect1d(stamps, load.t_ns)
        now = getattr(sensors, "snapshot_ns", time.monotonic_ns())
        if not stamps.size or not 0 <= now - int(stamps[-1]) <= 250_000_000:
            raise CodePolicyError(f"no fresh aligned J7 wrench and force-zero reference for {side}")
        stamp = stamps[-1]
        refs = status.data[status.t_ns >= stamp]
        if (not np.isfinite(refs).all() or np.any(refs[:, 0] != 1)
                or np.any(refs[:, 2] != refs[0, 2])):
            raise CodePolicyError(f"{side}/wrench_tcp_j7 has no consistent force-zero reference")
        if load is not None:
            states = load.data[load.t_ns >= stamp]
            if not np.isfinite(states).all() or np.any(states[:, 0] != 1):
                raise CodePolicyError(f"{side}/j7_load has no confirmed quiet reading")
        wrench = samples.data[np.searchsorted(samples.t_ns, stamp)]
        if not np.isfinite(wrench).all():
            raise CodePolicyError(f"invalid {side}/wrench_tcp_j7 sample")
        return wrench.copy()

    def gripper_width(self, side: str) -> float | None:
        """Measured finger opening of ``side`` in metres, or None if the run supplies none.

        Refreshes with the joint state. A gripper that has not been homed
        reports 0 whatever it is told: compare the reading open and closed
        before relying on the fingers.
        """
        return getattr(self, "_gripper", {}).get(side)

    def grip_force(self, side: str) -> float | None:
        """Measured grip force of ``side``'s gripper [N], or None if the run supplies none.

        One number for the whole gripper: how hard the jaws squeeze, as the
        gripper reports it. Near 0 with nothing held, drifting by a newton or two;
        it says nothing about which finger touches what. Refreshes with the joint
        state.
        """
        return self._grip_force.get(side)

    def home(self, side: str) -> np.ndarray:
        """Configured home joint positions of ``side`` (``task.collection.start_qpos``)."""
        try:
            return self._home[side].copy()
        except KeyError:
            raise CodePolicyError(
                f"no home pose for {side!r}: set task.collection.start_qpos.{side} "
                "(dashboard: Record home pose)"
            ) from None

    def steps(self, seconds: float) -> int:
        """Number of action rows spanning ``seconds`` (at least one)."""
        return max(1, int(round(float(seconds) / self.dt)))

    def base_pose(self, side: str) -> np.ndarray:
        """4x4 pose of ``side``'s arm base in the rig's mount frame (x right, y forward, z up).

        Each arm's kinematics, planning and calibration data are in its own base
        frame; ``inv(base_pose(a)) @ base_pose(b)`` maps poses in ``b``'s base
        frame into ``a``'s.
        """
        from ..tools import rig_model

        if side not in self._q_slices:
            raise CodePolicyError(f"unknown side {side!r}; driven sides: {list(self.sides)}")
        try:
            return rig_model.base_in_mount(side)
        except rig_model.RigModelError as exc:
            raise CodePolicyError(str(exc)) from None


def resting_controllers(profiles: dict) -> dict:
    """Keep modes and gains across an idle hold, never renew an active wrench."""
    return {
        side: ({**profile, "wrench": [0.0] * 6}
               if profile["mode"] == "cartesian_force" else profile)
        for side, profile in profiles.items()
    }


class Robot(ReadOnlyRobot):
    """What a code-policy program can see and do.

    Every motion primitive is a generator of canonical action rows; compose them
    with ``yield from``. Measured state is refreshed at each chunk boundary
    (every ``chunk_steps`` rows), so a primitive that reads ``q`` sees the
    latest observation when it starts.
    """

    def __init__(self, layout, q_slices, home_q, frequency_hz, *, tools=None, kinematics_urdf=""):
        super().__init__(layout, q_slices, home_q, frequency_hz,
                         tools=tools, kinematics_urdf=kinematics_urdf)
        self._target: np.ndarray | None = None
        self.continuous = False
        self.commanded_grippers: frozenset[str] = frozenset()
        #: ``{side: N or None}`` grip force caps set by :meth:`set_grip_force`.
        self.grip_force_limits: dict[str, float | None] = {}
        self._controllers: dict[str, dict] = {}
        self.agent = Agent()

    @property
    def controllers(self) -> dict[str, dict]:
        """Requested profiles, keyed by arm. Omitted arms use startup joint impedance."""
        return copy.deepcopy(self._controllers)

    def switch_controller(self, side: str, mode: str, **settings) -> None:
        """Request one arm's controller on the next yielded row.

        Modes are "joint_impedance" (startup gains by default) and
        "cartesian_force" (WORLD frame, Z force by default). For force control
        pass axes=[x, y, z, False, False, False] selecting one or more linear
        axes with booleans. Optionally supply wrench=[Fx, Fy, Fz, 0, 0, 0]
        (10 N total maximum). Other axes hold the measured entry pose. Supply
        gains as in set_control_coefficients. The other arm keeps its settings.

        Yield a hold row for the change. On hardware a mode switch stops the
        switching arm before the new mode takes effect, even if it was moving.
        Entering force mode calls Stop() explicitly. Returning to joints unloads
        force and SwitchMode() stops any remaining motion. The skill need not
        stop the arm first. Changing gains in the same mode skips the mode switch.

        This arm's joint target stays fixed
        throughout force mode and the first row back in joint mode. Start
        subsequent joint motion from target(side). Requires single-row streaming.
        Mode, axis and gain changes pause generation for acknowledgement with
        both arm wrenches zero. Any active wrench follows on an extra row.
        """
        from ..control.dynamic import validate_profile

        if side not in self.sides:
            raise SkillError(f"unknown side {side!r}; driven sides: {list(self.sides)}")
        if getattr(self, "chunk_steps", 1) != 1:
            raise SkillError("controller updates require single-row streaming")
        try:
            self._controllers[side] = validate_profile({"mode": mode, **settings})
        except ValueError as exc:
            raise SkillError(str(exc)) from exc

    def set_control_coefficients(self, side: str, **settings) -> None:
        """Update one arm's gains on the next row, preserving mode and target.

        Joint stiffness_scale is a scalar or seven multipliers of startup gains
        in (0, 1]. Cartesian stiffness is six positive values up to 2000 N/m
        on each translation and 200 Nm/rad on each rotation. damping_ratio
        takes values in [0.3, 0.8], scalar or per-axis (seven joint or six
        Cartesian). Gain changes block for acknowledgment and temporarily
        clear both arm wrenches. They do not require a stop or mode switch.
        Wrench changes alone use set_wrench without a gain update.
        """
        profile = self._controllers.get(side, {"mode": "joint_impedance"})
        stiffness = "stiffness_scale" if profile["mode"] == "joint_impedance" else "stiffness"
        if not settings or set(settings) - {stiffness, "damping_ratio"}:
            raise SkillError(f"expected {stiffness} and/or damping_ratio")
        self.switch_controller(side, **{**profile, **settings})

    def set_wrench(self, side: str, wrench) -> None:
        """Command [Fx,Fy,Fz,0,0,0] in WORLD, in N and Nm, on selected force axes.

        Requires cartesian_force. The target is the wrench sensed at the TCP.
        For example, a positive Z target can move the arm toward negative Z
        as it seeks contact. Maximum force norm is 10 N. Keep yielding rows
        for the requested duration. Yield zeros before leaving contact. A
        handoff clears the wrench.
        """
        profile = self._controllers.get(side, {})
        if profile.get("mode") != "cartesian_force":
            raise SkillError(f"{side}: set_wrench requires cartesian_force")
        self.switch_controller(side, **{**profile, "wrench": wrench})

    def set_grip_force(self, side: str, newtons: float | None) -> None:
        """Cap how hard ``side``'s gripper squeezes, from the next row on.

        The gripper closes toward its target but stops pushing at ``newtons``,
        so closing (gripper 1) on an object grips it with about that force. The
        cap holds until set again; ``None`` goes back to the arm's configured
        force. The arm clamps the value to the gripper's own force range.
        """
        if side not in self._q_slices:
            raise CodePolicyError(f"unknown side {side!r}; driven sides: {list(self.sides)}")
        if newtons is not None:
            newtons = float(newtons)
            if not 0.0 < newtons < math.inf:
                raise CodePolicyError(f"grip force must be a positive number of newtons, got {newtons}")
        self.grip_force_limits[side] = newtons

    # -- actions ---------------------------------------------------------------

    def seed_target(self, q: dict, gripper: dict | None, gripper_force: dict | None,
                    controllers: dict | None = None) -> None:
        """Give a fresh skill the command held by its rollout, separate from telemetry."""
        if self._state is not None or self._target is not None:
            raise CodePolicyError("seed the target only once, before the first observation")
        if (set(q) != set(self.sides) or not set(gripper or {}).issubset(self.sides)
                or not set(gripper_force or {}).issubset(gripper or {})):
            raise CodePolicyError("incompatible handoff sides")
        row = self.action(q, gripper)
        if not np.isfinite(row).all() or any(not 0 <= g <= 1 for g in (gripper or {}).values()):
            raise CodePolicyError("invalid handoff target")
        for side, value in (gripper_force or {}).items():
            self.set_grip_force(side, value)
        for side, profile in (controllers or {}).items():
            self.switch_controller(side, **profile)
        self._controllers = resting_controllers(self._controllers)
        self.commanded_grippers = frozenset(gripper or {})
        self._target = row

    def target(self, side: str) -> np.ndarray:
        """Last commanded joints in a continuous rollout, or measured q before any target."""
        if self._target is None:
            return self.q(side)
        return self._target[self._layout.primary_slice(side)].copy()

    def handoff(self, reason: str = "handoff") -> Iterator[_Handoff]:
        """Offer a switch where holding is acceptable. On resume, recheck the fresh scene.

        Use ``yield from robot.handoff("between transfers")``. Outside continuous
        rollouts this has no effect.
        """
        if self.continuous:
            if not isinstance(reason, str) or not reason.strip():
                raise CodePolicyError("a handoff needs a nonempty reason")
            yield _Handoff(reason[:1000])

    def action(self, q: dict, gripper=None) -> np.ndarray:
        """One canonical action row from per-side joint targets.

        ``q`` maps each joint-controlled side to its 7 joint targets. Force-
        controlled arms keep their last joint target. ``gripper`` is one
        value for all sides or a per-side dict (0 = open, 1 = closed). Omitted
        grippers keep their targets in continuous rollouts and otherwise default to 0.
        For continuous rollouts use this method to command a gripper. A plain
        NumPy row without explicit gripper information controls joints only.
        """
        if self._controllers:
            q = dict(q)
            for side, profile in self._controllers.items():
                if profile["mode"] == "cartesian_force":
                    q[side] = self.target(side)
        missing = [side for side in self.sides if side not in q]
        if missing:
            raise CodePolicyError(f"action has no joint targets for {missing}")
        if gripper is None:
            gripper = {}
        if not isinstance(gripper, dict):
            gripper = {side: float(gripper) for side in self.sides}
        row = self._layout.pack_action(q, gripper, dtype=np.float64)
        if self.continuous:
            row = row.view(_ActionRow)
            row.grippers = frozenset(gripper).intersection(self.sides)
            if self._target is not None:
                for side in self.commanded_grippers - row.grippers:
                    index = self._layout.gripper_index(side)
                    row[index] = self._target[index]
        return row

    def _repeat(self, row: np.ndarray, seconds) -> Iterator[np.ndarray]:
        if seconds is None:
            while True:
                yield row.copy()
        for _ in range(self.steps(seconds)):
            yield row.copy()

    def hold_home(self, seconds: float | None = None, gripper=None) -> Iterator[np.ndarray]:
        """Command every driven side to its home pose; forever if ``seconds`` is None."""
        row = self.action({side: self.home(side) for side in self.sides}, gripper)
        yield from self._repeat(row, seconds)

    def hold(self, seconds: float | None = None, gripper=None) -> Iterator[np.ndarray]:
        """Hold the continuous target, or the joints measured when this primitive starts."""
        row = self.action({side: self.target(side) for side in self.sides}, gripper)
        yield from self._repeat(row, seconds)

    # -- several arms ------------------------------------------------------------

    def arm(self, side: str, hold: dict | None = None, gripper: dict | None = None) -> "ArmView":
        """This robot as if only ``side`` were driven, for one-arm skills in a several-arm program.

        The view's rows command ``side`` as the skill asks and every other driven
        arm at ``hold[other]`` (default: ``target(other)``). ``gripper``
        pins gripper values per side (``{side: 0..1}``) whatever the skill asks
        for, e.g. a gripper that must stay closed; other arms' grippers are
        otherwise held in continuous rollouts or open (0). Everything else (``q``, ``wrench``, ``kinematics``,
        cameras, streams, ``results`` ...) is this robot's.
        """
        return ArmView(self, side, hold=hold, gripper=gripper)


class ArmView:
    """``Robot.arm(side, ...)``: a robot whose only driven side is ``side``."""

    def __init__(self, robot: Robot, side: str, *, hold=None, gripper=None) -> None:
        if side not in robot.sides:
            raise CodePolicyError(f"unknown side {side!r}; driven sides: {list(robot.sides)}")
        others = [other for other in robot.sides if other != side]
        hold = dict(hold or {})
        unknown = sorted(set(hold) - set(others)) + sorted(set(gripper or {}) - set(robot.sides))
        if unknown:
            raise CodePolicyError(f"arm view of {side!r}: no other driven side {unknown}")
        self._robot = robot
        self._held = {}
        for other in others:
            q = np.asarray(hold[other] if other in hold else robot.target(other), dtype=np.float64).ravel()
            if q.shape != robot.q(other).shape or not np.isfinite(q).all():
                raise CodePolicyError(f"arm view of {side!r}: bad hold pose for {other!r}")
            self._held[other] = q.copy()
        self._pinned = {name: float(value) for name, value in (gripper or {}).items()}
        if not all(0.0 <= value <= 1.0 for value in self._pinned.values()):
            raise CodePolicyError("gripper values are 0 (open) to 1 (closed)")
        self.side = side
        self.sides: tuple[str, ...] = (side,)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._robot, name)

    def held(self, side: str) -> np.ndarray:
        """Where the view holds ``side`` (an arm other than its own)."""
        return self._held[side].copy()

    def action(self, q: dict, gripper=None) -> np.ndarray:
        """One row: ``q[side]`` for this view's arm, every other arm held where the view holds it."""
        if self.side not in q:
            raise CodePolicyError(f"action has no joint targets for {[self.side]}")
        asked = gripper.get(self.side) if isinstance(gripper, dict) else gripper
        grippers = {} if asked is None else {self.side: float(asked)}
        grippers.update(self._pinned)
        return self._robot.action({self.side: q[self.side], **self._held}, grippers)

    def hold_home(self, seconds: float | None = None, gripper=None) -> Iterator[np.ndarray]:
        """This arm to its home pose, the others held."""
        yield from self._robot._repeat(self.action({self.side: self.home(self.side)}, gripper), seconds)

    def hold(self, seconds: float | None = None, gripper=None) -> Iterator[np.ndarray]:
        """Hold this arm at its continuous target or measured pose, the others held."""
        yield from self._robot._repeat(self.action({self.side: self.target(self.side)}, gripper), seconds)


# --------------------------------------------------------------------------- #
# The Policy adapter
# --------------------------------------------------------------------------- #


class CodePolicy:
    """Runs a code-policy program behind the :class:`~.client.Policy` protocol."""

    def __init__(
        self,
        run,
        robot: Robot,
        *,
        chunk_steps: int = 15,
        name: str = "program",
        decide=None,
        continuous: bool = False,
    ) -> None:
        self._run = run
        self._decide = decide
        self.robot = robot
        self.chunk_steps = max(1, int(chunk_steps))
        if continuous and self.chunk_steps != 1:
            raise CodePolicyError("continuous rollouts require chunk_steps=1")
        self.continuous = self.robot.continuous = continuous
        self.handoff: str | None = None
        self.robot.chunk_steps = self.chunk_steps
        self.name = name
        self._program: Iterator | None = None
        self._last_row: np.ndarray | None = robot._target if continuous else None
        self._last_force = robot.grip_force_limits.copy() if continuous else {}
        self._last_controllers = robot.controllers
        self._failed: Exception | None = None
        #: True once the program has returned; later chunks hold its last target.
        self.finished = False

    def _next_row(self) -> np.ndarray | None:
        try:
            row = next(self._program)
            while isinstance(row, Decision):
                if self._decide is None or self.chunk_steps != 1:
                    raise CodePolicyError("decisions need a live handler and chunk_steps=1")
                answer = self._decide(row)
                if answer not in row.choices:
                    raise CodePolicyError("unoffered decision")
                row = self._program.send(answer)
        except StopIteration:
            return None
        except CodePolicyError:
            raise
        except Exception as exc:
            error = SkillError if self.continuous else CodePolicyError
            raise error(f"code policy {self.name!r} raised: {exc!r}") from exc
        if self.continuous and isinstance(row, _Handoff):
            # A set_grip_force call only takes effect when a command is issued.
            self.robot.grip_force_limits = self._last_force.copy()
            self.robot._controllers = resting_controllers(self._last_controllers)
            self.handoff = row.reason
            return None
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (self.robot._layout.dim,) or not np.all(np.isfinite(arr)):
            raise CodePolicyError(
                f"code policy {self.name!r} yielded an invalid action of shape "
                f"{arr.shape}; expected finite ({self.robot._layout.dim},)"
            )
        if self.robot._controllers:
            # Keep the joint companion continuous even for precomputed or raw rows.
            # The arm owner performs the measured-state handover back to joints.
            arr = arr.copy()
            for side, profile in self.robot._controllers.items():
                previous = self._last_controllers.get(side, {})
                if "cartesian_force" in (profile["mode"], previous.get("mode")):
                    indices = self.robot._layout.primary_slice(side)
                    arr[indices] = (self.robot.q(side) if self._last_row is None
                                    else self._last_row[indices])
            self._last_controllers = self.robot.controllers
        if self.continuous:
            # Resolve omission at yield time. Skills can precompute rows or
            # discard them, and a numeric zero alone must never open a gripper.
            explicit = row.grippers if isinstance(row, _ActionRow) else frozenset()
            arr = arr.copy()
            for side in self.robot.sides:
                if side not in explicit:
                    i = self.robot._layout.gripper_index(side)
                    arr[i] = self._last_row[i] if self._last_row is not None else 0.0
            self.robot.commanded_grippers |= explicit
        return arr

    def infer(self, obs: dict) -> np.ndarray:
        if self._failed is not None:
            raise CodePolicyError(f"code policy {self.name!r} already failed") from self._failed
        self.handoff = None
        self.robot._observe(obs)
        if self._program is None:
            self._program = self._run(self.robot)
            log.info("code policy %r started", self.name)
        rows: list[np.ndarray] = []
        try:
            while not self.finished and len(rows) < self.chunk_steps:
                row = self._next_row()
                if self.handoff is not None:
                    break
                if row is None:
                    self.finished = True
                    log.info("code policy %r finished; holding its last target", self.name)
                    break
                rows.append(row)
        except CodePolicyError as exc:
            self._failed = exc
            raise
        if rows:
            self._last_row = rows[-1]
            if self.continuous or self.robot._controllers:
                self.robot._target = self._last_row.copy()
            if self.continuous:
                self._last_force = {side: value for side, value in self.robot.grip_force_limits.items()
                                    if side in self.robot.commanded_grippers}
            return np.stack(rows)
        # Finished or suspended. The sender keeps grip limits and controller
        # gains, with zero wrench, until the next real row.
        hold = self._last_row
        if hold is None:
            hold = self.robot.action({side: self.robot.q(side) for side in self.robot.sides})
            self._last_row = hold
        return np.tile(hold, (self.chunk_steps, 1))

    def close(self) -> None:
        if self._program is not None:
            self._program.close()
        # The continuous rollout owns these readers across successive skills.
        if not self.continuous and self.robot._policy_streams is not None:
            self.robot._policy_streams.close()
