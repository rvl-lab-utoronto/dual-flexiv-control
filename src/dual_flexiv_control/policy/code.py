"""Code as policy: a local Python program that drives the eval loop.

A code policy is a program, not a model. It defines a generator::

    def run(robot):
        yield from robot.hold_home()

that yields one canonical action row (``(layout.dim,)``, the same 16-wide
``[q_d, gripper]`` per side vector a model server returns) per eval tick.
:class:`CodePolicy` adapts it to the :class:`~.client.Policy` protocol:
each ``infer(obs)`` refreshes the program's view of the robot and pulls the next
``chunk_steps`` rows, so the rest of the eval path — chunk validation, the
action executor, interpolation, recording, visualization, and every arm-side
guardrail — is unchanged. Nothing the program does reaches the robot except
through those rows.

Programs see :class:`Robot`, its camera snapshots and tool library (plus ``np``,
``cv2`` and ``math``), and run with a
restricted set of builtins (no ``import``, ``open``, ``eval``…). That keeps
programs to the primitive API; it is a guard against mistakes, not a security
sandbox for untrusted code.

Primitives currently emit absolute joint targets, so every driven side must use
a ``qpos`` controller.
"""

from __future__ import annotations

import builtins
import inspect
import json
import logging
import math
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np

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
    those as transient server faults, but a broken program is deterministic, so
    it must end the rollout instead of being retried.
    """


# --------------------------------------------------------------------------- #
# Program loading
# --------------------------------------------------------------------------- #


def builtin_programs() -> list[str]:
    """Names of the built-in programs (``policy.code.program=<name>``)."""
    return sorted(
        path.stem for path in PROGRAMS_DIR.glob("*.py") if not path.stem.startswith("_")
    )


def resolve_program(spec: str) -> Path:
    """Map ``policy.code.program`` to a source file.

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


def code_policy_name(cfg) -> str:
    """Recording identity for a code policy: ``<policy.name>_<program>``.

    Each program then records into its own eval dataset rather than every code
    program sharing one ``code`` dataset.
    """
    base = str(getattr(cfg, "name", None) or "code")
    program = program_name(cfg.code.program)
    if base == program or base.endswith(f"_{program}"):
        return base
    return f"{base}_{program}"


def compile_program(source: str, filename: str = "<code policy>"):
    """Execute program source in a restricted namespace; return its ``run``."""
    try:
        import cv2
    except ImportError as exc:
        raise CodePolicyError(
            "code policies require OpenCV; install opencv-python-headless "
            "in the session daemon's Python environment (included in .[policy])"
        ) from exc
    namespace = {
        "__builtins__": {**_SAFE_BUILTINS, "__import__": _numpy_internal_import},
        "__name__": "dfc_code_policy",
        "np": np,
        "cv2": cv2,
        "math": math,
    }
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
    return run


# --------------------------------------------------------------------------- #
# The primitive API a program sees
# --------------------------------------------------------------------------- #


class Robot:
    """What a code-policy program can see and do.

    Every motion primitive is a generator of canonical action rows; compose them
    with ``yield from``. Measured state is refreshed at each chunk boundary
    (every ``chunk_steps`` rows), so a primitive that reads ``q`` sees the
    latest observation when it starts.
    """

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
        self.tools = tools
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

    @property
    def cameras(self) -> tuple[str, ...]:
        """Available RGB view names in the current observation."""
        return tuple(self._images)

    def camera(self, name: str) -> np.ndarray:
        """Copy of a uint8 RGB image from this inference chunk's observation.

        Names are canonical feature suffixes (e.g. ``static_left``). This does
        not capture a new frame; images refresh together with joint state.
        """
        try:
            return self._images[name].copy()
        except KeyError:
            raise CodePolicyError(
                f"camera {name!r} unavailable; available: {self.cameras}. "
                "Enable the camera/view and recording.video in the eval configuration."
            ) from None

    @property
    def task(self) -> str:
        """The run's language instruction."""
        return self._task

    def q(self, side: str) -> np.ndarray:
        """Latest measured joint positions of ``side``."""
        if self._state is None:
            raise CodePolicyError("no observation yet")
        try:
            return self._state[self._q_slices[side]].copy()
        except KeyError:
            raise CodePolicyError(
                f"unknown side {side!r}; driven sides: {list(self.sides)}"
            ) from None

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

    # -- actions ---------------------------------------------------------------

    def action(self, q: dict, gripper=0.0) -> np.ndarray:
        """One canonical action row from per-side joint targets.

        ``q`` maps every driven side to its 7 joint targets; ``gripper`` is one
        value for all sides or a per-side dict (0 = open, 1 = closed).
        """
        missing = [side for side in self.sides if side not in q]
        if missing:
            raise CodePolicyError(f"action has no joint targets for {missing}")
        grippers = (
            {side: float(gripper.get(side, 0.0)) for side in self.sides}
            if isinstance(gripper, dict)
            else {side: float(gripper) for side in self.sides}
        )
        return self._layout.pack_action(
            {side: q[side] for side in self.sides}, grippers, dtype=np.float64
        )

    def _repeat(self, row: np.ndarray, seconds) -> Iterator[np.ndarray]:
        if seconds is None:
            while True:
                yield row.copy()
        for _ in range(self.steps(seconds)):
            yield row.copy()

    def hold_home(self, seconds: float | None = None, gripper=0.0) -> Iterator[np.ndarray]:
        """Command every driven side to its home pose; forever if ``seconds`` is None."""
        row = self.action({side: self.home(side) for side in self.sides}, gripper)
        yield from self._repeat(row, seconds)

    def hold(self, seconds: float | None = None, gripper=0.0) -> Iterator[np.ndarray]:
        """Hold the joints measured when this primitive starts."""
        row = self.action({side: self.q(side) for side in self.sides}, gripper)
        yield from self._repeat(row, seconds)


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
    ) -> None:
        self._run = run
        self.robot = robot
        self.chunk_steps = max(1, int(chunk_steps))
        self.robot.chunk_steps = self.chunk_steps
        self.name = name
        self._program: Iterator | None = None
        self._last_row: np.ndarray | None = None
        self._failed: Exception | None = None
        #: True once the program has returned; later chunks hold its last target.
        self.finished = False

    def _next_row(self) -> np.ndarray | None:
        try:
            row = next(self._program)
        except StopIteration:
            return None
        except CodePolicyError:
            raise
        except Exception as exc:
            raise CodePolicyError(f"code policy {self.name!r} raised: {exc!r}") from exc
        arr = np.asarray(row, dtype=np.float64)
        if arr.shape != (self.robot._layout.dim,) or not np.all(np.isfinite(arr)):
            raise CodePolicyError(
                f"code policy {self.name!r} yielded an invalid action of shape "
                f"{arr.shape}; expected finite ({self.robot._layout.dim},)"
            )
        return arr

    def infer(self, obs: dict) -> np.ndarray:
        if self._failed is not None:
            raise CodePolicyError(f"code policy {self.name!r} already failed") from self._failed
        self.robot._observe(obs)
        if self._program is None:
            self._program = self._run(self.robot)
            log.info("code policy %r started", self.name)
        rows: list[np.ndarray] = []
        try:
            while not self.finished and len(rows) < self.chunk_steps:
                row = self._next_row()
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
            return np.stack(rows)
        # Finished: hold the last commanded target, or the measured pose if the
        # program never commanded anything.
        hold = self._last_row
        if hold is None:
            hold = self.robot.action({side: self.robot.q(side) for side in self.robot.sides})
            self._last_row = hold
        return np.tile(hold, (self.chunk_steps, 1))

    def close(self) -> None:
        if self._program is not None:
            self._program.close()


def build_code_policy(
    cfg,
    layout,
    observer,
    *,
    home_q: dict[str, np.ndarray] | None = None,
    frequency_hz: float = 15.0,
) -> CodePolicy:
    """The :class:`CodePolicy` selected by ``cfg.code`` (a ``PolicyCfg``)."""
    not_qpos = [side for side in layout.sides if layout.field(side) != "q_d"]
    if not_qpos:
        raise ValueError(
            "code policies emit absolute joint targets; select a qpos controller "
            f"(sides with another action space: {not_qpos})"
        )
    try:
        q_slices = {side: observer.state_slice(side, "q") for side in layout.sides}
    except KeyError as exc:
        raise ValueError("policy.kind=code needs 'q' among task.state_signals") from exc
    home = {}
    for side, q in (home_q or {}).items():
        if side not in layout.sides:
            continue
        target = np.asarray(q, dtype=np.float64).ravel()
        if target.shape != (layout.action_dof(side),) or not np.all(np.isfinite(target)):
            raise ValueError(
                f"home pose for {side} must be {layout.action_dof(side)} finite joint "
                f"values, got shape {target.shape}"
            )
        home[side] = target
    path = resolve_program(cfg.code.program)
    run = compile_program(path.read_text(), str(path))
    from ..tools import build_tools

    robot = Robot(layout, q_slices, home, frequency_hz, tools=build_tools(cfg.code.tools),
                  kinematics_urdf=cfg.code.kinematics_urdf)
    if cfg.code.parameters_file:
        try:
            parameters = json.loads(Path(cfg.code.parameters_file).expanduser().read_text())
            if not isinstance(parameters, dict):
                raise ValueError("parameters must be a JSON object")
        except (OSError, ValueError) as exc:
            raise CodePolicyError(f"cannot load policy parameters: {exc}") from exc
        robot.parameters = parameters
    # Lazy wrappers keep optional model/planning dependencies out of motion-only
    # policies and expose the same APIs through the generic tool registry.
    robot.tools.register("fk", lambda *a, **kw: robot.kinematics.fk(*a, **kw))
    robot.tools.register("ik", lambda *a, **kw: robot.kinematics.ik(*a, **kw))
    robot.tools.register("jacobian", lambda *a, **kw: robot.kinematics.jacobian(*a, **kw))
    robot.tools.register("plan_joint", lambda *a, **kw: robot.planning.joint_path(*a, **kw))
    robot.tools.register("plan_cartesian", lambda *a, **kw: robot.planning.cartesian_path(*a, **kw))
    log.info("code policy: program %s (%d rows per chunk)", path, cfg.code.chunk_steps)
    return CodePolicy(
        run, robot, chunk_steps=cfg.code.chunk_steps, name=program_name(cfg.code.program)
    )
