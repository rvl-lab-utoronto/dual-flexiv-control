"""The robot as the agent sees it.

Which arms and cameras a session uses, the :class:`Robot` a program runs
against, how a live observation is read from the session's streams, and the API
text shown to the model. This is the only module that imports
``dual_flexiv_control``, and it uses only the code-policy library there (program
loading, kinematics, planning, perception clients), never the control service.
"""

from __future__ import annotations

import copy
import inspect
import time
from types import SimpleNamespace

import numpy as np


class StaleObservation(RuntimeError):
    """Joint or camera data is missing or too old to act on."""


def camera_key(stream: str) -> str:
    """``cam/static/left`` -> ``static_left``: the name programs pass to ``robot.camera``."""
    name = stream[4:] if stream.startswith("cam/") else stream
    return name.replace("/", "_")


class Rig:
    def __init__(self, layout, *, cameras=(), rate_hz: float = 100.0, parameters=None,
                 tools=None, max_joint_vel: float = 1.0, kinematics_urdf: str = "",
                 home: dict | None = None):
        from dual_flexiv_control.tools import ToolLibrary

        self.layout = layout
        self.sides: tuple[str, ...] = tuple(layout.sides)
        self.cameras: tuple[str, ...] = tuple(cameras)
        self.rate_hz = float(rate_hz)
        self.parameters = dict(parameters or {})
        self.tools = tools if tools is not None else ToolLibrary()
        self.max_joint_vel = float(max_joint_vel)
        self.kinematics_urdf = kinematics_urdf
        # Where an eval moves each driven arm before the program starts (the task's
        # home pose); empty when the task defines none or it is not known.
        self.home: dict[str, np.ndarray] = {
            side: np.asarray(q, dtype=np.float64).copy()
            for side, q in (home or {}).items() if side in self.sides}
        # The state a program observes: the driven arms' joints, one after another,
        # in float64 (the layout's own state vector is float32 and spans every arm).
        self.q_slices: dict[str, slice] = {}
        offset = 0
        for side in self.sides:
            dof = layout.action_dof(side)
            self.q_slices[side] = slice(offset, offset + dof)
            offset += dof
        self._state_dim = offset
        if self.rate_hz <= 0 or self.max_joint_vel <= 0:
            raise ValueError("rate_hz and max_joint_vel must be positive")

    @classmethod
    def from_config(cls, rig: str, sides, *, task: str | None = None, sam3_url: str = "",
                    stereo_url: str = "", stereo_fast_url: str = "",
                    tool_timeout_s: float = 120.0, **kwargs) -> "Rig":
        """Build from a ``conf/rig/<rig>.yaml`` name and the arms the program drives.

        ``task`` is the task the operator will start the eval with: when it moves
        the arms to a home pose first, programs are checked from that pose.
        """
        from dual_flexiv_control.layout import DFCStateActionLayout
        from dual_flexiv_control.session import compose_config
        from dual_flexiv_control.tools import build_tools

        cfg = compose_config([f"rig={rig}"] + ([f"task={task}"] if task else []))
        missing = [side for side in sides if side not in cfg.arms]
        if missing:
            raise ValueError(f"rig {rig!r} has no arm {missing}; it has {sorted(cfg.arms)}")
        layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], list(sides))
        tools = build_tools(SimpleNamespace(
            sam3_url=sam3_url, foundationstereo_url=stereo_url,
            foundationstereo_fast_url=stereo_fast_url, timeout_s=tool_timeout_s))
        if task and cfg.task.eval.move_to_home:
            configured = cfg.task.collection.start_qpos or {}
            kwargs.setdefault("home", {side: configured[side] for side in sides
                                        if configured.get(side) is not None})
        return cls(layout, tools=tools, **kwargs)

    # -- what a program runs against ---------------------------------------------

    def robot(self, home: dict | None = None):
        """A fresh ``Robot`` for one execution of a program."""
        from dual_flexiv_control.policy.code import Robot

        robot = Robot(
            self.layout, self.q_slices, home or {}, self.rate_hz, tools=self.tools, kinematics_urdf=self.kinematics_urdf,
        )
        robot.parameters = copy.deepcopy(self.parameters)
        return robot

    def joint_limits(self, robot) -> dict:
        """Per-side ``lower``/``upper`` [rad] and ``velocity`` [rad/s] from the arm model."""
        return {side: robot.kinematics.limits(side) for side in self.sides}

    def pack_q(self, q: dict) -> np.ndarray:
        state = np.zeros(self._state_dim, dtype=np.float64)
        for side in self.sides:
            state[self.q_slices[side]] = np.asarray(q[side], dtype=np.float64).ravel()
        return state

    # -- live observation --------------------------------------------------------

    def observation(self, streams, *, task: str = "", max_age_s: float = 0.25) -> dict:
        """Newest joints and camera frames, in the form ``Robot`` observes."""
        q = {}
        for side in self.sides:
            value = streams.value(f"{side}/q", max_age_s=max_age_s)
            if value is None:
                raise StaleObservation(f"joint telemetry for {side} is missing or stale")
            q[side] = value
        observation = {"observation.state": self.pack_q(q), "task": task}
        for stream, frame in self.frames(streams, max_age_s=max_age_s).items():
            observation[f"observation.images.{camera_key(stream)}"] = frame
        return observation

    def frames(self, streams, *, max_age_s: float = 0.25) -> dict[str, np.ndarray]:
        """Newest RGB frame per camera stream.

        Views of one device (``cam/static/left`` and ``cam/static/right``) are
        captured together but published one after the other, so a read can land
        between the two. Those are returned from the newest capture both have.
        """
        groups: dict[str, list[str]] = {}
        for stream in self.cameras:
            groups.setdefault(stream.rpartition("/")[0], []).append(stream)
        now_ns = time.monotonic_ns()
        out: dict[str, np.ndarray] = {}
        for names in groups.values():
            samples = [streams.latest(name) for name in names]
            if any(sample.n == 0 for sample in samples):
                raise StaleObservation(f"no frame yet from {names}")
            stamps = [int(sample.t_ns[-1]) for sample in samples]
            indices = [-1] * len(names)
            if len(set(stamps)) > 1:
                samples = [streams.last(name, 4) for name in names]
                common = samples[0].t_ns
                for sample in samples[1:]:
                    common = np.intersect1d(common, sample.t_ns)
                if not common.size:
                    raise StaleObservation(f"no capture shared by {names} in recent frames")
                indices = [int(np.nonzero(sample.t_ns == common[-1])[0][-1]) for sample in samples]
            for name, sample, index in zip(names, samples, indices):
                if now_ns - int(sample.t_ns[index]) > max_age_s * 1e9:
                    raise StaleObservation(f"camera {name} is stale")
                out[name] = sample.data[index].reshape(streams.info(name).sample_shape).copy()
        return {name: out[name] for name in self.cameras}


def api_reference() -> str:
    """The source of everything a program can call, as the model's reference.

    Source rather than a summary: it cannot drift from what actually runs.
    """
    from dual_flexiv_control.policy import code
    from dual_flexiv_control.tools import kinematics, perception, planning

    sections = [
        ("robot — the object passed to run(robot)", inspect.getsource(code.Robot)),
        ("robot.kinematics", inspect.getsource(kinematics)),
        ("robot.planning", inspect.getsource(planning)),
        ("robot.tools.sam3, robot.tools.foundationstereo and robot.tools.foundationstereo_fast",
         inspect.getsource(perception)),
    ]
    return "\n\n".join(f"### {title}\n```python\n{source.rstrip()}\n```" for title, source in sections)
