"""The robot as a program sees it.

Which arms and cameras a session uses, the :class:`Robot` a program runs
against, how a live observation is read from the session's streams, and the API
text shown to the model. Shared by the skill server and ``dfc_agent``. It
imports only the code-policy library from ``dual_flexiv_control`` (program
loading, kinematics, planning, perception clients, stream readers), never the
control service.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from dfc_policy_client.camera import CameraPairUnavailable as CameraPairUnavailable
from dfc_policy_client.camera import StaleObservation, camera_frames


def camera_key(stream: str) -> str:
    """``cam/static/left`` -> ``static_left``: the name programs pass to ``robot.camera``."""
    name = stream[4:] if stream.startswith("cam/") else stream
    return name.replace("/", "_")


def _restrict_joint_limits(robot, streams):
    """Use the shared arm model only inside every published controller envelope."""
    names = getattr(streams, "names", ())
    names = names() if callable(names) else names
    for side in robot.sides:
        name = f"{side}/joint_limits"
        if name not in names:
            continue  # Offline robots and older sensor archives have only the URDF.
        bounds = np.asarray(streams.value(name))
        model = robot.kinematics.model
        if (bounds.shape != (2 * model.dof,) or bounds.dtype.kind not in "fiu"
                or not np.isfinite(bounds).all()):
            raise ValueError(f"invalid controller joint limits for {side}")
        # This model is private to this robot, shared by IK and the single-
        # and dual-arm planners. Never widen the URDF or clip a command.
        lower, upper = np.split(bounds, 2)
        model.lower = np.maximum(model.lower, lower)
        model.upper = np.minimum(model.upper, upper)
        if np.any(model.lower >= model.upper):
            raise ValueError(f"invalid or incompatible controller joint limits for {side}")


class Rig:
    def __init__(self, layout, *, cameras=(), rate_hz: float = 100.0, parameters=None,
                 tools=None, max_joint_vel: float = 1.0, kinematics_urdf: str = "",
                 home: dict | None = None, skills=None, workspace_file: str | None = None):
        from dual_flexiv_control.policy.code import SkillLibrary, load_skill_library
        from dual_flexiv_control.tools import ToolLibrary

        self.layout = layout
        self.sides: tuple[str, ...] = tuple(layout.sides)
        self.cameras: tuple[str, ...] = tuple(cameras)
        self.depth = ()
        self.rate_hz = float(rate_hz)
        self.parameters = dict(parameters or {})
        self.tools = tools if tools is not None else ToolLibrary()
        self.max_joint_vel = float(max_joint_vel)
        self.kinematics_urdf = kinematics_urdf
        # The rig calibration the control service's workspace gate is built from;
        # programs plan against the same collision scene (``robot.planning``).
        self.workspace_file = workspace_file
        # One library for the whole session, so a skill accepted meanwhile does not
        # change what later checks and runs mean. A path, a SkillLibrary, or None
        # for the cijntje-skills checkout (SKILLS_DIR).
        self.skills = skills if isinstance(skills, SkillLibrary) else load_skill_library(skills)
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
                    molmo_url: str = "", curobo_url: str = "", cutamp_url: str = "",
                    tool_timeout_s: float = 120.0, depth=(), **kwargs) -> "Rig":
        """Build from a ``conf/rig/<rig>.yaml`` name and the arms the program drives.

        ``task`` is the task the operator will start the eval with: when it moves
        the arms to a home pose first, programs are checked from that pose.
        ``cameras`` (image streams) and ``depth`` (``cam/<camera>/depth``
        streams) are what the program looks through; a view the rig does not
        publish, or depth it does not make, is refused here.
        """
        from dual_flexiv_control.layout import DFCStateActionLayout
        from dual_flexiv_control.session import compose_config
        from dual_flexiv_control.system import workspace_file
        from dual_flexiv_control.tools import build_tools

        cfg = compose_config([f"rig={rig}"] + ([f"task={task}"] if task else []))
        missing = [side for side in sides if side not in cfg.arms]
        if missing:
            raise ValueError(f"rig {rig!r} has no arm {missing}; it has {sorted(cfg.arms)}")
        check_views(cfg, kwargs.get("cameras", ()), depth, rig)
        layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], list(sides))
        tools = build_tools(SimpleNamespace(
            sam3_url=sam3_url, foundationstereo_url=stereo_url,
            molmo_url=molmo_url, curobo_url=curobo_url, cutamp_url=cutamp_url,
            foundationstereo_fast_url=stereo_fast_url, timeout_s=tool_timeout_s))
        if task and cfg.task.eval.move_to_home:
            configured = cfg.task.collection.start_qpos or {}
            kwargs.setdefault("home", {side: configured[side] for side in sides
                                        if configured.get(side) is not None})
        kwargs.setdefault("workspace_file", workspace_file(cfg))
        rig = cls(layout, tools=tools, **kwargs)
        rig.depth = tuple(depth)
        rig.serials = {s: cfg.arms[s].serial for s in rig.sides}
        rig.wrench_frames = {s: cfg.arms[s].wrench_frame for s in rig.sides}
        return rig

    # -- what a program runs against ---------------------------------------------

    def robot(self, home: dict | None = None, *, policy_streams=None, read_only=False,
              sensors=None, model_query=None, native_streams=None):
        """A fresh ``Robot`` for one execution of a program.

        ``policy_streams`` (a ``PolicyStreamReader``) is what ``robot.stream()``
        reads: the extra streams the eval's policy asked for.
        """
        from dual_flexiv_control.policy.code import ReadOnlyRobot, Robot

        if native_streams is not None:
            from .model_rpc import host_query
            from .shared import sensor_streams

            sensors = sensor_streams(native_streams, self.sides, self.cameras, self.depth)
            model_query = host_query(native_streams, self.sides)
        cls = ReadOnlyRobot if read_only else Robot
        robot = cls(
            self.layout, self.q_slices, home or {}, self.rate_hz, tools=self.tools, kinematics_urdf=self.kinematics_urdf,
        )
        robot.parameters = copy.deepcopy(self.parameters)
        robot.workspace_file = self.workspace_file
        robot._policy_streams = policy_streams
        robot._sensors = sensors
        robot._model_query = model_query
        _restrict_joint_limits(robot, native_streams if native_streams is not None else sensors)
        return robot

    def joint_limits(self, robot) -> dict:
        """Effective model and controller limits in rad and rad/s."""
        return {side: robot.kinematics.limits(side) for side in self.sides}

    def pack_q(self, q: dict) -> np.ndarray:
        state = np.zeros(self._state_dim, dtype=np.float64)
        for side in self.sides:
            state[self.q_slices[side]] = np.asarray(q[side], dtype=np.float64).ravel()
        return state

    # -- live observation --------------------------------------------------------

    def observation(self, streams, *, task: str = "", max_age_s: float = 0.25,
                    depth: bool = False, partial: bool = False) -> dict:
        """Newest joints, wrench and camera frames, in the form ``Robot`` observes.

        With ``depth``, ``robot.scene_depth()`` reads the rig's own stereo depth
        from ``streams``, handed over only when its frame shows the arms where
        they stand now.
        """
        # Camera copies can be preempted. Sample joints after them, and never
        # allow a recoverable pair error to hide simultaneous telemetry loss.
        camera_error = None
        try:
            frames = self.frames(streams, max_age_s=max_age_s)
        except (StaleObservation, KeyError) as exc:
            camera_error = exc
            frames = {}
        q = {}
        for side in self.sides:
            value = streams.value(f"{side}/q", max_age_s=max_age_s)
            if value is None:
                if not partial:
                    raise StaleObservation(f"joint telemetry for {side} is missing or stale")
                # Inspection can still diagnose other sensors. q() rejects this arm.
                value = np.full(self.layout.action_dof(side), np.nan)
            q[side] = value
        if camera_error is not None and not partial:
            raise camera_error
        observation = {"observation.state": self.pack_q(q), "task": task}
        for side in self.sides:
            # The arm's own external-force estimate. Left out when it is not published
            # or stale: a program that asks for it then stops with an error.
            try:
                wrench = streams.value(f"{side}/wrench_world", max_age_s=max_age_s)
            except KeyError:
                wrench = None
            if wrench is not None:
                observation[f"observation.wrench.{side}"] = np.asarray(wrench, dtype=np.float64)
            # The measured finger opening [m] (``robot.gripper_width``): programs compare
            # it open and closed to see that the fingers closed. Left out when not published.
            try:
                gripper = streams.value(f"{side}/gripper", max_age_s=0.5)
            except KeyError:
                gripper = None
            if gripper is not None:
                gripper = np.ravel(gripper)
                observation[f"observation.gripper.{side}"] = float(gripper[0])
                if gripper.size > 1:  # [width_m, force_N, is_moving]: robot.grip_force
                    observation[f"observation.gripper_force.{side}"] = float(gripper[1])
        for stream, frame in frames.items():
            observation[f"observation.images.{camera_key(stream)}"] = frame
        if depth:
            from dual_flexiv_control.scene_depth import resting_depth_shot

            sides = list(self.sides)
            observation["scene_depth"] = lambda: resting_depth_shot(streams, sides)
        return observation

    def frames(self, streams, *, max_age_s: float = 0.25) -> dict[str, np.ndarray]:
        """Newest RGB frame per camera stream.

        Views of one device (``cam/static/left`` and ``cam/static/right``) are
        captured together but published one after the other, so a read can land
        between the two. Those are returned from the newest capture both have.
        """
        return camera_frames(streams, self.cameras, max_age_s)


def check_views(cfg, cameras, depth, rig: str = "") -> None:
    """Raise ``ValueError`` for an image view the rig does not publish or depth it
    does not make (``cameras``/``depth`` are ``cam/<camera>/<view>`` streams)."""
    for stream in cameras:
        _, camera, view = (stream.split("/", 2) + ["", ""])[:3]
        cam = cfg.cameras.get(camera)
        if cam is None or view not in cam.views:
            raise ValueError(f"rig {rig!r} publishes no {camera}/{view} view "
                             f"(cameras: { {name: list(c.views) for name, c in cfg.cameras.items()} })")
    for stream in depth:
        camera = stream.split("/")[1] if stream.count("/") >= 2 else stream
        if camera not in (cfg.depth or {}):
            raise ValueError(f"rig {rig!r} makes no depth for camera {camera!r} "
                             f"(depth: {sorted(cfg.depth or {})})")


def api_reference(skills=None) -> str:
    """The source of everything a program can call, as the model's reference.

    Source rather than a summary: it cannot drift from what actually runs.
    """
    from dual_flexiv_control.policy import code, flexiv_model, rdk_docs
    from dual_flexiv_control.tools import curve, geometry, gpu_planning, kinematics, molmo, perception, planning

    sections = [
        ("robot — the object passed to run(robot)",
         inspect.getsource(code.ReadOnlyRobot) + "\n" + inspect.getsource(code.Robot)),
        ("robot.model", inspect.getsource(flexiv_model.FlexivModel)),
        ("robot.curve", inspect.getsource(curve)),
        ("robot.geometry", inspect.getsource(geometry)),
        ("robot.tools.curobo and robot.tools.cutamp", inspect.getsource(gpu_planning)),
        ("robot.tools.molmo", inspect.getsource(molmo.Molmo)),
        ("robot.kinematics", inspect.getsource(kinematics)),
        ("robot.planning", inspect.getsource(planning)),
        ("robot.tools.sam3, robot.tools.foundationstereo and robot.tools.foundationstereo_fast",
         inspect.getsource(perception)),
    ]
    if skills is None:
        from dual_flexiv_control.policy.code import load_skill_library

        skills = load_skill_library()
    for path, source in sorted(skills.files().items()):
        sections.append((f"skills — skill library file {Path(path).name}", source))
    api = "\n\n".join(f"### {title}\n```python\n{source.rstrip()}\n```" for title, source in sections)
    return api + "\n\n" + rdk_docs.appendix()
