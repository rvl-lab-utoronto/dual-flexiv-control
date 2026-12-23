"""Host-only GPU proposal engines for the pinned cuRobo 0.7.8 and NVlabs cuTAMP."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .gpu_planning import _finite, _pose, check_boxes
from .transport import ToolError


def _cuboids(rows, prefix, maximum=64):
    from curobo.geom.types import Cuboid

    return [Cuboid(name=f"{prefix}{i}", pose=row[:7].tolist(), dims=row[7:].tolist())
            for i, row in enumerate(check_boxes(rows, maximum))]


def _placed(rows, world, shrink=(0., 0., 0.)):
    """Box rows given in the arm's base frame, in the model's world frame, each face moved in by
    ``shrink`` (one distance for each of the box's own axes)."""
    from scipy.spatial.transform import Rotation

    rows = np.array(rows, dtype=float)
    if len(rows):
        turn = Rotation.from_matrix(world[:3, :3])
        rows[:, :3] = rows[:, :3] @ world[:3, :3].T + world[:3, 3]
        rows[:, 3:7] = np.roll((turn * Rotation.from_quat(np.roll(rows[:, 3:7], -1, axis=1))).as_quat(), 1, axis=1)
        rows[:, 7:] -= 2 * np.asarray(shrink, dtype=float)
        if np.any(rows[:, 7:] <= 0):
            raise ToolError(f"a box thinner than {2e3 * max(shrink):.0f} mm cannot be planned with")
    return rows


def _square(rows):
    """Surface rows (already in the level frame) with any quarter turn about the vertical taken out
    of the pose and put into the sizes: cuTAMP reads a surface's extent off two opposite corners,
    which is only right for a surface that is not turned. Another turn is refused."""
    from scipy.spatial.transform import Rotation

    rows = np.array(rows, dtype=float)
    for row in rows:
        turn = Rotation.from_quat(np.roll(row[3:7], -1))
        matrix = turn.as_matrix()
        yaw = np.arctan2(matrix[1, 0], matrix[0, 0])
        quarter = int(np.rint(yaw / (np.pi / 2)))
        if abs(yaw - quarter * np.pi / 2) > np.radians(2.):
            raise ToolError("cuTAMP places only onto surfaces square to the mount frame's x and y "
                            f"(this one is turned {np.degrees(yaw):.0f} degrees)")
        row[3:7] = np.roll((turn * Rotation.from_euler("z", -quarter * np.pi / 2)).as_quat(), 1)
        if quarter % 2:
            row[7], row[8] = row[8], row[7]
    return rows


def _numpy(tensor):
    return tensor.detach().cpu().numpy().copy()


def _bounded(n, maximum):
    if type(n) is not int or not 1 <= n <= maximum:
        raise ToolError(f"expected an integer in 1..{maximum}")
    return n


class CuRoboBackend:
    def __init__(self, model):
        from curobo.geom.sdf.world import CollisionCheckerType
        from curobo.geom.types import WorldConfig
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        spec = json.loads(Path(model).read_text())
        if "world_from_base" in spec:
            raise ToolError("this model is rooted in the mount frame, for cuTAMP: cuRobo takes the base-frame one")
        self.side = spec["side"]
        config = MotionGenConfig.load_from_robot_config(
            {"robot_cfg": spec["robot_cfg"]}, WorldConfig(cuboid=[]),
            collision_checker_type=CollisionCheckerType.PRIMITIVE,
            collision_cache={"obb": 64}, use_cuda_graph=False)
        self.mg = MotionGen(config)
        self.device = self.mg.tensor_args.to_device
        q = JointState.from_position(self.device([spec["test_q"]]))
        fk = self.mg.compute_kinematics(q).ee_pose.get_matrix()
        if not np.allclose(_numpy(fk)[0], spec["test_fk"], atol=1e-5):
            raise ToolError("cuRobo does not match DFC flange kinematics")

    def __call__(self, arrays, params):
        from curobo.geom.types import WorldConfig

        if params["side"] != self.side:
            raise ToolError(f"this model is configured for {self.side}")
        obstacles = _cuboids(arrays["obstacles"], "obstacle")
        self.mg.clear_world_cache()
        if obstacles:
            self.mg.update_world(WorldConfig(cuboid=obstacles))
        else:
            self.mg.graph_planner.reset_buffer()
        if params["op"] not in ("held", "check_held"):
            return self._solve(arrays, params)
        spheres = arrays["spheres"]
        count = _bounded(len(spheres), 64)
        spheres = _finite(spheres, (count, 4))
        if np.any(spheres[:, 3] <= 0):
            raise ToolError("positive sphere radii required")
        full = np.zeros((64, 4))
        full[:, 3] = -1
        full[:count] = spheres
        try:
            self.mg.attach_spheres_to_robot(sphere_tensor=self.device(full))
            return self._solve(arrays, params)
        finally:
            self.mg.detach_spheres_from_robot()

    def _solve(self, arrays, params):
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        op = params["op"]
        if op in ("check", "check_held"):
            q = _finite(arrays["q"], (_bounded(len(arrays["q"]), 4096), 7))
            states = JointState.from_position(self.device(q))
            return {"valid": _numpy(self.mg.check_constraints(states).feasible).reshape(-1)}
        start = _finite(arrays["start"], (7,))
        goals = arrays["goals"]
        n = _bounded(len(goals), 64 if op == "ik" else 16)
        for target in goals:
            _pose(target)
        state = JointState.from_position(self.device(start[None]))
        if op == "ik":
            return self._ik(state, goals)
        if op == "linear":
            return self._linear(state, goals[0], params.get("axis"))
        plan = MotionGenPlanConfig(max_attempts=4, timeout=8., enable_finetune_trajopt=False)
        target = Pose.from_matrix(self.device(goals))
        if op in ("goalset", "grasp"):
            target = Pose(position=target.position[None], quaternion=target.quaternion[None])
        if op == "grasp":
            approach, retract = params["approach"], params["retract"]
            if not (0 < approach <= .5 and 0 < retract <= .5):
                raise ToolError("invalid grasp offsets")
            result = self.mg.plan_grasp(
                state, target, plan, grasp_approach_offset=Pose.from_list([0, 0, -approach, 1, 0, 0, 0]),
                retract_offset=Pose.from_list([0, 0, -retract, 1, 0, 0, 0]))
            if not result.success:
                raise ToolError(f"grasp failed: {result.status}")
            return dict(q=_numpy(result.grasp_interpolated_trajectory.position),
                        dt=float(result.grasp_interpolation_dt), goal_index=int(result.goalset_index),
                        retract_q=_numpy(result.retract_interpolated_trajectory.position),
                        retract_dt=float(result.retract_interpolation_dt))
        if op == "goalset":
            result = self.mg.plan_goalset(state, target, plan)
        elif op in ("pose", "held") and n == 1:
            result = self.mg.plan_single(state, target, plan)
        else:
            raise ToolError("unsupported planning operation")
        if not result.success.item():
            raise ToolError(f"motion planning failed: {result.status}")
        return dict(q=_numpy(result.get_interpolated_plan().position), dt=float(result.interpolation_dt),
                    goal_index=int(result.goalset_index) if op == "goalset" else 0)

    def _ik(self, state, goals):
        from curobo.types.math import Pose

        seeds = state.position.repeat(len(goals), 1)
        result = self.mg.ik_solver.solve_batch(Pose.from_matrix(self.device(goals)),
                                               retract_config=seeds, seed_config=seeds[:, None],
                                               num_seeds=12)
        return dict(q=_numpy(result.solution).reshape(-1, 7), feasible=_numpy(result.success).reshape(-1))

    def _linear(self, state, target, axis):
        from curobo.types.robot import JointState

        start = _numpy(self.mg.compute_kinematics(state).ee_pose.get_matrix())[0]
        delta = target[:3, 3] - start[:3, 3]
        if not np.allclose(start[:3, :3], target[:3, :3], atol=1e-4):
            raise ToolError("linear translation requires constant orientation")
        if axis is not None:
            v = _finite(axis, (3,))
            if v @ delta <= 0 or np.linalg.norm(np.cross(v, delta)) > 1e-5 * np.linalg.norm(v):
                raise ToolError("target is off the directed axis")
        steps = _bounded(max(1, int(np.ceil(np.linalg.norm(delta) / .005))), 128)
        poses = np.linspace(start, target, steps + 1)[1:]
        out = self._ik(state, poses)
        q = np.vstack((_numpy(state.position), out["q"]))
        if not out["feasible"].all() or np.max(abs(np.diff(q, axis=0))) > .15:
            raise ToolError("no continuous IK branch for linear motion")
        states = JointState.from_position(self.device(q))
        if not self.mg.check_constraints(states).feasible.all():
            raise ToolError("linear path has infeasible samples")
        return {"q": q}  # untimed waypoints, DFC does timing


class CuTAMPBackend:
    #: cuTAMP covers each movable box with balls of this radius centred on its faces, so a box as it is
    #: would reach that far past its own faces and count as colliding with whatever it rests on or
    #: touches. Each movable box is handed over smaller by the radius and a little more, which makes
    #: the balls' outside the box's own faces: blocks that lie on a table and against each other plan.
    #: A surface is handed over smaller by the same in its own x and y, so that "the smaller box is
    #: on the smaller surface" says what the request means: the box as given lies within the surface
    #: as given. A surface no larger than the box it is for fixes where and how turned the box ends.
    BALL = 0.005
    REST = 0.0015

    def __init__(self, model):
        from cutamp.robots import robot_to_fns
        from cutamp import tamp_world

        # One model per arm, their paths joined by commas: a request names its arm.
        specs = [json.loads(Path(path).read_text()) for path in str(model).split(",")]
        self.specs = {spec["side"]: spec for spec in specs}
        if len(self.specs) != len(specs):
            raise ToolError("two cuTAMP models for one arm")
        if any("world_from_base" not in spec for spec in specs):
            # cuTAMP takes "up" to be its world's z axis: grasps come straight down it and things are
            # set down level to it. An arm whose base is tilted needs a model rooted in a level frame.
            raise ToolError("cuTAMP needs a model rooted in a level frame: scripts/build_rizon_curobo.py --level")
        self.spec = specs[0]   # the arm of the request being answered: the server answers one at a time
        if not hasattr(tamp_world, "rizon_config"):
            raise ToolError("prepare the pinned cuTAMP checkout with scripts/enable_cutamp_rizon.py")
        robot_to_fns["rizon"] = {"container": self._container}
        tamp_world.rizon_config = lambda: {"robot_cfg": deepcopy(self.spec["robot_cfg"])}

    def _container(self, tensor_args):
        from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
        from curobo.types.robot import RobotConfig
        from cutamp.robots import RobotContainer

        cfg = deepcopy(self.spec["robot_cfg"])
        balls = cfg["kinematics"]["collision_spheres"]["flange"]
        kin = CudaRobotModel(RobotConfig.from_dict(cfg).kinematics)
        tool = np.diag([1., -1., -1., 1.])
        tool[2, 3] = self.spec["tcp_z"]
        gripper = np.array([[*s["center"], s["radius"]] for s in balls])
        gripper[:, :3] = gripper[:, :3] @ tool[:3, :3].T + tool[:3, 3]
        return RobotContainer("rizon", kin, kin.kinematics_config.joint_limits.position,
                              tensor_args.to_device(gripper), tensor_args.to_device(tool))

    def __call__(self, arrays, params):
        from cutamp.algorithm import run_cutamp
        from cutamp.config import TAMPConfiguration
        from cutamp.constraint_checker import ConstraintChecker
        from cutamp.cost_reduction import CostReducer
        from cutamp.envs import TAMPEnvironment
        from cutamp.scripts.utils import default_constraint_to_mult, default_constraint_to_tol
        from cutamp.tamp_domain import HandEmpty, On

        if params["side"] not in self.specs or type(params["motion"]) is not bool:
            raise ToolError(f"no model for that arm (there is one for {sorted(self.specs)}) or invalid motion flag")
        self.spec = self.specs[params["side"]]
        world = np.array(self.spec["world_from_base"], dtype=float)
        start = _finite(arrays["start"], (7,))
        less = self.BALL + self.REST
        objects = _cuboids(_placed(check_boxes(arrays["objects"], 6), world, (less, less, less)), "block", 6)
        surfaces = _cuboids(_square(_placed(check_boxes(arrays["surfaces"], 6), world, (less, less, 0.))), "surface", 6)
        static = surfaces + _cuboids(_placed(check_boxes(arrays["obstacles"], 32), world), "obstacle", 32)
        goals = arrays["goals"]
        if (goals.ndim != 2 or goals.shape[1] != 2 or not 1 <= len(goals) <= len(objects)
                or goals.dtype.kind not in "iu" or len(set(goals[:, 0])) != len(goals)
                or np.any(goals < 0) or np.any(goals >= [len(objects), len(surfaces)])):
            raise ToolError("invalid cuTAMP goal indices")
        atoms = {On.ground(objects[i].name, surfaces[j].name) for i, j in goals}
        atoms.add(HandEmpty.ground())
        env = TAMPEnvironment("dfc", objects, static, {"Movable": objects, "Surface": surfaces},
                              frozenset(atoms))
        cfg = TAMPConfiguration(robot="rizon", coll_sphere_radius=self.BALL,
                                num_particles=_bounded(params["particles"], 512),
                                num_opt_steps=_bounded(params["steps"], 1000), num_initial_plans=3,
                                enable_visualizer=False, enable_experiment_logging=False,
                                warmup_ik=False, warmup_motion_gen=False, curobo_plan=params["motion"],
                                max_loop_dur=45., time_dilation_factor=.5)
        from cutamp.task_planning.constraints import StablePlacement

        tolerances = deepcopy(default_constraint_to_tol)
        weights = deepcopy(default_constraint_to_mult)
        placement = tolerances[StablePlacement.type]
        for surface in surfaces:
            for suffix in ("_in_xy", "_support"):
                placement[surface.name + suffix] = placement["goal" + suffix]
            weights[StablePlacement.type][surface.name + "_support"] = weights[StablePlacement.type]["goal_support"]
        try:
            plan, count = run_cutamp(env, cfg, CostReducer(weights), ConstraintChecker(tolerances),
                                     q_init=start.tolist())
        except RuntimeError as exc:
            if "Failed to plan" not in str(exc):
                raise
            # Placements and grasps were found but no motion joins them (fingers with no room beside
            # a neighbour, say): that is "no plan", an answer, not a fault of the request.
            return {"satisfying": 0, "reason": np.array(str(exc)[:200])}
        except ValueError as exc:
            if "Initial state in collision" not in str(exc):
                raise
            raise ToolError(f"cuTAMP: {str(exc)[:160]}: a movable box overlaps another box as given") from None
        result = {"satisfying": int(count)}
        if params["motion"] and count:
            parts, dt, ends, events = [], [], [0], []
            for step in plan:
                if step["type"] == "trajectory":
                    parts.append(_numpy(step["plan"].position))
                    ends.append(ends[-1] + len(parts[-1]))
                    dt.append(float(step["dt"]))
                elif step["type"] == "gripper":
                    events.append([ends[-1], int(step["action"] == "close")])
                else:
                    raise ToolError("unknown cuTAMP step")
            result.update(q=np.concatenate(parts), dt=dt, ends=ends[1:], events=events)
        return result
