"""Perceive, plan and pick one orange sponge with a single driven arm.

Loaded through compile_program, which provides np/cv2/math. Requires explicit
calibration parameters and chunk_steps=1. Collision handling is external.
No hardware APIs are called.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"pick_orange_sponge": {
    "summary": "Pick one orange sponge and lift it",
    "task": "pick_orange_sponge",
    "policy": "stream",
    "success_status": ["lift_verified"],
}}



def _matrix(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError(name + " must be a calibrated finite 4x4 transform")
    rotation = result[:3, :3]
    if (not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6, rtol=0)):
        raise ValueError(name + " is not a rigid transform")
    return result


def _parameters(robot):
    p = dict(robot.parameters)
    required = ("side", "left_camera", "right_camera", "image_size", "K", "baseline_m",
                "T_base_camera", "T_flange_tcp", "table",
                "gripper_max_open_m")
    missing = [key for key in required if key not in p or p[key] is None]
    if missing:
        raise ValueError("sponge policy requires calibrated parameters: " + ", ".join(missing))
    if robot.sides != (p["side"],):
        raise ValueError("sponge policy requires exactly one driven arm matching parameters.side")
    if robot.chunk_steps != 1:
        raise ValueError("sponge policy requires chunk_steps=1 for fresh tracking feedback")
    for name in ("T_base_camera", "T_flange_tcp"):
        p[name] = _matrix(p[name], name)
    p["K"] = np.asarray(p["K"], dtype=float)
    if (p["K"].shape != (3, 3) or not np.isfinite(p["K"]).all()
            or not np.allclose(p["K"][2], [0, 0, 1]) or p["K"][0, 0] <= 0 or p["K"][1, 1] <= 0
            or abs(np.linalg.det(p["K"])) < 1e-8):
        raise ValueError("K must contain calibrated rectified intrinsics")
    for name in ("baseline_m", "gripper_max_open_m"):
        p[name] = float(p[name])
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(name + " must be positive")
    p["table"] = dict(p["table"])
    p["table"]["pose"] = _matrix(p["table"]["pose"], "table pose")
    size = np.asarray(p["table"]["size"], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("table size must be a positive 3-vector")
    defaults = {"approach_m": 0.10, "lift_m": 0.12, "grasp_inset_m": 0.01,
                "table_clearance_m": 0.015,
                "max_velocity": 0.4, "max_acceleration": 0.8, "cartesian_timeout_s": 30.0,
                "compression_m": 0.008}
    for name, default in defaults.items():
        p[name] = float(p.get(name, default))
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(name + " must be finite and positive")
    # Stage limits cannot exceed the configured overall motion limits.
    for stage, velocity, acceleration in (("descent", 0.2, 0.4), ("lift", 0.3, 0.6)):
        for suffix, default in (("max_velocity", velocity), ("max_acceleration", acceleration)):
            name = stage + "_" + suffix
            value = float(p.get(name, min(default, p[suffix])))
            if not np.isfinite(value) or value <= 0 or value > p[suffix]:
                raise ValueError(name + " must be positive and within the overall motion limit")
            p[name] = value
    return p


def _view(robot, p):
    """Left image, right image and, when the rig's depth stream has a frame of
    the scene as it stands, that frame (its left image is the one returned).
    Without one, the current pair; the caller then makes its own stereo call."""
    width, height = p["image_size"]
    shot = robot.scene_depth() if p.get("use_depth_stream", True) else None
    if shot is not None and shot.left.shape == (height, width, 3) and shot.depth_m.shape == (height, width):
        return shot.left, None, shot
    left, right = robot.camera(p["left_camera"]), robot.camera(p["right_camera"])
    if left.shape != (height, width, 3) or right.shape != left.shape:
        raise ValueError("camera resolution does not match calibration")
    return left, right, None


def _locate(robot, p, lifted=False):
    left, right, shot = _view(robot, p)
    width, height = p["image_size"]
    hsv = cv2.cvtColor(left, cv2.COLOR_RGB2HSV)
    # The same orange foam looks yellow on its brightly lit top face.
    orange = cv2.inRange(hsv, np.array([3, 80, 50], np.uint8), np.array([35, 255, 255], np.uint8)) > 0
    candidates = []
    for prompt in ("orange sponge", "orange foam block"):
        segmentation = robot.tools.sam3(left, prompt=prompt, threshold=0.6)
        for mask in segmentation.masks:
            if int(np.sum(mask)) >= 64 and float(np.mean(orange[mask])) >= 0.5:
                candidates.append(mask)
        if candidates:
            break
    if len(candidates) != 1:
        raise ValueError("expected exactly one confidently segmented orange sponge")
    rows, cols = np.nonzero(candidates[0])
    if min(rows) < 2 or max(rows) >= height - 2 or min(cols) < 2 or max(cols) >= width - 2:
        raise ValueError("orange sponge is clipped by the camera image; its full grasp geometry is unavailable")
    mask = cv2.erode(candidates[0].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    depth = shot or robot.tools.foundationstereo_fast(left, right, focal_length_px=float(p["K"][0, 0]), baseline_m=p["baseline_m"])
    valid = mask & depth.valid & np.isfinite(depth.depth_m) & (depth.depth_m > 0)
    if np.sum(valid) < 32 or np.sum(valid) < 0.5 * np.sum(mask):
        raise ValueError("insufficient valid stereo depth on the sponge")
    yy, xx = np.nonzero(valid)
    if len(xx) < 32:
        raise ValueError("sponge depth is inconsistent")
    rays = np.linalg.inv(p["K"]) @ np.stack([xx, yy, np.ones(len(xx))])
    camera_points = rays * depth.depth_m[valid]
    points = (p["T_base_camera"][:3, :3] @ camera_points).T + p["T_base_camera"][:3, 3]
    table = p["table"]["pose"]
    normal = table[:3, 2]
    table_top = table[:3, 3] + normal * p["table"]["size"][2] / 2
    # A camera-Z slice biases the grasp toward the near end of a long sponge.
    # Isolate its top in table coordinates instead, preserving placement/yaw.
    heights = (points - table_top) @ normal
    top_height = float(np.quantile(heights, 0.85))
    points = points[np.abs(heights - top_height) < 0.008]
    if len(points) < 32:
        raise ValueError("insufficient consistent sponge top surface")
    surface = np.median(points, axis=0)
    height_above_table = float(np.dot(surface - table_top, normal))
    if not lifted and not 0.02 <= height_above_table <= 0.15:
        raise ValueError("sponge surface height is inconsistent with the calibrated table")
    # Choose the short axis of the top surface for finger closing. TCP +X must
    # be calibrated to the finger-closing direction; +Z is the approach axis.
    planar = (points - surface) @ table[:3, :2]
    _, axes = np.linalg.eigh(np.cov(planar.T))
    close_axis = table[:3, :2] @ axes[:, 0]
    if np.dot(close_axis, table[:3, 0]) < 0:
        close_axis = -close_axis
    widths = (points - surface) @ close_axis
    grasp_width = float(np.quantile(widths, 0.95) - np.quantile(widths, 0.05))
    if grasp_width < 0.01 or grasp_width + 0.01 > p["gripper_max_open_m"]:
        raise ValueError("sponge width does not fit the calibrated gripper opening")
    grasp = np.eye(4)
    grasp[:3, 0] = close_axis
    grasp[:3, 2] = -normal
    grasp[:3, 1] = np.cross(grasp[:3, 2], grasp[:3, 0])
    inset = min(p["grasp_inset_m"], height_above_table - p["table_clearance_m"])
    if inset < 0:
        raise ValueError("insufficient table clearance for grasp")
    grasp[:3, 3] = surface - normal * inset
    closing_width = max(0.0, grasp_width - p["compression_m"])
    grip = float(np.clip(1.0 - closing_width / p["gripper_max_open_m"], 0.0, 1.0))
    return {"pose": grasp, "surface": surface, "height": height_above_table,
            "width": grasp_width, "grip": grip, "mask": candidates[0], "depth": depth}


def _stage_motion(motion, p, stage):
    return {**motion, "max_velocity": p[stage + "_max_velocity"],
            "max_acceleration": p[stage + "_max_acceleration"],
            "timeout_s": p["cartesian_timeout_s"]}


def _plan_pick(robot, p, target, motion):
    # A parallel-jaw grasp has two equivalent 180-degree orientations. Choose
    # a reachable one with the smallest joint change, then plan the bounded joint trajectory.
    side, normal = p["side"], p["table"]["pose"][:3, 2]
    candidates, errors = [], []
    for flip in (False, True):
        grasp = target["pose"].copy()
        if flip:
            grasp[:3, :2] *= -1
        approach, lift = grasp.copy(), grasp.copy()
        approach[:3, 3] += normal * p["approach_m"]
        lift[:3, 3] += normal * p["lift_m"]
        try:
            q = robot.kinematics.ik(side, approach, tool=p["T_flange_tcp"],
                                    max_joint_delta=None, max_evaluations=1000).q
            candidates.append((float(np.max(np.abs(q - robot.q(side)))), q, grasp, lift))
        except Exception as exc:
            errors.append(str(exc))
    for _, q, grasp, lift in sorted(candidates, key=lambda item: item[0]):
        try:
            approach_plan = robot.planning.joint_path(side, q, **motion)
            descent_plan = robot.planning.cartesian_path(side, grasp, start=q, tool=p["T_flange_tcp"], **_stage_motion(motion, p, "descent"))
            lift_plan = robot.planning.cartesian_path(side, lift, start=descent_plan.waypoints[-1], tool=p["T_flange_tcp"], **_stage_motion(motion, p, "lift"))
            return grasp, approach_plan, descent_plan, lift_plan
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError("no reachable sponge grasp: " + "; ".join(errors))


def _hold(robot, side, q, grip, seconds):
    for _ in range(robot.steps(seconds)):
        yield robot.action({side: q}, gripper=grip)


def _follow(robot, p, plan, grip):
    side = p["side"]
    for q in plan.sample(robot.dt):
        yield robot.action({side: q}, gripper=grip)


def run(robot):
    p = _parameters(robot)
    side = p["side"]
    robot.results["sponge_pick"] = {"status": "perceiving"}
    target = _locate(robot, p)
    # Collision handling is external. Keep bounded IK and timed trajectories,
    # without reconstructing scene obstacles or checking robot self-collisions.
    motion = {"obstacles": [], "check_collisions": False,
              "max_velocity": p["max_velocity"], "max_acceleration": p["max_acceleration"]}
    grasp, approach_plan, descent_plan, lift_plan = _plan_pick(robot, p, target, motion)
    normal = p["table"]["pose"][:3, 2]
    robot.results["sponge_pick"] = {"status": "approaching", "surface_base": target["surface"].tolist(),
                                    "width_m": target["width"], "gripper_command": target["grip"]}
    yield from _hold(robot, side, approach_plan.waypoints[0], 0.0, 1.0)
    yield from _follow(robot, p, approach_plan, 0.0)
    observed = _locate(robot, p)
    grasp_height = observed["height"]
    # Update localization using the fresh observation. Keep the
    # selected symmetric orientation and recheck descent/lift before closing.
    fresh_grasp = observed["pose"].copy()
    if np.dot(fresh_grasp[:3, 0], grasp[:3, 0]) < 0:
        fresh_grasp[:3, :2] *= -1
    lift = fresh_grasp.copy()
    lift[:3, 3] += normal * p["lift_m"]
    descent_plan = robot.planning.cartesian_path(side, fresh_grasp, start=robot.q(side), tool=p["T_flange_tcp"], **_stage_motion(motion, p, "descent"))
    lift_plan = robot.planning.cartesian_path(side, lift, start=descent_plan.waypoints[-1], tool=p["T_flange_tcp"], **_stage_motion(motion, p, "lift"))
    grip = observed["grip"]
    robot.results["sponge_pick"]["status"] = "descending"
    yield from _follow(robot, p, descent_plan, 0.0)
    q_grasp = descent_plan.waypoints[-1]
    robot.results["sponge_pick"]["status"] = "closing"
    for i in range(robot.steps(1.0)):
        yield robot.action({side: q_grasp}, gripper=grip * (i + 1) / robot.steps(1.0))
    yield from _hold(robot, side, q_grasp, grip, 0.5)
    robot.results["sponge_pick"]["status"] = "lifting"
    yield from _follow(robot, p, lift_plan, grip)
    yield from _hold(robot, side, lift_plan.waypoints[-1], grip, 0.5)
    observed = _locate(robot, p, lifted=True)
    if observed["height"] - grasp_height < 0.5 * p["lift_m"]:
        robot.results["sponge_pick"]["status"] = "lift_unverified"
        raise ValueError("vision did not verify that the sponge lifted off the table")
    robot.results["sponge_pick"]["status"] = "lift_verified"
    robot.results["sponge_pick"]["lift_observed_m"] = observed["height"] - grasp_height
    # Returning makes CodePolicy hold the last command, including closed gripper.
