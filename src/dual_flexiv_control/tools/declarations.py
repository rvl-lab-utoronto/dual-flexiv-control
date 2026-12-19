"""Data ports and semantic parameters for the DFC SDK."""

import ast

SCHEMA = "dfc.morsl.v1"


def port(kind, unit=None, frame=None, **extra):
    return {"type": kind, **({"unit": unit} if unit else {}), **({"frame": frame} if frame else {}), **extra}


def contract():
    return dict(schema=SCHEMA, inputs={}, outputs={}, parameters={}, preconditions=[])


def describe_arguments(decl, function, *, forwarded=False):
    args = function.args
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for arg, default in zip([*positional, *args.kwonlyargs], [*defaults, *args.kw_defaults]):
        name = arg.arg
        if forwarded and (arg in positional or name in decl["inputs"] or name in decl["parameters"]
                          or name in ("other_arms", "tool_boxes", "scene")):
            continue
        kind = ast.unparse(arg.annotation).strip("'") if arg.annotation else "unknown"
        spec = port(kind)
        if default is not None:
            spec["optional"] = True
            if isinstance(default, ast.Constant) and type(default.value) in (str, int, float, bool, type(None)):
                spec["default"] = default.value
                if default.value is not None and kind == "unknown":
                    spec["type"] = type(default.value).__name__
            elif isinstance(default, ast.Tuple) and not default.elts:
                spec["default"] = []
        data = name in _DATA or (default is None and name not in _SEMANTIC)
        decl["inputs" if data else "parameters"][name] = spec


def _signature(text):
    return ast.parse("def api" + text + ": pass").body[0]


# Names shared by the geometry, perception and planning wrappers.
_DATA = {
    "image": port("RGBImage", description="uint8 H×W×3"), "frames": port("RGBImageSequence"),
    "mask": port("Mask", description="One boolean H×W mask"), "depth": port("DepthImage", "m"),
    "intrinsics": port("CameraIntrinsics"), "camera_pose": port("Pose", frame="camera_to_world"),
    "points": port("PointCloud", "m"), "obb": port("OBB"), "container_obb": port("OBB"),
    "grasp_poses": port("PoseList"), "obstacles": port("Boxes"), "attachment": port("Attachment"),
    "tracker_id": port("TrackerId"), "prior": port("Centerline"), "waypoints": port("JointPath", "rad"),
    "q": port("JointVector", "rad"), "seed": port("JointVector", "rad"), "start": port("JointVector", "rad"),
    "target": port("Pose", frame="base"), "targets": port("PoseList", frame="base"),
    "pixel_x": port("float", "px"), "pixel_y": port("float", "px"),
    "box": port("PixelBox", "px"), "point": port("PixelPoint", "px"),
    "transform_matrix": port("Transform"), "tool": port("Transform", frame="flange_to_tcp"),
    "tcp": port("Pose", frame="base"), "tcp_pose": port("Pose"), "flange_pose": port("Pose"),
    "axis": port("Direction"), "cameras": port("CameraObservations"),
    "axis_hint": port("Direction"), "normal_hint": port("Direction"), "approach_hint": port("Direction"),
    "gripper_position": port("Point3", "m"), "robot_spheres": port("Spheres"),
    "held_feature_in_tcp": port("Pose", frame="tcp"), "fixture_pose": port("Pose"),
    "fixture_axis": port("Direction"), "reference_tcp_pose": port("Pose"),
    "attached_object": port("Attachment"), "quat": port("Quaternion"),
    "point_a": port("Point3", "m"), "point_b": port("Point3", "m"),
    "box_a": port("PixelBox", "px"), "box_b": port("PixelBox", "px"),
    "a": port("PoseOrPoint"), "b": port("PoseOrPoint"), "goal": port("JointVector", "rad"),
    "seeds": port("JointSeeds", "rad"), "prefix": port("JointPath", "rad"),
}
_SEMANTIC = {"side", "prompt", "query", "relation", "width_m", "goals"}
_PARAMETERS = {
    "side": port("str", description="Configured arm side"), "prompt": port("str"), "query": port("str"),
    "threshold": port("float", description="Minimum segmentation confidence"),
    "focal_length_px": port("float", "px"), "baseline_m": port("float", "m"),
    "relation": port("str"), "width_m": port("float", "m"),
    "max_joint_delta": port("float", "rad"), "max_cost": port("float"),
    "min_singular_value": port("float"), "posture_cost": port("float"),
}
_RESULTS = {
    "compute_obb": "OBB", "filter_and_compute_obb": "OBB", "fit_linear_feature": "LinearFeature",
    "fit_planar_feature": "PlanarFeature", "top_down_grasp_from_obb": "Pose",
    "top_down_grasp_candidates": "PoseList", "select_top_down_grasp": "Pose",
    "front_grasp_from_obb": "Grasp", "compute_feature_mate": "FeatureMate", "build_world_config": "Boxes",
    "rotate_quat_z90": "Quaternion", "iou": "float", "cloud_to_attachment": "Attachment",
    "fit_centerline": "Centerline", "track_centerline": "Centerline", "jacobian": "Jacobian",
    "configuration": "Configuration", "same_configuration": "bool", "limits": "JointLimits",
    "nearest_ik": "IKGoalList", "joint_path": "JointPlan", "pose_path": "JointPlan",
    "cartesian_path": "JointPlan", "bimanual_path": "BimanualPlan", "path_cost": "float",
    "query": "str", "query_yes_no": "bool",
}
_METRES = {"eps", "approach", "retract", "margin", "z_offset", "approach_offset", "distance_threshold",
           "clearance", "max_opening", "voxel_size", "radius", "table_z_threshold", "object_z_extent",
           "held_radius", "fixture_radius", "approach_margin", "seating_margin"}


def _robotics(decl, topic):
    name = topic.rsplit(".", 1)[-1]
    inputs, params = decl["inputs"], decl["parameters"]
    needs = decl["preconditions"]
    if topic.startswith("robot.planning.") and "seed" in inputs:
        params["seed"] = inputs.pop("seed")
    for key, spec in inputs.items():
        spec.update(_DATA.get(key, {}))
    for key, spec in params.items():
        spec.update(_PARAMETERS.get(key, {}))
        suffix = key.rsplit("_", 1)[-1]
        if key in _METRES or suffix in ("rad", "m", "s", "px"):
            spec["unit"] = "m" if key in _METRES else suffix
            if spec["type"] == "unknown":
                spec["type"] = "float"
    outputs = {"result": port(_RESULTS.get(name, "unknown"))}
    if topic.startswith("robot.tools.") and name != "cloud_to_attachment":
        needs.append(f"Configured {topic.split('.')[2]} endpoint available outside frozen checks")
    if ".sam3" in topic:
        if name == "tracker_update":
            needs.append("Tracker ID is live on this endpoint")
        if name in ("track", "tracker_init"):
            needs.append("Provide a text, point or box prompt")
        if name == "tracker_close":
            return {}
        if name == "track":
            needs.append("Nonempty finite frame sequence. Only the final segmentation is returned")
        outputs = {"masks": port("MaskBatch", description="Boolean N×H×W aligned to image"),
                   "boxes": port("PixelBoxes", "px", description="N×4 xyxy"), "scores": port("Scores")}
        if name == "tracker_init":
            outputs["tracker_id"] = port("TrackerId")
    elif ".foundationstereo" in topic:
        inputs.update(left=_DATA["image"].copy(), right=_DATA["image"].copy())
        needs.append("Rectified pair of equal size. Supply both calibration values for metric depth")
        outputs = {"disparity": port("Disparity", "px"), "valid": port("Mask"),
                   "depth_m": port("DepthImage", "m", optional=True)}
    elif name == "point_prompt":
        outputs = {"point": port("PixelPoint", "px", optional=True)}
    elif name == "cloud_to_attachment":
        frame = "flange" if "flange_pose" in inputs else "tcp"
        needs.append(f"Points and {frame} pose expressed in the same frame")
        outputs = {"attachment": port("Attachment", frame=frame)}
    elif ".curobo." in topic or ".cutamp." in topic:
        needs.append("Use configured arm base coordinates and explicit collision boxes. Recheck proposals locally")
        if "attachment" in inputs:
            inputs["attachment"] = port("Attachment", frame="flange")
        if ".curobo." in topic:
            needs.append("Use flange poses, converting TCP targets first")
        if name == "solve_ik":
            outputs = {"q": port("JointVector", "rad")}
        elif name == "batch_grasp_feasibility":
            outputs = {"feasible": port("BoolVector"), "q": port("IKCandidates", "rad")}
        elif name.startswith("validate_joint_trajectory"):
            inputs["q"] = port("JointPath", "rad")
            outputs = {"valid": port("BoolVector")}
        elif name == "plan":
            inputs.update(objects=port("Boxes"), surfaces=port("Boxes"))
            params["goals"] = port("ObjectSurfaceMap")
            outputs = {"satisfying": port("int"), "q": port("JointPath", "rad", optional=True),
                       "dt": port("SegmentDurations", "s", optional=True)}
        else:
            outputs = {"q": port("JointPath", "rad")}
            if name not in ("plan_linear", "plan_directed_linear"):
                outputs["dt"] = port("float", "s")
            if name in ("plan_to_grasp_poses", "plan_grasp_motion"):
                outputs["goal_index"] = port("int")
            if name == "plan_grasp_motion":
                outputs.update(retract_q=port("JointPath", "rad"), retract_dt=port("float", "s"))
    elif topic.startswith(("robot.geometry.", "robot.curve.")):
        if "depth" in inputs:
            needs.append("Depth and mask or pixel coordinates aligned to calibrated intrinsics")
        if "points" in inputs:
            needs.append("Finite N×3 points in a common coordinate frame")
        if name in ("depth_to_point_cloud", "mask_to_world_points", "transform_points",
                    "filter_noise", "exclude_robot_points"):
            outputs = {"points": port("PointCloud", "m")}
        elif name in ("pixel_to_world_point", "compute_drop_position"):
            outputs = {"point": port("Point3", "m")}
        elif name in ("compute_xy_distance", "pose_distance"):
            outputs = {"distance": port("float", "m")}
    elif topic.startswith(("robot.kinematics.", "robot.planning.")):
        needs.append("Configured robot model and matching arm, tool and obstacle frames")
        if name == "fk":
            outputs = {"pose": port("Pose", frame="base")}
        elif name == "ik":
            outputs = {"q": port("JointVector", "rad")}
        elif name == "sweep":
            outputs = {"distance": port("float", "m")}
        elif name == "joint_path":
            inputs["goal"] = port("JointVector", "rad")
        elif name == "bimanual_path":
            inputs["start"] = port("ArmJointMap", "rad", optional=True, default=None)
            inputs["goals"] = port("ArmJointMap", "rad")
            params.pop("goals", None)
        elif name == "clear":
            outputs = {"clear": port("bool"), "collision": port("Collision", optional=True)}
        elif name in ("gripper_vertices", "gripper_touches"):
            outputs = {"result": port("PointCloud", "m") if name == "gripper_vertices" else port("PartCounts")}
    return outputs


def _sdk(decl, topic, fn):
    key = topic.replace("robot.arm().", "robot.").replace("streams.", "robot.sensors.")
    name = key.rsplit(".", 1)[-1]
    needs = decl["preconditions"]
    specs = {
        "seconds": port("float", "s"), "dt": port("float", "s"), "newtons": port("float", "N"),
        "shape": port("ImageShape"), "name": port("str"), "names": port("list[str]"),
        "dq": port("JointVelocity", "rad/s"), "fields": port("ModelFields"),
        "wrench": port("Wrench", "N,Nm", "world"), "robot": port("Robot"),
        "gripper": port("GripperTargets"), "choice": port("SkillChoice"), "source": port("str"),
        "blocks": port("BlockPoses"), "simulation": port("str"), "revision": port("int"),
    }
    if key.startswith("robot.model.") or name == "camera_model":
        specs["q"] = port("JointVector", "rad")
    for group in ("inputs", "parameters"):
        for arg, spec in decl[group].items():
            spec.update(specs.get(arg, {}))
    if key.startswith("robot.model."):
        needs.append("Model query service available for the selected arm")
    elif key.startswith("robot.sensors.") or name in ("stream", "camera", "stream_age", "camera_model"):
        needs.append("Requested stream or view available in this observation or history")
    elif name in ("action", "hold", "hold_home", "handoff", "actions", "switch_controller",
                  "set_wrench", "set_grip_force", "set_control_coefficients"):
        needs.append("Active run(robot) generator with command authority for the selected arms")
        if name == "set_wrench":
            needs.append("Cartesian force mode active with matching force axes")
    elif key == "simulate":
        needs.append("Simulation enabled for this profile")
    elif key in ("robot.q", "robot.target", "robot.home", "robot.wrench", "robot.wrench_tcp_j7",
                 "robot.gripper_width", "robot.grip_force", "robot.base_pose"):
        needs.append("Selected arm configured in the current rollout")
    if key in ("robot.q", "robot.target", "robot.home"):
        return {"q": port("JointVector", "rad")}
    if key == "robot.scene_depth":
        return {"left": port("RGBImage", optional=True), "depth_m": port("DepthImage", "m", optional=True),
                "valid": port("Mask", optional=True)}
    if key in ("robot.hold", "robot.hold_home", "BimanualPlan.actions"):
        return {"commands": port("CommandStream")}
    results = {
        "robot.camera": ("image", port("RGBImage")), "robot.base_pose": ("pose", port("Pose", frame="mount")),
        "robot.gripper_width": ("width", port("float", "m", optional=True)),
        "robot.grip_force": ("force", port("float", "N", optional=True)),
        "robot.wrench": ("wrench", port("Wrench", "N,Nm", "world")),
        "robot.wrench_tcp_j7": ("wrench", port("Wrench", "N,Nm", "tcp")),
        "robot.sensors.names": ("names", port("list[str]")), "robot.sensors.info": ("info", port("StreamInfo")),
        "JointPlan.sample": ("q", port("JointPath", "rad")), "simulate": ("result", port("SimulationResult")),
    }
    if key in results:
        return dict([results[key]])
    kind = ast.unparse(fn.returns).strip("'") if fn.returns else "unknown"
    return {} if kind == "None" else {"result": port(kind)}


def topic_declaration(topic, item):
    """The advertised signature comes from the selected worker, including forwarded options."""
    signature = item.get("signature", "")
    if not signature.startswith(topic + "("):
        return None
    decl = contract()
    try:
        fn = _signature(signature[len(topic):])
        describe_arguments(decl, fn)
        if item.get("parameters") and fn.args.kwarg:
            describe_arguments(decl, _signature(item["parameters"]), forwarded=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    key = "robot." + topic if topic.startswith("tools.") else topic
    key = {"robot.tools.molmo": "robot.tools.molmo.query",
           "robot.tools.curobo": "robot.tools.curobo.plan_to_pose",
           "robot.tools.cutamp": "robot.tools.cutamp.plan"}.get(key, key)
    if key.startswith(("robot.tools.", "robot.geometry.", "robot.kinematics.", "robot.curve.", "robot.planning.")):
        decl["outputs"] = _robotics(decl, key)
    else:
        decl["outputs"] = _sdk(decl, key, fn)
    return decl
