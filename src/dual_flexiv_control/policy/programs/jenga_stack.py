"""Stack the loose foam blocks into a Jenga-style tower.

Two blocks per layer, side by side with a gap for the gripper fingers; each
layer is turned 90 degrees from the one below. Longer blocks go lower. A block
left over, or one whose thickness matches no partner, becomes a single centred
layer.

Blocks are found with SAM3 (one colour at a time) and measured with
Fast-FoundationStereo, so each must be completely visible in the left image and also
seen by the right camera, lying on the table outside the stack site. The tower
is built at `stack_center_table`, a point in the calibrated table frame. After
each block the arm returns to where it started and the stack height at that
block is checked from fresh stereo before the next pick.

The cameras see the gripper too. Where the arm waits is known from its joints,
so its points are left out of every measurement, a block it partly hides is
passed over. Where the arm waits is not checked against the stack site: if it
hides the site from the cameras, the run stops at the site-visibility check.

Loaded through compile_program, which provides np/cv2/math; imports are
unavailable. Requires calibration parameters and chunk_steps=1. Only the motion
planner's own checks apply to collisions. No hardware APIs are called.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"jenga_stack": {
    "summary": "Stack the loose foam blocks into a tower",
    "task": "jenga_stack",
    "policy": "stream",
    "parameters_file": "jenga_stack",
    "success_status": ["stacked"],
}}


_HSV = {
    "orange": [[3, 80, 50], [35, 255, 255]],
    "green": [[36, 40, 40], [80, 255, 255]],
    "blue": [[81, 60, 40], [115, 255, 255]],
}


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
                "T_base_camera", "T_flange_tcp", "table", "gripper_max_open_m",
                "stack_center_table")
    missing = [key for key in required if key not in p or p[key] is None]
    if missing:
        raise ValueError("jenga policy requires calibrated parameters: " + ", ".join(missing))
    if robot.sides != (p["side"],):
        raise ValueError("jenga policy requires exactly one driven arm matching parameters.side")
    if robot.chunk_steps != 1:
        raise ValueError("jenga policy requires chunk_steps=1 for fresh tracking feedback")
    for name in ("T_base_camera", "T_flange_tcp"):
        p[name] = _matrix(p[name], name)
    p["K"] = np.asarray(p["K"], dtype=float)
    if (p["K"].shape != (3, 3) or not np.isfinite(p["K"]).all()
            or not np.allclose(p["K"][2], [0, 0, 1]) or p["K"][0, 0] <= 0 or p["K"][1, 1] <= 0):
        raise ValueError("K must contain calibrated rectified intrinsics")
    p["table"] = dict(p["table"])
    p["table"]["pose"] = _matrix(p["table"]["pose"], "table pose")
    size = np.asarray(p["table"]["size"], dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("table size must be a positive 3-vector")
    p["stack_center_table"] = np.asarray(p["stack_center_table"], dtype=float)
    if p["stack_center_table"].shape != (2,) or not np.isfinite(p["stack_center_table"]).all():
        raise ValueError("stack_center_table must be [x, y] in the table frame, in metres")
    defaults = {
        "baseline_m": None, "gripper_max_open_m": None,
        "approach_m": 0.10, "lift_m": 0.12, "grasp_inset_m": 0.01, "table_clearance_m": 0.015,
        "compression_m": 0.008, "max_velocity": 0.4, "max_acceleration": 0.8,
        "cartesian_timeout_s": 30.0,
        # Free space left between the two blocks of a layer, for the fingers.
        "layer_gap_m": 0.04,
        # How far a carried block clears the tower while it travels.
        "stack_clearance_m": 0.06,
        # Height the block is let go from, and how far each finger backs off it.
        "release_gap_m": 0.006, "release_margin_m": 0.012, "release_seconds": 1.0,
        # Two blocks share a layer only if their thicknesses agree this well.
        "thickness_tolerance_m": 0.012,
        # A placed block's measured top must be this close to where it should be.
        "height_tolerance_m": 0.015,
        # Blocks inside this radius of the stack centre are the tower, not stock.
        "stack_zone_radius_m": 0.16,
        # A block tilted more than this is leaning on something, not lying flat.
        "flat_tilt_rad": 0.26,
        # How far a block may have shifted since the plan and still be the same block.
        "match_distance_m": 0.06,
        "sam3_threshold": 0.6,
        # The gripper as the cameras see it: everything this close to the line
        # from the fingertips back through the flange and this far up the wrist.
        "arm_radius_m": 0.15, "arm_wrist_m": 0.25,
    }
    for name, default in defaults.items():
        p[name] = float(p[name] if default is None else p.get(name, default))
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(name + " must be finite and positive")
    for stage, velocity, acceleration in (("descent", 0.2, 0.4), ("lift", 0.3, 0.6)):
        for suffix, default in (("max_velocity", velocity), ("max_acceleration", acceleration)):
            name = stage + "_" + suffix
            value = float(p.get(name, min(default, p[suffix])))
            if not np.isfinite(value) or value <= 0 or value > p[suffix]:
                raise ValueError(name + " must be positive and within the overall motion limit")
            p[name] = value
    p["stack_yaw_rad"] = float(p.get("stack_yaw_rad", 0.0))
    p["max_layers"] = int(p.get("max_layers", 4))
    p["blocks_per_layer"] = int(p.get("blocks_per_layer", 2))
    if (not np.isfinite(p["stack_yaw_rad"]) or p["max_layers"] < 1
            or p["blocks_per_layer"] not in (1, 2)):
        raise ValueError("stack_yaw_rad must be finite, max_layers >= 1, blocks_per_layer 1 or 2")
    if p.get("block_thickness_m") is not None:
        p["block_thickness_m"] = float(p["block_thickness_m"])
        if not 0.01 <= p["block_thickness_m"] <= 0.15:
            raise ValueError("block_thickness_m must be between 1 and 15 cm")
    p["block_colors"] = [str(color) for color in p.get("block_colors", ["orange", "green", "blue"])]
    hsv = {name: value for name, value in _HSV.items()}
    hsv.update(p.get("color_hsv", {}))
    p["color_hsv"] = {}
    for color in p["block_colors"]:
        if color not in hsv:
            raise ValueError("no HSV range for block colour " + color + "; add it to color_hsv")
        bounds = np.asarray(hsv[color])
        if bounds.shape != (2, 3) or np.any(bounds < 0) or np.any(bounds > 255):
            raise ValueError("color_hsv." + color + " must be [[h, s, v], [h, s, v]] in OpenCV units")
        p["color_hsv"][color] = bounds.astype(np.uint8)
    table = p["table"]["pose"]
    p["basis"], p["normal"] = table[:3, :2], table[:3, 2]
    p["table_top"] = table[:3, 3] + p["normal"] * size[2] / 2
    return p


# --- perception ---------------------------------------------------------------


def _images(robot, p):
    left, right = robot.camera(p["left_camera"]), robot.camera(p["right_camera"])
    width, height = p["image_size"]
    if left.shape != (height, width, 3) or right.shape != left.shape:
        raise ValueError("camera resolution does not match calibration")
    return left, right


def _depth(robot, p, left, right):
    depth = robot.tools.foundationstereo_fast(left, right, focal_length_px=float(p["K"][0, 0]),
                                         baseline_m=p["baseline_m"])
    valid = depth.valid & np.isfinite(depth.depth_m) & (depth.depth_m > 0)
    return depth.depth_m, valid


def _arm(robot, p):
    """Where the gripper and wrist are now: a cylinder along the tool axis."""
    q = robot.q(p["side"])
    flange = np.asarray(robot.kinematics.fk(p["side"], q))[:3, 3]
    tip = np.asarray(robot.kinematics.fk(p["side"], q, tool=p["T_flange_tcp"]))[:3, 3]
    axis = tip - flange
    reach = float(np.linalg.norm(axis))
    if reach < 1e-6:
        raise ValueError("T_flange_tcp puts the tool centre on the flange")
    axis = axis / reach
    # Flat-ended just past the fingertips, so what lies under them is not the arm.
    return {"start": flange - axis * p["arm_wrist_m"], "axis": axis,
            "length": reach + p["arm_wrist_m"] + 0.02}


def _on_arm(p, arm, points):
    relative = points - arm["start"]
    along = relative @ arm["axis"]
    radial = np.linalg.norm(relative - np.outer(along, arm["axis"]), axis=1)
    return (along > 0) & (along < arm["length"]) & (radial < p["arm_radius_m"])


def _look(robot, p):
    """Fresh images and depth, with the arm's own pixels taken out of the depth.

    Depth comes from the rig's depth stream when it has a frame of the scene as
    it stands (the arm at rest since the capture); otherwise from a stereo call
    on the current pair."""
    width, height = p["image_size"]
    shot = robot.scene_depth() if p.get("use_depth_stream", True) else None
    if shot is not None and shot.left.shape == (height, width, 3) and shot.depth_m.shape == (height, width):
        left, depth_m, valid = shot.left, shot.depth_m, shot.valid
    else:
        left, right = _images(robot, p)
        depth_m, valid = _depth(robot, p, left, right)
    points, _, _ = _cloud(p, depth_m, valid)
    arm = np.zeros(valid.shape, dtype=bool)
    arm[valid] = _on_arm(p, _arm(robot, p), points)
    return left, depth_m, valid & ~arm, arm


def _cloud(p, depth_m, valid):
    """Base-frame points of the valid pixels, as table-plane xy and height."""
    yy, xx = np.nonzero(valid)
    rays = np.linalg.inv(p["K"]) @ np.stack([xx, yy, np.ones(len(xx))])
    points = (p["T_base_camera"][:3, :3] @ (rays * depth_m[valid])).T + p["T_base_camera"][:3, 3]
    relative = points - p["table_top"]
    return points, relative @ p["basis"], relative @ p["normal"]


def _face(points, up, reference):
    # Fit the broad upward-facing plane rather than slicing at one table height,
    # so the grasp stays centred when a block is not perfectly level.
    sample = points[np.linspace(0, len(points) - 1, min(800, len(points))).astype(int)]
    rng = np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(96):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        if np.dot(n, up) < 0:
            n = -n
        if np.dot(n, up) < 0.35:
            continue
        count = int(np.sum(np.abs((sample - a) @ n) < 0.004))
        if count > best_count:
            best, best_count = (a, n), count
    if best is None or best_count < 32:
        raise ValueError("no consistent top surface")
    face = points[np.abs((points - best[0]) @ best[1]) < 0.005]
    origin = np.mean(face, axis=0)
    _, _, axes = np.linalg.svd(face - origin, full_matrices=False)
    n = axes[-1]
    if np.dot(n, up) < 0:
        n = -n
    u = reference - n * np.dot(reference, n)
    u /= np.linalg.norm(u)
    basis = np.stack([u, np.cross(n, u)], axis=1)
    rectangle = cv2.boxPoints(cv2.minAreaRect(((face - origin) @ basis).astype(np.float32)))
    edges = np.roll(rectangle, -1, axis=0) - rectangle
    short = edges[int(np.argmin(np.linalg.norm(edges, axis=1)))]
    close = basis @ (short / np.linalg.norm(short))
    if np.dot(close, reference) < 0:
        close = -close
    along = np.cross(-n, close)
    axes = np.stack([close, along], axis=1)
    low, high = np.quantile((face - origin) @ axes, [.01, .99], axis=0)
    return origin + axes @ ((low + high) / 2), n, close, (high - low) / 2


def _measure(p, color, mask, depth_m, valid, arm):
    """One block from its mask: where it is, how big, and how to grasp it."""
    height, width = mask.shape
    rows, cols = np.nonzero(mask)
    if min(rows) < 2 or max(rows) >= height - 2 or min(cols) < 2 or max(cols) >= width - 2:
        raise ValueError("clipped by the camera image")
    near = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if int(np.sum(near & arm)) > 30:
        # What shows of it may not be all of it, and its centre would be wrong.
        raise ValueError("partly hidden behind the arm")
    core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    seen = core & valid
    if np.sum(seen) < 64 or np.sum(seen) < 0.5 * np.sum(core):
        raise ValueError("no stereo depth on it (is it outside the right camera's view?)")
    if np.sum(seen) < 0.85 * np.sum(core):
        # A face measured from part of the block is off-centre, and so is the grasp.
        raise ValueError("only partly seen by the right camera: its size and centre are unreliable")
    points, _, _ = _cloud(p, depth_m, seen)
    normal = p["normal"]
    center, face_normal, close, half = _face(points, normal, p["basis"][:, 0])
    face_width, length = float(2 * half[0]), float(2 * half[1])
    if not 0.05 <= length <= 0.35 or face_width < 0.015 or length < 1.3 * face_width:
        raise ValueError("measured face %.3f x %.3f m is not a block" % (length, face_width))
    if face_width + 0.01 > p["gripper_max_open_m"]:
        raise ValueError("%.3f m wide: too wide for the gripper" % face_width)
    tilt = float(np.arccos(np.clip(np.dot(face_normal, normal), -1.0, 1.0)))
    surface_height = float(np.dot(center - p["table_top"], normal))
    if tilt <= p["flat_tilt_rad"]:
        thickness = surface_height
    elif p.get("block_thickness_m") is not None:
        thickness = p["block_thickness_m"]
    else:
        raise ValueError("leaning %.0f degrees: lay it flat, or set block_thickness_m"
                         % math.degrees(tilt))
    if not 0.01 <= thickness <= 0.15:
        raise ValueError("top surface is %.3f m above the table: not a block lying on it" % thickness)
    inset = min(p["grasp_inset_m"], thickness - p["table_clearance_m"])
    if inset < 0:
        raise ValueError("too thin to grasp clear of the table")
    grasp = np.eye(4)
    grasp[:3, 0] = close
    grasp[:3, 2] = -face_normal
    grasp[:3, 1] = np.cross(grasp[:3, 2], grasp[:3, 0])
    grasp[:3, 3] = center - face_normal * inset
    closing_width = max(0.0, face_width - p["compression_m"])
    xy = (center - p["table_top"]) @ p["basis"]
    return {
        "color": color, "pose": grasp, "xy": xy, "length": length, "width": face_width,
        "thickness": float(thickness), "tilt": tilt, "inset": float(inset),
        "surface_height": surface_height,
        "grip": float(np.clip(1.0 - closing_width / p["gripper_max_open_m"], 0.0, 1.0)),
        "in_zone": bool(np.linalg.norm(xy - p["stack_center_table"]) < p["stack_zone_radius_m"]),
    }


def _observe(robot, p):
    """Every block the cameras can measure, plus why the others were passed over."""
    left, depth_m, valid, arm = _look(robot, p)
    hsv = cv2.cvtColor(left, cv2.COLOR_RGB2HSV)
    masks = []
    for color in p["block_colors"]:
        tint = cv2.inRange(hsv, p["color_hsv"][color][0], p["color_hsv"][color][1]) > 0
        found = []
        for prompt in (color + " sponge", color + " foam block"):
            segmentation = robot.tools.sam3(left, prompt=prompt, threshold=p["sam3_threshold"])
            for mask in segmentation.masks:
                if int(np.sum(mask)) >= 400 and float(np.mean(tint[mask])) >= 0.5:
                    found.append(mask)
            if found:
                break
        masks += [(int(np.sum(mask)), color, mask) for mask in found]
    kept = []
    # The two prompts, or two colours, can return the same block twice.
    for area, color, mask in sorted(masks, key=lambda item: -item[0]):
        if all(np.sum(mask & other) < 0.6 * area for _, other in kept):
            kept.append((color, mask))
    blocks, skipped = [], []
    for color, mask in kept:
        try:
            blocks.append(_measure(p, color, mask, depth_m, valid, arm))
        except ValueError as exc:
            rows, cols = np.nonzero(mask)
            skipped.append("%s block near pixel (%d, %d): %s"
                           % (color, int(np.mean(cols)), int(np.mean(rows)), exc))
    return {"blocks": blocks, "skipped": skipped, "depth_m": depth_m, "valid": valid}


def _site_clear(p, scene):
    """The stack site must be seen by both cameras and have nothing on it."""
    _, xy, heights = _cloud(p, scene["depth_m"], scene["valid"])
    # The tower's own footprint; blocks waiting nearby may reach into the wider zone.
    near = np.linalg.norm(xy - p["stack_center_table"], axis=1) < 0.75 * p["stack_zone_radius_m"]
    if int(np.sum(near & (np.abs(heights) < 0.015))) < 500:
        raise ValueError("the stack site is not visible to both cameras at table height; "
                         "move stack_center_table")
    raised = near & (heights > 0.015) & (heights < 0.40)
    if int(np.sum(raised)) > 300:
        raise ValueError("the stack site is not clear: something %.3f m tall is on it"
                         % float(np.quantile(heights[raised], 0.95)))


# --- the tower ----------------------------------------------------------------


def _layout(p, loose):
    """Assign blocks to slots: which layer, where in it, and which way it points."""
    order = sorted(loose, key=lambda block: -block["length"])
    layers = []
    while order and len(layers) < p["max_layers"]:
        first = order.pop(0)
        layer = [first]
        if p["blocks_per_layer"] == 2:
            for index, other in enumerate(order):
                if abs(other["thickness"] - first["thickness"]) <= p["thickness_tolerance_m"]:
                    layer.append(order.pop(index))
                    break
        layers.append(layer)
    slots, bottom, index = [], 0.0, 0
    while index < len(layers):
        layer = layers[index]
        below = layers[index - 1] if index else None
        offsets = [0.0]
        if len(layer) == 2:
            half_spacing = (max(block["width"] for block in layer) + p["layer_gap_m"]) / 2
            if below is not None:
                # The pair sits along the long axis of the blocks below: keep each
                # block's centre over them.
                half_spacing = min(half_spacing, min(block["length"] for block in below) / 2 - 0.005)
            if 2 * half_spacing - max(block["width"] for block in layer) < 0.75 * p["layer_gap_m"]:
                # No room for the fingers between them here: one block per layer.
                layers[index:index + 1] = [[layer[0]], [layer[1]]]
                if len(layers) > p["max_layers"]:
                    layers = layers[:p["max_layers"]]
                continue
            offsets = [-half_spacing, half_spacing]
        if below is not None and len(below) == 2:
            # Each block bridges the two below it and must bear on both.
            inner = below_spacing - max(block["width"] for block in below) / 2
            for block in layer:
                if block["length"] / 2 < inner + 0.015:
                    raise ValueError("a %.3f m block is too short to bridge the layer below it"
                                     % block["length"])
        angle = p["stack_yaw_rad"] + index * math.pi / 2
        along = np.array([math.cos(angle), math.sin(angle)])
        across = np.array([-math.sin(angle), math.cos(angle)])
        for block, offset in zip(layer, offsets):
            slots.append({"layer": index, "angle": angle, "along": along, "across": across,
                          "xy": p["stack_center_table"] + offset * across,
                          "bottom": bottom, "block": block})
        below_spacing = offsets[-1]
        bottom += max(block["thickness"] for block in layer)
        index += 1
    return slots


def _release_poses(p, slot, block, grasp, bottom):
    """TCP poses that set the block down in its slot; the first turns the wrist least."""
    normal = p["normal"]
    long_axis = p["basis"] @ slot["along"]
    across = np.cross(normal, long_axis)
    center = (p["table_top"] + p["basis"] @ slot["xy"]
              + normal * (bottom + block["thickness"] / 2 + p["release_gap_m"]))
    poses = []
    for sign in ((1.0, -1.0) if np.dot(across, grasp[:3, 0]) >= 0 else (-1.0, 1.0)):
        release = np.eye(4)
        release[:3, 0] = sign * across
        release[:3, 2] = -normal
        release[:3, 1] = np.cross(release[:3, 2], release[:3, 0])
        release[:3, 3] = center + normal * (block["thickness"] / 2 - block["inset"])
        poses.append(release)
    return poses


def _travel_height(p, block, grasp, bottom):
    """How high the block's centre is carried, and its centre height when grasped."""
    grasp_center = grasp[:3, 3] + grasp[:3, 2] * (block["thickness"] / 2 - block["inset"])
    grasp_height = float(np.dot(grasp_center - p["table_top"], p["normal"]))
    # A block grasped on a slope hangs lower at one end.
    droop = block["length"] / 2 * math.sin(block["tilt"])
    return max(bottom + 1.5 * block["thickness"] + p["stack_clearance_m"] + droop,
               grasp_height + p["lift_m"]), grasp_height


def _stage_motion(motion, p, stage):
    return {**motion, "max_velocity": p[stage + "_max_velocity"],
            "max_acceleration": p[stage + "_max_acceleration"],
            "timeout_s": p["cartesian_timeout_s"]}


def _plan_pick(robot, p, block, motion):
    # A parallel-jaw grasp has two equivalent orientations, 180 degrees apart.
    # Take a reachable one with the smallest joint change.
    side, normal = p["side"], p["normal"]
    candidates, errors = [], []
    for flip in (False, True):
        grasp = block["pose"].copy()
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
            descent_plan = robot.planning.cartesian_path(
                side, grasp, start=q, tool=p["T_flange_tcp"], **_stage_motion(motion, p, "descent"))
            lift_plan = robot.planning.cartesian_path(
                side, lift, start=descent_plan.waypoints[-1], tool=p["T_flange_tcp"],
                **_stage_motion(motion, p, "lift"))
            return grasp, approach_plan, descent_plan, lift_plan
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError("no reachable grasp for the %s block: %s" % (block["color"], "; ".join(errors)))


def _plan_place(robot, p, block, grasp, start, slot, bottom, motion):
    """Raise, carry over the slot, set down, and back up: four plans."""
    side, normal = p["side"], p["normal"]
    travel, grasp_height = _travel_height(p, block, grasp, bottom)
    raised = grasp.copy()
    raised[:3, 3] += normal * (travel - grasp_height)
    errors = []
    for release in _release_poses(p, slot, block, grasp, bottom):
        above = release.copy()
        above[:3, 3] += normal * (travel - (bottom + block["thickness"] / 2 + p["release_gap_m"]))
        try:
            plans, q = [], start
            for pose, stage in ((raised, "lift"), (above, "lift"), (release, "descent"), (above, "lift")):
                plan = robot.planning.cartesian_path(side, pose, start=q, tool=p["T_flange_tcp"],
                                                     **_stage_motion(motion, p, stage))
                plans.append(plan)
                q = plan.waypoints[-1]
            return plans
        except Exception as exc:
            errors.append(str(exc))
    raise ValueError("no reachable placement in layer %d: %s" % (slot["layer"] + 1, "; ".join(errors)))


def _check_reach(robot, p, slots):
    """Before anything moves: every slot must have a set-down pose the arm can take."""
    side = p["side"]
    for slot in slots:
        block = slot["block"]
        travel, _ = _travel_height(p, block, block["pose"], slot["bottom"])
        reachable = False
        for release in _release_poses(p, slot, block, block["pose"], slot["bottom"]):
            above = release.copy()
            above[:3, 3] += p["normal"] * (travel - (slot["bottom"] + block["thickness"] / 2
                                                    + p["release_gap_m"]))
            try:
                q = robot.kinematics.ik(side, above, tool=p["T_flange_tcp"],
                                        max_joint_delta=None, max_evaluations=1000).q
                robot.kinematics.ik(side, release, q, tool=p["T_flange_tcp"],
                                    max_joint_delta=None, max_evaluations=1000)
                reachable = True
                break
            except Exception:
                continue
        if not reachable:
            raise ValueError("the arm cannot reach layer %d of the stack at stack_center_table"
                             % (slot["layer"] + 1))


def _match(p, scene, slot):
    """Find the planned block again in a fresh observation."""
    planned = slot["block"]
    candidates = [block for block in scene["blocks"]
                  if block["color"] == planned["color"] and not block["in_zone"]]
    candidates.sort(key=lambda block: float(np.linalg.norm(block["xy"] - planned["xy"])))
    if not candidates or np.linalg.norm(candidates[0]["xy"] - planned["xy"]) > p["match_distance_m"]:
        raise ValueError("the %s block planned for layer %d is no longer where it was (%s)"
                         % (planned["color"], slot["layer"] + 1,
                            "; ".join(scene["skipped"]) or "nothing was passed over"))
    return candidates[0]


def _verify(robot, p, slot, block, bottom):
    """Measure the top of the block just placed, from stereo alone."""
    _, depth_m, valid, _ = _look(robot, p)
    _, xy, heights = _cloud(p, depth_m, valid)
    local = xy - slot["xy"]
    inside = ((np.abs(local @ slot["along"]) < block["length"] / 2 - 0.01)
              & (np.abs(local @ slot["across"]) < block["width"] / 2 - 0.008)
              & (heights < bottom + block["thickness"] + 0.10))
    if int(np.sum(inside)) < 40:
        raise ValueError("layer %d: the cameras cannot see where the block was placed"
                         % (slot["layer"] + 1))
    observed = float(np.quantile(heights[inside], 0.9))
    expected = bottom + block["thickness"]
    if abs(observed - expected) > p["height_tolerance_m"]:
        raise ValueError("layer %d: the %s block is not on the stack (top measured %.3f m "
                         "above the table, expected %.3f m)"
                         % (slot["layer"] + 1, block["color"], observed, expected))
    return observed


# --- motion -------------------------------------------------------------------


def _hold(robot, side, q, grip, seconds):
    for _ in range(robot.steps(seconds)):
        yield robot.action({side: q}, gripper=grip)


def _follow(robot, side, plan, grip):
    for q in plan.sample(robot.dt):
        yield robot.action({side: q}, gripper=grip)


def _ramp(robot, side, q, start, end, seconds):
    steps = robot.steps(seconds)
    for i in range(steps):
        yield robot.action({side: q}, gripper=start + (end - start) * (i + 1) / steps)


def _describe(slot):
    block = slot["block"]
    return {"layer": slot["layer"] + 1, "color": block["color"],
            "length_m": round(block["length"], 3), "width_m": round(block["width"], 3),
            "thickness_m": round(block["thickness"], 3),
            "from_table_xy": [round(float(v), 3) for v in block["xy"]],
            "to_table_xy": [round(float(v), 3) for v in slot["xy"]],
            "yaw_rad": round(slot["angle"], 3)}


def run(robot):
    p = _parameters(robot)
    side = p["side"]
    result = {"status": "perceiving", "placed": 0, "top_heights_m": []}
    robot.results["jenga_stack"] = result
    # Where the arm waits while the cameras look. If it hides the stack site,
    # the site check below fails on what the cameras actually see.
    watch = robot.q(side).copy()
    scene = _observe(robot, p)
    result["skipped"] = scene["skipped"]
    if any(block["in_zone"] for block in scene["blocks"]):
        raise ValueError("a block is lying on the stack site; move it or stack_center_table")
    _site_clear(p, scene)
    if len(scene["blocks"]) < 2:
        raise ValueError("need at least two measurable blocks, found %d. Passed over: %s"
                         % (len(scene["blocks"]), "; ".join(scene["skipped"]) or "none"))
    slots = _layout(p, scene["blocks"])
    _check_reach(robot, p, slots)
    result.update(status="planned", plan=[_describe(slot) for slot in slots],
                  layers=slots[-1]["layer"] + 1)
    motion = {"obstacles": [], "check_collisions": False,
              "max_velocity": p["max_velocity"], "max_acceleration": p["max_acceleration"]}
    layer_tops = {}
    for index, slot in enumerate(slots):
        if index:
            scene = _observe(robot, p)
        block = _match(p, scene, slot)
        # Build on what was measured, not on what was planned.
        bottom = max(layer_tops[slot["layer"] - 1]) if slot["layer"] else 0.0
        result.update(status="planning", current=index + 1)
        grasp, approach, descent, lift = _plan_pick(robot, p, block, motion)
        raise_plan, transfer, lower, retreat = _plan_place(
            robot, p, block, grasp, lift.waypoints[-1], slot, bottom, motion)
        grip = block["grip"]
        opened = float(np.clip(1.0 - (block["width"] + 2 * p["release_margin_m"])
                               / p["gripper_max_open_m"], 0.0, grip))
        result["status"] = "approaching"
        yield from _hold(robot, side, approach.waypoints[0], 0.0, 0.5)
        yield from _follow(robot, side, approach, 0.0)
        result["status"] = "descending"
        yield from _follow(robot, side, descent, 0.0)
        result["status"] = "closing"
        yield from _ramp(robot, side, descent.waypoints[-1], 0.0, grip, 1.0)
        yield from _hold(robot, side, descent.waypoints[-1], grip, 0.5)
        result["status"] = "lifting"
        yield from _follow(robot, side, lift, grip)
        result["status"] = "transferring"
        yield from _follow(robot, side, raise_plan, grip)
        yield from _follow(robot, side, transfer, grip)
        result["status"] = "placing"
        yield from _follow(robot, side, lower, grip)
        result["status"] = "releasing"
        # Open only as far as needed: the next block in this layer is a finger away.
        yield from _ramp(robot, side, lower.waypoints[-1], grip, opened, p["release_seconds"])
        yield from _hold(robot, side, lower.waypoints[-1], opened, 0.5)
        result["status"] = "retreating"
        yield from _follow(robot, side, retreat, opened)
        home = robot.planning.joint_path(side, watch, start=retreat.waypoints[-1], **motion)
        yield from _follow(robot, side, home, 0.0)
        yield from _hold(robot, side, watch, 0.0, 0.5)
        result["status"] = "placement_unverified"
        top = _verify(robot, p, slot, block, bottom)
        layer_tops.setdefault(slot["layer"], []).append(top)
        result["placed"] = index + 1
        result["top_heights_m"].append(round(top, 4))
        result["status"] = "placement_verified"
    result.update(status="stacked", height_m=round(max(layer_tops[slots[-1]["layer"]]), 4))
