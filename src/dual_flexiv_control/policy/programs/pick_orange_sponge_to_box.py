"""Pick the orange sponge and place it in the front-right box compartment.

Standalone variant of pick_orange_sponge; imports are unavailable in programs.

Loaded through compile_program, which provides np/cv2/math. Requires explicit
calibration parameters and chunk_steps=1. Collision handling is external.
No hardware APIs are called.
"""

#: What the program server lists and checks for this program (see
#: clients/dfc_program_server/src/dfc_program_server/catalog.py).
ENTRY = {"pick_orange_sponge_to_box": {
    "summary": "Pick the orange sponge and place it in the front-right box compartment",
    "task": "pick_orange_sponge_to_box",
    "policy": "stream",
    "success_status": ["placement_verified"],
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


def _locate(robot, p, lifted=False, observation_only=False):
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
    clipped = min(rows) < 2 or max(rows) >= height - 2 or min(cols) < 2 or max(cols) >= width - 2
    if clipped and not observation_only:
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
    heights = (points - table_top) @ normal
    if observation_only:
        # Use all visible surface points for support-height checks. A clipped
        # view is adequate evidence of lift, but not of complete grasp geometry.
        top_height = float(np.quantile(heights, 0.85))
        top = points[np.abs(heights - top_height) < 0.008]
        if len(top) < 32:
            raise ValueError("insufficient consistent sponge surface")
        return {"surface": np.median(top, axis=0), "height": top_height,
                "clipped": bool(clipped), "mask": candidates[0], "depth": depth,
                "points": points}
    surface, face_normal, close_axis, half_size = _sponge_face(points, normal, table[:3, 0])
    height_above_table = float(np.dot(surface - table_top, normal))
    if not lifted and not 0.02 <= height_above_table <= 0.20:
        raise ValueError("sponge surface height is inconsistent with the calibrated table")
    grasp_width = float(2 * half_size[0])
    if grasp_width < 0.01 or grasp_width + 0.01 > p["gripper_max_open_m"]:
        raise ValueError("sponge width does not fit the calibrated gripper opening")
    grasp = np.eye(4)
    grasp[:3, 0] = close_axis
    grasp[:3, 2] = -face_normal
    grasp[:3, 1] = np.cross(grasp[:3, 2], grasp[:3, 0])
    thickness = float(p.get("sponge_thickness_m", height_above_table))
    if not np.isfinite(thickness) or not 0.01 <= thickness <= 0.15:
        raise ValueError("sponge thickness must be a finite value between 1 and 15 cm")
    inset = min(p["grasp_inset_m"], thickness - p["table_clearance_m"])
    if inset < 0:
        raise ValueError("insufficient thickness for grasp")
    grasp[:3, 3] = surface - face_normal * inset
    closing_width = max(0.0, grasp_width - p["compression_m"])
    grip = float(np.clip(1.0 - closing_width / p["gripper_max_open_m"], 0.0, 1.0))
    return {"pose": grasp, "surface": surface, "height": height_above_table,
            "width": grasp_width, "grip": grip, "mask": candidates[0], "depth": depth,
            "half_size": half_size, "thickness": thickness, "inset": inset}


def _sponge_face(points, up, reference):
    # Fit the broad upward-facing plane rather than slicing at a single table
    # height. This keeps the grasp centered when the sponge leans on a divider.
    sample = points[np.linspace(0, len(points) - 1, min(800, len(points))).astype(int)]
    rng = np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(96):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b-a, c-a)
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n /= length
        if np.dot(n, up) < 0:
            n = -n
        if np.dot(n, up) < 0.35:
            continue
        inside = np.abs((sample-a) @ n) < 0.004
        count = int(np.sum(inside))
        if count > best_count:
            best, best_count = (a, n), count
    if best is None or best_count < 32:
        raise ValueError("no consistent sponge grasp surface")
    face = points[np.abs((points-best[0]) @ best[1]) < 0.005]
    origin = np.mean(face, axis=0)
    _, _, axes = np.linalg.svd(face-origin, full_matrices=False)
    n = axes[-1]
    if np.dot(n, up) < 0:
        n = -n
    u = reference - n * np.dot(reference,n)
    u /= np.linalg.norm(u)
    basis = np.stack([u,np.cross(n,u)],axis=1)
    xy = (face-origin) @ basis
    rectangle = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
    edges = np.roll(rectangle,-1,axis=0)-rectangle
    short = edges[int(np.argmin(np.linalg.norm(edges,axis=1)))]
    close = basis @ (short/np.linalg.norm(short))
    if np.dot(close,reference)<0:
        close=-close
    along=np.cross(-n,close)
    coordinates=(face-origin) @ np.stack([close,along],axis=1)
    low,high=np.quantile(coordinates,[.01,.99],axis=0)
    center=origin+np.stack([close,along],axis=1) @ ((low+high)/2)
    return center,n,close,(high-low)/2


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



def _place_parameters(p):
    defaults = {"box_clearance_m": 0.04, "placement_margin_m": 0.005,
                "release_gap_m": 0.008,
                "placement_height_tolerance_m": 0.02, "release_seconds": 1.0}
    for name, default in defaults.items():
        p[name] = float(p.get(name, default))
        if not np.isfinite(p[name]) or p[name] <= 0:
            raise ValueError(name + " must be finite and positive")
    return p


def _points(p, depth, mask):
    valid = mask & depth.valid & np.isfinite(depth.depth_m) & (depth.depth_m > 0)
    if np.sum(valid) < 32 or np.sum(valid) < 0.5 * np.sum(mask):
        raise ValueError("insufficient stereo depth on box geometry")
    yy, xx = np.nonzero(valid)
    rays = np.linalg.inv(p["K"]) @ np.stack([xx, yy, np.ones(len(xx))])
    return (p["T_base_camera"][:3, :3] @ (rays * depth.depth_m[valid])).T + p["T_base_camera"][:3, 3]


def _locate_box(robot, p):
    left, right, shot = _view(robot, p)
    width, height = p["image_size"]
    boxes = robot.tools.sam3(left, prompt="box", threshold=0.6).masks
    if len(boxes) != 1 or np.sum(boxes[0]) < 64:
        raise ValueError("expected exactly one confidently segmented box")
    box = boxes[0]
    by, bx = np.nonzero(box)
    region = p.get("compartment_region")
    if region is not None:
        region = np.asarray(region, dtype=float)
        if (region.shape != (4,) or not np.isfinite(region).all()
                or np.any(region < 0) or np.any(region > 1)
                or region[0] >= region[2] or region[1] >= region[3]):
            raise ValueError("compartment_region must be normalized [left, top, right, bottom]")
        x0 = int(min(bx) + region[0] * (max(bx) - min(bx)))
        x1 = int(min(bx) + region[2] * (max(bx) - min(bx)))
        y0 = int(min(by) + region[1] * (max(by) - min(by)))
        y1 = int(min(by) + region[3] * (max(by) - min(by)))
        floor = np.zeros_like(box)
        floor[y0:y1, x0:x1] = box[y0:y1, x0:x1]
        if np.sum(floor) < 64:
            raise ValueError("configured compartment region is not visible in the box")
    else:
        floors = robot.tools.sam3(left, prompt="empty compartment floor", threshold=0.6).masks
        candidates = []
        for mask in floors:
            if np.sum(mask) < 64 or np.mean(box[mask]) < 0.9:
                continue
            yy, xx = np.nonzero(mask)
            # Front means nearest the camera (bottom of the static image); right
            # means image-right. Require the front-right quadrant, never substitute
            # another empty cell when the requested compartment is occupied.
            if np.median(xx) <= (min(bx) + max(bx)) / 2 or np.median(yy) <= (min(by) + max(by)) / 2:
                continue
            score = float(np.median(xx) / width + np.median(yy) / height)
            candidates.append((score, mask))
        if not candidates:
            raise ValueError("front-right compartment has no visible empty floor")
        candidates.sort(key=lambda item: item[0], reverse=True)
        floor = candidates[0][1]
        # The selected floor must reach the front and right edges of the box's
        # image extent; a middle-row cell is not an acceptable fallback.
        fy, fx = np.nonzero(floor)
        if max(fx) < min(bx) + 0.85 * (max(bx) - min(bx)) or max(fy) < min(by) + 0.85 * (max(by) - min(by)):
            raise ValueError("front-right compartment is occupied, occluded, or ambiguous")
        if min(fx) < 2 or min(fy) < 2 or max(fx) >= width - 2 or max(fy) >= height - 2:
            raise ValueError("front-right compartment floor is clipped by the camera")
    depth = shot or robot.tools.foundationstereo_fast(left, right, focal_length_px=float(p["K"][0, 0]), baseline_m=p["baseline_m"])
    eroded = cv2.erode(floor.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    points = _points(p, depth, eroded)
    table = p["table"]["pose"]
    normal, basis = table[:3, 2], table[:3, :2]
    table_top = table[:3, 3] + normal * p["table"]["size"][2] / 2
    heights = (points - table_top) @ normal
    floor_height = float(np.median(heights))
    level = np.abs(heights - floor_height) < 0.008
    if (region is None and np.mean(level) < 0.8) or not -0.01 <= floor_height <= 0.15:
        raise ValueError("compartment floor is not an empty level surface")
    points = points[level]
    if len(points) < 32:
        raise ValueError("insufficient depth to localize the compartment surface")
    planar = (points - table_top) @ basis
    hull = cv2.convexHull(planar.astype(np.float32)).reshape(-1, 2)
    rectangle = cv2.boxPoints(cv2.minAreaRect(hull))
    center_xy = np.mean(rectangle, axis=0)
    edges = np.roll(rectangle, -1, axis=0) - rectangle
    short_edge = edges[int(np.argmin(np.linalg.norm(edges, axis=1)))]
    close_axis = basis @ (short_edge / np.linalg.norm(short_edge))
    radius = float(cv2.pointPolygonTest(hull, tuple(center_xy.tolist()), True))
    center = table_top + basis @ center_xy + normal * floor_height
    box_points = _points(p, depth, box)
    box_heights = (box_points - table_top) @ normal
    rim_height = float(np.quantile(box_heights, 0.95))
    if not floor_height < rim_height < 0.3 or radius <= 0:
        raise ValueError("box rim/floor geometry is inconsistent")
    return {"center": center, "floor_height": floor_height, "rim_height": rim_height,
            "radius": radius, "close_axis": close_axis, "hull": hull, "table_top": table_top, "mask": floor}


def _plan_place(robot, p, target, grasp, start, box, motion):
    side, normal = p["side"], p["table"]["pose"][:3, 2]
    thickness = target.get("thickness", target["height"])
    inset = target.get("inset", float(np.dot(target["surface"]-grasp[:3,3],-grasp[:3,2])))
    release = grasp.copy()
    if p.get("placement_orientation", "flat") == "upright":
        # Approach from the image-right exterior of the tray, with the sponge's
        # long axis vertical. Its width and thickness then fit the compartment.
        right = p["T_base_camera"][:3,0]
        inward = -right + normal * np.dot(right,normal)
        inward /= np.linalg.norm(inward)
        release[:3,1] = normal
        release[:3,2] = inward
        release[:3,0] = np.cross(normal,inward)
        support_extent = target["half_size"][1]
    else:
        close_axis = box["close_axis"].copy()
        if np.dot(close_axis,grasp[:3,0])<0:
            close_axis=-close_axis
        release[:3,0]=close_axis
        release[:3,1]=np.cross(-normal,close_axis)
        release[:3,2]=-normal
        support_extent=thickness/2
    release_center=box["center"]+normal*(support_extent+p["release_gap_m"])
    release[:3,3]=release_center-release[:3,2]*(thickness/2-inset)
    if p.get("check_compartment_fit",True) and not _footprint_inside(p,target,release,box,p["placement_margin_m"]):
        raise ValueError("front-right compartment is too small for the sponge footprint")
    travel_height = box["rim_height"] + max(float(target["half_size"][1]),thickness/2) + p["box_clearance_m"]
    grasp_center=grasp[:3,3]+grasp[:3,2]*(thickness/2-inset)
    travel_height=max(travel_height,float(np.dot(grasp_center-box["table_top"],normal))+p["lift_m"])
    raised=grasp.copy()
    raised[:3,3]+=normal*(travel_height-float(np.dot(grasp_center-box["table_top"],normal)))
    above=release.copy()
    above[:3,3]+=normal*(travel_height-float(np.dot(release_center-box["table_top"],normal)))
    plans = []
    for pose, stage in ((raised, "lift"), (above, "lift"), (release, "descent"), (above, "lift")):
        plan = robot.planning.cartesian_path(side, pose, start=start, tool=p["T_flange_tcp"], **_stage_motion(motion, p, stage))
        plans.append(plan)
        start = plan.waypoints[-1]
    return plans



def _footprint_inside(p, target, pose, box, margin):
    basis = p["table"]["pose"][:3, :2]
    half = target["half_size"] + margin
    inset = target.get("inset", p["grasp_inset_m"])
    thickness = target.get("thickness", target.get("height", 2*half[0]))
    for x, y in ((-1,-1), (-1,1), (1,-1), (1,1)):
        for z in (-inset-margin, thickness-inset+margin):
            corner = pose[:3,3]+x*half[0]*pose[:3,0]+y*half[1]*pose[:3,1]+z*pose[:3,2]
            xy = (corner-box["table_top"]) @ basis
            if cv2.pointPolygonTest(box["hull"],tuple(xy.tolist()),True)<0:
                return False
    return True


def _verify_lift(robot, p, target):
    observed = _locate(robot, p, lifted=True, observation_only=True)
    basis = p["table"]["pose"][:3, :2]
    planar_shift = np.linalg.norm((observed["surface"] - target["surface"]) @ basis)
    # A cropped top surface has a biased centroid. Allow it to move within the
    # already measured sponge extent, while rejecting a different orange object.
    extent = float(np.linalg.norm(target["half_size"])) + 0.03
    if (observed["height"] - target["height"] < 0.5 * p["lift_m"]
            or planar_shift > extent):
        raise ValueError("vision did not verify that the sponge lifted off the table")
    return observed


def _verify_placement(robot, p, target, box):
    observed = _locate(robot, {**p, "sponge_thickness_m": target.get("thickness", target["height"])}, lifted=True,
                       observation_only=(p.get("placement_orientation", "flat") == "upright"
                                         or not p.get("check_compartment_fit", True)))
    if p.get("placement_orientation", "flat") == "upright":
        points = observed["points"]
        xy = (np.median(points,axis=0)-box["table_top"]) @ p["table"]["pose"][:3,:2]
        heights = (points-box["table_top"]) @ p["table"]["pose"][:3,2]
        bottom,top = np.quantile(heights,[.03,.97])
        inside=cv2.pointPolygonTest(box["hull"],tuple(xy.tolist()),True)>=0
        expected_top=box["floor_height"]+2*target["half_size"][1]
        if (not inside or abs(bottom-box["floor_height"])>0.03
                or abs(top-expected_top)>0.035):
            raise ValueError("vision did not verify the upright sponge resting in the front-right compartment")
        return observed
    expected_height = box["floor_height"] + target.get("thickness", target["height"])
    if p.get("check_compartment_fit", True):
        inside = _footprint_inside(p, observed, observed["pose"], box, 0.0)
    else:
        xy = (observed["surface"] - box["table_top"]) @ p["table"]["pose"][:3, :2]
        inside = cv2.pointPolygonTest(box["hull"], tuple(xy.tolist()), True) >= 0
    if (not inside
            or abs(observed["height"] - expected_height) > p["placement_height_tolerance_m"]):
        raise ValueError("vision did not verify the sponge inside the front-right compartment")
    return observed


def run(robot):
    p = _place_parameters(_parameters(robot))
    side, normal = p["side"], p["table"]["pose"][:3, 2]
    result = {"status": "perceiving", "compartment": "front_right"}
    robot.results["sponge_to_box"] = result
    target = _locate(robot, p)
    box = _locate_box(robot, p)
    motion = {"obstacles": [], "check_collisions": False,
              "max_velocity": p["max_velocity"], "max_acceleration": p["max_acceleration"]}
    grasp, approach, descent, lift = _plan_pick(robot, p, target, motion)
    # Preflight includes the complete pick, transfer, place and retreat sequence.
    _plan_place(robot, p, target, grasp, lift.waypoints[-1], box, motion)
    result.update(status="approaching", box_center_base=box["center"].tolist())
    yield from _hold(robot, side, approach.waypoints[0], 0.0, 1.0)
    yield from _follow(robot, p, approach, 0.0)
    fresh = _locate(robot, p)
    fresh_box = _locate_box(robot, p)
    box, target = fresh_box, fresh
    fresh_grasp = target["pose"].copy()
    if np.dot(fresh_grasp[:3, 0], grasp[:3, 0]) < 0:
        fresh_grasp[:3, :2] *= -1
    lift_pose = fresh_grasp.copy()
    lift_pose[:3, 3] += normal * p["lift_m"]
    descent = robot.planning.cartesian_path(side, fresh_grasp, start=robot.q(side), tool=p["T_flange_tcp"], **_stage_motion(motion, p, "descent"))
    lift = robot.planning.cartesian_path(side, lift_pose, start=descent.waypoints[-1], tool=p["T_flange_tcp"], **_stage_motion(motion, p, "lift"))
    _plan_place(robot, p, target, fresh_grasp, lift.waypoints[-1], box, motion)
    grip = target["grip"]
    result["status"] = "descending"
    yield from _follow(robot, p, descent, 0.0)
    result["status"] = "closing"
    for i in range(robot.steps(1.0)):
        yield robot.action({side: descent.waypoints[-1]}, gripper=grip * (i + 1) / robot.steps(1.0))
    yield from _hold(robot, side, descent.waypoints[-1], grip, 0.5)
    result["status"] = "lifting"
    yield from _follow(robot, p, lift, grip)
    yield from _hold(robot, side, lift.waypoints[-1], grip, 0.5)
    result["status"] = "lift_unverified"
    lifted = _verify_lift(robot, p, target)
    result.update(status="lift_verified", lift_observed_m=lifted["height"] - target["height"],
                  lift_view_clipped=lifted["clipped"])
    fresh_box = _locate_box(robot, p)
    box = fresh_box
    raise_plan, transfer, lower, retreat = _plan_place(robot, p, target, fresh_grasp, robot.q(side), box, motion)
    result["status"] = "transferring"
    yield from _follow(robot, p, raise_plan, grip)
    yield from _follow(robot, p, transfer, grip)
    result["status"] = "placing"
    yield from _follow(robot, p, lower, grip)
    result["status"] = "releasing"
    for i in range(robot.steps(p["release_seconds"])):
        yield robot.action({side: lower.waypoints[-1]}, gripper=grip * (1 - (i + 1) / robot.steps(p["release_seconds"])))
    yield from _hold(robot, side, lower.waypoints[-1], 0.0, 0.5)
    result["status"] = "retreating"
    yield from _follow(robot, p, retreat, 0.0)
    yield from _hold(robot, side, retreat.waypoints[-1], 0.0, 0.5)
    result["status"] = "placement_unverified"
    placed = _verify_placement(robot, p, target, box)
    result.update(status="placement_verified", sponge_surface_base=placed["surface"].tolist())
