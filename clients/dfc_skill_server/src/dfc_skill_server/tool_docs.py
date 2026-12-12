"""Public sandbox reference. Collect in the pinned worker, never from a caller-supplied path."""

from functools import lru_cache
import inspect


def reference():
    from .inspection_tools import InspectionTools
    from dfc_policy_client import Streams
    from dual_flexiv_control.policy.code import ArmView, Robot, SkillLibrary
    from dual_flexiv_control.tools import FastFoundationStereo, FoundationStereo, SAM3
    from dual_flexiv_control.tools.kinematics import ArmKinematics, RobotKinematics
    from dual_flexiv_control.tools import planning

    topics = {}

    def signature(fn):
        sig = inspect.signature(fn)
        return str(sig.replace(parameters=list(sig.parameters.values())[1:]))

    def group(prefix, cls, *, skip=(), forwarded=None):
        members = []
        for name, member in vars(cls).items():
            if name.startswith("_") or name in skip:
                continue
            if not (inspect.isfunction(member) or isinstance(member, property)):
                continue
            key = f"{prefix}.{name}"
            item = {"signature": key + (signature(member) if inspect.isfunction(member) else ""),
                    "doc": inspect.getdoc(member) or ""}
            target = (forwarded or {}).get(name)
            if target:
                item["parameters"] = signature(target)
                item["details"] = inspect.getdoc(target) or ""
            topics[key] = item
            members.append(key)
        topics[prefix] = {"doc": inspect.getdoc(cls) or "", "members": members}

    group("robot", Robot, skip={"seed_target"})
    group("robot.arm()", ArmView)
    group("robot.kinematics", RobotKinematics, forwarded={
        name: getattr(ArmKinematics, name) for name in
        ("fk", "jacobian", "ik", "nearest_ik", "configuration", "same_configuration", "sweep")})
    paths = {"joint_path": planning.JointPlanner.plan, "cartesian_path": planning.JointPlanner.cartesian}
    if hasattr(planning, "BimanualPlan"):
        paths["bimanual_path"] = planning.JointPlanner.bimanual
        group("BimanualPlan", planning.BimanualPlan)
    group("robot.planning", planning.RobotPlanning, forwarded=paths)
    group("JointPlan", planning.JointPlan)
    group("streams", Streams, skip={"open", "close"})
    group("skills", SkillLibrary, skip={"add_source"})
    perception = {"sam3": SAM3, "foundationstereo": FoundationStereo,
                  "foundationstereo_fast": FastFoundationStereo}
    topics["robot.tools"] = {"members": [f"robot.tools.{name}" for name in perception],
                            "doc": "Perception clients for executing skills. Offline checks have no endpoints."}
    topics["tools"] = {"members": [f"tools.{name}" for name in perception],
                       "doc": "Read-only perception in inspect(code=...). Use uint8 RGB arrays "
                              "up to 1280x720. For grayscale IR use np.repeat(ir[..., None], 3, axis=2). "
                              "For published metric depth use streams.image('cam/static/depth')."}
    for name, cls in perception.items():
        key = f"robot.tools.{name}"
        topics[key] = {
            "signature": key + signature(cls.__call__), "doc": inspect.getdoc(cls) or "",
            "returns": ("masks (N,H,W) bool, boxes (N,4) xyxy pixels, scores (N,)"
                        if name == "sam3" else "disparity (H,W) pixels, valid (H,W), depth_m or None"),
        }
        topics[f"tools.{name}"] = {**topics[key], "signature": f"tools.{name}" + signature(
            getattr(InspectionTools, name))}
    topics["robot"]["members"].append("robot.tools")
    return topics


@lru_cache(maxsize=4)
def _topics(image):
    from dual_flexiv_control.sandbox import offline

    return offline(image, {}, "docs", 20)["topics"]


def lookup(image, topic=""):
    topics = _topics(image)
    if not topic:
        return {"ok": True, "topics": [k for k, v in topics.items() if "members" in v]}
    if topic not in topics:
        return {"ok": False, "error": "unknown documentation topic", "topics": sorted(topics)}
    return {"ok": True, "topic": topic, **topics[topic]}
