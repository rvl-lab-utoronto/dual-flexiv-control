"""Public sandbox reference. Collect in the pinned worker, never from a caller-supplied path."""

import inspect
import json
import logging
import re
from functools import lru_cache
from pathlib import Path


def reference(*, bindings=None):
    """Optionally collect the same public callables for the image's source index."""
    from dfc_policy_client import Streams

    from dual_flexiv_control.policy.code import ArmView, ReadOnlyRobot, Robot, SkillLibrary
    from dual_flexiv_control.policy.flexiv_model import FlexivModel
    from dual_flexiv_control.policy.rdk_docs import add_topics
    from dual_flexiv_control.tools import (
        GPU_CLIENTS,
        SAM3,
        FastFoundationStereo,
        FoundationStereo,
        planning,
    )
    from dual_flexiv_control.tools.curve import RobotCurve
    from dual_flexiv_control.tools.geometry import RobotGeometry
    from dual_flexiv_control.tools.kinematics import ArmKinematics, RobotKinematics

    from .inspection_tools import InspectionTools
    from .shared import _MappedStreams

    topics = {}

    def signature(fn):
        sig = inspect.signature(fn)
        return str(sig.replace(parameters=list(sig.parameters.values())[1:]))

    def group(prefix, cls, *, skip=(), forwarded=None):
        members = []
        attributes = {**vars(ReadOnlyRobot), **vars(Robot)} if cls is Robot else vars(cls)
        for name, member in attributes.items():
            if name.startswith("_") or name in skip:
                continue
            if not (inspect.isfunction(member) or isinstance(member, property)):
                continue
            key = f"{prefix}.{name}"
            if cls is Streams:
                member = getattr(_MappedStreams, name)
            item = {"signature": key + (signature(member) if inspect.isfunction(member) else ""),
                    "doc": inspect.getdoc(member) or ""}
            target = (forwarded or {}).get(name)
            if bindings is not None:
                bindings[key] = (member, target)
            if target:
                item["parameters"] = signature(target)
                item["details"] = inspect.getdoc(target) or ""
            topics[key] = item
            members.append(key)
        topics[prefix] = {"doc": inspect.getdoc(cls) or "", "members": members}

    group("robot", Robot, skip={"seed_target"})
    topics["robot"]["doc"] += (
        " Inspection has the same read-only methods, including robot.sensors, robot.model, robot.model.studio, "
        "robot.curve, robot.geometry, robot.kinematics, robot.planning and robot.tools. Actions require run(robot).")
    group("robot.curve", RobotCurve)
    group("robot.geometry", RobotGeometry)
    group("robot.model", FlexivModel)
    group("robot.sensors", Streams, skip={"open", "close"})
    topics["robot.sensors"]["doc"] = inspect.getdoc(ReadOnlyRobot.sensors)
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
                            "doc": "Perception in inspect and run(robot). Offline checks have no endpoints."}
    topics["tools"] = {"members": [f"tools.{name}" for name in perception],
                       "doc": "Read-only perception in inspect(code=...). Use uint8 RGB arrays "
                              "up to 1280x720. For grayscale IR use np.repeat(ir[..., None], 3, axis=2). "
                              "For published metric depth use streams.image('cam/static/depth')."}
    for name, cls in perception.items():
        key = f"robot.tools.{name}"
        proxy = cls.__call__ if name == "sam3" else getattr(InspectionTools, name)
        if bindings is not None:
            bindings[key] = (cls.__call__, None)
            bindings[f"tools.{name}"] = (proxy, None)
        topics[key] = {
            "signature": key + signature(cls.__call__), "doc": inspect.getdoc(cls) or "",
            "returns": ("masks (N,H,W) bool, boxes (N,4) xyxy pixels, scores (N,)"
                        if name == "sam3" else "disparity (H,W) pixels, valid (H,W), depth_m or None"),
        }
        topics[f"tools.{name}"] = {**topics[key], "signature": f"tools.{name}" + signature(proxy)}
    for prefix in ("robot.tools", "tools"):
        for name, cls in {"sam3": SAM3, **GPU_CLIENTS}.items():
            key = f"{prefix}.{name}"
            original = topics.get(key, {})
            group(key, cls)
            topics[key].update(original)
            if name != "sam3":
                topics[key]["signature"] = key + signature(cls.__call__)
                topics[prefix]["members"].append(key)
        topics[prefix]["doc"] += (
            " Expand sam3 for point, box and video tracking. Molmo answers visual questions. "
            "cuRobo and cuTAMP return offline proposals for a configured arm, without motion authority.")
    topics["robot"]["members"].append("robot.tools")
    topics["simulate"] = {
        "signature": "simulate(choice=None, source=None, blocks=None, rows=10000, simulation=None, revision=None)",
        "doc": "Select a saved simulation by name and optional revision. See simulation_project. "
               "On Jenga profiles, omit simulation for the built-in Jenga preview described below. "
               "Omit choice and source to preview a fresh registration. "
               "Inspect the numbered overlay. Supply blocks to replace the entire scene, including "
               "any stacked or held blocks, as [u, v, centre height above tabletop, long-axis yaw] "
               "in metres and radians, or [u, v, centre height, qw, qx, qy, qz] with a unit quaternion. "
               "Run one named skill OR a draft run(robot). "
               "initial and final use the same order and frame. peak_shift_mm is 3D translation. "
               "pinch_s counts two-pad contact, not grasp success. Images and depth stay frozen, "
               "while robot.wrench, robot.grip_force and robot.sensors provide simulated feedback "
               "including tau, tau_ext and ft_sensor_raw. robot.model uses the same dynamics as the "
               "trial. See simulation.dynamics per arm for flexiv_studio (preferred), flexiv_rdk "
               "or rizon_urdf. Use robot.model.studio to require the virtual RDK model explicitly. "
               "Only pads, blocks and table interact. Forces are ideal estimates without bias or "
               "temperature drift. Controller requests are validated, but this preview follows "
               "joint targets without simulating force control or gain changes. "
               "No motion or execution approval.",
    }
    topics["simulation_project"] = {
        "signature": "simulator.py: build(rig, obs, held, blocks, sensors)",
        "doc": "A saved simulation runs offline in a fresh isolated worker. Its Python, assets, "
               "metrics and images are untrusted. Use relative imports (from .module import ...) "
               "and Path(__file__).with_name('scene.json') for sibling files. "
               "build receives the rig, a mutable observation snapshot, held targets including "
               "held['q'][side], optional block poses, and a SimSensors writer. Return an object "
               "with advance(commands, robot, obs) and metrics(). Initialize observation.state "
               "and any simulated feedback in build. Every advance is 1/rig.rate_hz seconds. "
               "Use commands[side][rig.layout.field(side)] and commands[side]['gripper'] for "
               "targets. Set obs['observation.state'] = rig.pack_q(q_by_side) and update "
               "obs['observation.wrench.' + side] etc. for the next tick. Publish simulated "
               "streams via sensors.append({'right/q': q, ...}) once at reset and per tick, "
               "keeping the same left/ or right/ signal names and finite 1D shapes (1 to 14). "
               "Optional query(side, request) serves robot.model locally. No external model RPC. "
               "metrics() returns a small JSON dictionary, optionally image() returns HxWx3 uint8 "
               "RGB. Omit choice and source for a zero-step preview. Trials never authorize motion.",
    }
    add_topics(topics)

    # These views forward to the very same public methods. Keep their Python
    # signatures, native reference and source bindings in sync with the originals.
    def alias(group, original):
        key = group + "." + original.rsplit(".", 1)[1]
        item = topics[original]
        if key in topics:
            # ArmView has its own action and hold implementations.
            topics[key]["rdk"] = item["rdk"]
            return
        topics[key] = {**item, "signature": item["signature"].replace(original, key, 1)}
        topics[group].setdefault("members", []).append(key)
        if bindings is not None:
            bindings[key] = bindings[original]

    for key in topics["robot.model"]["members"]:
        if key != "robot.model.studio":
            alias("robot.model.studio", key)
    for key in topics["robot"]["members"]:
        if "rdk" in topics[key] and "members" not in topics[key]:
            alias("robot.arm()", key)
    return topics


def worker_reference():
    """Return only build-time snippets from this image, before loading any skills."""
    from dual_flexiv_control import tools

    index = Path(tools.__file__).with_name("_reference") / "_api_sources.json"
    return {"topics": reference(), "sources": json.loads(index.read_text()) if index.exists() else {}}


@lru_cache(maxsize=4)
def _reference(image):
    from dual_flexiv_control.sandbox import offline

    return offline(image, {}, "docs", 20)


def _capabilities(image):
    try:
        return _reference(image)
    except (OSError, RuntimeError, TimeoutError, ValueError):
        logging.getLogger(__name__).warning("Worker API reference unavailable", exc_info=True)
        return {}


def source_available(image):
    """Older images only provide documentation. Never substitute host source."""
    return bool(_capabilities(image).get("sources"))


def simulation_available(image):
    return "simulate" in _capabilities(image).get("topics", {})


def project_available(image):
    return "simulation_project" in _capabilities(image).get("topics", {})


def project_image(image):
    """Image digest from the same local probe that advertised simulation support."""
    return _reference(image)["image_id"]


def lookup_source(image, topic):
    """An exact index lookup. A topic is never interpreted as a path or expression."""
    bundle = _reference(image)
    sources = bundle.get("sources", {})
    if not isinstance(topic, str) or topic not in sources:
        return {"ok": False, "error": "Unknown source topic. Use docs or a related topic."}
    item = sources[topic]
    result = {"ok": True, "topic": topic, "image_id": bundle["image_id"],
              "source": item["source"], "related": list(item["related"])}
    if target := item.get("implementation"):
        result["implementation"] = {"topic": target, "source": sources[target]["source"]}
    return result


def lookup(image, topic=""):
    topics = _reference(image)["topics"]
    if not topic:
        return {"ok": True, "topics": [k for k, v in topics.items()
                                      if "members" in v or k in ("simulate", "simulation_project")]}
    if topic not in topics:
        return {"ok": False, "error": "unknown documentation topic", "topics": sorted(topics)}
    from dual_flexiv_control.tools.declarations import topic_declaration

    result = {"ok": True, "topic": topic, **topics[topic]}
    # Pre-declaration images listed the __call__ aliases as groups only.
    alias = {"molmo": "query", "curobo": "plan_to_pose", "cutamp": "plan"}.get(topic.rsplit(".", 1)[-1])
    if alias and "signature" not in result:
        method = f"{topic}.{alias}"
        if method in topics:
            result["signature"] = topics[method]["signature"].replace(method, topic, 1)
    if declaration := topic_declaration(topic, result):
        result.update(declaration=declaration, declaration_origin="sdk")
    return result


def review_reference(image):
    """Snapshot public lookups for offline reviewers, including the isolated API client."""
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        return {}
    bundle = _capabilities(image)
    if bundle.get("image_id") != image:
        return {}
    # Keep this index local. The reviewer only sees the topic it requests.
    index = {}
    if topics := bundle.get("topics"):
        index["docs"] = {topic: lookup(image, topic) for topic in ("", *topics)}
    if sources := bundle.get("sources"):
        index["source"] = {topic: lookup_source(image, topic) for topic in sources}
    return index
