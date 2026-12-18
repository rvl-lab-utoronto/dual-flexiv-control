"""Build read-only API snippets from the same files about to become worker bytecode.

This runs only in the Docker build stage. The runtime indexes a fixed dictionary
by topic. It never resolves a caller-provided Python object, module or filename.
"""

import ast
import inspect
import json
from collections import defaultdict
from pathlib import Path
from textwrap import dedent

from dfc_policy_client.ring import RingReader, Samples
from dfc_policy_client.streams import Streams
from dfc_skill_server.inspection_tools import InspectionTools, _shape
from dfc_skill_server.shared import _DepthView, _MappedStreams
from dfc_skill_server.tool_docs import reference

from dual_flexiv_control import camera_geometry
from dual_flexiv_control.policy.code import ArmView, ReadOnlyRobot, Robot
from dual_flexiv_control.policy.flexiv_model import FlexivModel
from dual_flexiv_control.real2sim import dynamics, manipulation, registration, urdf_dynamics
from dual_flexiv_control.tools import (
    curve,
    geometry,
    gpu_planning,
    molmo,
    kinematics,
    mesh_collision,
    perception,
    planning,
    rig_model,
)


def build():
    bindings = {}
    reference(bindings=bindings)
    items = {name: member for name, (member, _) in bindings.items()}
    forwarded = {}
    for name, (_, target) in bindings.items():
        if target is not None:
            items[target.__qualname__] = target
            forwarded[name] = target.__qualname__

    # Only these additional helpers are browsable. Do not include program or
    # skill loaders, policies, the transport, or access to host configuration.
    def methods(cls, names, prefix=None):
        for name in names.split():
            items[f"{prefix or cls.__name__}.{name}"] = getattr(cls, name)

    methods(Robot, "__init__ _observe _stream_call _camera_models _repeat", "robot")
    methods(ReadOnlyRobot, "__init__", "ReadOnlyRobot")
    methods(FlexivModel, "_measured", "robot.model")
    methods(ArmView, "__init__", "robot.arm()")
    methods(kinematics.RobotKinematics, "_q", "robot.kinematics")
    methods(kinematics.ArmKinematics, "__init__ _build_pinocchio _data _ik_state _tool frame_id "
            "_in_base validate_q link_poses _tcp_jacobian")
    methods(planning.RobotPlanning, "__init__ _call _scene _world _bimanual_rig _rig _other_sides _tool_at",
            "robot.planning")
    methods(planning.JointPlanner, "__init__ _search _detour _cartesian_prefix")
    methods(planning.JointPlan, "_sample_continuous _sample_segments")
    methods(mesh_collision.ArmCollisionWorld, "__init__ _result valid motion_clear coverage")
    methods(mesh_collision.RigCollision, "__init__ _reach_table _activate set_boxes set_q _vector "
            "_collide _report check motion_clear _inflate coverage")
    methods(camera_geometry.CameraModel, "intrinsics pose view on_arm")
    methods(InspectionTools, "_call _stereo", "tools")
    for prefix in ("tools", "robot.tools"):
        methods(perception.SAM3, "_result", f"{prefix}.sam3")
        methods(gpu_planning.CuRobo, "_request", f"{prefix}.curobo")
    methods(Streams, "_newest _reader", "streams")
    methods(_MappedStreams, "_entry", "streams")
    methods(_DepthView, "_name age_s read")
    methods(RingReader, "write_count last latest timestamps _empty")

    for module, names in (
        (curve, "_skeleton _chains _trace _curve_frame _axis _distances _resample _centerline _follow"),
        (geometry, "_cloud _length _unit _orient _frame _box_data _intrinsics _partition"),
        (gpu_planning, "_pose _finite _boxes _path _valid"),
        (molmo, "_pixel"),
        (kinematics, "IKGoal IKResult Joint vector transform _skew _origin"),
        (planning, ("_box _positive _collision_error _toppra_rows _PathAdapter _PathLimits flange_sigma_min _samples_clear "
                    "_split_arms _arm_pair _cartesian_scene_factory")),
        (mesh_collision, ("rig_for_scene Tool tool_parts tool_vertices tool_points _tool_vertices "
                          "_tool_halfspaces _vertices _apply _hull _convex _box_vertices _prefixed")),
        (rig_model, "base_in_mount camera_boxes mount_boxes"),
        (perception, "rgb_image segmentation_inputs stereo_inputs SegmentationResult StereoResult"),
        (camera_geometry, "_matrix cameras_from back_project transform_points"),
    ):
        for name in names.split():
            prefix = module.__name__.split(".")[-1]
            items[name if name[0].isupper() else f"{prefix}.{name}"] = getattr(module, name)
    items.update({"Samples": Samples, "tools._shape": _shape})
    items.update({"simulate": manipulation.Simulation, "simulate.dynamics": manipulation.Manipulation,
                  "simulate.ArmDynamics": dynamics.ArmDynamics, "simulate.UrdfDynamics": urdf_dynamics.UrdfDynamics,
                  "simulate._pad_wrench": manipulation._pad_wrench,
                  "simulate.controller_world_from_base": dynamics.controller_world_from_base,
                  "simulate.detect_blocks": registration.detect_blocks, "simulate._separate": registration._separate,
                  "simulate._model": manipulation._model, "simulate._pad_pose": manipulation._pad_pose})

    # Link only to other approved snippets. Include the implementing method's
    # dependencies when the public API is a thin wrapper.
    by_name = defaultdict(set)
    for topic in items:
        owner, _, name = topic.rpartition(".")
        if name != "__init__":
            by_name[name].add(topic)
        elif owner[0].isupper():
            by_name[owner].add(topic)
    links = {
        "simulate": {"simulate.dynamics", "simulate.detect_blocks"},
        "robot.kinematics": {"ArmKinematics.__init__"},
        "robot.camera_model": {"camera_geometry.cameras_from", "ArmKinematics.fk"},
        "robot.stream": {"_DepthView.read"},
        "robot.stream_age": {"_DepthView.age_s"},
        "streams.last": {"RingReader.last", "Samples"},
        "streams.latest": {"RingReader.latest", "Samples"},
        "streams.timestamps": {"RingReader.timestamps"},
        "robot.planning.joint_path": {"robot.planning._world"},
        "robot.planning.cartesian_path": {"robot.planning._world"},
        "robot.planning.bimanual_path": {"robot.planning._bimanual_rig"},
        "robot.planning._world": {"robot.planning._rig"},
        "robot.planning._rig": {"mesh_collision.rig_for_scene"},
        "JointPlanner.plan": {"JointPlan.sample"},
        "JointPlanner.cartesian": {"JointPlan.sample"},
        "JointPlanner.bimanual": {"BimanualPlan.actions"},
    }
    index = {}
    for topic, member in items.items():
        fn = member.fget if isinstance(member, property) else member
        related = set(links.get(topic, ()))
        if topic.startswith("ArmKinematics."):
            related.add("ArmKinematics.__init__")
        source = dedent(inspect.getsource(fn))
        owner = topic.rpartition(".")[0]
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call):
                continue
            call = node.func
            if isinstance(call, ast.Name):
                related.update(by_name.get(call.id, ()))
            if isinstance(call, ast.Attribute):
                local = f"{owner}.{call.attr}"
                if isinstance(call.value, ast.Name) and call.value.id == "self" and local in items:
                    related.add(local)
                elif len(by_name[call.attr]) == 1:
                    related.update(by_name[call.attr])
        related.discard(topic)
        index[topic] = {"source": source, "related": sorted(related)}
    for topic, target in forwarded.items():
        index[topic]["implementation"] = target
        related = {target, *index[topic]["related"], *index[target]["related"]}
        index[topic]["related"] = sorted(related - {topic})
    for item in index.values():
        if not index.keys() >= set(item["related"]):
            raise ValueError("unknown helper in API source index")
    return index


if __name__ == "__main__":
    directory = Path("dual_flexiv_control/tools/_reference")
    directory.mkdir(exist_ok=True)
    (directory / "_api_sources.json").write_text(json.dumps(build(), sort_keys=True))
