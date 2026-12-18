"""Bind public Python help to the RDK declarations used by the host.

The documentation is data. No SDK imports, remote queries, or native method
dispatch occur here. See scripts/build_rdk_docs.py for the pinned source.
"""

import json
from pathlib import Path


CATALOG = Path(__file__).with_name("rdk_reference.json")
LICENSE = Path(__file__).with_name("LICENSE.flexiv-rdk")

_STATE = ("Robot.states",)
_GRIP = ("Gripper.states",)
_LIMITS = ("Robot.info", "RobotInfo.q_min", "RobotInfo.q_max")
_STATUS = ("Robot.operational_status", "OperationalStatus", "Robot.estop_released",
           "Robot.operational", "Robot.mode", "Mode")

# Include the name translation between shared memory and the SDK. Timestamps
# on Samples are host times. The robot's clock has its own two-component ring.
SIGNALS = {
    key: (*_STATE, f"RobotStates.{key}") for key in (
        "q", "theta", "dq", "dtheta", "tau", "tau_des", "tau_dot", "tau_ext",
        "tau_interact", "temperature", "flange_pose", "ft_sensor_raw")
}
SIGNALS.update({
    "robot_timestamp": (*_STATE, "RobotStates.timestamp"),
    "eef": (*_STATE, "RobotStates.tcp_pose"),
    "eef_vel": (*_STATE, "RobotStates.tcp_vel"),
    "wrench": (*_STATE, "RobotStates.ext_wrench_in_world", "RobotStates.ext_wrench_in_tcp"),
    **{f"wrench_{frame}": (*_STATE, f"RobotStates.ext_wrench_in_{frame}")
       for frame in ("tcp", "world", "tcp_raw", "world_raw")},
    "gripper": (*_GRIP, "GripperStates.width", "GripperStates.force", "GripperStates.is_moving"),
    "joint_limits": _LIMITS,
    "status": _STATUS,
})

_GAINS = ("Robot.SetJointImpedance", "Robot.SetCartesianImpedance",
          "Robot.info", "RobotInfo.K_q_nom", "RobotInfo.K_x_nom")
_GRIPPER = ("Gripper.Move", "Gripper.params", "GripperParams.min_width", "GripperParams.max_width",
            "GripperParams.min_vel", "GripperParams.max_vel", "GripperParams.min_force",
            "GripperParams.max_force")
_FORCE = ("Robot.SendCartesianMotionForce", "Robot.SetForceControlAxis", "Robot.SetForceControlFrame",
          "CoordType", "Robot.SetMaxContactWrench", "Robot.SetPassiveForceControl")
_JOINT = ("Robot.SendJointPosition",)
_MODEL = ("Model.Update", "Model.g", "Model.c", "Model.M", "Model.C",
          "Model.J", "Model.dJ", "Model.T", "Model.link_names")
_STREAMS = (*_STATE, *_GRIP, "Robot.info", "Robot.operational_status", "Robot.estop_released",
            "Robot.operational", "Robot.mode")

TOOLS = {
    "robot.switch_controller": ("Robot.SwitchMode", "Robot.Stop", *_GAINS, *_FORCE, *_JOINT,
                                *_STATE, "RobotStates.tcp_pose", "RobotStates.q"),
    "robot.set_control_coefficients": _GAINS,
    "robot.set_wrench": _FORCE,
    "robot.set_grip_force": _GRIPPER,
    "robot.q": SIGNALS["q"],
    "robot.wrench": SIGNALS["wrench_world"],
    "robot.gripper_width": (*_GRIP, "GripperStates.width"),
    "robot.grip_force": (*_GRIP, "GripperStates.force"),
    "robot.model": ("Model.Model",),
    "robot.model.studio": ("Model.Model", "Model.Reload"),
    "robot.model.link_names": ("Model.link_names",),
    "robot.model.evaluate": _MODEL,
    "robot.model.gravity": ("Model.Update", "Model.g"),
    "robot.model.mass_matrix": ("Model.Update", "Model.M"),
    "robot.model.jacobian": ("Model.Update", "Model.link_names", "Model.J"),
    "robot.model.transform": ("Model.Update", "Model.link_names", "Model.T"),
    "simulate": _MODEL,
}
for name in ("action", "hold", "hold_home"):
    TOOLS[f"robot.{name}"] = (*_JOINT, "Robot.SendCartesianMotionForce", *_GRIPPER)
for prefix in ("streams", "robot.sensors"):
    for name in ("last", "latest", "value"):
        TOOLS[f"{prefix}.{name}"] = _STREAMS


def symbols():
    return {name for group in (TOOLS, SIGNALS) for names in group.values() for name in names}


def _catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    if data["entries"].keys() != symbols():
        raise ValueError("RDK reference and public bindings differ. Run scripts/build_rdk_docs.py")
    return data


def add_topics(topics):
    """Attach the full entry to each tool and index the same text by native name."""
    data = _catalog()
    entries = data.pop("entries")
    topics["rdk"] = {
        **data,
        "doc": ("Official Flexiv RDK reference for the hardware backend. Native symbols are "
                "documentation only. Use the Python API, its units, supported modes and tighter "
                "limits. See rdk.signals for stream names. Simulation may use other backends."),
        "members": ["rdk.signals", *(f"rdk.{k}" for k in entries)],
    }
    for symbol, entry in entries.items():
        topics[f"rdk.{symbol}"] = {**data, **entry}
    topics["rdk.signals"] = {
        "doc": ("Hardware sensor fields for <side>/<signal>. The wrench alias follows the "
                "configured frame. Status contains operational status, inverted estop_released, "
                "DFC control active, operational, and mode. Host sample timestamps are monotonic. "
                "Read robot_timestamp for the controller clock."),
        "members": [f"rdk.signals.{signal}" for signal in SIGNALS],
    }
    for signal, names in SIGNALS.items():
        topics[f"rdk.signals.{signal}"] = {"doc": f"Hardware fields for <side>/{signal}.",
                                          "rdk": _section(data, entries, names)}
    for key, names in TOOLS.items():
        topics[key]["rdk"] = _section(data, entries, names)
    for group in ("robot.sensors", "streams"):
        topics[group]["doc"] += " See docs(topic='rdk.signals') for the official sensor fields."
        for method in ("last", "latest", "value"):
            topics[f"{group}.{method}"]["signals"] = "rdk.signals"


def _section(data, entries, names):
    return {**data, "entries": {name: entries[name] for name in names}}


def appendix(*, joint_only=False):
    """Deduplicated native help for agents that receive a single text reference."""
    data = _catalog()
    entries = data["entries"]
    if joint_only:
        # The older program server sends joint and gripper targets only.
        mapping = {k: TOOLS[k] for k in ("robot.q", "robot.wrench")}
        for method in ("action", "hold", "hold_home"):
            mapping[f"robot.{method}"] = (*_JOINT, *_GRIPPER)
    else:
        mapping = {k: v for k, v in TOOLS.items() if k != "simulate"}
        mapping.update({f"<side>/{k}": v for k, v in SIGNALS.items()})
    parts = [
        f"### Official Flexiv RDK {data['version']} reference ({data['revision']})",
        data["notice"],
        "Use the Python wrappers and their limits. Native declarations below are reference only.",
        ("This program server sends joint positions and gripper opening commands only. "
         "Controller switching, grip force caps and model queries require the skill service." if joint_only else
         "Studio queries share robot.model methods. Arm views forward robot methods."),
    ]
    for topic, names in mapping.items():
        parts.append(f"{topic} → {', '.join(names)}")
    for name in dict.fromkeys(name for names in mapping.values() for name in names):
        item = entries[name]
        parts.append(f"#### {name}\n{item['url']}\n{item['signature']}\n{item['doc']}")
    return "\n".join(parts)
