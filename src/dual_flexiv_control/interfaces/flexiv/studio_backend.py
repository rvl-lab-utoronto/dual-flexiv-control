"""RDK dynamics for a disposable Elements Studio Rizon 4s simulator.

Only the isolated service process loads the SDK. During initialization it
temporarily mounts each GN01 on the simulated controller to snapshot two
independent models. Requests can only evaluate those local models.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ...real2sim.dynamics import controller_world_from_base
from ...real2sim.urdf_dynamics import STUDIO_SERIALS, gn01_inertia, gn01_tcp
from .models import FlexivModels, _result


def _require_simulator(sim_serial):
    """Fail before SDK discovery unless inside the launcher's private simulator."""
    match = re.fullmatch(r"Rizon4s-([a-zA-Z0-9]{6})", sim_serial or "")
    if not match or match[1].isdigit() or sim_serial != os.environ.get("DFC_STUDIO_SERIAL"):
        raise RuntimeError("Expected the Studio launcher's simulated Rizon 4s serial")
    uid = os.environ.get("DFC_STUDIO_HOST_UID", "")
    if (not uid.isdecimal() or int(uid) == 0 or os.geteuid() != 0
            or Path("/proc/self/uid_map").read_text().split() != ["0", uid, "1"]
            or not os.path.samefile("/proc/1/ns/net", "/proc/self/ns/net")):
        raise RuntimeError("Missing private Studio namespaces")
    # Discovery must include loopback for Studio. Verify that there is no
    # physical or bridged interface accessible before allowing discovery.
    if {name for _, name in socket.if_nameindex()} != {"lo", "studio0"}:
        raise RuntimeError("Unexpected interfaces in the Studio network")
    info = subprocess.check_output(["ip", "-j", "-d", "link", "show", "dev", "studio0"], timeout=3)
    if json.loads(info)[0].get("linkinfo", {}).get("info_kind") != "dummy":
        raise RuntimeError("Studio requires a dummy studio0 interface")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("192.0.2.10", 0))
    log = os.environ.get("DFC_STUDIO_LOG")
    if not log or not Path(log).is_file():
        raise RuntimeError("Missing Studio simulator log")
    with open(log, errors="replace") as stream:
        if not any("robot[[SIM]" in line and f"-{match[1]}]'s isRemoteMode = true" in line
                   for line in stream):
            raise RuntimeError("No matching SIM-tagged controller in Studio")


def _load_arm(rdk, robot, tool, side):
    frame = controller_world_from_base(side)
    gravity = frame[:3, :3].T @ np.array([0., 0., -9.81])
    model = rdk.Model(robot, gravity)
    profile = STUDIO_SERIALS[side]
    mass, com, inertia = gn01_inertia(profile)
    params = rdk.ToolParams()
    params.mass = mass
    params.CoM = com.tolist()
    params.inertia = inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]].tolist()
    params.tcp_location = [*gn01_tcp(profile)[:3, 3], 1., 0., 0., 0.]

    if tool.name() != "Flange" or tool.params().mass != 0 or robot.mode() != rdk.Mode.IDLE:
        raise RuntimeError("Expected an idle simulator with a bare flange")
    name = "StudioGN01" + side
    tool.Add(name, params)
    try:
        tool.Switch(name)
        actual = tool.params()
        for key in ("mass", "CoM", "inertia", "tcp_location"):
            if not np.allclose(getattr(actual, key), getattr(params, key), rtol=1e-7, atol=1e-7):
                raise RuntimeError(f"Studio GN01 {key} mismatch for {side}")
        model.Reload()
        if "tool" not in model.link_names():
            raise RuntimeError("Studio model did not load the GN01")
    finally:
        tool.Switch("Flange")
        tool.Remove(name)
    return FlexivModels(robot, model=model), frame


@contextmanager
def open_studio_models(sim_serial: str):
    """Yield a read-only query(side, request) for the calibrated virtual arms."""
    _require_simulator(sim_serial)
    import flexivrdk as rdk

    robot = rdk.Robot(sim_serial)
    info = robot.info()
    if ((info.serial_num, info.model_name, info.DoF) != (sim_serial, "Rizon4s", 7)
            or not robot.connected() or robot.mode() != rdk.Mode.IDLE):
        raise RuntimeError("Unexpected virtual controller identity or mode")
    tool = rdk.Tool(robot)
    arms = {side: _load_arm(rdk, robot, tool, side) for side in STUDIO_SERIALS}
    if tool.name() != "Flange" or any(
            "tool" not in arm.query({"op": "link_names"})["link_names"] for arm, _ in arms.values()):
        raise RuntimeError("Studio models did not retain independent GN01 payloads")

    def query(side, request):
        if not arms or not robot.connected() or robot.mode() != rdk.Mode.IDLE:
            raise RuntimeError("Studio model service is closed, disconnected or no longer idle")
        if not isinstance(side, str) or side not in arms:
            raise ValueError(f"Unknown Studio model side {side!r}")
        arm, frame = arms[side]
        result = arm.query(request)
        # Studio's default mount is upright. Express spatial outputs in the
        # level controller frame, preserving the origin at the requested link.
        rotation = frame[:3, :3]
        for key in ("J", "dJ"):
            if key in result:
                value = np.asarray(result[key])
                result[key] = _result(key, np.vstack((rotation @ value[:3], rotation @ value[3:])))
        if "T" in result:
            result["T"] = _result("T", frame @ result["T"])
        return result

    try:
        yield query
    finally:
        arms.clear()
        robot = None
