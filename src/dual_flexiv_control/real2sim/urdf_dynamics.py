"""Offline Rizon4s rigid-body surrogate for the read-only Flexiv model API."""

from functools import lru_cache
import threading

import numpy as np
import pinocchio as pin

from ..interfaces.flexiv.models import validate_request
from ..tools.kinematics import DEFAULT_URDF, _origin, transform


# Applied Flexiv-GN01 profiles, December 12 2026. The source is applied.stored
# in calibration_runs/payload-<serial>-20261212T205523Z-both/report.json.
# Both profiles retain the manufacturer's inertia about the CoM and the
# 150 mm RDK TCP. The finger contact geometry has a separate reference point.
STUDIO_SERIALS = {"left": "Rizon4s-062841", "right": "Rizon4s-062837"}
_PAYLOADS = {
    "Rizon4s-062837": (1.223860383, (-0.000687582, -0.003842608, 0.060718317)),
    "Rizon4s-062841": (1.231185436, (0.000036445, -0.000756725, 0.062857136)),
}


def gn01_tcp(serial=None):
    """Flange-to-RDK-tool transform for a known payload profile, else None."""
    if serial not in _PAYLOADS:
        return None
    tcp = np.eye(4)
    tcp[2, 3] = 0.150
    return tcp


@lru_cache(maxsize=1)
def _gn01_base():
    # Pinocchio folds the fixed gripper base into its URDF root (flange),
    # accounting for the mount rotation. Ignore the dummy movable-link masses.
    model = pin.buildModelFromUrdf(str(DEFAULT_URDF.with_name("grav_gn01.urdf")))
    return model.inertias[0].copy()


def gn01_inertia(serial=None):
    """Mass [kg], flange-frame CoM [m], inertia at CoM in flange axes [kg m²]."""
    base = _gn01_base()
    mass, com = _PAYLOADS.get(serial, (base.mass, base.lever))
    return mass, np.array(com), base.inertia.copy()


def _arm_model(kin):
    """Copy the chain and restore inertias omitted by a strict URDF parser."""
    model = kin.pin_model.copy()
    for joint in kin.joints:
        if joint.axis is None:
            continue
        frame = model.frames[kin.frame_id(joint.child)]
        if model.inertias[frame.parentJoint].mass > 0:
            continue
        # Rizon4s.urdf places origin, mass and inertia directly under each
        # link instead of inside <inertial>. Pinocchio reads zero mass there.
        link = kin.root.find(f"link[@name='{joint.child}']")
        if link is None or link.find("mass") is None or link.find("inertia") is None:
            raise ValueError(f"missing rigid-body parameters for {joint.child}")
        mass = float(link.find("mass").get("value"))
        tensor = link.find("inertia")
        xx, xy, xz, yy, yz, zz = (float(tensor.get(key)) for key in
                                  ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
        inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        if (not np.isfinite(mass) or mass <= 0 or not np.isfinite(inertia).all()
                or np.linalg.eigvalsh(inertia)[0] <= 0):
            raise ValueError(f"invalid rigid-body parameters for {joint.child}")
        model.appendBodyToJoint(frame.parentJoint, pin.Inertia(mass, np.zeros(3), inertia),
                                frame.placement * pin.SE3(_origin(link.find("origin"))))
    return model


class UrdfDynamics:
    """Pinocchio dynamics using the local Rizon chain and a rigid GN01 payload.

    The model has no drive friction, finger articulation or sensor bias. Each
    query is independent of the kinematics or solver state of a running skill.
    """

    def __init__(self, kin, tool, serial=None, *, world_from_base=None):
        model = self._model = _arm_model(kin)
        self._frames = {name: kin.frame_id(name)
                        for name in [kin.base_link, *(j.child for j in kin.joints)]}
        tip = self._frames[kin.tip_link]
        flange = model.frames[tip]
        mass, com, inertia = gn01_inertia(serial)
        model.appendBodyToJoint(flange.parentJoint, pin.Inertia(mass, com, inertia), flange.placement)
        placement = flange.placement * pin.SE3(transform(tool, "flange-to-TCP"))
        self._frames["tool"] = model.addFrame(
            pin.Frame("tool", flange.parentJoint, tip, placement, pin.FrameType.OP_FRAME))
        self._world_from_root = np.eye(4) if kin._base_inverse is None else kin._base_inverse.copy()
        if world_from_base is not None:
            self._world_from_root = transform(world_from_base, "world-from-base") @ self._world_from_root
        model.gravity.linear = self._world_from_root[:3, :3].T @ np.array([0., 0., -9.81])
        self._local = threading.local()

    def query(self, request):
        """Evaluate the same numerical fields as the RDK backend, using controller world axes."""
        # In-process simulation can supply arrays. Check the same wire format
        # as the RDK backend without modifying caller-owned state.
        if isinstance(request, dict):
            request = request.copy()
            for key in ("q", "dq"):
                if isinstance(request.get(key), np.ndarray):
                    request[key] = request[key].tolist()
        validate_request(request)
        if request["op"] == "link_names":
            return {"link_names": list(self._frames)}
        fields, link = request["fields"], request["link"]
        if link not in self._frames:
            raise ValueError(f"unknown URDF model link {link!r}")
        q, dq = (np.asarray(request[key], dtype=float) for key in ("q", "dq"))

        model = self._model
        data = getattr(self._local, "data", None)
        if data is None:
            data = self._local.data = model.createData()
        result = {}
        if "M" in fields:
            result["M"] = pin.crba(model, data, q).copy()
        if "g" in fields:
            result["g"] = pin.computeGeneralizedGravity(model, data, q).copy()
        if "c" in fields or "C" in fields:
            coriolis = pin.computeCoriolisMatrix(model, data, q, dq)
            if "c" in fields:
                result["c"] = coriolis @ dq
            if "C" in fields:
                result["C"] = coriolis.copy()
        if "J" in fields or "dJ" in fields or "T" in fields:
            frame = self._frames[link]
            pin.computeJointJacobiansTimeVariation(model, data, q, dq)
            pose = pin.updateFramePlacement(model, data, frame)
            if "T" in fields:
                result["T"] = self._world_from_root @ pose.homogeneous
            # LOCAL_WORLD_ALIGNED places the wrench at this link's origin.
            # Rotate both halves into the controller world axes.
            rotation = self._world_from_root[:3, :3]
            for name, read in (("J", pin.getFrameJacobian), ("dJ", pin.getFrameJacobianTimeVariation)):
                if name in fields:
                    matrix = read(model, data, frame, pin.LOCAL_WORLD_ALIGNED)
                    result[name] = np.vstack((rotation @ matrix[:3], rotation @ matrix[3:]))
        if any(not np.isfinite(v).all() for v in result.values()):
            raise RuntimeError("nonfinite URDF dynamics result")
        return result
