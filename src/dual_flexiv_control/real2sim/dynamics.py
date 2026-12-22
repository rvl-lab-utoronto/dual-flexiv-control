"""Inverse dynamics and ideal force/torque telemetry for a tracked Rizon arm."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from ..tools.kinematics import transform
from ..tools.rig_model import base_in_mount
from ..visualization.geometry import arm_world_rot
from .urdf_dynamics import STUDIO_SERIALS, UrdfDynamics, gn01_inertia, gn01_tcp

_FIELDS = {"M": (7, 7), "c": (7,), "g": (7,), "J": (6, 7), "dJ": (6, 7)}
_GRAVITY = np.array([0., 0., -9.81])


def controller_world_from_base(side):
    """The Jenga rig tilts the URDF base. RDK world axes remain level."""
    frame = np.eye(4)
    frame[:3, :3] = arm_world_rot(side).T @ base_in_mount(side)[:3, :3]
    return frame


def _pose(matrix):
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return np.concatenate((matrix[:3, 3], quat[[3, 0, 1, 2]]))


class ArmDynamics:
    """One backend per arm and rollout, shared with robot.model.

    Positions follow the fitted tracker. Inverse dynamics gives the torque
    needed to follow that trajectory under the current external load. The
    grasp frame used for contact geometry can differ from the RDK tool frame.
    """

    def __init__(self, side, kin, grasp, table_from_base, dt, *, serial=None,
                 wrench_frame="local", model_query=None, world_from_base=None, studio_query=None):
        self.side, self.dt = side, dt
        self.grasp = grasp
        self.world_from_base = np.eye(4) if world_from_base is None else world_from_base
        self.base_from_table = table_from_base[:3, :3].T
        self.wrench_frame = wrench_frame
        self.tool = gn01_tcp(serial)
        self.report = {"tcp": "grasp" if self.tool is None else "GN01",
                       "world": "mount" if world_from_base is not None else "base"}
        if self.tool is None:
            self.tool = grasp
        self.mass, self.com, self.inertia = gn01_inertia(serial)
        self._kin, self._serial = kin, serial
        self._rdk, self._offline = model_query, None
        # A caller-supplied model is an explicit override. Sandboxed simulation
        # passes both callbacks, so it never opens a host socket itself.
        if (serial is not None and STUDIO_SERIALS.get(side) == serial
                and np.allclose(self.world_from_base, controller_world_from_base(side))):
            if model_query is None and studio_query is None:
                from ..interfaces.flexiv.studio_service import query_studio

                studio_query = query_studio
            self._studio = studio_query
        else:
            self._studio = None
        self._tau = None

    def query(self, request):
        if request.get("source") == "studio":
            if self._studio is None:
                raise RuntimeError("No matching Studio model for this rig")
            request = request.copy()
            del request["source"]
            return self._studio(self.side, request)
        if self._offline is not None:
            return self._offline.query(request)
        return self._rdk(self.side, request)

    def _rdk_frames(self, request, flange):
        # Resolve the fixed base and tool transforms once. Some Python
        # bindings cannot serialize T, in which case use the rig geometry.
        try:
            pose = self.query(dict(request, fields=["T"]))
        except RuntimeError:
            return
        world_flange = transform(pose["T"], "RDK flange")
        self.world_from_base = world_flange @ np.linalg.inv(flange)
        self.report["world"] = "flexiv_rdk"
        try:
            tool = self.query(dict(request, link="tool", fields=["T"]))
        except RuntimeError:
            return
        self.tool = np.linalg.inv(world_flange) @ transform(tool["T"], "RDK tool")
        self.report["tcp"] = "flexiv_rdk"

    def _select(self, request, flange):
        """Pin the first available model. A later failure must end the rollout."""
        errors = []
        for backend, query in (("flexiv_studio", self._studio), ("flexiv_rdk", self._rdk)):
            if query is None:
                continue
            try:
                result = query(self.side, request)
            except RuntimeError as exc:
                errors.append(f"{backend}: {str(exc)[:180]}")
                continue
            self._rdk = query
            self.report["backend"] = backend
            if errors:
                self.report["fallback_reason"] = "; ".join(errors)
            if backend == "flexiv_rdk":
                self._rdk_frames(request, flange)
            return result
        self._offline = UrdfDynamics(self._kin, self.tool, self._serial,
                                     world_from_base=self.world_from_base)
        self.report.update(backend="rizon_urdf", fallback_reason="; ".join(errors) or "no Flexiv model endpoint")
        return self.query(request)

    def contact(self, q, dq, ddq, flange, motor):
        """The table-frame load at the grasp point that explains joint torques ``motor`` moving the arm
        this way with gravity compensated: what :meth:`sample` takes as ``contact``, worked backwards."""
        model = self._evaluate(q, dq, flange)
        load = np.linalg.lstsq(model["J"].T, model["M"] @ ddq + model["c"] - motor, rcond=1e-3)[0]
        world_from_table = self.world_from_base[:3, :3] @ self.base_from_table
        rot = (self.world_from_base @ flange)[:3, :3]
        moment = load[3:] - np.cross(rot @ self.grasp[:3, 3], load[:3])
        return np.concatenate((world_from_table.T @ load[:3], world_from_table.T @ moment))

    def _evaluate(self, q, dq, flange):
        key = (q.tobytes(), dq.tobytes())
        if getattr(self, "_evaluated", (None,))[0] == key:  # asked again for the same moment
            return self._evaluated[1]
        arrays = self._evaluate_now(q, dq, flange)
        self._evaluated = (key, arrays)
        return arrays

    def _evaluate_now(self, q, dq, flange):
        request = dict(op="evaluate", q=q.tolist(), dq=dq.tolist(), link="flange", fields=list(_FIELDS))
        result = self._select(request, flange) if self._tau is None else self.query(request)
        arrays = {}
        for key, shape in _FIELDS.items():
            value = np.asarray(result.get(key))
            if value.shape != shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise RuntimeError(f"invalid {self.side} dynamics result for {key}")
            arrays[key] = value
        return arrays

    def sample(self, q, dq, ddq, flange, contact):
        """Convert table-frame environment-on-hand loads at the grasp point to RDK channels."""
        model = self._evaluate(q, dq, flange)
        world_from_table = self.world_from_base[:3, :3] @ self.base_from_table
        flange = self.world_from_base @ flange
        rot = flange[:3, :3]
        tcp = flange @ self.tool
        offset = rot @ self.tool[:3, 3]
        force = world_from_table @ contact[:3]
        moment = world_from_table @ contact[3:] + np.cross(rot @ self.grasp[:3, 3], force)
        world = np.stack((force, moment - np.cross(offset, force)))
        local = (world @ tcp[:3, :3]).ravel()
        world = world.ravel()

        jac = model["J"]
        if self.report["backend"] == "flexiv_studio" and world.any():
            # The contact wrench is reported at the simulated TCP. Studio's
            # nominal flange orientation can differ from the replay rig, so
            # use the SDK's TCP lever arm for J_tool.T @ wrench_world.
            request = dict(op="evaluate", q=q.tolist(), dq=dq.tolist(), link="tool", fields=["J"])
            tool_jac = np.asarray(self.query(request).get("J"))
            if tool_jac.shape != (6, 7) or tool_jac.dtype.kind not in "fiu" or not np.isfinite(tool_jac).all():
                raise RuntimeError(f"invalid {self.side} Studio tool Jacobian")
            external = tool_jac.T @ world
        else:
            external = jac.T @ np.concatenate((force, moment))
        tau = model["M"] @ ddq + model["c"] + model["g"] - external
        tau_dot = np.zeros(7) if self._tau is None else (tau - self._tau) / self.dt
        self._tau = tau.copy()

        # The raw transducer also supports the accelerating gripper. Compute
        # its reaction at the flange, including the moment about the CoM.
        twist = jac @ dq
        omega = twist[3:]
        acc = jac @ ddq + model["dJ"] @ dq
        alpha = acc[3:]
        r = rot @ self.com
        ac = acc[:3] + np.cross(alpha, r) + np.cross(omega, np.cross(omega, r))
        payload = self.mass * (_GRAVITY - ac)
        inertia = rot @ self.inertia @ rot.T
        reaction = np.cross(r, payload) - inertia @ alpha - np.cross(omega, inertia @ omega)
        raw = np.stack((force + payload, moment + reaction)) @ rot

        # The only external contacts are on the fingers. No sensor filtering,
        # thermal bias or other real hardware error is added to these samples.
        return {
            "q": q, "dq": dq, "tau": tau, "tau_dot": tau_dot,
            "tau_ext": external, "tau_interact": external,
            "ft_sensor_raw": raw.ravel(), "wrench_world": world, "wrench_tcp": local,
            "wrench_world_raw": world, "wrench_tcp_raw": local,
            "wrench": local if self.wrench_frame == "local" else world,
            "flange_pose": _pose(flange), "eef": _pose(tcp),
            "eef_vel": np.concatenate((twist[:3] + np.cross(omega, offset), omega)),
        }
