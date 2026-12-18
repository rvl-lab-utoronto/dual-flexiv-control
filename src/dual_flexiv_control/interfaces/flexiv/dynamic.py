"""Per-arm control transitions for the Python Flexiv and synthetic sources."""

from __future__ import annotations

from dataclasses import asdict, replace
import math
import time

import numpy as np

from ...configs import CartesianImpedanceCfg, ControlCfg, ForceControlFrameCfg, JointImpedanceCfg
from ...control import slice_streamed
from ...control.dynamic import (
    APPLIED_DIM, FORCE, MAX_ROTATION_RAD, MAX_TRAVEL_M, REQUEST_DIM, decode_request, force_limits,
)
from .source import SafetyHalt


class ControllerStopped(Exception):
    """A STOP was received during a blocking RDK call."""


def _force_limits(coeffs):
    bounded = force_limits(asdict(coeffs))
    limits = bounded["max_contact_wrench"]
    motion = [coeffs.max_linear_vel, coeffs.max_angular_vel,
              coeffs.max_linear_acc, coeffs.max_angular_acc]
    if (len(limits) != 6 or any(not math.isfinite(x) or x < 0 for x in limits)
            or any(not math.isfinite(x) or x <= 0 for x in motion)
            or coeffs.max_linear_vel < 0.005):
        raise SafetyHalt("invalid motion or contact limits for Cartesian force control")
    return replace(coeffs, **bounded)


def _pose(state):
    pose = np.asarray(state.tcp_pose, dtype=np.float64)
    if (pose.shape != (7,) or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-3):
        raise SafetyHalt("invalid measured TCP pose during force control")
    return pose


class DynamicArm:
    """One controller instance per eval arm, with an immutable startup gain reference."""

    def __init__(self, source, control, coeffs, requests, applied, setpoints, stopped):
        self.source = source
        self.start_control = self.control = control
        self.start_coeffs = self.coeffs = coeffs
        self.requests = requests
        self.applied = applied
        self.setpoints = setpoints
        self.stopped = stopped
        self.max_age_ns = int(control.channel.deadman_ms * 1e6)
        # Simulation has no robot nominal. Its joint reports use relative scales.
        initial = getattr(source, "applied_control", None)
        self.base_k = np.asarray(initial["K_q"] if initial else [1.0] * 7)
        impedance = control.joint_impedance
        self.base_z = (impedance.Z_q if impedance else None) or [0.7] * 7
        self.revision = 0
        self.anchor = None
        self._profile = None
        self._reply = np.zeros(APPLIED_DIM)

    def _fresh(self, stream):
        sample = stream.latest()
        if not sample.n or not 0 <= time.monotonic_ns() - sample.newest_t_ns <= self.max_age_ns:
            raise SafetyHalt("stale or unavailable dynamic control input")
        return sample.newest

    def _check_travel(self, state):
        pose = _pose(state)
        # Quaternion sign is arbitrary. Account for roundoff in both unit norms.
        a, b = self.anchor[3:], pose[3:]
        cosine = abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
        if (np.linalg.norm(pose[:3] - self.anchor[:3]) > MAX_TRAVEL_M
                or cosine < math.cos(MAX_ROTATION_RAD / 2)):
            raise SafetyHalt("force mode TCP travel exceeded 0.03 m or 0.15 rad")

    def _configure(self, revision, profile, row, state, dt):
        force = profile["mode"] == FORCE
        switching = force != (self.anchor is not None)
        if revision != self.revision + 1:
            raise SafetyHalt("out-of-order controller revision")
        if force:
            if any(profile["wrench"]):
                raise SafetyHalt("a force controller change requires a zero wrench")
            limits = _force_limits(self.start_coeffs)
            control = ControlCfg(
                kind="force", mode="NRT_CARTESIAN_MOTION_FORCE",
                send_fn="SendCartesianMotionForce", command={"pose_d": 7, "wrench_d": 6},
                streamed=["wrench_d", "pose_d"],
                cartesian_impedance=CartesianImpedanceCfg(profile["stiffness"], profile["damping_ratio"]),
                force_control_axes=profile["axes"], force_control_frame=ForceControlFrameCfg(),
                force_axis_max_linear_vel=[limits.max_linear_vel] * 3,
            )
        else:
            stiffness = (self.base_k * profile["stiffness_scale"]).tolist()
            damping = profile.get("damping_ratio", self.base_z)
            control = replace(self.start_control, joint_impedance=JointImpedanceCfg(stiffness, damping))
            # The startup K_q already includes the phase scale.
            limits = replace(self.start_coeffs, joint_stiffness_scale=1.0)

        if self.anchor is not None and self._reply[22:28].any():
            # Release the previous contact target before any blocking operation.
            self.source.send_control(
                self.control, self.coeffs, {"pose_d": self.anchor, "wrench_d": np.zeros(6)},
                state, dt,
            )
            self._reply[22:28] = 0
            self.applied.append(self._reply, time.monotonic_ns())

        self.source.reconfigure_control(control, limits, switch_mode=switching)
        if self.stopped():
            raise ControllerStopped()
        if self.source.fault():
            raise SafetyHalt("robot fault during controller handoff")
        # The pre-switch sample can predate the blocking stop. Anchor motion axes
        # only on entry, so changing gains cannot reset the travel budget.
        state = self.source.read()
        if not np.array_equal(row, self._fresh(self.requests)):
            raise SafetyHalt("controller request changed before acknowledgement")
        fields = slice_streamed(self.start_control, self._fresh(self.setpoints))
        self._profile = row[:22].copy()
        self.control, self.coeffs, self.revision = control, limits, revision
        self._reply[:REQUEST_DIM] = row
        if force:
            if switching:
                self.anchor = _pose(state).copy()
            self._reply[REQUEST_DIM:] = self.anchor
        else:
            self.anchor = None
            self._reply[2:9] = stiffness
            self._reply[9:16] = damping
            self._reply[REQUEST_DIM:] = 0
            if switching:
                fields = {"q_d": np.asarray(state.q), "dq_d": np.zeros(7)}
        return state, fields

    def send(self, fields, state, dt, **safety):
        """Send the latest validated target, acknowledging only successful RDK sends."""
        row = self._fresh(self.requests)
        try:
            revision, profile = decode_request(row)
            if revision != self.revision:
                if self.anchor is not None:
                    self._check_travel(state)
                state, fields = self._configure(revision, profile, row, state, dt)
            elif not np.array_equal(self._profile, row[:22]):
                raise SafetyHalt("controller settings changed without a new revision")
            if self.anchor is not None:
                self._check_travel(state)
                if np.any(np.abs(row[22:28]) > self.coeffs.max_contact_wrench):
                    raise SafetyHalt("force target exceeds configured contact limit")
                self._reply[22:28] = row[22:28]
                fields = {"pose_d": self.anchor, "wrench_d": row[22:28]}
            effective_q = self.source.send_control(
                self.control, self.coeffs, fields, state, dt, **safety
            )
        except SafetyHalt:
            raise
        except (ValueError, RuntimeError) as exc:
            raise SafetyHalt(f"dynamic controller failed: {exc}") from exc
        self.applied.append(self._reply, time.monotonic_ns())
        return effective_q
