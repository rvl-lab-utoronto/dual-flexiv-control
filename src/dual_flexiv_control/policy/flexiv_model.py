"""Numerical model queries for code policies. No SDK or device handle in a worker."""

from __future__ import annotations

import time

import numpy as np


class FlexivModel:
    """Read-only Flexiv RDK calculations for a launched arm. Calls return private copies.

    In inspection, checks and execution the host owns the RDK model. Calls
    are synchronous and may fail (RuntimeError) when the arm, model license or
    service is unavailable. Use robot.model.studio for the virtual Rizon.
    Jenga simulate() shares its per-arm dynamics backend with robot.model
    and reports the selected provider in simulation.dynamics.
    """

    def __init__(self, sides, sensors, query):
        self._sides, self._sensors, self._query = sides, sensors, query

    def _call(self, side, **request):
        if side not in self._sides:
            raise ValueError(f"unknown arm {side!r}, expected one of {self._sides}")
        if self._query is None:
            raise RuntimeError("Flexiv model unavailable in this environment")
        return self._query(side, request)

    @property
    def studio(self):
        """The same read-only API on the calibrated Elements Studio model.

        Try robot.model.studio.gravity("right", q=np.zeros(7)). With explicit
        q this needs no live telemetry. Without q the usual freshness checks
        apply. Requires the Studio service. Never falls back to another model.
        """
        def query(side, request):
            return self._call(side, **dict(request, source="studio"))

        return FlexivModel(self._sides, self._sensors, query)

    def link_names(self, side: str) -> tuple[str, ...]:
        """Names of the links supported by this arm's active model, in chain order."""
        return tuple(self._call(side, op="link_names")["link_names"])

    def _measured(self, side):
        # Both rings receive the same timestamp from one RobotStates snapshot.
        # Reading the latest sample of each independently can straddle a publish.
        if self._sensors is None or side not in self._sides:
            raise RuntimeError(f"no Flexiv telemetry for {side!r}")
        try:
            q, dq = (self._sensors.last(f"{side}/{key}", 8) for key in ("q", "dq"))
        except KeyError as exc:
            raise RuntimeError(f"model needs q and dq for {side!r}, or supply q explicitly") from exc
        stamps, i, j = np.intersect1d(q.t_ns, dq.t_ns, return_indices=True)
        now = getattr(self._sensors, "snapshot_ns", time.monotonic_ns())
        if not stamps.size or not 0 <= now - int(stamps[-1]) <= 250_000_000:
            raise RuntimeError(f"no fresh aligned q and dq for {side!r}")
        # An idle RDK client can re-publish its cached state with fresh host
        # timestamps after losing the connection. Check the controller clock too.
        try:
            clock = self._sensors.last(f"{side}/robot_timestamp", 64)
        except KeyError:
            clock = None  # older sensor sets
        if clock is not None:
            recent = clock.data[clock.t_ns >= now - 250_000_000]
            if (len(recent) < 2 or not np.isfinite(recent).all()
                    or np.array_equal(recent[0], recent[-1])):
                raise RuntimeError(f"Flexiv controller timestamp is not advancing for {side!r}")
        return q.data[i[-1]], dq.data[j[-1]]

    def evaluate(self, side: str, q=None, dq=None, *, link="flange",
                 fields=("g", "c", "M", "C", "J", "dJ")) -> dict[str, np.ndarray]:
        """Evaluate selected model fields together. Returns a dict of NumPy arrays.

        With no q or dq, use the latest time-matched joint sample (at most 250 ms
        old) and check that the published robot clock is advancing.
        Explicit q [rad] defaults to zero dq [rad/s]. Pass both for a
        hypothetical moving state. Each vector has seven finite elements.
        g and c are joint gravity and Coriolis torques [Nm], M and C are the
        7x7 mass and Coriolis matrices. J and dJ are the 6x7 world-frame link
        Jacobian and derivative. Request T explicitly for the 4x4 link transform.
        E.g. robot.model.evaluate("right", fields=("g", "M")).
        The host calls Model.Update internally. In the RDK 1.8 header the
        return comment for Model.T mistakenly describes a Jacobian. Its
        Eigen::Isometry3d result is returned here as a 4x4 transform.
        """
        if q is None:
            if dq is not None:
                raise ValueError("provide q with explicit dq")
            q, dq = self._measured(side)
        if dq is None:
            dq = np.zeros(7)
        q, dq = np.asarray(q, dtype=float), np.asarray(dq, dtype=float)
        if any(a.shape != (7,) or not np.isfinite(a).all() for a in (q, dq)):
            raise ValueError("q and dq must each be seven finite joint values")
        result = self._call(side, op="evaluate", q=q.tolist(), dq=dq.tolist(), link=link,
                            fields=[fields] if isinstance(fields, str) else list(fields))
        return {key: np.array(value, dtype=float) for key, value in result.items()}

    def gravity(self, side: str, q=None) -> np.ndarray:
        """RDK gravity torque at measured or supplied q, in Nm."""
        return self.evaluate(side, q, fields=("g",))["g"]

    def mass_matrix(self, side: str, q=None) -> np.ndarray:
        """Joint-space inertia matrix at measured or supplied q, in kg m²."""
        return self.evaluate(side, q, fields=("M",))["M"]

    def jacobian(self, side: str, q=None, *, link="flange") -> np.ndarray:
        """World-frame link Jacobian at measured or supplied q."""
        return self.evaluate(side, q, link=link, fields=("J",))["J"]

    def transform(self, side: str, q=None, *, link="flange") -> np.ndarray:
        """Homogeneous world-frame transform of a named link (4x4).

        The RDK 1.8 return comment for Model.T mistakenly describes a
        Jacobian. Use jacobian() for that separate 6x7 matrix.
        """
        return self.evaluate(side, q, link=link, fields=("T",))["T"]
