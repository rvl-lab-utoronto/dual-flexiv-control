"""Independent local Z-force drift estimates for the two GN01 wrists.

The offline elapsed-time fit applies only to the left. A tare changes
the reference reading, never the age of the arm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

AMPLITUDE_N = 2.03584786112571
TIME_CONSTANT_S = 3361.810962014766
TEMP_SLOPE_N_PER_C = -0.14260851302040062
J7_TIME_CONSTANT_S = 600.0
# Filtered J7 temperatures at which each arm's drift curve is given.
J7_KNOTS_C = (23.0, 26.0, 30.0, 36.0, 42.0)


@dataclass(frozen=True)
class J7Profile:
    serial: str
    mass_kg: float
    # Local Fz bias at J7_KNOTS_C relative to 42 C, in N.
    curve_n: tuple[float, ...]

    def bias_n(self, filtered_c: float) -> float:
        """Piecewise-linear bias. Beyond the knots the end slopes continue."""
        knots = J7_KNOTS_C
        i = min(max(int(np.searchsorted(knots, filtered_c)), 1), len(knots) - 1)
        slope = (self.curve_n[i] - self.curve_n[i - 1]) / (knots[i] - knots[i - 1])
        return self.curve_n[i - 1] + slope * (filtered_c - knots[i - 1])


# Applied GN01 masses from the December 12 calibration. The curves pool the
# cold starts of December 15, 16, 17, 18 and 21: still episode starts with
# the tool weight removed, and the publisher's once-a-minute log, with one
# offset per day and per mechanical step. On held-out days the drift from a
# cold zero to the warm plateau is predicted to about 0.2 N rms. Only cold
# starts between 23 and 42 C were fitted. Warm restarts are untested.
J7_PROFILES = {
    "left": J7Profile("Rizon4s-062841", 1.231185436, (1.824, 1.292, 0.866, 0.475, 0.0)),
    "right": J7Profile("Rizon4s-062837", 1.223860383, (2.402, 1.427, 0.906, 0.292, 0.0)),
}


class J7Drift:
    """Causal, time-weighted J7 model. The caller owns continuity and tare events.

    A successful force zero changes the reference without resetting the filter.
    No absolute force intercept is assumed. Start a new instance after a gap.
    """

    def __init__(self, side="left"):
        if side not in J7_PROFILES:
            raise ValueError(f"unknown GN01 arm {side!r}")
        self.profile = J7_PROFILES[side]
        self.time_s = None
        self.last_c = None
        self.filtered_c = None
        self.reference_c = None

    def update(self, time_s: float, j7_c: float) -> None:
        if not math.isfinite(time_s) or not math.isfinite(j7_c):
            raise ValueError("expected a finite timestamp and J7 temperature")
        if self.time_s is None:
            self.filtered_c = j7_c
        else:
            if time_s <= self.time_s:
                raise ValueError("expected advancing time")
            # Each reading applies from its timestamp until the next reading.
            weight = -math.expm1(-(time_s - self.time_s) / J7_TIME_CONSTANT_S)
            self.filtered_c += weight * (self.last_c - self.filtered_c)
        self.last_c = j7_c
        self.time_s = time_s

    def mark_zero(self) -> None:
        """Record an observed successful tare. Does not command the device."""
        if self.filtered_c is None:
            raise ValueError("missing J7 history")
        self.reference_c = self.filtered_c

    @property
    def shift_n(self) -> float:
        if self.reference_c is None:
            raise ValueError("missing force-zero reference")
        bias = self.profile.bias_n
        return bias(self.filtered_c) - bias(self.reference_c)

    def corrected(self, wrench_tcp) -> np.ndarray:
        """Return a new local TCP wrench with only Z adjusted since the zero."""
        out = np.array(wrench_tcp, dtype=float, copy=True)
        if out.shape != (6,) or not np.isfinite(out).all():
            raise ValueError("expected a finite local TCP wrench")
        out[2] -= self.shift_n
        return out


class J7Load:
    """Check the corrected Z signal without feeding measured load back into J7.

    At 200 Hz compare disjoint 200 ms medians. A persistent residual can
    be real contact, a payload change or a displaced baseline. Quiet only
    describes local Z and joint speed. It cannot establish a new tare.
    """

    UNKNOWN, QUIET, DISTURBED, PERSISTENT = range(4)
    STEP_N = 0.25
    QUIET_N = 0.15
    MAX_SPEED = 0.02
    WINDOW = 40

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_s = None
        self.window = []
        self.moving = False
        self.median = None
        self.step = 0.0
        self.since = None
        self.band = 0
        self.state = self.UNKNOWN
        self.settled_s = 0.0

    def update(self, time_s, corrected_z_n, speed):
        """Return state, median Z, signed median step and settled seconds."""
        if not all(map(math.isfinite, (time_s, corrected_z_n, speed))):
            raise ValueError("expected finite load observations")
        if self.last_s is not None and not 0 < time_s - self.last_s <= 0.05:
            self.reset()
        self.last_s = time_s
        if not self.window:
            self.start_s = time_s
        self.window.append(corrected_z_n)
        self.moving |= speed >= self.MAX_SPEED
        # Do not let a partial block authorize a quiet read during contact.
        if self.moving or (self.band == 0 and abs(corrected_z_n) >= self.STEP_N):
            if self.state != self.UNKNOWN:
                self.state = self.DISTURBED
            self.since = None
            self.settled_s = 0.0
        if len(self.window) == self.WINDOW:
            self._finish_window(time_s)
        return self.state, self.median or 0.0, self.step, self.settled_s

    def _finish_window(self, time_s):
        median = float(np.median(self.window))
        self.step = 0.0 if self.median is None else median - self.median
        self.median = median
        self.window.clear()
        stable = (
            0.16 <= time_s - self.start_s <= 0.25
            and not self.moving
            and abs(self.step) <= self.STEP_N
        )
        self.moving = False
        band = 0 if abs(median) < self.STEP_N else (1 if median > 0 else -1)
        if not stable or band != self.band:
            self.since = None
        self.band = band
        self.state = self.DISTURBED
        # Hysteresis avoids clearing a disturbance near the step threshold.
        if not stable or (band == 0 and abs(median) > self.QUIET_N):
            self.since = None
            self.settled_s = 0.0
            return
        if self.since is None:
            self.since = self.start_s
        self.settled_s = time_s - self.since
        if band == 0 and self.settled_s >= 2.0:
            self.state = self.QUIET
        elif band != 0 and self.settled_s >= 10.0:
            self.state = self.PERSISTENT


def drift_since_reference_n(age_s, reference_age_s):
    """Left local Fz change since a known baseline or controller zero."""
    now, ref = np.broadcast_arrays(
        np.asarray(age_s, dtype=float), np.asarray(reference_age_s, dtype=float)
    )
    if not np.all(np.isfinite(now) & np.isfinite(ref) & (0 <= ref) & (ref <= now)):
        raise ValueError("expected finite 0 <= reference_age_s <= age_s")
    return (
        AMPLITUDE_N
        * np.exp(-ref / TIME_CONSTANT_S)
        * np.expm1(-(now - ref) / TIME_CONSTANT_S)
    )


def corrected_tcp_wrench(wrench_tcp, *, age_s, zero_age_s) -> np.ndarray:
    """Return a separate elapsed-time estimate for a tared left GN01 wrench.

    The GN01 tool and flange Z axes coincide, with the TCP offset along Z.
    This correction therefore adds no moment. Do not pass world-frame or raw
    transducer data. The absolute fit intercept cancels at the controller zero.
    """
    out = np.array(wrench_tcp, dtype=float, copy=True)
    if out.ndim not in (1, 2) or out.shape[-1] != 6 or not np.isfinite(out).all():
        raise ValueError("expected a finite TCP wrench of shape (6,) or (n, 6)")
    shift = drift_since_reference_n(age_s, zero_age_s)
    if shift.shape not in ((), out.shape[:-1]):
        raise ValueError("expected scalar times or one time per wrench")
    out[..., 2] -= shift
    return out
