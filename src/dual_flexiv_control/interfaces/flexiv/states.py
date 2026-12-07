"""Map every Flexiv RDK 1.8 ``RobotStates`` field onto numeric streams.

Compatibility aliases remain: ``eef``/``eef_vel`` map to ``tcp_pose``/``tcp_vel``
and ``wrench`` selects the configured TCP or world frame. Explicit streams for
both wrench frames and their unfiltered variants preserve the complete RDK state
for source-rate collection.
"""

from __future__ import annotations

import numpy as np

#: Wrench frame -> RDK 1.8 field. "local" == TCP frame; "world" == world frame.
_WRENCH_FIELD = {"local": "ext_wrench_in_tcp", "world": "ext_wrench_in_world"}


def map_states(rs, wrench_frame: str, dtype: str = "float64") -> dict[str, np.ndarray]:
    """Extract every RDK 1.8 ``RobotStates`` member into a fixed-size vector."""
    wrench_attr = _WRENCH_FIELD[wrench_frame]
    return {
        "robot_timestamp": np.asarray(rs.timestamp, dtype=dtype),
        "q": np.asarray(rs.q, dtype=dtype),
        "theta": np.asarray(rs.theta, dtype=dtype),
        "dq": np.asarray(rs.dq, dtype=dtype),
        "dtheta": np.asarray(rs.dtheta, dtype=dtype),
        "tau": np.asarray(rs.tau, dtype=dtype),
        "tau_des": np.asarray(rs.tau_des, dtype=dtype),
        "tau_dot": np.asarray(rs.tau_dot, dtype=dtype),
        "tau_ext": np.asarray(rs.tau_ext, dtype=dtype),
        "tau_interact": np.asarray(rs.tau_interact, dtype=dtype),
        "temperature": np.asarray(rs.temperature, dtype=dtype),
        "flange_pose": np.asarray(rs.flange_pose, dtype=dtype),
        "ft_sensor_raw": np.asarray(rs.ft_sensor_raw, dtype=dtype),
        "wrench_tcp": np.asarray(rs.ext_wrench_in_tcp, dtype=dtype),
        "wrench_world": np.asarray(rs.ext_wrench_in_world, dtype=dtype),
        "wrench_tcp_raw": np.asarray(rs.ext_wrench_in_tcp_raw, dtype=dtype),
        "wrench_world_raw": np.asarray(rs.ext_wrench_in_world_raw, dtype=dtype),
        "wrench": np.asarray(getattr(rs, wrench_attr), dtype=dtype),
        "eef": np.asarray(rs.tcp_pose, dtype=dtype),
        "eef_vel": np.asarray(rs.tcp_vel, dtype=dtype),
    }
