"""A check whose rig is a backend on the host: each row goes out, the rig's streams come back.

The worker holds no simulator and no clock. ``BackendSimulation`` is the
``simulation`` of :func:`execute.preflight`: for every validated row it asks
the host to advance one period and publishes what the host returns as the
sensor streams of that moment. Cameras are streams too, fetched only when a
skill reads them. Which streams exist, their shapes and their rates are the
host's to say (the rig interface); nothing here names a simulator.

Messages on the worker socket, one request and one reply at a time:

- ``{"type": "backend", "op": "start"}`` -> ``t_ns`` (the backend's clock now),
  ``streams`` (name to values now) and ``on_demand`` (name to ``shape``,
  ``dtype``, ``rate_hz``, ``capacity``).
- ``op: "step"`` with ``q``, ``gripper`` and ``gripper_force`` per arm ->
  ``streams``, or ``refused`` with the reason and nothing moved.
- ``op: "samples"`` with ``name``, ``count`` and ``payload`` -> ``t_ns``,
  ``seq`` and, with ``payload``, the samples' bytes.
- ``op: "metrics"`` -> what the host reports about the run.

Time passes only in ``step``: whatever a program computes between two rows
takes no time here, where on the rig the arm would hold meanwhile. What a
program reads through ``robot.sensors`` and ``robot.stream`` is on the
backend's clock. Not provided: ``robot.scene_depth()`` (it answers that there
is no shot, as on the rig when the depth is behind) and the per-row camera
copies of ``robot.image``.
"""

from __future__ import annotations

import math

import numpy as np

from dfc_policy_client import StreamInfo
from dual_flexiv_control.sandbox import receive, send

from .execute import RowRefused

# One row normally returns in a few milliseconds. A camera read renders on the host.
TIMEOUT_S = 120.0
MAX_REPLY = 96 << 20
# A perception tool shared by many trials answers each in turn.
TOOL_TIMEOUT_S = 600.0


class Link:
    """The host's backend, reached through the worker's one socket."""

    def __init__(self, sock, lock):
        self._sock, self._lock = sock, lock

    def call(self, op: str, **request) -> dict:
        with self._lock:
            send(self._sock, {"type": "backend", "op": op, **request})
            reply = receive(self._sock, timeout=TIMEOUT_S, max_frame=MAX_REPLY)
        if "backend_error" in reply:
            raise RuntimeError(str(reply["backend_error"])[:2000])
        return reply["backend"]


class _Views:
    """``robot.stream(name)``: the launch's depth names, read from the backend's streams on its clock."""

    def __init__(self, streams, names: dict) -> None:
        self.streams, self.names, self.keys = streams, dict(names), tuple(names)

    def _call(self, key, read):
        from dfc_policy_client import StreamNotFound
        from dual_flexiv_control.policy_streams import PolicyStreamError

        if key not in self.names:
            raise PolicyStreamError(f"stream {key!r} was not requested")
        try:
            return read(self.names[key])
        except StreamNotFound:
            raise PolicyStreamError(f"stream {key!r} is not simulated") from None

    def age_s(self, key):
        # The stamp alone: asking how old a frame is must not have it made.
        stamps = self._call(key, lambda name: self.streams.timestamps(name, 1))
        return (self.streams.snapshot_ns - int(stamps[-1])) / 1e9 if stamps.size else None

    def read(self, key, max_age_s=1.0):
        from dual_flexiv_control.policy_streams import PolicyStreamError

        image = self._call(key, lambda name: self.streams.image(name, max_age_s=max_age_s))
        if image is None:
            raise PolicyStreamError(f"stream {key!r} is stale or has not published a sample")
        return image

    def close(self):
        pass


class BackendSimulation:
    """``advance`` and ``metrics`` for ``preflight``, with the physics somewhere else."""

    def __init__(self, rig, link: Link, observation: dict) -> None:
        from .sim_sensors import SimSensors

        self.rig, self.link = rig, link
        start = link.call("start")
        # A later program of a sequence starts where the backend's clock has got to.
        self.sensors = sensors = SimSensors(rig.rate_hz, origin_ns=int(start["t_ns"]))
        for name, spec in start["on_demand"].items():
            shape = tuple(int(n) for n in spec["shape"])
            info = StreamInfo(name, "", math.prod(shape), int(spec["capacity"]), str(spec["dtype"]),
                              float(spec["rate_hz"]), 0, shape)
            sensors.on_demand(info, self._fetcher(info))
        self._publish(start["streams"], observation)

    def _fetcher(self, info: StreamInfo):
        kept: dict = {}  # the samples last fetched, by sequence number

        def fetch(k, payload):
            reply = self.link.call("samples", name=info.name, count=int(k), payload=False)
            stamps = np.asarray(reply["t_ns"], dtype=np.int64)
            seq = np.asarray(reply["seq"], dtype=np.int64)
            if not payload or not seq.size:
                return np.empty((0, info.dim), dtype=info.dtype), stamps, seq
            if any(int(n) not in kept for n in seq):
                # A frame is made and sent once, however often the program reads it.
                reply = self.link.call("samples", name=info.name, count=int(k), payload=True)
                stamps = np.asarray(reply["t_ns"], dtype=np.int64)
                seq = np.asarray(reply["seq"], dtype=np.int64)
                data = np.frombuffer(reply["data"], dtype=info.dtype).reshape(len(stamps), info.dim)
                kept.clear()
                kept.update((int(n), row) for n, row in zip(seq, data))
            return np.stack([kept[int(n)] for n in seq]), stamps, seq

        return fetch

    def _publish(self, streams: dict, observation: dict) -> None:
        values = {name: np.asarray(value, dtype=np.float64) for name, value in streams.items()}
        self.sensors.append(values)
        observation["observation.state"] = self.rig.pack_q({side: values[f"{side}/q"] for side in self.rig.sides})
        for side in self.rig.sides:
            gripper = values.get(f"{side}/gripper")
            if gripper is not None:
                observation[f"observation.gripper.{side}"] = float(gripper[0])
                observation[f"observation.gripper_force.{side}"] = float(gripper[1])
            wrench = values.get(f"{side}/wrench_world")
            if wrench is not None:
                observation[f"observation.wrench.{side}"] = wrench.copy()

    def advance(self, commands: dict, robot, observation: dict) -> None:
        """One period of ``1 / rig.rate_hz``: the row out, the next moment's streams back."""
        field = self.rig.layout.field
        grips = set(robot.commanded_grippers)
        reply = self.link.call(
            "step",
            q={side: np.asarray(command[field(side)], dtype=float).tolist() for side, command in commands.items()},
            gripper={side: float(command["gripper"]) for side, command in commands.items() if side in grips},
            gripper_force={side: float(force) for side, force in robot.grip_force_limits.items()
                           if side in grips and force is not None})
        if reply.get("refused"):
            raise RowRefused(str(reply["refused"]))
        self._publish(reply["streams"], observation)

    def metrics(self) -> dict:
        return self.link.call("metrics")


def run(rig, obs: dict, program, options: dict, depth: dict, sock, lock) -> dict:
    """Worker only: the program against the host's backend, from the held command in ``options``.

    ``depth`` maps the names ``robot.stream`` takes to the streams they read.
    """
    from .execute import preflight

    from functools import partial

    from dual_flexiv_control.tools import transport

    def infer(name, arrays, **kw):
        # A perception tool is the host's to reach, as in a run on the rig. It takes no simulated time.
        with lock:
            send(sock, {"type": "tool", "name": name, "data": transport.encode(arrays, kw)})
            reply = receive(sock, timeout=TOOL_TIMEOUT_S, max_frame=MAX_REPLY)
        if "tool_error" in reply:
            raise transport.ToolError(reply["tool_error"])
        return transport.decode(reply["data"])[0]

    for name in rig.tools.names:
        getattr(rig.tools, name)._endpoint.infer = partial(infer, name)
    simulation = BackendSimulation(rig, Link(sock, lock), obs)
    options = {**options, "policy_streams": _Views(simulation.sensors.streams, depth) if depth else None}
    report = preflight(rig, program.read_text(), "program.py", obs, simulation=simulation,
                       sensors=simulation.sensors.streams, **options)
    report["simulation"] = simulation.metrics()
    return report
