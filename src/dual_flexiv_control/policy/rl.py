"""Stable, policy-rate samples for reinforcement-learning consumers.

The eval loop already owns the synchronization boundary between an observation
snapshot and the exact policy action executed from it.  This module exposes that
boundary without coupling consumers to the recorder's visualization-oriented
column names.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..layout import sorted_sides
from ..streams.ring import Samples

DEFAULT_RL_PROPRIO_SIGNALS: tuple[str, ...] = ("q", "dq")


@dataclass(frozen=True, slots=True)
class RLStep:
    """One synchronized policy-rate sample suitable for an RL-style loop.

    ``proprio`` is grouped by arm and then signal, while ``external_torque`` is
    kept separate because it is commonly used for contact/reward processing.
    All vectors and the exact source policy ``action`` are independent float32
    copies.  Reward is deliberately fixed to zero until task reward semantics
    are defined.

    ``truncated`` marks the configured rollout horizon.  ``terminated`` remains
    false because DFC does not currently define task-success termination.
    """

    proprio: dict[str, dict[str, np.ndarray]]
    external_torque: dict[str, np.ndarray]
    action: np.ndarray
    reward: np.float32
    timestamp_ns: int
    sensor_timestamps_ns: dict[str, int]
    inference_index: int
    chunk_step: int
    step_index: int
    terminated: bool
    truncated: bool

    def to_dict(self) -> dict:
        """Return an independent mapping for queues, IPC, or serialization."""
        return {
            "proprio": {
                side: {signal: value.copy() for signal, value in signals.items()}
                for side, signals in self.proprio.items()
            },
            "external_torque": {
                side: value.copy() for side, value in self.external_torque.items()
            },
            "action": self.action.copy(),
            "reward": np.float32(self.reward),
            "timestamp_ns": int(self.timestamp_ns),
            "sensor_timestamps_ns": dict(self.sensor_timestamps_ns),
            "inference_index": int(self.inference_index),
            "chunk_step": int(self.chunk_step),
            "step_index": int(self.step_index),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
        }


class RLStepBuilder:
    """Build :class:`RLStep` values from an EvalLoop stream snapshot."""

    def __init__(
        self,
        sides: Iterable[str],
        proprio_signals: Iterable[str] = DEFAULT_RL_PROPRIO_SIGNALS,
    ) -> None:
        if isinstance(sides, str):
            sides = (sides,)
        if isinstance(proprio_signals, str):
            proprio_signals = (proprio_signals,)
        self.sides = tuple(sorted_sides(dict.fromkeys(str(side) for side in sides)))
        self.proprio_signals = tuple(
            dict.fromkeys(str(signal) for signal in proprio_signals)
        )
        if not self.sides:
            raise ValueError("RL export requires at least one arm side")
        if not self.proprio_signals:
            raise ValueError("RL export requires at least one proprio signal")
        if any(not side for side in self.sides):
            raise ValueError("RL export arm sides must not be empty")
        if any(not signal for signal in self.proprio_signals):
            raise ValueError("RL export proprio signals must not be empty")

    @property
    def stream_names(self) -> tuple[str, ...]:
        """Streams required in the synchronized snapshot."""
        return tuple(
            dict.fromkeys(
                [
                    f"{side}/{signal}"
                    for side in self.sides
                    for signal in self.proprio_signals
                ]
                + [f"{side}/tau_ext" for side in self.sides]
            )
        )

    def build(
        self,
        snapshot: Mapping[str, Samples],
        action,
        *,
        inference_index: int,
        chunk_step: int,
        step_index: int,
        terminated: bool = False,
        truncated: bool = False,
        timestamp_ns: int | None = None,
    ) -> RLStep:
        """Create a step, rejecting incomplete sensor data instead of zero-filling."""
        timestamps: dict[str, int] = {}
        proprio: dict[str, dict[str, np.ndarray]] = {}
        for side in self.sides:
            proprio[side] = {}
            for signal in self.proprio_signals:
                name = f"{side}/{signal}"
                value, sample_timestamp_ns = _newest(snapshot, name)
                proprio[side][signal] = value
                timestamps[name] = sample_timestamp_ns

        external_torque: dict[str, np.ndarray] = {}
        for side in self.sides:
            name = f"{side}/tau_ext"
            value, sample_timestamp_ns = _newest(snapshot, name)
            external_torque[side] = value
            timestamps[name] = sample_timestamp_ns

        return RLStep(
            proprio=proprio,
            external_torque=external_torque,
            action=np.asarray(action, dtype=np.float32).ravel().copy(),
            reward=np.float32(0.0),
            timestamp_ns=(
                time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
            ),
            sensor_timestamps_ns=timestamps,
            inference_index=int(inference_index),
            chunk_step=int(chunk_step),
            step_index=int(step_index),
            terminated=bool(terminated),
            truncated=bool(truncated),
        )


def _newest(
    snapshot: Mapping[str, Samples], stream_name: str
) -> tuple[np.ndarray, int]:
    samples = snapshot.get(stream_name)
    if samples is None or samples.newest is None:
        raise ValueError(f"RL export is missing required stream {stream_name!r}")
    timestamp_ns = samples.newest_t_ns
    if timestamp_ns is None:
        raise ValueError(f"RL export stream {stream_name!r} has no timestamp")
    return (
        np.asarray(samples.newest, dtype=np.float32).ravel().copy(),
        int(timestamp_ns),
    )
