"""Canonical eval observation: the LeRobot training frame, minus the action.

Eval-time model inputs must match the data the policy was trained on, so rather
than define a second observation schema, :class:`ObservationBuilder` reuses the
collection :class:`~dual_flexiv_control.collection.features.FrameBuilder` with
no teleop sides. The canonical observation IS the LeRobot frame::

    observation.state                     float32 (state_dim,)  per-arm proprio concat
    observation.images.<cam>[_<view>]     uint8   (H, W, 3)     one per RGB camera view
    task                                  str                   language instruction

built from the same selected streams and producer-published metadata as
collection — identical layout by construction, not by convention. Configuration
still selects membership, state signals, and instruction. Endpoint adapters
(:mod:`.adapter`) then map this canonical dict onto each policy server's wire
format.
"""

from __future__ import annotations

import numpy as np

from ..collection.features import FrameBuilder


FORCE_HISTORY_KEY = "observation.force_history"
FORCE_HISTORY_VALID_KEY = "observation.force_history_valid"
FORCE_WRENCH_DIM = 6


class ObservationBuilder:
    """Builds the canonical observation dict from a stream snapshot.

    ``arms`` maps side -> ``ArmCfg``; ``cameras`` maps name -> ``CameraCfg``;
    ``state_signals`` must equal what the policy was trained with — it is
    task-level (``task.state_signals``), shared by collection and eval by
    construction.
    """

    def __init__(
        self,
        arms: dict,
        cameras: dict,
        instruction: str,
        state_signals,
        video: bool = True,
        wrench_history_stream: str = "",
        wrench_history_frames: int = 0,
        wrench_history_hz: float = 15.0,
    ) -> None:
        # No teleop sides: the frame has an empty action, which build() drops.
        self._frames = FrameBuilder(
            arms, [], cameras, instruction, list(state_signals), video=video
        )
        self.layout = self._frames.layout
        self.wrench_history_stream = str(wrench_history_stream)
        self.wrench_history_frames = (
            int(wrench_history_frames) if self.wrench_history_stream else 0
        )
        self.wrench_history_hz = float(wrench_history_hz)
        if self.wrench_history_stream and self.wrench_history_frames <= 0:
            raise ValueError(
                "wrench_history_frames must be positive when force memory is enabled"
            )
        if self.wrench_history_stream and self.wrench_history_hz <= 0:
            raise ValueError(
                "wrench_history_hz must be positive when force memory is enabled"
            )

    # -- canonical layout -------------------------------------------------------

    @property
    def stream_names(self) -> list[str]:
        """Every stream to subscribe to (proprio state + camera views)."""
        return list(
            dict.fromkeys(
                [
                    *self._frames.stream_names,
                    *([self.wrench_history_stream] if self.wrench_history_stream else []),
                ]
            )
        )

    @property
    def state_dim(self) -> int:
        return self._frames.state_dim

    @property
    def image_keys(self) -> list[str]:
        """Canonical image keys, e.g. ``observation.images.wrist_left``."""
        return self._frames.image_keys

    @property
    def image_stream_features(self) -> dict[str, str]:
        """Live RGB stream -> canonical observation feature mapping."""
        return self._frames.image_stream_features

    @property
    def state_names(self) -> list[str]:
        """Semantic labels for the canonical state vector."""
        return list(self._frames.state_names)

    def recording_features(self) -> dict:
        """Observation/image portion of a LeRobot recording schema.

        The wrapped collection builder includes a zero-width placeholder action
        because eval observations have no teleop input. Eval recording replaces
        that placeholder with the policy action layout.
        """
        features = self._frames.features()
        features.pop("action", None)
        if self.wrench_history_stream:
            features[FORCE_HISTORY_KEY] = {
                "dtype": "float32",
                "shape": (self.wrench_history_frames, FORCE_WRENCH_DIM),
            }
            features[FORCE_HISTORY_VALID_KEY] = {
                "dtype": "float32",
                "shape": (self.wrench_history_frames,),
            }
        return features

    def bind_stream_metadata(self, metadata: dict) -> None:
        """Derive observation dimensions from attached producer manifests."""
        self._frames.bind_stream_metadata(metadata)
        if self.wrench_history_stream:
            entry = metadata[self.wrench_history_stream]
            if int(entry.dim) != FORCE_WRENCH_DIM:
                raise ValueError(
                    f"force-memory stream {self.wrench_history_stream!r} has dim {entry.dim}; "
                    f"expected {FORCE_WRENCH_DIM}"
                )
        self.layout = self._frames.layout

    def state_slice(self, side: str, signal: str) -> slice:
        """Where ``(side, signal)`` lands inside ``observation.state``."""
        try:
            return self.layout.state_slice(side, signal)
        except KeyError:
            raise KeyError(
                f"({side!r}, {signal!r}) is not part of observation.state; "
                f"available: {sorted(self.layout._state)}"
            ) from None

    def missing(self, observation: dict) -> list[str]:
        """Subscribed streams with no sample yet in a snapshot (why build() is None)."""
        empty = []
        for name in self.stream_names:
            samples = observation.get(name)
            if samples is None or samples.n == 0:
                empty.append(name)
        return empty

    # -- per-tick assembly -------------------------------------------------------

    def build(self, observation: dict) -> dict | None:
        """Canonical observation dict, or ``None`` while any stream is unproduced.

        ``observation`` maps stream name -> ``Samples`` (from ``brain.observe``).
        ``None`` means the tick is incomplete (a stream not yet warm) and the
        caller should hold.
        """
        frame = self._frames.build(observation, {}, {})
        if frame is None:
            return None
        frame.pop("action")  # zero-length (no teleop sides) — not an observation
        if self.wrench_history_stream:
            samples = observation[self.wrench_history_stream]
            history = np.asarray(samples.data, dtype=np.float32)
            if history.ndim != 2 or history.shape[1] != FORCE_WRENCH_DIM:
                raise ValueError(
                    f"force-memory stream must have shape (time, {FORCE_WRENCH_DIM}), "
                    f"got {history.shape}"
                )
            if history.shape[0] == 0:
                return None
            if history.shape[0] > self.wrench_history_frames:
                history = history[-self.wrench_history_frames :]
            elif history.shape[0] < self.wrench_history_frames:
                history = np.concatenate(
                    [
                        np.repeat(
                            history[:1],
                            self.wrench_history_frames - history.shape[0],
                            axis=0,
                        ),
                        history,
                    ],
                    axis=0,
                )
            frame[FORCE_HISTORY_KEY] = history
            frame[FORCE_HISTORY_VALID_KEY] = (
                np.isfinite(history).all(axis=-1).astype(np.float32)
            )
        return frame
