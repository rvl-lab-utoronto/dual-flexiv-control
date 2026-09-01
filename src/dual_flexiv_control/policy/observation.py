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

from ..collection.features import FrameBuilder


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
    ) -> None:
        # No teleop sides: the frame has an empty action, which build() drops.
        self._frames = FrameBuilder(
            arms, [], cameras, instruction, list(state_signals), video=video
        )
        self.layout = self._frames.layout

    # -- canonical layout -------------------------------------------------------

    @property
    def stream_names(self) -> list[str]:
        """Every stream to subscribe to (proprio state + camera views)."""
        return self._frames.stream_names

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
        return features

    def bind_stream_metadata(self, metadata: dict) -> None:
        """Derive observation dimensions from attached producer manifests."""
        self._frames.bind_stream_metadata(metadata)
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
        return frame
