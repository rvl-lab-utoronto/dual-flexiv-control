"""Semantic transforms for DFC's named state and action vectors."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace

import numpy as np

from ..model import EpisodeData


@dataclass(frozen=True, slots=True)
class GripperWidthRange:
    """Physical opening widths corresponding to DFC's open/closed endpoints."""

    open_width_m: float
    closed_width_m: float

    def __post_init__(self) -> None:
        open_width_m = float(self.open_width_m)
        closed_width_m = float(self.closed_width_m)
        if not math.isfinite(open_width_m) or not math.isfinite(closed_width_m):
            raise ValueError("gripper widths must be finite")
        if closed_width_m < 0 or open_width_m <= closed_width_m:
            raise ValueError(
                "gripper widths must satisfy 0 <= closed_width_m < open_width_m"
            )
        object.__setattr__(self, "open_width_m", open_width_m)
        object.__setattr__(self, "closed_width_m", closed_width_m)

    def physical_width(self, normalized: float) -> float:
        """DFC closed fraction (0=open, 1=closed) to absolute width in metres."""
        value = float(normalized)
        if not math.isfinite(value):
            raise ValueError("normalized gripper value must be finite")
        if value < 0.0 or value > 1.0:
            raise ValueError("normalized gripper value must be within [0, 1]")
        return self.open_width_m + value * (
            self.closed_width_m - self.open_width_m
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "open_width_m": self.open_width_m,
            "closed_width_m": self.closed_width_m,
        }


# Flexiv specifies 100 mm total stroke for the GRAV/GN01. DFC uses opening
# width, not per-jaw travel, so its nominal physical endpoints are 0.100 m/0 m.
GRAV_GRIPPER_WIDTHS = GripperWidthRange(
    open_width_m=0.100,
    closed_width_m=0.0,
)


@dataclass(frozen=True, slots=True)
class DfcGripperPositionTransform:
    """Derive absolute Flexiv gripper commands from DFC's normalized actions.

    The recorded ``action`` vector is retained unchanged. A new
    ``action.gripper_position`` vector is added in the order of the named
    ``<side>.gripper`` entries, with absolute opening widths in metres.

    Stock GRAV/GN01 endpoints are used by default. ``widths_by_side`` supports
    the live ``Gripper.params()`` endpoints or rig overrides when they differ.
    """

    widths_by_side: Mapping[str, GripperWidthRange] = field(default_factory=dict)
    default_widths: GripperWidthRange = GRAV_GRIPPER_WIDTHS
    source_key: str = "action"
    output_key: str = "action.gripper_position"

    def __post_init__(self) -> None:
        if not isinstance(self.default_widths, GripperWidthRange):
            raise TypeError("default_widths must be a GripperWidthRange")
        widths = dict(self.widths_by_side)
        if any(not str(side) for side in widths):
            raise ValueError("gripper width side names must not be empty")
        if any(not isinstance(value, GripperWidthRange) for value in widths.values()):
            raise TypeError("widths_by_side values must be GripperWidthRange instances")
        source_key = str(self.source_key)
        output_key = str(self.output_key)
        if not source_key or not output_key:
            raise ValueError("source_key and output_key must not be empty")
        if source_key == output_key:
            raise ValueError("source_key and output_key must differ")
        object.__setattr__(
            self,
            "widths_by_side",
            {str(side): value for side, value in widths.items()},
        )
        object.__setattr__(self, "source_key", source_key)
        object.__setattr__(self, "output_key", output_key)

    def __call__(self, episode: EpisodeData) -> EpisodeData:
        if not isinstance(episode, EpisodeData):
            raise TypeError("episode must be EpisodeData")
        try:
            source_feature = episode.features[self.source_key]
        except KeyError as exc:
            raise ValueError(
                f"episode {episode.ref.label} has no {self.source_key!r} feature"
            ) from exc
        names = source_feature.get("names")
        if not isinstance(names, (list, tuple)):
            raise ValueError(
                f"feature {self.source_key!r} needs named DFC action columns"
            )

        columns: list[tuple[str, int]] = []
        for index, name in enumerate(names):
            parts = str(name).split(".")
            if len(parts) == 2 and parts[1] == "gripper":
                columns.append((parts[0], index))
        if not columns:
            raise ValueError(
                f"feature {self.source_key!r} has no '<side>.gripper' columns"
            )
        sides = [side for side, _index in columns]
        if len(set(sides)) != len(sides):
            raise ValueError("DFC action feature contains duplicate gripper sides")
        if self.output_key in episode.features or any(
            self.output_key in frame for frame in episode.frames
        ):
            raise ValueError(f"episode already contains {self.output_key!r}")

        ranges = {
            side: self.widths_by_side.get(side, self.default_widths)
            for side in sides
        }
        converted_frames = []
        for frame_index, frame in enumerate(episode.frames):
            try:
                action = np.asarray(frame[self.source_key], dtype=np.float64).ravel()
            except KeyError as exc:
                raise ValueError(
                    f"frame {frame_index} has no {self.source_key!r} value"
                ) from exc
            widths = np.empty(len(columns), dtype=np.float64)
            for output_index, (side, source_index) in enumerate(columns):
                if source_index >= action.size:
                    raise ValueError(
                        f"frame {frame_index} {self.source_key!r} has {action.size} "
                        f"values, but {side!r} gripper is column {source_index}"
                    )
                try:
                    widths[output_index] = ranges[side].physical_width(
                        action[source_index]
                    )
                except ValueError as exc:
                    raise ValueError(
                        f"frame {frame_index} {side!r} gripper: {exc}"
                    ) from exc
            converted = dict(frame)
            converted[self.output_key] = widths
            converted_frames.append(converted)

        features = dict(episode.features)
        features[self.output_key] = {
            "dtype": "float64",
            "shape": [len(sides)],
            "names": [f"{side}.gripper_position" for side in sides],
            "unit": "m",
            "semantics": "absolute opening width command",
        }
        history = episode.transform_history + ({
            "name": "dfc_gripper_position",
            "version": 1,
            "source_key": self.source_key,
            "source_names": [f"{side}.gripper" for side in sides],
            "output_key": self.output_key,
            "device": "Flexiv GRAV/GN01",
            "widths_by_side": {
                side: ranges[side].to_dict() for side in sides
            },
        },)
        return replace(
            episode,
            features=features,
            frames=tuple(converted_frames),
            transform_history=history,
        )
