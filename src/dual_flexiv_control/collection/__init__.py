"""Teleoperated data collection: read FACTR + proprio, command the arms, record.

FACTR-derived follower commands run at :attr:`BrainCfg.rate_hz` (default 200 Hz),
independently from the :attr:`CollectionCfg.frequency_hz` recording loop (default
15 Hz), which samples cameras software-synchronised and exports demonstrations in
the LeRobot format.

* :class:`FrameBuilder` — config -> LeRobot ``features`` + per-tick frame packing.
* :class:`CollectionLoop` — the reusable teleop+record core (testable in-process).
* :class:`CollectionNode` — the spawned-process node wired into the live system.
* :class:`LeRobotRecorder` — the LeRobot dataset sink (lazy ``lerobot`` import).
"""

from .dataset_metadata import add_episode_metadata
from .dataset_metadata import set_episode_annotation
from .dataset_metadata import read_dataset_metadata
from .dataset_metadata import write_dataset_metadata
from .features import FrameBuilder
from .loop import CollectionLoop
from .loop import CollectionNode
from .recorder import LeRobotRecorder
from .recorder import Recorder
from .recorder import RecorderUnavailable

__all__ = [
    "add_episode_metadata",
    "set_episode_annotation",
    "CollectionLoop",
    "CollectionNode",
    "FrameBuilder",
    "LeRobotRecorder",
    "Recorder",
    "RecorderUnavailable",
    "read_dataset_metadata",
    "write_dataset_metadata",
]
