"""Lossless recorded-episode references and source adapters.

The dashboard, teaching, and conversion paths all need to name the same saved
episode without loading it.  :class:`EpisodeRef` is that stable handle;
:class:`EpisodeData` is the source-neutral frame table and external-asset
representation used at format boundaries.
"""

from .model import EpisodeAsset
from .model import EpisodeData
from .model import EpisodeReader
from .model import EpisodeRef
from .oopsie_annotation import normalize_oopsie_annotation
from .oopsie_annotation import oopsie_annotation_attrs
from .oopsie_annotation import oopsie_annotation_is_complete
from .oopsie_annotation import OOPSIE_CATEGORY_LABELS
from .oopsie_annotation import OOPSIE_OUTCOME_FIELDS
from .oopsie_annotation import OOPSIE_OUTCOME_LABELS
from .oopsie_annotation import OOPSIE_SEVERITY_LABELS
from .oopsie_annotation import read_oopsie_annotation_attrs
from .conversion import ConversionSummary
from .conversion import EpisodeSink
from .conversion import EpisodeTransform
from .conversion import convert_episodes
from .lerobot_export import export_lerobot_subset
from .lerobot import LeRobotEpisodeReader
from .sinks import OopsieIdentity
from .sinks import OopsieSink
from .transforms import DfcGripperPositionTransform
from .transforms import GRAV_GRIPPER_WIDTHS
from .transforms import GripperWidthRange

__all__ = [
    "ConversionSummary",
    "DfcGripperPositionTransform",
    "EpisodeAsset",
    "EpisodeData",
    "EpisodeReader",
    "EpisodeRef",
    "normalize_oopsie_annotation",
    "oopsie_annotation_attrs",
    "oopsie_annotation_is_complete",
    "OOPSIE_CATEGORY_LABELS",
    "OOPSIE_OUTCOME_FIELDS",
    "OOPSIE_OUTCOME_LABELS",
    "OOPSIE_SEVERITY_LABELS",
    "read_oopsie_annotation_attrs",
    "EpisodeSink",
    "EpisodeTransform",
    "GRAV_GRIPPER_WIDTHS",
    "GripperWidthRange",
    "LeRobotEpisodeReader",
    "OopsieIdentity",
    "OopsieSink",
    "convert_episodes",
    "export_lerobot_subset",
]
