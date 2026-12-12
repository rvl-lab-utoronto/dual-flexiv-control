"""Client library for dual-flexiv-control streaming policies.

A policy program built on this package runs as its own process on the rig
machine. It reads the robot's live streams straight from shared memory and
streams absolute joint-position targets to the control service over a local
socket. It does not import the control service.
"""

from .client import Episode
from .client import PolicyClient
from .client import Rate
from .client import StaleDataError
from .protocol import PROTOCOL_VERSION
from .protocol import ProtocolError
from .protocol import socket_path
from .ring import RING_VERSION
from .ring import RingFormatError
from .ring import RingNotReady
from .ring import RingReader
from .ring import Samples
from .session import Session
from .streams import StreamInfo
from .streams import StreamNotFound
from .streams import Streams

__version__ = "0.1.0"

__all__ = [
    "Episode",
    "PROTOCOL_VERSION",
    "PolicyClient",
    "ProtocolError",
    "RING_VERSION",
    "Rate",
    "RingFormatError",
    "RingNotReady",
    "RingReader",
    "Samples",
    "Session",
    "StaleDataError",
    "StreamInfo",
    "StreamNotFound",
    "Streams",
    "socket_path",
]
