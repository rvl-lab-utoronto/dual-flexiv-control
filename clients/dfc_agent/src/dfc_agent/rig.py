"""Moved to :mod:`dfc_program_server.rig` (the program runtime the agent and the
program server share). This name stays so existing imports keep working: it is
the same module object, so patching one patches the other."""

import sys

from dfc_program_server import rig as _moved

sys.modules[__name__] = _moved
