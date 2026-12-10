"""Moved to :mod:`dfc_program_server.execute` (the program runtime the agent and the
program server share). This name stays so existing imports keep working: it is
the same module object, so patching one patches the other."""

import sys

from dfc_program_server import execute as _moved

sys.modules[__name__] = _moved
