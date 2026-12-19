"""Perception and GPU planning tools usable from ordinary Python and ``run(robot)`` programs.

Importing this package never imports torch or loads model weights.
"""

import os

from .gpu_planning import CuRobo, CuTAMP
from .molmo import Molmo
from .perception import FastFoundationStereo, FoundationStereo, SAM3, SegmentationResult, StereoResult
from .transport import ToolError, ToolUnavailable


GPU_CLIENTS = {"molmo": Molmo, "curobo": CuRobo, "cutamp": CuTAMP}


class ToolLibrary:
    """Named callables, registered by the host and exposed to policy programs.

    Add a tool with ``register(name, callable)`` before starting a policy. Tools
    are available both as attributes and through ``call(name, ...)``.
    """

    def __init__(self):
        self._tools = {}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    def register(self, name: str, tool) -> None:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise ValueError("tool name must be a public Python identifier")
        if name in self._tools or hasattr(type(self), name):
            raise ValueError(f"tool name already used: {name}")
        if not callable(tool):
            raise TypeError("tool must be callable")
        self._tools[name] = tool

    def __getattr__(self, name):
        try:
            return self._tools[name]
        except KeyError:
            raise AttributeError(f"unknown tool {name!r}; available: {self.names}") from None

    def call(self, name: str, *args, **kwargs):
        if name not in self._tools:
            raise ToolError(f"unknown tool {name!r}; available: {self.names}")
        return self._tools[name](*args, **kwargs)

    def declaration(self, name: str) -> dict:
        """Describe a registered tool or its public method without invoking it."""
        import inspect

        from .declarations import topic_declaration

        root, dot, method = name.partition(".")
        target = self._tools.get(root)
        if dot:
            if method.startswith("_") or not method.isidentifier():
                raise ToolError(f"unknown method {name!r}")
            target = getattr(target, method, None)
        if not callable(target):
            raise ToolError(f"unknown tool {name!r}")
        topic = "robot.tools." + name
        declaration = topic_declaration(topic, {"signature": topic + str(inspect.signature(target))})
        if declaration is None:
            raise ToolError(f"no signature for {name!r}")
        return declaration


#: How long a program's tool call waits for a server that is serving another caller.
BUSY_WAIT_S = 5.0


def build_tools(cfg) -> ToolLibrary:
    """Build lightweight clients; blank URLs fail only if that tool is called."""
    library = ToolLibrary()
    library.register("sam3", SAM3(cfg.sam3_url, timeout_s=cfg.timeout_s))
    library.register(
        "foundationstereo", FoundationStereo(cfg.foundationstereo_url, timeout_s=cfg.timeout_s)
    )
    library.register(
        "foundationstereo_fast",
        FastFoundationStereo(cfg.foundationstereo_fast_url, timeout_s=cfg.timeout_s),
    )
    for name, client in GPU_CLIENTS.items():
        url = getattr(cfg, name + "_url", "") or os.environ.get("DFC_" + name.upper() + "_URL", "")
        library.register(name, client(url, timeout_s=cfg.timeout_s))
    # A program's call waits its turn: the depth streams share these servers,
    # and a server answers "busy" to a call that overlaps another.
    for name in library.names:
        getattr(library, name)._endpoint.busy_wait_s = BUSY_WAIT_S
    return library


__all__ = [
    "GPU_CLIENTS", "CuRobo", "CuTAMP", "Molmo", "ToolLibrary", "ToolError", "ToolUnavailable", "SAM3", "FoundationStereo", "FastFoundationStereo",
    "SegmentationResult", "StereoResult", "build_tools",
]
