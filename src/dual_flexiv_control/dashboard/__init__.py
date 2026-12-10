"""Experiment dashboard for the Flexiv rig: a NiceGUI page over the session daemon.

The left column drives experiments (pick a task, then launch collection or
eval); the right side shows Viser for 3D, Plotly Dash for live plots, camera
feeds, Storage, Policy Learning and logs. The page never owns hardware: it
talks to the session daemon over its control socket, and the viewers are
separate processes that read the shared-memory streams.

* :mod:`~.launch`: the ``dfc-dashboard`` console script.
* :mod:`~.page`, :mod:`~.content`, :mod:`~.calibrate`, :mod:`~.skill_panel`,
  :mod:`~.storage_panel`, :mod:`~.learning`: the page and its panels.
* :mod:`~.stx`, :mod:`~.fold`, :mod:`~.camera_stream`: layout primitives and
  the camera feed.
* :mod:`~.bus`: the daemon link shared by every open browser page.
* :mod:`~.logic`: page CSS, layout constants and functions that only compute.
* :mod:`~.session`, :mod:`~.runner`, :mod:`~.tasks`, :mod:`~.arms`,
  :mod:`~.cameras`, :mod:`~.storage`, :mod:`~.training` and the rest: what the
  panels call. None of them imports NiceGUI, so the daemon, the viewers and the
  tests can use them without a browser stack.

Storage replays use a lazy, isolated Rerun viewer (:mod:`~.replay`), started
only when an episode is opened.
"""

from __future__ import annotations

__all__ = ["tasks", "runner", "training", "cameras", "editor", "arms", "cluster"]
