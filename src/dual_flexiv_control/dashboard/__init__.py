"""Streamlit controls and visualization for the bimanual Flexiv setup.

A small Streamlit app whose left column drives experiments — pick a task from the
``conf/task`` group, then launch **collection** (teleop demos) or **eval** (policy
rollouts) — and whose right side embeds Viser for 3D plus Plotly Dash for live
plots. Viser consumes the system's shared-memory streams at 3 Hz and Plotly Dash
at 20 Hz. Storage replays use a lazy, isolated Rerun viewer.

Visualization is deliberately non-authoritative: Streamlit hosts controls,
while isolated ``ProcessNode`` consumers discover producer streams and own the
scene and plots respectively.

Layering (kept import-light so :mod:`~.tasks` works without Rerun/Streamlit):

* :mod:`~.tasks`      — enumerate launchable tasks from ``conf/task/*.yaml``.
* :mod:`~.runner`     — session launch/status facade (no telemetry reads).
* :mod:`~.training`   — launch and persist OpenPI policy-learning jobs.
* :mod:`~.app`        — the Streamlit page wiring it together.

The deprecated Rerun *live-stream* backend remains behind
:mod:`dual_flexiv_control.rerun`; only :mod:`~.replay` is used by the dashboard,
and it imports/starts Rerun only when an episode is opened.

Run it with the ``dfc-dashboard`` console script (``streamlit run`` under the
hood); see :mod:`~.launch`.
"""

from __future__ import annotations

__all__ = ["tasks", "runner", "training", "cameras", "editor", "arms", "cluster"]
