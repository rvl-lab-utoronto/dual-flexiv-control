"""Plot definitions, incremental buffers, and the Plotly Dash application."""

from __future__ import annotations

import logging
import sqlite3
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..interfaces.factr.interface import TELEMETRY_SCALAR_FIELDS
from ..interfaces.factr.interface import TELEMETRY_VECTOR_FIELDS
from ..visualization import schema
from .history import PlotHistoryArchive

HISTORY_LENGTH = 1024
# Increment when a live Dash process must be rebuilt rather than merely picking
# up an asset file.  The dashboard uses this to roll only the plot consumer.
PLOT_VIEW_REVISION = 22
PLOT_HEIGHT_PX = 189
PLOT_VALUE_HEIGHT_PX = 28
PLOT_CARD_HEIGHT_PX = PLOT_HEIGHT_PX + PLOT_VALUE_HEIGHT_PX
HISTORY_FLUSH_PERIOD_S = 1.0
log = logging.getLogger(__name__)
COLORS = (
    "#4ea1ff", "#ff8c50", "#55c97a", "#d783ff", "#ffd15c",
    "#49d6cf", "#ff6685", "#aab5c4",
)
GRIPPER_GRID_SIGNALS = ("gripper_width", "gripper_force", "gripper_moving")
FOLLOWER_GRID_SIGNALS = (
    "eef", "q", "dq", "tau", "tau_ext", "tau_interact", "ft_sensor_raw",
    "wrench", "eef_vel",
    *GRIPPER_GRID_SIGNALS,
)
LEADER_GRID_SIGNALS = tuple(
    signal for signal in schema.FACTR_TITLES
    if signal != "applied_torque_nm"  # legacy alias of calculated_torque_nm
)
POLICY_COMM_SIGNALS = ("packets", "latency_ms")
POLICY_PREDICTION_SIGNALS = ("raw_prediction", "q_horizon", "eef_horizon")
POLICY_GRID_SIGNALS = (*POLICY_COMM_SIGNALS, *POLICY_PREDICTION_SIGNALS)
PLOT_SECTIONS = {
    "follower": (
        (
            "joint-readings",
            "Joint readings",
            ("q", "dq", "tau", "tau_ext", "tau_interact"),
        ),
        (
            "cartesian-readings",
            "Cartesian / force-torque readings",
            ("eef", "eef_vel", "wrench", "ft_sensor_raw"),
        ),
        (
            "gripper-readings",
            "Gripper readings",
            GRIPPER_GRID_SIGNALS,
        ),
    ),
    "leader": (
        (
            "joint-readings",
            "Joint readings",
            ("q", "raw", "raw_q_rad", "model_q_rad", "model_dq_rad_s"),
        ),
        (
            "torque-current",
            "Torque and current",
            (
                "limit_torque_nm",
                "null_torque_nm",
                "gravity_torque_nm",
                "friction_torque_nm",
                "force_feedback_torque_nm",
                "calculated_torque_nm",
                "commanded_torque_nm",
                "present_current_raw",
                "current_estimated_torque_nm",
            ),
        ),
        (
            "calibration-targets",
            "Calibration and targets",
            (
                "home_error_rad",
                "joint_offsets_rad",
                "model_signs",
                "null_space_target_rad",
            ),
        ),
        (
            "gains-state",
            "Gains and state",
            (
                "friction_gain",
                "null_space_gain",
                "leader_torque_gain",
                "leader_torque_gain_target",
                "leader_torque_enabled",
                "grav_comp_gain",
                "grav_comp_gain_target",
                "force_feedback_gain",
                "force_feedback_gain_target",
            ),
        ),
        ("gripper-readings", "Gripper readings", ("grip",)),
        ("timing", "Timing", ("stamp_monotonic_ns",)),
    ),
    "policy": (
        (
            "predictions",
            "Policy predictions",
            POLICY_PREDICTION_SIGNALS,
        ),
        ("communications", "Policy communications", POLICY_COMM_SIGNALS),
    ),
}
POLICY_COUNTER_LABELS = ("sent", "received", "errors", "in flight")
TAB_EMPTY_MESSAGES = {
    "leader": "No leader samples yet — waiting for the FACTR streams.",
    "follower": "No follower samples — the Flexiv arms may be disconnected.",
    "policy": "No policy samples yet — these streams appear during evaluation.",
}
PROPRIO_DIMS = {
    "q": 7, "dq": 7, "tau": 7, "tau_ext": 7, "tau_interact": 7,
    "ft_sensor_raw": 6, "wrench": 6, "eef": 3, "eef_vel": 6,
    "gripper_width": 1, "gripper_force": 1, "gripper_moving": 1,
}


@dataclass(frozen=True, slots=True)
class PlotSpec:
    key: str
    stream_name: str
    tab: str
    route: schema.StreamRoute
    dim: int
    title: str
    order: int

    @property
    def graph_id(self) -> str:
        return "plot-" + self.key.replace("/", "-").replace("_", "-")


def component_labels(route: schema.StreamRoute, dim: int) -> tuple[str, ...]:
    if route.kind == "policy" and route.signal == "packets":
        labels = POLICY_COUNTER_LABELS
    elif route.kind == "policy" and route.signal == "latency_ms":
        labels = ("ms",)
    elif route.signal == "raw_prediction":
        labels = tuple(
            "gripper" if i == dim - 1 else f"a[{i}]"
            for i in range(dim)
        )
    elif (
        route.signal in (
            "q", "dq", "tau", "tau_ext", "tau_interact", "leader", "q_horizon"
        )
        or "torque" in route.signal
        or route.signal == "present_current_raw"
    ):
        labels = tuple(f"J{i + 1}" for i in range(dim))
    elif route.signal in ("wrench", "ft_sensor_raw"):
        labels = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
    elif route.signal in ("eef", "eef_horizon"):
        labels = ("x", "y", "z")
    elif route.signal == "eef_vel":
        labels = ("vx", "vy", "vz", "wx", "wy", "wz")
    elif route.signal == "gripper_width":
        labels = ("m",)
    elif route.signal == "gripper_force":
        labels = ("N",)
    elif route.signal == "gripper_moving":
        labels = ("moving",)
    else:
        labels = ()
    return tuple(labels[i] if i < len(labels) else f"[{i}]" for i in range(dim))


def plot_grid_order(route: schema.StreamRoute, signal: str) -> int:
    """Stable row-major order: each signal is ``left | right``."""
    if route.kind == "proprio":
        rows = FOLLOWER_GRID_SIGNALS
    elif route.kind == "factr":
        rows = LEADER_GRID_SIGNALS
    else:
        rows = POLICY_GRID_SIGNALS
    try:
        row = rows.index(signal)
    except ValueError:
        row = len(rows)
    if route.kind == "policy":
        return row
    try:
        column = schema.SIDES.index(route.side)
    except ValueError:
        column = 0
    return 2 * row + column


def _plot_specs() -> tuple[PlotSpec, ...]:
    specs = []
    for signal in FOLLOWER_GRID_SIGNALS:
        for side in schema.SIDES:
            route = schema.StreamRoute("proprio", side, signal)
            stream_signal = "gripper" if signal in GRIPPER_GRID_SIGNALS else signal
            specs.append(PlotSpec(
                key=f"follower/{side}/{signal}",
                stream_name=f"{side}/{stream_signal}",
                tab="follower",
                route=route,
                dim=PROPRIO_DIMS[signal],
                title=f"{side.title()} · {schema.PROPRIO_TITLES[signal]}",
                order=plot_grid_order(route, signal),
            ))
    for signal in LEADER_GRID_SIGNALS:
        for side in schema.SIDES:
            route = schema.StreamRoute("factr", side, signal)
            if signal in ("q", "grip"):
                stream_name = f"factr/{side}"
                dim = 7 if signal == "q" else 1
            elif signal == "raw":
                stream_name, dim = f"factr/raw/{side}", 8
            elif signal in TELEMETRY_VECTOR_FIELDS:
                stream_name = f"factr/telemetry/{side}/{signal}"
                dim = 7
            elif signal in TELEMETRY_SCALAR_FIELDS:
                stream_name = f"factr/telemetry/{side}/{signal}"
                dim = 1
            else:  # guarded by FACTR_TITLES; fail loudly if contracts diverge
                raise ValueError(f"no Plotly stream mapping for FACTR signal {signal!r}")
            specs.append(PlotSpec(
                key=f"leader/{side}/{signal}",
                stream_name=stream_name,
                tab="leader",
                route=route,
                dim=dim,
                title=f"{side.title()} · {schema.FACTR_TITLES[signal]}",
                order=plot_grid_order(route, signal),
            ))
    policy_titles = {
        "packets": "Policy server · packets",
        "latency_ms": "Policy server · round-trip latency",
    }
    for signal, dim in (("packets", 4), ("latency_ms", 1)):
        route = schema.StreamRoute("policy", None, signal)
        specs.append(PlotSpec(
            key=f"policy/{signal}",
            stream_name="eval/policy_comm",
            tab="policy",
            route=route,
            dim=dim,
            title=policy_titles[signal],
            order=plot_grid_order(route, signal),
        ))
    prediction_titles = {
        "raw_prediction": "Raw policy prediction at horizon (unitless)",
        "q_horizon": "Predicted joint target at horizon (rad)",
        "eef_horizon": "Predicted TCP position at horizon (m)",
    }
    for signal, dim in (("raw_prediction", 8), ("q_horizon", 7), ("eef_horizon", 3)):
        for side in schema.SIDES:
            stream_name = f"eval/{side}/{signal}"
            route = schema.parse_stream_name(stream_name)
            specs.append(PlotSpec(
                key=f"policy/{side}/{signal}",
                stream_name=stream_name,
                tab="policy",
                route=route,
                dim=dim,
                title=f"{side.title()} · {prediction_titles[signal]}",
                order=plot_grid_order(route, signal),
            ))
    return tuple(specs)


PLOT_SPECS = _plot_specs()
SPEC_BY_KEY = {spec.key: spec for spec in PLOT_SPECS}
SPECS_BY_STREAM: dict[str, tuple[PlotSpec, ...]] = {
    name: tuple(spec for spec in PLOT_SPECS if spec.stream_name == name)
    for name in {spec.stream_name for spec in PLOT_SPECS}
}


@dataclass
class _Series:
    points: deque[tuple[int, float, np.ndarray]] = field(
        default_factory=lambda: deque(maxlen=HISTORY_LENGTH)
    )
    version: int = 0

    def append(
        self, timestamp: float, value: np.ndarray
    ) -> tuple[int, float, np.ndarray]:
        self.version += 1
        point = (self.version, float(timestamp), value.copy())
        self.points.append(point)
        return point


class PlotStore:
    """Thread-safe bridge from polling to live RAM and chunked disk history."""

    def __init__(self, history_root: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._history_root = None if history_root is None else Path(history_root)
        self._archive: PlotHistoryArchive | None = None
        self._series = {spec.key: _Series() for spec in PLOT_SPECS}
        self._epoch = 0
        self._run_id: str | None = None
        self._origin_t_ns: int | None = None

    def attach(self, run_id: str) -> None:
        with self._lock:
            if self._run_id == run_id:
                return
            self._reset(run_id)

    def detach(self) -> None:
        with self._lock:
            if self._run_id is not None:
                self._reset(None)

    def _reset(self, run_id: str | None) -> None:
        self._close_archive()
        self._epoch += 1
        self._run_id = run_id
        self._origin_t_ns = None
        self._series = {spec.key: _Series() for spec in PLOT_SPECS}
        if run_id is not None and self._history_root is not None:
            try:
                self._archive = PlotHistoryArchive(self._history_root, run_id)
            except (OSError, RuntimeError, sqlite3.Error):
                log.exception(
                    "could not open Plotly disk history for run %s; using RAM only",
                    run_id,
                )
                self._archive = None
            else:
                self._origin_t_ns = self._archive.origin_t_ns
                self._series = {
                    spec.key: _Series(version=self._archive.last_version(spec.key))
                    for spec in PLOT_SPECS
                }

    def _close_archive(self) -> None:
        if self._archive is None:
            return
        try:
            self._archive.close()
        except (OSError, sqlite3.Error):
            log.exception("could not close Plotly disk history")
        self._archive = None

    def append(self, key: str, value, t_ns: int) -> bool:
        spec = SPEC_BY_KEY[key]
        vector = np.asarray(value, dtype=np.float64).reshape(-1)
        if vector.size != spec.dim or not np.isfinite(vector).all():
            return False
        with self._lock:
            if self._origin_t_ns is None:
                self._origin_t_ns = (
                    self._archive.set_origin(int(t_ns))
                    if self._archive is not None else int(t_ns)
                )
            timestamp = (int(t_ns) - self._origin_t_ns) / 1e9
            point = self._series[key].append(timestamp, vector)
            if self._archive is not None:
                self._archive.append(key, *point)
        return True

    def flush(self) -> None:
        with self._lock:
            if self._archive is None:
                return
            try:
                self._archive.flush()
            except (OSError, sqlite3.Error):
                log.exception("could not flush Plotly disk history")

    def close(self) -> None:
        with self._lock:
            self._close_archive()

    def _metadata(self, requested_keys: set[str] | None) -> tuple[list[str], dict | None]:
        available = {
            key for key, buffer in self._series.items()
            if buffer.points
        }
        if self._archive is not None:
            available.update(self._archive.available())
            time_range = self._archive.bounds(requested_keys)
        else:
            time_starts = []
            time_ends = []
            for key, buffer in self._series.items():
                if requested_keys is not None and key not in requested_keys:
                    continue
                if buffer.points:
                    time_starts.append(buffer.points[0][1])
                    time_ends.append(buffer.points[-1][1])
            time_range = (
                {"min": min(time_starts), "max": max(time_ends)}
                if time_starts else None
            )
        return sorted(available), time_range

    def history_snapshot(
        self,
        center: float,
        *,
        span_s: float,
        keys: set[str],
        max_samples: int = HISTORY_LENGTH,
    ) -> dict:
        """Load a bounded browser window around ``center`` from disk history."""
        with self._lock:
            available, time_range = self._metadata(keys)
            if time_range is None:
                return {
                    "epoch": self._epoch,
                    "run_id": self._run_id,
                    "available": available,
                    "time_range": None,
                    "window": None,
                    "series": {},
                }
            lower, upper = float(time_range["min"]), float(time_range["max"])
            span_s = max(0.001, float(span_s))
            start, end = float(center) - span_s / 2.0, float(center) + span_s / 2.0
            if start < lower:
                end += lower - start
                start = lower
            if end > upper:
                start -= end - upper
                end = upper
            start = max(lower, start)
            end = min(upper, max(start, end))
            series = {}
            for key in keys:
                if self._archive is not None:
                    try:
                        points = self._archive.window(
                            key, start, end, max_points=max_samples
                        )
                    except (OSError, sqlite3.Error):
                        log.exception("could not read Plotly history for %s", key)
                        points = []
                else:
                    points = [
                        point for point in self._series[key].points
                        if start <= point[1] <= end
                    ]
                if not points:
                    continue
                series[key] = {
                    "version": points[-1][0],
                    "x": [point[1] for point in points],
                    "y": np.stack([point[2] for point in points]),
                }
            return {
                "epoch": self._epoch,
                "run_id": self._run_id,
                "available": available,
                "time_range": time_range,
                "window": {"min": start, "max": end},
                "series": series,
            }

    def live_snapshot(self, *, keys: set[str]) -> dict:
        """Return the contiguous full-rate suffix retained for live plotting."""
        return self.snapshot(keys=keys)

    def snapshot(
        self,
        cursors: dict[str, int] | None = None,
        *,
        keys: set[str] | None = None,
    ) -> dict:
        cursors = cursors or {}
        requested_keys = None if keys is None else set(keys)
        with self._lock:
            series = {}
            for key, buffer in self._series.items():
                if requested_keys is not None and key not in requested_keys:
                    continue
                cursor = int(cursors.get(key, 0))
                fresh = [point for point in buffer.points if point[0] > cursor]
                if not fresh:
                    continue
                series[key] = {
                    "version": fresh[-1][0],
                    "x": [point[1] for point in fresh],
                    "y": np.stack([point[2] for point in fresh]),
                }
            available, time_range = self._metadata(requested_keys)
            return {
                "epoch": self._epoch,
                "run_id": self._run_id,
                "available": available,
                "time_range": time_range,
                "series": series,
            }


def empty_figure(spec: PlotSpec) -> dict:
    labels = component_labels(spec.route, spec.dim)
    return {
        "data": [
            {
                # One page owns 56 small plots. SVG line traces avoid exhausting
                # the browser's limited WebGL contexts; incremental extension
                # keeps their contiguous 1024-point windows inexpensive while
                # the UI publishes every pending stream sample at 3 Hz.
                "type": "scatter",
                "mode": "lines",
                "name": label,
                "x": [],
                "y": [],
                "line": {"color": COLORS[i % len(COLORS)], "width": 1.5},
                "hovertemplate": "%{x:.2f}s · %{y:.4g}<extra>" + label + "</extra>",
            }
            for i, label in enumerate(labels)
        ],
        "layout": {
            "title": {"text": spec.title, "font": {"size": 14}, "x": 0.02},
            "template": "plotly_dark",
            "paper_bgcolor": "#111722",
            "plot_bgcolor": "#111722",
            "margin": {"l": 48, "r": 16, "t": 42, "b": 38},
            "height": PLOT_HEIGHT_PX,
            "hovermode": "x unified",
            "uirevision": spec.key,
            "shapes": [{
                "name": "scrub-playhead",
                "type": "line",
                "xref": "x",
                "yref": "paper",
                "x0": 0.0,
                "x1": 0.0,
                "y0": 0.0,
                "y1": 1.0,
                "line": {"color": "#f4d35e", "width": 1.5},
                "layer": "above",
                "visible": False,
            }],
            "legend": {
                "orientation": "h", "yanchor": "bottom", "y": 1.01,
                "xanchor": "right", "x": 1.0, "font": {"size": 10},
            },
            "xaxis": {"title": {"text": "elapsed (s)"}, "showgrid": True},
            "yaxis": {"showgrid": True, "zeroline": False},
        },
    }


def history_figure(
    spec: PlotSpec,
    series: dict | None,
    *,
    x_range: tuple[float, float] | None = None,
) -> dict:
    """Build a newly mounted graph from its complete retained history."""
    figure = empty_figure(spec)
    if x_range is not None:
        figure["layout"]["xaxis"]["range"] = [float(x_range[0]), float(x_range[1])]
    if series is None:
        return figure
    matrix = series["y"]
    x_values = series["x"]
    for index, trace in enumerate(figure["data"]):
        trace["x"] = x_values
        trace["y"] = matrix[:, index].tolist()
    return figure


def create_dash_app(store: PlotStore, rate_hz: float):
    """Build one single-process Dash app over the consumer-owned store."""
    from pathlib import Path

    from dash import Dash
    from dash import Input
    from dash import Output
    from dash import State
    from dash import dcc
    from dash import html
    from dash import no_update

    assets = Path(__file__).resolve().parent / "assets"
    app = Dash(
        __name__, assets_folder=str(assets), title="dual-flexiv live plots",
        update_title=None,
    )

    def section_grid(specs: tuple[PlotSpec, ...]):
        return html.Div(
            [
                html.Div(
                    [
                        dcc.Graph(
                            id=spec.graph_id,
                            figure=empty_figure(spec),
                            responsive=True,
                            style={"height": f"{PLOT_HEIGHT_PX}px"},
                            # Keep the wheel available to scroll the multi-plot
                            # page. Axis inspection remains available through
                            # drag/pan and fullscreen.
                            config={"displaylogo": False, "scrollZoom": False},
                            className="plot-graph",
                        ),
                        html.Div(
                            "waiting for samples",
                            className="plot-current-value",
                            **{"data-plot-key": spec.key},
                        ),
                    ],
                    className="plot-card",
                    style={"height": f"{PLOT_CARD_HEIGHT_PX}px"},
                )
                for spec in sorted(
                    specs,
                    key=lambda candidate: candidate.order,
                )
            ],
            className="plot-grid",
        )

    def sections(tab: str):
        section_components = []
        assigned_signals = set()
        for index, (key, label, signals) in enumerate(PLOT_SECTIONS[tab]):
            signal_set = set(signals)
            assigned_signals.update(signal_set)
            specs = tuple(
                spec
                for spec in PLOT_SPECS
                if spec.tab == tab and spec.route.signal in signal_set
            )
            property_count = len(signals)
            section_components.append(
                html.Details(
                    [
                        html.Summary(
                            [
                                html.Span("☰", className="plot-section-hamburger"),
                                html.Span(label, className="plot-section-title"),
                                html.Span(
                                    f"{property_count} "
                                    f"{'property' if property_count == 1 else 'properties'}",
                                    className="plot-section-count",
                                ),
                                html.Span("⌄", className="plot-section-chevron"),
                            ],
                            className="plot-section-summary",
                        ),
                        section_grid(specs),
                    ],
                    id=f"{tab}-section-{key}",
                    className="plot-section",
                    open=index == 0,
                )
            )

        tab_signals = {spec.route.signal for spec in PLOT_SPECS if spec.tab == tab}
        if assigned_signals != tab_signals:
            missing = sorted(tab_signals - assigned_signals)
            extra = sorted(assigned_signals - tab_signals)
            raise ValueError(
                f"invalid {tab} Plotly sections: missing={missing}, extra={extra}"
            )
        return html.Div(section_components, className="plot-sections")

    def tab_contents(tab: str):
        return html.Div([
            html.Div(
                TAB_EMPTY_MESSAGES[tab],
                id=f"{tab}-empty-state",
                className="tab-empty-state",
            ),
            sections(tab),
        ])

    interval_ms = max(1, round(1000.0 / float(rate_hz)))
    app.layout = html.Div([
        dcc.Store(id="plot-cursors", storage_type="memory"),
        dcc.Store(id="scrub-range", storage_type="memory"),
        dcc.Interval(id="plot-tick", interval=interval_ms, n_intervals=0),
        html.Div([
            dcc.Checklist(
                id="scrub-live",
                options=[{"label": "Follow live", "value": "live"}],
                value=["live"],
                inline=True,
                className="scrub-live",
                inputClassName="scrub-live-input",
                labelClassName="scrub-live-label",
            ),
            html.Div(
                dcc.Slider(
                    id="time-scrubber",
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    value=0.0,
                    marks={0.0: "0.00s", 1.0: "1.00s"},
                    disabled=True,
                    updatemode="mouseup",
                    tooltip={"placement": "bottom", "always_visible": False},
                ),
                className="scrub-slider",
            ),
            html.Output("0.000 s", id="scrub-time-label", className="scrub-time-label"),
            html.Div(
                "waiting for streams", id="stream-status", className="stream-status"
            ),
        ], className="plot-toolbar"),
        dcc.Tabs(
            id="plot-tabs", value="leader", persistence=True,
            parent_className="plot-tabs-parent", className="plot-tabs",
            children=[
                dcc.Tab(
                    label="Leader", value="leader", children=tab_contents("leader"),
                    className="plot-tab", selected_className="plot-tab selected",
                ),
                dcc.Tab(
                    label="Follower", value="follower", children=tab_contents("follower"),
                    className="plot-tab", selected_className="plot-tab selected",
                ),
                dcc.Tab(
                    label="Policy", value="policy", children=tab_contents("policy"),
                    className="plot-tab", selected_className="plot-tab selected",
                ),
            ],
        ),
    ], className="plot-app")

    figure_outputs = [Output(spec.graph_id, "figure") for spec in PLOT_SPECS]
    extend_outputs = [Output(spec.graph_id, "extendData") for spec in PLOT_SPECS]

    @app.callback(
        *figure_outputs,
        *extend_outputs,
        *(Output(f"{tab}-empty-state", "className") for tab in TAB_EMPTY_MESSAGES),
        Output("plot-cursors", "data"),
        Output("stream-status", "children"),
        Output("scrub-range", "data"),
        Input("plot-tick", "n_intervals"),
        State("plot-tabs", "value"),
        State("plot-cursors", "data"),
    )
    def update_plots(_tick, active_tab, cursor_state):
        initial_load = cursor_state is None
        cursor_state = cursor_state or {"epoch": None, "versions": {}}
        if active_tab not in TAB_EMPTY_MESSAGES:
            active_tab = "leader"
        active_specs = tuple(spec for spec in PLOT_SPECS if spec.tab == active_tab)
        active_keys = {spec.key for spec in active_specs}

        # Dash unmounts the inactive Tab children.  Do not advance their cursors:
        # an extendData prop is only the newest increment, so an unmounted graph
        # cannot accumulate those updates for when it is mounted again.
        tab_changed = cursor_state.get("active_tab") != active_tab
        rebuild_active = initial_load or tab_changed
        if rebuild_active:
            snapshot = store.live_snapshot(keys=active_keys)
        else:
            snapshot = store.snapshot(
                cursor_state.get("versions"),
                keys=active_keys,
            )
        epoch_changed = cursor_state.get("epoch") != snapshot["epoch"]
        if epoch_changed and not rebuild_active:
            # Versions belong to the previous run and may be greater than every
            # version in the new store, so retry from zero after an epoch change.
            snapshot = store.live_snapshot(keys=active_keys)
        rebuild_active = rebuild_active or epoch_changed
        status = (
            f"stream {snapshot['run_id']} · UI {rate_hz:g} Hz · full-rate data · disk history"
            if snapshot["run_id"] else f"waiting for streams · UI {rate_hz:g} Hz"
        )
        status += " · double-click plot to expand"
        available = set(snapshot["available"])
        empty_classes = [
            "tab-empty-state hidden"
            if any(spec.key in available for spec in PLOT_SPECS if spec.tab == tab)
            else "tab-empty-state"
            for tab in TAB_EMPTY_MESSAGES
        ]

        if rebuild_active:
            # A selected Tab's graphs are freshly mounted, so replace their base
            # figures with the retained history instead of sending an increment.
            # A run change also clears the inactive figure props before their next
            # full rebuild.
            figures = [
                empty_figure(spec) if epoch_changed and not initial_load else no_update
                for spec in PLOT_SPECS
            ]
            versions = (
                {} if epoch_changed else dict(cursor_state.get("versions") or {})
            )
            for spec in active_specs:
                fresh = snapshot["series"].get(spec.key)
                figures[PLOT_SPECS.index(spec)] = history_figure(spec, fresh)
                if fresh is None:
                    versions.pop(spec.key, None)
                else:
                    versions[spec.key] = fresh["version"]
            return [
                *figures,
                *([no_update] * len(PLOT_SPECS)),
                *empty_classes,
                {
                    "epoch": snapshot["epoch"],
                    "active_tab": active_tab,
                    "versions": versions,
                },
                status,
                snapshot["time_range"],
            ]

        versions = dict(cursor_state.get("versions") or {})
        extensions = []
        for spec in PLOT_SPECS:
            fresh = snapshot["series"].get(spec.key)
            if fresh is None:
                extensions.append(no_update)
                continue
            matrix = fresh["y"]
            x_values = fresh["x"]
            extensions.append([
                {
                    "x": [x_values for _ in range(spec.dim)],
                    "y": [matrix[:, i].tolist() for i in range(spec.dim)],
                },
                list(range(spec.dim)),
                HISTORY_LENGTH,
            ])
            versions[spec.key] = fresh["version"]
        return [
            *([no_update] * len(PLOT_SPECS)),
            *extensions,
            *empty_classes,
            {
                "epoch": snapshot["epoch"],
                "active_tab": active_tab,
                "versions": versions,
            },
            status,
            snapshot["time_range"],
        ]

    scrub_figure_outputs = [
        Output(spec.graph_id, "figure", allow_duplicate=True)
        for spec in PLOT_SPECS
    ]

    @app.callback(
        *scrub_figure_outputs,
        Output("plot-cursors", "data", allow_duplicate=True),
        Output("plot-tick", "disabled"),
        Input("time-scrubber", "value"),
        Input("plot-tabs", "value"),
        Input("scrub-live", "value"),
        State("plot-cursors", "data"),
        prevent_initial_call=True,
    )
    def scrub_plots(selected_time, active_tab, live_values, cursor_state):
        if active_tab not in TAB_EMPTY_MESSAGES:
            active_tab = "leader"
        active_specs = tuple(spec for spec in PLOT_SPECS if spec.tab == active_tab)
        active_keys = {spec.key for spec in active_specs}
        follow_live = "live" in (live_values or [])

        if follow_live:
            snapshot = store.live_snapshot(keys=active_keys)
            figures = [no_update] * len(PLOT_SPECS)
            versions = (
                {}
                if not cursor_state or cursor_state.get("epoch") != snapshot["epoch"]
                else dict(cursor_state.get("versions") or {})
            )
            for spec in active_specs:
                fresh = snapshot["series"].get(spec.key)
                figures[PLOT_SPECS.index(spec)] = history_figure(spec, fresh)
                if fresh is None:
                    versions.pop(spec.key, None)
                else:
                    versions[spec.key] = fresh["version"]
            return [
                *figures,
                {
                    "epoch": snapshot["epoch"],
                    "active_tab": active_tab,
                    "versions": versions,
                },
                False,
            ]

        try:
            center = float(selected_time)
        except (TypeError, ValueError):
            return [*([no_update] * len(PLOT_SPECS)), no_update, True]
        if not np.isfinite(center):
            return [*([no_update] * len(PLOT_SPECS)), no_update, True]

        snapshot = store.history_snapshot(
            center,
            span_s=HISTORY_LENGTH / rate_hz,
            keys=active_keys,
        )
        window = snapshot["window"]
        x_range = None if window is None else (window["min"], window["max"])
        figures = [no_update] * len(PLOT_SPECS)
        for spec in active_specs:
            figures[PLOT_SPECS.index(spec)] = history_figure(
                spec,
                snapshot["series"].get(spec.key),
                x_range=x_range,
            )
        return [*figures, no_update, True]

    @app.callback(
        Output("time-scrubber", "min"),
        Output("time-scrubber", "max"),
        Output("time-scrubber", "marks"),
        Output("time-scrubber", "value"),
        Output("time-scrubber", "disabled"),
        Input("scrub-range", "data"),
        Input("scrub-live", "value"),
        State("time-scrubber", "value"),
    )
    def update_scrubber(time_range, live_values, current_value):
        if not time_range:
            return 0.0, 1.0, {0.0: "0.00s", 1.0: "1.00s"}, 0.0, True

        lower = float(time_range["min"])
        latest = float(time_range["max"])
        # Dash's slider needs a non-zero domain while the first sample is the
        # only retained point.  The playhead still sits on that exact sample.
        slider_max = max(latest, lower + 0.001)
        midpoint = (lower + slider_max) / 2.0
        marks = {
            lower: f"{lower:.2f}s",
            midpoint: f"{midpoint:.2f}s",
            slider_max: f"{slider_max:.2f}s",
        }
        follow_live = "live" in (live_values or [])
        if follow_live or current_value is None:
            value = latest
        else:
            value = min(slider_max, max(lower, float(current_value)))
        return lower, slider_max, marks, value, follow_live

    app.clientside_callback(
        """
        function(value, dragValue, _activeTab, liveValues) {
            const followLive = (liveValues || []).includes("live");
            const triggered = (
                (window.dash_clientside.callback_context.triggered || [])[0] || {}
            ).prop_id || "";
            const dragged = Number(dragValue);
            const useDrag = (
                !followLive
                && triggered.endsWith(".drag_value")
                && Number.isFinite(dragged)
            );
            const time = Number(useDrag ? dragValue : value);
            if (!Number.isFinite(time)) return "—";
            const showPlayhead = !followLive;
            window.requestAnimationFrame(() => {
                if (typeof window.dfcSetScrubTime === "function") {
                    window.dfcSetScrubTime(time, showPlayhead);
                }
            });
            return `${time.toFixed(3)} s`;
        }
        """,
        Output("scrub-time-label", "children"),
        Input("time-scrubber", "value"),
        Input("time-scrubber", "drag_value"),
        Input("plot-tabs", "value"),
        Input("scrub-live", "value"),
    )

    return app
