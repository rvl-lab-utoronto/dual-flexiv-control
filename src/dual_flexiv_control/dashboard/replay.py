"""Rerun episode replay for the dashboard's Storage workspace.

"Show everything" for one demo on a single scrubbable timeline:

* both arms posed in 3D at the recorded joint state (solid), with the recorded
  *action* joint target as a translucent ghost (joint-position kinds only),
* every camera view as video,
* the ``observation.state`` / ``action`` channels as time series, and
* every numeric live-visualization stream persisted as ``viz.*`` (including
  follower torque and FACTR telemetry), gated by its recorded validity field.

It reuses :mod:`~dual_flexiv_control.dashboard.robot_view` for the arm geometry +
FK posing and logs everything on that module's ``"elapsed"`` timeline so the 3D
scene, the images, and the plots scrub together.

**Each replay is its own Rerun recording** (fresh ``recording_id``, timeline from
0), served on a stable gRPC port whose in-memory store is replaced per episode.
A fresh recording — rather than
clearing and re-logging a reused one — is what actually isolates episodes: a
time-scoped ``rr.Clear`` cannot retroactively purge a previous (longer) episode's
per-frame rows, so replaying a shorter episode after a longer one would otherwise
show the previous episode's tail. The per-arm ``q`` / action split is read from the
dataset's **stored column names**, so replay reflects exactly what was recorded
(robust to later config/control-kind changes), not the current config.

Replay owns a **dedicated gRPC data server and web viewer**. The live dashboard
remains on Viser/Plotly, so replay is the only Rerun surface started by the normal
dashboard and is loaded lazily on the first ▶ click. The web host binds once for
the dashboard process (Rerun cannot stop/rebind it), while the replaceable gRPC
store is disconnected and re-served for each episode.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from ..datasets import EpisodeRef
from ..visualization import schema as visualization_schema
from . import robot_view
from .robot_view import _POSE_TIMELINE  # shared timeline so arms + images + plots scrub together
from .storage import _hub_offline

log = logging.getLogger(__name__)


#: How long to wait for a torn-down gRPC listener to release its port, and for a
#: freshly-served one to come up. Both are milliseconds in practice; the margin
#: covers a loaded machine.
_PORT_WAIT_S = 5.0


def _port_listening(port: int) -> bool:
    """True if something on this host accepts TCP connections on ``port``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _await_port(port: int, *, listening: bool, timeout_s: float = _PORT_WAIT_S) -> bool:
    """Poll until ``port`` is (not) accepting connections; False on timeout."""
    deadline = time.monotonic() + timeout_s
    while _port_listening(port) != listening:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def serve_grpc_checked(serve: Callable[[], str], grpc_port: int, what: str) -> str:
    """Run a ``serve_grpc`` call and confirm a listener actually came up.

    ``serve_grpc`` binds in a background thread and **returns a URI regardless**:
    a bind failure (``Address already in use``) only kills that thread with a log
    line, leaving a handle whose port nobody serves — a silently-black viewer.
    The bind loses exactly when it races ``rerun_shutdown``, which releases the
    previous listener *asynchronously*; *Reset services* re-serves immediately
    after tearing down, so it lost that race routinely. So: wait for the previous
    listener to clear, serve, then require the new one to answer — raising on
    either timeout so the failure surfaces in the UI instead of as a dead iframe.
    """
    if not _await_port(grpc_port, listening=False):
        raise RuntimeError(
            f"port {grpc_port} is still in use, so the {what} gRPC server cannot "
            "bind — is another dashboard running? Stop it and press Reset services."
        )
    uri = serve()
    if not _await_port(grpc_port, listening=True):
        raise RuntimeError(
            f"the {what} gRPC server did not come up on port {grpc_port} — its "
            "server thread died (see the dashboard log). Press Reset services to retry."
        )
    return uri

REPLAY_APP_ID = "dual-flexiv-replay"
DEFAULT_REPLAY_WEB_PORT = 9093
DEFAULT_REPLAY_GRPC_PORT = 9880
#: Keep the one active replay episode bounded; JPEG-encoding every RGB sample
#: below lets the complete camera timeline fit in this budget for normal runs.
#: Override for unusually long/high-resolution episodes.
DEFAULT_REPLAY_MEMORY_LIMIT = os.environ.get("DFC_REPLAY_MEMORY_LIMIT", "512MiB")
REPLAY_JPEG_QUALITY = 90

#: Canonical camera-image key prefix in a LeRobot frame.
_IMAGE_PREFIX = "observation.images."
_VIZ_PREFIX = "viz."
_VIZ_META_PREFIX = "viz_meta."
_VIZ_TICK_KEY = "viz.tick_timestamp_ns"

# Storage replay mirrors the old main Rerun viewer's bimanual organization:
# every section has a left column beside a matching right column, and each
# signal gets its own row.  These sections are deliberately more specific than
# the broad live-plot tabs so a replay does not collapse unrelated units into a
# single wall of charts.
_RECORDED_SECTIONS = {
    "follower": (
        ("joint_motion", "Joint motion", ("q", "dq")),
        ("joint_torque", "Joint torque", ("tau", "tau_ext", "tau_interact")),
        ("tcp_kinematics", "TCP kinematics", ("eef", "eef_vel")),
        ("force_torque", "Force / torque", ("wrench", "ft_sensor_raw")),
        ("gripper", "Gripper", ("gripper",)),
    ),
    "leader": (
        (
            "joint_readings",
            "Joint readings",
            ("leader", "raw", "raw_q_rad", "model_q_rad", "model_dq_rad_s"),
        ),
        (
            "torque_components",
            "Torque components",
            (
                "limit_torque_nm",
                "null_torque_nm",
                "gravity_torque_nm",
                "friction_torque_nm",
                "force_feedback_torque_nm",
            ),
        ),
        (
            "torque_outputs",
            "Torque commands / estimates",
            (
                "calculated_torque_nm",
                "commanded_torque_nm",
                "current_estimated_torque_nm",
                "applied_torque_nm",
            ),
        ),
        ("current", "Motor current", ("present_current_raw",)),
        (
            "calibration",
            "Calibration / targets",
            (
                "home_error_rad",
                "joint_offsets_rad",
                "model_signs",
                "null_space_target_rad",
            ),
        ),
        (
            "gains",
            "Gains / state",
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
        ("timing", "Timing", ("stamp_monotonic_ns",)),
    ),
    "policy": (
        ("horizons", "Commanded horizons", ("q_horizon", "eef_horizon")),
        ("communications", "Communications", ("comm",)),
    ),
}

_RECORDED_CATEGORY_TITLES = {
    "follower": "Follower telemetry",
    "leader": "Leader (FACTR) telemetry",
    "policy": "Policy",
    "other": "Other recorded streams",
}

_LOCK = threading.Lock()
_VIEWER: "ReplayViewer | None" = None
#: The Rerun web app cannot be stopped in-process. Keep its bound port across
#: replay resets and only replace the gRPC recording/store behind it.
_WEB_VIEWER_PORT: int | None = None
#: The recording that currently owns the replay gRPC server. It starts as an
#: empty placeholder and is replaced by the selected episode.
_HOST = None
_SERVER_URI: str | None = None
_SERVER_PORT: int | None = None
#: Hold the most recent episode recording so it isn't GC'd before its data drains.
_LAST_REC = None
#: Monotonic per-replay counter → a unique recording_id each replay (so re-replaying
#: the same episode also yields a fresh, isolated recording). Date/random are avoided.
_GEN = 0


# --------------------------------------------------------------------------- #
# Recorded-layout parsing (from the dataset's stored column names)
# --------------------------------------------------------------------------- #


def _state_q_index(state_names: list[str]) -> dict[str, list[int]]:
    """``{side: [indices of that side's q]}`` from ``observation.state`` column names."""
    q_index: dict[str, list[int]] = {}
    for i, name in enumerate(state_names):
        parts = str(name).split(".")
        if len(parts) >= 3 and parts[1] == "q":     # e.g. "left.q.3"
            q_index.setdefault(parts[0], []).append(i)
    return q_index


def _action_layout(action_names: list[str]) -> dict[str, dict]:
    """``{side: {"field", "cmd": [idx], "gripper": idx|None}}`` from action column names.

    ``field`` is the recorded command field (``q_d``, ``dq_d``, …). Only ``q_d``
    yields a joint-position ghost; the block is still plotted for any field.
    """
    blocks: dict[str, dict] = {}
    for i, name in enumerate(action_names):
        parts = str(name).split(".")
        side = parts[0]
        blk = blocks.setdefault(side, {"field": None, "cmd": [], "gripper": None})
        if len(parts) == 2 and parts[1] == "gripper":   # "left.gripper"
            blk["gripper"] = i
        elif len(parts) >= 3:                            # "left.q_d.4"
            blk["field"] = parts[1]
            blk["cmd"].append(i)
    return blocks


def _names(feature) -> list[str]:
    """The flat column-name list for a feature (``[]`` if absent/non-list)."""
    names = (feature or {}).get("names")
    return list(names) if isinstance(names, (list, tuple)) else []


@dataclass(frozen=True, slots=True)
class _RecordedRoute:
    """Replay hierarchy for one persisted live-visualization stream."""

    category: str
    signal: str
    side: str
    title: str

    @property
    def entity_path(self) -> str:
        return f"replay/recorded/{self.category}/{self.signal}/{self.side}"

    @property
    def view_origin(self) -> str:
        return f"replay/recorded/{self.category}/{self.signal}"


def _recorded_route(stream_name: str) -> _RecordedRoute | None:
    """Map a recorded stream into stable follower/leader/policy replay tabs.

    Unknown numeric streams remain visible under ``Other`` so newly added
    recorder fields do not require another replay implementation change.
    Camera streams are excluded here: RGB has its canonical image feature and
    depth is stored in the separate lossless sidecar, neither is a scalar plot.
    """
    try:
        route = visualization_schema.parse_stream_name(stream_name)
    except ValueError:
        parts = [part for part in stream_name.split("/") if part]
        signal = (
            "/".join(parts[:-1])
            if len(parts) > 1
            else (parts[0] if parts else "value")
        )
        side = parts[-1] if len(parts) > 1 else "global"
        return _RecordedRoute(
            category="other",
            signal=signal,
            side=side,
            title=stream_name.replace("/", " · ").replace("_", " "),
        )

    if route.kind == "camera":
        return None
    category = {
        "proprio": "follower",
        "factr": "leader",
        "horizon": "policy",
        "policy": "policy",
    }.get(route.kind, "other")
    return _RecordedRoute(
        category=category,
        signal=route.signal,
        side=route.side or "global",
        title=visualization_schema.plot_title(route),
    )


def _recorded_feature_layout(features) -> dict[str, tuple[str, str]]:
    """``stream -> (value feature, valid feature)`` for plottable ``viz.*`` fields."""
    layout: dict[str, tuple[str, str]] = {}
    for feature_key in sorted(features):
        if not feature_key.startswith(_VIZ_PREFIX) or feature_key == _VIZ_TICK_KEY:
            continue
        stream_suffix = feature_key[len(_VIZ_PREFIX):]
        stream_name = stream_suffix.replace(".", "/")
        if _recorded_route(stream_name) is None:
            continue
        valid_key = f"{_VIZ_META_PREFIX}{stream_suffix}.valid"
        layout[stream_name] = (feature_key, valid_key)
    return layout


def _recorded_values(
    item, layout: dict[str, tuple[str, str]]
) -> dict[str, np.ndarray]:
    """Extract only valid numeric samples from one decoded LeRobot row."""
    values: dict[str, np.ndarray] = {}
    for stream_name, (feature_key, valid_key) in layout.items():
        if feature_key not in item:
            continue
        if valid_key in item and not bool(np.asarray(item[valid_key]).ravel().any()):
            continue
        value = np.asarray(item[feature_key])
        if value.size and (
            np.issubdtype(value.dtype, np.number)
            or np.issubdtype(value.dtype, np.bool_)
        ):
            values[stream_name] = value.ravel().copy()
    return values


# --------------------------------------------------------------------------- #
# Episode reading
# --------------------------------------------------------------------------- #


def _to_hwc_uint8(img) -> np.ndarray:
    """A LeRobot image tensor (CHW float[0,1] or HWC uint8) → HWC uint8 for rr.Image."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[0] < a.shape[-1]:
        a = np.transpose(a, (1, 2, 0))            # CHW -> HWC
    if a.dtype != np.uint8:
        if float(a.max(initial=0.0)) <= 1.0 + 1e-6:
            a = a * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _ref(ds_info_or_ref, episode_index: int | None = None) -> EpisodeRef:
    if isinstance(ds_info_or_ref, EpisodeRef):
        if episode_index is not None:
            raise TypeError("episode_index must be omitted when passing EpisodeRef")
        return ds_info_or_ref
    if episode_index is None:
        raise TypeError("episode_index is required when passing DatasetInfo")
    return EpisodeRef.from_dataset(ds_info_or_ref, episode_index)


def read_episode(ds_info, episode_index: int | None = None):
    """Read one episode into per-frame dicts + the camera-view names.

    Returns ``(frames, cam_names)`` where each frame is
    ``{"t", "real_q": {side: (dof,)}, "ghost_q": {side: (dof,)}, "images": {name: HWC uint8},
       "action": {side: {"cmd": [...], "gripper": float}},
       "recorded": {stream_name: numeric_array}}``.
    The per-arm ``q`` / action split comes from the dataset's stored column names, so
    it reflects exactly what was recorded. Purely local (never contacts the Hub).
    """
    ref = _ref(ds_info, episode_index)
    with _hub_offline():
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        ds = LeRobotDataset(ref.repo_id, root=ref.dataset_path)
        row = ds.meta.episodes[ref.episode_index]
        lo, hi = int(row["dataset_from_index"]), int(row["dataset_to_index"])

        feats = ds.meta.features
        q_index = _state_q_index(_names(feats.get("observation.state")))
        action_blk = _action_layout(_names(feats.get("action")))
        recorded_layout = _recorded_feature_layout(feats)
        cam_keys = [k for k in feats if k.startswith(_IMAGE_PREFIX)]
        cam_names = [k[len(_IMAGE_PREFIX):] for k in cam_keys]

        state_dim = int(np.asarray(ds[lo]["observation.state"]).size)
        pose_sides = [s for s, idx in q_index.items() if idx and max(idx) < state_dim]

        frames = []
        for i in range(lo, hi):
            item = ds[i]
            state = np.asarray(item["observation.state"], dtype=np.float64).ravel()
            action = np.asarray(item["action"], dtype=np.float64).ravel()
            real_q, ghost_q, blocks = {}, {}, {}
            for side in pose_sides:
                real_q[side] = state[q_index[side]]
            for side, blk in action_blk.items():
                if blk["cmd"] and max(blk["cmd"]) < action.size:
                    cmd = action[blk["cmd"]]
                    grip = (float(action[blk["gripper"]])
                            if blk["gripper"] is not None and blk["gripper"] < action.size else 0.0)
                    blocks[side] = {"cmd": cmd.tolist(), "gripper": grip}
                    if blk["field"] == "q_d" and side in real_q:   # joint-position -> ghost arm
                        ghost_q[side] = cmd
            images = {
                name: _to_hwc_uint8(item[key])
                for name, key in zip(cam_names, cam_keys)
            }
            frames.append(
                {
                    "t": float(np.asarray(item["timestamp"]).item()),
                    "real_q": real_q,
                    "ghost_q": ghost_q,
                    "images": images,
                    "action": blocks,
                    "recorded": _recorded_values(item, recorded_layout),
                }
            )
        return frames, cam_names


# --------------------------------------------------------------------------- #
# Logging into a fresh per-episode recording
# --------------------------------------------------------------------------- #


def log_episode(ds_info, episode_index: int | None = None) -> int:
    """Stream one episode as its OWN Rerun recording to the replay server; frame count.

    A fresh ``recording_id`` per call means each episode has an isolated timeline
    (from 0) — no leftover frames from a previously-replayed (longer) episode.
    """
    global _HOST, _SERVER_URI, _LAST_REC, _GEN
    if isinstance(ds_info, EpisodeRef):
        if episode_index is not None:
            raise TypeError("episode_index must be omitted when passing EpisodeRef")
        repo_id = ds_info.repo_id
        ref_index = ds_info.episode_index
    else:
        if episode_index is None:
            raise TypeError("episode_index is required when passing DatasetInfo")
        repo_id = str(ds_info.repo_id)
        ref_index = int(episode_index)

    # Keep the legacy call shape here so dashboard tests and downstream callers
    # that patch ``read_episode(dataset, index)`` remain compatible. The reader
    # itself canonicalizes real DatasetInfo values to EpisodeRef.
    frames, cam_names = read_episode(ds_info, episode_index)

    with _LOCK:
        if _SERVER_URI is None or _SERVER_PORT is None or _HOST is None or _VIEWER is None:
            raise RuntimeError("replay viewer not started; call start_replay_viewer() first")
        # A gRPC endpoint streams every recording retained by its store. Merely
        # connecting a fresh recording here therefore made old episodes permanent
        # "background recordings" in the browser. Stop the old per-replay server
        # and rebind the same port with this episode as the sole recording.
        old_host = _HOST
        try:
            old_host.disconnect()
        except Exception:  # noqa: BLE001 - force-restart Rerun below if needed
            log.exception("replay: recording disconnect failed")
        gp = _SERVER_PORT
        # A native listener can outlive its RecordingStream handle after an
        # interrupted page callback.  Restart Rerun itself and carry on with
        # the requested episode instead of asking the operator to reset services.
        _restart_rerun_if_grpc_port_busy(gp)
        _GEN += 1
        recording_id = f"ep-{repo_id}-{ref_index}-{_GEN}"
        rec = rr.RecordingStream(REPLAY_APP_ID, recording_id=recording_id)
        # Rerun 0.33.1 can deadlock inside serve_grpc when a default blueprint
        # is supplied. Start the server without one; _log_frames sends and
        # activates the episode-specific blueprint after the listener is live.
        _SERVER_URI = serve_grpc_checked(
            lambda: rec.serve_grpc(
                grpc_port=gp,
                server_memory_limit=DEFAULT_REPLAY_MEMORY_LIMIT,
                cors_allow_origin=["*"],
            ),
            gp,
            what="replay",
        )
        _HOST = rec
        _LAST_REC = rec

        # Keep the server replacement and upload atomic. A second dashboard
        # session must not disconnect this recording halfway through its frames.
        _log_frames(rec, frames, cam_names)
        rec.flush()
    return len(frames)


def _log_frames(rec, frames, cam_names) -> None:
    """Log the static scene + every frame (arms, images, plots) onto ``rec``.

    Pure Rerun logging against whatever stream is passed — a served per-episode
    recording in production, or a plain buffered ``RecordingStream`` under test.
    """
    try:
        robot_view.log_scene(rec)              # static pedestal + arm geometry
    except Exception:                          # noqa: BLE001 - missing URDF must not kill replay
        log.exception("replay: arm scene unavailable; showing cameras + plots only")

    # Normalize every episode explicitly. LeRobot normally stores episode-local
    # timestamps, but older/imported datasets may carry a non-zero offset.
    t0 = frames[0]["t"] if frames else 0.0
    for fr in frames:
        t = max(0.0, float(fr["t"]) - float(t0))
        try:
            robot_view.update_poses(rec, fr["real_q"], fr["ghost_q"], t)
        except Exception:                      # noqa: BLE001
            log.debug("replay: arm pose update failed at t=%s", t, exc_info=True)
        rec.set_time(_POSE_TIMELINE, duration=t)
        for name, img in fr["images"].items():
            rec.log(
                f"replay/cam/{name}",
                rr.Image(img).compress(jpeg_quality=REPLAY_JPEG_QUALITY),
            )
        for side, q in fr["real_q"].items():
            rec.log(f"replay/state/{side}/q", rr.Scalars(np.asarray(q).tolist()))
        for side, blk in fr["action"].items():
            rec.log(f"replay/action/{side}/cmd", rr.Scalars(blk["cmd"]))
            rec.log(f"replay/action/{side}/gripper", rr.Scalars([blk["gripper"]]))
        for stream_name, value in fr.get("recorded", {}).items():
            route = _recorded_route(stream_name)
            if route is not None:
                rec.log(route.entity_path, rr.Scalars(np.asarray(value).ravel().tolist()))

    try:
        recorded_stream_names = sorted(
            {name for fr in frames for name in fr.get("recorded", {})}
        )
        rec.send_blueprint(replay_blueprint(cam_names, recorded_stream_names))
    except Exception:                          # noqa: BLE001 - blueprint is cosmetic
        log.exception("replay: could not send tailored blueprint")


def _recorded_section(category: str, signal: str) -> tuple[str, str, tuple[str, ...]]:
    """Return the configured replay section for ``signal`` or a fallback."""
    for key, title, signals in _RECORDED_SECTIONS.get(category, ()):
        if signal in signals:
            return key, title, signals
    return "other", "Other", ()


def _recorded_section_layout(
    category: str,
    title: str,
    signal_order: tuple[str, ...],
    routes: list[_RecordedRoute],
):
    """One section with matching left/right time-series columns.

    Both columns contain the same signal rows even for a one-arm dataset; the
    absent arm simply stays empty. This is the stable bimanual layout used by
    the former main Rerun viewer and makes side-to-side comparison immediate.
    """
    by_signal: dict[str, _RecordedRoute] = {}
    for route in routes:
        by_signal.setdefault(route.signal, route)
    order = {signal: index for index, signal in enumerate(signal_order)}
    signals = sorted(by_signal, key=lambda signal: (order.get(signal, len(order)), signal))

    sided_signals = [
        signal
        for signal in signals
        if any(
            route.signal == signal and route.side in ("left", "right")
            for route in routes
        )
    ]
    contents = []
    if sided_signals:
        columns = []
        for side in ("left", "right"):
            views = [
                rrb.TimeSeriesView(
                    origin=(
                        f"replay/recorded/{category}/{signal}/{side}"
                    ),
                    name=f"{by_signal[signal].title} · {side}",
                )
                for signal in sided_signals
            ]
            columns.append(
                rrb.Vertical(*views, name=f"{side.capitalize()} column")
            )
        contents.append(
            rrb.Horizontal(
                *columns,
                column_shares=[1, 1],
                name=f"{title} · left | right",
            )
        )

    unsided_routes = [route for route in routes if route.side not in ("left", "right")]
    if unsided_routes:
        contents.append(
            rrb.Grid(
                *[
                    rrb.TimeSeriesView(
                        origin=route.entity_path,
                        name=route.title,
                    )
                    for route in unsided_routes
                ],
                grid_columns=2,
                name=f"{title} · global",
            )
        )

    if len(contents) == 1:
        return rrb.Vertical(contents[0], name=title)
    return rrb.Vertical(*contents, name=title)


def _recorded_category_layout(category: str, routes: list[_RecordedRoute]):
    """Nested section tabs for one recorded-stream category."""
    grouped: dict[str, tuple[str, tuple[str, ...], list[_RecordedRoute]]] = {}
    section_order = {
        key: index
        for index, (key, _title, _signals) in enumerate(
            _RECORDED_SECTIONS.get(category, ())
        )
    }
    for route in routes:
        key, title, signals = _recorded_section(category, route.signal)
        if key not in grouped:
            grouped[key] = (title, signals, [])
        grouped[key][2].append(route)

    sections = [
        _recorded_section_layout(category, title, signals, section_routes)
        for key, (title, signals, section_routes) in sorted(
            grouped.items(),
            key=lambda item: (section_order.get(item[0], len(section_order)), item[0]),
        )
    ]
    return rrb.Tabs(
        *sections,
        active_tab=0,
        name=_RECORDED_CATEGORY_TITLES[category],
    )


def replay_blueprint(cam_names, recorded_stream_names=()) -> rrb.Blueprint:
    """Episode overview plus sectioned left/right recorded-telemetry tabs."""
    cam_views = [
        rrb.Spatial2DView(origin=f"replay/cam/{n}", name=n) for n in cam_names
    ]
    right = rrb.Vertical(
        rrb.Grid(*cam_views)
        if cam_views
        else rrb.Spatial2DView(origin="replay/cam", name="cameras"),
        rrb.Horizontal(
            rrb.TimeSeriesView(origin="replay/state", name="state (q)"),
            rrb.TimeSeriesView(origin="replay/action", name="action"),
        ),
        row_shares=[3, 2],
    )
    overview = rrb.Horizontal(
        rrb.Spatial3DView(
            origin="/robot",
            name=(
                "Replay — measured follower state (solid) · commanded follower "
                "joint target / action (ghost)"
            ),
        ),
        right,
        column_shares=[2, 3],
        name="Overview",
    )

    routes_by_category: dict[str, list[_RecordedRoute]] = {}
    for stream_name in recorded_stream_names:
        route = _recorded_route(stream_name)
        if route is not None:
            routes_by_category.setdefault(route.category, []).append(route)

    tabs = [overview]
    for category in ("follower", "leader", "policy", "other"):
        routes = routes_by_category.get(category, [])
        if not routes:
            continue
        tabs.append(_recorded_category_layout(category, routes))

    contents = (
        rrb.Tabs(*tabs, active_tab=0, name="Episode replay")
        if len(tabs) > 1
        else overview
    )
    return rrb.Blueprint(
        contents,
        collapse_panels=True,
    )


# --------------------------------------------------------------------------- #
# Dedicated recording server + web viewer (singleton per process)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ReplayViewer:
    #: Dedicated Rerun web-viewer port.
    web_port: int
    #: Replay's own gRPC data server, keeping its recordings isolated from metrics.
    grpc_uri: str

    @property
    def web_url(self) -> str:
        # renderer=webgl for the same reason as the metrics viewer's web_url:
        # the WebGPU path is ~50x slower under Dawn's GL-compatibility mode.
        base = f"http://127.0.0.1:{self.web_port}"
        return f"{base}/?url={quote(self.grpc_uri, safe='')}&persist=0&renderer=webgl"


def grpc_port_from_env() -> int:
    """Replay gRPC-server port, honouring the ``DFC_REPLAY_GRPC_PORT`` override."""
    return int(os.environ.get("DFC_REPLAY_GRPC_PORT", DEFAULT_REPLAY_GRPC_PORT))


def web_port_from_env() -> int:
    """Replay web port, with the former Viser variable retained as a fallback."""
    return int(
        os.environ.get(
            "DFC_REPLAY_WEB_PORT",
            os.environ.get("DFC_VISER_REPLAY_PORT", DEFAULT_REPLAY_WEB_PORT),
        )
    )


def _kill_web_port_owner(port: int) -> None:
    """Kill the stale process listening on the dedicated replay web port."""
    try:
        subprocess.run(
            ["fuser", "-k", f"{port}/tcp"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(
            f"port {port} is already in use and fuser could not be run"
        ) from exc
    if not _await_port(port, listening=False):
        raise RuntimeError(
            f"port {port} is already in use and its process could not be stopped"
        )


def _restart_rerun_if_grpc_port_busy(port: int) -> None:
    """Release a leaked in-process replay listener by restarting Rerun.

    ``RecordingStream.disconnect()`` normally releases its served gRPC port, but
    an interrupted page callback can lose the Python handle while the native
    Rerun runtime keeps listening. Killing the port owner with ``fuser`` would
    kill this dashboard process too. Shut down only Rerun's in-process runtime;
    the caller creates and serves a fresh recording immediately afterward.
    """
    if not _port_listening(port):
        return
    log.warning(
        "replay: gRPC port %d is still bound; restarting the Rerun runtime",
        port,
    )
    rr.rerun_shutdown()
    if not _await_port(port, listening=False):
        raise RuntimeError(
            f"port {port} is still in use after restarting Rerun; "
            "another dashboard may own it"
        )


def start_replay_viewer(
    web_port: int | None = None, grpc_port: int | None = None
) -> ReplayViewer:
    """Bring up the dashboard's lazy, dedicated Rerun replay surface.

    The web app binds once and survives :func:`reset`; the placeholder gRPC
    recording is replaceable. Each :func:`log_episode` then replaces that store
    on the same port, so the endpoint exposes exactly one episode and cannot
    accumulate background recordings.
    """
    global _VIEWER, _WEB_VIEWER_PORT, _HOST, _SERVER_URI, _SERVER_PORT
    with _LOCK:
        if _VIEWER is not None:
            return _VIEWER
        gp = grpc_port or grpc_port_from_env()
        wp = web_port or web_port_from_env()
        if _WEB_VIEWER_PORT is None and _port_listening(wp):
            _kill_web_port_owner(wp)
        # Recover a listener leaked by an interrupted page callback.
        # This stops only the native Rerun runtime, never the dashboard process.
        _restart_rerun_if_grpc_port_busy(gp)
        _SERVER_PORT = gp
        _HOST = rr.RecordingStream(REPLAY_APP_ID, recording_id="replay-host")
        # Do not install a default blueprint here: Rerun 0.33.1 can bind the
        # gRPC port and then deadlock before returning. The placeholder needs no
        # layout; the selected episode sends its active blueprint in _log_frames.
        _SERVER_URI = serve_grpc_checked(
            lambda: _HOST.serve_grpc(
                grpc_port=gp,
                server_memory_limit=DEFAULT_REPLAY_MEMORY_LIMIT,
                cors_allow_origin=["*"],
            ),
            gp,
            what="replay",
        )
        if _WEB_VIEWER_PORT is None:
            rr.serve_web_viewer(
                web_port=wp, open_browser=False, connect_to=_SERVER_URI
            )
            if not _await_port(wp, listening=True):
                _HOST.disconnect()
                _HOST = None
                _SERVER_URI = None
                _SERVER_PORT = None
                raise RuntimeError(
                    f"the Rerun replay viewer did not come up on port {wp}"
                )
            _WEB_VIEWER_PORT = wp
        elif _WEB_VIEWER_PORT != wp:
            _HOST.disconnect()
            _HOST = None
            _SERVER_URI = None
            _SERVER_PORT = None
            raise RuntimeError(
                "the Rerun replay web viewer is already bound on port "
                f"{_WEB_VIEWER_PORT}; restart the dashboard to change it to {wp}"
            )
        _VIEWER = ReplayViewer(web_port=_WEB_VIEWER_PORT, grpc_uri=_SERVER_URI)
        return _VIEWER


def reset() -> None:
    """Disconnect the replay gRPC store; keep the process-lifetime web host."""
    global _VIEWER, _HOST, _SERVER_URI, _SERVER_PORT, _LAST_REC
    with _LOCK:
        if _HOST is not None:
            try:
                _HOST.disconnect()
            except Exception:  # noqa: BLE001 - reset remains best-effort cleanup
                log.exception("replay: failed to disconnect the Rerun recording")
        _VIEWER = None
        _HOST = None
        _SERVER_URI = None
        _SERVER_PORT = None
        _LAST_REC = None
