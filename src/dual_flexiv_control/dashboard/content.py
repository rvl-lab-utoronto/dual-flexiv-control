"""The wide right pane: Viewer, Cameras, Storage, Policy Learning, Skills, Logs."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from urllib.parse import quote

from nicegui import run
from nicegui import ui

from . import logs as _logs

from . import fold
from . import stx
from . import logic
from .learning import LearningPanel
from .skill_bank import SkillBankPanel
from .storage_panel import StoragePanel

if TYPE_CHECKING:
    from .page import DashboardPage

log = logging.getLogger(__name__)

#: Logs-view tail cadence while "Follow" is on (Streamlit's LOG_REFRESH).
LOG_REFRESH_S = 2.0
#: Height of the scrolling log box (Streamlit: ``st.container(height=600)``).
LOG_BOX_PX = 600


def browser_url(url: str, host_header: str | None) -> str:
    """Rewrite a loopback viewer URL to the host the browser used for this page."""
    host = (host_header or "").split(":")[0]
    if host and host not in ("127.0.0.1", "localhost"):
        return url.replace("127.0.0.1", host)
    return url


def with_query(url: str, param: str) -> str:
    return f"{url}{'&' if '?' in url else '?'}{param}"


class ContentPane:
    """One selected content surface; visited views stay mounted but hidden."""

    def __init__(self, page: "DashboardPage") -> None:
        self.page = page
        self.view_name = "Viewer"
        self.bodies: dict[str, ui.element] = {}
        self.camera_key: str | None = None
        self.camera_slot = None
        self.log_files: list = []
        self.log_label: str | None = None
        self.log_follow = True
        self.log_code: stx.Code | None = None
        self.log_slot = None
        self.log_timer = None
        self.host_header: str | None = None
        self.storage = StoragePanel(page)
        self.learning = LearningPanel(page)
        self.skill_bank = SkillBankPanel()

    def build(self) -> None:
        try:
            self.host_header = ui.context.client.request.headers.get("host")
        except Exception:  # noqa: BLE001 - no request (tests)
            self.host_header = None
        stx.segmented(
            logic.CONTENT_VIEWS, self.view_name, key="content_workspace", on_change=self._select
        )
        self.holder = stx.el("div", "stx-slot").style("display:contents")
        self._show(self.view_name)
        self.log_timer = ui.timer(LOG_REFRESH_S, self._tail_tick, active=False)

    # -- switching ---------------------------------------------------------------

    def _select(self, name: str) -> None:
        if name != self.view_name:
            self._show(name)

    def _show(self, name: str) -> None:
        self.view_name = name
        for other, body in self.bodies.items():
            body.style("display:none" if other != name else "display:contents")
        fresh = name not in self.bodies
        if fresh:
            with self.holder:
                body = stx.el("div", "stx-slot").style("display:contents")
            self.bodies[name] = body
            with body:
                {
                    "Viewer": self._build_viewer,
                    "Cameras": self._build_cameras,
                    "Storage": self._build_storage,
                    "Policy Learning": self._build_learning,
                    "Skills": self.skill_bank.build,
                    "Logs": self._build_logs,
                }[name]()
        # Only the visible view streams or tails.
        if self.camera_slot is not None:
            self.camera_slot.update(force=True)
        if name == "Logs":
            self._rescan_logs()
        if name == "Storage" and not fresh:
            self.storage.on_show()
        if name == "Policy Learning" and not fresh:
            self.learning.on_show()
        if name == "Skills" and not fresh:
            self.skill_bank.refresh()
        # Its progress, pull and server refresh runs only while it is on screen.
        self.learning.set_visible(name == "Policy Learning")
        if self.log_timer is not None:
            self.log_timer.active = name == "Logs" and self.log_follow

    def on_snapshot(self) -> None:
        if self.view_name == "Cameras" and self.camera_slot is not None:
            self.camera_slot.update()
        if self.view_name == "Storage":
            self.storage.on_snapshot()
        if self.view_name == "Policy Learning":
            self.learning.on_snapshot()

    # -- Viewer ------------------------------------------------------------------

    def _build_viewer(self) -> None:
        from dual_flexiv_control.plotly_dash.service import get_service as plot_service
        from dual_flexiv_control.viser.service import get_service as viser_service

        with stx.container("viewer_outer_columns", height="stretch"):
            scene, telemetry = stx.columns([51, 49], gap="small", valign="top")
            fold.side_rail("right", telemetry, "the plots", text="Plots")
            with scene, stx.container("viser_outer_column", height="stretch"):
                try:
                    service = viser_service()
                    url = browser_url(service.web_url, self.host_header)
                    self._build_layers(service)
                    stx.iframe(with_query(url, "dfc_view=4"))
                except Exception as exc:  # noqa: BLE001 - viewer down must stay visible
                    stx.alert("error", f"3D viewer is not running: {exc}", "🛑")
            with telemetry, stx.container("plotly_outer_column", height="stretch"):
                try:
                    url = browser_url(plot_service().web_url, self.host_header)
                    stx.iframe(with_query(url, "dfc_plot=19"))
                except Exception as exc:  # noqa: BLE001
                    stx.alert("error", f"Plot viewer is not running: {exc}", "🛑")

    def _build_layers(self, service) -> None:
        """A menu on the 3D view that switches what the viewer draws."""
        from dual_flexiv_control.viser.layers import LAYERS

        with stx.container("viser_layers"), stx.popover("Layers", key="viser_layers_menu"):
            stx.caption("Shown in the 3D view, for everyone looking at it.")
            for name, label in LAYERS.items():
                stx.checkbox(
                    label, bool(service.layers.get(name, True)), key=f"viser_layer::{name}",
                    on_change=lambda value, name=name: service.set_layer(name, value),
                )

    # -- Cameras -----------------------------------------------------------------

    def _build_cameras(self) -> None:
        from .page import Slot

        views = self.page.camera_views
        if not views:
            stx.alert("info", "No cameras configured (none found in `conf/camera`).")
            return
        by_key = {v.key: v for v in views}
        if self.camera_key not in by_key:
            self.camera_key = next(iter(by_key))
        stx.selectbox(
            list(by_key), self.camera_key, key="camera_key", label="Camera",
            on_change=self._set_camera,
            help="Live view from the selected camera stream (cam/<camera>/<view>).",
        )
        self.camera_slot = Slot(self._sig_camera, self._build_camera_feed)

    def _set_camera(self, key: str) -> None:
        self.camera_key = key
        if self.camera_slot is not None:
            self.camera_slot.update()

    def _camera_live(self) -> bool:
        view = next((v for v in self.page.camera_views if v.key == self.camera_key), None)
        if view is None:
            return False
        for status in self.page.snap.health.cameras:
            if status.camera == view.camera:
                return view.view in status.live_views
        return False

    def _sig_camera(self) -> tuple:
        return (self.view_name == "Cameras", self.camera_key, self._camera_live())

    def _build_camera_feed(self) -> None:
        if self.view_name != "Cameras":
            return  # hidden: drop the <img>, which closes the stream
        view = next((v for v in self.page.camera_views if v.key == self.camera_key), None)
        if view is None:
            return
        # Streamlit renders the feed from a fragment, which owns a container.
        with stx.container():
            if not self._camera_live():
                stx.alert(
                    "error",
                    f"No live frame for `{view.key}` — this camera is not producing. "
                    "The session streams cameras continuously; check the camera / ZED "
                    "connection (or whether the session is up).",
                    "⚠️",
                )
                stx.caption(
                    f"`{view.key}` · {view.width}×{view.height} · "
                    f"{logic.status_dot('gray', 'no signal')} no signal"
                )
                return
            with stx.element_container():
                with stx.el("div", "stImage stx-image", testid="stImage"):
                    with stx.el("div", testid="stImageContainer").style(
                        "display:flex;flex-direction:column;align-items:stretch;width:100%"
                    ):
                        stx.el(
                            "img", src=f"/_dfc/camera/stream?key={quote(view.key, safe='')}",
                            alt=view.key, style=f"aspect-ratio:{view.width}/{view.height}",
                        )
            stx.caption(
                f"`{view.key}` · {view.width}×{view.height} · "
                f"{logic.status_dot('green', 'live')} live"
            )

    # -- Storage / Policy Learning -------------------------------------------------

    def _build_storage(self) -> None:
        self.storage.build()

    def _build_learning(self) -> None:
        self.learning.build()

    # -- Logs ------------------------------------------------------------------------

    @staticmethod
    def _log_label(f) -> str:
        prefix = {"daemon": "LIVE · ", "factr": "FACTR · ", "run": ""}.get(f.source, "")
        return f"{prefix}{f.name}  ·  {_logs.human_size(f.size_bytes)}"

    def _scan_logs(self) -> list:
        view = self.page.view
        live = _logs.live_daemon_log(view.log_path)
        factr = _logs.factr_logs(view.factr_servers)
        past = [f for f in _logs.discover_logs() if live is None or f.path != live.path]
        return ([live] if live is not None else []) + factr + past

    def _build_logs(self) -> None:
        from .page import Slot

        stx.caption(
            "The live session daemon log (all dashboard runs) plus any past "
            "`dual-flexiv-control` CLI runs — pick one, follow the tail live, "
            "or read a past run's output."
        )
        self.log_files = self._scan_logs()
        self.log_slot = Slot(
            lambda: (tuple(self._log_label(f) for f in self.log_files), self.log_label,
                     self.log_follow),
            self._build_log_view,
        )

    def _rescan_logs(self) -> None:
        self.log_files = self._scan_logs()
        if self.log_slot is not None:
            self.log_slot.update()

    def _selected_log(self):
        by_label = {self._log_label(f): f for f in self.log_files}
        if self.log_label not in by_label:
            # Sizes are part of the label: keep the same file across a rescan.
            current = getattr(self, "_log_path", None)
            match = next((f for f in self.log_files if f.path == current), None)
            chosen = match or (self.log_files[0] if self.log_files else None)
            self.log_label = None if chosen is None else self._log_label(chosen)
        selected = by_label.get(self.log_label)
        self._log_path = None if selected is None else selected.path
        return selected

    def _build_log_view(self) -> None:
        top = stx.columns([3, 1])
        with top[1]:
            stx.button(
                "🔄 Refresh", on_click=lambda _e: self._rescan_logs(),
                help="Re-scan for the live daemon, managed FACTR, and past run logs.",
            )
        if not self.log_files:
            stx.alert(
                "info",
                "No logs yet. Launch the dashboard services or a run, or run "
                f"`dual-flexiv-control` from the CLI (writes under `{_logs.outputs_root()}`).",
            )
            self.log_code = None
            return
        selected = self._selected_log()
        with top[0]:
            stx.selectbox(
                [self._log_label(f) for f in self.log_files], self.log_label, key="log_sel",
                label="Log source", on_change=self._set_log,
                help="LIVE = live session daemon; FACTR = managed leader/API service; "
                "unmarked entries are past CLI runs.",
            )
        stx.caption(f"`{selected.path}`")
        stx.checkbox(
            "Follow (auto-refresh tail)", self.log_follow, key="log_follow",
            on_change=self._set_follow,
            help="Re-read the tail every 2s so a running system's log streams live.",
        )
        if self.log_follow:
            # Streamlit tails from a fragment, which owns a container of its own.
            with stx.container():
                with stx.container(height=LOG_BOX_PX, border=True):
                    self.log_code = stx.code(_logs.read_tail(selected.path))
        else:
            with stx.container(height=LOG_BOX_PX, border=True):
                self.log_code = stx.code(_logs.read_tail(selected.path))

    def _set_log(self, label: str) -> None:
        self.log_label = label
        if self.log_slot is not None:
            self.log_slot.update()

    def _set_follow(self, follow: bool) -> None:
        self.log_follow = bool(follow)
        if self.log_timer is not None:
            self.log_timer.active = self.view_name == "Logs" and self.log_follow

    async def _tail_tick(self) -> None:
        path = getattr(self, "_log_path", None)
        if path is None or self.log_code is None or self.view_name != "Logs":
            return
        text = await run.io_bound(_logs.read_tail, path)
        try:
            self.log_code.set(text)
        except Exception:  # noqa: BLE001 - the view was rebuilt mid-read
            log.debug("log tail update skipped", exc_info=True)
