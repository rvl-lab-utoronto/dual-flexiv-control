"""Console entry point for the NiceGUI dashboard: ``dfc-dashboard-ng``.

    dfc-dashboard-ng --rig right_wrist                 # real hardware
    dfc-dashboard-ng --rig right_wrist --sim           # simulated sources
    dfc-dashboard-ng --rig bimanual --port 8502

Like ``dfc-dashboard``, the rig is a launch option (``--rig`` or
``DFC_DASHBOARD_RIG``). The session daemon always runs detached here: this UI
talks to it over the control socket (pushed state, acknowledged commands), so
restarting the dashboard leaves the daemon holding the rig and the next
dashboard adopts it.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

# Module level: FastAPI resolves the route's annotations against module globals.
from fastapi import HTTPException
from fastapi import Request
from fastapi.responses import StreamingResponse

log = logging.getLogger(__name__)

RIG_ENV_VAR = "DFC_DASHBOARD_RIG"
DEFAULT_PORT = 8502
STATIC_DIR = Path(__file__).resolve().parent / "static"


# Display rates of this front end. The viewers only read the newest ring values, so
# these change how smooth the page looks, not what is recorded or controlled.
DEFAULT_VIEWER_HZ = 30.0
DEFAULT_PLOT_HZ = 10.0
DEFAULT_CAMERA_FPS = 30.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dfc-dashboard-ng", description=__doc__.split("\n")[0])
    parser.add_argument("--rig", default=None, help="rig from conf/rig (or DFC_DASHBOARD_RIG)")
    parser.add_argument(
        "--sim", action="store_true",
        help="run the session with simulated sources (adds runtime.sim=true)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="HTTP port (default 8502)")
    parser.add_argument(
        "--no-pedal", action="store_true",
        help="do not open the foot pedal (it is grabbed exclusively; leave it to the "
        "other dashboard when two run on one host)",
    )
    parser.add_argument(
        "--viewer-hz", type=float, default=DEFAULT_VIEWER_HZ,
        help=f"3D viewer update rate (default {DEFAULT_VIEWER_HZ:g}; dfc-dashboard uses 3)",
    )
    parser.add_argument(
        "--plot-hz", type=float, default=DEFAULT_PLOT_HZ,
        help=f"live plot update rate (default {DEFAULT_PLOT_HZ:g}; dfc-dashboard uses 3)",
    )
    parser.add_argument(
        "--camera-fps", type=float, default=DEFAULT_CAMERA_FPS,
        help=f"camera stream frame rate, at most 30 (default {DEFAULT_CAMERA_FPS:g})",
    )
    parser.add_argument(
        "--no-scene-cloud", action="store_true",
        help="do not draw the calibrated stereo point cloud in the 3D viewer",
    )
    parser.add_argument(
        "--scene-cloud-calibration", default=None, metavar="JSON",
        help="calibration file for the scene point cloud (default: the newest "
             "usable JSON under <runtime>/calibrations)",
    )
    return parser.parse_args(argv)


def resolve_rig(wanted: str | None):
    """The launch rig (``RigInfo``) and a message when ``wanted`` is unknown."""
    from dual_flexiv_control.dashboard.tasks import discover_rigs

    rigs = discover_rigs()
    if not rigs:
        return None, None
    names = [r.name for r in rigs]
    error = None
    wanted = (wanted or "").strip()
    if wanted and wanted not in names:
        error = (
            f"Unknown rig `{wanted}` (from `DFC_DASHBOARD_RIG` / `--rig`) — "
            f"expected one of: {', '.join(names)}. Falling back to the default."
        )
        wanted = ""
    name = wanted or ("bimanual" if "bimanual" in names else names[0])
    return next(r for r in rigs if r.name == name), error


def apply_launch_env(args: argparse.Namespace) -> None:
    """Fold the launch options into the env the shared dashboard modules read."""
    from dual_flexiv_control.dashboard.arms import EXTRA_OVERRIDES_ENV_VAR

    os.environ["DFC_SESSION_DETACHED"] = "1"
    if args.no_scene_cloud:
        os.environ["DFC_SCENE_CLOUD"] = "0"
    if args.scene_cloud_calibration:
        os.environ["DFC_SCENE_CLOUD_CALIBRATION"] = args.scene_cloud_calibration
    if args.rig:
        os.environ[RIG_ENV_VAR] = args.rig
    if args.sim:
        overrides = [
            item for item in os.environ.get(EXTRA_OVERRIDES_ENV_VAR, "").split()
            if not item.startswith("runtime.sim=")
        ]
        os.environ[EXTRA_OVERRIDES_ENV_VAR] = " ".join([*overrides, "runtime.sim=true"])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    apply_launch_env(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from nicegui import app
    from nicegui import ui

    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import cameras as _cameras
    from dual_flexiv_control.dashboard import foot_pedal as _foot_pedal
    from dual_flexiv_control.plotly_dash.service import start_service as start_plots
    from dual_flexiv_control.plotly_dash.service import stop_service as stop_plots
    from dual_flexiv_control.viser.service import start_service as start_viser
    from dual_flexiv_control.viser.service import stop_service as stop_viser

    from . import camera_stream
    from . import streamlit_port as sp
    from .bus import SessionBus
    from .page import KEYBIND_JS
    from .page import DashboardPage

    rig, rig_error = resolve_rig(os.environ.get(RIG_ENV_VAR))
    if rig is not None:
        _arms.set_active_rig(rig.name)
        _cameras.reset()
    compose_error = rig_error
    try:
        sim = bool(_arms.runtime_is_sim())
        camera_views = list(_cameras.discover_camera_views())
    except Exception as exc:  # noqa: BLE001 - broken conf must stay visible + recoverable
        sim, camera_views = bool(args.sim), []
        compose_error = (
            f"Config for rig `{_arms.active_rig() or '(default)'}` failed to compose — fix "
            f"its YAML in `conf/rig/` (or relaunch with another rig) and reload.\n\n```\n{exc}\n```"
        )
    # Both visualization consumers are isolated processes; start them before the
    # first page asks for their URLs (what dfc-dashboard's prebind does).
    start_viser(viewer_rate_hz=args.viewer_hz)
    start_plots(plot_rate_hz=args.plot_hz)

    bus = SessionBus(_arms.active_rig(), sim)
    state: dict = {"pedal": None}

    app.add_static_files("/_dfc/static", str(STATIC_DIR))

    @app.get("/_dfc/camera/stream")
    async def camera(request: Request, key: str, w: int = camera_stream.DEFAULT_MAX_WIDTH,
                     fps: float = args.camera_fps):
        view = next((v for v in camera_views if v.key == key), None)
        if view is None:
            raise HTTPException(status_code=404, detail=f"unknown camera view {key!r}")
        return StreamingResponse(
            camera_stream.mjpeg(view, w, fps, request.is_disconnected),
            media_type=f"multipart/x-mixed-replace; boundary={camera_stream.BOUNDARY.decode()}",
            # "identity" keeps the gzip middleware off the JPEG stream.
            headers={"Cache-Control": "no-store", "Content-Encoding": "identity"},
        )

    @app.on_startup
    async def _startup() -> None:
        bus.start(asyncio.get_running_loop())
        if not args.no_pedal and os.environ.get("DFC_FOOT_PEDAL", "1") not in ("0", "false", "off"):
            state["pedal"] = _foot_pedal.FootPedalMonitor(
                bus.registry.handle_pedal_short_press,
                on_long_press=bus.registry.handle_pedal_long_press,
            )

    @app.on_shutdown
    async def _shutdown() -> None:
        bus.close()
        pedal = state.get("pedal")
        if pedal is not None:
            pedal.close()
        stop_viser()
        stop_plots()

    @ui.page("/")
    def index() -> None:
        ui.add_head_html('<link rel="stylesheet" href="/_dfc/static/stx.css">')
        ui.add_head_html(sp.PAGE_CSS)
        ui.add_head_html(KEYBIND_JS)
        page = DashboardPage(bus, rig, compose_error)
        page.camera_views = camera_views
        page.snap = bus.snapshot
        page.build()
        client = ui.context.client

        def attach() -> None:
            # Only a page with a live socket listens: a bare HTTP GET (curl, a
            # link preview) builds the page too, and must not swallow a one-shot
            # run alert that no one will ever see.
            bus.subscribe(page.on_snapshot, page.on_alert)
            page.on_snapshot(bus.snapshot)  # catch up on anything missed while away

        def detach() -> None:
            bus.unsubscribe(page.on_snapshot, page.on_alert)

        client.on_connect(attach)
        client.on_disconnect(detach)
        client.on_delete(detach)

    ui.run(
        host=args.host, port=args.port, title="dual-flexiv experiments", favicon="🤖",
        dark=True, reload=False, show=False, tailwind=False, show_welcome_message=False,
        reconnect_timeout=10.0,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
