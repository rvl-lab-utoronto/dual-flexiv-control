"""The Agent Manager as its own web service.

    python -m dual_flexiv_control.dashboard.agent_manager --server http://127.0.0.1:28100

It reads one skill server over HTTP and the files under the runtime folder
(``DFC_RUNTIME_DIR``, or ``runtime`` in the working directory). It does not talk
to the session daemon, the control service or the rig, so it has a fixed address
and stays up when the dashboard restarts.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from urllib.parse import urlsplit

from .skill_panel import AGENT_MANAGER_PORT

STATIC_DIR = Path(__file__).resolve().parent / "static"
TITLE = "Agent Manager · dual-flexiv experiments"


def server_url(text: str) -> str:
    """``http://host:port`` of the skill server, with nothing after the port."""
    url = urlsplit(text)
    try:
        port = url.port
    except ValueError:
        port = None
    if url.scheme != "http" or not url.hostname or port is None or url.path not in ("", "/") \
            or url.query or url.fragment or url.username or url.password:
        raise argparse.ArgumentTypeError("expected http://host:port")
    host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
    return f"http://{host}:{port}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dfc-agent-manager", description=__doc__.split("\n")[0])
    parser.add_argument("--server", required=True, type=server_url,
                        help="the skill server to show, http://host:port")
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=AGENT_MANAGER_PORT,
                        help=f"HTTP port (default {AGENT_MANAGER_PORT})")
    parser.add_argument("--dashboard-port", type=int, default=None,
                        help="port of a dashboard on this machine, for the link back to it")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from nicegui import app
    from nicegui import ui

    from . import cap
    from . import cap_fidelity
    from . import skill_panel

    app.add_static_files("/_dfc/static", str(STATIC_DIR))
    cap_fidelity.serve_pictures(app)

    @ui.page("/", title=TITLE)
    def index(skill: str = "") -> None:
        dashboard = skill_panel.sibling_url(args.dashboard_port) if args.dashboard_port else None
        cap.build(args.server, skill, dashboard=dashboard)

    ui.run(
        host=args.host, port=args.port, title=TITLE, favicon="🧠",
        dark=True, reload=False, show=False, tailwind=False, show_welcome_message=False,
        reconnect_timeout=10.0,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
