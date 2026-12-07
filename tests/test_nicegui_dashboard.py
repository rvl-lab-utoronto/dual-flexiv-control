"""Non-UI logic of the NiceGUI dashboard (``dual_flexiv_control.nicegui_dashboard``).

The page itself is verified in a browser (``docs/nicegui-parity``); these cover
the pieces underneath it: the Streamlit-free bridge to ``dashboard/app.py``, the
acknowledged-command session manager, the pushed-state adapter, the markdown
subset, the camera stream encoder and the launch options.
"""

from __future__ import annotations

import subprocess
import sys
import threading

import numpy as np
import pytest

from dual_flexiv_control.dashboard import arms
from dual_flexiv_control.dashboard import session
from dual_flexiv_control.nicegui_dashboard import bus
from dual_flexiv_control.nicegui_dashboard import camera_stream
from dual_flexiv_control.nicegui_dashboard import streamlit_port as sp

# --- the bridge to dashboard/app.py ------------------------------------------------


def test_bridge_loads_without_importing_streamlit():
    code = (
        "import sys\n"
        "from dual_flexiv_control.nicegui_dashboard import streamlit_port as sp\n"
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'\n"
        "assert sp.parse_port('8000') == (8000, None)\n"
        "print(len(sp.PAGE_CSS))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) > 10_000


def test_bridge_exports_the_same_layout_constants_as_the_streamlit_app():
    pytest.importorskip("streamlit")
    from dual_flexiv_control.dashboard import app

    assert sp.PAGE_CSS == app._PAGE_CSS
    assert sp.TASK_ROW_COLUMNS == app.TASK_ROW_COLUMNS
    assert sp.LEADER_ROW_COLUMNS == app.LEADER_ROW_COLUMNS
    assert sp.CONTROL_ROW_COLUMNS == app.CONTROL_ROW_COLUMNS
    assert sp.EVAL_ROW_COLUMNS == app.EVAL_ROW_COLUMNS
    assert tuple(sp.CONTROL_MODES) == tuple(app.CONTROL_MODES)
    assert tuple(sp.CONTENT_VIEWS) == tuple(app.CONTENT_VIEWS)


def test_bridge_page_css_carries_every_style_block():
    # app.py builds the CSS with ``=`` and then ``+=``; both halves must come over.
    assert ".st-key-dashboard_outer_columns" in sp.PAGE_CSS
    assert ".st-key-next_run_control_card_left button" in sp.PAGE_CSS
    assert sp.PAGE_CSS.count("<style>") == sp.PAGE_CSS.count("</style>") >= 2


def test_bridge_pure_helpers_behave_like_the_originals():
    assert sp.parse_port("") == (None, None)
    assert sp.parse_port("70000")[0] is None and "port must be" in sp.parse_port("70000")[1]
    assert 'dfc-status-dot-green' in sp.status_dot("green", "live")
    status = type("Status", (), {"camera": "wrist", "views": ("color",), "live_views": ("color",),
                                 "detected": True})()
    row = sp.markdown_of("_render_camera_row", status)
    assert "wrist" in row


def test_bridge_fails_loudly_when_app_drops_a_name(monkeypatch, tmp_path):
    stub = tmp_path / "app.py"
    stub.write_text("from __future__ import annotations\nCONTROL_MODES = ('Run',)\n")
    monkeypatch.setattr(sp, "APP_PATH", stub)
    with pytest.raises(ImportError, match="no longer defines"):
        sp._load()


# --- pushed state -> SessionView ------------------------------------------------------


def test_view_from_state_maps_a_daemon_push():
    raw = {
        "state": "collection", "phase": "collection", "task": "cube", "run_seq": "3",
        "run_id": "1_abc", "rig": "right_wrist", "sim": True, "message": None,
        "cameras_down": ["wrist_right"], "arms_down": [], "pending": None,
        "factr_servers": None, "heartbeat_ts": 1.0, "pid": 42,
        "a_field_added_by_a_newer_daemon": {"x": 1},
    }
    view = bus.view_from_state(raw, "/tmp/session.log")
    assert view.state == "collection" and view.task == "cube"
    assert view.run_seq == 3
    assert view.cameras_down == ("wrist_right",) and view.arms_down == ()
    assert view.log_path == "/tmp/session.log"
    assert view.run_active


def test_view_from_state_tolerates_a_sparse_push():
    view = bus.view_from_state({"state": "viewing"}, None)
    assert view.state == "viewing" and view.run_seq == 0
    assert view.cameras_down == () and view.pending is None


# --- acknowledged commands ---------------------------------------------------------------


def _manager(monkeypatch, detached: bool) -> bus.AckSessionManager:
    monkeypatch.setenv("DFC_SESSION_DETACHED", "1" if detached else "0")
    return bus.AckSessionManager()


def test_ack_manager_routes_commands_through_request_when_detached(monkeypatch):
    manager = _manager(monkeypatch, detached=True)
    seen = []
    reply = {"reply": 1, "cmd": "start", "message": "start failed: no", "state": {"state": "viewing"}}

    def request(cmd, timeout_s=10.0):
        seen.append((cmd, timeout_s))
        return reply

    monkeypatch.setattr(manager, "request", request)
    assert manager.send({"cmd": "start"}) is True
    assert seen == [({"cmd": "start"}, bus.ACK_TIMEOUT_S)]
    assert manager.take_reply() == reply
    assert manager.take_reply() is None  # one-shot


def test_ack_manager_reports_an_unacknowledged_command(monkeypatch):
    manager = _manager(monkeypatch, detached=True)
    monkeypatch.setattr(manager, "request", lambda cmd, timeout_s=10.0: None)
    assert manager.send({"cmd": "stop"}) is False
    assert manager.take_reply() is None


def test_ack_manager_replies_are_per_thread(monkeypatch):
    manager = _manager(monkeypatch, detached=True)
    monkeypatch.setattr(
        manager, "request", lambda cmd, timeout_s=10.0: {"cmd": cmd["cmd"], "message": None}
    )
    manager.send({"cmd": "main"})
    other: list = []

    def worker():
        other.append(manager.take_reply())  # nothing was sent from this thread
        manager.send({"cmd": "worker"})
        other.append(manager.take_reply())

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert other == [None, {"cmd": "worker", "message": None}]
    assert manager.take_reply() == {"cmd": "main", "message": None}


def test_ack_manager_falls_back_to_send_without_a_control_socket(monkeypatch):
    manager = _manager(monkeypatch, detached=False)
    monkeypatch.setattr(session.SessionManager, "send", lambda self, cmd: True)
    monkeypatch.setattr(
        manager, "request", lambda *a, **k: pytest.fail("request used on the stdin transport")
    )
    assert manager.send({"cmd": "stop"}) is True
    assert manager.take_reply() is None


def test_bus_holds_a_run_alert_until_a_page_listens(monkeypatch):
    monkeypatch.setenv("DFC_SESSION_DETACHED", "1")
    session_bus = bus.SessionBus("right_wrist", True)
    taken = []
    monkeypatch.setattr(session_bus.registry, "take_alert", lambda: taken.append(1) or None)
    monkeypatch.setattr(session_bus.registry, "history", lambda: [])
    monkeypatch.setattr(session_bus.manager, "view", lambda: session.SessionView(state="down"))
    monkeypatch.setattr(session_bus, "_ensure", lambda: None)
    monkeypatch.setattr(session_bus, "_subscribed", lambda: False)
    monkeypatch.setattr(session_bus, "_read_health", bus.Health)
    session_bus._tick()
    assert taken == []  # nobody to show it to: leave it with the registry
    session_bus.subscribe(lambda snapshot: None, lambda alert: None)
    session_bus._tick()
    assert taken == [1]
    assert session_bus.snapshot.view.state == "down"


# --- launch-time overrides -----------------------------------------------------------------


def test_extra_overrides_reach_composes_and_the_daemon(monkeypatch):
    monkeypatch.setenv(
        arms.EXTRA_OVERRIDES_ENV_VAR, "runtime.sim=true rig=bench recording.root=/x junk"
    )
    assert arms.extra_overrides() == ["runtime.sim=true", "recording.root=/x"]
    cmd = session._daemon_cmd("right_wrist", sim=False, detached=True)
    assert "rig=right_wrist" in cmd and "rig=bench" not in cmd
    assert "recording.root=/x" in cmd
    # The explicit sim flag is the only runtime.sim override, and it is last.
    assert [c for c in cmd if c.startswith("runtime.sim=")] == ["runtime.sim=false"]
    assert cmd[-1] == "runtime.sim=false"


def test_no_extra_overrides_by_default(monkeypatch):
    monkeypatch.delenv(arms.EXTRA_OVERRIDES_ENV_VAR, raising=False)
    assert arms.extra_overrides() == []


# --- camera stream ---------------------------------------------------------------------------


def test_encode_jpeg_downsizes_and_keeps_aspect():
    cv2 = pytest.importorskip("cv2")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:, :, 0] = 255  # RGB red
    data = camera_stream.encode_jpeg(frame, max_width=320)
    assert data[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (240, 320, 3)
    blue, green, red = (int(v) for v in decoded[120, 160])
    assert red > 200 and blue < 60 and green < 60  # RGB in, not swapped


def test_encode_jpeg_leaves_small_and_grayscale_frames_alone():
    cv2 = pytest.importorskip("cv2")
    data = camera_stream.encode_jpeg(np.full((48, 64), 128, dtype=np.uint8), max_width=1280)
    decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert decoded.shape[:2] == (48, 64)


def test_multipart_chunk_frames_one_jpeg():
    chunk = camera_stream.multipart_chunk(b"JPEGDATA")
    assert chunk.startswith(b"--" + camera_stream.BOUNDARY + b"\r\n")
    assert b"Content-Type: image/jpeg\r\n" in chunk
    assert b"Content-Length: 8\r\n\r\nJPEGDATA\r\n" in chunk


def test_frame_source_without_a_run_yields_no_frame(monkeypatch, tmp_path):
    from dual_flexiv_control.dashboard import cameras

    monkeypatch.setattr(cameras, "_runtime_root", lambda runtime_dir: tmp_path / "missing")
    view = cameras.CameraView("cam/x/color", "x", "color", 64, 48, 3, "uint8")
    source = camera_stream.FrameSource(view)
    assert source.frame() is None and source.jpeg() is None
    source.close()


# --- pieces that need NiceGUI installed -------------------------------------------------------


def test_markdown_subset():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.nicegui_dashboard import stx

    assert stx.md("**Rig** · `right_wrist`") == (
        "<p><strong>Rig</strong> · <code>right_wrist</code></p>"
    )
    assert 'class="stMarkdownColoredText stx-c-gray"' in stx.md(":gray[off `a<b`]")
    assert "<code>a&lt;b</code>" in stx.md(":gray[off `a<b`]")
    heading = stx.md("#### Followers")
    assert "<h4><span>Followers</span>" in heading and "stHeadingWithActionElements" in heading
    assert stx.md("one\n\ntwo").count("<p>") == 2
    # The app's own markup passes through; text from elsewhere goes through safe().
    assert stx.md('<h4 class="dfc-inline-control-label">Task</h4>').count("<h4") == 1
    assert stx.md(stx.safe("got <class 'int'> & more")) == "<p>got &lt;class 'int'> &amp; more</p>"


def test_code_blocks_keep_carriage_returns():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.nicegui_dashboard import stx

    html = stx._code_html("10%\r20%\n<done>")
    assert "&#13;" in html and "\r" not in html
    assert "&lt;done&gt;" in html


def test_launch_options(monkeypatch):
    pytest.importorskip("nicegui")
    from dual_flexiv_control.nicegui_dashboard import launch

    monkeypatch.delenv("DFC_SESSION_DETACHED", raising=False)
    monkeypatch.delenv(launch.RIG_ENV_VAR, raising=False)
    monkeypatch.setenv(arms.EXTRA_OVERRIDES_ENV_VAR, "runtime.sim=false recording.root=/x")
    args = launch.parse_args(["--rig", "right_wrist", "--sim", "--port", "8600", "--no-pedal"])
    assert (args.port, args.no_pedal, args.host) == (8600, True, "0.0.0.0")
    launch.apply_launch_env(args)
    import os

    assert os.environ["DFC_SESSION_DETACHED"] == "1"
    assert os.environ[launch.RIG_ENV_VAR] == "right_wrist"
    assert arms.extra_overrides() == ["recording.root=/x", "runtime.sim=true"]
    assert launch.parse_args([]).port == launch.DEFAULT_PORT == 8502


def test_resolve_rig_falls_back_with_a_message():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.nicegui_dashboard import launch

    rig, error = launch.resolve_rig("right_wrist")
    assert rig.name == "right_wrist" and error is None
    rig, error = launch.resolve_rig("no_such_rig")
    assert rig is not None and "Unknown rig `no_such_rig`" in error


def test_viewer_urls_follow_the_browser_host():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.nicegui_dashboard import content

    assert content.browser_url("http://127.0.0.1:9090", "rig-pc:8502") == "http://rig-pc:9090"
    assert content.browser_url("http://127.0.0.1:9090", "localhost:8502") == "http://127.0.0.1:9090"
    assert content.browser_url("http://127.0.0.1:9090", None) == "http://127.0.0.1:9090"
    assert content.with_query("http://h:1", "dfc_view=4") == "http://h:1?dfc_view=4"
    assert content.with_query("http://h:1/?a=1", "dfc_plot=19") == "http://h:1/?a=1&dfc_plot=19"
