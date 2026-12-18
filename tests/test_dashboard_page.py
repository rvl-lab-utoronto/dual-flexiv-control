"""Non-UI logic of the dashboard page (``dual_flexiv_control.dashboard``).

The page itself is verified in a browser; these cover the pieces underneath
it: the value-only module ``dashboard/logic.py``, the acknowledged-command
session manager, the pushed-state adapter, the markdown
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
from dual_flexiv_control.dashboard import bus
from dual_flexiv_control.dashboard import camera_stream
from dual_flexiv_control.dashboard import logic

# --- dashboard/logic.py ------------------------------------------------------------


def test_logic_loads_without_a_ui_stack():
    code = (
        "import sys\n"
        "from dual_flexiv_control.dashboard import logic\n"
        "assert 'nicegui' not in sys.modules, 'nicegui was imported'\n"
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'\n"
        "assert logic.parse_port('8000') == (8000, None)\n"
        "print(len(logic.PAGE_CSS))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) > 10_000


def test_page_css_carries_every_style_block():
    assert ".st-key-dashboard_outer_columns" in logic.PAGE_CSS
    assert ".st-key-next_run_control_card_left button" in logic.PAGE_CSS
    assert logic.PAGE_CSS.count("<style>") == logic.PAGE_CSS.count("</style>") >= 2


def test_port_parsing_status_dot_and_camera_row():
    assert logic.parse_port("") == (None, None)
    assert logic.parse_port("70000")[0] is None and "port must be" in logic.parse_port("70000")[1]
    assert 'dfc-status-dot-green' in logic.status_dot("green", "live")
    status = type("Status", (), {"camera": "wrist", "views": ("color",), "live_views": ("color",),
                                 "detected": True})()
    row = logic.camera_row_markdown(status)
    assert "wrist" in row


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


def test_go_home_blocks_launch_and_switch_without_becoming_a_run(monkeypatch):
    from dual_flexiv_control.dashboard import runner

    view = bus.view_from_state({"state": "moving_home", "rig": "bimanual"}, None)
    manager = _manager(monkeypatch, detached=False)
    monkeypatch.setattr(manager, "view", lambda: view)
    registry = runner.RunRegistry(manager)
    assert view.busy and not view.run_active and registry.active() is None
    assert not logic.eval_launchable(view)
    assert not manager.stop_session() and not manager.restart_session("bimanual", True)
    for switch in (False, True):
        with pytest.raises(RuntimeError, match="Go home"):
            registry.launch(None, "collection", switch=switch)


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


def test_cancel_next_to_stop_is_bound_to_current_local_eval(monkeypatch):
    pytest.importorskip("nicegui")
    from contextlib import nullcontext
    from types import SimpleNamespace
    from dual_flexiv_control.dashboard import page, runner, stx

    manager = _manager(monkeypatch, detached=False)
    sent, buttons = [], {}
    monkeypatch.setattr(manager, "send", lambda cmd: sent.append(cmd) or True)
    monkeypatch.setattr(runner, "_log_event", lambda *args: None)
    monkeypatch.setattr(stx, "container", lambda **kw: nullcontext())
    monkeypatch.setattr(stx, "button", lambda label, **kw: buttons.update({kw["key"]: (label, kw)}))
    view = session.SessionView(state="eval", task="blocks", run_id="session", run_seq=5, run_started_ts=100.)
    active = SimpleNamespace(phase="eval", status="running")
    dashboard = page.DashboardPage(SimpleNamespace(
        registry=runner.RunRegistry(manager), snapshot=bus.Snapshot(view, active=active),
    ), None, None)
    dashboard.command = lambda fn, *args: fn(*args)
    panel = dashboard.skill_panel
    panel.base = "http://localhost:8000"
    launch = "a" * 32
    current = dict(task="blocks", run_id="session", started=101., launch_id=launch, agent_mode="continuous")
    panel.status = dict(serving_backend="dfc-skill-server", runtime_dir=session._runtime_dir(), current=current)
    dashboard._build_run_stop()
    assert list(buttons) == ["run_stop", "run_cancel"]
    assert buttons["run_cancel"][0] == "Cancel"
    buttons["run_stop"][1]["on_click"](None)
    buttons["run_cancel"][1]["on_click"](None)
    assert sent == [{"cmd": "stop"}, {"cmd": "cancel_eval", "run_id": "session",
                                      "run_seq": 5, "launch_id": launch}]
    for mismatch in ({"started": 90.}, {"run_id": "other"}, {"launch_id": "../bad"}, {"task": "other"}):
        panel.status["current"] = {**current, **mismatch}
        assert dashboard._review_launch() is None
    panel.status["current"] = current
    panel.base = "http://remote:8000"
    assert dashboard._review_launch() is None
    panel.base = "http://localhost:8000"
    buttons.clear()
    active.status = "stopping"
    dashboard._build_run_stop()
    assert list(buttons) == ["run_stop"] and buttons["run_stop"][1]["disabled"]


def test_go_home_shows_progress_stop_and_result(monkeypatch):
    pytest.importorskip("nicegui")
    from types import SimpleNamespace
    from dual_flexiv_control.dashboard import page, runner, stx

    manager = _manager(monkeypatch, detached=False)
    sent, alerts, buttons = [], [], {}
    monkeypatch.setattr(manager, "send", lambda cmd: sent.append(cmd) or True)
    monkeypatch.setattr(runner, "_log_event", lambda *args: None)
    monkeypatch.setattr(stx, "alert", lambda kind, text, *_: alerts.append((kind, text)))
    monkeypatch.setattr(stx, "button", lambda label, **kw: buttons.update({kw["key"]: kw}))
    dashboard = page.DashboardPage(SimpleNamespace(
        registry=runner.RunRegistry(manager), snapshot=bus.Snapshot(session.SessionView(
            state="moving_home", message="Planning the left arm route home",
        )),
    ), None, None)
    dashboard.command = lambda fn: fn()
    dashboard._build_home_status()
    dashboard._build_run_status()
    assert alerts == [("info", "Planning the left arm route home")]
    assert dashboard._gripper_disabled() and dashboard._zero_force_disabled()
    buttons["run_stop"]["on_click"](None)
    assert sent == [{"cmd": "stop"}]
    buttons.clear()
    for message, kind in (
        ("left home reached", "success"),
        ("left home stopped", "info"),
        ("right home refused — static camera", "warning"),
        ("right home failed — arm disconnected", "error"),
    ):
        dashboard.snap = bus.Snapshot(session.SessionView(state="viewing", message=message))
        dashboard._build_home_status()
        assert alerts[-1] == (kind, message)
        assert dashboard._section_message("cameras") is dashboard._section_message("arms") is None
        assert "run_stop" not in buttons


def test_markdown_subset():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import stx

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
    from dual_flexiv_control.dashboard import stx

    html = stx._code_html("10%\r20%\n<done>")
    assert "&#13;" in html and "\r" not in html
    assert "&lt;done&gt;" in html


def test_launch_options(monkeypatch):
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import launch

    # Track both assignments even if the parent process has neither variable.
    monkeypatch.setenv("DFC_SESSION_DETACHED", "0")
    monkeypatch.setenv(launch.RIG_ENV_VAR, "")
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
    from dual_flexiv_control.dashboard import launch

    rig, error = launch.resolve_rig("right_wrist")
    assert rig.name == "right_wrist" and error is None
    rig, error = launch.resolve_rig("no_such_rig")
    assert rig is not None and "Unknown rig `no_such_rig`" in error


def test_viewer_urls_follow_the_browser_host():
    pytest.importorskip("nicegui")
    from dual_flexiv_control.dashboard import content

    assert content.browser_url("http://127.0.0.1:9090", "rig-pc:8502") == "http://rig-pc:9090"
    assert content.browser_url("http://127.0.0.1:9090", "localhost:8502") == "http://127.0.0.1:9090"
    assert content.browser_url("http://127.0.0.1:9090", None) == "http://127.0.0.1:9090"
    assert content.with_query("http://h:1", "dfc_view=4") == "http://h:1?dfc_view=4"
    assert content.with_query("http://h:1/?a=1", "dfc_plot=19") == "http://h:1/?a=1&dfc_plot=19"


# --- Policy Learning: the values under the tab ------------------------------------------


def _learning():
    from dual_flexiv_control.dashboard import learning

    return learning


def _training_host():
    from dual_flexiv_control.dashboard import training_hosts

    return training_hosts.configured_training_hosts()[0]


def _dataset(**kwargs):
    from dual_flexiv_control.dashboard import training

    fields = {
        "repo_id": "dfc/replug",
        "num_episodes": 12,
        "num_frames": 3600,
        "video_keys": tuple(f"observation.images.{c}" for c in training.TRAINING_CAMERAS),
    }
    return type("Dataset", (), {**fields, **kwargs})()


def _plan(datasets=None, **overrides):
    from dual_flexiv_control.dashboard import training

    host = _training_host()
    defaults = training.default_config(training.DEFAULT_BASE_POLICY, host.key)
    policy = next(p for p in training.BASE_POLICIES if p.key == training.DEFAULT_BASE_POLICY)
    form = {
        "policy_labels": (policy.label,),
        "output_labels": (training.OUTPUT_SPACE_LABELS[defaults.output_space],),
        "mode_labels": (training.FINETUNE_MODE_LABELS[defaults.finetune_mode],),
        "train_steps_raw": "20000",
        "batch_sizes_raw": "8",
        "gpu_types": (defaults.gpu_type,),
        "gpu_devices_raw": "1",
        "walltimes": (defaults.walltime,),
        "camera_masks": {},
        "proprio_masks": {},
        "job_name": "replug",
        "freeze_paligemma_backbone": False,
        "wandb_enabled": True,
    }
    form.update(overrides)
    return _learning().plan_sweep(tuple(datasets or (_dataset(),)), host, **form)


def test_learning_module_loads_without_importing_streamlit():
    code = (
        "import sys\n"
        "from dual_flexiv_control.dashboard import learning\n"
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'\n"
        "print(learning.launch_label(2))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Launch 2 policy learning jobs"


def test_sweep_field_marks_a_field_holding_several_values():
    learning = _learning()
    assert learning.sweep_count("8, 16,8") == 2
    assert learning.sweep_count(("a", "b", "c")) == 3
    assert learning.sweep_field("batch_size", "Batch size", "8") == (
        "learning_sweep_field_batch_size_single", "Batch size",
    )
    assert learning.sweep_field("gpu_type::killarney", "GPU partition", ("a", "b")) == (
        "learning_sweep_field_gpu_type_killarney_active", "GPU partition `×2`",
    )


def test_plan_sweep_of_one_job_is_launchable_under_its_prefix():
    learning = _learning()
    plan = _plan()
    assert [config.job_name for config in plan.configs] == ["replug"]
    assert plan.warnings == () and not plan.launch_disabled and not plan.job_name_missing
    assert learning.launch_label(len(plan.configs)) == "Launch 1 policy learning job"
    assert "over this dataset" in learning.launch_help(plan, 1, "Killarney")
    assert "Compile all selected datasets" in learning.launch_help(plan, 2, "Killarney")
    assert learning.generated_names_caption(plan.configs) == "Generated job name: `replug`"


def test_plan_sweep_names_members_after_the_fields_that_vary():
    plan = _plan(train_steps_raw="10000, 20000", batch_sizes_raw="8,16")
    names = [config.job_name for config in plan.configs]
    assert len(names) == 4 and len(set(names)) == 4
    assert all(name.startswith("replug__steps-") and "__batch-" in name for name in names)
    assert not plan.launch_disabled
    caption = _learning().generated_names_caption(plan.configs, limit=3)
    assert caption.startswith("Generated job names: ") and caption.endswith("… (+1)")


def test_plan_sweep_blocks_the_launch_and_says_why():
    learning = _learning()
    missing_name = _plan(job_name="  ")
    assert missing_name.job_name_missing and missing_name.launch_disabled
    assert missing_name.configs == ()
    assert learning.launch_help(missing_name, 1, "Killarney").startswith("Resolve")

    indivisible = _plan(batch_sizes_raw="8", gpu_devices_raw="3")
    assert indivisible.launch_disabled
    assert indivisible.warnings == (
        "Batch size must be divisible by GPU request: batch 8 / 3 GPUs.",
    )

    unparsable = _plan(train_steps_raw="many")
    assert unparsable.launch_disabled and "whole numbers" in unparsable.warnings[0]

    nothing_chosen = _plan(policy_labels=(), walltimes=())
    assert nothing_chosen.launch_disabled
    assert nothing_chosen.warnings == ("Choose at least one base model, walltime option.",)

    empty_recording = _plan(datasets=(_dataset(num_episodes=0),))
    assert empty_recording.launch_disabled and empty_recording.warnings == ()


def test_plan_sweep_masks_cameras_missing_from_any_selected_dataset():
    from dual_flexiv_control.dashboard import training

    first, *rest = training.TRAINING_CAMERAS
    partial = _dataset(repo_id="dfc/one_camera", video_keys=(f"observation.images.{first}",))
    plan = _plan(datasets=(_dataset(), partial))
    assert plan.available_cameras == frozenset({first})
    assert plan.configs[0].masked_cameras == tuple(rest)
    assert not plan.launch_disabled

    all_masked = _plan(datasets=(_dataset(), partial), camera_masks={first: True})
    assert all_masked.launch_disabled
    assert all_masked.warnings == ("Leave at least one available training camera unmasked.",)


def _job(tmp_path, state, *, log=None, command=("python", "train.py"), returncode=None):
    from dual_flexiv_control.dashboard import training

    log_path = tmp_path / f"{state}.log"
    if log is not None:
        log_path.write_text(log)
    return training.PolicyTrainingJob(
        job_id=f"job-{state}", repo_id="dfc/replug", policy_type=training.POLICY_TYPE,
        policy_label=training.POLICY_LABEL, pid=0, output_dir=str(tmp_path / "output"),
        log_path=str(log_path), command=tuple(command),
        config=training.PolicyTrainingConfig(num_train_steps=20_000, job_name="replug"),
        returncode=returncode, state=state, started_at="2026-12-01T09:00:00-05:00",
        record_path=str(tmp_path / f"{state}.json"),
    )


_FAILED_LOG = (
    "INFO Saving checkpoint at step 5000\n"
    "Progress on: 7.50kit/20.0kit rate:2.1it/s remaining:1:49:39\n"
)


def test_job_card_of_a_failed_job_offers_resume_and_pull(tmp_path):
    learning = _learning()
    job = _job(tmp_path, "failed", log=_FAILED_LOG, returncode=1)
    card = learning.job_card(job, None)
    assert card.checkpoint_steps == (5000,) and card.download_target_step == 5000
    assert card.pullable and not card.pulled_available and not card.pulled_is_current
    resumable, help_text = learning.resume_control(job, card.checkpoint_steps)
    assert resumable and "newest checkpoint" in help_text
    assert learning.pull_label(None, card.pulled_is_current) == "Pull checkpoint"
    markup, is_caption = learning.progress_markup(job, card)
    assert not is_caption and markup.startswith('<div class="dfc-policy-progress"')
    assert "Step ≈7,500 / 20,000" in markup and 'title="Checkpoint 5,000' in markup


def test_job_card_without_a_log_waits_and_cannot_resume(tmp_path):
    learning = _learning()
    job = _job(tmp_path, "interrupted", command=())
    card = learning.job_card(job, None)
    assert card.checkpoint_steps == () and not card.pullable and not card.progress_is_live
    assert learning.resume_control(job, card.checkpoint_steps) == (
        False, "No retained checkpoint is available to resume from.",
    )
    markup, is_caption = learning.progress_markup(job, card)
    assert is_caption and markup.startswith("Step unavailable / 20,000")
    assert learning.artifact_paths(job).endswith(f"Record: `{job.record_path}`")


def test_finished_and_running_jobs_show_no_resume_button(tmp_path):
    learning = _learning()
    done = _job(tmp_path, "succeeded", returncode=0)
    assert learning.resume_control(done, ()) is None
    card = learning.job_card(done, None)
    assert card.pullable and card.download_target_step == 20_000
    assert learning.resume_control(_job(tmp_path, "running"), (5000,)) is None


def test_pull_label_follows_the_transfer():
    learning = _learning()
    status = lambda state, running: type("Pull", (), {"state": state, "running": running})()  # noqa: E731
    assert learning.pull_label(status("running", True), False) == "Pulling checkpoint…"
    assert learning.pull_label(status("succeeded", False), True) == "✓ Checkpoint pulled"
    assert learning.pull_label(status("failed", False), False) == "Retry pull"
    assert learning.pull_label(status("succeeded", False), False) == "Pull checkpoint"


def test_log_preview_height_grows_with_its_lines_up_to_the_limit():
    learning = _learning()
    assert learning.log_height("one line") == logic.POLICY_JOB_LOG_MIN_HEIGHT_PX
    assert learning.log_height("a\nb\nc") == (
        logic.POLICY_JOB_LOG_MIN_HEIGHT_PX + 2 * logic.POLICY_JOB_LOG_LINE_HEIGHT_PX
    )
    assert learning.log_height("x\n" * 500) == logic.POLICY_JOB_LOG_MAX_HEIGHT_PX


def test_a_label_click_counts_once_despite_its_help_button():
    from dual_flexiv_control.dashboard import stx

    # The browser re-dispatches a label click on the help button inside it.
    assert "closest('button')" in stx._LABEL_CLICK_JS


def _panel(monkeypatch, host_key="killarney"):
    """A Policy Learning panel with no page under it: actions run, nothing is drawn."""
    import asyncio

    learning = _learning()
    toasts: list[str] = []
    host = type("Host", (), {"key": host_key, "label": host_key.title()})()
    bus = type("Bus", (), {
        "active_cluster_user": lambda self: "simuser",
        "active_cluster_host": lambda self: host,
    })()
    page = type("Page", (), {
        "bus": bus, "content": None, "toast": lambda self, message, icon=None: toasts.append(message),
    })()

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(learning.run, "io_bound", inline)
    panel = learning.LearningPanel(page)
    monkeypatch.setattr(panel, "reload_history", lambda: None)
    return panel, host, toasts, asyncio.run


def test_launch_submits_every_sweep_member_to_the_selected_host(monkeypatch):
    learning = _learning()
    panel, host, toasts, run_async = _panel(monkeypatch, host_key="borabora")
    calls = []
    monkeypatch.setattr(
        learning._training, "launch",
        lambda dataset, config, **kwargs: calls.append((dataset.repo_id, config.job_name, kwargs)),
    )
    plan = _plan(train_steps_raw="1000, 2000")
    run_async(panel._launch((_dataset(),), plan.configs, host))
    assert [(repo, name) for repo, name, _ in calls] == [
        ("dfc/replug", "replug__steps-1000"), ("dfc/replug", "replug__steps-2000"),
    ]
    assert all(
        kwargs == {"cluster_user": "simuser", "training_host": "borabora"}
        for _, _, kwargs in calls
    )
    assert toasts[-1] == "Launched 2 policy learning jobs." and panel._notes == {}


def test_launch_on_the_default_cluster_and_a_partly_failed_sweep(monkeypatch):
    learning = _learning()
    panel, host, toasts, run_async = _panel(monkeypatch)
    seen = []

    def launch(dataset, config, **kwargs):
        seen.append(kwargs)
        if config.job_name.endswith("2000"):
            raise RuntimeError("no <socket>")

    monkeypatch.setattr(learning._training, "launch", launch)
    plan = _plan(train_steps_raw="1000, 2000")
    run_async(panel._launch((_dataset(),), plan.configs, host))
    # Killarney is the backend's default: no explicit host, as the Streamlit app passes it.
    assert seen == [{"cluster_user": "simuser"}] * 2
    kind, text, _icon = panel._notes["launch"]
    assert kind == "error"
    assert text == (
        "Launched 1 of 2 policy learning jobs. "
        "Failed: replug__steps-2000: no &lt;socket>"
    )


def test_launch_compiles_several_datasets_into_one_snapshot(monkeypatch):
    learning = _learning()
    panel, host, toasts, run_async = _panel(monkeypatch)
    compiled = _dataset(repo_id="dfc/compiled", num_episodes=20)
    monkeypatch.setattr(
        learning._training_dataset, "compile_training_datasets", lambda datasets: compiled
    )
    launched = []
    monkeypatch.setattr(
        learning._training, "launch",
        lambda dataset, config, **kwargs: launched.append(dataset.repo_id),
    )
    datasets = (_dataset(), _dataset(repo_id="dfc/second"))
    run_async(panel._launch(datasets, _plan(datasets=datasets).configs, host))
    assert launched == ["dfc/compiled"]
    assert toasts[-1] == "Launched 1 policy learning job on the compiled 20-episode dataset."


def test_json_tree_escapes_and_marks_empty_containers_collapsed():
    from dual_flexiv_control.dashboard import stx

    html = stx._json_node(None, {"name": "<b>x</b>", "steps": 3, "on": True, "cams": [], "sub": {"k": 1.5}})
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html
    assert html.count('class="variable-row"') == 4  # name, steps, on, sub.k
    assert html.count('class="object-key-val stx-json-collapsed"') == 1  # the empty list
    assert ">true<" in html and ">3<" in html and ">1.5<" in html
    # An empty list has no rows to hide, so no ellipsis either.
    assert html.count('class="node-ellipsis"') == 2  # root and "sub"


def test_plotly_theme_is_streamlits_dark_theme():
    from dual_flexiv_control.dashboard import stx

    theme = stx._plotly_template()
    assert theme["data"] == {}
    assert theme["layout"]["margin"] == {"pad": 8, "r": 0, "l": 0}
    assert theme["layout"]["xaxis"]["showgrid"] is False
    assert theme["layout"]["legend"]["font"]["color"] == "#fafafa"


def test_auto_policy_type_picks_the_profile_the_handshake_calls_for(monkeypatch):
    from dual_flexiv_control.dashboard import policy_servers

    base = {"robot": "dual_flexiv", "policy_contract": {"control_kind": "qpos"}}
    handshakes = {
        8000: base,
        8001: {**base, "rtc": {"enabled": True, "protocol_version": 1}},
        8002: {**base, "force_conditioning": "vae_adaln"},
        8003: {"robot": "franka"},
    }

    def websocket(host, port, timeout_s):
        if port not in handshakes:
            raise ConnectionRefusedError("refused")
        return handshakes[port]

    def http(endpoint, timeout_s):
        if endpoint.endswith(":8777"):
            return {"server": {"serving_backend": "cosmos"}}
        raise ConnectionRefusedError("refused")

    monkeypatch.setattr(policy_servers, "_probe_websocket", websocket)
    monkeypatch.setattr(policy_servers, "_probe_http", http)
    picked = {
        port: policy_servers.auto_policy_type(
            policy_servers.inspect_policy_server("auto", "localhost", port)
        )
        for port in (8000, 8001, 8002, 8003, 8777, 9999)
    }
    assert picked == {
        8000: "openpi", 8001: "openpi_rtc", 8002: "openpi_force_adaln",
        8003: None, 8777: "cosmos", 9999: None,
    }
    unmatched = policy_servers.inspect_policy_server("auto", "localhost", 8003)
    assert unmatched.reachable and not unmatched.compatible
    assert "by hand in the Run row" in unmatched.error
    assert policy_servers.auto_policy_problem(unmatched) == unmatched.error
    down = policy_servers.inspect_policy_server("auto", "localhost", 9999)
    assert not down.reachable and down.policy_type == "auto"
    assert "ws://localhost:9999` is not reachable" in policy_servers.auto_policy_problem(down)
    cosmos = policy_servers.inspect_policy_server("auto", "localhost", 8777)
    assert cosmos.transport == "cosmos_http" and cosmos.picked_from
    assert "picked from the server" in policy_servers.policy_server_help(cosmos)
    assert policy_servers.auto_policy_problem(cosmos) is None


def test_auto_policy_asks_the_tasks_configured_server_when_nothing_is_typed():
    from dual_flexiv_control.dashboard import policy_servers

    policy_servers._endpoint_cache.clear()
    configured = policy_servers.eval_policy_endpoint(["runtime.sim=true"], None, None, None)
    assert configured == ("openpi", "localhost", 8000)
    typed = policy_servers.eval_policy_endpoint(["runtime.sim=true"], None, "10.0.0.7", 8123)
    assert typed == ("openpi", "10.0.0.7", 8123)


def test_every_profile_with_server_match_composes():
    from dual_flexiv_control.policy.profiles import profile_server_matches
    from dual_flexiv_control.session import compose_config

    matches = profile_server_matches()
    assert set(matches) == {"openpi", "openpi_rtc", "openpi_force_adaln", "cosmos", "skills"}
    for name, block in matches.items():
        cfg = compose_config([f"policy={name}", "runtime.sim=true"])
        assert {key: tuple(values) for key, values in cfg.policy.server_match.items()} == block



def test_policy_server_camera_requirement_is_checked_against_the_rig():
    from dual_flexiv_control.dashboard.policy_servers import PolicyServerInfo
    from dual_flexiv_control.dashboard.policy_servers import camera_requirement
    from dual_flexiv_control.dashboard.policy_servers import camera_requirement_label
    from dual_flexiv_control.policy.cameras import camera_contract_metadata
    from dual_flexiv_control.policy.cameras import rig_camera_ids

    rig = rig_camera_ids({
        "wrist_left": {"views": ["color", "depth"]},
        "static": {"views": ["left", "right"]},
    })
    assert rig == ("wrist_left", "static_left", "static_right")

    def info(metadata, reachable=True):
        return PolicyServerInfo(
            policy_type="openpi", adapter="openpi", transport="websocket",
            endpoint="ws://h:1", reachable=reachable, metadata=metadata,
        )

    # This repo's servers list camera_keys; jeju-style servers send a contract.
    ours = info({"camera_keys": ["static_left", "wrist_left"]})
    assert camera_requirement(ours, rig) == (("static_left", "wrist_left"), None)
    assert camera_requirement_label(ours) == " · cameras `static_left`, `wrist_left`"
    contract = info({"camera_contract": camera_contract_metadata(["static_left", "wrist_right"])})
    required, problem = camera_requirement(contract, rig)
    assert required == ("static_left", "wrist_right")
    assert "`wrist_right`" in problem and "does not have" in problem
    assert camera_requirement(info({}), rig) == (None, None)
    assert camera_requirement(info({"camera_keys": ["wrist_right"]}, reachable=False), rig) == (None, None)
    broken = info({"camera_contract": {"schema": "other"}})
    assert camera_requirement(broken, rig)[1].startswith("Invalid policy camera contract")
    assert camera_requirement_label(broken) == ""
    assert camera_requirement_label(info({"camera_contract": camera_contract_metadata([])})) == " · no cameras"


def test_openpi_adapter_sends_canonical_cameras_only_for_a_camera_contract():
    import numpy as np

    from dual_flexiv_control.policy.adapter import build_adapter
    from dual_flexiv_control.policy.cameras import camera_contract_metadata
    from dual_flexiv_control.session import compose_config

    cfg = compose_config(["policy=openpi", "runtime.sim=true"])
    adapter = build_adapter(cfg.policy)
    adapter.configure_server_metadata({"camera_keys": ["static_left"]})
    assert adapter._camera_contract is None  # wire keys stay with the profile YAML
    adapter.configure_server_metadata(
        {"camera_contract": camera_contract_metadata(["static_left"])}
    )
    assert adapter._camera_contract.required_camera_ids == ("static_left",)


def test_fold_bars_hide_a_side_panel_from_the_browser_only():
    from dual_flexiv_control.dashboard import fold

    # The panel is hidden by a class on <html>, remembered per browser.
    for side in fold.SIDES:
        assert f"html.dfc-hide-{side} .dfc-fold-{side}" in fold.HEAD
    assert "localStorage" in fold.HEAD and "window.dfcFold" in fold.HEAD
    with pytest.raises(ValueError, match="side must be"):
        fold.side_rail("top", None, "the plots")
