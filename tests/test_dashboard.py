"""Dashboard logic: task discovery and per-phase blueprint construction.

These are pure, hardware-free checks. Anything that binds ports or starts the
Rerun servers is out of scope here (covered by the manual smoke run).
"""

from __future__ import annotations

import importlib.util

import pytest

from dual_flexiv_control.dashboard.tasks import TaskInfo
from dual_flexiv_control.dashboard.tasks import discover_policies
from dual_flexiv_control.dashboard.tasks import discover_rigs
from dual_flexiv_control.dashboard.tasks import discover_tasks
from dual_flexiv_control.dashboard.tasks import save_start_qpos

_HAVE_RERUN = importlib.util.find_spec("rerun") is not None
_needs_rerun = pytest.mark.skipif(not _HAVE_RERUN, reason="rerun-sdk not installed")


@_needs_rerun
def test_replay_replaces_server_store_for_each_episode(monkeypatch):
    from types import SimpleNamespace

    import rerun as rr

    from dual_flexiv_control.dashboard import replay

    events = []
    web_calls = []

    class FakeRecording:
        def __init__(self, app_id, recording_id):
            self.recording_id = recording_id
            events.append(("create", recording_id))

        def serve_grpc(self, **kwargs):
            events.append(("serve", self.recording_id, kwargs))
            return "rerun+http://127.0.0.1:19880/proxy"

        def disconnect(self):
            events.append(("disconnect", self.recording_id))

        def flush(self):
            events.append(("flush", self.recording_id))

    replay.reset()
    monkeypatch.setattr(rr, "RecordingStream", FakeRecording)
    monkeypatch.setattr(
        rr,
        "serve_web_viewer",
        lambda **kwargs: web_calls.append(kwargs),
    )
    monkeypatch.setattr(replay, "serve_grpc_checked", lambda serve, port, what: serve())
    monkeypatch.setattr(replay, "_port_listening", lambda _port: False)
    monkeypatch.setattr(replay, "_await_port", lambda *args, **kwargs: True)
    monkeypatch.setattr(replay, "_WEB_VIEWER_PORT", None)
    monkeypatch.setattr(replay, "read_episode", lambda ds, index: ([{"index": index}], []))
    monkeypatch.setattr(
        replay,
        "_log_frames",
        lambda rec, frames, cams: events.append(("log", rec.recording_id, frames[0]["index"])),
    )

    try:
        replay.start_replay_viewer(web_port=19090, grpc_port=19880)
        replay.log_episode(SimpleNamespace(repo_id="dfc/test"), 1)
        replay.log_episode(SimpleNamespace(repo_id="dfc/test"), 2)
    finally:
        replay.reset()

    served_ids = [event[1] for event in events if event[0] == "serve"]
    assert served_ids[0] == "replay-host"
    assert served_ids[1].startswith("ep-dfc/test-1-")
    assert served_ids[2].startswith("ep-dfc/test-2-")
    assert ("disconnect", "replay-host") in events
    assert ("disconnect", served_ids[1]) in events
    assert web_calls == [{
        "web_port": 19090,
        "open_browser": False,
        "connect_to": "rerun+http://127.0.0.1:19880/proxy",
    }]
    for event in (e for e in events if e[0] == "serve"):
        assert event[2]["server_memory_limit"] == replay.DEFAULT_REPLAY_MEMORY_LIMIT
        # Rerun 0.33.1 can deadlock in RecordingStream.serve_grpc when it has to
        # install a default blueprint. The replay sends its active blueprint
        # through _log_frames only after the gRPC server is running instead.
        assert "default_blueprint" not in event[2]


@_needs_rerun
def test_replay_kills_existing_web_port_owner_before_binding(monkeypatch):
    from types import SimpleNamespace

    import rerun as rr

    from dual_flexiv_control.dashboard import replay

    calls = []

    class FakeRecording:
        def __init__(self, *_args, **_kwargs):
            pass

        def serve_grpc(self, **_kwargs):
            return "rerun+http://127.0.0.1:19880/proxy"

        def disconnect(self):
            pass

    replay.reset()
    monkeypatch.setattr(rr, "RecordingStream", FakeRecording)
    monkeypatch.setattr(rr, "serve_web_viewer", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(replay, "serve_grpc_checked", lambda serve, port, what: serve())
    monkeypatch.setattr(replay, "_port_listening", lambda port: port == 19093)
    monkeypatch.setattr(
        replay,
        "_await_port",
        lambda port, *, listening: calls.append((port, listening)) or True,
    )
    monkeypatch.setattr(
        replay.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs))
        or SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(replay, "_WEB_VIEWER_PORT", None)

    try:
        replay.start_replay_viewer(web_port=19093, grpc_port=19880)
    finally:
        replay.reset()

    assert calls[0] == (["fuser", "-k", "19093/tcp"], {
        "stdout": replay.subprocess.DEVNULL,
        "stderr": replay.subprocess.DEVNULL,
        "check": False,
    })
    assert calls[1] == (19093, False)
    assert calls[2] == {
        "web_port": 19093,
        "open_browser": False,
        "connect_to": "rerun+http://127.0.0.1:19880/proxy",
    }
    assert calls[3] == (19093, True)


@_needs_rerun
def test_replay_restarts_rerun_runtime_when_grpc_listener_survives_disconnect(
    monkeypatch,
):
    from types import SimpleNamespace

    import rerun as rr

    from dual_flexiv_control.dashboard import replay

    events = []
    grpc_busy = False

    class FakeRecording:
        def __init__(self, _app_id, recording_id):
            self.recording_id = recording_id
            events.append(("create", recording_id))

        def serve_grpc(self, **_kwargs):
            nonlocal grpc_busy
            grpc_busy = True
            events.append(("serve", self.recording_id))
            return "rerun+http://127.0.0.1:19880/proxy"

        def disconnect(self):
            # Model the bug: the Python handle disconnects, but the native
            # listener owned by this dashboard remains bound.
            events.append(("disconnect", self.recording_id))

        def flush(self):
            events.append(("flush", self.recording_id))

    def shutdown_rerun():
        nonlocal grpc_busy
        events.append(("shutdown", "rerun"))
        grpc_busy = False

    replay.reset()
    monkeypatch.setattr(rr, "RecordingStream", FakeRecording)
    monkeypatch.setattr(rr, "serve_web_viewer", lambda **_kwargs: None)
    monkeypatch.setattr(rr, "rerun_shutdown", shutdown_rerun)
    monkeypatch.setattr(
        replay,
        "serve_grpc_checked",
        lambda serve, _port, what: serve(),
    )
    monkeypatch.setattr(
        replay,
        "_port_listening",
        lambda port: grpc_busy if port == 19880 else False,
    )
    monkeypatch.setattr(replay, "_await_port", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(replay, "_WEB_VIEWER_PORT", None)
    monkeypatch.setattr(replay, "read_episode", lambda _ds, _index: ([{}], []))
    monkeypatch.setattr(
        replay,
        "_log_frames",
        lambda rec, _frames, _cams: events.append(("log", rec.recording_id)),
    )

    try:
        replay.start_replay_viewer(web_port=19093, grpc_port=19880)
        replay.log_episode(SimpleNamespace(repo_id="dfc/test"), 1)
    finally:
        replay.reset()

    episode_id = next(
        event[1]
        for event in events
        if event[0] == "create" and event[1].startswith("ep-dfc/test-1-")
    )
    assert events[:6] == [
        ("create", "replay-host"),
        ("serve", "replay-host"),
        ("disconnect", "replay-host"),
        ("shutdown", "rerun"),
        ("create", episode_id),
        ("serve", episode_id),
    ]
    assert ("log", episode_id) in events
    assert ("flush", episode_id) in events


def test_dashboard_separates_control_modes_from_content_views():
    from dual_flexiv_control.dashboard import logic

    assert logic.CONTROL_MODES == ("Run", "Calibrate")
    assert logic.CONTENT_VIEWS == (
        "Viewer",
        "Cameras",
        "Storage",
        "Policy Learning",
        "Skills",
        "Logs",
    )
    assert not set(logic.CONTROL_MODES) & set(logic.CONTENT_VIEWS)


def test_arm_control_toggle_button_css_uses_the_viewer_arm_colors():
    from dual_flexiv_control.dashboard import logic
    from dual_flexiv_control.viser.scene import ARM_COLOR
    from dual_flexiv_control.visualization.theme import ARM_COLOR_HEX
    from dual_flexiv_control.visualization.theme import ARM_COLORS

    assert ARM_COLOR == ARM_COLORS
    assert ARM_COLOR_HEX["left"] in logic.PAGE_CSS
    assert ARM_COLOR_HEX["right"] in logic.PAGE_CSS
    assert ".st-key-next_run_control_card_left" in logic.PAGE_CSS
    assert ".st-key-next_run_control_card_right" in logic.PAGE_CSS
    assert ".st-key-next_run_control_button_left_enabled button" in logic.PAGE_CSS
    assert ".st-key-next_run_control_button_right_disabled button" in logic.PAGE_CSS
    assert "min-height: 4.6rem" in logic.PAGE_CSS
    assert "min-height: 2.8rem" in logic.PAGE_CSS
    assert "var(--dfc-arm-control-color) 32%" in logic.PAGE_CSS
    assert "var(--dfc-arm-control-color) 24%" in logic.PAGE_CSS
    assert "font-size: 1.2rem" in logic.PAGE_CSS


def test_control_workspace_spaces_follower_leader_and_task_sections():
    from dual_flexiv_control.dashboard import logic

    rule = logic.PAGE_CSS.split(".st-key-control_workspace {", 1)[1].split(
        "}", 1
    )[0]
    assert "margin-bottom: 2.4rem" in rule
    arm_rule = logic.PAGE_CSS.split(
        ".st-key-next_run_control_section {", 1
    )[1].split("}", 1)[0]
    assert "margin-bottom: 0.75rem" in arm_rule
    leader_rule = logic.PAGE_CSS.split(
        ".st-key-factr_leader_control_section {", 1
    )[1].split("}", 1)[0]
    assert "margin-top: 0" in leader_rule
    assert "margin-bottom: 2.4rem" in leader_rule


def test_launch_buttons_are_green_stop_is_red_and_leader_cards_use_arm_colors():
    from dual_flexiv_control.dashboard import logic

    css = logic.PAGE_CSS
    collection = css.split(".st-key-collection_launch button {", 1)[1].split("}", 1)[0]
    assert "background-color: #16a34a" in collection
    reset_collect = css.split(
        ".st-key-reset_collect button:not(:disabled) {", 1
    )[1].split("}", 1)[0]
    assert "background-color: #d97706" in reset_collect
    stop = css.split(
        ".st-key-collection_stop button:not(:disabled),", 1
    )[1].split("}", 1)[0]
    assert "background-color: #dc2626" in stop
    assert ".st-key-run_stop button:not(:disabled)" in css
    assert "background-color: #b91c1c" in css
    assert ".st-key-factr_leader_control_card_left" in css
    assert ".st-key-factr_leader_control_card_right" in css
    assert "var(--dfc-arm-control-color) 60%" in css


def test_factr_control_colors_are_semitransparent():
    from dual_flexiv_control.dashboard.logic import factr_toggle_button_css as _factr_toggle_button_css

    enabled = _factr_toggle_button_css("torque", solid=True, color="#50a0ff")
    disabled = _factr_toggle_button_css("torque", solid=False, color="#ff8c50")

    assert "#50a0ff 35%, transparent" in enabled
    assert "#50a0ff 65%, transparent" in enabled
    assert "#ff8c50 65%, transparent" in disabled
    assert "#ff8c50 18%, transparent" in disabled


def test_platform_restart_hands_desktop_script_to_user_service_manager(
    tmp_path, monkeypatch,
):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import logic

    script = tmp_path / "launch-dfc-platform.sh"
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    script.chmod(0o755)
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(logic, "PLATFORM_RESTART_SCRIPT", script)
    monkeypatch.setattr(logic.subprocess, "run", run)
    monkeypatch.setattr(logic._arms, "active_rig", lambda: "right_wrist")

    logic.restart_platform_from_desktop()

    command, kwargs = calls[0]
    assert command[:3] == ["/usr/bin/systemd-run", "--user", "--collect"]
    assert command[-1] == str(script)
    assert command[-3].startswith("--unit=dfc-platform-restart-")
    assert command[-2] == "--setenv=DFC_DASHBOARD_RIG=right_wrist"
    assert kwargs == {
        "check": False,
        "capture_output": True,
        "text": True,
        "timeout": 5,
    }


def test_section_restarts_are_scoped_to_their_hardware_group(monkeypatch):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import logic

    class Registry:
        def __init__(self):
            self.commands = []

        def session_view(self):
            return SimpleNamespace(run_active=False, factr_servers={"state": "running"})

        def reconnect_arm(self, side):
            self.commands.append(("arm", side))
            return True

        def respawn_camera(self, name):
            self.commands.append(("camera", name))
            return True

        def restart_factr_servers(self):
            self.commands.append(("factr",))
            return True

    registry = Registry()
    monkeypatch.setattr(
        logic,
        "discover_arms",
        lambda: [SimpleNamespace(side="left"), SimpleNamespace(side="right")],
    )
    monkeypatch.setattr(
        logic,
        "discover_camera_views",
        lambda: [
            SimpleNamespace(camera="static"),
            SimpleNamespace(camera="static"),
            SimpleNamespace(camera="wrist"),
        ],
    )

    assert logic.restart_service_group(registry, "followers")[0] is True
    assert registry.commands == [("arm", "left"), ("arm", "right")]

    registry.commands.clear()
    assert logic.restart_service_group(registry, "cameras")[0] is True
    assert registry.commands == [("camera", "zed:static"), ("camera", "zed:wrist")]

    registry.commands.clear()
    assert logic.restart_service_group(registry, "leaders")[0] is True
    assert registry.commands == [("factr",)]


def test_storage_groups_recorded_skill_replays_under_their_task(tmp_path):
    from dual_flexiv_control.dashboard import logic
    from dual_flexiv_control.dashboard.storage import DatasetInfo

    task = TaskInfo(
        name="pick",
        language_instruction="Pick the cube.",
        num_episodes=10,
        num_timesteps=100,
        path=tmp_path / "pick.yaml",
        collection_repo_id="dfc/pick",
        eval_repo_id="dfc/pick_eval",
    )
    replay = DatasetInfo(
        repo_id="dfc/pick_skill_pick-ep0",
        path=str(tmp_path / "datasets" / "dfc" / "pick_skill_pick-ep0"),
        num_episodes=1,
        num_frames=12,
        fps=15.0,
        video_keys=(),
        size_bytes=100,
        kind="skill",
        metadata={
            "dataset": {
                "task": {
                    "instruction": "Pick the cube.",
                    "collection_repo_id": "dfc/pick",
                }
            }
        },
    )
    groups = logic.storage_task_groups([task], [replay])

    assert len(groups) == 1
    assert groups[0].key == "task:pick"
    assert groups[0].skill_recordings == (replay,)


def test_storage_keeps_moved_task_identity_despite_matching_instruction(tmp_path):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import logic

    instruction = "Unplug the charger and plug it into the middle outlet."
    task = TaskInfo(
        name="replug",
        language_instruction=instruction,
        num_episodes=50,
        num_timesteps=2_000,
        path=tmp_path / "replug.yaml",
        collection_repo_id="dfc/replug",
        eval_repo_id="dfc/replug_eval",
    )

    def recording(repo_id, kind, task_name, collection_repo_id):
        return SimpleNamespace(
            repo_id=repo_id,
            kind=kind,
            metadata={
                "dataset": {
                    "task": {
                        "name": task_name,
                        "instruction": instruction,
                        "collection_repo_id": collection_repo_id,
                    }
                }
            },
        )

    original = recording("dfc/replug", "collection", "replug", "dfc/replug")
    moved_demo = recording(
        "dfc/replug_archive",
        "collection",
        "replug_archive",
        "dfc/replug_archive",
    )
    moved_eval = recording(
        "dfc/replug_archive_eval",
        "eval",
        "replug_archive",
        "dfc/replug_archive",
    )
    moved_skill = recording(
        "dfc/replug_archive_skill_moved",
        "skill",
        "replug_archive",
        "dfc/replug_archive",
    )

    groups = {
        group.key: group
        for group in logic.storage_task_groups(
            [task],
            [original, moved_demo, moved_eval, moved_skill],
        )
    }

    assert set(groups) == {"task:replug", "repo:dfc/replug_archive"}
    assert groups["task:replug"].demonstrations == (original,)
    moved = groups["repo:dfc/replug_archive"]
    assert moved.label == "replug_archive"
    assert moved.demonstrations == (moved_demo,)
    assert moved.evaluations == (moved_eval,)
    assert moved.skill_recordings == (moved_skill,)


def test_taught_skill_definitions_do_not_create_storage_groups(tmp_path):
    from dual_flexiv_control.dashboard import logic

    task = TaskInfo(
        name="pick",
        language_instruction="Pick the cube.",
        num_episodes=10,
        num_timesteps=100,
        path=tmp_path / "pick.yaml",
        collection_repo_id="dfc/pick",
        eval_repo_id="dfc/pick_eval",
    )

    assert logic.storage_task_groups([task], []) == []


def test_reset_and_collect_command_carries_one_success_gated_followup():
    from dual_flexiv_control.dashboard.session import SessionManager

    payloads = []
    manager = SessionManager.__new__(SessionManager)
    manager.send = lambda payload: payloads.append(payload) or True

    assert manager.reset_and_collect(
        "replug",
        "replug-reset",
        control_enabled={"left": True, "right": False},
    ) is True
    assert payloads == [{
        "cmd": "start",
        "phase": "skill",
        "task": "replug",
        "skill": "replug-reset",
        "control_enabled": {"left": True, "right": False},
        "on_success": {
            "cmd": "start",
            "phase": "collection",
            "task": "replug",
            "control_enabled": {"left": True, "right": False},
        },
    }]


def test_save_start_qpos_updates_only_its_yaml_block(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text(
        "defaults:\n"
        "  - base_task\n"
        "# task comment must survive\n"
        "language_instruction: test\n"
        "collection:\n"
        "  repo_id: dfc/test\n"
        "  start_qpos:\n"
        "    left: [0.0, 0.0]\n"
        "    right: [1.0, 1.0]\n"
        "  # next-field comment must survive\n"
        "  num_episodes: 2\n"
        "eval:\n"
        "  num_timesteps: 3\n"
    )

    assert save_start_qpos(path, {"left": [0.123456789012, -0.5]}) == path

    text = path.read_text()
    assert "# task comment must survive" in text
    assert "# next-field comment must survive" in text
    assert "left: [0.123456789, -0.5]" in text
    assert "right: [1.0, 1.0]" in text
    assert "num_timesteps: 3" in text


def test_record_task_home_pose_reads_raw_follower_q_and_saves(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from dual_flexiv_control.dashboard import logic

    task_path = tmp_path / "pick.yaml"
    task_path.write_text(
        "language_instruction: pick\n"
        "collection:\n"
        "  repo_id: dfc/pick\n"
        "  num_episodes: 1\n"
    )
    task = TaskInfo("pick", "pick", 1, 10, task_path)
    monkeypatch.setattr(
        logic,
        "discover_arms",
        lambda: [SimpleNamespace(side="left", name="Left", dof=3)],
    )
    monkeypatch.setattr(
        logic,
        "read_live_joint_positions",
        lambda side: np.array([0.1, -0.2, 0.3]) if side == "left" else None,
    )
    monkeypatch.setattr(
        logic,
        "read_live_stream",
        lambda name: (
            np.array([0.5, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0])
            if name == "left/eef" else None
        ),
    )

    poses = logic.record_task_home_pose(task, ("left",))

    assert poses == {"left": [0.1, -0.2, 0.3]}
    saved = task_path.read_text()
    assert "left: [0.1, -0.2, 0.3]" in saved
    assert "start_eef_pose:" in saved
    assert "left: [0.5, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0]" in saved


def test_task_reset_skill_only_resolves_an_available_named_skill(tmp_path):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import logic

    task = TaskInfo(
        "replug", "replug", 1, 10, tmp_path / "replug.yaml",
        reset_skill="replug-reset",
    )
    available = SimpleNamespace(name="replug-reset")

    assert logic.reset_skill_for_task(task, [available]) is available
    assert logic.reset_skill_for_task(task, [SimpleNamespace(name="other")]) is None
    assert logic.reset_skill_for_task(
        TaskInfo("pick", "pick", 1, 10, tmp_path / "pick.yaml"), [available]
    ) is None


def test_discover_tasks_finds_shipped_tasks():
    tasks = {t.name: t for t in discover_tasks()}
    assert {"default", "handover"} <= set(tasks)
    assert all(isinstance(t, TaskInfo) for t in tasks.values())


def test_discover_tasks_reads_phase_fields():
    handover = next(t for t in discover_tasks() if t.name == "handover")
    assert handover.language_instruction.startswith("Pick up")
    assert handover.num_episodes == 100
    assert handover.num_timesteps == 600
    assert handover.collection_repo_id == "dfc/handover_bimanual_v2"
    assert handover.eval_repo_id == "dfc/handover_bimanual_v2_eval"


def test_discover_tasks_reads_task_level_reset_skill(tmp_path):
    (tmp_path / "replug.yaml").write_text(
        "language_instruction: Resettable task\n"
        "reset_skill: replug-reset\n"
        "collection:\n"
        "  repo_id: dfc/replug\n"
        "  num_episodes: 1\n"
        "eval:\n"
        "  num_timesteps: 10\n"
    )

    [task] = discover_tasks(tmp_path)
    assert task.reset_skill == "replug-reset"


def test_discover_tasks_every_entry_has_an_instruction():
    # The dropdown filters to real tasks: each must carry a language_instruction.
    assert all(t.language_instruction for t in discover_tasks())


def test_discover_policies_finds_shipped_types():
    # The eval launcher's policy-type dropdown: real entries only, no schema base.
    policies = discover_policies()
    assert {"acme", "cosmos", "openpi", "openpi_rtc", "pi05_aloha"} <= set(
        policies
    )
    assert "base_policy" not in policies


def test_discover_rigs_finds_shipped_rigs_with_descriptions():
    rigs = {r.name: r for r in discover_rigs()}
    assert {"bimanual", "bench", "left_only", "right_only"} <= set(rigs)
    # Each rig file leads with a one-line hardware summary (after @package).
    assert all(r.description for r in rigs.values())
    assert "@package" not in rigs["bench"].description
    assert "dummy" in rigs["bench"].description.lower()


def test_policy_server_info_reports_protocol_and_checkpoint(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import policy_servers

    (tmp_path / "custom.yaml").write_text(
        "adapter: acme\ntransport: http\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        policy_servers,
        "_probe_http",
        lambda endpoint, timeout: {
            "server": {"name": "ACME"},
            "conventions": {"checkpoint_dir": "/models/moose/checkpoint_12000"},
        },
    )

    info = policy_servers.inspect_policy_server(
        "custom", "gpu-box", 53805, policy_dir=tmp_path,
    )

    assert info.reachable
    assert info.adapter == "acme"
    assert info.transport == "http"
    assert info.endpoint == "http://gpu-box:53805"
    assert info.checkpoint == "/models/moose/checkpoint_12000"
    help_text = policy_servers.policy_server_help(info)
    assert "Policy server details" in help_text
    assert "checkpoint_12000" in help_text
    assert '"conventions"' in help_text


def test_policy_server_info_keeps_failed_probe_informational(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import policy_servers

    (tmp_path / "openpiish.yaml").write_text(
        "adapter: openpi\n",
        encoding="utf-8",
    )

    def fail(*_args):
        raise TimeoutError("metadata handshake timed out")

    monkeypatch.setattr(policy_servers, "_probe_websocket", fail)
    info = policy_servers.inspect_policy_server(
        "openpiish", "gpu-box", 8000, policy_dir=tmp_path,
    )

    assert not info.reachable
    assert info.transport == "websocket"
    assert "timed out" in policy_servers.policy_server_help(info)


def test_policy_server_info_flags_standard_openpi_as_rtc_incompatible(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import policy_servers

    (tmp_path / "openpi_rtc.yaml").write_text(
        "adapter: openpi\ntransport: websocket\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        policy_servers,
        "_probe_websocket",
        lambda *_args: {"policy_contract": {"control_kind": "qpos"}},
    )

    info = policy_servers.inspect_policy_server(
        "openpi_rtc", "localhost", 8000, policy_dir=tmp_path,
    )

    assert info.reachable
    assert not info.compatible
    help_text = policy_servers.policy_server_help(info)
    assert "incompatible" in help_text
    assert "Server version 'OpenPI RTC'" in help_text


def test_policy_server_info_probes_cosmos_over_http(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import policy_servers

    (tmp_path / "cosmos.yaml").write_text(
        "adapter: cosmos\ntransport: cosmos_http\n",
        encoding="utf-8",
    )
    probes = []
    monkeypatch.setattr(
        policy_servers,
        "_probe_http",
        lambda endpoint, timeout: probes.append((endpoint, timeout))
        or {"server": {"checkpoint_path": "/models/cosmos/iter_000015000"}},
    )

    info = policy_servers.inspect_policy_server(
        "cosmos", "borabora", 8777, policy_dir=tmp_path,
    )

    assert info.reachable
    assert info.endpoint == "http://borabora:8777"
    assert info.adapter == "cosmos"
    assert info.transport == "cosmos_http"
    assert probes == [("http://borabora:8777", 1.5)]


def test_eval_launchability_does_not_depend_on_factr_leaders():
    """Eval is policy-driven: unavailable FACTR leaders only gate Collection."""
    from dataclasses import replace

    from dual_flexiv_control.dashboard import logic
    from dual_flexiv_control.dashboard.session import SessionView

    ready = SessionView(
        state="viewing",
        factr_servers={
            "state": "running",
            "down": ["teleop:left", "teleop:right"],
        },
    )
    assert logic.eval_launchable(ready)

    # Eval still needs live policy observations. Connected followers with an
    # E-stop/fault are handled daemon-side as a dry run, but a down arm has no
    # state stream from which to construct an observation.
    assert not logic.eval_launchable(replace(ready, cameras_down=("zed:static",)))
    assert not logic.eval_launchable(replace(ready, arms_down=("left",)))
    assert not logic.eval_launchable(replace(ready, state="collection"))


def _view_origins(blueprint) -> list[str]:
    """All view origins in a blueprint (containers have ``contents``, views ``origin``)."""
    origins: list[str] = []

    def walk(node) -> None:
        if hasattr(node, "origin"):
            origins.append(str(node.origin))
        for child in getattr(node, "contents", None) or []:
            walk(child)

    walk(blueprint.root_container)
    return origins


def test_read_live_policy_comm_returns_buffered_events(tmp_path):
    # The mirror's comm reader: all buffered [kind, seq, elapsed_s] events (with
    # ring timestamps), None when no eval run publishes the stream.
    import numpy as np

    from dual_flexiv_control.dashboard.arms import POLICY_COMM_STREAM
    from dual_flexiv_control.dashboard.arms import read_live_policy_comm
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    assert read_live_policy_comm(runtime_dir=str(tmp_path)) is None

    registry = StreamRegistry(str(tmp_path), "runX")
    writer = StreamWriter.create(
        StreamSpec(name=POLICY_COMM_STREAM, dim=3, capacity=512,
                   dtype="float64", rate_hz=15.0),
        "runX",
        registry,
    )
    try:
        writer.write(np.array([0.0, 1.0, 0.0]))   # sent
        writer.write(np.array([1.0, 1.0, 0.25]))  # received, 250 ms round trip
        samples = read_live_policy_comm(runtime_dir=str(tmp_path))
        assert samples is not None and samples.n == 2
        np.testing.assert_allclose(samples.data[0], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(samples.data[1], [1.0, 1.0, 0.25])
        assert samples.t_ns[1] >= samples.t_ns[0] > 0
        assert list(samples.seq) == [0, 1]
    finally:
        writer.close()
        writer.unlink()


def test_open_in_vscode_reports_missing_file(tmp_path):
    # Returns before shelling out to `code`, so it never touches a real editor.
    from dual_flexiv_control.dashboard.editor import OpenResult
    from dual_flexiv_control.dashboard.editor import open_in_vscode

    result = open_in_vscode(tmp_path / "does-not-exist.yaml")
    assert isinstance(result, OpenResult)
    assert not result.ok
    assert "not found" in result.message.lower()


def test_editor_discovery_helpers_return_str_or_none():
    from dual_flexiv_control.dashboard import editor

    code = editor._find_code_cli()
    assert code is None or isinstance(code, str)
    socket = editor._ipc_socket()
    assert socket is None or isinstance(socket, str)


def test_discover_camera_views_from_config():
    from dual_flexiv_control.dashboard import cameras as cam_mod
    from dual_flexiv_control.dashboard.arms import set_active_rig
    from dual_flexiv_control.dashboard.cameras import CameraView
    from dual_flexiv_control.dashboard.cameras import discover_camera_views

    set_active_rig("bimanual")  # full camera set
    cam_mod.reset()
    try:
        views = discover_camera_views()
        keys = {v.key for v in views}
        assert {
            "cam/wrist_left/color",
            "cam/wrist_right/color",
            # Both wrists' imagers feed the stereo model; no RealSense depth.
            "cam/wrist_left/ir_left",
            "cam/wrist_left/ir_right",
            "cam/wrist_right/ir_left",
            "cam/wrist_right/ir_right",
            "cam/static/left",
            "cam/static/right",
        } <= keys
        assert all(isinstance(v, CameraView) for v in views)
    finally:
        set_active_rig(None)
        cam_mod.reset()


def test_discover_arms_uses_config_names():
    from dual_flexiv_control.dashboard.arms import ArmInfo
    from dual_flexiv_control.dashboard.arms import discover_arms
    from dual_flexiv_control.dashboard.arms import set_active_rig

    set_active_rig("bimanual")  # two-arm rig
    try:
        by_side = {a.side: a for a in discover_arms()}
        assert {"left", "right"} <= set(by_side)
        assert all(isinstance(a, ArmInfo) for a in by_side.values())
        assert by_side["left"].name == "Lauer"
        assert by_side["right"].name == "Rogers"
    finally:
        set_active_rig(None)


def test_discover_arms_carries_serials_for_the_probe():
    # The eval dq probe hands these serials straight to flexivrdk.
    from dual_flexiv_control.dashboard.arms import discover_arms
    from dual_flexiv_control.dashboard.arms import set_active_rig

    set_active_rig("bimanual")  # two-arm rig
    try:
        by_side = {a.side: a for a in discover_arms()}
        assert by_side["left"].serial == "Rizon4s-062841"
        assert by_side["right"].serial == "Rizon4s-062837"
        assert all(a.dof == 7 for a in by_side.values())
    finally:
        set_active_rig(None)


def test_runtime_is_sim_returns_bool():
    from dual_flexiv_control.dashboard.arms import runtime_is_sim

    assert isinstance(runtime_is_sim(), bool)


def test_calibration_configured_leader_sides_from_rig():
    from dual_flexiv_control.dashboard import calibration
    from dual_flexiv_control.dashboard.arms import set_active_rig

    set_active_rig("left_only")  # ships just the left FACTR leader (:5000)
    try:
        assert calibration.configured_leader_sides() == ["left"]
    finally:
        set_active_rig(None)


def test_calibration_capture_joint_solves_one_index(monkeypatch):
    # Drive the real per-joint capture path against the synthetic (sim) FACTR source
    # so it needs no hardware; each capture solves exactly its one joint's offset.
    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import calibration

    _arms.set_active_rig("left_only")
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    calibration.reset()  # drop any cached client so the sim override takes effect
    try:
        offsets = calibration.initial_offsets("left")
        assert len(offsets) == 7  # gripper dropped
        for j in (0, 3, 6):
            cap = calibration.capture_joint("left", j, samples=1)
            assert cap.joint == j
            assert -180.0 <= cap.offset_deg <= 180.0
            # captured joint reads its straight angle; offset is that negated (+ wrap)
            assert cap.offset_deg == pytest.approx(_wrap180(-cap.captured_deg), abs=1e-6)
    finally:
        calibration.reset()
        _arms.set_active_rig(None)


def test_calibration_capture_joint_rejects_out_of_range(monkeypatch):
    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import calibration

    _arms.set_active_rig("left_only")
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    calibration.reset()
    try:
        with pytest.raises(RuntimeError):
            calibration.capture_joint("left", 7, samples=1)  # 7-DoF: valid indices 0..6
    finally:
        calibration.reset()
        _arms.set_active_rig(None)


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def test_calibration_reference_poses_make_every_sign_observable():
    # J1 must never pitch behind the robot. Straight-up (0) and the established
    # forward elbow bend (-90) are its only safe anchors. Every joint still needs
    # at least two distinct references, one nonzero, to make its sign observable.
    from dual_flexiv_control.dashboard.calibration import REFERENCE_POSES

    assert len(REFERENCE_POSES) >= 3
    for pose in REFERENCE_POSES:
        assert len(pose.q_deg) == 7
        assert all(v % 90 == 0 for v in pose.q_deg)
        assert pose.q_deg[1] in (0.0, -90.0)
    for j in range(7):
        values = [p.q_deg[j] for p in REFERENCE_POSES]
        assert len(set(values)) >= 2, f"J{j} never moves in the pose set"
        assert any(v != 0 for v in values), f"J{j} has no sign-observable target"


def test_calibration_solve_recovers_full_convention():
    # Synthesize leader readings from a known convention (l = wrap(s*r - off)) at
    # every reference pose; the solve must recover offsets AND sign flips exactly,
    # and the recovered convention must map each sample back onto its reference.
    import numpy as np

    from dual_flexiv_control.configs import JointConventionCfg
    from dual_flexiv_control.control.convention import convert_factr_to_rizon
    from dual_flexiv_control.dashboard.calibration import REFERENCE_POSES
    from dual_flexiv_control.dashboard.calibration import solve_from_samples

    true_off = [180.0, -90.0, -90.0, 90.0, 90.0, 180.0, -90.0]
    true_flips = {1, 3, 6}
    pairs = []
    for pose in REFERENCE_POSES:
        leader = [
            _wrap180((-r if j in true_flips else r) - true_off[j])
            for j, r in enumerate(pose.q_deg)
        ]
        pairs.append((leader, list(pose.q_deg)))

    fit = solve_from_samples(pairs, fallback_flips=())
    assert set(fit.sign_flip_joints) == true_flips
    assert fit.ambiguous_joints == []
    assert fit.n_samples == len(REFERENCE_POSES)
    for j in range(7):
        assert _wrap180(fit.offsets_deg[j] - true_off[j]) == pytest.approx(0.0, abs=1e-9)
        assert fit.residuals_deg[j] == pytest.approx(0.0, abs=1e-9)

    conv = JointConventionCfg(
        offsets_deg=list(fit.offsets_deg), sign_flip_joints=sorted(fit.sign_flip_joints)
    )
    for leader, ref in pairs:
        q = np.radians(np.asarray(leader + [0.0]))  # + trailing gripper value
        converted = np.degrees(convert_factr_to_rizon(q, conv))
        # Calibration identifies angles modulo 360 and live conversion selects the
        # canonical representative before it reaches the follower.
        assert [_wrap180(v - r) for v, r in zip(converted, ref)] == pytest.approx(
            [0.0] * len(ref), abs=1e-9
        )


def test_calibration_solve_home_only_degrades_to_straight_pose():
    # With only the all-zero pose captured, both signs fit every joint perfectly, so
    # the sign is ambiguous: the configured flips are kept and the offset is exactly
    # the straight-pose solve, wrap(-leader).
    from dual_flexiv_control.dashboard.calibration import solve_from_samples

    leader = [10.0, -170.0, 45.0, 0.0, 90.0, -30.0, 175.0]
    fit = solve_from_samples([(leader, [0.0] * 7)], fallback_flips=[2, 4])
    assert set(fit.sign_flip_joints) == {2, 4}
    assert fit.ambiguous_joints == list(range(7))
    for j in range(7):
        assert _wrap180(fit.offsets_deg[j] - _wrap180(-leader[j])) == pytest.approx(0.0, abs=1e-9)


def test_calibration_solve_residual_flags_inconsistent_joint():
    # A mis-struck pose shows up as a nonzero RMS residual on the affected joint
    # while the others stay clean (and their offsets stay exact).
    from dual_flexiv_control.dashboard.calibration import REFERENCE_POSES
    from dual_flexiv_control.dashboard.calibration import solve_from_samples

    pairs = []
    for k, pose in enumerate(REFERENCE_POSES):
        leader = [float(r) for r in pose.q_deg]  # identity convention: off=0, no flips
        if k == 1:
            leader[2] += 8.0  # joint 2 badly matched in one pose
        pairs.append((leader, list(pose.q_deg)))

    fit = solve_from_samples(pairs, fallback_flips=())
    assert fit.residuals_deg[2] > 2.0
    for j in (0, 1, 3, 4, 5, 6):
        assert fit.residuals_deg[j] == pytest.approx(0.0, abs=1e-9)
        assert fit.offsets_deg[j] == pytest.approx(0.0, abs=1e-9)



def test_calibration_solve_pose_samples_ignores_stale_entries():
    # The UI wrapper drops samples whose pose name vanished or whose length no longer
    # matches the follower DoF, instead of crashing the solve.
    from dual_flexiv_control.dashboard import calibration
    from dual_flexiv_control.dashboard.arms import set_active_rig

    set_active_rig("left_only")
    try:
        poses = calibration.reference_poses("left")
        assert all(len(p.q_deg) == 7 for p in poses)
        samples = {
            poses[0].name: [0.0] * 7,
            poses[1].name: [0.0, 0.0, 0.0],  # stale: wrong length
            "no-such-pose": [0.0] * 7,       # stale: renamed away
        }
        fit = calibration.solve_pose_samples("left", samples)
        assert fit.n_samples == 1
    finally:
        set_active_rig(None)


def test_calibration_format_yaml_and_overrides():
    # Calibration targets DFC's per-leader factr config.
    from dual_flexiv_control.dashboard.calibration import format_overrides
    from dual_flexiv_control.dashboard.calibration import format_yaml

    offsets = [180.0, -90.0, -90.0, 90.0, 90.0, 180.0, -90.0]
    y = format_yaml("right", offsets, [1, 2, 3])
    assert "leaders:" in y and "raw_to_dfc:" in y
    assert "offsets_deg: [180.00, -90.00" in y
    assert "sign_flip_joints: [1, 2, 3]" in y
    assert "factr.leaders.right.raw_to_dfc.offsets_deg" in format_overrides(
        "right", offsets, [1, 2, 3]
    )


def test_factr_path_follows_active_rig_group():
    from dual_flexiv_control.dashboard import calibration

    assert calibration.factr_path("left_only").name == "left.yaml"
    assert calibration.factr_path("right_only").name == "right.yaml"
    assert calibration.factr_path("bimanual").name == "bimanual.yaml"


def test_apply_to_rig_merges_existing_gripper(tmp_path, monkeypatch):
    # An existing convention with gripper endpoints must survive a sync; offsets/flips
    # are (re)written. Idempotent: applying twice leaves a single valid convention.
    import yaml

    from dual_flexiv_control.dashboard import calibration

    factr_file = tmp_path / "factr.yaml"
    factr_file.write_text(
        "leaders:\n"
        "  left:\n"
        "    raw_to_dfc: { gripper_open: 0.1, gripper_closed: 1.2 }\n"
        "    home_q_rad: [1, 2, 3]\n"
        "    dfc_to_factr: { signs: [1, 1, 1], offset_rad: [0, 0, 0] }\n"
    )
    monkeypatch.setattr(calibration, "factr_path", lambda *_a, **_k: factr_file)

    offsets = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    calibration.apply_to_rig("left", offsets, [3, 1])
    calibration.apply_to_rig("left", offsets, [3, 1])  # idempotent
    data = yaml.safe_load(factr_file.read_text())
    conv = data["leaders"]["left"]["raw_to_dfc"]
    assert conv["offsets_deg"] == [round(o, 2) for o in offsets]
    assert conv["sign_flip_joints"] == [1, 3]           # sorted+deduped
    assert conv["gripper_open"] == 0.1 and conv["gripper_closed"] == 1.2  # preserved
    assert "home_q_rad" not in data["leaders"]["left"]
    assert "offset_rad" not in data["leaders"]["left"]["dfc_to_factr"]

def test_apply_to_rig_rejects_missing_side(tmp_path, monkeypatch):
    from dual_flexiv_control.dashboard import calibration

    factr_file = tmp_path / "r.yaml"
    factr_file.write_text("leaders:\n  left:\n    raw_to_dfc: {}\n")
    monkeypatch.setattr(calibration, "factr_path", lambda *_a, **_k: factr_file)
    with pytest.raises(RuntimeError):
        calibration.apply_to_rig("right", [0.0] * 7, [])


def test_gripper_read_and_preview(monkeypatch):
    import numpy as np

    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import calibration

    _arms.set_active_rig("left_only")
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    calibration.reset()
    try:
        g = calibration.read_gripper("left", samples=1)
        assert np.isfinite(g)  # trailing element of the DoF+1 sim vector
        prev = calibration.gripper_preview(0.2, 1.2)
        labels = {lab: frac for lab, _raw, frac in prev}
        assert labels["open"] == pytest.approx(0.0)
        assert labels["mid"] == pytest.approx(0.5)
        assert labels["closed"] == pytest.approx(1.0)
        assert calibration.gripper_preview(0.5, 0.5) is None   # equal endpoints -> no map
        assert calibration.gripper_preview(None, 1.0) is None   # unset -> no map
    finally:
        calibration.reset()
        _arms.set_active_rig(None)


def test_format_and_apply_include_gripper(tmp_path, monkeypatch):
    import yaml

    from dual_flexiv_control.dashboard import calibration

    offs = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    y = calibration.format_yaml("left", offs, [1, 2], gripper_open=0.1, gripper_closed=1.25)
    assert "gripper_open: 0.1000" in y and "gripper_closed: 1.2500" in y
    ov = calibration.format_overrides("left", offs, [1, 2], gripper_open=0.1, gripper_closed=1.25)
    assert "raw_to_dfc.gripper_open=0.1000" in ov and "raw_to_dfc.gripper_closed=1.2500" in ov
    # omitted -> no gripper keys emitted
    assert "gripper" not in calibration.format_yaml("left", offs, [1, 2])

    factr_file = tmp_path / "r.yaml"
    factr_file.write_text("leaders:\n  left:\n    raw_to_dfc: {}\n")
    monkeypatch.setattr(calibration, "factr_path", lambda *_a, **_k: factr_file)
    calibration.apply_to_rig("left", offs, [1], gripper_open=0.3, gripper_closed=1.4)
    conv = yaml.safe_load(factr_file.read_text())["leaders"]["left"]["raw_to_dfc"]
    assert conv["gripper_open"] == 0.3 and conv["gripper_closed"] == 1.4


def test_follower_dof_and_initial_offsets_length(monkeypatch):
    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import calibration

    _arms.set_active_rig("left_only")
    try:
        assert calibration.follower_dof("left") == 7  # server dof 8 - drop_trailing 1
        assert len(calibration.initial_offsets("left")) == 7
        # A mis-sized config offsets list is normalized to the follower DoF, not echoed.
        monkeypatch.setattr(calibration, "current_convention",
                            lambda side: _FakeConv([1.0, 2.0, 3.0]))  # too short
        assert len(calibration.initial_offsets("left")) == 7
        assert calibration.initial_offsets("left")[:3] == [1.0, 2.0, 3.0]
        assert calibration.initial_offsets("left")[3:] == [0.0, 0.0, 0.0, 0.0]  # zero-padded
    finally:
        _arms.set_active_rig(None)


class _FakeConv:
    def __init__(self, offsets):
        self.offsets_deg = offsets
        self.sign_flip_joints = [1, 2, 3]
        self.drop_trailing = 1


def test_calibration_reset_closes_client(monkeypatch):
    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard import calibration

    _arms.set_active_rig("left_only")
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    calibration.reset()
    try:
        client = calibration._get_client()
        assert client is not None
        calibration.reset()
        assert calibration._CLIENT is None  # reset drops (and closes) the cached client
    finally:
        calibration.reset()
        _arms.set_active_rig(None)


def test_read_arm_status_placeholder_when_no_run(tmp_path):
    from dual_flexiv_control.dashboard.arms import ArmStatus
    from dual_flexiv_control.dashboard.arms import discover_arms
    from dual_flexiv_control.dashboard.arms import read_arm_status

    arm = discover_arms()[0]
    status = read_arm_status(arm, runtime_dir=str(tmp_path))
    assert isinstance(status, ArmStatus)
    assert status.source == "disconnected"
    assert status.mode == "unknown"
    assert status.operational_status == "disconnected"
    assert status.estop_pressed is None
    assert status.servo_enabled is None
    assert status.info is arm


def test_read_arm_status_live_iff_stream_fresh(tmp_path):
    # The arm row must show the ACTUAL robot state: a fresh status sample reads
    # live (with the RDK mode decoded), while the frozen last sample of a dead
    # producer reads disconnected — never a stale green "Mode: Idle".
    import time as _time

    import numpy as np

    from dual_flexiv_control.dashboard.arms import ArmInfo
    from dual_flexiv_control.dashboard.arms import read_arm_status
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    arm = ArmInfo(side="left", name="Lauer", serial="", dof=7)
    registry = StreamRegistry(str(tmp_path), "runX")
    writer = StreamWriter.create(
        StreamSpec(name="left/status", dim=5, capacity=64,
                   dtype="float64", rate_hz=10.0),
        "runX",
        registry,
    )
    # READY, E-stop clear, controlling, servo on, mode 4 = joint impedance.
    vec = np.array([1.0, 0.0, 1.0, 1.0, 4.0])
    try:
        # Stale sample (dead producer) -> disconnected, mode unknown.
        writer.write(vec, _time.monotonic_ns() - int(60e9))
        stale = read_arm_status(arm, runtime_dir=str(tmp_path))
        assert stale.source == "disconnected"
        assert stale.mode == "unknown"
        assert stale.estop_pressed is None

        # Fresh sample -> live, with the actual RDK mode decoded into the label.
        writer.write(vec, _time.monotonic_ns())
        fresh = read_arm_status(arm, runtime_dir=str(tmp_path))
        assert fresh.source == "live"
        assert fresh.control_active is True
        assert fresh.estop_pressed is False
        try:
            import flexivrdk  # noqa: F401

            assert fresh.mode.lower().replace(" ", "_") == "nrt_joint_impedance"
        except ImportError:
            assert fresh.mode == "mode 4"
    finally:
        writer.close()


def test_read_leader_status_reachable_iff_stream_fresh(tmp_path, monkeypatch):
    # The leader status probe reads the factr/<side> stream (the same samples
    # control consumes): fresh sample -> reachable (trailing gripper split off);
    # no stream (no producer running) -> disconnected; stale sample -> disconnected.
    import time as _time

    import numpy as np

    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard.arms import LeaderStatus
    from dual_flexiv_control.dashboard.arms import read_leader_status
    from dual_flexiv_control.interfaces.factr import factr_stream_name
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    _arms.reset()
    sides = _arms.configured_leader_sides()
    assert sides, "the default rig should configure at least one FACTR leader"
    side = sides[0]

    # No producer -> no stream -> disconnected (even in sim: the probe is a reader).
    status = read_leader_status(side)
    assert status.reachable is False

    registry = StreamRegistry(str(tmp_path), "runX")
    writer = StreamWriter.create(
        StreamSpec(name=factr_stream_name(side), dim=8, capacity=64,
                   dtype="float64", rate_hz=100.0),
        "runX",
        registry,
    )
    try:
        # Stale sample (older than factr.max_age_s) -> still disconnected.
        writer.write(np.linspace(0.1, 0.8, 8), _time.monotonic_ns() - int(60e9))
        assert read_leader_status(side).reachable is False

        # Fresh sample -> reachable, DoF+gripper split, sim flag carried through.
        writer.write(np.linspace(0.1, 0.8, 8), _time.monotonic_ns())
        status = read_leader_status(side)
        assert isinstance(status, LeaderStatus)
        assert status.reachable is True
        assert status.sim is True
        assert status.dof == 7
        assert status.gripper == pytest.approx(0.8)
        assert status.grav_comp_enabled is False
        assert status.grav_comp_gain == 0.0
        assert status.force_feedback_enabled is False
        assert status.force_feedback_gain == 0.0
    finally:
        writer.close()
        writer.unlink()
        _arms.reset()


def test_read_leader_status_disconnected_when_unconfigured(monkeypatch):
    # A side the rig does not serve reads as disconnected (no signal), never crashes.
    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.dashboard.arms import read_leader_status

    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: True)
    _arms.reset()
    status = read_leader_status("nonexistent-side")
    assert status.reachable is False
    assert status.gripper is None
    _arms.reset()


def test_read_leader_status_reports_actual_grav_comp(tmp_path, monkeypatch):
    import time as _time
    import numpy as np

    from dual_flexiv_control.dashboard import arms as _arms
    from dual_flexiv_control.interfaces.factr import factr_stream_name
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    monkeypatch.setenv("DFC_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(_arms, "runtime_is_sim", lambda: False)
    monkeypatch.setattr(
        _arms, "read_leader_grav_comp_status",
        lambda side: {
            "leader_torque_state": "enabled" if side == "left" else "disabled",
            "leader_torque_enabled": side == "left",
            "leader_torque_gain": 1.0 if side == "left" else 0.0,
            "leader_torque_gain_target": 1.0 if side == "left" else 0.0,
            "grav_comp_enabled": side == "left",
            "grav_comp_gain": 1.0,
            "grav_comp_gain_target": 1.0,
            "force_feedback_gain": 1.0 if side == "left" else 0.0,
            "force_feedback_gain_target": 1.0 if side == "left" else 0.0,
            "force_feedback_enabled": side == "left",
        },
    )
    _arms.reset()
    side = _arms.configured_leader_sides()[0]
    registry = StreamRegistry(str(tmp_path), "runY")
    writer = StreamWriter.create(
        StreamSpec(name=factr_stream_name(side), dim=8, capacity=64,
                   dtype="float64", rate_hz=100.0),
        "runY", registry,
    )
    try:
        writer.write(np.zeros(8), _time.monotonic_ns())
        status = _arms.read_leader_status(side)
        assert status.grav_comp_enabled is (side == "left")
        assert status.leader_torque_state == (
            "enabled" if side == "left" else "disabled"
        )
        assert status.leader_torque_enabled is (side == "left")
        assert status.leader_torque_gain == (1.0 if side == "left" else 0.0)
        assert status.grav_comp_gain == 1.0
        assert status.force_feedback_enabled is (side == "left")
        assert status.force_feedback_gain == (1.0 if side == "left" else 0.0)
    finally:
        writer.close()
        writer.unlink()
        _arms.reset()


def test_running_factr_service_does_not_mask_unreachable_leader_as_booting():
    """A started relay with no usable stream is disconnected, not forever booting."""
    from dual_flexiv_control.dashboard import logic
    from dual_flexiv_control.dashboard.arms import LeaderStatus

    status = LeaderStatus(
        "left", "Left", reachable=False, dof=0, gripper=None, sim=False,
    )

    row = logic.leader_row_markdown(status, {"state": "unreachable"}, "running")

    assert row == (
        f"{logic.status_dot('gray')} **Left** · "
        f"{logic.status_label('gray', 'Not accessible')}"
    )


@pytest.mark.parametrize(
    (
        "reachable", "poll_state", "service_state", "unit_state",
        "api_state", "color", "text",
    ),
    [
        (True, "configured", "running", "running", "running", "green", "Working"),
        (False, "configured", "running", "running", "running", "orange", "Booting"),
        (False, "configured", "running", "down", "running", "red", "Error"),
        (True, "configured", "running", "down", "running", "red", "Error"),
        (True, "configured", "running", "running", "down", "red", "Error"),
        (False, "configured", "off", "off", "off", "gray", "Not accessible"),
        (False, "missing", "running", "running", "running", "red", "Error"),
    ],
)
def test_leader_status_has_simple_text_and_process_failure_precedence(
    reachable, poll_state, service_state, unit_state,
    api_state, color, text,
):
    from dual_flexiv_control.dashboard import logic
    from dual_flexiv_control.dashboard.arms import LeaderStatus

    status = LeaderStatus(
        "left", "Left", reachable=reachable, dof=7, gripper=0.5, sim=False,
        leader_torque_state="disabled", leader_torque_gain=0.0,
        force_feedback_enabled=False, force_feedback_gain=0.0,
    )

    row = logic.leader_row_markdown(
        status, {"state": poll_state}, service_state, unit_state, api_state
    )

    assert row == (
        f"{logic.status_dot(color)} **Left** · "
        f"{logic.status_label(color, text)}"
    )
    assert not any(
        text in row
        for text in (
            "calibration", "force feedback", "grip", "gain", "joints", "torque"
        )
    )


def test_status_dots_are_flat_css_instead_of_platform_emoji():
    from dual_flexiv_control.dashboard import logic

    for color in ("green", "orange", "red", "gray"):
        dot = logic.status_dot(color)
        assert f"dfc-status-dot-{color}" in dot
        assert not any(emoji in dot for emoji in ("🟢", "🟠", "🔴", "⚫", "⚪"))
    assert "border-radius: 50%;" in logic.PAGE_CSS
    assert ".dfc-status-dot-green { background: #22c55e; }" in logic.PAGE_CSS


def test_grav_comp_display_uses_live_gain_not_process_health():
    from dual_flexiv_control.dashboard.arms import grav_comp_display

    assert "enabled" in grav_comp_display({
        "grav_comp_enabled": True,
        "grav_comp_gain": 1.0,
        "grav_comp_gain_target": 1.0,
    })[1]
    assert "enabling" in grav_comp_display({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.4,
        "grav_comp_gain_target": 1.0,
    })[1]
    assert "disabling" in grav_comp_display({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.4,
        "grav_comp_gain_target": 0.0,
    })[1]
    assert "torque off" in grav_comp_display({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.0,
        "grav_comp_gain_target": 0.0,
    })[1]
    assert "unknown" in grav_comp_display(None)[1]


def test_grav_comp_state_drives_g_hotkey():
    from dual_flexiv_control.dashboard.arms import grav_comp_state

    assert grav_comp_state({
        "grav_comp_enabled": True,
        "grav_comp_gain": 1.0,
        "grav_comp_gain_target": 1.0,
    }) == "enabled"
    assert grav_comp_state({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.4,
        "grav_comp_gain_target": 1.0,
    }) == "enabling"
    assert grav_comp_state({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.4,
        "grav_comp_gain_target": 0.0,
    }) == "disabling"
    assert grav_comp_state({
        "grav_comp_enabled": False,
        "grav_comp_gain": 0.0,
        "grav_comp_gain_target": 0.0,
    }) == "disabled"
    assert grav_comp_state(None) == "unknown"
    assert grav_comp_state({"grav_comp_gain": "bogus"}) == "unknown"

    # New servers report the hardware-backed master state directly; it takes
    # precedence over the legacy gravity-only fields.
    assert grav_comp_state({
        "leader_torque_state": "disabled",
        "leader_torque_enabled": False,
        "leader_torque_gain": 0.0,
        "grav_comp_enabled": True,
        "grav_comp_gain": 1.0,
        "grav_comp_gain_target": 1.0,
    }) == "disabled"


def test_factr_single_toggle_chooses_action_from_aggregate_state():
    from dual_flexiv_control.dashboard.logic import factr_toggle_action as _factr_toggle_action

    assert _factr_toggle_action(["disabled", "disabled"]) == "enable"
    assert _factr_toggle_action(["disabling", "disabled"]) == "enable"
    assert _factr_toggle_action(["enabled", "disabled"]) == "disable"
    assert _factr_toggle_action(["enabling", "unknown"]) == "disable"
    assert _factr_toggle_action(["unknown", "unknown"]) is None
    assert _factr_toggle_action([]) is None


def test_factr_torque_hover_lists_every_contributor_per_leader():
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard.logic import factr_torque_help as _factr_torque_help

    gains = SimpleNamespace(
        gravity_comp=SimpleNamespace(gain=0.75),
        static_friction_comp=SimpleNamespace(gain=[0.3] * 7),
        joint_limit_barrier=SimpleNamespace(kp=0.0, kd=0.0),
        null_space_regulation=SimpleNamespace(kp=0.1, kd=0.01),
        torque_feedback=SimpleNamespace(gain=0.5),
        gripper_spring=SimpleNamespace(stiffness_nm_per_rad=0.08),
    )
    config = SimpleNamespace(
        leaders={"left": SimpleNamespace(control_gains=gains)}
    )
    status = {
        "leader_torque_state": "enabled",
        "grav_comp_gain": 1.0,
        "grav_comp_gain_target": 1.0,
        "force_feedback_gain": 0.25,
        "force_feedback_gain_target": 1.0,
    }

    help_text = _factr_torque_help(["left"], [status], config)

    for torque in (
        "Leader torque output",
        "Joint-limit barrier",
        "Null-space regulation",
        "Gravity compensation",
        "Static-friction compensation",
        "Follower torque feedback",
        "Gripper torsional spring",
    ):
        assert torque in help_text
    assert "Joint-limit barrier — :gray[●] disabled" in help_text
    assert "Follower torque feedback — :orange[●] enabling" in help_text
    assert "Gripper torsional spring — :green[●] enabled" in help_text


def test_factr_torque_hover_does_not_call_unavailable_disabled():
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard.logic import factr_torque_help as _factr_torque_help

    config = SimpleNamespace(leaders={})
    help_text = _factr_torque_help(["right"], [None], config)

    assert help_text.count(":gray[●] unavailable") == 7
    assert ":gray[●] disabled" not in help_text


def test_force_feedback_display_handles_live_and_legacy_status():
    from dual_flexiv_control.dashboard.arms import force_feedback_display
    from dual_flexiv_control.dashboard.arms import force_feedback_state

    enabled = {
        "force_feedback_enabled": True,
        "force_feedback_gain": 1.0,
        "force_feedback_gain_target": 1.0,
    }
    disabled = {
        "force_feedback_enabled": False,
        "force_feedback_gain": 0.0,
        "force_feedback_gain_target": 0.0,
    }
    assert "enabled" in force_feedback_display(enabled)
    assert "disabled" in force_feedback_display(disabled)
    assert "unknown" in force_feedback_display(None)
    assert force_feedback_state(enabled) == "enabled"
    assert force_feedback_state({
        **disabled, "force_feedback_gain_target": 1.0,
    }) == "enabling"


def test_robot_urdf_chain_parses():
    # The 3D robot scene builds the arms from the vendor URDF: joint tree (FK) plus
    # the per-link visual meshes. Guard the serial chain + first/last bone offsets.
    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view.parse_chain()
    assert [l.name for l in chain] == [
        "base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "flange",
    ]
    assert chain[0].child_offset == (0.0, 0.0, 0.155)  # base -> link1 (URDF joint1 xyz)
    assert chain[-1].child_offset is None  # flange is the leaf (no bone)


def test_factr_urdf_path_comes_from_server_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import arms
    from dual_flexiv_control.dashboard import robot_view

    package = tmp_path / "src" / "factr_teleop" / "factr_teleop"
    (package / "configs").mkdir(parents=True)
    (package / "urdf").mkdir()
    selected = package / "urdf" / "actual-left.urdf"
    selected.write_text("<robot name='actual'/>")
    (package / "configs" / "factr_rizon_left.yaml").write_text(
        "arm_teleop:\n  leader_urdf: actual-left.urdf\n"
    )
    monkeypatch.setattr(
        arms,
        "discover_factr",
        lambda: SimpleNamespace(launch=SimpleNamespace(workdir=str(tmp_path))),
    )

    assert robot_view.factr_urdf_path("left") == selected.resolve()


def test_factr_urdf_path_prefers_active_dfc_rig_override(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dual_flexiv_control.dashboard import arms
    from dual_flexiv_control.dashboard import robot_view

    package = tmp_path / "src" / "factr_teleop" / "factr_teleop"
    (package / "configs").mkdir(parents=True)
    (package / "urdf").mkdir()
    selected = package / "urdf" / "partial-left.urdf"
    selected.write_text("<robot name='partial'/>")
    monkeypatch.setattr(
        arms,
        "discover_factr",
        lambda: SimpleNamespace(
            launch=SimpleNamespace(workdir=str(tmp_path)),
            leaders={
                "left": SimpleNamespace(leader_urdf="partial-left.urdf")
            },
        ),
    )

    assert robot_view.factr_urdf_path("left") == selected.resolve()


def test_live_factr_model_hides_without_model_q_and_recovers(monkeypatch):
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    visibility = []
    poses = []

    class FakeRecording:
        def set_time(self, *_args, **_kwargs):
            pass

    rec = FakeRecording()
    monkeypatch.setattr(robot_view, "_chain", lambda: [])
    monkeypatch.setattr(robot_view, "_factr_chain", lambda _side: [])
    monkeypatch.setattr(robot_view, "_has_mesh_visuals", lambda _chain: False)
    monkeypatch.setattr(robot_view, "_log_real_skeleton", lambda *_a, **_k: None)
    monkeypatch.setattr(
        robot_view,
        "_log_arm_pose",
        lambda _rec, side, _chain, q, **kwargs: poses.append((side, q, kwargs.get("root"))),
    )
    monkeypatch.setattr(
        robot_view,
        "_set_factr_visible",
        lambda _rec, side, visible: visibility.append((side, visible)),
    )
    robot_view._arm_has_live.clear()
    robot_view._factr_has_live.clear()

    robot_view.update_poses(rec, {}, {}, 0.0, factr_q={})
    assert visibility == [("left", False), ("right", False)]
    assert poses == []

    model_q = np.arange(7.0)
    robot_view.update_poses(rec, {}, {}, 0.1, factr_q={"left": model_q})
    assert visibility[-1] == ("left", True)
    assert poses[-1][0] == "left"
    np.testing.assert_array_equal(poses[-1][1], model_q)
    assert poses[-1][2] == robot_view._factr_root("left")


def test_factr_mount_flips_base_x_and_y_only():
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    for side in ("left", "right"):
        vendor = robot_view._MOUNTS[side]
        factr = robot_view._factr_mount(side)
        np.testing.assert_allclose(factr["translation"], vendor["translation"])
        np.testing.assert_allclose(
            factr["rot"],
            np.asarray(vendor["rot"]) @ np.diag([-1.0, -1.0, 1.0]),
            atol=1e-12,
        )


def test_factr_base_yaw_aligns_zero_pose_axes_with_rizon():
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    def base_axes(chain):
        rotation = np.eye(3)
        axes = []
        for index, link in enumerate(chain):
            rotation = rotation @ robot_view._rot_from_rpy(*link.rpy)
            if index:
                axes.append(rotation @ np.asarray(link.axis, dtype=float))
        return np.asarray(axes)

    factr_axes = base_axes(robot_view._factr_chain("left"))
    vendor_axes = base_axes(robot_view.parse_chain())[: len(factr_axes)]
    correction = robot_view._rot_from_axis_angle(
        (0.0, 0.0, 1.0), robot_view.FACTR_BASE_YAW_RAD
    )
    corrected = (correction @ factr_axes.T).T
    # The vendor URDF contains milliradian factory corrections, so compare the
    # physical axis directions rather than demanding byte-identical cardinal axes.
    dots = np.sum(vendor_axes * corrected, axis=1)
    assert dots == pytest.approx(np.ones(7), abs=1e-4)


def test_factr_left_binary_stl_meshes_load():
    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view._factr_chain("left")
    meshes = [visual.mesh for link in chain for visual in link.visuals]
    assert meshes
    assert all(path.suffix.lower() == ".stl" for path in meshes)
    assert all(robot_view._load_mesh(path) for path in meshes)


def test_factr_terminal_mesh_uses_side_asset_and_millimetre_scale():
    from dual_flexiv_control.dashboard import robot_view

    expected = {
        "left": ("GripperLeft.stl", (-0.047, -0.08005, -0.11480)),
        "right": ("GripperRight.stl", (-0.047, 0.00145, -0.11480)),
    }
    for side, (mesh_name, origin) in expected.items():
        terminal = robot_view._factr_chain(side)[-1]
        assert terminal.name == "rail_carriage_link"
        assert terminal.visuals
        visual = terminal.visuals[0]
        assert visual.mesh.name == mesh_name
        assert visual.mesh.is_file()
        assert visual.xyz == pytest.approx(origin)
        assert visual.scale == pytest.approx((0.001, 0.001, 0.001))


def test_factr_live_display_scale_matches_follower_link_lengths():
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    follower = robot_view._chain()
    leader = robot_view._factr_chain("left")
    # Exclude the follower-only base riser and flange. The six comparable serial
    # segments are manufactured at an exact 2:1 follower-to-leader scale.
    follower_lengths = np.asarray(
        [np.linalg.norm(link.xyz) for link in follower[2:8]]
    )
    leader_lengths = np.asarray(
        [np.linalg.norm(link.xyz) for link in leader[2:8]]
    )
    np.testing.assert_allclose(
        follower_lengths / leader_lengths,
        robot_view.FACTR_LIVE_DISPLAY_SCALE,
        rtol=1e-5,
    )


def test_rerun_scene_omits_factr_leader_and_keeps_commanded_follower(
    tmp_path, monkeypatch
):
    from dual_flexiv_control.dashboard import robot_view

    factr_geometry = []
    arm_geometry = []
    grippers = []

    class FakeRecording:
        def log(self, *_args, **_kwargs):
            pass

        def set_time(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(robot_view, "PEDESTAL_GLB", tmp_path / "missing.glb")
    monkeypatch.setattr(robot_view, "_chain", lambda: [])
    monkeypatch.setattr(
        robot_view,
        "_factr_chain",
        lambda _side: pytest.fail("Rerun should not load the FACTR leader model"),
    )
    monkeypatch.setattr(
        robot_view,
        "_log_arm_geometry",
        lambda _rec, side, _chain, *, ghost: arm_geometry.append((side, ghost)),
    )
    monkeypatch.setattr(robot_view, "_log_arm_pose", lambda *_a, **_k: None)
    monkeypatch.setattr(
        robot_view,
        "_log_follower_gripper",
        lambda _rec, side, _chain, *, ghost: grippers.append((side, ghost)),
    )
    monkeypatch.setattr(
        robot_view,
        "_log_factr_geometry",
        lambda *_a, **_k: factr_geometry.append(True),
    )

    robot_view.log_scene(FakeRecording())
    assert factr_geometry == []
    assert arm_geometry == [
        ("left", False),
        ("left", True),
        ("right", False),
        ("right", True),
    ]
    assert grippers == []
    robot_view.log_scene(FakeRecording(), show_follower_grippers=True)
    assert factr_geometry == []
    assert grippers == [
        ("left", False),
        ("left", True),
        ("right", False),
        ("right", True),
    ]


def test_grav_follower_gripper_mesh_and_flange_transform():
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    visual = robot_view._GRAV_GRIPPER_VISUAL
    assert visual.mesh.is_file()
    assert visual.scale == (0.001, 0.001, 0.001)
    assert visual.rpy == pytest.approx((np.pi / 2, 0.0, np.pi / 2))

    positions = robot_view._load_stl(visual.mesh)[0].positions
    rotation = robot_view._rot_from_rpy(*visual.rpy)
    mounted = (rotation @ (positions * np.asarray(visual.scale)).T).T + np.asarray(
        visual.xyz
    )
    # The circular mating face is flush to flange Z=0 and fingers extend +190 mm.
    assert mounted[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert mounted[:, 2].max() == pytest.approx(0.1902876, abs=1e-6)


def test_grav_follower_gripper_ghost_uses_ghost_tree_and_tint(monkeypatch):
    from dual_flexiv_control.dashboard import robot_view

    logged = []

    class FakeMesh3D:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeRecording:
        def log(self, path, value, **kwargs):
            logged.append((path, value, kwargs))

    monkeypatch.setattr(robot_view.rr, "Mesh3D", FakeMesh3D)
    robot_view._log_follower_gripper(
        FakeRecording(), "left", robot_view._chain(), ghost=True
    )

    mesh_logs = [item for item in logged if isinstance(item[1], FakeMesh3D)]
    assert mesh_logs
    assert all(path.startswith("robot/left_ghost/") for path, _, _ in logged)
    expected = tuple(c / 255.0 for c in robot_view._GHOST_COLOR["left"])
    assert mesh_logs[0][1].kwargs["albedo_factor"] == pytest.approx(expected)


def test_factr_base_frame_stls_are_localized_for_fk():
    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view._factr_chain("left")
    assert chain[0].visuals[0].xyz == pytest.approx((0.0, 0.0, 0.0))
    assert chain[2].visuals[0].xyz != pytest.approx((0.0, 0.0, 0.0))
    assert all(
        visual.xyz == pytest.approx((0.0, 0.0, 0.0))
        for link in robot_view._localize_factr_base_frame_meshes(
            [
                robot_view._Link(
                    name="base_link",
                    xyz=(0.0, 0.0, 0.0),
                    rpy=(0.0, 0.0, 0.0),
                    axis=(0.0, 0.0, 1.0),
                    child_offset=None,
                    visuals=(
                        robot_view._Visual(
                            name="local",
                            mesh=robot_view.Path("/tmp/meshes_ros_zup_local/link.stl"),
                            xyz=(0.0, 0.0, 0.0),
                            rpy=(0.0, 0.0, 0.0),
                            scale=(1.0, 1.0, 1.0),
                        ),
                    ),
                )
            ]
        )
        for visual in link.visuals
    )


def test_robot_urdf_visual_meshes_resolve():
    # Every <visual> mesh the URDF references must exist in assets/robot/meshes
    # (the ../meshes/... paths resolve relative to the urdf/ dir). link1..7 also
    # carry the scaled ring mesh; flange has no geometry.
    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view.parse_chain()
    by_name = {l.name: l for l in chain}
    assert robot_view._has_mesh_visuals(chain)
    for lk in chain:
        for vis in lk.visuals:
            assert vis.mesh.is_file(), f"missing mesh for {lk.name}: {vis.mesh}"
    assert [v.name for v in by_name["base_link"].visuals] == ["shell"]
    assert [v.name for v in by_name["link1"].visuals] == ["shell", "ring"]
    assert by_name["link1"].visuals[1].scale == (0.062, 0.062, 0.002)
    assert by_name["flange"].visuals == ()


def test_obj_loader_parts_colors_and_units():
    # The OBJ+MTL loader feeds Mesh3D directly: per-usemtl parts, Kd albedo,
    # metre-scale vertices (the exporter's "MilliMeters" comment is wrong),
    # per-corner normals, in-range indices.
    import numpy as np

    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view.parse_chain()
    shell = next(v for v in chain[1].visuals if v.name == "shell")  # link1
    parts = robot_view._load_obj(shell.mesh)
    assert {p.material for p in parts} == {"cover", "robot"}
    for p in parts:
        assert np.isfinite(p.positions).all()
        assert p.indices.shape[1] == 3 and p.indices.max() < len(p.positions)
        assert p.normals is not None and p.normals.shape == p.positions.shape
        assert all(0.0 <= c <= 1.0 for c in p.albedo)
        assert float(np.abs(p.positions).max()) < 1.0  # metres, not millimetres
    cover = next(p for p in parts if p.material == "cover")
    assert cover.albedo == pytest.approx((0.969921, 0.969921, 0.969921))


@_needs_rerun
def test_arm_mesh_geometry_and_tint_smoke():
    # Real-mesh arm geometry + the stale/live albedo tint log to a sink-less
    # recording without error (the live recolor path in update_poses).
    import rerun as rr

    from dual_flexiv_control.dashboard import robot_view

    chain = robot_view.parse_chain()
    rec = rr.RecordingStream("dfc-test-arm-meshes")
    robot_view._log_arm_geometry(rec, "left", chain, ghost=False)
    robot_view._tint_arm_meshes(rec, "left", chain, stale=True)
    robot_view._tint_arm_meshes(rec, "left", chain, stale=False)
    assert sum(1 for _ in robot_view._mesh_entities("left", chain)) > 0


def test_read_live_horizon_q_none_without_eval_run(tmp_path):
    from dual_flexiv_control.dashboard.arms import HORIZON_STREAM
    from dual_flexiv_control.dashboard.arms import read_live_horizon_q

    # Name must match what the eval node publishes (policy.loop.horizon_stream_name).
    from dual_flexiv_control.policy import horizon_stream_name

    assert HORIZON_STREAM.format(side="left") == horizon_stream_name("left")
    assert read_live_horizon_q("left", runtime_dir=str(tmp_path)) is None


def test_read_live_horizon_q_trajectory_returns_latest_timestamp_group(tmp_path):
    import time

    import numpy as np

    from dual_flexiv_control.dashboard.arms import HORIZON_STREAM
    from dual_flexiv_control.dashboard.arms import read_live_horizon_q
    from dual_flexiv_control.dashboard.arms import read_live_horizon_q_trajectory
    from dual_flexiv_control.streams import StreamRegistry
    from dual_flexiv_control.streams.spec import StreamSpec
    from dual_flexiv_control.streams.stream import StreamWriter

    registry = StreamRegistry(str(tmp_path), "runX")
    writer = StreamWriter.create(
        StreamSpec(
            name=HORIZON_STREAM.format(side="left"),
            dim=7,
            capacity=64,
            dtype="float64",
            rate_hz=15.0,
        ),
        "runX",
        registry,
    )
    try:
        old_stamp = time.monotonic_ns()
        writer.write(np.full(7, -1.0), t_ns=old_stamp)
        new_stamp = old_stamp + 1
        expected = np.vstack([np.arange(7.0) + i for i in range(4)])
        for row in expected:
            writer.write(row, t_ns=new_stamp)

        path = read_live_horizon_q_trajectory("left", runtime_dir=str(tmp_path))
        np.testing.assert_allclose(path, expected)
        np.testing.assert_allclose(
            read_live_horizon_q("left", runtime_dir=str(tmp_path)), expected[-1]
        )
    finally:
        writer.close()
        writer.unlink()


def test_read_live_horizon_eef_none_without_eval_run(tmp_path):
    from dual_flexiv_control.dashboard.arms import EEF_HORIZON_STREAM
    from dual_flexiv_control.dashboard.arms import read_live_horizon_eef

    # Name must match what the eval node publishes (policy.loop.eef_horizon_stream_name).
    from dual_flexiv_control.policy import eef_horizon_stream_name

    assert EEF_HORIZON_STREAM.format(side="left") == eef_horizon_stream_name("left")
    assert read_live_horizon_eef("left", runtime_dir=str(tmp_path)) is None


def test_get_frame_missing_when_no_live_producer(tmp_path):
    # Empty runtime dir -> no live producer -> the frame reads as MISSING (no
    # fabricated placeholder), so the dashboard can surface it as an error.
    from dual_flexiv_control.dashboard.cameras import discover_camera_views
    from dual_flexiv_control.dashboard.cameras import get_frame

    rgb_view = next(v for v in discover_camera_views() if v.channels == 3)
    frame, source = get_frame(rgb_view, runtime_dir=str(tmp_path))
    assert source == "missing"
    assert frame is None


def test_discover_logs_orders_newest_first(tmp_path):
    # Each Hydra run dir holds a system.log; discovery lists them newest-first so the
    # Logs tab defaults to the most recent run.
    import os

    from dual_flexiv_control.dashboard import logs

    for name, mtime in (("2026-01-01_00-00-00", 1_000), ("2026-01-02_00-00-00", 2_000)):
        run_dir = tmp_path / name
        run_dir.mkdir()
        p = run_dir / "system.log"
        p.write_text("hello\n")
        os.utime(p, (mtime, mtime))

    found = logs.discover_logs(tmp_path)
    assert [f.name for f in found] == ["2026-01-02_00-00-00", "2026-01-01_00-00-00"]
    assert all(f.size_bytes > 0 for f in found)


def test_discover_logs_empty_when_no_outputs(tmp_path):
    from dual_flexiv_control.dashboard import logs

    assert logs.discover_logs(tmp_path) == []


def test_read_tail_truncates_large_logs(tmp_path):
    from dual_flexiv_control.dashboard import logs

    p = tmp_path / "system.log"
    p.write_text("".join(f"line {i}\n" for i in range(100_000)))
    tail = logs.read_tail(p, max_bytes=1024)
    # Bounded read + a truncation marker; the final line is always intact, and
    # every line in the window is kept (no line cap — the box scrolls).
    assert len(tail) < 2048
    assert tail.startswith("… (showing last")
    assert tail.rstrip().endswith("line 99999")


def test_read_tail_returns_whole_small_log(tmp_path):
    from dual_flexiv_control.dashboard import logs

    p = tmp_path / "system.log"
    p.write_text("only line\n")
    assert logs.read_tail(p) == "only line\n"


def test_live_daemon_log_wraps_existing_path(tmp_path):
    # Dashboard-launched runs never write an outputs/ system.log (the persistent
    # session daemon composes each run in-process, skipping the Hydra job
    # machinery that creates it) — their output all lands in the daemon's own
    # log file instead, which the Logs tab must surface via this wrapper.
    from dual_flexiv_control.dashboard import logs

    p = tmp_path / "dfc-session-abc123.log"
    p.write_text("hello\n")
    found = logs.live_daemon_log(str(p))
    assert found is not None
    assert found.path == p
    assert found.size_bytes > 0


def test_live_daemon_log_none_when_no_path():
    from dual_flexiv_control.dashboard import logs

    assert logs.live_daemon_log(None) is None


def test_live_daemon_log_none_when_path_missing(tmp_path):
    from dual_flexiv_control.dashboard import logs

    assert logs.live_daemon_log(str(tmp_path / "gone.log")) is None


def test_factr_logs_wrap_advertised_leaders_and_api(tmp_path):
    from dual_flexiv_control.dashboard import logs

    left = tmp_path / "factr_health_left.log"
    right = tmp_path / "factr_health_right.log"
    api = tmp_path / "factr_api.log"
    for path in (left, right, api):
        path.write_text(f"hello from {path.stem}\n")

    found = logs.factr_logs({
        "logs": {
            "api": str(api),
            "teleop:right": str(right),
            "teleop:left": str(left),
            "teleop:missing": str(tmp_path / "not-created.log"),
        }
    })

    assert [item.name for item in found] == [
        "FACTR leader · left",
        "FACTR leader · right",
        "FACTR API relay",
    ]
    assert [item.path for item in found] == [left, right, api]
    assert all(item.source == "factr" for item in found)
    assert all(item.size_bytes > 0 for item in found)


def test_factr_logs_handles_unmanaged_or_malformed_status():
    from dual_flexiv_control.dashboard import logs

    assert logs.factr_logs(None) == []
    assert logs.factr_logs("not-a-status") == []
    assert logs.factr_logs({}) == []
    assert logs.factr_logs({"logs": "not-a-map"}) == []


def test_factr_gain_display_keeps_separate_arm_values():
    from dual_flexiv_control.dashboard.logic import format_factr_gain as _format_factr_gain

    assert _format_factr_gain(
        ["left"], [{"grav_comp_gain": 0.375}], "grav_comp_gain"
    ) == "0.38"
    assert _format_factr_gain(
        ["left", "right"],
        [{"force_feedback_gain": 0.25}, {"force_feedback_gain": 0.875}],
        "force_feedback_gain",
    ) == "L 0.25 · R 0.88"
    assert _format_factr_gain(
        ["left", "right"], [{"force_feedback_gain": 0.25}, None],
        "force_feedback_gain",
    ) == "L 0.25 · R —"


def test_skills_view_lists_the_skill_library_without_loading_it(tmp_path):
    from dual_flexiv_control.dashboard import skill_bank

    (tmp_path / "motion.py").write_text(
        'raise RuntimeError("the dashboard must not execute skill files")\n'
        'def hold(robot, seconds=1.0):\n    """Hold still.\n\n    More."""\n'
        "def _private():\n    pass\n"
        "def follow(robot, side, plan):\n    '''Follow a plan.'''\n"
    )
    (tmp_path / "broken.py").write_text("def (:\n")
    (tmp_path / "_notes.py").write_text("def hidden():\n    '''No.'''\n")
    bank = skill_bank.scan(tmp_path)
    assert bank.error is None and bank.count == 2 and bank.revision is None
    by_file = {f.name: f for f in bank.files}
    assert set(by_file) == {"broken.py", "motion.py"}
    assert by_file["broken.py"].error
    assert [(s.name, s.summary) for s in by_file["motion.py"].skills] == [
        ("follow", "Follow a plan."), ("hold", "Hold still.")]
    assert by_file["motion.py"].skills[1].signature == "hold(robot, seconds=1.0)"
    text = skill_bank.render(bank)
    assert "<code>hold</code> — Hold still.</li>" in text
    assert "hidden" not in text and "_private" not in text
    assert skill_bank.scan(tmp_path / "missing").error


def test_skills_view_reads_the_library_programs_run_with():
    from dual_flexiv_control.dashboard import skill_bank
    from dual_flexiv_control.policy.code import load_skill_library

    bank = skill_bank.scan()
    listed = sorted(s.name for f in bank.files for s in f.skills)
    assert listed == load_skill_library().names()
    assert all(s.summary for f in bank.files for s in f.skills)
