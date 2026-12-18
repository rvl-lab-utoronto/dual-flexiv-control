"""The dashboard page: a two-column layout, driven by pushed state.

Controls sit in keyed containers on the left, the content workspace on the
right; the page CSS in :mod:`~.logic` is written against those keys. Each region
is a :class:`Slot` with a signature computed from the latest :class:`~.bus.Snapshot`
and the page's own selections; a slot rebuilds only when its signature changes.
A daemon push therefore touches exactly the regions it affects, and the viewer
iframes are never rebuilt by a state change.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections.abc import Callable
from typing import Any

from nicegui import run
from nicegui import ui

from ..review_status import LAUNCH_ID
from ..visualization.theme import MODE_BACKGROUNDS
from . import arms as _arms
from . import calibration as _calibration
from . import cameras as _cameras
from . import factr_servers as _factr_srv
from . import fold
from . import logic
from . import skills as _skills
from . import storage as _storage
from . import stx
from .editor import open_in_vscode
from .policy_servers import auto_policy_problem
from .policy_servers import auto_policy_type
from .policy_servers import eval_policy_endpoint
from .policy_servers import camera_requirement
from .policy_servers import camera_requirement_label
from .policy_servers import inspect_policy_server
from .policy_servers import policy_is_local
from .policy_servers import policy_kind
from .policy_servers import POLICY_GROUP_DIR
from .policy_servers import policy_server_help
from .ssh_hosts import policy_server_hosts
from .tasks import discover_policies
from .tasks import discover_tasks
from .bus import SessionBus
from .bus import Snapshot
from .bus import view_from_state
from .cap_library import local_runtime
from .calibrate import CalibratePanel
from .calibrate import clear_targets
from .content import ContentPane
from .runner import failed_run_text
from .skill_panel import SkillPanel

log = logging.getLogger(__name__)

UNREACHABLE = "Could not reach the session daemon — see the Logs tab."

#: C starts collection, Space stops the active run (same bindings and the same
#: guards as the Streamlit page; the pedal is read from its own input device).
KEYBIND_JS = """
<script>
(() => {
  if (window.__dfcCollectionKeyHandler) {
    document.removeEventListener('keydown', window.__dfcCollectionKeyHandler);
  }
  const handler = (event) => {
    if (event.defaultPrevented || event.repeat || event.ctrlKey ||
        event.metaKey || event.altKey) return;
    const target = event.target;
    const tag = (target && target.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' ||
        (target && target.isContentEditable)) return;
    const key = event.key.toLowerCase();
    const stopSelector = '.st-key-collection_stop button, .st-key-run_stop button';
    let button = null;
    if (key === 'c') {
      if (document.querySelector(stopSelector) || document.querySelector('.q-dialog')) return;
      button = document.querySelector('.st-key-collection_launch button');
    } else if (event.code === 'Space' || key === ' ') {
      button = document.querySelector(stopSelector);
    }
    if (!button || button.disabled) return;
    event.preventDefault();
    button.click();
  };
  window.__dfcCollectionKeyHandler = handler;
  document.addEventListener('keydown', handler);
})();
</script>
"""


def _last_seen_note(arms_down) -> str:
    """``" Last seen: right 01:54 (3 h ago)."`` for the down arms the session has a saved pose for."""
    from .. import last_seen
    from .session import _runtime_dir

    try:
        entries = last_seen.read(_runtime_dir())
    except Exception:  # noqa: BLE001 - a status line must never break the page
        return ""
    parts = [
        f"{side} {last_seen.age_text(entries[side]['t'])}"
        for side in (str(name).rsplit(":", 1)[-1] for name in arms_down)
        if side in entries
    ]
    return (" Last seen: **" + "**, **".join(parts) + "** — the 3D view draws the arm where it was then.") if parts else ""


class Slot:
    """A region that rebuilds when (and only when) its signature changes.

    The wrapper is ``display: contents``, so its children sit directly in the
    surrounding Streamlit flex block: an empty slot takes no space and adds no
    gap, exactly like an element Streamlit did not render.
    """

    def __init__(self, signature: Callable[[], Any], build: Callable[[], None]) -> None:
        self._signature = signature
        self._build = build
        self._seen: Any = object()
        self.element = stx.el("div", "stx-slot").style("display:contents")
        self.update()

    def update(self, *, force: bool = False) -> None:
        signature = self._signature()
        if not force and signature == self._seen:
            return
        self._seen = signature
        self.element.clear()
        with self.element:
            self._build()


class DashboardPage:
    """One browser page. Selections live here (Streamlit's ``session_state``)."""

    def __init__(self, bus: SessionBus, rig, compose_error: str | None) -> None:
        self.bus = bus
        self.registry = bus.registry
        self.rig = rig
        self.compose_error = compose_error
        self.calibrate = CalibratePanel(self)
        self.snap: Snapshot = bus.snapshot
        self.mode = "Run"
        self.task_name: str | None = None
        self.skill_name: str | None = None
        self.policy_choice = logic.AUTO_POLICY
        self.host_choice = "default"
        self.port_raw = ""
        self.arm_selected: dict[str, bool] = {}
        self.skill_rename: str | None = None
        self.skill_rename_text = ""
        self.skill_delete: str | None = None
        self.home_capture: dict | None = None
        self.eval_outcome: dict[str, bool] = {}
        self.feedback: tuple[str, str] | None = None  # (kind, text) shown inline
        self.policy_info: Any = None
        self.policy_info_key: tuple | None = None
        self.skill_panel = SkillPanel(self)  # the skill server's controls under the Run row
        self.slots: list[Slot] = []
        self._tasks_at = 0.0
        self._tasks: list = []
        self._skills_cache: list = []
        self._policies: list[str] = []
        self._hosts: dict[str, str] = {}
        self.root = None
        self.content: ContentPane | None = None
        self.camera_views: list = []

    # -- data ------------------------------------------------------------------

    @property
    def view(self):
        return self.snap.view

    def _reload_config(self, *, force: bool = False) -> None:
        """Task/skill/policy lists; cheap local reads, refreshed every few seconds."""
        if not force and time.monotonic() - self._tasks_at < 5.0:
            return
        self._tasks_at = time.monotonic()
        try:
            self._tasks = list(discover_tasks())
        except Exception:  # noqa: BLE001 - a broken task YAML must not kill the page
            log.exception("task discovery failed")
        try:
            self._skills_cache = list(_skills.discover())
        except Exception:  # noqa: BLE001
            log.exception("skill discovery failed")
        try:
            self._policies = list(discover_policies())
            self._hosts = {h.alias: h.address for h in policy_server_hosts()}
        except Exception:  # noqa: BLE001
            log.exception("policy discovery failed")

    def _arms(self) -> list:
        try:
            return list(_arms.discover_arms())
        except Exception:  # noqa: BLE001 - surfaced by the status card
            return []

    @property
    def task(self):
        return next((t for t in self._tasks if t.name == self.task_name), None)

    def control_enabled(self) -> dict[str, bool]:
        selected: dict[str, bool] = {}
        for arm in self._arms():
            self.arm_selected.setdefault(arm.side, bool(arm.control_enabled))
            selected[arm.side] = self.arm_selected[arm.side]
        return selected

    def _sync_pedal(self) -> None:
        if self.rig is not None:
            self.registry.configure_pedal_collection(
                self.task, self.rig.name, self.control_enabled()
            )

    # -- feedback ----------------------------------------------------------------

    def toast(self, message: str, icon: str | None = None, *, long: bool = False) -> None:
        with self.root:
            stx.toast(message, icon, long=long)

    def fail(self, message: str) -> None:
        """An inline error where Streamlit drew ``st.error`` (plus a toast)."""
        self.feedback = ("error", message)
        self.toast(message, "⚠️", long=True)
        self.update()

    async def command(
        self,
        fn: Callable[..., Any],
        *args: Any,
        done: str | None = None,
        icon: str | None = None,
        unreachable: str = UNREACHABLE,
        **kwargs: Any,
    ) -> bool:
        """Run one daemon command off the event loop and show *its* outcome.

        ``fn`` is a ``RunRegistry`` method. A ``RuntimeError`` is a refusal the
        registry explains; ``False`` means the daemon did not acknowledge. The
        daemon's reply carries the message this command produced (a refusal
        reason, or a note such as a dry-run eval) and the state right after it;
        both are applied here without waiting for the next push. Returns whether
        the daemon acknowledged the command.
        """
        manager = self.bus.manager

        def invoke() -> tuple[Any, dict | None]:
            manager.take_reply()
            return fn(*args, **kwargs), manager.take_reply()

        self.feedback = None
        try:
            result, reply = await run.io_bound(invoke)
        except RuntimeError as exc:
            self.fail(str(exc))
            return False
        except Exception as exc:  # noqa: BLE001 - keep lifecycle errors visible
            log.exception("dashboard command failed")
            self.fail(f"Command failed: {exc}")
            return False
        if result is False:
            self.fail(unreachable)
            return False
        message = (reply or {}).get("message")
        if message:
            # The daemon's own answer to this click (e.g. why a start was refused).
            # Its state carries the same message, which the status panel shows.
            self.toast(str(message), long=True)
        elif done:
            self.toast(done, icon)
        state = (reply or {}).get("state")
        if isinstance(state, dict):
            self.on_snapshot(
                dataclasses.replace(
                    self.snap, view=view_from_state(state, self.view.log_path)
                )
            )
        else:
            self.update()
        self.bus.refresh()
        return True

    # -- build -------------------------------------------------------------------

    def build(self) -> None:
        self._reload_config(force=True)
        self.control_enabled()
        root = stx.page()
        self.root = root
        with root:
            stx.markdown("<style></style>", is_html=True)
            self.mode_css = stx.markdown(self._mode_css(), is_html=True)
            if self.compose_error:
                stx.alert("error", self.compose_error, "🛠️")
            self.slots.append(Slot(lambda: self.bus.ensure_error, self._build_ensure_error))
            with stx.container("dashboard_outer_columns", height="stretch"):
                controls, panel = stx.columns(logic.DASHBOARD_COLUMNS, gap="large")
                fold.side_rail("left", controls, "the controls", text="Controls", gap="large")
                with controls:
                    with stx.container("dashboard_left_column", height="stretch"):
                        self._build_left()
                with panel:
                    with stx.container("dashboard_right_column", height="stretch"):
                        self.content = ContentPane(self)
                        self.content.build()
            self.skill_panel.start()
        self._sync_pedal()

    def _build_ensure_error(self) -> None:
        if self.bus.ensure_error:
            stx.alert("error", stx.safe(self.bus.ensure_error), "🛑")

    def _mode_css(self) -> str:
        view = self.view
        color = MODE_BACKGROUNDS.get(view.phase if view.state == "saving" else view.state)
        css = (
            f".stApp {{ background-color: {color}; }} "
            '[data-testid="stHeader"] { background: transparent; }'
            if color
            else ""
        )
        return f"<style>{css}</style>"

    def _build_left(self) -> None:
        stx.segmented(logic.CONTROL_MODES, self.mode, key="control_workspace", on_change=self._set_mode)
        # Keep Stop accessible even if the operator switches to Calibrate.
        self.slots.append(Slot(lambda: (self.view.state, self.view.message), self._build_home_status))
        self.slots.append(
            Slot(
                lambda: (self.mode, self.calibrate.rev if self.mode == "Calibrate" else 0),
                self._build_mode_body,
            )
        )
        stx.divider()
        self._build_platform_controls()
        self.slots.append(Slot(self._sig_services, self._build_session_services))
        self._build_status()
        self.slots.append(Slot(self._sig_mode_status, self._build_mode_status))

    def _set_mode(self, mode: str) -> None:
        if mode == self.mode:
            return
        self.mode = mode
        if mode == "Run":
            clear_targets()
        self.update()

    def _build_mode_body(self) -> None:
        if self.mode == "Calibrate":
            self.calibrate.build()
            return
        if not self._tasks:
            stx.alert(
                "error",
                "No tasks found in `conf/task/`. Add one (copy `task/default.yaml`) and reload.",
            )
            return
        if self.rig is None:
            stx.alert("error", "No rigs found in `conf/rig/`. Add one (copy `rig/bimanual.yaml`).")
            return
        with stx.container("next_run_control_section"):
            self.slots.append(Slot(self._sig_arm_controls, self._build_arm_controls))
        self.slots.append(Slot(self._sig_run_rows, self._build_run_rows))
        # Leader torque and force feedback sit under the run controls.
        with stx.container("factr_leader_control_section"):
            self.slots.append(Slot(self._sig_factr, self._build_factr))
        # Streamlit's zero-height keyboard bridge still owns a layout node here.
        stx.el("div", "stx-ec stx-ec-zero", testid="stElementContainer")

    # -- next-run arm controls -----------------------------------------------------

    def _home_status(self) -> str | None:
        """Keep home results together even when a refusal names a camera or an arm."""
        if self.view.state == "moving_home":
            return "info"
        side, _, result = (self.view.message or "").partition(" home ")
        if self.view.state == "viewing" and side in ("left", "right"):
            return {"reached": "success", "stopped": "info", "refused": "warning",
                    "failed": "error"}.get(result.partition(" ")[0])
        return None

    def _build_home_status(self) -> None:
        if kind := self._home_status():
            stx.alert(kind, stx.safe(self.view.message or "Planning the move home…"), "🏠")
        if self.view.state == "moving_home":
            stx.button(
                "■ Stop home move [Space]", key="run_stop",
                on_click=lambda _e: self.command(self.registry.stop_active),
                help="Cancel planning or stop the arm on its way home.",
            )

    def _gripper_disabled(self) -> bool:
        return self.view.state != "viewing" or self.view.pending is not None

    def _zero_force_disabled(self) -> bool:
        return self._gripper_disabled() or self.view.sim is not False or bool(self.view.arms_down)

    def _sig_arm_controls(self) -> tuple:
        return (
            tuple(self._arms()),
            tuple(sorted(self.control_enabled().items())),
            self._gripper_disabled(),
            self._zero_force_disabled(),
            self.view.force_zero,
            self.task_name,
        )

    def _build_arm_controls(self) -> None:
        arms = self._arms()
        if not arms:
            return
        selected = self.control_enabled()
        disabled = self._gripper_disabled()
        with stx.container():
            for column, arm in zip(stx.columns(len(arms)), arms, strict=True):
                enabled = selected[arm.side]
                state = "enabled" if enabled else "disabled"
                with column, stx.container(f"next_run_control_card_{arm.side}"):
                    stx.button(
                        f"Control {arm.name} ({arm.side})",
                        key=f"next_run_control_button_{arm.side}_{state}",
                        on_click=lambda _e, side=arm.side: self._toggle_arm(side),
                        help=(
                            f"{arm.side.title()} arm control is {state} for the coming run. "
                            f"Click to {'disable' if enabled else 'enable'} it."
                        ),
                    )
                    gripper = bool(arm.gripper_enabled)
                    cells = stx.columns(4, gap="small")
                    for cell, (action, label) in zip(
                        cells[:3],
                        (("close", "Close gripper"), ("open", "Open gripper"), ("home", "Home gripper")),
                        strict=True,
                    ):
                        with cell:
                            stx.button(
                                label,
                                key=f"gripper_control_button_{arm.side}_{action}",
                                disabled=disabled or not gripper,
                                on_click=lambda _e, a=arm, act=action, lab=label: self.command(
                                    self.registry.command_gripper, a.side, act,
                                    done=f"{lab} requested for {a.name}", icon="🤖",
                                ),
                                help=(
                                    f"{label} on {arm.name} ({arm.side}). Available only while no "
                                    "episode is running."
                                    if gripper
                                    else f"No gripper is configured for {arm.name} ({arm.side})."
                                ),
                            )
                    with cells[3]:
                        stx.button(
                            "Go home",
                            key=f"arm_go_home_button_{arm.side}",
                            disabled=disabled or not self.task_name or not enabled,
                            on_click=lambda _e, a=arm: self.command(
                                self.registry.move_home, a.side, self.task_name,
                                done=f"Go home requested for {a.name} · {self.task_name}", icon="🏠",
                            ),
                            help=(
                                f"Move {arm.name} ({arm.side}) to the selected task’s home pose "
                                "(collection.start_qpos). The planner uses the rig calibration "
                                "to check the whole route for collisions, singularities and joint "
                                "limits. Requires an idle session and control enabled for this arm."
                            ),
                        )
            if {arm.side for arm in arms} == {"left", "right"}:
                stx.button(
                    "Zero both force sensors", key="zero_ft_sensors",
                    disabled=self._zero_force_disabled(),
                    on_click=self._confirm_zero_force,
                    help="Zero both wrist force and torque readings while the real arms are idle.",
                )
                result = self.view.force_zero
                if result:
                    kind = {"done": "success", "failed": "error"}.get(result["status"], "info")
                    stx.alert(kind, stx.safe(result["message"]))

    async def _confirm_zero_force(self) -> None:
        if self._zero_force_disabled():
            return
        before = self.view
        with ui.dialog() as dialog, stx.dialog("Zero both force sensors?", "⚖️", dialog.close):
            stx.markdown(
                "Confirm **both arms are stationary**, both grippers are empty and neither "
                "tool is touching anything. Keep clear until zeroing finishes."
            )
            stx.caption(
                "The servos may enable. Zeroing sends no arm or gripper motion commands "
                "and leaves the tool profiles unchanged."
            )
            cancel, confirm = stx.columns(2)
            with cancel:
                stx.button("Cancel", key="zero_ft_cancel", on_click=dialog.close)
            with confirm:
                stx.button(
                    "Confirm and zero", key="zero_ft_confirm", kind="primary",
                    on_click=lambda: dialog.submit(True),
                )
        confirmed = await dialog
        if not dialog.is_deleted:
            dialog.delete()
        if confirmed is not True:
            return
        if self._zero_force_disabled() or (before.run_id, before.run_seq) != (
            self.view.run_id, self.view.run_seq
        ):
            self.fail("Session changed. Check both arms again before zeroing.")
            return
        await self.command(self.registry.zero_ft_sensors, unloaded=True)

    def _toggle_arm(self, side: str) -> None:
        self.arm_selected[side] = not self.arm_selected.get(side, False)
        self._sync_pedal()
        self.update()

    # -- FACTR leader cards -----------------------------------------------------------

    def _leader_torque(self) -> dict[str, dict | None]:
        return {leader.side: leader.torque for leader in self.snap.health.leaders}

    def _sig_factr(self) -> tuple:
        info = self.view.factr_servers
        if info is None:
            return (None,)
        rows = []
        for leader in self.snap.health.leaders:
            status = leader.torque
            rows.append((
                leader.side,
                logic.factr_toggle_action([_arms.grav_comp_state(status)]),
                logic.factr_toggle_action([_arms.force_feedback_state(status)]),
                logic.format_factr_gain([leader.side], [status], "leader_torque_gain"),
                logic.format_factr_gain([leader.side], [status], "force_feedback_gain"),
            ))
        return (info.get("state"), tuple(rows))

    def _build_factr(self) -> None:
        info = self.view.factr_servers
        with stx.container():
            if info is None:
                stx.caption(
                    ":gray[FACTR servers are not managed by this session (sim rig, or "
                    "`factr.launch` disabled) — launch them externally if needed.]"
                )
                return
            state = info.get("state")
            if state == "off":
                stx.caption(":gray[FACTR service stopped.]")
            elif state == "stopping":
                stx.caption(":gray[FACTR service stopping — the leaders are de-energizing…]")
            leaders = self.snap.health.leaders
            if not leaders:
                stx.caption(":gray[No FACTR leaders configured.]")
                return
            try:
                factr_config = _arms.discover_factr()
            except Exception:  # noqa: BLE001 - the details hover must never break controls
                factr_config = None
            for column, leader in zip(stx.columns(len(leaders)), leaders, strict=True):
                with column, stx.container(f"factr_leader_control_card_{leader.side}"):
                    self._build_factr_card(leader.side, leader.torque, factr_config)

    def _build_factr_card(self, side: str, status, factr_config) -> None:
        color = logic.ARM_COLOR_HEX.get(side, "#f97316")
        with stx.container(f"factr_torque_details_{side}"):
            stx.markdown(
                f'<div style="color:{color}; font-size:1.2rem; font-weight:650; '
                f'margin-bottom:0.45rem;">{side.title()} leader</div>',
                is_html=True, width="content",
                help=logic.factr_torque_help([side], [status], factr_config), wide_help=True,
            )
        for kind, state_of, gain_key, enable, disable, noun, help_text in (
            (
                "grav", _arms.grav_comp_state, "leader_torque_gain",
                self.registry.enable_leader_torque, self.registry.disable_leader_torque,
                "leader torque",
                f"Toggle all physical torque on the {side} FACTR leader. Disable ramps every "
                "torque contribution to zero, then clears Dynamixel torque enable.",
            ),
            (
                "feedback", _arms.force_feedback_state, "force_feedback_gain",
                self.registry.enable_force_feedback, self.registry.disable_force_feedback,
                "force feedback",
                f"Toggle the follower external-torque term on the {side} FACTR leader. It "
                "cannot produce physical output until leader torque is on.",
            ),
        ):
            action = logic.factr_toggle_action([state_of(status)])
            key = f"factr_{kind}_toggle_{side}"
            stx.markdown(
                logic.factr_toggle_button_css(key, solid=action == "enable", color=color),
                is_html=True,
            )
            cells = stx.columns([1, 0.34])
            label = {
                "enable": f"▶ Enable {noun}",
                "disable": f"■ Disable {noun}",
                None: f"{noun.capitalize()} unavailable",
            }[action]
            with cells[0]:
                if action == "disable":
                    fn, done, icon = disable, (
                        f"De-energizing {side} FACTR leader…" if kind == "grav"
                        else f"Disabling {side} force feedback…"
                    ), "🔻"
                else:
                    fn, done, icon = enable, (
                        f"Energizing {side} FACTR leader…" if kind == "grav"
                        else f"Enabling {side} force feedback…"
                    ), "🤖"
                stx.button(
                    label, key=key, disabled=action is None, help=help_text,
                    on_click=lambda _e, fn=fn, done=done, icon=icon: self.command(
                        fn, side, done=done, icon=icon, unreachable="Session daemon not reachable.",
                    ),
                )
            with cells[1]:
                stx.markdown(
                    logic.factr_gain_markup(logic.format_factr_gain([side], [status], gain_key)),
                    is_html=True,
                )

    # -- task / skill / run rows ----------------------------------------------

    def _chosen_policy(self) -> str | None:
        """The policy type picked by hand; ``None`` for ``auto`` and ``default``."""
        if self.policy_choice in (logic.AUTO_POLICY, "default"):
            return None
        return self.policy_choice

    def _port(self) -> tuple[int | None, str | None, bool]:
        policy = self._chosen_policy()
        local = policy is not None and policy_is_local(policy)
        port, error = (None, None) if local else logic.parse_port(self.port_raw)
        return port, error, local

    def _sig_run_rows(self) -> tuple:
        view = self.view
        self._reload_config()
        port, port_error, _local = self._port()
        active = self.snap.active
        return (
            view.state, view.phase, view.task, view.pending is not None,
            view.cameras_down, view.arms_down, view.run_id, view.run_seq,
            getattr(view, "eval_success", None),
            failed_run_text(getattr(view, "last_outcome", None), view.run_active),
            tuple(t.name for t in self._tasks), self.task_name,
            tuple((s.name, s.frames) for s in self._skills_cache), self.skill_name,
            tuple(self._policies), tuple(self._hosts), self.policy_choice, self.host_choice,
            port, port_error, tuple(sorted(self.control_enabled().items())),
            len(self.snap.health.leaders),
            self.skill_rename, self.skill_delete, self.feedback,
            None if active is None else (active.run_id, active.status, active.phase),
            self.policy_info_key, self.policy_info is not None,
            self.skill_panel.problem(), self._review_launch(),
        )

    def _build_run_rows(self) -> None:
        view = self.view
        task = self.task
        rig = self.rig
        control_enabled = self.control_enabled()
        collection_launchable = view.state == "viewing" and not view.arms_down
        switching = view.run_active
        reset_info = logic.reset_skill_for_task(task, self._skills_cache)
        reset_skill_name = None if task is None else getattr(task, "reset_skill", None)
        reset_sides_selected = bool(
            reset_info is not None
            and all(control_enabled.get(side, False) for side in reset_info.sides)
        )
        home_pose_for_task = bool(
            task is not None and view.phase == "home_pose" and view.task == task.name
        )
        home_pose_launchable = bool(
            task is not None and view.state == "viewing" and view.pending is None
            and not view.arms_down and any(control_enabled.values())
        )

        # ---- Task row
        with stx.container("task_control_row"):
            cols = stx.columns(logic.TASK_ROW_COLUMNS, gap="small", valign="center")
        with cols[0]:
            stx.markdown('<h4 class="dfc-inline-control-label">Task</h4>')
        with cols[1]:
            stx.selectbox(
                [t.name for t in self._tasks], self.task_name, key="task_sel_optional",
                placeholder="Select a task…", on_change=self._set_task, clearable=True,
                help="Manipulation task from conf/task — instruction, dataset, episode counts.",
            )
        with cols[2]:
            stx.button(
                "⇄ Collect" if switching else "▶ Collect", key="collection_launch",
                disabled=task is None or not (collection_launchable or switching),
                on_click=lambda _e: self._launch("collection", switch=switching),
                help=(
                    "Teleoperated demonstration gathering (keyboard shortcut: C; the foot "
                    "pedal toggles collection and a double tap resets the active run). While "
                    "a run is active this switches to it: the current run stops (its episode "
                    "saves), then collection starts — no manual retries."
                ),
            )
        if task is None:
            reset_collect_help = "Select a task first."
        elif not reset_skill_name:
            reset_collect_help = f"Task `{task.name}` has no reset_skill. Add one to its task YAML."
        elif reset_info is None:
            reset_collect_help = (
                f"Task `{task.name}` names reset skill `{reset_skill_name}`, but that "
                "skill is not available under skill.root."
            )
        elif not reset_sides_selected:
            reset_collect_help = (
                "Enable every arm taught in the reset skill before resetting and "
                f"collecting: {', '.join(reset_info.sides)}."
            )
        else:
            reset_collect_help = (
                f"Run `{reset_info.name}` first, then automatically start Collection "
                "only if reset finishes successfully. Stop or failure cancels Collection."
            )
        with cols[3]:
            stx.button(
                "↺ Reset + Collect", key="reset_collect", help=reset_collect_help,
                disabled=(
                    task is None or reset_info is None or not reset_sides_selected
                    or not collection_launchable or view.pending is not None
                ),
                on_click=lambda _e: self.command(
                    self.registry.reset_and_collect, task, reset_info.name, rig.name,
                    control_enabled=control_enabled,
                ),
            )
        with cols[4]:
            stx.button(
                "Save home pose" if home_pose_for_task else "Record home pose",
                key="home_pose_record",
                disabled=(
                    task is None or view.state == "saving"
                    or (not home_pose_for_task and not home_pose_launchable)
                ),
                on_click=lambda _e: self._home_pose(home_pose_for_task),
                help=(
                    "Save the followers' current raw qpos to this task YAML and stop control."
                    if home_pose_for_task
                    else "First click enables leader control for the selected arms. Position "
                    "the followers, then click again to save their raw qpos as this "
                    "task's collection home pose. No episode is recorded."
                ),
            )
        if task is not None:
            with cols[5]:
                stx.button(
                    "✏️", key="task_edit", on_click=lambda _e: self._open_editor(task.path),
                    help=f"Open conf/task/{task.path.name} in VSCode on this machine.",
                )

        self._build_skill_bar()

        # ---- Run row (starts the session's eval phase)
        with stx.container("eval_control_row"):
            cols = stx.columns(logic.EVAL_ROW_COLUMNS, gap="small", valign="center")
        policy = self._chosen_policy()
        port, port_error, local_policy = self._port()
        local_help = f"Unused: the '{policy}' policy runs locally, without a server."
        host = None if local_policy else self._hosts.get(self.host_choice)
        auto = self.policy_choice == logic.AUTO_POLICY
        # "auto" asks the server which profile serves it. Blank host/port come
        # from the task's policy config, so nothing has to be typed.
        auto_key = auto_local = auto_error = configured = None
        auto_pending = False
        if auto and port_error is None:
            try:
                configured, auto_host, auto_port = eval_policy_endpoint(
                    _arms.compose_overrides(), None if task is None else task.name, host, port,
                )
            except Exception as exc:  # noqa: BLE001 - informational; keep the controls usable
                auto_error = f"Could not resolve the task's policy endpoint: {exc}"
            else:
                if policy_is_local(configured):
                    auto_local = configured
                else:
                    auto_key = (logic.AUTO_POLICY, auto_host, auto_port)
                    self._ensure_policy_probe(auto_key)
                    if self.policy_info is None:
                        auto_pending = True
                    else:
                        auto_error = auto_policy_problem(self.policy_info)
        # The server may name the cameras it needs. This rig's cameras are fixed
        # by its config (nothing to assign), so the list is only checked.
        server_key = auto_key
        if server_key is None and not auto and policy is not None and not local_policy \
                and host is not None and port is not None and port_error is None:
            server_key = (policy, host, port)
        if server_key is not None:
            self._ensure_policy_probe(server_key)
        _required_cameras, camera_error = camera_requirement(
            self.policy_info if server_key is not None else None, _cameras.rig_camera_ids(),
        )
        # The skill server accepts a rollout profile or a one-shot skill.
        if policy is None and configured is None and port_error is None:
            try:  # "default": the task's own policy config names the server
                configured = eval_policy_endpoint(
                    _arms.compose_overrides(), None if task is None else task.name, host, port,
                )[0]
            except Exception:  # noqa: BLE001 - no server controls, the row still works
                configured = None
        skills_endpoint = None if port_error else self._skills_endpoint(
            policy, configured, host, port, auto_key, task)
        skill_problem = None
        if skills_endpoint is not None:
            self.skill_panel.point_at(*skills_endpoint)
            skill_problem = self.skill_panel.problem()
        with cols[0]:
            stx.markdown('<h4 class="dfc-inline-control-label">Run</h4>')
        with cols[1]:
            stx.selectbox(
                [*(p for p in self._policies if p == "stream"), logic.AUTO_POLICY, "default",
                 *(p for p in self._policies if p != "stream")], self.policy_choice,
                key="eval_policy_type",
                on_change=lambda v: self._set("policy_choice", v),
                format_func=logic.policy_label,
                help=logic.EVAL_POLICY_TYPE_HELP,
            )
        with cols[2]:
            stx.selectbox(
                ["default", *self._hosts], self.host_choice, key="eval_policy_host",
                on_change=lambda v: self._set("host_choice", v), disabled=local_policy,
                help=local_help if local_policy else (
                    "Policy server for this eval run (overrides policy.host with the "
                    "Host's real address). Localhost is always available; remote "
                    "options come from ~/.ssh/config. 'default' uses the task's policy config."
                ),
            )
        with cols[3]:
            stx.text_input(
                self.port_raw, key="eval_policy_port", placeholder="port",
                on_change=self._set_port, disabled=local_policy,
                help=local_help if local_policy else (
                    "Policy server port for this eval run (overrides policy.port). "
                    "Blank uses the task's policy config."
                ),
            )
        with cols[4]:
            stx.button(
                "⇄ Run" if switching else "▶ Run", key="eval_launch", kind="primary",
                disabled=(
                    task is None or not (logic.eval_launchable(view) or switching)
                    or port_error is not None or auto_error is not None or auto_pending
                    or skill_problem is not None
                ),
                on_click=lambda _e: self._launch_eval(
                    switching, policy, host, port, auto_key,
                    launch=self.skill_panel.launch() if skills_endpoint is not None else None,
                ),
                help=(
                    "Online policy rollout (needs the policy server reachable, unless "
                    "the policy type runs locally; FACTR leaders may be offline). If a "
                    "follower has its E-stop pressed or reports another unsafe operational "
                    "state, the run is automatically dry: policy predictions are visualized "
                    "but no arm is commanded. While a run is active this switches to it "
                    "after the current run stops."
                ),
            )
        if reset_skill_name:
            if reset_info is None:
                reset_help = (
                    f"Task `{task.name}` names reset skill `{reset_skill_name}`, but "
                    "that skill is not available under skill.root. Teach or rename "
                    "the reset demonstration first."
                )
            elif not reset_sides_selected:
                reset_help = (
                    "Enable every arm taught in the reset skill before running it: "
                    f"{', '.join(reset_info.sides)}."
                )
            else:
                reset_help = (
                    f"Run `{reset_info.name}` to restore the physical scene for this "
                    "task. During an active run, the current episode is stopped and "
                    "saved before reset starts."
                )
            with cols[5]:
                stx.button(
                    "⇄ Reset task" if switching else "↺ Reset task", key="task_reset",
                    help=reset_help,
                    disabled=(
                        reset_info is None or not reset_sides_selected
                        or not (logic.eval_launchable(view) or switching)
                    ),
                    on_click=lambda _e: self.command(
                        self.registry.launch_skill, reset_info.name, rig.name,
                        task=task.name, control_enabled=control_enabled, switch=switching,
                    ),
                )
        if port_error:
            stx.caption(f":red[{port_error}]")
        elif local_policy and skills_endpoint is not None:
            pass  # code as policy: the Skill row below says what runs
        elif local_policy:
            stx.caption(f":gray[policy → {logic.policy_label(policy)} (local, no server)]")
        elif auto_local is not None and skills_endpoint is not None:
            pass
        elif auto_local is not None:
            stx.caption(f":gray[policy → {logic.policy_label(auto_local)} "
                        "(local, no server · task config)]")
        elif auto_error is not None:
            stx.caption(f":red[{auto_error}]")
        elif server_key is not None:
            if camera_error is not None:
                stx.caption(f":red[{camera_error}]")
            self._build_policy_info(*server_key)
        elif policy is not None or host is not None or port is not None:
            stx.caption(
                f":gray[policy → {policy or 'config type'} @ "
                f"{host or 'config host'}:{port or 'config port'}]"
            )

        if skills_endpoint is not None:
            self.slots.append(Slot(self.skill_panel.signature, self.skill_panel.build))
            if skill_problem and self.skill_panel.reachable:
                stx.caption(f":red[▶ Run: {stx.safe(skill_problem)}]")
        else:
            self.skill_panel.hide()

        self._build_eval_outcome()
        failed = failed_run_text(getattr(view, "last_outcome", None), view.run_active)
        if failed is not None:
            stx.alert("error", stx.safe(failed), "🚨")
        self._build_run_stop()
        if self.feedback is not None:
            stx.alert(self.feedback[0], stx.safe(self.feedback[1]), "⚠️")
        if view.run_active:
            stx.caption(
                "A run is active — ⇄ switches straight to a new run (the current "
                "episode saves first), ■ Stop / one pedal tap ends it, and a pedal "
                "double tap resets it."
            )
        elif view.state == "starting":
            stx.caption("Session starting — arms and cameras coming up…")
        elif view.state == "down":
            stx.caption("Session daemon is not running — see the Logs tab.")

    def _skills_endpoint(self, policy: str | None, configured: str | None, host: str | None,
                         port: int | None, auto_key: tuple | None, task) -> tuple | None:
        """``(host, port)`` of the skill server the Run row points at, or None.

        ``auto`` counts when the server's metadata frame says it is a skill
        server; otherwise the chosen (or task-configured) profile's kind decides.
        """
        from omegaconf import OmegaConf

        def profile_endpoint(name: str) -> tuple:
            profile = OmegaConf.load(POLICY_GROUP_DIR / f"{name}.yaml")
            return (host or str(profile.get("host") or "127.0.0.1"),
                    port or int(profile.get("port") or 28100))

        self.skill_panel.optional = False
        if auto_key is not None:
            info = self.policy_info
            if info is not None and info.reachable and \
                    (info.metadata or {}).get("serving_backend") == "dfc-skill-server":
                return auto_key[1], auto_key[2]
            if configured is not None and policy_kind(configured) == "stream":
                self.skill_panel.optional = True
                return profile_endpoint("skills")
            return None
        name = policy if policy is not None else configured
        kind = policy_kind(name)
        if kind == "stream":
            # Code as policy: a skill from the skill server, or (none chosen) a
            # program the operator starts, which the run waits for.
            self.skill_panel.optional = True
            return profile_endpoint("skills")
        if kind != "skills":
            return None
        if policy is None:
            try:
                _configured, cfg_host, cfg_port = eval_policy_endpoint(
                    _arms.compose_overrides(), None if task is None else task.name, host, port)
            except Exception:  # noqa: BLE001 - no server controls, the row still works
                return None
            return cfg_host, cfg_port
        return profile_endpoint(policy)

    def _set(self, name: str, value: Any) -> None:
        setattr(self, name, value)
        self.update()

    def _set_task(self, name: str | None) -> None:
        self.task_name = name
        self._sync_pedal()
        self.update()

    def _set_port(self, raw: str) -> None:
        before = self._port()
        self.port_raw = raw
        if self._port() != before:
            self.update()

    def _open_editor(self, path) -> None:
        result = open_in_vscode(path)
        if result.ok:
            self.toast(result.message, "📝")
        else:
            self.fail(result.message)

    async def _launch(self, phase: str, *, switch: bool, **kwargs: Any) -> None:
        task = self.task
        if task is None or self.rig is None:
            return
        await self.command(
            self.registry.launch, task, phase, self.rig.name,
            control_enabled=self.control_enabled(), switch=switch, **kwargs,
        )

    async def _launch_eval(
        self, switching: bool, policy: str | None, host: str | None, port: int | None,
        auto_key: tuple | None = None, launch: dict | None = None,
    ) -> None:
        """Start an eval. ``auto`` goes to the session as-is: the daemon asks the
        server and picks the profile; what this page shows is only a preview.
        ``launch`` names the rollout profile or one-shot skill and its arguments."""
        if auto_key is not None:
            policy = logic.AUTO_POLICY
        extra = {"launch": launch} if launch is not None else {}
        await self._launch("eval", switch=switching, policy=policy, host=host, port=port, **extra)

    async def _home_pose(self, saving: bool) -> None:
        task = self.task
        if task is None or self.rig is None:
            return
        control_enabled = self.control_enabled()
        if not saving:
            sides = tuple(side for side, enabled in control_enabled.items() if enabled)
            self.home_capture = {"task": task.name, "sides": sides}
            if not await self.command(
                self.registry.launch, task, "home_pose", self.rig.name,
                control_enabled=control_enabled,
            ):
                self.home_capture = None
            return
        capture = self.home_capture or {}
        saved = capture.get("sides") if capture.get("task") == task.name else None
        sides = tuple(saved or (s for s, enabled in control_enabled.items() if enabled))
        try:
            poses = await run.io_bound(logic.record_task_home_pose, task, sides)
        except Exception as exc:  # noqa: BLE001 - keep control active on save failure
            self.fail(f"Could not record home pose: {exc}")
            return
        summary = ", ".join(f"{side} ({len(q)} joints)" for side, q in poses.items())
        if await self.command(
            self.registry.stop_active,
            done=f"Saved home pose to {task.path.name}: {summary}", icon="🏠",
            unreachable=(
                f"Saved home pose to {task.path.name}, but could not stop control. "
                "Use the Stop button before continuing."
            ),
        ):
            self.home_capture = None

    def _build_skill_bar(self) -> None:
        view = self.view
        infos = self._skills_cache
        with stx.container("skill_control_row"):
            cols = stx.columns(logic.CONTROL_ROW_COLUMNS, gap="small", valign="center")
        with cols[0]:
            stx.markdown('<h4 class="dfc-inline-control-label">Replay</h4>')
        if not infos:
            with cols[1]:
                stx.selectbox(
                    [], None, key="skill_sel_empty", placeholder="No replays available",
                    disabled=True,
                    help="Use 🎓 Teach on an episode in Storage to create a replay.",
                )
            return
        by_name = {s.name: s for s in infos}
        with cols[1]:
            stx.selectbox(
                list(by_name), self.skill_name, key="skill_sel_optional",
                placeholder="Select a replay…", clearable=True,
                on_change=lambda v: self._set("skill_name", v),
                help="Taught replays: recorded joint trajectories (files under `skill.root`). "
                "Teach new ones from a replayed episode in the Storage tab.",
            )
        info = by_name.get(self.skill_name)
        if info is None:
            self.skill_rename = self.skill_delete = None
            return
        task = logic.task_for_skill(info, self._tasks)
        launchable = view.state == "viewing" and task is not None
        with cols[2]:
            stx.button(
                "▶ Repeat", key="repeat_launch", kind="primary", disabled=not launchable,
                on_click=lambda _e: self.command(
                    self.registry.launch_skill, info.name, _arms.active_rig() or "",
                    task=task.name,
                ),
                help="Retrace this skill on the live arm(s): move to its start pose, then "
                "replay and record the taught joint trajectory under its source "
                "task. Stop from the status panel.",
            )
        with cols[3]:
            stx.button("✏️", key="skill_ren", help="Rename this replay.",
                       on_click=lambda _e: self._skill_pending(rename=info.name))
        with cols[4]:
            stx.button("🗑️", key="skill_del", help="Delete this replay.",
                       on_click=lambda _e: self._skill_pending(delete=info.name))
        src = info.source or {}
        origin = ""
        if src.get("repo_id") and src.get("episode_index") is not None:
            origin = f" · from `{src['repo_id']}` #{src['episode_index']}"
        stx.caption(
            f"🎓 `{info.name}` · {info.frames} frames · {info.duration_s:.1f}s @ "
            f"{info.fps:g} fps · arms: {', '.join(info.sides)}{origin}"
            + (f" · task `{task.name}`" if task is not None else "")
            + (f" · taught {info.created}" if info.created else "")
        )
        if task is None:
            stx.alert(
                "warning",
                "This skill's source does not match a configured task, so it cannot "
                "be replayed or recorded. Teach it again from that task's Demo view "
                "to attach the task identity.",
                "⚠️",
            )
        renaming = self.skill_rename
        if renaming and renaming in by_name:
            stx.markdown(f"Rename `{renaming}` to:")
            stx.text_input(
                self.skill_rename_text or renaming, key=f"skill_rename_to::{renaming}",
                on_change=lambda v: setattr(self, "skill_rename_text", v),
                help="New file stem (letters, digits, '.', '_', '-'). Refuses a name "
                "that already exists.",
            )
            actions = stx.columns(2)
            with actions[0]:
                stx.button("✓ Rename", kind="primary", on_click=lambda _e: self._rename_skill(renaming))
            with actions[1]:
                stx.button("Cancel", key="skill_ren_cancel",
                           on_click=lambda _e: self._skill_pending())
        pending = self.skill_delete
        if pending and pending in by_name:
            stx.alert("error", f"Delete skill `{pending}`? This cannot be undone.")
            actions = stx.columns(2)
            with actions[0]:
                stx.button("✓ Confirm", kind="primary", on_click=lambda _e: self._delete_skill(pending))
            with actions[1]:
                stx.button("Cancel", on_click=lambda _e: self._skill_pending())

    def _skill_pending(self, rename: str | None = None, delete: str | None = None) -> None:
        self.skill_rename, self.skill_delete = rename, delete
        self.skill_rename_text = rename or ""
        self.update()

    def _rename_skill(self, old: str) -> None:
        new = (self.skill_rename_text or old).strip()
        try:
            _skills.rename(old, new)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the page
            self.fail(f"Rename failed: {exc}")
            return
        self.skill_rename = None
        self.skill_name = new
        self._reload_config(force=True)
        self.toast(f"Renamed `{old}` → `{new}`.", "✏️")
        self.update()

    def _delete_skill(self, name: str) -> None:
        try:
            _skills.delete(name)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"Delete failed: {exc}")
            return
        self.skill_delete = None
        self.skill_name = None
        self._reload_config(force=True)
        self.toast(f"Deleted skill `{name}`.", "🗑️")
        self.update()

    def _ensure_policy_probe(self, key: tuple) -> None:
        if self.policy_info_key != key:
            self.policy_info_key, self.policy_info = key, None
            asyncio.get_running_loop().create_task(self._probe_policy(key))

    def _build_policy_info(self, policy: str, host: str, port: int) -> None:
        self._ensure_policy_probe((policy, host, port))
        info = self.policy_info
        if info is None:
            stx.caption(f":gray[policy → {policy} @ {host}:{port} · checking…]")
            return
        ok = info.reachable and info.compatible
        dot = logic.status_dot(
            "green" if ok else "red",
            "compatible" if ok else "incompatible" if info.reachable else "unavailable",
        )
        transport = "WebSocket" if info.transport == "websocket" else info.transport.upper()
        checkpoint = f" · checkpoint `{info.checkpoint}`" if info.checkpoint else ""
        state = "" if ok else " · incompatible" if info.reachable else " · unavailable"
        with stx.container("policy_server_details"):
            stx.caption(
                f"{dot} **{info.display_type} · {transport}** · `{info.endpoint}`"
                f"{checkpoint}{camera_requirement_label(info)}{state}"
                f"{' · picked automatically' if info.picked_from else ''}",
                help=policy_server_help(info), wide_help=True,
            )

    async def _probe_policy(self, key: tuple) -> None:
        try:
            info = await run.io_bound(inspect_policy_server, *key)
        except Exception:  # noqa: BLE001 - a failed probe reads as "checking"
            log.exception("policy server inspection failed")
            return
        if self.policy_info_key == key:
            self.policy_info = info
            self.update()

    def _build_eval_outcome(self) -> None:
        view = self.view
        if view.state != "eval":
            return
        cache_key = f"{view.run_id}:{view.run_seq}"
        reported = getattr(view, "eval_success", None)
        if reported is not None:
            self.eval_outcome[cache_key] = reported
        selected = self.eval_outcome.get(cache_key)
        with stx.container("eval_outcome_row"):
            stx.caption("Episode outcome · one click labels, stops, and saves this eval")
            success, failure = stx.columns(2, gap="small")
            with success:
                stx.button(
                    "✓ Success" + (" · selected" if selected is True else ""),
                    key="eval_success", kind="primary" if selected is True else "secondary",
                    on_click=lambda _e: self._eval_outcome(cache_key, True),
                    help="Record metrics.success=true, stop the eval, and save its episode.",
                )
            with failure:
                stx.button(
                    "✕ Failure" + (" · selected" if selected is False else ""),
                    key="eval_failure", kind="primary" if selected is False else "secondary",
                    on_click=lambda _e: self._eval_outcome(cache_key, False),
                    help="Record metrics.success=false, stop the eval, and save its episode.",
                )

    async def _eval_outcome(self, cache_key: str, success: bool) -> None:
        if not await self.command(
            self.registry.set_eval_success, success,
            unreachable="Could not reach the session daemon; outcome was not recorded.",
        ):
            return
        self.eval_outcome[cache_key] = success
        await self.command(
            self.registry.stop_active,
            done=f"Eval marked {'success' if success else 'failure'} · saving episode",
            unreachable=(
                "Outcome was recorded, but the session daemon did not accept the "
                "stop request. Use Stop to save the episode."
            ),
        )

    def _review_launch(self) -> str | None:
        """Match the local skill server's launch to this eval, even across quick restarts."""
        view, panel = self.view, self.skill_panel
        if view.state != "eval" or not view.run_id or not panel.base or not panel.status:
            return None
        current = panel.status.get("current")
        if not isinstance(current, dict) or not local_runtime(panel.base, panel.status):
            return None
        if (current.get("run_id") != view.run_id
                or current.get("agent_mode") != "continuous" or current.get("task") != view.task
                or not isinstance(current.get("started"), (float, int)) or view.run_started_ts is None
                or current["started"] < view.run_started_ts):
            return None
        launch = current.get("launch_id")
        return launch if isinstance(launch, str) and LAUNCH_ID.fullmatch(launch) else None

    def _build_run_stop(self) -> None:
        active = self.snap.active
        if active is None:
            return
        stopping = active.status == "stopping"
        if stopping:
            label = (
                "💾 Saving episode…" if active.phase in ("collection", "eval") else "Stopping…"
            )
        else:
            label = "■ Stop [Space / Pedal]"
        launch = self._review_launch() if active.phase == "eval" and not stopping else None
        view = self.view
        with stx.container(key="run_stop_actions" if launch else None, horizontal=bool(launch), align="center"):
            stx.button(
                label, key="collection_stop" if active.phase == "collection" else "run_stop",
                disabled=stopping,
                on_click=lambda _e: self.command(self.registry.stop_active),
                help=(
                    "Stop the active run. An in-progress collection or eval episode is saved; "
                    "video finalization can take a while."
                ),
            )
            if launch:
                stx.button(
                    "Cancel", key="run_cancel", width="content", flex0=True,
                    on_click=lambda _e: self.command(
                        self.registry.cancel_eval, view.run_id, view.run_seq, launch,
                    ),
                    help="Stop and save this episode without sending it to the reviewer.",
                )

    # -- platform controls -----------------------------------------------------------

    def _build_platform_controls(self) -> None:
        rig = self.rig
        with stx.container("sidebar_platform_controls"):
            with stx.container(
                "sidebar_platform_primary_row", horizontal=True, justify="distribute",
                align="center",
            ):
                with stx.container(
                    "rig_status_card", width="content", horizontal=True, justify="right",
                    align="center",
                ):
                    if rig is None:
                        stx.markdown(
                            f"{logic.status_dot('red', 'rig unavailable')} **Rig unavailable**",
                            width="content",
                        )
                    else:
                        stx.markdown(
                            f"🤖 **Rig** · `{rig.name}`", width="content",
                            help=(
                                "Hardware setup from conf/rig — arms, cameras, FACTR leaders, "
                                "and serials. Fixed for this dashboard's lifetime; relaunch with "
                                "`dfc-dashboard --rig <name>` to switch."
                            ),
                        )
                        stx.button(
                            "✏️", key="edit_rig_yaml", width="content", flex0=True,
                            on_click=lambda _e: self._open_editor(rig.path),
                            help=f"Open conf/rig/{rig.path.name} in VSCode on this machine.",
                        )
                with stx.container(
                    "platform_restart_card", width="content", horizontal=True,
                    justify="right", align="center",
                ):
                    stx.button(
                        "⏻", key="restart_platform_from_desktop", width="content", flex0=True,
                        on_click=lambda _e: self._restart_platform(),
                        help=(
                            "Restart the complete Dual Flexiv Platform using the Desktop "
                            "launcher script. This terminates the current dashboard and "
                            "any active run."
                        ),
                    )
            with stx.container():
                self.slots.append(Slot(lambda: self.snap.cluster, self._build_cluster_bar))

    async def _restart_platform(self) -> None:
        try:
            await run.io_bound(logic.restart_platform_from_desktop)
        except Exception as exc:  # noqa: BLE001 - surface launch failures in the UI
            self.fail(str(exc))
        else:
            self.toast("Restarting the complete platform…", "🔄")

    def _build_cluster_bar(self) -> None:
        info = self.snap.cluster
        bus = self.bus
        hosts = bus.cluster_hosts()
        host = bus.active_cluster_host()
        user = bus.active_cluster_user()
        state = info.state if info is not None else "disconnected"
        ssh_host = info.ssh_host if info is not None else host.ssh_host
        dot = {
            "connected": logic.status_dot("green", "connected"),
            "connecting": logic.status_dot("orange", "connecting"),
            "disconnected": logic.status_dot("gray", "disconnected"),
        }.get(state, logic.status_dot("red", "connection error"))
        labels = {item.key: item.label for item in hosts}
        with stx.container(
            "cluster_status_bar", horizontal=True, justify="distribute", align="center"
        ):
            stx.markdown(f"{dot} **User**", width="content")
            stx.selectbox(
                [item.key for item in hosts], host.key, key="training_host", width=180,
                format_func=lambda value: labels.get(value, str(value)),
                on_change=lambda v: self._cluster_select(host=v),
                help="Choose where datasets are staged and policy training executes.",
            )
            stx.selectbox(
                list(host.users), user, key="cluster_user", width=300,
                format_func=lambda value: f"{value}@{ssh_host}",
                on_change=lambda v: self._cluster_select(user=v),
                help="Choose the SSH account used for training and annotations.",
            )
            if info is not None and info.connected:
                stx.button("Disconnect", key="cluster_disconnect", width="content", flex0=True,
                           on_click=lambda _e: self._cluster_action("disconnect"))
            elif state == "connecting":
                stx.button("Waiting for 2FA…", key="cluster_connecting", width="content",
                           flex0=True, disabled=True)
            else:
                stx.button(
                    "Connect", key="cluster_connect", width="content", flex0=True,
                    on_click=lambda _e: self._cluster_action("connect"),
                    help="Open a local SSH login window and keep its authenticated socket.",
                )

    async def _cluster_select(self, host: str | None = None, user: str | None = None) -> None:
        if host is not None:
            self.bus.cluster_host, self.bus.cluster_user = host, None
        if user is not None:
            self.bus.cluster_user = user
        await run.io_bound(self.bus.read_cluster)
        self.snap = dataclasses.replace(self.snap, cluster=self.bus._cluster)
        self.update()

    async def _cluster_action(self, operation: str) -> None:
        manager = self.bus.cluster_manager()
        try:
            result = await run.io_bound(getattr(manager, operation))
        except Exception as exc:  # noqa: BLE001 - keep auth failures visible
            self.fail(f"Training-host connection action failed: {exc}")
            return
        if result.ok:
            self.toast(result.message, "🔐")
        else:
            self.fail(result.message)
        await self._cluster_select()

    # -- session services ---------------------------------------------------------------

    def _sig_services(self) -> tuple:
        view = self.view
        return (view.busy, view.state, view.message)

    def _build_session_services(self) -> None:
        view = self.view
        busy = view.busy
        with stx.container("session_service_controls", border=True):
            stx.markdown("**Session services**")
            stx.caption(
                "Support the teacher before stopping or restarting: torque turns off. "
                "Restart reloads calibration; recording stays off."
            )
            stop, restart = stx.columns(2)
            with stop:
                stx.button(
                    "■ Stop session", key="stop_session_services",
                    disabled=busy or view.state == "down",
                    on_click=lambda _e: self._session_service(restart=False),
                    help="Stop arm, camera, and teacher services. They stay stopped until restarted.",
                )
            with restart:
                stx.button(
                    "↻ Restart session", key="restart_session_services", disabled=busy,
                    on_click=lambda _e: self._session_service(restart=True),
                    help="Reload all configuration and reconnect the current rig in viewing mode.",
                )
            if view.state == "zeroing_force":
                stx.caption("Wait for force sensor zeroing to finish before changing services.")
            elif view.state == "moving_home":
                stx.caption("Wait for Go home to finish or stop it before changing services.")
            elif busy:
                stx.caption("Stop the run and wait for saving to finish before changing services.")
            elif view.state == "down":
                stx.caption(stx.safe(view.message or "Session services are stopped."))

    async def _session_service(self, *, restart: bool) -> None:
        def change() -> bool:
            if not restart:
                return self.registry.stop_session()
            view = self.registry.session_view()
            if view.busy:
                return False
            _arms.reset()
            _cameras.reset()
            _storage.reset()
            _skills.reset()
            _calibration.reset()
            return self.registry.restart_session(_arms.active_rig(), _arms.runtime_is_sim())

        try:
            ok = await run.io_bound(change)
        except Exception as exc:  # noqa: BLE001 - keep lifecycle errors visible
            self.fail(f"Could not change session services: {exc}")
            return
        if ok:
            self._reload_config(force=True)
            self.toast(
                "Session restarted with current configuration."
                if restart else "Session services stopped."
            )
        else:
            self.fail("A run is active or queued. Stop it before changing services.")
        self.bus.refresh()

    # -- status cards ----------------------------------------------------------------------

    def _build_status(self) -> None:
        followers, leaders, cameras = stx.columns(3, gap="small", valign="top")
        for column, title, service, key, section, sig, build, card_key in (
            (followers, "Followers", "followers", "restart_follower_services", "arms",
             self._sig_arm_rows, self._build_arm_rows, None),
            (leaders, "Leaders", "leaders", "restart_factr_services", "factr",
             self._sig_leader_rows, self._build_leader_rows, "factr_status_section"),
            (cameras, "Cameras", "cameras", "restart_camera_services", "cameras",
             self._sig_camera_rows, self._build_camera_rows, None),
        ):
            with column, stx.container(card_key, border=True):
                with stx.container(horizontal=True, justify="left", align="center"):
                    stx.markdown(f"#### {title}", width="content", flex0=True)
                    self.slots.append(Slot(
                        lambda: self.view.busy,
                        lambda service=service, key=key: self._build_restart_button(service, key),
                    ))
                self.slots.append(Slot(
                    lambda section=section: self._section_message(section),
                    lambda section=section: self._build_section_message(section),
                ))
                with stx.container():
                    self.slots.append(Slot(sig, build))

    def _section_message(self, section: str) -> str | None:
        message = self.view.message
        if message and not self._home_status() and logic.service_message_section(message) == section:
            return message
        return None

    def _build_section_message(self, section: str) -> None:
        message = self._section_message(section)
        if message:
            stx.alert("info", stx.safe(message))

    def _build_restart_button(self, service: str, key: str) -> None:
        descriptions = {
            "followers": "Reconnect only the configured follower arm nodes.",
            "leaders": "Gracefully de-energize and restart only the managed FACTR leader services.",
            "cameras": "Kill and respawn only the configured camera nodes.",
        }
        stx.button(
            "↻", key=key, width="content", flex0=True, disabled=self.view.busy,
            on_click=lambda _e: self._restart_service(service),
            help=descriptions[service] + " Disabled while a run is active.",
        )

    async def _restart_service(self, service: str) -> None:
        try:
            ok, message = await run.io_bound(logic.restart_service_group, self.registry, service)
        except Exception as exc:  # noqa: BLE001 - surface config/daemon failures
            self.fail(f"Could not restart {service}: {exc}")
            return
        if ok:
            self.toast(message, "🔄")
        else:
            self.fail(message)
        self.bus.refresh()

    def _sig_arm_rows(self) -> tuple:
        health = self.snap.health
        return (health.arm_error, health.arms, self.view.busy)

    def _build_arm_rows(self) -> None:
        health = self.snap.health
        if health.arm_error:
            stx.alert("warning", stx.safe(health.arm_error), "🛠️")
            return
        busy = self.view.busy
        for status in health.arms:
            side = status.info.side
            cells = stx.columns([5, 1], valign="center")
            with cells[0]:
                stx.markdown(logic.arm_row_markdown(status))
            with cells[1]:
                stx.button(
                    "↻", key=f"arm_reconnect::{side}", width="content", disabled=busy,
                    on_click=lambda _e, side=side: self.command(
                        self.registry.reconnect_arm, side,
                        done=f"Reconnecting arm {side}…", icon="🔁",
                        unreachable="Session daemon not reachable.",
                    ),
                    help=f"Reconnect the {side} arm now: replace its node for a "
                    "fresh RDK connection — back to IDLE telemetry, never "
                    "auto-controlled. Disabled while a run is active.",
                )

    def _sig_leader_rows(self) -> tuple:
        health = self.snap.health
        info = self.view.factr_servers or {}
        units = info.get("units") or {}
        return (
            health.leader_error, info.get("state"),
            tuple(
                (leader.side, leader.status, str(leader.poll.get("state") or ""),
                 units.get(f"teleop:{leader.side}"), units.get("api"))
                for leader in health.leaders
            ),
        )

    def _build_leader_rows(self) -> None:
        health = self.snap.health
        if health.leader_error:
            stx.alert("warning", stx.safe(health.leader_error), "🛠️")
            return
        if not health.leaders:
            stx.caption(":gray[No teleop leaders configured.]")
            return
        info = self.view.factr_servers or {}
        logs = info.get("logs") or {}
        units = info.get("units") or {}
        for leader in health.leaders:
            with stx.container(horizontal=True, align="center"):
                stx.markdown(
                    logic.leader_row_markdown(
                        leader.status, leader.poll, info.get("state"),
                        units.get(f"teleop:{leader.side}"), units.get("api"),
                    ),
                    width="content",
                )
                with stx.popover("Logs"):
                    path = logs.get(f"teleop:{leader.side}")
                    tail = _factr_srv.tail_lines(path)[-100:] if path else []
                    with stx.container(height=320, border=True):
                        if tail:
                            stx.code("\n".join(tail))
                        else:
                            stx.caption(":gray[No log output available.]")

    def _sig_camera_rows(self) -> tuple:
        return (self.snap.health.camera_error, self.snap.health.cameras)

    def _build_camera_rows(self) -> None:
        health = self.snap.health
        if health.camera_error:
            stx.alert("warning", stx.safe(health.camera_error), "🛠️")
            return
        if not health.cameras:
            stx.caption(":gray[No cameras configured.]")
            return
        for status in health.cameras:
            stx.markdown(logic.camera_row_markdown(status))

    # -- mode status -------------------------------------------------------------------------

    def _sig_mode_status(self) -> tuple:
        view = self.view
        active = self.snap.active
        collection = self.snap.collection
        message = view.message if view.message and logic.service_message_section(view.message) is None else None
        return (
            view.state, message, None if not view.pending else tuple(sorted(
                (k, str(v)) for k, v in view.pending.items() if k in ("phase", "after_success_run_seq")
            )),
            view.cameras_down, view.arms_down,
            None if active is None else dataclasses.astuple(active),
            None if collection is None else (collection.state, collection.detail),
            len(self.snap.history),
        )

    def _build_mode_status(self) -> None:
        view = self.view
        with stx.container():
            self._build_run_status()
        history = self.snap.history
        if history:
            with stx.expander(f"History ({len(history)})"):
                for record in reversed(history):
                    stx.text(
                        f"{record.started_wall}  {record.phase:<10} "
                        f"{record.task:<14} {record.status}"
                    )
        del view

    def _build_run_status(self) -> None:
        view = self.view
        if view.state == "moving_home":
            return
        if (view.message and not self._home_status() and view.message != (view.force_zero or {}).get("message")
                and logic.service_message_section(view.message) is None):
            stx.alert("warning", stx.safe(view.message), "⚠️")
        if view.pending:
            pending_phase = view.pending.get("phase") or "?"
            if view.pending.get("after_success_run_seq") is not None:
                stx.alert(
                    "info",
                    f"↺ Reset in progress — **{pending_phase}** starts automatically "
                    "after a successful reset. Stop or failure cancels it.",
                    "⏳",
                )
            else:
                stx.alert(
                    "info",
                    f"⇄ Switching to **{pending_phase}** — the current run is "
                    "stopping / the arms are winding down; the new run starts automatically.",
                    "⏳",
                )
        active = self.snap.active
        if active is None:
            if view.state == "viewing":
                stx.alert("info", "**Viewing** — arms live, read-only. Pick a task and launch.", "👁")
                if view.cameras_down:
                    stx.alert(
                        "warning",
                        "Unavailable cameras **" + ", ".join(view.cameras_down) + "**. "
                        "Retrying automatically. New runs record available views separately. "
                        "Policies that need a missing view may fail.",
                        "📷",
                    )
                    for name in view.cameras_down:
                        stx.button(
                            f"↻ Retry {name} now", key=f"cam_retry::{name}", width="content",
                            on_click=lambda _e, name=name: self.command(
                                self.registry.respawn_camera, name,
                                done=f"Respawning {name}…", icon="🔁",
                                unreachable="Session daemon not reachable.",
                            ),
                            help="Kill + respawn this camera node immediately (e.g. right "
                            "after a replug), instead of waiting out the automatic retry pacing.",
                        )
                if view.arms_down:
                    stx.alert(
                        "warning",
                        "Waiting on arm(s): **" + ", ".join(view.arms_down) + "** — "
                        "reconnected automatically (back to read-only telemetry; "
                        "never auto-controlled); launches are disabled until the "
                        "arm publishes again." + _last_seen_note(view.arms_down),
                        "🦾",
                    )
            elif view.state == "zeroing_force":
                stx.alert("info", "Zeroing both force sensors. Keep both arms free of contact.")
            elif view.state == "starting":
                stx.alert("info", "⏳ Session starting — arms and cameras coming up…")
            else:
                stx.alert("error", "Session daemon is not running.", "🛑")
                tail = self.bus.manager.log_tail()
                if tail:
                    with stx.expander("Session daemon log (tail)"):
                        stx.code(tail)
            return
        stx.alert("success", f"**{active.phase.upper()}** · {active.task} · rig `{active.rig}`")
        stx.caption(f"run `{active.run_id}` · started {active.started_wall}")
        cs = self.snap.collection
        if cs is not None:
            if cs.state == "running":
                stx.caption(f"{logic.status_dot('red', 'recording')} {stx.safe(cs.detail)}")
            elif cs.state == "saving":
                stx.alert("warning", stx.safe(cs.detail), "💾")
            elif cs.state == "exited-ok":
                stx.caption(f"✅ {stx.safe(cs.detail)}")
            else:
                stx.alert("error", stx.safe(cs.detail), "⚠️")
                if getattr(cs, "error_tail", None):
                    with stx.expander("Recording log (tail)"):
                        stx.code(cs.error_tail)

    # -- updates -----------------------------------------------------------------------------

    def on_snapshot(self, snapshot: Snapshot) -> None:
        self.snap = snapshot
        self.update()

    def update(self) -> None:
        if self.root is None:
            return
        with self.root:
            self.mode_css.set(self._mode_css())
            # A rebuild may register nested slots; iterate over a copy and drop
            # slots whose wrapper was removed by a parent rebuild.
            for slot in list(self.slots):
                if slot.element.is_deleted:
                    self.slots.remove(slot)
                    continue
                slot.update()
            if self.content is not None:
                self.content.on_snapshot()

    def on_alert(self, alert: dict) -> None:
        """A finished run, surfaced once: a toast, or a log dialog on failure."""
        with self.root:
            kind = alert.get("kind")
            if kind == "info":
                stx.toast(alert["detail"], "✅")
                return
            if kind == "warning":
                stx.toast(alert["detail"], "⚠️", long=True)
                return
            phase = str(alert.get("phase") or "run").replace("_", " ").title()
            title = f"Skill run failed · {alert['skill']}" if alert.get("skill") else f"{phase} failed"
            with ui.dialog() as dialog, stx.dialog(title, "🚨", dialog.close, large=True):
                stx.alert("error", stx.safe(alert["detail"]), "⚠️")
                tail = alert.get("tail")
                if tail:
                    stx.caption("Recording-system log (newest lines at the bottom)")
                    stx.code(tail, height=520, wrap=True)
                stx.button("Close", key="run_alert_close", on_click=dialog.close)
            dialog.open()
