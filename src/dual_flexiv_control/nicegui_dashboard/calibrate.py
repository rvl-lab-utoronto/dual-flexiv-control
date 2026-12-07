"""The Calibrate control pane: measure a FACTR leader's convention.

A port of ``dashboard/app.py::_render_calibration_controls``. All the logic
(reference poses, leader reads, the least-squares solve, the YAML writer) is
``dashboard/calibration.py``; this module only lays the widgets out the way
Streamlit does and keeps the in-progress values per page, as ``session_state``
did.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING
from typing import Any

from nicegui import run

from dual_flexiv_control.dashboard import arms as _arms
from dual_flexiv_control.dashboard import calibration as _calibration

from . import stx

if TYPE_CHECKING:
    from .page import DashboardPage

log = logging.getLogger(__name__)


def _viewer():
    """The in-process Viser service, if this dashboard started one."""
    try:
        from dual_flexiv_control.viser.service import service_if_started

        return service_if_started()
    except Exception:  # noqa: BLE001 - display-only overlay
        log.debug("viser service unavailable", exc_info=True)
        return None


def clear_targets() -> None:
    """Hide the purple reference-pose ghost from the shared viewer."""
    service = _viewer()
    if service is not None:
        try:
            service.clear_calibration_targets()
        except Exception:  # noqa: BLE001 - display-only overlay
            log.debug("could not clear calibration targets", exc_info=True)


def show_target(side: str, q_deg) -> None:
    service = _viewer()
    if service is not None:
        try:
            service.show_calibration_target(side, [math.radians(v) for v in q_deg])
        except Exception:  # noqa: BLE001 - display-only overlay
            log.debug("could not show the calibration target", exc_info=True)


class CalibratePanel:
    """In-progress calibration of one page, and the widgets that edit it."""

    def __init__(self, page: DashboardPage) -> None:
        self.page = page
        self.rev = 0  # bumped by every action: the pane rebuilds, like a rerun
        self.side: str | None = None
        self._state: dict[str, Any] = {}
        #: One-render messages, keyed by where Streamlit would have emitted them.
        self._notes: dict[str, tuple[str, str]] = {}
        self._open: dict[str, bool] = {}

    # -- per-page values (Streamlit's session_state keys) ---------------------------

    def _get(self, name: str, side: str, default):
        key = f"{name}::{side}"
        if key not in self._state:
            self._state[key] = default()
        return self._state[key]

    def offsets(self, side: str) -> list[float]:
        return self._get("calib_offsets", side, lambda: _calibration.initial_offsets(side))

    def flips(self, side: str) -> set[int]:
        return self._get(
            "calib_flips", side,
            lambda: set(_calibration.current_convention(side).sign_flip_joints),
        )

    def gripper(self, side: str) -> tuple[float | None, float | None]:
        conv = None

        def seed(attr: str):
            nonlocal conv
            conv = conv or _calibration.current_convention(side)
            return getattr(conv, attr)

        return (
            self._get("calib_grip_open", side, lambda: seed("gripper_open")),
            self._get("calib_grip_closed", side, lambda: seed("gripper_closed")),
        )

    def done(self, side: str) -> dict[int, float]:
        return self._get("calib_done", side, dict)

    def samples(self, side: str) -> dict[str, list[float]]:
        return self._get("calib_samples", side, dict)

    def fit(self, side: str):
        return self._state.get(f"calib_fit::{side}")

    # -- plumbing ---------------------------------------------------------------------

    def refresh(self) -> None:
        self.rev += 1
        self.page.update()

    def _begin(self) -> None:
        self._notes = {}

    def _note(self, slot: str) -> None:
        note = self._notes.get(slot)
        if note is not None:
            kind, text = note
            stx.alert(kind, text, "🛑" if kind == "error" else None)

    def _expander(self, name: str, label: str):
        return stx.expander(
            label, expanded=self._open.get(name, False),
            on_toggle=lambda is_open: self._open.__setitem__(name, is_open),
        )

    # -- actions ----------------------------------------------------------------------

    async def _capture_pose(self, side: str, pose_name: str) -> None:
        self._begin()
        try:
            self.samples(side)[pose_name] = await run.io_bound(
                _calibration.read_leader_arm_deg, side
            )
        except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
            self._notes["pose"] = ("error", f"Could not read the {side} leader: {stx.safe(exc)}")
        self.refresh()

    def _solve(self, side: str) -> None:
        self._begin()
        try:
            fit = _calibration.solve_pose_samples(side, self.samples(side))
            self._state[f"calib_offsets::{side}"] = [round(v, 2) for v in fit.offsets_deg]
            self._state[f"calib_flips::{side}"] = set(fit.sign_flip_joints)
            self._state[f"calib_fit::{side}"] = fit
        except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
            self._notes["pose"] = ("error", f"Solve failed: {stx.safe(exc)}")
        self.refresh()

    def _clear_samples(self, side: str) -> None:
        self._begin()
        self._state[f"calib_samples::{side}"] = {}
        self._state.pop(f"calib_fit::{side}", None)
        self.refresh()

    async def _capture_joint(self, side: str, joint: int) -> None:
        self._begin()
        try:
            cap = await run.io_bound(_calibration.capture_joint, side, joint)
            self.offsets(side)[joint] = cap.offset_deg
            self.done(side)[joint] = cap.captured_deg
        except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
            self._notes[f"joint{joint}"] = (
                "error", f"Could not read the {side} leader: {stx.safe(exc)}"
            )
        self.refresh()

    def _flip_joint(self, side: str, joint: int) -> None:
        self._begin()
        flips = self.flips(side)
        flips.discard(joint) if joint in flips else flips.add(joint)
        self.refresh()

    async def _record_gripper(self, side: str, which: str) -> None:
        self._begin()
        try:
            self._state[f"calib_grip_{which}::{side}"] = await run.io_bound(
                _calibration.read_gripper, side
            )
        except Exception as exc:  # noqa: BLE001 - surface, don't crash the page
            self._notes[f"grip_{which}"] = (
                "error", f"Could not read the {side} gripper: {stx.safe(exc)}"
            )
        self.refresh()

    def _reset(self, side: str) -> None:
        self._begin()
        conv = _calibration.current_convention(side)
        self._state[f"calib_offsets::{side}"] = _calibration.initial_offsets(side)
        self._state[f"calib_flips::{side}"] = set(conv.sign_flip_joints)
        self._state[f"calib_grip_open::{side}"] = conv.gripper_open
        self._state[f"calib_grip_closed::{side}"] = conv.gripper_closed
        self._state[f"calib_done::{side}"] = {}
        self._state[f"calib_samples::{side}"] = {}
        self._state.pop(f"calib_fit::{side}", None)
        self.refresh()

    async def _save(self, side: str) -> None:
        self._begin()
        grip_open, grip_closed = self.gripper(side)
        try:
            path = await run.io_bound(
                lambda: _calibration.apply_to_leader(
                    side, self.offsets(side), sorted(self.flips(side)),
                    gripper_open=grip_open, gripper_closed=grip_closed,
                )
            )
            _arms.reset()
            _calibration.reset()
            self._notes["save"] = (
                "success", f"Saved the complete `leaders.{side}` calibration to `{path}`."
            )
        except Exception as exc:  # noqa: BLE001 - surface write/validation errors
            self._notes["save"] = ("error", f"Could not save calibration: {stx.safe(exc)}")
        self.refresh()

    def _set_side(self, side: str) -> None:
        self._begin()
        self.side = side
        self.refresh()

    def _set_pose(self, side: str, name: str) -> None:
        self._begin()
        self._state[f"calib_pose::{side}"] = name
        self.refresh()

    # -- layout -----------------------------------------------------------------------

    def build(self) -> None:
        sides = _calibration.configured_leader_sides()
        if not sides:
            clear_targets()
            stx.alert(
                "info", "No FACTR leader is configured for the active rig — nothing to calibrate."
            )
            return
        if _arms.runtime_is_sim():
            stx.alert(
                "warning",
                "`runtime.sim` is on — leader positions are a synthetic sinusoid, so "
                "captured offsets are meaningless. Calibrate against real hardware.",
                "⚠️",
            )
        if self.side not in sides:
            self.side = sides[0]
        if len(sides) > 1:
            stx.selectbox(
                sides, self.side, key="calib_side", label="Leader to calibrate",
                format_func=str.capitalize, on_change=self._set_side,
            )
        side = self.side
        offsets = self.offsets(side)
        flips = self.flips(side)
        grip_open, grip_closed = self.gripper(side)
        done = self.done(side)
        poses = _calibration.reference_poses(side)
        samples = self.samples(side)
        with stx.container():
            stx.caption(
                "Move the leader into each reference pose described below, "
                "**Capture** it, then **Solve** for offsets + sign flips. "
                f"**{len(samples)}/{len(poses)}** poses captured."
            )
            names = [p.name for p in poses]
            selected = self._state.get(f"calib_pose::{side}")
            if selected not in names:
                selected = names[0]
            stx.radio(
                names, selected, key=f"calib_pose::{side}", label="Reference pose",
                format_func=lambda n: ("✅ " if n in samples else "⬜ ") + n,
                on_change=lambda name: self._set_pose(side, name),
            )
            pose = poses[names.index(selected)]
            stx.caption(pose.hint)
            stx.caption(
                "targets: " + " · ".join(f"J{i}`{v:+.0f}°`" for i, v in enumerate(pose.q_deg))
            )
            show_target(side, pose.q_deg)
            b0, b1, b2 = stx.columns([1, 1, 1])
            with b0:
                stx.button(
                    "📸 Capture", key=f"calib_pcap::{side}",
                    help=f"Record the leader while it holds “{pose.name}”.",
                    on_click=lambda _e: self._capture_pose(side, pose.name),
                )
            self._note("pose")
            with b1:
                stx.button(
                    "🧮 Solve", key=f"calib_solve::{side}", disabled=len(samples) < 2,
                    help="Fit offsets AND sign flips to the captured samples (needs 2+ "
                    "poses; capturing all of them gives every joint sign coverage).",
                    on_click=lambda _e: self._solve(side),
                )
            with b2:
                stx.button(
                    "🗑 Clear", key=f"calib_pclear::{side}",
                    help="Drop the captured pose samples (keeps the current offsets/flips).",
                    on_click=lambda _e: self._clear_samples(side),
                )

            fit = self.fit(side)
            if fit is not None:
                rows = [f"Solved from **{fit.n_samples}** poses:", ""]
                for j, (off, res) in enumerate(
                    zip(fit.offsets_deg, fit.residuals_deg, strict=False)
                ):
                    warn = res > _calibration.RESIDUAL_WARN_DEG
                    rows.append(
                        ("⚠️" if warn else "✅") + f" **J{j}** offset `{off:+.2f}°`"
                        + (" · ↔" if j in fit.sign_flip_joints else "")
                        + f" · rms `{res:.2f}°`"
                        + (" · sign kept from config" if j in fit.ambiguous_joints else "")
                    )
                stx.markdown("  \n".join(rows))
                if any(r > _calibration.RESIDUAL_WARN_DEG for r in fit.residuals_deg):
                    stx.alert(
                        "warning",
                        "High residual on a flagged joint — one of its poses was likely "
                        "mis-struck. Re-capture that pose and solve again.",
                        "⚠️",
                    )

            with self._expander("fine", "Per-joint fine-tune (straighten one link at a time)"):
                stx.caption(
                    "Straighten one link at a time: **Capture** its offset, **Flip** its sign "
                    "if its mapped direction is inverted. "
                    f"**{len(done)}/{len(offsets)}** joints captured."
                )
                for j in range(len(offsets)):
                    c0, c1, c2 = stx.columns([3, 1, 1])
                    captured = j in done
                    flipped = j in flips
                    with c0:
                        stx.markdown(
                            f"{'✅' if captured else '⬜'} **J{j}** · offset `{offsets[j]:+.2f}°`"
                            + (" · ↔" if flipped else "")
                            + (f" · straight@`{done[j]:+.2f}°`" if captured else "")
                        )
                    with c1:
                        stx.button(
                            "📸", key=f"calib_cap::{side}::{j}", help=f"Capture J{j} offset",
                            on_click=lambda _e, j=j: self._capture_joint(side, j),
                        )
                    self._note(f"joint{j}")
                    with c2:
                        stx.button(
                            "↔", key=f"calib_flip::{side}::{j}",
                            kind="primary" if flipped else "secondary",
                            help=f"Toggle sign flip for J{j}",
                            on_click=lambda _e, j=j: self._flip_joint(side, j),
                        )

            stx.divider()
            stx.markdown("**Gripper** — record the raw trigger reading at each extreme:")
            g0, g1 = stx.columns(2)
            with g0:
                stx.button(
                    "📗 Record open", key=f"calib_gopen::{side}",
                    help="Capture the raw gripper value at the FULLY OPEN trigger (maps to 0.0).",
                    on_click=lambda _e: self._record_gripper(side, "open"),
                )
            self._note("grip_open")
            with g1:
                stx.button(
                    "📕 Record closed", key=f"calib_gclosed::{side}",
                    help="Capture the raw gripper value at the FULLY CLOSED trigger "
                    "(maps to 1.0).",
                    on_click=lambda _e: self._record_gripper(side, "closed"),
                )
            self._note("grip_closed")
            o_txt = f"`{grip_open:+.4f}`" if grip_open is not None else "—"
            c_txt = f"`{grip_closed:+.4f}`" if grip_closed is not None else "—"
            stx.caption(f"open {o_txt} · closed {c_txt} rad (raw servo)")
            preview = _calibration.gripper_preview(grip_open, grip_closed)
            if preview:
                stx.caption(
                    "normalizes: " + " · ".join(f"{lab}→{frac:.2f}" for lab, _raw, frac in preview)
                )
            elif grip_open is not None and grip_closed is not None:
                stx.caption("⚠️ open and closed are equal — move the trigger between captures.")

            stx.divider()
            stx.button(
                "↺ Reset to config", key=f"calib_reset::{side}", width="content",
                on_click=lambda _e: self._reset(side),
            )

            flips_sorted = sorted(flips)
            stx.alert(
                "info",
                "Calibration is DFC leader-owned. Save writes directly to the active "
                "`conf/factr/*.yaml`; reset services afterward to relaunch FACTR with it.",
            )
            stx.button(
                "💾 Save complete leader calibration", key=f"calib_save::{side}",
                kind="primary", disabled=fit is None, width="content",
                on_click=lambda _e: self._save(side),
            )
            self._note("save")
            with self._expander("yaml", "Preview / copy the config"):
                stx.code(
                    _calibration.format_yaml(side, offsets, flips_sorted, grip_open, grip_closed),
                    language="yaml",
                )
