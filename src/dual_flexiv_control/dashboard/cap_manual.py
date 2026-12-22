"""Who drives the rollout, at the top of the Agent Manager's Skill library tab: the agent switch and the operator's skill runs.

The switch is ``agent_loop``'s file in this machine's runtime folder; the
control service follows it while a rollout runs. With the agent out, **Run
skill** selects one offered skill on the rollout's decision channel. The skill
runs as its own program under the control service's gates, with no agent.
"""

from __future__ import annotations

import threading
from pathlib import Path

from nicegui import ui

from .. import agent_loop
from . import stx
from .cap_library import local_runtime

_lock = threading.Lock()
#: One operator run per skill server, whichever browser page started it.
_jobs: dict[str, dict] = {}


def _work(job: dict, socket: Path) -> None:
    skill = job["skill"]
    try:
        message = f"{skill}: " + agent_loop.run_skill(
            socket, job["launch_id"], skill, started=lambda: job.update(state="running"))
    except ConnectionError:
        message = (f"Could not run {skill}: the rollout ended or another agent holds its "
                   "decision channel")
    except Exception as exc:  # noqa: BLE001 - one line for the operator
        message = f"Could not run {skill}: {exc}"
    job.update(state="done", message=message[:400])


def start(base: str, runtime_dir: str, launch_id: str, skill: str) -> bool:
    """Begin one operator run for this server; False when one is already going."""
    with _lock:
        if (_jobs.get(base) or {}).get("state") in ("starting", "running"):
            return False
        job = _jobs[base] = {"skill": skill, "launch_id": launch_id, "state": "starting", "message": ""}
    threading.Thread(target=_work, args=(job, Path(runtime_dir) / "agent" / "agent.sock"),
                     name="dfc-operator-skill", daemon=True).start()
    return True


def controls(status: dict, agent_on: bool | None, job: dict | None, choice: str | None) -> tuple[bool, str]:
    """``(Run skill is allowed, the line under the controls)`` for this status."""
    busy = (job or {}).get("state") in ("starting", "running")
    current = status.get("current")
    agent = status.get("agent") or {}
    rollout = (current or {}).get("rollout") or {}
    if busy and (not current or current.get("launch_id") != job["launch_id"]):
        busy = False  # The rollout it belonged to is over; its thread is finishing.
    if busy:
        verb = "Starting" if job["state"] == "starting" else "Running"
        return False, f"{verb} {job['skill']} with no agent. Stop on the dashboard ends the rollout."
    done = job["message"] + " · " if job and job["state"] == "done" and job["message"] else ""
    if agent_on is None:
        return False, "The agent switch file is unreadable. Set the switch again."
    if not current:
        return False, done + ("No active run. Press ▶ Run on the dashboard to start one. "
                              + ("The agent attaches when it holds." if agent_on else
                                 "It holds until you run a skill here."))
    if agent_on:
        return False, done + "The agent chooses the skills. Switch it off to run one yourself."
    if agent.get("attached"):
        return False, done + f"{agent.get('model') or 'An agent'} is still attached."
    if rollout.get("state") != "holding":
        return False, done + "Waiting for the rollout to hold."
    if not rollout.get("skills"):
        who = (status.get("agent_profile") or {}).get("name")
        return False, done + (
            f"Holding, but this rollout offers no skills: {'profile ' + who if who else 'this runtime'} has none "
            f"saved for {current.get('profile')}. Stop it, make the profile that has them active, and Run again.")
    if not choice:
        return False, done + "Holding. Choose a skill to run."
    return True, done + "Holding. Run starts the chosen skill with no agent."


class ManualView:
    def __init__(self, base: str) -> None:
        self.base = base
        self.status: dict = {}
        self._setting = False
        with stx.el("div", "cap-card cap-manual") as self.card:
            self.switch = ui.switch("Agent in the loop", on_change=self._switch).props("dense")
            self.select = ui.select([], label="Skill", with_input=True,
                                    on_change=lambda _e: self._refresh()) \
                .props("dense outlined options-dense").classes("cap-manual-skill")
            self.button = ui.button("Run skill", icon="play_arrow", on_click=self._run) \
                .props("unelevated no-caps")
            self.note = ui.label().classes("cap-muted cap-manual-note")
        self.card.set_visibility(False)

    def _agent_on(self) -> bool | None:
        try:
            return agent_loop.enabled(self.status["runtime_dir"])
        except ValueError:
            return None

    def _switch(self, event) -> None:
        if self._setting or not local_runtime(self.base, self.status):
            return
        try:
            agent_loop.switch(self.status["runtime_dir"], bool(event.value))
        except (OSError, ValueError) as exc:
            ui.notify(f"Could not set the agent switch: {exc}", type="negative")
        self._refresh()

    def _run(self) -> None:
        status, skill = self.status, self.select.value
        allowed, _ = controls(status, self._agent_on(), _jobs.get(self.base), skill)
        if not allowed or not local_runtime(self.base, status):
            return
        if not start(self.base, status["runtime_dir"], status["current"]["launch_id"], skill):
            ui.notify("A skill is already running", type="warning")
        self._refresh()

    def update(self, status: dict, *, shown: bool = True) -> None:
        self.status = status
        self.card.set_visibility(shown and local_runtime(self.base, status))
        self._refresh()

    def _refresh(self) -> None:
        status = self.status
        if not local_runtime(self.base, status):
            return
        on, job = self._agent_on(), _jobs.get(self.base)
        current = status.get("current")
        if current:
            offered = list((current.get("rollout") or {}).get("skills") or [])
        else:
            # Nothing runs yet: the active agent profile's saved skills, so one can be chosen ahead of ▶ Run.
            offered = sorted({name for skills in (status.get("saved_skills") or {}).values() for name in skills})
        if self.select.options != offered:
            self.select.set_options(offered, value=self.select.value if self.select.value in offered else None)
        allowed, note = controls(status, on, job, self.select.value)
        busy = "Running" in note[:8] or "Starting" in note[:8]
        self._setting = True
        try:
            self.switch.set_value(bool(on))
        finally:
            self._setting = False
        self.switch.set_enabled(not busy)
        self.select.set_enabled(bool(offered) and not busy)
        self.button.set_enabled(allowed)
        self.note.set_text(note)
