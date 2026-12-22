"""Who drives the rollout, at the top of the Agent Manager's Skill library tab: the agent switch and the operator's skill runs.

The switch is ``agent_loop``'s file in this machine's runtime folder; the
control service follows it while a rollout runs. With the agent out, **Run
skill** selects one offered skill on the rollout's decision channel. The skill
runs as its own program under the control service's gates, with no agent.
**Stop skill** ends the running skill at its next step and leaves the rollout
holding; the dashboard's Stop still ends the rollout. **Refresh skills** has a
holding rollout read the skill bank again, so a skill saved after the rollout
began runs at its new revision.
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
            socket, job["launch_id"], skill,
            started=lambda session: job.update(state="running", session=session))
    except ConnectionError:
        message = (f"Could not run {skill}: the rollout ended or another agent holds its "
                   "decision channel")
    except Exception as exc:  # noqa: BLE001 - one line for the operator
        message = f"Could not run {skill}: {exc}"
    job.update(state="done", message=message[:400], session=None)


def can_refresh(status: dict, agent_on: bool | None, job: dict | None) -> bool:
    """Refresh skills reaches the rollout: it holds, and nobody (agent or our own run) is on its channel."""
    current = status.get("current") or {}
    if (current.get("rollout") or {}).get("state") != "holding":
        return False
    if (job or {}).get("state") in ("starting", "running", "refreshing"):
        return False
    return agent_on is False and not (status.get("agent") or {}).get("attached")


def revisions(status: dict) -> str:
    """The saved skills the current rollout holds and at which revision: ``build r2, sweep r1``."""
    designs = (status.get("current") or {}).get("designs") or {}
    return ", ".join(f"{name} r{info.get('revision')}" for name, info in sorted(designs.items()))


def held(status: dict) -> dict:
    """``{name: revision}`` of the saved skills the current rollout holds."""
    designs = (status.get("current") or {}).get("designs") or {}
    return {name: info.get("revision") for name, info in designs.items()}


def reread_note(before: dict, after: dict) -> str:
    """What a re-read of the bank found, so a press that changes nothing still answers."""
    def names(skills):
        return ", ".join(f"{name} r{skills[name]}" for name in sorted(skills))

    changed = [f"{name} r{before[name]} → r{after[name]}" for name in sorted(after)
               if name in before and before[name] != after[name]]
    new = {name: after[name] for name in after if name not in before}
    gone = sorted(name for name in before if name not in after)
    if not (changed or new or gone):
        return ("Bank read again: nothing new since " + names(after) + "." if after
                else "Bank read again: it holds no saved skill for this task.")
    parts = changed + ([f"new {names(new)}"] if new else []) + ([f"gone {', '.join(gone)}"] if gone else [])
    return "Bank read again: " + "; ".join(parts) + "."


def idle_note(status: dict) -> str:
    """The answer to Refresh skills while no rollout runs: what the bank holds, task by task."""
    saved = "; ".join(f"{task}: " + ", ".join(f"{name} r{info.get('revision')}" for name, info in sorted(skills.items()))
                      for task, skills in sorted((status.get("saved_skills") or {}).items()))
    return ("No rollout is holding. The list here already follows the bank"
            + (f", which holds {saved}." if saved else ", which holds no saved skill."))


def _reread(job: dict, socket: Path) -> None:
    try:
        message = reread_note(job["held"], agent_loop.refresh_skills(socket, job["launch_id"]))
    except ConnectionError:
        message = "Could not refresh: the rollout ended or another agent holds its decision channel"
    except TimeoutError:
        message = "Could not refresh: the rollout made no offer in time"
    except Exception as exc:  # noqa: BLE001 - one line for the operator
        message = f"Could not refresh: {exc}"
    job.update(state="done", message=message[:400])


def refresh(base: str, runtime_dir: str, launch_id: str, before: dict) -> bool:
    """Begin one re-read for this server; False while a run or another re-read is going.

    ``before`` is what the rollout held when the button was pressed (:func:`held`).
    """
    with _lock:
        if (_jobs.get(base) or {}).get("state") in ("starting", "running", "refreshing"):
            return False
        job = _jobs[base] = {"skill": None, "launch_id": launch_id, "state": "refreshing", "message": "",
                             "held": dict(before)}
    threading.Thread(target=_reread, args=(job, Path(runtime_dir) / "agent" / "agent.sock"),
                     name="dfc-operator-refresh", daemon=True).start()
    return True


def can_stop(status: dict, agent_on: bool | None, job: dict | None) -> bool:
    """Stop skill reaches the rollout: a skill runs, and it is ours or nobody is attached to it."""
    current = status.get("current") or {}
    if (current.get("rollout") or {}).get("state") != "running":
        return False
    if job and job.get("session") is not None and job["launch_id"] == current.get("launch_id"):
        return True
    return agent_on is False and not (status.get("agent") or {}).get("attached")


def stop(base: str, runtime_dir: str, launch_id: str) -> None:
    """Stop the running skill; the rollout holds. Through our own session when we started the skill."""
    job = _jobs.get(base) or {}
    session = job.get("session")
    if session is not None and job.get("launch_id") == launch_id:
        session.interrupt()
        return
    socket = Path(runtime_dir) / "agent" / "agent.sock"
    threading.Thread(target=_stop_unattached, args=(socket, launch_id),
                     name="dfc-operator-stop", daemon=True).start()


def _stop_unattached(socket: Path, launch_id: str) -> None:
    try:
        agent_loop.stop_skill(socket, launch_id)
    except Exception:  # noqa: BLE001 - the page shows whether the skill is still running
        pass


def start(base: str, runtime_dir: str, launch_id: str, skill: str) -> bool:
    """Begin one operator run for this server; False when one is already going."""
    with _lock:
        if (_jobs.get(base) or {}).get("state") in ("starting", "running", "refreshing"):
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
        return False, (f"{verb} {job['skill']} with no agent. Stop skill holds the arms here; "
                       "Stop on the dashboard ends the rollout.")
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
            self.stop = ui.button("Stop skill", icon="stop", on_click=self._stop, color="negative") \
                .props("unelevated no-caps")
            self.reread = ui.button("Refresh skills", icon="sync", on_click=self._reread) \
                .props("outline no-caps").tooltip(
                    "Read the skill bank again, so a skill saved after this rollout began runs at its new revision")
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

    def _reread(self) -> None:
        status = self.status
        if not local_runtime(self.base, status):
            return
        if not status.get("current"):
            # Nothing runs: the list above is the bank as the server reads it at every poll.
            ui.notify(idle_note(status))
            return
        if not can_refresh(status, self._agent_on(), _jobs.get(self.base)):
            return
        if not refresh(self.base, status["runtime_dir"], status["current"]["launch_id"], held(status)):
            ui.notify("A skill is already running", type="warning")
        self._refresh()

    def _stop(self) -> None:
        status = self.status
        if not local_runtime(self.base, status) or not can_stop(status, self._agent_on(), _jobs.get(self.base)):
            return
        try:
            stop(self.base, status["runtime_dir"], status["current"]["launch_id"])
        except (OSError, ConnectionError) as exc:
            ui.notify(f"Could not stop the skill: {exc}", type="negative")
        else:
            ui.notify("Stop sent. The skill ends at its next step and the rollout holds.")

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
        self.stop.set_enabled(can_stop(status, on, job))
        self.reread.set_enabled(can_refresh(status, on, job) or not current)
        held = revisions(status)
        self.note.set_text(note + (f" Saved skills here: {held}." if held else ""))
