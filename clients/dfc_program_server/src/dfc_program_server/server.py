"""The program server: one selection at a time, run when an eval connects.

States: ``idle`` (nothing selected), ``armed`` (a selection waits for a stream
eval), ``running`` (it is driving one). After a run the selection stays armed
for the next one until the operator disarms it.

The server never starts or stops an eval and never talks to the session socket.
While armed it keeps a policy client waiting on the stream socket, which the
control service opens only during a stream eval a person started. Everything it
sends passes the service's gates.
"""

from __future__ import annotations

import collections
import copy
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .catalog import Catalog, Entry, EntryError, load_parameters, sha

log = logging.getLogger("dfc_program_server")

DEFAULT_CAMERAS = ("cam/static/left", "cam/static/right")
#: How often the waiting client gives up a connection attempt to look at the state.
WAIT_SLICE_S = 0.5
CLIENT_NAME = "dfc-program-server"


class Refused(RuntimeError):
    """A request that cannot be done in the server's current state."""


@dataclass
class Selection:
    entry: Entry
    arguments: dict           # operator values, checked
    parameters: dict          # robot.parameters for the run
    parameters_path: str | None
    rig_name: str
    sides: list
    source: str
    filename: str
    selected_at: float

    def to_json(self) -> dict:
        return {"entry": self.entry.name, "kind": self.entry.kind, "arguments": self.arguments,
                "parameters_file": self.parameters_path, "rig": self.rig_name,
                "sides": list(self.sides), "task": self.entry.task, "policy": self.entry.policy,
                "source_sha": sha(self.source), "selected_at": self.selected_at}


class RunLog:
    """Numbered log lines of the current or last run, for live display."""

    def __init__(self, keep: int = 2000) -> None:
        self._lines: collections.deque = collections.deque(maxlen=keep)
        self._seq = 0
        self._lock = threading.Lock()

    def add(self, text: str) -> None:
        with self._lock:
            self._seq += 1
            self._lines.append({"seq": self._seq, "t": time.time(), "text": str(text)})

    def since(self, seq: int) -> list[dict]:
        with self._lock:
            return [line for line in self._lines if line["seq"] > seq]

    def text(self) -> str:
        with self._lock:
            return "\n".join(
                f"{time.strftime('%H:%M:%S', time.localtime(l['t']))} {l['text']}" for l in self._lines)

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()


def _default_client_factory(runtime_dir: str, program: dict):
    from dfc_policy_client import PolicyClient

    return PolicyClient(runtime_dir, name=CLIENT_NAME, program=program)


def _default_rig_factory(rig_name: str, sides, *, task, cameras, parameters, skills, tools):
    from .rig import Rig

    return Rig.from_config(rig_name, sides, task=task, cameras=cameras, parameters=parameters,
                           skills=skills, **tools)


def _default_streams(runtime_dir: str):
    from dfc_policy_client import Streams

    return Streams.open(runtime_dir)


def _default_policy_streams(runtime_dir: str, run_id: str, rig_name: str, policy: str):
    from dual_flexiv_control.policy_streams import PolicyStreamReader, policy_stream_names
    from dual_flexiv_control.session import compose_config

    names = policy_stream_names(compose_config([f"rig={rig_name}", f"policy={policy}"]).policy)
    return PolicyStreamReader(runtime_dir, run_id, names) if names else None


class ProgramServer:
    def __init__(self, runtime_dir: str | os.PathLike, *, rig: str | None = None,
                 sides=("right",), program_dirs=None, skills_dir=None,
                 reports_dir: str | os.PathLike | None = None,
                 submitted_dir: str | os.PathLike | None = None,
                 tools: dict | None = None, rate_hz: float = 100.0, max_joint_vel: float = 1.0,
                 client_factory=_default_client_factory, rig_factory=_default_rig_factory,
                 streams_factory=_default_streams, policy_streams_factory=_default_policy_streams):
        self.runtime_dir = os.path.abspath(os.path.expanduser(str(runtime_dir)))
        self.rig_default = rig
        self.sides_default = list(sides)
        self.program_dirs = ([Path(self.runtime_dir) / "programs"] if program_dirs is None
                             else [Path(d) for d in program_dirs])
        self.skills_dir = skills_dir
        self.reports_dir = Path(reports_dir or Path(self.runtime_dir) / "program_runs")
        self.submitted_dir = Path(submitted_dir or Path(self.runtime_dir) / "program_server" / "submitted")
        self.tools = dict(tools or {})
        self.rate_hz = float(rate_hz)
        self.max_joint_vel = float(max_joint_vel)
        self._client_factory = client_factory
        self._rig_factory = rig_factory
        self._streams_factory = streams_factory
        self._policy_streams_factory = policy_streams_factory

        self._lock = threading.RLock()
        self.submitted: dict[str, str] = self._load_submitted()
        self.catalog = Catalog.load(self.program_dirs, self.skills_dir, self.submitted)
        self.selection: Selection | None = None
        self._rig = None
        self.state = "idle"
        self.log = RunLog()
        self.current: dict | None = None    # the running run: id, started, status, results
        self.last_run: dict | None = None   # summary of the last finished run
        self._waiter: threading.Thread | None = None
        self._stop_waiting = threading.Event()
        self._cancel = threading.Event()
        self._episode = None
        self.started_at = time.time()

    # -- catalog -------------------------------------------------------------

    def _load_submitted(self) -> dict[str, str]:
        if not self.submitted_dir.is_dir():
            return {}
        return {path.stem: path.read_text() for path in sorted(self.submitted_dir.glob("*.py"))}

    def reload(self) -> dict:
        with self._lock:
            if self.state == "running":
                raise Refused("a run is in progress; reload after it ends")
            self.submitted = self._load_submitted()
            self.catalog = Catalog.load(self.program_dirs, self.skills_dir, self.submitted)
            if self.selection is not None and self.selection.entry.name not in self.catalog.entries:
                self._disarm_locked()
            return self.catalog.to_json()

    def submit(self, name: str, source: str) -> dict:
        """Add an unreviewed program (from the agent). Never enters the library."""
        from dual_flexiv_control.policy.code import CodePolicyError, compile_program

        if not isinstance(name, str) or not name.replace("_", "").isalnum():
            raise EntryError("a submitted program needs a name of letters, digits and _")
        with self._lock:
            existing = self.catalog.entries.get(name)
            if existing is not None and existing.kind != "submitted":
                raise EntryError(f"{name!r} is a library {existing.kind}; pick another name")
            try:
                compile_program(source, f"<submitted {name}>", skills=self.catalog.skills)
            except CodePolicyError as exc:
                raise EntryError(str(exc)) from None
            self.submitted_dir.mkdir(parents=True, exist_ok=True)
            (self.submitted_dir / f"{name}.py").write_text(source)
            if self.state == "running" and self.selection and self.selection.entry.name == name:
                raise Refused(f"{name} is running; submit under another name")
            self.submitted[name] = source
            self.catalog = Catalog.load(self.program_dirs, self.skills_dir, self.submitted)
            return self.catalog.get(name).to_json()

    # -- selection -----------------------------------------------------------

    def _rig_name(self) -> str:
        from dual_flexiv_control.session import read_state

        state = read_state(self.runtime_dir) or {}
        name = state.get("rig") or self.rig_default
        if not name:
            raise Refused("no session is running and no --rig was given; cannot tell the rig")
        return str(name)

    def select(self, entry_name: str, arguments: dict | None = None,
               parameters_file: str | None = None, sides=None) -> dict:
        """Arm an entry. ``sides`` overrides which arms it drives, for an entry
        that declares none (a submitted program)."""
        from dual_flexiv_control.policy.code import CodePolicyError, compile_program

        with self._lock:
            if self.state == "running":
                raise Refused("a run is in progress; wait for it to end")
            entry = self.catalog.get(entry_name)
            parameters, path = load_parameters(parameters_file or entry.parameters_file,
                                               self.runtime_dir)
            program_parameters, values = entry.resolve(arguments, parameters)
            source, filename = entry.program()
            try:
                compile_program(source, filename, skills=self.catalog.skills)
            except CodePolicyError as exc:
                raise EntryError(str(exc)) from None
            if sides and entry.sides and list(sides) != list(entry.sides):
                raise EntryError(f"{entry.name} drives {entry.sides}")
            sides = list(entry.sides) or [str(s) for s in (sides or [])] or (
                [parameters["side"]] if isinstance(parameters.get("side"), str) else self.sides_default)
            rig_name = self._rig_name()
            tools = {"rate_hz": self.rate_hz, "max_joint_vel": self.max_joint_vel, **self.tools}
            rig = self._rig_factory(rig_name, sides, task=entry.task,
                                    cameras=list(entry.cameras or DEFAULT_CAMERAS),
                                    parameters=program_parameters, skills=self.catalog.skills,
                                    tools=tools)
            self.selection = Selection(entry, values, program_parameters, path, rig_name, sides,
                                       source, filename, time.time())
            self._rig = rig
            self.state = "armed"
            self.log.add(f"armed {entry.kind} {entry.name} {json.dumps(values)}"
                         + (f" with {path}" if path else ""))
            self._start_waiting_locked()
            return self.status()

    def deselect(self) -> dict:
        with self._lock:
            if self.state == "running":
                raise Refused("a run is in progress; cancel it first")
            self._disarm_locked()
            return self.status()

    def _disarm_locked(self) -> None:
        if self.selection is not None:
            self.log.add(f"disarmed {self.selection.entry.name}")
        self.selection = None
        self._rig = None
        self.state = "idle"
        self._stop_waiting.set()

    # -- preflight -----------------------------------------------------------

    def preflight(self, *, full: bool = False, max_seconds: float = 120.0) -> dict:
        """Check the selection against the live scene without sending anything.

        By default up to its first target (a program that needs contact or force
        cannot be checked further offline); ``full`` runs it to the end with the
        arm assumed to reach every target and the camera frames frozen.
        """
        from .execute import preflight
        from .rig import StaleObservation

        with self._lock:
            if self.selection is None:
                raise Refused("nothing is armed")
            if self.state == "running":
                raise Refused("a run is in progress")
            selection, rig = self.selection, self._rig
        try:
            with self._streams_factory(self.runtime_dir) as streams:
                observation = rig.observation(streams, depth=True)
        except (StaleObservation, OSError, KeyError) as exc:
            return {"ok": False, "stage": "observe", "error": f"cannot read the live scene: {exc}"}
        report = preflight(rig, selection.source, selection.filename, observation, home=rig.home,
                           max_seconds=max_seconds, stop_after_rows=None if full else 1)
        from .execute import jsonable

        report = jsonable(report)
        self.log.add(f"preflight {selection.entry.name}: "
                     + ("passed" if report["ok"] else f"{report['stage']}: {report['error']}"))
        return report

    # -- running -------------------------------------------------------------

    def cancel(self) -> dict:
        with self._lock:
            if self.state != "running":
                raise Refused("no run is in progress")
            self._cancel.set()
            self.log.add("cancel requested")
            return self.status()

    def _start_waiting_locked(self) -> None:
        if self._waiter is not None and self._waiter.is_alive():
            return  # the loop picks up the new selection on its next attempt
        self._stop_waiting = threading.Event()
        self._waiter = threading.Thread(target=self._wait_loop, args=(self._stop_waiting,),
                                        name="dfc-program-server-wait", daemon=True)
        self._waiter.start()

    def _program_info(self) -> dict:
        selection = self.selection
        return {"entry": selection.entry.name, "kind": selection.entry.kind,
                "source_sha": sha(selection.source), "arguments": selection.arguments,
                "skill_library_sha": self.catalog.skills.digest()}

    def _wait_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            with self._lock:
                if self.selection is None:
                    return
                info = self._program_info()
            try:
                client = self._client_factory(self.runtime_dir, info)
                episode = client.wait_for_episode(timeout_s=WAIT_SLICE_S)
            except Exception as exc:  # noqa: BLE001 - keep waiting; report it
                self.log.add(f"stream client: {type(exc).__name__}: {exc}")
                stop.wait(2.0)
                continue
            if episode is None:
                continue
            with self._lock:
                selection, rig = self.selection, self._rig
                if stop.is_set() or selection is None or info["entry"] != selection.entry.name:
                    # Disarmed or re-armed between connecting and now: let the run go.
                    episode.done(success=False, note="program server: selection changed")
                    episode.close()
                    continue
                self.state = "running"
                self._cancel.clear()
                self._episode = episode
            try:
                self._run(episode, selection, rig)
            finally:
                episode.close()
                with self._lock:
                    self._episode = None
                    if self.state == "running":
                        self.state = "armed" if self.selection is not None else "idle"

    def _mismatch(self, episode, selection: Selection) -> str | None:
        entry = selection.entry
        # ``task_name`` is the config name; an older service sends only the repo id.
        task = getattr(episode, "task_name", "")
        if entry.task and task and task != entry.task:
            return f"{entry.name} is for task {entry.task!r}, this eval runs {task!r}"
        policy = (getattr(episode, "info", None) or {}).get("policy")
        if entry.policy and policy and policy != entry.policy:
            return f"{entry.name} is for policy {entry.policy!r}, this eval runs {policy!r}"
        missing = [side for side in selection.sides if side not in episode.sides]
        if missing:
            return (f"{entry.name} drives {selection.sides}, this eval lets a program command "
                    f"{list(episode.sides)}")
        return None

    def _run(self, episode, selection: Selection, rig) -> None:
        from .execute import jsonable, run_episode

        info = getattr(episode, "info", None) or {}
        run_id = str(info.get("run_id") or time.strftime("run_%Y%m%d_%H%M%S"))
        self.log.clear()
        self.log.add(f"eval {run_id} connected: task {getattr(episode, 'task_name', '') or episode.task!r}, policy "
                     f"{info.get('policy')!r}, sides {list(episode.sides)}"
                     + (" (dry run)" if episode.dry_run else ""))
        self.current = {"run_id": run_id, "entry": selection.entry.name, "started": time.time(),
                        "results": {}, "status": {}}
        report: dict = {"error": None}
        why = self._mismatch(episode, selection)
        policy_streams = None
        try:
            if why:
                report = {"error": f"refused: {why}", "finished": False, "results": {}}
                self.log.add(report["error"])
                episode.done(success=False, note=f"program server: {why}"[:500])
                return
            policy = info.get("policy") or selection.entry.policy
            if policy:
                try:
                    policy_streams = self._policy_streams_factory(
                        self.runtime_dir, run_id, selection.rig_name, policy)
                except Exception as exc:  # noqa: BLE001 - the program says if it needs them
                    self.log.add(f"policy streams for {policy!r} unavailable: {exc}")

            def progress(partial: dict) -> None:
                self.current["results"] = partial.get("results") or {}
                self.log.add("results " + json.dumps(self.current["results"])[:2000])

            report = run_episode(episode, rig, selection.source, selection.filename,
                                 policy_streams=policy_streams, depth=True, stop=self._cancel,
                                 on_progress=progress, success=selection.entry.judge)
            self.log.add("finished" if report.get("finished") else f"ended: {report.get('error')}")
        except Exception as exc:  # noqa: BLE001 - a server bug must not leave the run hanging
            log.exception("run failed")
            report = {"error": f"program server: {type(exc).__name__}: {exc}", "finished": False}
            self.log.add(report["error"])
            if episode.active:
                episode.done(success=False, note=report["error"][:500])
        finally:
            if policy_streams is not None:
                try:
                    policy_streams.close()
                except Exception:  # noqa: BLE001
                    pass
            self._save(run_id, selection, episode, report)

    def _save(self, run_id: str, selection: Selection, episode, report: dict) -> None:
        from .execute import jsonable

        images = {key: report.pop(key, None) for key in ("before", "after")}
        summary = {
            "run_id": run_id, "entry": selection.entry.name, "kind": selection.entry.kind,
            "arguments": selection.arguments, "parameters_file": selection.parameters_path,
            "source_sha": sha(selection.source), "skill_library_sha": self.catalog.skills.digest(),
            "task": getattr(episode, "task", None), "dry_run": bool(getattr(episode, "dry_run", False)),
            "started": (self.current or {}).get("started"), "ended": time.time(),
            "success": None if report.get("error") is None and not selection.entry.success_status
            else (selection.entry.judge(report) if report.get("error") is None else False),
            **jsonable(report),
        }
        folder = self.reports_dir / run_id
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "report.json").write_text(json.dumps(summary, indent=2))
            (folder / "source.py").write_text(selection.source)
            (folder / "log.txt").write_text(self.log.text() + "\n")
            try:
                import cv2

                for when, frames in images.items():
                    for name, frame in (frames or {}).items():
                        cv2.imwrite(str(folder / f"{when}_{name}.jpg"), frame[..., ::-1])
            except Exception:  # noqa: BLE001 - images are a convenience
                pass
            summary["folder"] = str(folder)
        except OSError as exc:
            self.log.add(f"could not save the report: {exc}")
        self.last_run = summary
        self.current = None

    # -- reading -------------------------------------------------------------

    def status(self) -> dict:
        with self._lock:
            episode = self._episode
            current = copy.deepcopy(self.current)
            if current is not None and episode is not None:
                current["status"] = dict(getattr(episode, "status", {}) or {})
            return {
                "server": CLIENT_NAME, "version": 1, "pid": os.getpid(),
                "started_at": self.started_at, "runtime_dir": self.runtime_dir,
                "state": self.state,
                "selection": None if self.selection is None else self.selection.to_json(),
                "current": current,
                "last_run": None if self.last_run is None else {
                    key: self.last_run.get(key) for key in
                    ("run_id", "entry", "success", "error", "finished", "results", "folder",
                     "end_reason", "seconds", "dry_run")},
                "catalog_problems": list(self.catalog.problems),
                "log_seq": (self.log.since(0) or [{"seq": 0}])[-1]["seq"],
            }

    def run_report(self, run_id: str) -> dict:
        if not run_id.replace("_", "").replace("-", "").isalnum():
            raise EntryError("bad run id")
        path = self.reports_dir / run_id / "report.json"
        try:
            return json.loads(path.read_text())
        except OSError:
            raise EntryError(f"no report for run {run_id}") from None

    def close(self) -> None:
        with self._lock:
            self._stop_waiting.set()
            if self.state == "running":
                self._cancel.set()
