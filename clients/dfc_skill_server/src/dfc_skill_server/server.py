"""The skill server: publish the skill repository's behaviours, run one per run.

It behaves like a pi0.5 policy server: a long-lived process that listens on a
port and knows nothing about runs until one connects. Whoever connects gets one
msgpack metadata frame first (what the server is, the library commit, whether
the checkout is dirty, the catalog digest). The session daemon then sends
``check`` (resolve a skill and its arguments, run nothing). The control
service, at run start, sends ``hello`` with the skill, its arguments and the
commit it checked; the server answers ``accept`` or ``refused``, waits for
``start`` and pushes the behaviour's joint targets. Every target is checked by
the control service's gates; the server never decides what the arm does.

The same port answers a few plain HTTP reads (``/catalog``, ``/status``,
``/skills/<name>/source``, ``/runs``). None of them starts or arms anything:
only a run's websocket can make the server move the arm, and only the control
service opens one, when a person presses Run.

The catalog follows the repository: ``HEAD`` and the dirty state are checked
every ``poll_s``, and a new commit is loaded with ``git show``. Runs execute
committed code only.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from dual_flexiv_control import rig_calibration

from . import library as lib
from .catalog import Catalog, Entry, EntryError, load_parameters, sha, status_of
from .ledger import Ledger

log = logging.getLogger("dfc_skill_server")

SERVING_BACKEND = "dfc-skill-server"
PROTOCOL_VERSION = 1
DEFAULT_PORT = 28100
#: How long the control service may take between ``accept`` and ``start``.
START_TIMEOUT_S = 60.0
#: A progress report larger than this (encoded) is not sent; the final one is saved.
MAX_PROGRESS_BYTES = 512 * 1024


class Refused(RuntimeError):
    """A check or run the server will not do, with the reason for the operator."""


@dataclass
class Resolution:
    """One skill with its arguments, checked against one library commit."""

    entry: Entry
    call: dict          # keyword arguments for the behaviour
    values: dict        # the operator's values, defaults filled in
    parameters: dict    # the rig calibration file's content plus the skill's task settings
    parameters_path: str | None
    state: lib.LibraryState
    skills: object      # the SkillLibrary at that commit
    calibration_path: str | None = None   # the rig calibration file the parameters hold

    def to_json(self, kind: str) -> dict:
        return {"type": kind, "skill": self.entry.name, "commit": self.state.commit,
                "dirty": self.state.dirty, "source_sha": self.entry.source_sha,
                "library_sha": self.skills.digest(), "arguments": copy.deepcopy(self.values),
                "parameters_file": self.parameters_path, "calibration_file": self.calibration_path,
                "needs": self.entry.needs,
                "summary": self.entry.summary}


def _default_calibration_file(rig_name: str, runtime_dir: str) -> str | None:
    """The rig's one calibration file (``depth.<camera>.calibration_file``), under ``runtime_dir``."""
    from dual_flexiv_control.scene_depth import scene_calibration_file
    from dual_flexiv_control.session import compose_config

    path = scene_calibration_file(compose_config([f"rig={rig_name}"]).depth, runtime_dir)
    return None if path is None else str(Path(path).absolute())


def _default_rig_factory(rig_name: str, sides, *, task, cameras, depth, parameters, skills,
                         tools):
    from .rig import Rig

    return Rig.from_config(rig_name, sides, task=task, cameras=cameras, depth=depth,
                           parameters=parameters, skills=skills, **tools)


def _default_policy_streams(runtime_dir: str, run_id: str, names: dict):
    """A reader of the run's depth streams, by the name ``robot.stream`` takes."""
    if not names:
        return None
    from dual_flexiv_control.policy_streams import PolicyStreamReader

    return PolicyStreamReader(runtime_dir, run_id, names)


def _default_episode(ws, hello: dict):
    from dfc_policy_client import Episode

    return Episode(ws, hello)


def _encode(message: dict) -> bytes:
    import msgpack

    return msgpack.packb(message, use_bin_type=True)


def _decode(frame) -> dict | None:
    import msgpack

    if isinstance(frame, str):
        return None
    try:
        message = msgpack.unpackb(frame, raw=False, strict_map_key=False)
    except Exception:  # noqa: BLE001 - msgpack raises several unrelated types
        return None
    return message if isinstance(message, dict) and isinstance(message.get("type"), str) else None


class SkillServer:
    def __init__(self, runtime_dir: str | os.PathLike, *, skills_dir=None, rig: str | None = None,
                 sides=("right",), tools: dict | None = None, rate_hz: float = 100.0,
                 max_joint_vel: float = 1.0, poll_s: float = 2.0,
                 rig_factory=_default_rig_factory, policy_streams_factory=_default_policy_streams,
                 episode_factory=_default_episode, calibration_file=_default_calibration_file):
        from dual_flexiv_control.policy.code import SKILLS_DIR

        self.runtime_dir = os.path.abspath(os.path.expanduser(str(runtime_dir)))
        self.repo = lib.repo_root(skills_dir or SKILLS_DIR)
        self.rig_default = rig
        self.sides_default = list(sides)
        self.tools = dict(tools or {})
        self.rate_hz = float(rate_hz)
        self.max_joint_vel = float(max_joint_vel)
        self.poll_s = float(poll_s)
        self._rig_factory = rig_factory
        self._calibration_file = calibration_file
        self._policy_streams_factory = policy_streams_factory
        self._episode_factory = episode_factory
        self.runs_dir = Path(self.runtime_dir) / "skill_runs"
        self.ledger = Ledger(self.runs_dir / "ledger.jsonl")

        self._lock = threading.RLock()
        self._run_lock = threading.Lock()  # one run at a time
        self.state: lib.LibraryState | None = None
        self.skills = None
        self.catalog: Catalog | None = None
        self.error: str | None = None
        self.current: dict | None = None
        self.last_run: dict | None = None
        self.started_at = time.time()
        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._watcher: threading.Thread | None = None
        self.refresh()

    # -- the library --------------------------------------------------------------

    def refresh(self) -> bool:
        """Follow the checkout; True when what is offered changed."""
        try:
            now = lib.state(self.repo)
        except lib.LibraryError as exc:
            with self._lock:
                changed = self.error != str(exc)
                self.error = str(exc)
            return changed
        with self._lock:
            if self.state is not None and now.commit == self.state.commit:
                changed = now.dirty != self.state.dirty
                self.state = now
                return changed
        try:
            skills = lib.load_at(self.repo, now.commit)
            catalog = Catalog.build(skills)
        except Exception as exc:  # noqa: BLE001 - a broken commit must not kill the server
            log.error("skill library at %s does not load: %s", now.short, exc)
            with self._lock:
                self.state, self.skills, self.catalog = now, None, None
                self.error = f"the skill library at {now.short} does not load: {exc}"
            return True
        with self._lock:
            self.state, self.skills, self.catalog, self.error = now, skills, catalog, None
        log.info("skill library %s at %s%s: %d launchable, %d skills", self.repo, now.short,
                 " (dirty: uncommitted edits are not run)" if now.dirty else "",
                 len(catalog.entries), len(skills.names()))
        for problem in catalog.problems:
            log.warning("catalog: %s", problem)
        return True

    def watch(self) -> None:
        """Re-read the checkout every ``poll_s`` in the background."""
        def loop() -> None:
            while not self._stop.wait(self.poll_s):
                try:
                    self.refresh()
                except Exception:  # noqa: BLE001
                    log.exception("refreshing the skill library failed")

        self._watcher = threading.Thread(target=loop, name="dfc-skill-watch", daemon=True)
        self._watcher.start()

    def _snapshot(self):
        with self._lock:
            if self.catalog is None or self.state is None:
                raise Refused(self.error or "the skill library is not loaded")
            return self.state, self.skills, self.catalog

    # -- what clients read ------------------------------------------------------------

    def metadata(self) -> dict:
        with self._lock:
            catalog = self.catalog
            return {
                "serving_backend": SERVING_BACKEND, "protocol": PROTOCOL_VERSION,
                "library": {**(self.state.to_json() if self.state else {"repo": str(self.repo)}),
                            "error": self.error},
                "catalog_digest": catalog.digest() if catalog else None,
                "skills": sorted(catalog.entries) if catalog else [],
                "busy": (self.current or {}).get("run_id"),
            }

    def catalog_json(self) -> dict:
        with self._lock:
            state, catalog, error = self.state, self.catalog, self.error
        summary = self.ledger.summary(state.commit if state else None)
        entries = []
        for entry in (catalog.entries.values() if catalog else ()):
            entries.append({**entry.to_json(), "record": summary.get(entry.name)})
        return {"library": {**(state.to_json() if state else {}), "error": error},
                "digest": catalog.digest() if catalog else None,
                "skills": entries, "helpers": catalog.helpers() if catalog else [],
                "problems": list(catalog.problems) if catalog else []}

    def status(self) -> dict:
        with self._lock:
            return {**self.metadata(), "pid": os.getpid(), "started_at": self.started_at,
                    "runtime_dir": self.runtime_dir, "current": copy.deepcopy(self.current),
                    "last_run": copy.deepcopy(self.last_run)}

    def source(self, name: str) -> dict:
        _state, _skills, catalog = self._snapshot()
        try:
            entry = catalog.get(name)
        except EntryError as exc:
            raise Refused(str(exc)) from None
        return {"skill": name, "file": entry.filename, "source": entry.source,
                "source_sha": entry.source_sha, "commit": _state.commit}

    # -- resolving a skill ------------------------------------------------------------

    def resolve(self, skill: str, arguments: dict | None, commit: str | None = None) -> Resolution:
        state, skills, catalog = self._snapshot()
        if commit and commit != state.commit:
            raise Refused(f"the skill library moved from {commit[:7]} to {state.short} since this "
                          "run was checked; start the run again")
        try:
            entry = catalog.get(str(skill))
            task, path = load_parameters(entry.parameters_file, self.runtime_dir)
        except EntryError as exc:
            raise Refused(str(exc)) from None
        # Calibration comes only from the rig's file, read now; any fault in it refuses the run.
        calibration_path = self._calibration_file(self._rig_name(), self.runtime_dir)
        try:
            calibration = {} if calibration_path is None else rig_calibration.read(calibration_path)
            parameters = rig_calibration.compose(calibration, task, path or "parameters")
            call, values = entry.resolve(arguments, parameters)
        except rig_calibration.CalibrationError as exc:
            raise Refused(str(exc)) from None
        except EntryError as exc:
            raise Refused(str(exc)) from None
        return Resolution(entry, call, values, parameters, path, state, skills, calibration_path)

    def _rig_name(self) -> str:
        from dual_flexiv_control.session import read_state

        name = (read_state(self.runtime_dir) or {}).get("rig") or self.rig_default
        if not name:
            raise Refused("no session is running and no --rig was given; cannot tell the rig")
        return str(name)

    # -- the websocket ----------------------------------------------------------------

    def handle(self, ws) -> None:
        """One connection: metadata first, then ``check`` answers or one run."""
        from websockets.exceptions import ConnectionClosed

        try:
            ws.send(_encode(self.metadata()))
            while True:
                message = _decode(ws.recv())
                kind = (message or {}).get("type")
                if kind == "check":
                    ws.send(_encode(self._check(message)))
                elif kind == "hello":
                    self._serve_run(ws, message)
                    return
                else:
                    ws.send(_encode({"type": "refused", "reason": f"unknown message {kind!r}"}))
        except ConnectionClosed:
            return
        except Exception:  # noqa: BLE001 - one bad connection must not take the server down
            log.exception("connection failed")

    def _check(self, message: dict) -> dict:
        try:
            return self.resolve(message.get("skill") or "", message.get("arguments")).to_json("resolved")
        except Refused as exc:
            return {"type": "refused", "reason": str(exc)}

    def _refuse_run(self, hello: dict, resolution: Resolution, rig_name: str) -> str | None:
        entry = resolution.entry
        task = str(hello.get("task_name") or "")
        if entry.task and task and task != entry.task:
            return f"{entry.name} is for task {entry.task!r}, this run is {task!r}"
        sides = self._sides(entry, resolution.parameters)
        missing = [side for side in sides if side not in (hello.get("sides") or [])]
        if missing:
            return f"{entry.name} drives {sides}, this run lets a skill command {hello.get('sides')}"
        return None

    def _sides(self, entry: Entry, parameters: dict) -> list:
        if entry.sides:
            return list(entry.sides)
        if isinstance(parameters.get("side"), str):
            return [parameters["side"]]
        return list(self.sides_default)

    def _serve_run(self, ws, hello: dict) -> None:
        from websockets.exceptions import ConnectionClosed

        if hello.get("protocol") != PROTOCOL_VERSION:
            ws.send(_encode({"type": "refused", "reason": (
                f"this skill server speaks protocol {PROTOCOL_VERSION}, the control service "
                f"{hello.get('protocol')!r}")}))
            return
        if not self._run_lock.acquire(blocking=False):
            ws.send(_encode({"type": "refused", "reason": (
                f"busy: run {(self.current or {}).get('run_id')} is in progress")}))
            return
        episode = None
        try:
            try:
                resolution = self.resolve(hello.get("skill") or "", hello.get("arguments"),
                                          commit=hello.get("commit") or None)
                rig_name = self._rig_name()
                why = self._refuse_run(hello, resolution, rig_name)
                if why:
                    raise Refused(why)
                entry = resolution.entry
                parameters = {**copy.deepcopy(resolution.parameters),
                              "_launch_arguments": resolution.call}
                tools = {"rate_hz": self.rate_hz, "max_joint_vel": self.max_joint_vel, **self.tools}
                rig = self._rig_factory(rig_name, self._sides(entry, resolution.parameters),
                                        task=entry.task, cameras=entry.images,
                                        depth=list(entry.stream_names.values()),
                                        parameters=parameters, skills=resolution.skills,
                                        tools=tools)
            except Refused as exc:
                ws.send(_encode({"type": "refused", "reason": str(exc)}))
                return
            except Exception as exc:  # noqa: BLE001 - one reason for the operator
                log.exception("preparing the run failed")
                ws.send(_encode({"type": "refused",
                                 "reason": f"the skill server could not prepare the run: "
                                           f"{type(exc).__name__}: {exc}"}))
                return
            run_id = str(hello.get("run_id") or time.strftime("run_%Y%m%d_%H%M%S"))
            ws.send(_encode(resolution.to_json("accept")))
            start = _decode(ws.recv(timeout=START_TIMEOUT_S))
            if (start or {}).get("type") != "start":
                log.info("run %s ended before it started (%s)", run_id, (start or {}).get("type"))
                return
            episode = self._episode_factory(ws, hello)
            self._run(episode, hello, run_id, resolution, rig)
        except (ConnectionClosed, TimeoutError):
            log.info("the control service went away before the run started")
        finally:
            if episode is not None:
                try:
                    episode.close()
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self.current = None
            self._run_lock.release()

    def _run(self, episode, hello: dict, run_id: str, resolution: Resolution, rig) -> None:
        from .execute import ERROR_LIMIT, jsonable, run_episode

        entry = resolution.entry
        streams_dir = str(hello.get("streams_dir") or "")
        # <runtime>/<run_id>/streams: the run's own registry lives two levels up.
        runtime_dir = str(Path(streams_dir).parent.parent) if streams_dir else self.runtime_dir
        started = time.time()
        with self._lock:
            self.current = {"run_id": run_id, "skill": entry.name, "commit": resolution.state.commit,
                            "arguments": resolution.values, "started": started, "results": {},
                            "dry_run": bool(hello.get("dry_run"))}
        log.info("run %s: %s at %s %s%s", run_id, entry.name, resolution.state.short,
                 json.dumps(resolution.values), " (dry run)" if hello.get("dry_run") else "")
        self._cancel.clear()
        policy_streams = None
        report: dict = {"error": None, "finished": False, "results": {}}
        try:
            try:
                policy_streams = self._policy_streams_factory(runtime_dir, run_id,
                                                              entry.stream_names)
            except Exception as exc:  # noqa: BLE001 - the skill says if it needs them
                log.warning("depth streams for %s unavailable: %s", entry.name, exc)

            def progress(partial: dict) -> None:
                results = partial.get("results") or {}
                with self._lock:
                    if self.current is not None:
                        self.current["results"] = results
                frame = _encode({"type": "progress", "results": results})
                if len(frame) <= MAX_PROGRESS_BYTES:
                    episode._send({"type": "progress", "results": results})

            source, filename = entry.program()
            report = run_episode(episode, rig, source, filename, policy_streams=policy_streams,
                                 depth=True, stop=self._cancel, on_progress=progress,
                                 success=entry.judge)
        except Exception as exc:  # noqa: BLE001 - a server bug must not leave the run hanging
            log.exception("run %s failed", run_id)
            report = {"error": f"skill server: {type(exc).__name__}: {exc}", "finished": False,
                      "results": {}}
            if getattr(episode, "active", False):
                episode.done(success=False, note=report["error"][:500],
                             error=report["error"][:ERROR_LIMIT])
        finally:
            if policy_streams is not None:
                try:
                    policy_streams.close()
                except Exception:  # noqa: BLE001
                    pass
        self._record(run_id, hello, resolution, report, started, jsonable)

    def _record(self, run_id, hello, resolution: Resolution, report: dict, started: float,
                jsonable) -> None:
        entry = resolution.entry
        images = {key: report.pop(key, None) for key in ("before", "after")}
        success = entry.judge(report) if entry.success_status else (
            False if report.get("error") else None)
        summary = {
            "t": time.time(), "run_id": run_id, "skill": entry.name,
            "commit": resolution.state.commit, "dirty": resolution.state.dirty,
            "source_sha": entry.source_sha, "library_sha": resolution.skills.digest(),
            "arguments": resolution.values, "parameters_file": resolution.parameters_path,
            "task": hello.get("task_name") or hello.get("task"), "dry_run": bool(hello.get("dry_run")),
            "started": started, "seconds": round(time.time() - started, 2), "success": success,
            "status": status_of(report.get("results") or {}), "error": report.get("error"),
            "finished": bool(report.get("finished")), "end_reason": report.get("end_reason"),
        }
        folder = self.runs_dir / run_id
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "report.json").write_text(json.dumps({**summary, **jsonable(report)},
                                                           indent=2, default=str))
            (folder / f"{entry.name}.source.py").write_text(entry.source)
            try:
                import cv2

                for when, frames in images.items():
                    for name, frame in (frames or {}).items():
                        cv2.imwrite(str(folder / f"{when}_{name}.jpg"), frame[..., ::-1])
            except Exception:  # noqa: BLE001 - images are a convenience
                pass
            summary["folder"] = str(folder)
        except OSError as exc:
            log.error("could not save the run report: %s", exc)
        try:
            self.ledger.append(summary)
        except OSError as exc:
            log.error("could not append to the run ledger: %s", exc)
        with self._lock:
            self.last_run = {**summary, "results": jsonable(report.get("results") or {})}
        log.info("run %s: %s, success=%s, status=%s%s", run_id,
                 "finished" if summary["finished"] else "ended", success, summary["status"],
                 f", error: {summary['error']}" if summary["error"] else "")

    # -- HTTP reads on the same port ---------------------------------------------------

    def http(self, path: str) -> tuple[int, dict]:
        """``(status code, JSON body)`` for a GET; nothing here changes anything."""
        url = urlsplit(path)
        query = parse_qs(url.query)
        parts = [part for part in url.path.split("/") if part]
        try:
            if parts in ([], ["status"]):
                return 200, self.status()
            if parts == ["catalog"]:
                return 200, self.catalog_json()
            if len(parts) == 3 and parts[0] == "skills" and parts[2] == "source":
                return 200, self.source(parts[1])
            if parts == ["runs"]:
                skill = (query.get("skill") or [None])[0]
                limit = int((query.get("limit") or ["50"])[0])
                return 200, {"runs": self.ledger.records(skill, limit=max(1, min(limit, 1000)))}
        except Refused as exc:
            return 404, {"error": str(exc)}
        except ValueError as exc:
            return 400, {"error": str(exc)}
        return 404, {"error": f"no such path {url.path!r}; try /catalog, /status, "
                              "/skills/<name>/source or /runs?skill=<name>"}

    def process_request(self, connection, request):
        """websockets hook: answer plain HTTP GETs, let websocket upgrades through."""
        if request.headers.get("Upgrade", "").lower() == "websocket":
            return None
        code, body = self.http(request.path)
        response = connection.respond(code, json.dumps(body, default=str) + "\n")
        response.headers["Content-Type"] = "application/json"
        return response

    def close(self) -> None:
        self._stop.set()
        self._cancel.set()


def serve(server: SkillServer, host: str = "127.0.0.1", port: int = DEFAULT_PORT):
    """Serve until interrupted (localhost only: skills read this machine's shared memory)."""
    from websockets.sync.server import serve as ws_serve

    with ws_serve(server.handle, host, port, compression=None, max_size=1 << 20,
                  process_request=server.process_request) as ws_server:
        server.watch()
        ws_server.serve_forever()
