"""The skill server owns one continuous rollout per operator-started run.

It behaves like a pi0.5 policy server: a long-lived process that listens on a
port and knows nothing about runs until one connects. Whoever connects gets one
msgpack metadata frame first (what the server is, the library commit, whether
the checkout is dirty, the catalog digest). The session daemon then sends
``check`` (resolve a skill and its arguments, run nothing). The control
service, at run start, sends ``hello`` with the skill, its arguments and the
commit it checked; the server answers ``accept`` or ``refused``, waits for
``start`` and holds the validated origin. The legacy ``skill`` field identifies
the resource and argument profile only. A peer can now select compatible
skills at checkpoints without starting or ending a run. Every target is checked by
the control service's gates; the server never decides what the arm does.

The same port answers plain HTTP reads (``/catalog``, ``/status``, ``/inspection``,
``/files/<name>``, ``/skills/<name>/source``, profile and saved skill details, ``/runs``).
None of them starts or arms anything:
only a run's websocket can make the server move the arm, and only the control
service opens one, when a person presses Run.

The catalog follows the repository: ``HEAD`` and the dirty state are checked
every ``poll_s``, and a new commit is loaded with ``git show``. The optional
agent image also permits isolated, preflighted programs for this rollout.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from dual_flexiv_control import rig_calibration

from . import library as lib
from .catalog import Catalog, Entry, EntryError, load_parameters, sha, status_of
from .rollout import compatible_skills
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
    options: dict | None = None
    calibration: dict | None = None
    task_arguments: dict | None = None
    skill_bank: Callable | None = None

    @property
    def parameters_sha256(self):
        return hashlib.sha256(json.dumps(self.parameters, sort_keys=True).encode()).hexdigest()

    def to_json(self, kind: str) -> dict:
        return {"type": kind, "skill": self.entry.name, "commit": self.state.commit,
                "profile": self.entry.name, "agent_mode": "continuous",
                "offered_skills": list(self.options or {}),
                "dirty": self.state.dirty, "source_sha": self.entry.source_sha,
                "library_sha": self.skills.digest(), "arguments": copy.deepcopy(self.values),
                "parameters_sha256": self.parameters_sha256,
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


def _prewarm(tools, names):
    """Best effort on a background thread. Never delay episode acceptance or target delivery."""
    from urllib.request import Request, urlopen

    for name in names.split():
        if name not in tools.names:
            log.warning("unknown prewarm tool %s", name)
            continue
        endpoint = getattr(tools, name)._endpoint
        if not endpoint.url:
            continue
        try:
            with urlopen(Request(endpoint.url + "/warmup", data=b""), timeout=endpoint.timeout_s):
                pass
        except OSError as exc:
            log.warning("prewarm failed for %s: %s", name, exc)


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
                 worker_image=None, agent_image=None, agent_socket=None,
                 rig_factory=_default_rig_factory, policy_streams_factory=_default_policy_streams,
                 episode_factory=_default_episode, calibration_file=_default_calibration_file):
        from dual_flexiv_control.policy.code import SKILLS_DIR

        self.runtime_dir = os.path.abspath(os.path.expanduser(str(runtime_dir)))
        self.repo = lib.repo_root(skills_dir or SKILLS_DIR)
        self.worker_image = worker_image
        self.agent_image = None
        if agent_image:
            from dual_flexiv_control.sandbox import image_id
            from .tool_docs import source_available

            self.agent_image = image_id(agent_image)
            source_available(self.agent_image)  # Cache the pinned reference before the first rollout.
        from .decisions import AgentChannel

        self.agent = AgentChannel(agent_socket or Path(self.runtime_dir) / "agent/agent.sock",
                                  "continuous", None)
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
        self._current_decisions = None
        self._saved_skills = {}
        self._loaded_scopes = None
        self._last_decisions: list[dict] = []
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
            if (self.state is not None and now.commit == self.state.commit
                    and not (self.worker_image and self.catalog is None)):
                changed = now.dirty != self.state.dirty
                self.state = now
                return changed
        try:
            if self.worker_image:
                from .isolated import Snapshot

                skills = Snapshot(self.repo, now.commit, self.worker_image)
                catalog = skills.catalog
            else:
                skills = lib.load_at(self.repo, now.commit)
                catalog = Catalog.build(skills)
            catalog.add_profiles(lib.profiles_at(self.repo, now.commit))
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
                 len(catalog.launches), len(skills.names()))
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
            launches = sorted(catalog.launches) if catalog else []
            return {
                "serving_backend": SERVING_BACKEND, "protocol": PROTOCOL_VERSION,
                "ordered_targets": True,
                "library": {**(self.state.to_json() if self.state else {"repo": str(self.repo)}),
                            "error": self.error},
                "worker_image": getattr(self.skills, "image", None),
                "agent_image": self.agent_image,
                "agent": {**self.agent.metadata(), "skills": launches},
                "catalog_digest": catalog.digest() if catalog else None,
                "skills": launches,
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
                "profile_inspection": True,
                "files": sorted(Path(p).name for p in catalog.skills.files()) if catalog else [],
                "profiles": [e.to_json() for e in catalog.profiles.values()] if catalog else [],
                "skills": entries, "helpers": catalog.helpers() if catalog else [],
                "problems": list(catalog.problems) if catalog else []}

    def _status_snapshot(self) -> dict:
        with self._lock:
            return {**self.metadata(), "pid": os.getpid(), "started_at": self.started_at,
                    "runtime_dir": self.runtime_dir, "current": copy.deepcopy(self.current),
                    "last_run": copy.deepcopy(self.last_run)}

    def _agent_profile(self) -> dict | None:
        """The active agent profile of this runtime; None when the runtime has none."""
        from dual_flexiv_control import agent_profiles

        try:
            return agent_profiles.active(Path(self.runtime_dir))
        except ValueError as exc:
            raise Refused(f"Agent profiles: {exc}") from None

    def _saved_state(self, status: dict) -> dict:
        if self.agent_image:
            try:
                status["agent_profile"] = self._agent_profile()
            except Refused as exc:
                status["agent_profile"], status["agent_profile_error"] = None, str(exc)
            status["saved_skills"] = self._design_summary()
        return status

    def status(self) -> dict:
        return self._saved_state(self._status_snapshot())

    def inspection(self) -> dict:
        """Include the decisions for these launches without bloating routine status polls."""
        with self._lock:
            status = self._status_snapshot()
            active, previous = self._current_decisions, self._last_decisions
        # Read the channel outside the server lock. A newly attached agent can
        # belong to the next launch, even if the last report is still saving.
        current = status["current"]
        if current is not None:
            current["status"] = status_of(current["results"])
            if active and active.launch_id == current["launch_id"]:
                current.update(active.inspection())
            else:
                current.update(agent_model=None, agent_attached=False, decisions=[])
        if status["last_run"] is not None:
            status["last_run"]["decisions"] = previous
        return self._saved_state(status)

    def _design_scope(self, rig_name, resolution):
        """What keys a task's saved skills: the task as this rig runs it, in the active agent profile's cluster."""
        from dual_flexiv_control import agent_profiles

        entry = resolution.entry
        scope = {"rig": rig_name, "profile": entry.name, "task": entry.task,
                 "sides": list(self._sides(entry, resolution.parameters)),
                 "cameras": sorted(entry.cameras)}
        profile = self._agent_profile()
        return agent_profiles.scoped(scope, profile["id"]) if profile else scope

    def _design_store(self, rig_name, resolution, *, read_only=False, scope=None):
        from .designs import DesignStore

        scope = scope or self._design_scope(rig_name, resolution)
        return DesignStore(Path(self.runtime_dir) / "agent" / "designs", scope,
                           set(resolution.options), read_only=read_only)

    def _profile_store(self, profile, *, snapshot=None, rig_name=None, fields=False):
        """Read the same scope as a rollout without asking for its operator arguments."""
        if not self.agent_image:
            raise Refused("This server does not support saved skills or memories")
        snapshot = snapshot or self._snapshot()
        rig_name = rig_name or self._rig_name()
        resolution = self._resources(profile, snapshot, rig_name)
        resolution.options = compatible_skills(resolution, snapshot[2], self._sides)
        scope = self._design_scope(rig_name, resolution)
        store = self._design_store(rig_name, resolution, read_only=True, scope=scope)
        return (store, scope) if fields else store

    def _design_summary(self):
        """Reload saved names after restart without reading source on every UI poll."""
        try:
            rig_name = self._rig_name()
            snapshot = self._snapshot()
            state, _, catalog = snapshot
        except Refused:
            return {}
        from dual_flexiv_control import skill_bank

        try:
            # Whoever saves a skill, starts a task fresh or restores a snapshot moves a branch,
            # and the list must follow.
            written = skill_bank.Repo(Path(self.runtime_dir) / "agent" / "designs").state()
        except OSError:
            written = None
        try:
            cluster = (self._agent_profile() or {}).get("id")
        except Refused:
            return {}
        scope = (rig_name, state.commit, written, cluster)
        with self._lock:
            if scope == self._loaded_scopes:
                return copy.deepcopy(self._saved_skills)
        saved = {}
        if written:
            for name in catalog.launches:
                try:
                    entries = self._profile_store(name, snapshot=snapshot, rig_name=rig_name).list()
                except (Refused, ValueError, OSError, sqlite3.Error):
                    continue
                if entries:
                    saved[name] = entries
        with self._lock:
            if self.current and self.current.get("designs"):
                saved[self.current["profile"]] = self.current["designs"]
            self._loaded_scopes, self._saved_skills = scope, saved
            return copy.deepcopy(saved)

    def source(self, name: str) -> dict:
        _state, _skills, catalog = self._snapshot()
        try:
            entry = catalog.get(name)
        except EntryError as exc:
            raise Refused(str(exc)) from None
        return {"skill": name, "file": entry.filename, "source": entry.source,
                "source_sha": entry.source_sha, "commit": _state.commit}

    def profile_source(self, profile: str) -> dict:
        state, _, catalog = self._snapshot()
        if profile not in catalog.profile_sources:
            raise Refused(f"No such task profile {profile!r}")
        return {"profile": profile, "commit": state.commit, "file": "skills/profiles.json",
                "source": catalog.profile_sources[profile]}

    def profile_memories(self, profile: str) -> dict:
        snapshot = self._snapshot()
        try:
            memories = self._profile_store(profile, snapshot=snapshot).memories()
        except (ValueError, OSError, sqlite3.Error):
            raise Refused("Profile memories unavailable") from None
        return {"profile": profile, "commit": snapshot[0].commit, "memories": memories}

    def profile_scope(self, profile: str) -> dict:
        """What keys this profile's saved skills, notes and reviews in the store."""
        snapshot = self._snapshot()
        try:
            store, fields = self._profile_store(profile, snapshot=snapshot, fields=True)
        except (ValueError, OSError, sqlite3.Error):
            raise Refused("Profile scope unavailable") from None
        return {"profile": profile, "commit": snapshot[0].commit, "scope": fields,
                "scope_sha256": store.scope.hex()}

    def design_source(self, profile: str, name: str, revision: int) -> dict:
        """Only a named, available skill in this profile, at the selected revision."""
        snapshot = self._snapshot()
        try:
            store = self._profile_store(profile, snapshot=snapshot)
            record = store.available_definition(name, revision)
        except (ValueError, OSError, sqlite3.Error):
            raise Refused("Saved skill or revision unavailable") from None
        return {"profile": profile, "commit": snapshot[0].commit, **record}

    @staticmethod
    def _skill_bank(profiles, get_store, **filters):
        """Browse the launch's committed profiles without adding any of their skills to the offer."""
        from dfc_policy_client.session import validate_skill_bank

        validate_skill_bank(filters)
        profile = filters.get("profile")
        if profile is not None and profile not in profiles:
            raise ValueError("Unknown skill bank profile")
        terms = filters.get("query", "").casefold().split()
        matches = []
        for key in ([profile] if profile else profiles):
            task = profiles[key].task
            try:
                store = get_store(key)
                if "skill" in filters:
                    from .declarations import describe

                    record = describe(store.available_definition(filters["skill"], filters.get("revision")))
                    if filters.get("declaration_only"):
                        record.pop("source", None)
                        record.pop("steps", None)
                    return {"profile": key, "task": task, "read_only": True, **record}
                entries = store.list()
                runs = store.last_reviewed_runs() if entries else {}
            except (Refused, ValueError, OSError, sqlite3.Error):
                if profile:
                    raise ValueError("Skill bank profile or revision unavailable") from None
                continue
            for name, entry in entries.items():
                text = f"{key} {task or ''} {name} {entry['summary']}".casefold()
                if not all(term in text for term in terms):
                    continue
                matches.append({"profile": key, "task": task, "name": name, "revision": entry["revision"],
                                "summary": entry["summary"], "last_reviewed_run": runs.get(name)})
        matches.sort(key=lambda item: (-(item["last_reviewed_run"] or {}).get("ended", 0),
                                       item["profile"], item["name"]))
        offset = filters.get("offset", 0)
        end = offset + 8
        return {"skills": matches[offset:end], "next_offset": end if len(matches) > end else None}

    def file_source(self, name: str) -> dict:
        """Only files already loaded at this commit, including helper-only modules."""
        state, skills, _catalog = self._snapshot()
        for path, source in skills.files().items():
            if Path(path).name == name:
                return {"file": name, "source": source, "source_sha": sha(source),
                        "commit": state.commit}
        raise Refused(f"No such skill file {name!r}")

    # -- resolving a skill ------------------------------------------------------------

    def _resources(self, skill, snapshot, rig_name) -> Resolution:
        """Load the profile's resources before binding arguments for an actual launch."""
        state, skills, catalog = snapshot
        try:
            entry = catalog.profiles.get(str(skill)) or catalog.get(str(skill))
            task, path = load_parameters(entry.parameters_file, self.runtime_dir)
        except EntryError as exc:
            raise Refused(str(exc)) from None
        # Calibration comes only from the rig's file, read now; any fault in it refuses the run.
        calibration_path = self._calibration_file(rig_name, self.runtime_dir)
        try:
            calibration = {} if calibration_path is None else rig_calibration.read(calibration_path)
            parameters = rig_calibration.compose(calibration, task, path or "parameters")
        except rig_calibration.CalibrationError as exc:
            raise Refused(str(exc)) from None
        return Resolution(entry, {}, {}, parameters, path, state, skills, calibration_path,
                          calibration=calibration if calibration_path else None)

    def resolve(self, skill: str, arguments: dict | None, commit: str | None = None) -> Resolution:
        snapshot = self._snapshot()
        state, _, catalog = snapshot
        if commit and commit != state.commit:
            raise Refused(f"the skill library moved from {commit[:7]} to {state.short} since this "
                          "run was checked; start the run again")
        rig_name = self._rig_name()
        profile = self._resources(skill, snapshot, rig_name)
        if self.agent_image:
            # Resolve each read-only store lazily, once per rollout. Its queries still see new revisions.
            stores = cache(partial(self._profile_store, snapshot=snapshot, rig_name=rig_name))
            profile.skill_bank = partial(self._skill_bank, catalog.launches, stores)
        try:
            profile.call, profile.values = profile.entry.resolve(arguments, profile.parameters)
        except EntryError as exc:
            raise Refused(str(exc)) from None
        profile.options = compatible_skills(profile, catalog, self._sides)
        if profile.entry.name in catalog.profiles:
            profile.task_arguments = profile.call
        if not profile.options and not self.agent_image:
            raise Refused(f"{skill} requires an agent image to design skills")
        return profile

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
            skill = message.get("skill") or ""
            resolved = self.resolve(skill, message.get("arguments"))
            return resolved.to_json("resolved")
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
                if hello.get("agent_mode") != "continuous" or hello.get("profile") != entry.name:
                    raise Refused("Run requires a continuous rollout profile. Reload the dashboard and session")
                tools = {"rate_hz": self.rate_hz, "max_joint_vel": self.max_joint_vel, **self.tools}
                rig = self._rig_factory(rig_name, self._sides(entry, resolution.parameters),
                                        task=entry.task, cameras=entry.images,
                                        depth=list(entry.stream_names.values()),
                                        parameters=copy.deepcopy(resolution.parameters), skills=resolution.skills,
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
            launch_id = uuid.uuid4().hex
            # An omitted arm depends on live measurements at validation time.
            # Only preview commands specifying the entire rig.
            ordered = (hello.get("ordered_targets") is True and set(rig.sides) == set(hello["sides"]))
            timing = {"ordered_rate_hz": rig.rate_hz} if ordered else {}
            ws.send(_encode({**resolution.to_json("accept"), "launch_id": launch_id, **timing,
                             "worker_image": getattr(resolution.skills, "image", None)}))
            start = _decode(ws.recv(timeout=START_TIMEOUT_S))
            if (start or {}).get("type") != "start":
                log.info("run %s ended before it started (%s)", run_id, (start or {}).get("type"))
                return
            if ordered and "lookahead_steps" in start:
                hello = {**hello, "lookahead_steps": start["lookahead_steps"]}
            episode = self._episode_factory(ws, hello)
            if names := os.environ.get("DFC_TOOL_PREWARM"):
                threading.Thread(target=_prewarm, args=(rig.tools, names),
                                 name="tool-prewarm", daemon=True).start()
            self._run(episode, hello, run_id, resolution, rig, launch_id, self.agent, rig_name,
                      start["origin"])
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
                self._current_decisions = None
            self._run_lock.release()

    def _run(self, episode, hello: dict, run_id: str, resolution: Resolution, rig, launch_id,
             agent, rig_name, origin) -> None:
        from .execute import ERROR_LIMIT, jsonable, run_episode

        entry = resolution.entry
        streams_dir = str(hello.get("streams_dir") or "")
        # <runtime>/<run_id>/streams: the run's own registry lives two levels up.
        runtime_dir = str(Path(streams_dir).parent.parent) if streams_dir else self.runtime_dir
        started = time.time()
        with self._lock:
            self.current = {"run_id": run_id, "launch_id": launch_id, "profile": entry.name,
                            "skill": None, "commit": resolution.state.commit,
                            "task": hello.get("task_name") or hello.get("task"),
                            "agent_mode": agent.mode if agent else "off",
                            "arguments": resolution.values, "started": started, "results": {},
                            "lookahead_steps": hello.get("lookahead_steps"),
                            "dry_run": bool(hello.get("dry_run"))}
        log.info("run %s: %s at %s %s%s", run_id, entry.name, resolution.state.short,
                 json.dumps(resolution.values), " (dry run)" if hello.get("dry_run") else "")
        self._cancel = threading.Event()
        if self._stop.is_set():
            self._cancel.set()
        policy_streams = None
        report: dict = {"error": None, "finished": False, "results": {}}
        decisions = None
        designs = None
        try:
            if agent:
                decisions = agent.begin(launch_id, self._cancel)
                with self._lock:
                    self._current_decisions = decisions
            try:
                if not self.worker_image:
                    policy_streams = self._policy_streams_factory(runtime_dir, run_id, entry.stream_names)
            except Exception as exc:  # noqa: BLE001 - the skill says if it needs them
                log.warning("depth streams for %s unavailable: %s", entry.name, exc)

            def progress(partial: dict) -> None:
                results = partial.get("results") or {}
                state = partial.get("rollout")
                with self._lock:
                    if self.current is not None:
                        self.current["results"] = results
                        if partial.get("designs"):
                            self.current["designs"] = partial["designs"]
                            self._saved_skills[entry.name] = partial["designs"]
                        if state:
                            self.current["rollout"] = state
                            self.current["skill"] = state["skill"] if state["state"] == "running" else None
                if state:
                    results = {**results, "_rollout": state}
                frame = _encode({"type": "progress", "results": results})
                if len(frame) <= MAX_PROGRESS_BYTES:
                    episode._send({"type": "progress", "results": results})

            programs = None
            if self.agent_image:
                from .isolated import program_rig

                programs = (program_rig(rig, self.agent_image, resolution.calibration), rig_name, entry)
                # Fixed here for the whole launch: the active profile can change while it runs.
                memory_scope, agent_profile = self._design_scope(rig_name, resolution), self._agent_profile()
                designs = self._design_store(rig_name, resolution, scope=memory_scope)
            report = run_episode(episode, rig, policy_streams=policy_streams,
                                 on_first=lambda observation: self._first_frames(
                                     launch_id, hello, entry, resolution, episode, observation, started),
                                 programs=programs, designs=designs, scene=self._sim_scene(),
                                 skill_bank=resolution.skill_bank,
                                 depth=True, stop=self._cancel, on_progress=progress,
                                 skills=resolution.options, decisions=decisions, origin=origin,
                                 task_arguments=resolution.task_arguments,
                                 isolated=(rig_name, entry) if self.worker_image else None)
        except Exception as exc:  # noqa: BLE001 - a server bug must not leave the run hanging
            log.exception("run %s failed", run_id)
            report = {"error": f"skill server: {type(exc).__name__}: {exc}", "finished": False,
                      "results": {}}
            if getattr(episode, "active", False):
                episode.done(success=False, note=report["error"][:500],
                             error=report["error"][:ERROR_LIMIT])
        finally:
            if decisions:
                decisions.end(str(report.get("error") or report.get("end_reason") or "done"),
                              report.get("results"))
                report["decisions"] = decisions.log
            if policy_streams is not None:
                try:
                    policy_streams.close()
                except Exception:  # noqa: BLE001
                    pass
        report["launch_id"] = launch_id
        report["agent_mode"] = agent.mode if agent else "off"
        report["agent_model"] = decisions.model if decisions else None
        if designs is not None and not hello.get("dry_run"):
            # The independent reviewer may run after the profile or rig has changed.
            report["memory_scope"], report["agent_profile"] = memory_scope, agent_profile
            try:
                designs.remember_failure(report)
            except Exception:  # noqa: BLE001 - the original run report must survive a failed memory write
                log.exception("Could not save the failure memory for launch %s", launch_id)
        self._record(run_id, hello, resolution, report, started, jsonable)

    @staticmethod
    def _sim_scene():
        """The simulated table of this server's session, when it has one. Never on a real rig."""
        if not os.environ.get("DFC_SIM_WORLD"):
            return None
        from dual_flexiv_control.real2sim.tower_world import Scene

        return Scene()

    def _first_frames(self, launch_id, hello, entry, resolution: Resolution, episode, observation,
                      started: float) -> None:
        """Give the sim agent the scene a real rollout starts from. Files are written off this thread."""
        if hello.get("dry_run") or os.environ.get("DFC_SIM_WORLD"):
            return  # nothing real to look at
        prefix = "observation.images."
        images = {key[len(prefix):]: value for key, value in observation.items() if key.startswith(prefix)}
        depth = None
        try:  # the rig's own depth of the resting scene, when it has one right now
            shot = observation["scene_depth"]() if callable(observation.get("scene_depth")) else None
            if shot is not None:
                import numpy as np

                depth = np.where(shot.valid, shot.depth_m, 0.).astype(np.float32)
        except Exception:  # noqa: BLE001 - the colour frames are enough
            depth = None
        meta = {"task": entry.task, "profile": entry.name, "started": started,
                "instruction": str(getattr(episode, "instruction", "") or ""),
                "parameters": copy.deepcopy(resolution.parameters)}

        def write():
            try:
                from dual_flexiv_control.real2sim.layouts import Store

                Store(self.runtime_dir).write_rollout(launch_id, meta, images, depth)
            except Exception as exc:  # noqa: BLE001 - the rollout does not depend on it
                log.warning("could not save the first frames of launch %s: %s", launch_id, exc)

        threading.Thread(target=write, name="sim-first-frames", daemon=True).start()

    def _record(self, run_id, hello, resolution: Resolution, report: dict, started: float,
                jsonable) -> None:
        entry = resolution.entry
        images = {key: report.pop(key, None) for key in ("before", "after")}
        # Never attribute an attempt's outcome to the operator's profile.
        attempts = report.get("attempts", [])
        success = False if report.get("error") else None
        summary = {
            "t": time.time(), "run_id": run_id, "profile": entry.name, "skill": None,
            "attempt_count": len(attempts),
            "launch_id": report["launch_id"], "agent_mode": report["agent_mode"],
            "agent_model": report["agent_model"],
            "worker_image": getattr(resolution.skills, "image", None),
            "agent_image": self.agent_image,
            "parameters_sha256": resolution.parameters_sha256,
            "commit": resolution.state.commit, "dirty": resolution.state.dirty,
            "source_sha": entry.source_sha, "library_sha": resolution.skills.digest(),
            "arguments": resolution.values, "parameters_file": resolution.parameters_path,
            "task": hello.get("task_name") or hello.get("task"), "dry_run": bool(hello.get("dry_run")),
            "started": started, "seconds": round(time.time() - started, 2), "success": success,
            "status": report.get("end_reason"), "error": report.get("error"),
            "finished": bool(report.get("finished")), "end_reason": report.get("end_reason"),
        }
        folder = self.runs_dir / report["launch_id"]
        programs = report.pop("programs", {})
        try:
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "report.json").write_text(json.dumps({**summary, **jsonable(report)},
                                                           indent=2, default=str))
            for name, source in programs.items():
                (folder / f"{name}.source.py").write_text(source)
            for name in {a["skill"] for a in attempts if "program_sha256" not in a}:
                (folder / f"{name}.source.py").write_text(resolution.options[name].entry.source)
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
            history = [{k: a.get(k) for k in ("skill", "status", "success", "error", "outcome",
                                              "source_sha", "arguments", "design_revision",
                                              "program_sha256")} for a in attempts]
            self.ledger.append({**summary, "attempts": history})
        except OSError as exc:
            log.error("could not append to the run ledger: %s", exc)
        decisions = self._current_decisions
        history = decisions.inspection()["decisions"] if decisions else []
        with self._lock:
            self.last_run = {**summary, "results": jsonable(report.get("results") or {}),
                             "designs": report.get("designs", {}), "rollout": report.get("rollout")}
            self._last_decisions = history
        log.info("run %s: %s, success=%s, status=%s%s", run_id,
                 "finished" if summary["finished"] else "ended", success, summary["status"],
                 f", error: {summary['error']}" if summary["error"] else "")

    # -- HTTP reads on the same port ---------------------------------------------------

    def http(self, path: str) -> tuple[int, dict]:
        """``(status code, JSON body)`` for a GET; nothing here changes anything."""
        url = urlsplit(path)
        parts = [part for part in url.path.split("/") if part]
        try:
            if parts in ([], ["status"]):
                return 200, self.status()
            if parts == ["inspection"]:
                return 200, self.inspection()
            if parts == ["catalog"]:
                return 200, self.catalog_json()
            if len(parts) == 2 and parts[0] == "files":
                return 200, self.file_source(unquote(parts[1]))
            if len(parts) == 3 and parts[0] == "skills" and parts[2] == "source":
                return 200, self.source(parts[1])
            if len(parts) == 3 and parts[0] == "profiles":
                if parts[2] == "source":
                    return 200, self.profile_source(unquote(parts[1]))
                if parts[2] == "memories":
                    return 200, self.profile_memories(unquote(parts[1]))
                if parts[2] == "scope":
                    return 200, self.profile_scope(unquote(parts[1]))
            if (len(parts) == 5 and parts[0] == "profiles" and parts[2] == "designs"
                    and parts[4] == "source"):
                revisions = parse_qs(url.query, keep_blank_values=True).get("revision", [])
                if len(revisions) != 1 or not re.fullmatch(r"[1-9][0-9]{0,8}", revisions[0]):
                    raise ValueError("Supply one positive skill revision")
                return 200, self.design_source(unquote(parts[1]), unquote(parts[3]), int(revisions[0]))
            if parts == ["runs"]:
                query = parse_qs(url.query)
                skill = (query.get("skill") or [None])[0]
                limit = int((query.get("limit") or ["50"])[0])
                return 200, {"runs": self.ledger.records(skill, limit=max(1, min(limit, 1000)))}
        except Refused as exc:
            return 404, {"error": str(exc)}
        except ValueError as exc:
            return 400, {"error": str(exc)}
        return 404, {"error": f"no such path {url.path!r}; try /catalog, /status, /inspection, "
                              "/files/<name>, /skills/<name>/source, /profiles/<profile>/source, "
                              "/profiles/<profile>/designs/<name>/source?revision=N, "
                              "/profiles/<profile>/memories, /profiles/<profile>/scope or /runs?skill=<name>"}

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
        if self.agent:
            self.agent.close()


def serve(server: SkillServer, host: str = "127.0.0.1", port: int = DEFAULT_PORT):
    """Serve until interrupted (localhost only: skills read this machine's shared memory)."""
    from websockets.sync.server import serve as ws_serve

    with ws_serve(server.handle, host, port, compression=None, max_size=1 << 20,
                  process_request=server.process_request) as ws_server:
        if server.agent:
            server.agent.start()
        server.watch()
        ws_server.serve_forever()
