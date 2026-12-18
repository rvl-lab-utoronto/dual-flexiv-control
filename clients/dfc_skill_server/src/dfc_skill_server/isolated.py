"""Host side of the optional Docker skill backend. The host retains the Episode."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from queue import Queue, Empty
import threading
import time

import numpy as np

from dual_flexiv_control.policy.code import SkillError, SkillLibrary
from dual_flexiv_control.sandbox import Worker, offline, send
from dual_flexiv_control.tools import GPU_CLIENTS, transport

from . import model_rpc
from .catalog import Argument, Catalog, Entry
from .execute import jsonable
from .library import files_at
from .shared import send_streams
from .timeouts import timeout_setting

_HEARTBEAT_TIMEOUT_S = 2.0
_MAX_TARGET_AGE_MS = 50


class ProgramInputs(SkillLibrary):
    """Reuse the resolved launch sources and calibration even with a native catalogue."""

    def __init__(self, skills, image, calibration):
        super().__init__(skills.directory, load=False)
        self._files = {"skills/" + Path(k).name: v for k, v in skills.files().items()}
        if self.digest() != skills.digest():
            raise ValueError("agent library digest mismatch")
        self.image = image
        self._inputs = {k: v.encode() for k, v in self._files.items()}
        if calibration is not None:
            self._inputs["workspace.json"] = json.dumps(calibration, allow_nan=False).encode()

    def inputs(self):
        return self._inputs.copy()


def program_rig(rig, image, calibration):
    """A separate rig view for analysis, frozen checks and generated attempts."""
    if not image:
        raise ValueError("agent programs require a worker image")
    view = copy.copy(rig)
    view.skills = ProgramInputs(rig.skills, image, calibration)
    view.workspace_file = "/inputs/workspace.json" if calibration is not None else None
    return view


class Snapshot(SkillLibrary):
    """Source only. Signature inspection, loading and execution happen inside Docker."""

    def __init__(self, repo, commit, image):
        super().__init__(Path(repo) / "skills", load=False)
        self._files = files_at(repo, commit)
        result = offline(image, self.inputs(), "catalog", 30)
        self.image = result["image_id"]
        if result["digest"] != self.digest():
            raise ValueError("catalogue and snapshot hashes differ")
        entries = {}
        for name, data in result["entries"].items():
            data["arguments"] = {k: Argument(**v) for k, v in data["arguments"].items()}
            path = "skills/" + Path(data["filename"]).name
            if data["source"] != self._files[path] or name != data["name"]:
                raise ValueError("unexpected skill metadata")
            data["filename"] = str(Path(repo) / path)
            entries[name] = Entry(**data)
        self.catalog = Catalog(entries, self, result["problems"])
        self.catalog.helpers = lambda: result["helpers"]

    def names(self):
        return sorted([*self.catalog.entries, *(h["name"] for h in self.catalog.helpers())])

    def inputs(self):
        return {path: text.encode() for path, text in self.files().items()}


class RemotePolicy:
    """Request one row at a time. No action queue or network sockets in the worker."""

    def __init__(self, rig, robot, episode, source, filename, home, rig_name, entry,
                 decisions, stopped, *, continuous=False, seed=None):
        self.rig, self.robot, self.decisions = rig, robot, decisions
        self._model_query = model_rpc.host_query(episode.streams, rig.sides)
        if seed is not None and not continuous:
            raise ValueError("a seed requires a continuous rollout")
        if seed is not None:
            # Validate the very first worker mask against the inherited grip.
            self.robot.seed_target(**seed)
        self.continuous = continuous
        self.step_timeout_s = (timeout_setting("DFC_CAP_STEP_TIMEOUT_S", 120.0)
                               if continuous else 30.0)
        self.handoff = None
        self.finished = False
        self.latencies = []
        files = rig.skills.inputs()
        if rig.workspace_file and "workspace.json" not in files:
            files["workspace.json"] = Path(rig.workspace_file).read_bytes()
        self.worker = Worker(rig.skills.image, files, "live", stopped=stopped)
        try:
            send(self.worker.sock, {
                "source": source, "filename": filename, "digest": rig.skills.digest(),
                "continuous": continuous, "seed": jsonable(seed),
                "home": {side: np.asarray(q).tolist() for side, q in home.items()},
                "rig": rig_name, "sides": list(rig.sides), "task": entry.task,
                "instruction": episode.instruction, "mode": decisions.mode if decisions else "off",
                "cameras": list(rig.cameras), "rate_hz": rig.rate_hz, "depth": entry.stream_names,
                "actions": rig.layout.action_names, "parameters": rig.parameters,
                "workspace": bool(rig.workspace_file)})
            send_streams(self.worker.sock, episode.streams, rig.sides, rig.cameras, entry.stream_names)
            ready = self.worker.receive(30)
            if ready.get("type") != "ready":
                raise RuntimeError("worker did not become ready")
            if continuous and ready.get("continuous_version") != 2:
                raise RuntimeError("rebuild the worker image for continuous rollouts")
        except BaseException:
            self.close()
            raise

    def _tool(self, message):
        name = message["name"]
        if name not in ("sam3", "foundationstereo", "foundationstereo_fast", *GPU_CLIENTS):
            raise ValueError("unknown perception tool")
        arrays, kw = transport.decode(message["data"])
        kw.pop("version")
        endpoint = getattr(self.rig.tools, name)._endpoint
        responses = Queue(maxsize=1)

        def call():
            try:
                result = endpoint.infer(arrays, **kw)
                responses.put({"data": transport.encode(result, {})})
            except Exception as exc:
                responses.put({"tool_error": str(exc)[:2000]})

        # A stalled HTTP request must not keep the host renewing a dead worker's target.
        threading.Thread(target=call, daemon=True).start()
        deadline = time.monotonic() + endpoint.timeout_s + endpoint.busy_wait_s
        while not self.worker.stopped() and self.worker.process.poll() is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("perception deadline exceeded")
            try:
                response = responses.get(timeout=0.1)
            except Empty:
                continue
            send(self.worker.sock, response)
            return
        raise RuntimeError("worker stopped during perception")

    def _step_message(self, deadline, last_heartbeat):
        """Only a responsive continuous worker can exhaust a recoverable compute budget."""
        worker = self.worker
        remaining = deadline - time.monotonic()
        try:
            return worker.receive(min(_HEARTBEAT_TIMEOUT_S, remaining))
        except TimeoutError:
            now = time.monotonic()
            # A lost heartbeat, failed transport, or Stop still ends the rollout.
            if (not self.continuous or remaining >= _HEARTBEAT_TIMEOUT_S or now < deadline
                    or last_heartbeat is None or now - last_heartbeat >= _HEARTBEAT_TIMEOUT_S
                    or worker.stopped() or worker.process.poll() is not None):
                raise
            raise SkillError(
                f"Skill timed out after {self.step_timeout_s:g} seconds without a new action. "
                "The skill was stopped and its queued steps cleared. The last command is held. "
                "Inspect the current state and split long computations into smaller attempts."
            ) from None

    def infer(self, observation):
        self.handoff = None
        worker = self.worker
        send(worker.sock, {"type": "step"})
        deadline = time.monotonic() + self.step_timeout_s
        last_heartbeat = None
        while True:
            msg = self._step_message(deadline, last_heartbeat)
            kind = msg.get("type")
            if kind == "heartbeat":
                last_heartbeat = time.monotonic()
                continue
            if kind == "target":
                break
            if kind == "skill_error" and self.continuous:
                if not isinstance(msg.get("results"), dict) or not isinstance(msg.get("error"), str):
                    raise ValueError("invalid worker skill error")
                self.robot.results = msg["results"]
                raise SkillError(msg["error"][:4000])
            if kind == "model":
                # Numerical queries are part of this step. They don't extend
                # the step deadline or count as heartbeats.
                model_rpc.respond(worker, self._model_query, msg)
                continue
            if kind == "tool":
                self._tool(msg)
            elif kind == "decision" and self.decisions:
                choice = self.decisions.ask(msg["request"], lambda: worker.stopped()
                                            or worker.process.poll() is not None)
                send(worker.sock, {"choice": choice})
            else:
                raise RuntimeError("invalid worker request")
            deadline = time.monotonic() + self.step_timeout_s
            last_heartbeat = None
        stamp = msg["t_ns"]
        if type(stamp) is not int or stamp <= 0:
            raise ValueError("invalid worker target timestamp")
        age = (time.monotonic_ns() - stamp) / 1e6
        if age < 0 or (not self.continuous and age > _MAX_TARGET_AGE_MS):
            raise RuntimeError(f"stale worker target ({age:.2f} ms)")
        row = np.asarray(msg["row"], dtype=np.float64)
        if row.shape != (self.rig.layout.dim,) or not np.isfinite(row).all():
            raise ValueError("invalid sandbox action row")
        force = msg["force"]
        if any(k not in self.rig.sides or (v is not None and (type(v) not in (int, float)
                or not np.isfinite(v) or v <= 0)) for k, v in force.items()):
            raise ValueError("invalid grip force")
        if self.continuous:
            grippers = msg.get("commanded_grippers")
            if (not isinstance(grippers, list) or any(side not in self.rig.sides for side in grippers)
                    or not self.robot.commanded_grippers.issubset(grippers)):
                raise ValueError("invalid worker gripper mask")
        handoff = msg.get("handoff")
        if handoff is not None:
            if (not self.continuous or msg["finished"] or not isinstance(handoff, str)
                    or not handoff.strip() or len(handoff) > 1000):
                raise ValueError("invalid worker handoff")
        if age > _MAX_TARGET_AGE_MS:
            # The generator already advanced past this command. Discard the
            # entire step and let Rollout close it, never skip to the next row.
            raise SkillError(
                f"Discarded stale worker target ({age:.2f} ms, limit {_MAX_TARGET_AGE_MS} ms). "
                "Skill stopped and queued steps cleared. Holding the previous command, "
                "including grip and grip force. Arm wrenches are cleared. Inspect the current state before choosing another skill."
            )
        profiles = msg.get("controllers", {})
        if (not isinstance(profiles, dict) or set(profiles) - set(self.rig.sides)
                or set(getattr(self.robot, "controllers", {})) - set(profiles)):
            raise ValueError("invalid worker controller sides")
        if profiles:
            # The isolated program is not trusted to use the public Robot API.
            from dual_flexiv_control.control.dynamic import validate_profile

            profiles = {side: validate_profile(profile) for side, profile in profiles.items()}
            self.robot._controllers = profiles
        self.latencies.append(age)
        if self.continuous:
            self.robot.commanded_grippers = frozenset(grippers)
        self.robot.grip_force_limits = force
        if "results" in msg:
            self.robot.results = msg["results"]
        self.finished = msg["finished"]
        self.handoff = handoff
        return row[None]

    def close(self):
        self.worker.close()
