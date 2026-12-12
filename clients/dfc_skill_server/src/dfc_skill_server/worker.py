"""Entrypoint inside the worker image. Never import candidate skill files on the host."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import runpy
import socket
import sys
import threading
import time

import numpy as np

from dual_flexiv_control.policy.code import CodePolicy, SkillError, compile_program, load_skill_library
from dual_flexiv_control.sandbox import receive, send
from dual_flexiv_control.tools import transport

from .catalog import Catalog
from .decisions import request_for
from .execute import jsonable, preflight
from .rig import Rig

ROOT = Path("/inputs")


def describe(skills):
    catalog = Catalog.build(skills)
    return {"entries": {name: asdict(e) for name, e in catalog.entries.items()},
            "problems": catalog.problems, "helpers": catalog.helpers(), "digest": skills.digest()}


def probe(skills):
    decide = runpy.run_path(str(ROOT / "probe.py"))["decide"]
    cases = json.loads((ROOT / "cases.json").read_text())
    return {"results": {c["id"]: decide(skills, c) for c in cases}}


class FrozenStreams:
    """Explicit depth arrays and capture ages at the recorded observation."""

    def __init__(self, obs, names=None):
        self.obs = obs
        self.keys = (tuple(names) if names is not None else
                     tuple(key.removeprefix("stream.") for key in obs if key.startswith("stream.")))

    def age_s(self, name):
        age = self.obs.get(f"stream_age_s.{name}")
        return None if age is None else float(age)

    def read(self, name, max_age_s):
        from dual_flexiv_control.policy_streams import PolicyStreamError

        age = self.age_s(name)
        if name not in self.keys or age is None or not 0 <= age <= max_age_s:
            raise PolicyStreamError(f"{name} missing or stale in frozen observation")
        return self.obs[f"stream.{name}"].copy()

    def close(self):
        pass


def check(skills):
    """Offline generator check against frozen observations, without tool endpoints."""
    from dual_flexiv_control import rig_calibration

    job = json.loads((ROOT / "check.json").read_text())
    workspace = ROOT / "workspace.json"
    held = job.get("seed")
    options = {}
    if held is not None:
        if skills.digest() != job["digest"]:
            raise ValueError("preflight library digest mismatch")
        # Already composed with the launch calibration, exactly as in live().
        parameters = job["parameters"]
        options.update(cameras=job["cameras"], depth=list(job["depth"].values()),
                       rate_hz=job["rate_hz"], max_joint_vel=job["max_joint_vel"])
    else:
        calibration = rig_calibration.read(workspace) if workspace.exists() else {}
        parameters = rig_calibration.compose(calibration, job["parameters"])
    rig = Rig.from_config(job["rig"], job["sides"], skills=skills, task=job.get("task"),
                          parameters=parameters, **options,
                          workspace_file=str(workspace) if workspace.exists() else None)
    if held is not None and rig.layout.action_names != job["actions"]:
        raise ValueError("host and worker action layouts differ")
    with np.load(ROOT / "observation.npz", allow_pickle=False) as archive:
        obs = dict(archive)
    if "scene.t_ns" in obs:
        from dual_flexiv_control.scene_depth import SceneDepthShot

        depth = obs["scene.depth_m"]
        obs["scene_depth"] = SceneDepthShot(obs["scene.left"], depth, np.isfinite(depth) & (depth > 0),
                                             int(obs["scene.t_ns"]))
    streams = FrozenStreams(obs, job.get("depth"))
    home = {side: np.asarray(q, dtype=float) for side, q in job.get("home", {}).items()}
    report = preflight(rig, (ROOT / "program.py").read_text(), "program.py", obs,
                       stop_after_rows=job.get("rows"), policy_streams=streams if streams.keys else None,
                       held=held, home=home,
                       max_seconds=job["rows"] / rig.rate_hz if held is not None else 120.0)
    if held is not None:
        report["continuous_version"] = 2
    return report


def live(sock, skills):
    from .shared import receive_streams

    job = receive(sock)
    if skills.digest() != job["digest"]:
        raise ValueError("live library digest mismatch")
    sock.settimeout(5)
    streams, depth = receive_streams(sock, job["depth"])
    try:
        rig = Rig.from_config(job["rig"], job["sides"], task=job["task"], skills=skills,
                              cameras=job["cameras"], depth=list(job["depth"].values()),
                              rate_hz=job["rate_hz"], parameters=job["parameters"],
                              workspace_file=str(ROOT / "workspace.json") if job["workspace"] else None)
        if rig.layout.action_names != job["actions"]:
            raise ValueError("host and worker action layouts differ")

        # Pulse only during local computation. During an RPC the host is responsible
        # for the decision/tool deadline. Never interleave frames on this connection.
        lock = threading.Lock()
        finished = threading.Event()
        computing = threading.Event()

        def heartbeat():
            while not finished.wait(0.4):
                if computing.is_set() and lock.acquire(blocking=False):
                    try:
                        if computing.is_set():
                            send(sock, {"type": "heartbeat"})
                    except OSError:
                        return
                    finally:
                        lock.release()

        def infer(name, arrays, **kw):
            with lock:
                send(sock, {"type": "tool", "name": name, "data": transport.encode(arrays, kw)})
                reply = receive(sock, 180)
            if "tool_error" in reply:
                raise transport.ToolError(reply["tool_error"])
            return transport.decode(reply["data"])[0]

        for name in rig.tools.names:
            getattr(rig.tools, name)._endpoint.infer = partial(infer, name)

        robot = rig.robot({s: np.asarray(q) for s, q in job["home"].items()}, policy_streams=depth)
        robot.agent.mode = job["mode"]
        if job.get("seed") is not None:
            robot.seed_target(**job["seed"])

        def observe():
            return rig.observation(streams, task=job["instruction"], depth=True)

        def decide(decision):
            with lock:
                send(sock, {"type": "decision", "request": request_for(decision)})
                reply = receive(sock, 130)
            if not decision.notify and job["mode"] != "shadow":
                robot._observe(observe())
            return reply["choice"]

        run = compile_program(job["source"], job["filename"], skills=skills)
        policy = CodePolicy(run, robot, chunk_steps=1, decide=decide,
                            continuous=job.get("continuous", False))
        send(sock, {"type": "ready", "continuous_version": 2})
        last_results = None
        threading.Thread(target=heartbeat, daemon=True).start()
        try:
            # A suspended generator can wait for the operator or a new peer.
            # Closing the host socket still wakes this read immediately.
            while receive(sock, float("inf") if policy.handoff else 180)["type"] == "step":
                computing.set()
                try:
                    row = policy.infer(observe())[0]
                except SkillError as exc:
                    with lock:
                        send(sock, {"type": "skill_error", "error": str(exc)[:4000],
                                    "results": jsonable(robot.results)})
                    break
                finally:
                    computing.clear()
                message = {"type": "target", "t_ns": time.monotonic_ns(), "row": row.tolist(),
                           "force": robot.grip_force_limits, "finished": policy.finished,
                           "handoff": policy.handoff}
                if policy.continuous:
                    message["commanded_grippers"] = sorted(robot.commanded_grippers)
                results = jsonable(robot.results)
                if results != last_results:
                    message["results"] = last_results = results
                with lock:
                    send(sock, message)
                if policy.finished:
                    break
        finally:
            finished.set()
            policy.close()
    finally:
        streams.close()


def main():
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(str(ROOT / "worker.sock"))
        try:
            job = sys.argv[1]
            if job == "docs":
                from .tool_docs import reference

                send(sock, {"topics": reference()})
                return
            skills = load_skill_library(ROOT / "skills")
            if job == "live":
                live(sock, skills)
            else:
                send(sock, {"catalog": describe, "probe": probe, "check": check}[job](skills))
        except Exception as exc:
            send(sock, {"worker_error": f"{type(exc).__name__}: {exc}"[:4000]})


if __name__ == "__main__":
    main()
