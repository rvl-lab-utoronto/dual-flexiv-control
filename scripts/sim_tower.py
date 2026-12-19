#!/usr/bin/env python3
"""One agent episode of the three-layer Jenga task on a simulated table.

Starts a private skill server and a ``runtime.sim=true`` session whose static
camera is rendered from simulated blocks (``real2sim.tower_world``), launches
the saved skill with the configured agent attached, and stops the run when the
ground-truth tower stands or the time limit passes. Nothing here connects to
an arm, a gripper or a camera, and the live runtime directory is only read.

    .venv/bin/python scripts/sim_tower.py --root outputs/sim-tower --episode 1 --seed 1

The private runtime under ``--root`` persists between episodes, so skills,
notes and reviews carry over as they do on the rig.
"""

import argparse
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from contextlib import suppress
from http.client import HTTPConnection
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIENTS = [REPO / "clients" / name / "src" for name in ("dfc_policy_client", "dfc_skill_server", "dfc_program_server")]
sys.path[:0] = [str(REPO / "src"), *map(str, CLIENTS)]

START_Q = {  # where the arms rested when the last recorded tower episode began
    "left": [-1.0249, -1.0548, 1.1691, 2.0099, -0.2166, 0.9276, -1.4958],
    "right": [0.9383, -0.6913, -0.5466, 2.2607, -0.5628, 0.8706, -0.6193],
}


def prepare(root, live):
    """Copy the rig calibration, the operator's prompts and the skill stores once."""
    runtime = root / "runtime"
    if (runtime / "agent/designs/designs.sqlite3").exists():
        return runtime
    (runtime / "agent/designs").mkdir(parents=True, mode=0o700)
    (runtime / "agent").chmod(0o700)
    shutil.copytree(live / "calibrations", runtime / "calibrations")
    for name in ("system_prompt.txt", "reviewer_prompt.txt"):
        shutil.copy2(live / "agent" / name, runtime / "agent" / name)
        (runtime / "agent" / name).chmod(0o600)
    for name in ("designs.sqlite3", "simulations.sqlite3"):
        source = sqlite3.connect(f"file:{live / 'agent/designs' / name}?mode=ro", uri=True)
        target = sqlite3.connect(runtime / "agent/designs" / name)
        with target:
            source.backup(target)
        source.close()
        target.close()
    (runtime / "agent/auto-attach.yaml").write_text(
        "agent: astra63\nlogin_shell: true\nsend_images: true\n"
        f"design_reviewer: {REPO / 'scripts/dfc-reflect'}\n")
    return runtime


def generated_pile(live, task, parameters, seed):
    """A starting scene from the sim agent's generator for this task, read from the live runtime."""
    from dual_flexiv_control.real2sim import layouts
    from dual_flexiv_control.real2sim.sysid import codebox

    path = live / "agent/sim/generators" / task / "current.json"
    if not path.is_file():
        raise SystemExit(f"the sim agent has saved no generator for {task} under {live}")
    saved = json.loads(path.read_text())
    enabled = [axis["name"] for axis in saved["axes"] if axis.get("enabled", True)]
    image = codebox.resolve_image(os.environ.get("DFC_AGENT_IMAGE", "dfc-policy:agent"))
    scene = layouts.sample(image, saved["source"], parameters, seed, enabled, picture=False)
    return scene["blocks"], {"revision": saved["revision"], "enabled": enabled, "settling": scene["report"]}


def write_world(folder, runtime, seed, generated=None):
    from omegaconf import OmegaConf

    from dual_flexiv_control.real2sim import tower_world

    folder.mkdir(parents=True, exist_ok=True)
    parameters = json.loads((runtime / "calibrations/static_stereo.json").read_text())
    parameters.update(json.loads((runtime / "calibrations/wooden_jenga_right.parameters.json").read_text()))
    rig = OmegaConf.load(REPO / "src/dual_flexiv_control/conf/rig/bimanual.yaml")
    arms = {str(rig.arms[side].serial): {"side": side, "q": START_Q[side], "jaw": side == "right"}
            for side in ("left", "right")}
    spec = {"camera": "static", "seed": seed, "parameters": parameters, "width": 0., "arms": arms}
    if generated:
        spec["blocks"], spec["generator"] = generated_pile(*generated, parameters, seed)
    else:
        spec["blocks"] = tower_world.pile(parameters, seed)
    path = folder / "world.json"
    path.write_text(json.dumps(spec))
    for stale in ("state.f64", "depth.f32", "blocks.jsonl"):
        (folder / stale).unlink(missing_ok=True)
    spec["dir"] = folder
    tower_world.open_state(spec, create=True)
    return path, spec


def last_blocks(folder):
    path = folder / "blocks.jsonl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 8192))
        lines = f.read().splitlines()
    return json.loads(lines[-1]) if lines else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--live", type=Path, default=REPO / "runtime", help="runtime directory to copy from, read only")
    parser.add_argument("--port", type=int, default=28110)
    parser.add_argument("--minutes", type=float, default=25.)
    parser.add_argument("--profile", default="jenga_tower_bimanual", help="launch profile of the skill library")
    parser.add_argument("--task", default="jenga_tower_bimanual")
    parser.add_argument("--no-run", action="store_true", help="bring the session up, save one frame and exit")
    parser.add_argument("--no-agent", action="store_true", help="do not attach the configured agent to this run")
    parser.add_argument("--generated", action="store_true",
                        help="start from the sim agent's environment generator for --task (read from --live) "
                             "instead of the built-in knocked-over tower")
    args = parser.parse_args()

    from dual_flexiv_control.real2sim import tower_world
    from dual_flexiv_control.session_socket import SessionClient

    root = args.root.resolve()
    runtime = prepare(root, args.live.resolve())
    folder = root / f"ep{args.episode:02d}"
    world, spec = write_world(folder, runtime, args.seed,
                              (args.live.resolve(), args.task) if args.generated else None)
    parameters = spec["parameters"]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, [REPO / "src", *CLIENTS])),
        PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
        MUJOCO_GL="egl", DFC_SIM_WORLD=str(world),
        DFC_SKILLS_DIR=str(Path.home() / "cap-skills/skills"),
        DFC_AGENT_IMAGE=os.environ.get("DFC_AGENT_IMAGE", "dfc-policy:agent"),
    )
    procs = {}
    attach = runtime / "agent/auto-attach.yaml"
    if args.no_agent and attach.exists():
        attach.rename(attach.with_suffix(".off"))

    def start(name, command):
        log = (folder / f"{name}.log").open("w")
        procs[name] = subprocess.Popen(list(map(str, command)), env=env, cwd=REPO, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)

    def say(*message):
        print(time.strftime("%H:%M:%S"), *message, flush=True)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)  # a background job ignores SIGINT
    owner = None
    try:
        start("skills", [sys.executable, "-m", "dfc_skill_server", "--runtime-dir", runtime, "--port", args.port])
        start("daemon", [sys.executable, "-m", "dual_flexiv_control.session", "--detached", "--on-orphan=shutdown",
                         "rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={runtime}",
                         f"recording.root={root / 'datasets'}", "runtime.save_grace_s=120"])

        def wait_for(what, check, timeout):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for name, proc in procs.items():
                    if proc.poll() is not None:
                        raise RuntimeError(f"{name} exited with {proc.returncode}, see {folder / name}.log")
                value = check()
                if value:
                    return value
                time.sleep(.2)
            raise TimeoutError(f"timed out waiting for {what}")

        owner = SessionClient(runtime, owner=True, ping_period_s=.5)
        wait_for("the session socket", owner.connect, 120)
        wait_for("the session to reach viewing", lambda: (owner.state or {}).get("state") == "viewing", 120)
        state = owner.state
        if not state.get("sim"):
            raise RuntimeError("the session is not simulated, refusing to continue")
        say("session", state["run_id"], "sim", state["sim"], "arms down", state.get("arms_down"),
            "cameras down", state.get("cameras_down"))

        def inspection():
            conn = HTTPConnection("127.0.0.1", args.port, timeout=3)
            try:
                conn.request("GET", "/inspection")
                return json.loads(conn.getresponse().read())
            except (ConnectionError, OSError):
                return None
            finally:
                conn.close()

        wait_for("the skill server", inspection, 120)
        wait_for("the first rendered frame", lambda: last_blocks(folder), 60)
        if args.no_run:
            from dfc_policy_client import Streams

            with Streams.open(runtime) as streams:
                streams.wait_for(["cam/static/left", "right/q", "right/gripper"], timeout_s=30)
                frame = np.asarray(streams.latest("cam/static/left").data).reshape(*parameters["image_size"][::-1], 3)
                np.save(folder / "frame_left.npy", frame)
                say("right/q", np.asarray(streams.value("right/q")).round(4).tolist(),
                    "gripper", np.asarray(streams.value("right/gripper")).round(4).tolist(),
                    "streams", len(streams.names()))
            return 0

        reply = owner.request({"cmd": "start", "phase": "eval", "task": args.task, "policy": "skills",
                               "host": "127.0.0.1", "port": args.port,
                               "launch": {"skill": args.profile, "arguments": {}, "continuous": True}}, timeout_s=60)
        say("start", reply)
        current = wait_for("the launch", lambda: (inspection() or {}).get("current"), 120)
        launch = current["launch_id"]
        (folder / "launch_id").write_text(launch)
        say("launch", launch)

        began = time.monotonic()
        standing = None
        reason = "time limit"
        shown = None
        while time.monotonic() - began < 60 * args.minutes:
            time.sleep(2)
            for name, proc in procs.items():
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited with {proc.returncode}, see {folder / name}.log")
            state = owner.state or {}
            if state.get("state") != "eval":
                reason = f"session left eval: {state.get('last_outcome')}"
                break
            sample = last_blocks(folder)
            report = tower_world.score(parameters, sample["blocks"])
            summary = (report["per_layer"], report["tower"])
            if summary != shown:
                shown = summary
                say(f"+{time.monotonic() - began:5.0f}s layers {report['per_layer']} tower {report['tower']}")
            # An operator stops the run once the finished tower has stood for a while.
            standing = (standing or time.monotonic()) if report["tower"] else None
            if standing and time.monotonic() - standing > 20:
                reason = "tower stood for 20 s"
                break
        say("stopping:", reason)
        final = tower_world.score(parameters, last_blocks(folder)["blocks"])
        if (owner.state or {}).get("state") == "eval":
            owner.request({"cmd": "stop"}, timeout_s=30)
        state = owner.wait_state(lambda s: s.get("state") == "viewing", 300)
        result = {"episode": args.episode, "seed": args.seed, "launch_id": launch, "reason": reason,
                  "seconds": round(time.monotonic() - began, 1), "final": final,
                  "last_outcome": state.get("last_outcome"), "eval_saved_episode": state.get("eval_saved_episode")}
        (folder / "result.json").write_text(json.dumps(result, indent=1))
        say("result", json.dumps(result))
        return 0
    finally:
        if args.no_agent and attach.with_suffix(".off").exists():
            attach.with_suffix(".off").rename(attach)
        if owner is not None:
            with suppress(Exception):
                owner.request({"cmd": "shutdown"})
            owner.close()
        for name in ("daemon", "skills"):
            proc = procs.get(name)
            if proc is None or proc.poll() is not None:
                continue
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=20)
            if proc.poll() is None:
                proc.terminate()
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=25)
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
