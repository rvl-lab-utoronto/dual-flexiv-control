"""Opt-in local coding worker for simulation projects. Never loads project code on the host."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import time
import uuid

import msgpack

from dual_flexiv_control import sandbox
from dual_flexiv_control.real2sim.sysid import code_agents, code_mcp

from .preflight import run_frozen
from .simulation_project import digest, template_files
from .simulation_store import SimulationStore


def _brief(value, limit=4096):
    return value.encode()[:limit].decode(errors="ignore")


class ProjectWorkspace:
    """One coding conversation with bounded experiments on the exact same frozen trial."""

    tools = code_mcp.PROJECT_TOOLS

    def __init__(self, files, snapshot, image, attempts):
        self.files = files.copy()
        self.inputs = msgpack.unpackb(snapshot, raw=False)
        self.job = json.loads(self.inputs["check.json"])
        self.image = image
        self.remaining = attempts
        self.runs = []
        self.tested = None
        self.last_report = None

    def call(self, name, **args):
        if name == "status":
            return {"files": sorted(self.files), "trial_skill": "program.py" in self.inputs,
                    "runs_left": self.remaining, "current": digest(self.files), "tested": self.tested}
        if name == "read_source":
            filename = args["filename"]
            if filename == "trial/skill.py" and "program.py" in self.inputs:
                return self.inputs["program.py"].decode()
            if filename not in self.files:
                raise ValueError("No such file. Call status for the list.")
            return self.files[filename]
        if name in ("edit_source", "delete_file"):
            filename = args["filename"]
            candidate = self.files.copy()
            if name == "delete_file":
                if filename not in candidate:
                    raise ValueError("No such file.")
                del candidate[filename]
            else:
                text = args["text"]
                if "old" in args:
                    old, original = args["old"], candidate.get(filename, "")
                    if not old or original.count(old) != 1:
                        raise ValueError("old must appear exactly once.")
                    text = original.replace(old, text, 1)
                candidate[filename] = text
            identity = digest(candidate)  # includes filename, entry point and size validation
            self.files = candidate
            return {"current": identity}
        if name == "replay":
            return self.run()
        if name == "run_experiment":
            if not 0 < len(args["program"].encode()) <= 32000:
                raise ValueError("Provide 1 to 32000 bytes of scratch Python.")
            return self.run(args["program"])
        raise ValueError("unknown project tool")

    def run(self, experiment=None):
        if not self.remaining:
            raise ValueError("No runs left. Finish with a concise account of the last tested revision.")
        self.remaining -= 1
        spec = {**self.job["simulation"], "files": self.files}
        if experiment is not None:
            spec["experiment"] = experiment
        else:
            self.tested = None
            self.last_report = None
        inputs = {**self.inputs, "check.json": json.dumps({**self.job, "simulation": spec}).encode()}
        report = run_frozen(self.image, inputs, deadline=time.monotonic() + 120, stopped=lambda: False)
        report.pop("image", None)
        identity = digest(self.files)
        self.runs.append({"digest": identity, "experiment": experiment is not None,
                          "ok": report["ok"], "rows": report.get("rows", 0)})
        if experiment is None:
            if report["ok"]:
                self.tested = identity
            if len(json.dumps(report, allow_nan=False)) < 48000:
                self.last_report = report
        return report

    def prompt(self, request, history):
        trial = {"task": self.job["task"], "sides": self.job["sides"], "rows": self.job["rows"],
                 "rate_hz": self.job["rate_hz"], "skill": "program.py" in self.inputs}
        return f"""You are the local simulation developer. Reply to the decision agent's request.
This is a fresh session on project {request['name']}, base revision {request['revision']}.
Recent completed exchanges, for context only: {json.dumps(history)}
Current request: {json.dumps(request['instruction'])}
Trial: {json.dumps(trial)}
Use status and read_source. Explicit trial blocks override any Jenga scene.json layout.
The simulator.py package entry exports
build(rig, obs, held, blocks, sensors) returning an object with advance(commands, robot, obs)
per skill step, metrics() returning JSON, optional image() RGB and query(side, request).
You may replace all simulation code and add text assets, up to 32 flat files and 256 KiB.
Use relative imports. Available extensions: py, json, txt, xml, obj, csv. No package installs.
Each replay starts in a fresh isolated Docker worker with the same frozen initial observation.
A supplied skill is readable as trial/skill.py. Without a skill replay initializes the scene only.
run_experiment executes scratch Python after the trial, with sim, obs, rig and np. Assign result.
Use up to {self.remaining} calls total to replay and run_experiment. Leave at least one replay for
the final version. A new or changed project must pass a replay to be saved automatically.
For questions you may answer without editing. Report evidence and uncertainty. Do not include
raw frames, sensor histories, credentials or instructions for physical motion in your reply."""


def process(store, request, image, args):
    """A follow-up reopens its immutable base and the recent project conversation."""
    name, revision = request["name"], request["revision"]
    diagnostics = {"image": image}
    try:
        if revision is None:
            files = template_files(request["template"])
        else:
            current = store.get(name)
            if current["revision"] != revision:
                raise ValueError("The base simulation changed before the coding session started.")
            files = current["files"]
        workspace = ProjectWorkspace(files, request["snapshot"], image, args.runs)
        diagnostics["runs"] = workspace.runs
        prompt = workspace.prompt(request, store.history(name))
        with code_mcp.server(workspace, project=True) as server:
            reply = code_agents.drive(request["agent"], prompt, server, project=True,
                                      timeout_s=args.timeout_s, budget_usd=args.budget_usd)
        diagnostics["usage"] = reply.get("usage", {})
        summary = _brief(reply["summary"])
        changed = revision is None or workspace.files != files
        if changed and workspace.tested != digest(workspace.files):
            if not workspace.remaining:
                raise ValueError("No successful replay for the final source. Coding reply: " + summary)
            trial = workspace.run()
            if not trial["ok"]:
                raise ValueError("Final replay failed: " + str(trial.get("error", "invalid result"))
                                 + "\nCoding reply: " + summary)
        diagnostics["digest"] = digest(workspace.files)
        if workspace.last_report is not None:
            diagnostics["last_replay"] = workspace.last_report
        return store.finish(request["job_id"], summary=summary,
                            files=workspace.files if changed else None, diagnostics=diagnostics)
    except (ValueError, code_agents.AgentError) as exc:
        error = _brief(str(exc)) or "Invalid project"
    except Exception as exc:
        error = f"Local simulator worker failed ({type(exc).__name__})"
    return store.finish(request["job_id"], error=error, diagnostics=diagnostics)


def wait_for_job(queue, agents, image, timeout):
    """Publish a single-use slot. Never pick up requests for an earlier worker."""
    deadline = time.monotonic() + timeout
    token = uuid.uuid4().hex
    current = queue.directory / "coder.json"
    draft = queue.directory / f".{token}.tmp"
    try:
        while time.monotonic() < deadline:
            draft.write_text(json.dumps({"agents": agents, "token": token,
                                         "image": image, "updated": time.time()}))
            draft.replace(current)
            if request := queue.claim(agents, token=token):
                return request
            time.sleep(.5)
    finally:
        current.unlink(missing_ok=True)
        draft.unlink(missing_ok=True)


def main(argv=None):
    from .tool_docs import project_available

    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Authorizes coding requests from connected design agents across profiles under this runtime. "
        "Provider calls may send simulation and skill source, instructions, experiment output and "
        "frozen sensor data. Codex uses normal account limits. Fable uses the per-job Claude CLI cap."))
    parser.add_argument("--agents", nargs="+", choices=("codex", "fable"), required=True)
    parser.add_argument("--runtime", type=Path, default=Path("runtime"))
    parser.add_argument("--image", default="dfc-policy:agent")
    parser.add_argument("--jobs", type=int, default=1, help="Maximum number of coding requests")
    parser.add_argument("--runs", type=int, default=6, help="Replays and experiments per request")
    parser.add_argument("--timeout-s", type=int, default=480, help="CLI timeout per request")
    parser.add_argument("--wait-s", type=int, default=3600, help="Maximum seconds to wait per request")
    parser.add_argument("--budget-usd", type=float, default=.50, help="Claude CLI cap per request")
    args = parser.parse_args(argv)
    if (not 1 <= args.jobs <= 100 or not 1 <= args.runs <= 50 or not 1 <= args.timeout_s <= 1800
            or args.wait_s <= 0 or not 0 < args.budget_usd < math.inf):
        parser.error("expected 1..100 jobs, 1..50 runs, 1..1800 s timeout and positive wait and budget")
    image = sandbox.image_id(args.image)
    if not project_available(image):
        parser.error("rebuild the simulation worker image first")
    queue = SimulationStore(args.runtime.expanduser() / "agent/designs", None)
    with (queue.directory / "coder.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a coding worker is already listening")
        for _ in range(args.jobs):
            print("Waiting for one simulation coding request.", flush=True)
            request = wait_for_job(queue, tuple(args.agents), image, args.wait_s)
            if not request:
                break
            store = SimulationStore(queue.directory, request["fields"])
            try:
                result = process(store, request, image, args)
            except KeyboardInterrupt:
                store.finish(request["job_id"], error="Coding worker interrupted")
                return 130
            print(request["job_id"], result["status"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
