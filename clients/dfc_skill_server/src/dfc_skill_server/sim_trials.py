"""Run a saved skill on simulated tables: many at once, each on its own simulated time.

One trial is one table (:mod:`dual_flexiv_control.real2sim.table_backend`),
one layout of blocks on it, and the skill's programs run one after another in
the sandbox worker, as a check runs them: the worker sends a row, the table
answers with the streams of the next moment. No session runs: no daemon, no
gateway, no dashboard and no clock, so a trial takes as long as the computing
does. What the skill sees is what the rig interface declares, and nothing else
is shared with a run on the rig.

    scripts/sim_trials.py --skill build --seeds 100

The skill and the task come from where a launch takes them (the skill library's
profile, the rig's calibration file, the task's saved skills); ``--from`` takes
the skills from a folder instead, so a candidate can be tried before it is saved.

A trial passes when the blocks stand as the task's tower once the last program
has returned and the table has been left alone for a while. A program that
fails ends its trial: a sequence does not go on past a failed step.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import shutil
import tempfile
from contextlib import contextmanager
from concurrent.futures import FIRST_COMPLETED, CancelledError, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

#: Rows one program may send before its trial is called unfinished (ten minutes at 100 Hz).
ROWS = 60_000
#: Seconds the table is left alone before the blocks are scored.
HOLD_S = 20.0
#: Seconds a tool call waits for a perception server that is answering another trial.
TOOL_WAIT_S = 300.0


@dataclass
class Setup:
    """Everything the trials of one skill share. Plain data: each trial runs in its own process."""

    image: str
    job: dict                 # what every program's check.json holds
    files: dict               # the worker's inputs: the skill library and the rig calibration
    interface: dict
    workspace_file: str | None
    programs: list            # name, revision, digest, source, in order
    rows: int = ROWS
    hold_s: float = HOLD_S
    wall_timeout_s: float = 3600.0
    device: str = "cpu"
    identity: dict = field(default_factory=dict)
    cancel: str | None = None  # a file whose appearance ends every trial of this set early
    picture: str | None = None  # the camera stream drawn when a trial ends, for a trial given somewhere to save it
    # Perception servers a program may call: ``sam3_url`` and the like. With ``sam3`` set to ``exact``, sam3 is
    # answered from the simulator's own block poses instead (development only: no segmenter is that good).
    tools: dict = field(default_factory=lambda: dict(TOOLS))
    # Which kind of test this is, one of ``TESTS``. There is no default: whoever starts a set says which.
    test: str | None = None
    table: str | None = None   # the socket of shared tables (``table_backend.shared_tables``), for a set run in one simulator
    layers: int = 3            # the layers of the task's tower: the profile's ``layers`` argument, where it has one
    # How the simulated rig differs from the real one as it stands, from the profile's ``sim_rig`` argument
    # where it has one: ``jaws`` (the arms whose hand opens; without it only the task's own arm, as on the
    # rig while its other gripper is stuck shut), ``wrist_cameras`` (true: the wrist cameras the profile
    # lists are built and read) and ``contact_wrench`` (true: the wrench streams carry what the hand touches).
    sim_rig: dict = field(default_factory=dict)

    def world(self) -> dict:
        """What this set's table is built with (see ``table_backend.world_options``)."""
        from dual_flexiv_control.real2sim.table_backend import world_options

        cameras = [*self.job["cameras"], *self.job["depth"].values()] if self.sim_rig.get("wrist_cameras") else ()
        return world_options(self.interface, cameras, self.sim_rig.get("jaws"),
                             pairs=perception(self)["depth"] == "stereo")


#: The rig's own model servers.
TOOLS = {"sam3_url": "http://127.0.0.1:28091", "foundationstereo_url": "http://127.0.0.1:28092",
         "foundationstereo_fast_url": "http://127.0.0.1:28093"}
#: The two kinds of test and what a program's perception is in each. ``final`` is the rig's: depth from the
#: rig's stereo model on the drawn pair, masks from the rig's segmenter. ``preliminary`` is quick and exact,
#: depth and masks straight from the simulator: a result with it says nothing about the real rig (a skill
#: tuned that way saw four of nine real blocks, 2026-12-21).
TESTS = {"preliminary": {"sam3": "exact", "depth": "exact"}, "final": {"sam3": "server", "depth": "stereo"}}


def perception(setup) -> dict:
    """What ``setup.test`` makes of a program's depth and masks. Refuses a set nobody gave a kind."""
    if setup.test not in TESTS:
        raise ValueError(f"say which test this is: one of {sorted(TESTS)} (got {setup.test!r})")
    return TESTS[setup.test]


class Cancelled(RuntimeError):
    """The set this trial belongs to was called off."""


@contextmanager
def _one_thread_each():
    """Processes started inside get one maths thread each instead of one per core (see ``table_backend``)."""
    from dual_flexiv_control.real2sim.table_backend import ONE_THREAD

    before = {name: os.environ.get(name) for name in ONE_THREAD}
    os.environ.update(ONE_THREAD)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def folder_definitions(folder) -> dict:
    """Skills as files: ``<name>.py`` holds a program, ``<name>.json`` a list of steps.

    A revision in the name (``edges.r48.py``) is kept; of several the highest counts.
    """
    found: dict = {}
    for path in sorted(Path(folder).iterdir()):
        match = re.fullmatch(r"([A-Za-z_]\w*?)(?:\.r(\d+))?\.(py|json)", path.name)
        if not match:
            continue
        name, revision, kind = match[1], int(match[2] or 0), match[3]
        if name in found and found[name]["revision"] > revision:
            continue
        text = path.read_text()
        record = {"name": name, "revision": revision, "digest": hashlib.sha256(text.encode()).hexdigest()}
        if kind == "json":
            record["steps"] = json.loads(text)
        else:
            record["source"] = text
        found[name] = record
    return found


def plan(choice: str, definition) -> list:
    """The programs a skill runs, in order, as a rollout expands it (at most eight)."""
    queue: list = []

    def expand(name, depth):
        if len(queue) >= 8 or depth > 8:
            raise ValueError("a sequence may expand to at most eight skills")
        record = definition(name)
        if "steps" in record:
            for child in record["steps"]:
                expand(child, depth + 1)
            return
        queue.append({key: record[key] for key in ("name", "revision", "digest", "source")})

    expand(choice, 0)
    if not queue:
        raise ValueError("empty sequence")
    return queue


def setup(runtime, profile: str, skill: str, *, image: str, rig: str | None = None, skills_dir=None,
          definitions: dict | None = None, **options) -> Setup:
    """Resolve the launch as the skill server would, and the skill's programs.

    ``definitions`` (see :func:`folder_definitions`) replaces the task's saved skills.
    """
    from .isolated import program_rig
    from .server import SkillServer

    server = SkillServer(runtime, skills_dir=skills_dir, rig=rig, agent_image=image)
    resolution = server.resolve(profile, {})
    entry, rig_name = resolution.entry, server._rig_name()
    tools = {"rate_hz": server.rate_hz, "max_joint_vel": server.max_joint_vel, **server.tools}
    launch_rig = server._rig_factory(rig_name, server._sides(entry, resolution.parameters), task=entry.task,
                                     cameras=entry.images, depth=list(entry.stream_names.values()),
                                     parameters=resolution.parameters, skills=resolution.skills, tools=tools)
    view = program_rig(launch_rig, server.agent_image, resolution.calibration)
    if definitions is None:
        store = server._profile_store(profile)
        saved = store.list()

        def definition(name):
            if name not in saved:
                raise ValueError(f"{name!r} is not a saved skill of {profile} (saved: {sorted(saved)})")
            return store.get(name, revision=saved[name]["revision"])
    else:
        def definition(name):
            if name not in definitions:
                raise ValueError(f"no skill {name!r} in the folder (it has: {sorted(definitions)})")
            return definitions[name]

    if "layers" in (resolution.call or {}):
        options.setdefault("layers", int(resolution.call["layers"]))
    if "sim_rig" in (resolution.call or {}):
        unknown = sorted(set(resolution.call["sim_rig"]) - {"jaws", "wrist_cameras", "contact_wrench"})
        if unknown:
            raise ValueError(f"{profile}: sim_rig has unknown keys {unknown}")
        options.setdefault("sim_rig", dict(resolution.call["sim_rig"]))
    return launch(view, rig_name, entry, runtime, resolution.calibration_path, image=server.agent_image,
                  profile=profile, **options).of(skill, plan(skill, definition))


@dataclass
class Launch:
    """What the trials of every skill of one launch share: the rig, the task and the worker image."""

    setup: Setup

    def of(self, skill, programs: list) -> Setup:
        """The trials of one skill: ``programs`` as :func:`plan` lists them."""
        identity = {**self.setup.identity, "skill": skill,
                    "programs": [{key: program[key] for key in ("name", "revision", "digest")}
                                 for program in programs]}
        return replace(self.setup, programs=list(programs), identity=identity)


def launch(view, rig_name: str, entry, runtime, calibration_path, *, image: str, profile: str, **options) -> Launch:
    """From a launch as the skill server resolved it: ``view`` is its rig as a sandboxed program sees it."""
    from dual_flexiv_control import rig_interface

    from .execute import jsonable

    job = {"rig": rig_name, "sides": list(view.sides), "task": entry.task, "actions": view.layout.action_names,
           "digest": view.skills.digest(), "rate_hz": view.rate_hz, "max_joint_vel": view.max_joint_vel,
           "cameras": list(view.cameras), "depth": entry.stream_names, "parameters": jsonable(view.parameters)}
    interface = rig_interface.load(rig_name, runtime)
    identity = {"profile": profile, "rig": rig_name, "interface": interface["digest"],
                "contract": interface["contract"], "image": image}
    return Launch(Setup(image, job, view.skills.inputs(), interface,
                        None if calibration_path is None else str(calibration_path), [],
                        identity=identity, **options))


def _stereo(setup: Setup, parameters: dict):
    """Depth as the rig makes it (``Setup.tools["depth"] == "stereo"``): the rig's stereo model on a drawn
    pair, with the static camera's focal length and baseline unless another camera's are given. None for
    the simulator's exact depth."""
    if perception(setup)["depth"] != "stereo":
        return None
    from dual_flexiv_control.tools.perception import FastFoundationStereo, FoundationStereo

    made = (setup.interface.get("depth") or {}).get("static") or {}
    slow = made.get("model") == "foundationstereo"
    url = setup.tools.get("foundationstereo_url" if slow else "foundationstereo_fast_url", "")
    tool = (FoundationStereo if slow else FastFoundationStereo)(url, timeout_s=float(setup.tools.get("timeout_s", 120.)))
    tool._endpoint.busy_wait_s = TOOL_WAIT_S  # many trials share one server: wait a turn instead of failing
    focal, baseline = float(parameters["K"][0][0]), float(parameters["baseline_m"])
    return lambda left, right, focal_length_px=focal, baseline_m=baseline: tool(
        left, right, focal_length_px=focal_length_px, baseline_m=baseline_m).depth_m


EXACT_MASK_PIXELS = 50  # a block showing fewer pixels than this is not reported


def _exact_masks(setup: Setup, backend, arrays: dict, options: dict) -> dict:
    """``sam3`` answered from the simulator's own block poses (``Setup.tools["sam3"] == "exact"``).

    For developing a skill without the segmenter's server. Only a camera's newest
    picture (the static camera's left one, or a wrist camera's colour one), and only
    a text prompt: every block in view comes back as one mask with score 1, whatever
    the prompt says.
    """
    import numpy as np

    from dual_flexiv_control.real2sim import tower_world

    if options.get("op") is not None:
        raise ValueError("exact masks answer a text prompt only")
    image = np.asarray(arrays["image"])
    current = np.asarray(backend.picture("cam/static/left"))
    if image.size == current.size and np.array_equal(image, current.reshape(image.shape)):
        masks = tower_world.block_masks(setup.job["parameters"], backend.blocks, backend.picture("cam/static/depth"))
    else:
        for wrist in getattr(backend, "wrists", ()):
            current = np.asarray(backend.picture(f"cam/{wrist}/color"))
            if image.size == current.size and np.array_equal(image, current.reshape(image.shape)):
                depth, pose = backend.wrist_shot(wrist)   # the depth and camera pose of that same picture
                masks = tower_world.block_masks(setup.job["parameters"], backend.blocks, depth,
                                                K=backend.wrist_K(wrist), camera=pose)
                break
        else:
            raise ValueError("exact masks are made for the static camera's newest left picture or a wrist "
                             "camera's newest colour picture only")
    masks = masks[masks.reshape(len(masks), -1).sum(1) >= EXACT_MASK_PIXELS]
    boxes = np.zeros((len(masks), 4), np.float32)
    for index, mask in enumerate(masks):
        rows, columns = np.nonzero(mask)
        boxes[index] = [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1]
    return {"masks": masks, "boxes": boxes, "scores": np.ones(len(masks), np.float32)}


def _tool(setup: Setup, library: list, message: dict, backend=None) -> dict:
    """A program's call of a perception tool, answered by the rig's own server for it."""
    from types import SimpleNamespace

    from dual_flexiv_control.tools import GPU_CLIENTS, build_tools, transport

    name = message.get("name")
    if name not in ("sam3", "foundationstereo", "foundationstereo_fast", *GPU_CLIENTS):
        return {"tool_error": "unknown perception tool"}
    if name == "sam3" and perception(setup)["sam3"] == "exact":
        try:
            arrays, kw = transport.decode(message["data"])
            kw.pop("version", None)
            return {"data": transport.encode(_exact_masks(setup, backend, arrays, kw), {})}
        except Exception as exc:  # noqa: BLE001 - the program is told, as on the rig
            return {"tool_error": f"{type(exc).__name__}: {exc}"[:2000]}
    if not library:
        urls = {key: setup.tools.get(key, "") for key in ("sam3_url", "foundationstereo_url",
                                                           "foundationstereo_fast_url", "molmo_url", "curobo_url",
                                                           "cutamp_url")}
        library.append(build_tools(SimpleNamespace(timeout_s=float(setup.tools.get("timeout_s", 120.)), **urls)))
        for tool in library[0].names:  # many trials share one server: wait a turn instead of failing
            getattr(library[0], tool)._endpoint.busy_wait_s = TOOL_WAIT_S
    try:
        arrays, kw = transport.decode(message["data"])
        kw.pop("version", None)
        return {"data": transport.encode(getattr(library[0], name)._endpoint.infer(arrays, **kw), {})}
    except Exception as exc:  # noqa: BLE001 - the program is told, as on the rig
        return {"tool_error": f"{type(exc).__name__}: {exc}"[:2000]}


def _run_program(setup: Setup, backend, program: dict, home: dict) -> dict:
    """One program in the sandbox worker against ``backend``. Returns the worker's report."""
    from dual_flexiv_control import sandbox
    from dual_flexiv_control.interfaces.flexiv.models import validate_request

    job = {**setup.job, "home": home, "seed": backend.held(), "rows": setup.rows,
           "simulation": {"backend": {"wall_timeout_s": setup.wall_timeout_s}}}
    files = dict(setup.files)
    files["check.json"] = json.dumps(job, allow_nan=False).encode()
    files["program.py"] = program["source"].encode()
    observation = io.BytesIO()
    np.savez(observation, task=np.array(job["task"] or ""))
    files["observation.npz"] = observation.getvalue()

    def model(side, request):
        validate_request(request)
        return backend.model(side, request)

    deadline = time.monotonic() + setup.wall_timeout_s + 120
    worker = sandbox.Worker(setup.image, files, "check", timeout_s=120)
    messages = 0
    tools: list = []
    try:
        while True:
            message = worker.receive(deadline - time.monotonic())
            messages += 1
            if setup.cancel and not messages % 64 and os.path.exists(setup.cancel):
                raise Cancelled("the set was called off")
            kind = message.get("type")
            if kind == "model":
                sandbox.respond_model(worker, model, message)
            elif kind == "backend":
                try:
                    reply = {"backend": backend.serve(message)}
                except (ValueError, KeyError, RuntimeError) as exc:
                    reply = {"backend_error": f"{type(exc).__name__}: {exc}"[:2000]}
                sandbox.send(worker.sock, reply)
            elif kind == "tool":
                sandbox.send(worker.sock, _tool(setup, tools, message, backend))
            else:
                return message
    finally:
        worker.close()


def trial(setup: Setup, seed, blocks, log=None, picture=None) -> dict:
    """One layout, the skill's programs in order, then the score of what stands.

    ``picture`` is where the table's last look is saved (a JPEG of ``setup.picture``).
    """
    from dual_flexiv_control.real2sim import tower_world
    from dual_flexiv_control.real2sim.table_backend import TableBackend

    started = time.monotonic()
    parameters = setup.job["parameters"]
    result = {"seed": seed, "passed": False, "programs": [], "ended": None}
    if setup.cancel and os.path.exists(setup.cancel):
        return {**result, "ended": "cancelled", "cancelled": True, "wall_s": 0.}
    stream = open(log, "wb") if log else None
    backend = None
    try:
        backend = TableBackend(setup.interface, parameters, blocks, sides=setup.job["sides"],
                               rate_hz=setup.job["rate_hz"], workspace_file=setup.workspace_file,
                               device=setup.device, log=stream, stereo=_stereo(setup, parameters),
                               table=setup.table, contact=bool(setup.sim_rig.get("contact_wrench")),
                               **setup.world())
        result["ready_s"] = round(time.monotonic() - started, 2)
        result["physics"] = backend.physics
        home = backend.held()["q"]
        for program in setup.programs:
            entry = {key: program[key] for key in ("name", "revision")}
            before, began = backend.rows, time.monotonic()
            try:
                report = _run_program(setup, backend, program, home)
            except Cancelled:
                raise
            except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
                report = {"ok": False, "stage": "worker", "error": f"{type(exc).__name__}: {exc}"[:2000]}
            rows = backend.rows - before
            entry.update(ok=bool(report.get("ok")), stage=report.get("stage"), error=report.get("error"),
                         seconds=round(rows / backend.rate_hz, 2), wall_s=round(time.monotonic() - began, 2),
                         results=report.get("results") or {})
            if entry["ok"] and rows >= setup.rows:
                entry.update(ok=False, stage="timeout",
                             error=f"still commanding after {rows / backend.rate_hz:g} s of motion")
            result["programs"].append(entry)
            if not entry["ok"]:
                result["ended"] = f"{entry['name']}: {entry['stage']}: {entry['error']}"
                break
        backend.hold(setup.hold_s)
        result["blocks"] = backend.blocks
        result["score"] = tower_world.score(parameters, backend.blocks, layers=setup.layers)
        result["passed"] = bool(result["score"]["tower"])
        result["seconds"] = round(backend.rows / backend.rate_hz, 2)
        if picture and setup.picture:
            try:  # a picture is an extra: the trial's result stands without it
                import cv2

                cv2.imwrite(str(picture), backend.picture(setup.picture)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
                result["picture"] = str(picture)
            except Exception as exc:  # noqa: BLE001
                result["picture_error"] = f"{type(exc).__name__}: {exc}"[:200]
    except Cancelled:
        result.update(ended="cancelled", cancelled=True)
    except Exception as exc:  # noqa: BLE001 - one trial's fault is that trial's result
        result["ended"] = f"trial: {type(exc).__name__}: {exc}"[:2000]
    finally:
        if backend is not None:
            backend.close()
        if stream is not None:
            stream.close()
    result["wall_s"] = round(time.monotonic() - started, 2)
    return result


def piles(parameters: dict, seeds, folder, *, jobs: int = 8, device: str = "cpu", layers: int = 3,
          say=lambda *_: None) -> dict:
    """The settled starting layout of each seed, made once and kept in ``folder``.

    A seed whose blocks do not come to rest near the site has no layout (``None``):
    it stays out of the set for good, so the set is the same every time.
    """
    from dual_flexiv_control.real2sim import tower_world

    tower_world.link()
    from dfc_sim_world import world

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # A layout belongs to the physics it settled in: another engine or step is another set.
    physics = [device, world.CONTROL_HZ, world.SUBSTEPS.get(device), world.BLOCK_EDGE]
    if layers != 3:
        physics.append({"layers": layers})   # the three-layer set keeps the key it was settled under
    key = hashlib.sha256(json.dumps([parameters, physics], sort_keys=True).encode()).hexdigest()[:16]

    def one(seed):
        path = folder / f"pile-{key}-{int(seed):04d}.json"
        if path.is_file():
            return seed, json.loads(path.read_text())["blocks"]
        try:
            blocks = tower_world.pile(parameters, int(seed), device=device, layers=layers)
        except RuntimeError as exc:
            if "no settled pile" not in str(exc):
                raise
            blocks = None
        part = path.with_suffix(f".{time.monotonic_ns()}.part")
        part.write_text(json.dumps({"seed": int(seed), "device": device, "blocks": blocks}))
        part.replace(path)
        say(f"seed {seed}: " + ("settled" if blocks is not None else "no settled pile, left out"))
        return seed, blocks

    with _one_thread_each(), ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return dict(pool.map(one, seeds))


def run(setup: Setup, layouts: dict, *, jobs: int, logs=None, pictures=None, on_result=lambda result: None,
        stopped=None) -> dict:
    """Every layout's trial, ``jobs`` at a time. Returns the results by seed and the totals.

    When ``stopped()`` turns true the set is called off: trials end where they are and
    the summary says ``cancelled``, with only the trials that had finished.
    """
    perception(setup)
    started = time.monotonic()
    results = {}
    for folder in (logs, pictures):
        if folder is not None:
            Path(folder).mkdir(parents=True, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="dfc-trials-") if stopped is not None and not setup.cancel else None
    if scratch:
        setup = replace(setup, cancel=os.path.join(scratch, "cancel"))
    cancelled = False
    try:
        with _one_thread_each(), ProcessPoolExecutor(max_workers=max(1, jobs), mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(trial, setup, seed, blocks,
                                   None if logs is None else str(Path(logs) / f"table-{seed}.log"),
                                   None if pictures is None else str(Path(pictures) / f"end-{seed}.jpg")): seed
                       for seed, blocks in layouts.items()}
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=.5, return_when=FIRST_COMPLETED)
                for future in done:
                    seed = futures[future]
                    try:
                        result = future.result()
                    except CancelledError:
                        continue
                    except Exception as exc:  # noqa: BLE001 - a lost process is that trial's result
                        result = {"seed": seed, "passed": False, "programs": [],
                                  "ended": f"trial: {type(exc).__name__}: {exc}"}
                    if result.get("cancelled"):
                        continue
                    results[seed] = result
                    on_result(result)
                if not cancelled and stopped is not None and stopped():
                    cancelled = True
                    Path(setup.cancel).touch()
                    for future in pending:
                        future.cancel()
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    wall = time.monotonic() - started
    simulated = sum(result.get("seconds", 0.) for result in results.values())
    passed = sorted(seed for seed, result in results.items() if result["passed"])
    return {"identity": setup.identity, "test": setup.test, "cancelled": cancelled, "of": len(layouts),
            "trials": len(results), "passed": len(passed), "passed_seeds": passed,
            "failed_seeds": sorted(set(results) - set(passed)), "jobs": jobs,
            "simulated_s": round(simulated, 1), "wall_s": round(wall, 1),
            "times_real_time": round(simulated / wall, 1) if wall else None,
            "per_table_times_real_time": round(float(np.median(
                [r["seconds"] / r["wall_s"] for r in results.values() if r.get("seconds") and r.get("wall_s")] or [0.])), 2),
            "results": {str(seed): results[seed] for seed in sorted(results)}}
