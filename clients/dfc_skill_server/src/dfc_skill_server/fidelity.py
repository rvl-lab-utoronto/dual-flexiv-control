"""Measure the simulated table against one recorded real rollout. No agent, no rig access.

    scripts/sim_fidelity.py --launch <id> --blocks <how many>

reads the launch's committed recording (what each arm and jaw was told at 200 Hz, what they did,
the static camera's depth and colour), places the blocks its last picture before an arm moves
shows on a simulated table, plays the recorded commands to it and writes, span by span, how the
two differ (``dual_flexiv_control.real2sim.fidelity`` says what is compared and how). One folder
per launch:

    <out>/<launch>/report.json     the comparison, and what it was made from
    <out>/<launch>/start.png       the start picture with the blocks made out in it drawn on (red: wood no block accounts for)
    <out>/<launch>/looks/NN.png    each look at the table from above: real, simulated, where they differ
    <out>/<launch>/sim.npz         the simulated arms and jaws, sample for sample
    <out>/<launch>/bodies.npz      every simulated body's pose 30 times a second, for the simulator's viewer
    <out>/<launch>/sim.mp4         the replay filmed from the static camera, frame for frame with the video
    <out>/<launch>/iou.npz         how much the task's objects overlap in the two, every 32nd frame
    <out>/<launch>/masks_*.npz     where SAM 3 found them, in the video (real) and in the film (sim)

The simulator's depth here is its own, exact to the surface, against the rig's stereo depth: the
table comparison only counts differences of half a block's thickness, which the stereo model's
error does not reach, and the report says ``"sim_depth": "exact"``.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from dual_flexiv_control.real2sim import fidelity

# The rate the recording is read and played back at. The rig records at 200 Hz; the simulated table on
# a CPU steps its physics at 3 kHz in an even number of steps a command, which 200 Hz is not, and 100 Hz
# is the rate a simulated trial's skill commands it at.
RATE_HZ = 100.
DEPTH = "cam/static/depth"
# What scores a film of the replay against the recording's video, in the environment SAM 3 is in, and the
# frames it scores, one in about two seconds. SAM 3 does 14 a second. Against every 8th frame, over 21
# rollouts, this moves a rollout's mean IoU by .004 at most and its DISTS by .001; all of them together by .0006.
PERCEPTION_PYTHON = Path.home() / "dfc-perception" / "venv" / "bin" / "python"
SCORER = Path(__file__).resolve().parents[4] / "scripts" / "frame_iou.py"
BLOCK_MASKS = Path(__file__).resolve().parents[4] / "scripts" / "block_masks.py"
SCORE_EVERY = 32
FILMS = 4       # rendered at the same time
NUDGE_M = .0005
# DISTS, how alike the two pictures look, has an environment of its own (docs/sim-fidelity.md).
METRICS_PYTHON = Path.home() / "dfc-sim" / "metrics" / ".venv" / "bin" / "python"
LIKENESS = SCORER.with_name("frame_dists.py")
# How often the replay keeps every simulated body's pose, for the simulator's viewer to show it beside
# the recording's video (which is 15 frames a second).
BODIES_HZ = 30.
# A recording's video falls this far behind its own clock before the report notes the new offset.
VIDEO_STEP_S = .02


def find(datasets, runtime, launch: str) -> dict:
    """Where a launch's recording is, and what its run report says it ran with."""
    from .reflection_worker import _find_episode

    found = _find_episode(Path(datasets), launch)
    if found is None:
        raise FileNotFoundError(f"no recording of launch {launch} under {datasets}")
    root, index = found
    report = {}
    path = Path(runtime) / "skill_runs" / launch / "report.json"
    if path.is_file():
        report = json.loads(path.read_text())
    episode = json.loads((root / "meta" / "dfc.json").read_text())["episodes"][str(index)]
    return {"launch": launch, "root": root, "index": index, "report": report, "episode": episode}


def skill_end(where: dict) -> float:
    """When a launch's last skill ended, as wall time (s). The recording runs on until the operator stops
    it, with people clearing the table."""
    ended = [attempt["ended"] for attempt in where["report"].get("attempts") or [] if attempt.get("ended")]
    if not ended:
        raise ValueError(f"the run report of launch {where['launch']} does not say when its skill ended")
    return float(max(ended))


#: What the rig's static camera pose was found to be off by, for the one pose it was found for: the last
#: column of that ``T_base_camera``, and the way from it to the camera on the tabletop, metres. When a jaw lets
#: go of a block the block is centred between the pads, yet the camera saw it 6.8 mm nearer the arms' pedestal,
#: and within 1 mm the other way (60 releases, 18 to 22 December 2026, the same in every rollout). A replay
#: needs the blocks where the arm met them. The rig keeps its own pose until it is calibrated again; a pose
#: other than this one is taken as it is.
CAMERA_FOUND_OFF = ((.1394, .3448792692820515, -.05223189903231354), (0., .0068, 0.))


def _camera_where_the_arm_met_things(parameters: dict) -> dict:
    """``parameters`` with the static camera moved by ``CAMERA_FOUND_OFF``, if it is the pose that was for."""
    pose = np.array(parameters["T_base_camera"], dtype=float)
    found, off = CAMERA_FOUND_OFF
    if not np.allclose(pose[:3, 3], found, atol=1e-6):
        return parameters
    pose[:3, 3] += np.array(parameters["table"]["pose"], dtype=float)[:3, :3] @ off
    return {**parameters, "T_base_camera": pose.tolist()}


def _parameters(runtime, where: dict) -> tuple[dict, dict]:
    """The rig's calibration with the task's parameters as they are now, and whether that file is
    still the one the launch ran with (the launch records its digest, not its contents)."""
    from dual_flexiv_control.real2sim import tower_world

    skill = where["episode"]["policy"]["server"]["skill"]
    file = where["report"].get("parameters_file")
    name = Path(file).name.removesuffix(".parameters.json") if file else "wooden_jenga_right"
    parameters = _camera_where_the_arm_met_things(tower_world.rig_parameters(runtime, name))
    path = Path(runtime) / "calibrations" / f"{name}.parameters.json"
    same = hashlib.sha256(path.read_bytes()).hexdigest() == skill.get("parameters_sha256")
    return parameters, {"parameters": name, "parameters_as_run": bool(same)}


def read(where: dict, parameters: dict):
    """The recording as a trace without looks, and what reads its pictures."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    from .reflection_streams import EpisodeStreams

    streams = EpisodeStreams(where["root"], where["index"], where["launch"])
    folder = where["root"] / "full_rate_proprio" / f"episode_{where['index']:06d}"
    manifest = json.loads((folder / "manifest.json").read_text())
    sides = [side for side in ("left", "right") if f"{side}/q" in manifest["streams"]]
    names = [name.format(side) for side in sides
             for name in ("{}/q", "command/{}/q_d", "cmd/{}/gripper", "{}/gripper")]
    missing = [name for name in names if name not in manifest["streams"]]
    if missing:
        raise ValueError(f"the recording has no {missing}: it cannot be played back")
    table = ds.dataset(folder / "samples.parquet").to_table(
        columns=["stream", "timestamp_ns", "values"], filter=ds.field("stream").isin(names))
    series = {}
    for name in names:
        part = table.filter(pc.equal(table["stream"], name))
        stamps = part["timestamp_ns"].to_numpy()
        order = np.argsort(stamps, kind="stable")
        series[name] = (stamps[order], np.array(part["values"].to_pylist(), dtype=float)[order])
    # One clock for everything: from the first moment both arms had a state and a target to the last.
    start = max(series[name.format(side)][0][0] for side in sides for name in ("{}/q", "command/{}/q_d"))
    stop = min(series[name.format(side)][0][-1] for side in sides for name in ("{}/q", "command/{}/q_d"))
    grid = start + np.arange(int((stop - start) * RATE_HZ / 1e9) + 1) * (1e9 / RATE_HZ)

    def held(name):
        stamps, values = series[name]
        at = np.searchsorted(stamps, grid, side="right") - 1
        return np.where((at >= 0)[:, None], values[np.clip(at, 0, None)], np.nan)

    trace = fidelity.Trace(
        RATE_HZ,
        q_cmd={side: held(f"command/{side}/q_d") for side in sides},
        grip_cmd={side: held(f"cmd/{side}/gripper")[:, 0] for side in sides},
        q={side: held(f"{side}/q") for side in sides},
        gripper={side: np.nan_to_num(held(f"{side}/gripper"), nan=0.) for side in sides})
    for side in sides:   # a jaw's state is published 20 times a second: before its first sample, that sample
        first = series[f"{side}/gripper"][1][0]
        trace.gripper[side][grid < series[f"{side}/gripper"][0][0]] = first
    return trace, streams, int(start)


def real_looks(streams, parameters: dict, start_ns: int, times) -> tuple[list, float]:
    """The recorded depth picture nearest each of ``times``, from above, and the furthest any was off."""
    rows = []
    for page in range(0, streams.length, 200):
        rows += streams.read(DEPTH, str(page), "200")["rows"]
    rows = [row for row in rows if row["valid"]]
    if not rows:
        raise ValueError("the recording has no depth picture of the table")
    stamps = np.array([row["timestamp_ns"] for row in rows], dtype=float)
    colour = next((name for name in streams.catalog()["cameras"] if name.endswith("static_left")), None)

    def picture(frame):
        """The depth picture in metres (nan where there is none) and the colour picture of one frame."""
        mm, _ = streams.depth_mm(DEPTH, frame)
        return np.where(mm > 0, mm / 1000., np.nan), None if colour is None else streams.rgb(colour, frame)

    looks, worst = [], 0.
    for t in times:
        at = int(np.abs(stamps - (start_ns + t * 1e9)).argmin())
        worst = max(worst, abs(stamps[at] - (start_ns + t * 1e9)) / 1e9)
        frame = rows[at]["frame_index"]
        looks.append(fidelity.Look(float(t), fidelity.heights(parameters, picture(frame)[0]),
                                   picture=lambda frame=frame: picture(frame)))
    return looks, worst


def video(streams, start_ns: int) -> dict | None:
    """The static camera's colour video of the recording: its file, and how its seconds map to the trace's.

    Frames are evenly spaced in the file but were not always recorded evenly: where the recorder
    stalled, everything after is later than its place in the file says. ``offsets`` is
    ``[second in the file, that second minus the trace's second]``, one entry from each point where
    the difference has changed by more than ``VIDEO_STEP_S``; ``at_trace_start_s`` is the first.
    ``uneven_s`` is the furthest any frame was recorded from an even spacing.
    """
    from .reflection_streams import _asset

    camera = next((name for name in streams.catalog()["cameras"] if name.endswith("static_left")), None)
    if camera is None:
        return None
    path = streams._file(_asset(streams.root, streams._info, streams._row, camera))
    begins = float(streams._row[f"videos/{camera}/from_timestamp"])
    ticks = np.array(streams._ticks, dtype=float)              # when each frame of the episode was recorded
    in_file = begins + np.arange(len(ticks)) / streams.fps
    ahead = in_file - (ticks - start_ns) / 1e9
    offsets = [[round(begins, 3), round(float(ahead[0]), 3)]]
    for at, offset in zip(in_file[1:], ahead[1:]):
        if abs(offset - offsets[-1][1]) > VIDEO_STEP_S:
            offsets.append([round(float(at), 3), round(float(offset), 3)])
    even = ticks[0] + np.arange(len(ticks)) * 1e9 / streams.fps
    return {"path": str(path), "camera": camera, "fps": streams.fps,
            "at_trace_start_s": offsets[0][1], "offsets": offsets,
            "seconds": round(len(ticks) / streams.fps, 3), "begins_s": round(begins, 3),
            "uneven_s": round(float(np.abs(ticks - even).max()) / 1e9, 3)}


def picture(parameters: dict, real, sim) -> np.ndarray:
    """One look from above, side by side: the real table, the simulated one, and where they differ."""
    import cv2

    def shade(look):
        level = fidelity.table_level(look.heights)
        tall = 2.5 * float(parameters["block_size_m"][2])
        grey = np.clip((np.nan_to_num(look.heights, nan=level) - level) / tall, 0, 1) * 215 + 40
        grey[~np.isfinite(look.heights)] = 0
        return cv2.cvtColor(grey.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    left, right = shade(real), shade(sim)
    if sim.arm is not None:
        right[sim.arm] = (150, 90, 40)
    apart = fidelity.out_of_place(parameters, real, sim)
    both = (left // 2 + right // 2)
    both[apart["cells"]] = (40, 40, 235)
    strip = np.concatenate([left, right, both], axis=0)
    return np.ascontiguousarray(strip.transpose(1, 0, 2)[::-1])


def measure(launch: str, *, blocks: int, runtime, datasets, out, rig: str = "bimanual", device: str = "cpu",
            physics: dict | None = None, objects: str | None = None, seconds: float | None = None, resets: bool = False,
            start: dict | None = None, nudge: int = 0,
            say=lambda text: None) -> dict:
    """Measure one launch and write its folder. Returns the report.

    ``blocks`` is how many blocks the task has and ``objects`` what SAM 3 is to call them ("wooden block"):
    with it, each block of the start is placed on its own pixels. The simulation runs to the end of the
    launch's last skill and is left to itself from the first frame, so its errors add up as they would in a rollout; ``resets`` puts its blocks back where the
    recording has them at every look instead, which judges each span on its own. ``start`` is an earlier
    report's, to start from the same blocks without looking for them again; ``nudge`` other than 0 moves each of
    its blocks by about half a millimetre, differently for each number: how much a replay's score is chance."""
    import cv2

    from dual_flexiv_control import rig_interface
    from dual_flexiv_control.real2sim import blocks_from_depth, start_layout, tower_world, variants

    began = time.monotonic()
    where = find(datasets, runtime, launch)
    if where["episode"].get("rollout", {}).get("dry_run"):
        raise ValueError("a dry run moved nothing: there is nothing to compare")
    parameters, made_from = _parameters(runtime, where)
    interface = rig_interface.load(where["report"].get("memory_scope", {}).get("rig") or rig, runtime)
    real, streams, start_ns = read(where, parameters)
    # What came after the skill is people clearing up: up to half an hour of it, and none of it is scored.
    until = skill_end(where) - where["report"]["started"] + 2.
    real = head(real, round(min(until, until if seconds is None else seconds) * RATE_HZ))
    spans = fidelity.segments(real)
    times = fidelity.look_times(real, spans)
    real.looks, off = real_looks(streams, parameters, start_ns, times)
    say(f"{launch[:8]}: {real.n / RATE_HZ:.0f} s, {sum(span['kind'] == 'grasp' for span in spans)} grasps")
    folder = Path(out) / launch
    (folder / "looks").mkdir(parents=True, exist_ok=True)
    for stale in (folder / "looks").glob("*.png"):
        stale.unlink()
    masks = None if objects is None or start else _block_masks(real.looks[0].picture()[1], objects, _locks(runtime))
    with open(folder / "table.log", "wb") as log:
        if start:
            at = [list(pose) for pose in start["poses"]]
            at += [fidelity.parking(parameters, index) for index in range(len(at), int(start["of"]))]
        else:
            at, start = start_layout.find(parameters, interface, real, int(blocks), device=device, physics=physics,
                                          log=log, masks=masks)
        if nudge:
            by = np.random.default_rng(nudge).normal(0., NUDGE_M, (len(at), 2))
            at = [[pose[0] + x, pose[1] + y, *pose[2:]] for pose, (x, y) in zip(at, by.tolist())]
        say(f"  start: {start['blocks']} of {start['of']} blocks placed")
        sim = fidelity.replay(real, interface, parameters, at, times=times,
                              looks=real.looks if resets else (), device=device, physics=physics,
                              record=(folder / "bodies.npz", BODIES_HZ), log=log, progress=lambda done, total: say(f"  {done / RATE_HZ:.0f} of {total / RATE_HZ:.0f} s")
                              if done % 20000 == 0 else None)
    cv2.imwrite(str(folder / "start.png"),
                blocks_from_depth.picture(parameters, real.looks[0].picture()[0], start["poses"]))
    result = fidelity.compare(parameters, real, sim, spans)
    for index, (a, b) in enumerate(zip(real.looks, sim.looks)):
        cv2.imwrite(str(folder / "looks" / f"{index:02d}.png"), picture(parameters, a, b))
        if b.after is not None:
            cv2.imwrite(str(folder / "looks" / f"{index:02d}_put_right.png"), picture(parameters, a, b.after))
    np.savez_compressed(folder / "sim.npz", **{f"q_{side}": sim.q[side].astype(np.float32) for side in sim.sides},
                        **{f"gripper_{side}": sim.gripper[side].astype(np.float32) for side in sim.sides},
                        looks=np.array([look.t for look in sim.looks]),
                        blocks=np.array([look.blocks for look in sim.looks], dtype=float))
    skill = where["episode"]["policy"]["server"]["skill"]
    report = {
        "launch": launch, "task": where["episode"].get("task"), "profile": skill.get("profile"),
        "measured_at": time.time(),
        "recording": {"dataset": str(where["root"]), "episode": where["index"], "started": where["report"].get("started"),
                      "seconds": round(real.n / RATE_HZ, 2), "depth_off_by_s": round(off, 3),
                      "video": video(streams, start_ns)},
        "replay": {"file": "bodies.npz", **sim.recorded},
        "sim": {**getattr(sim, "physics", {}), "sim_depth": "exact", "interface": interface["digest"],
                "physics_replaced": physics or {}, "settings": tower_world.settings(), "nudge": int(nudge),
                "basis": variants.basis(start["poses"]), **made_from},
        "start": start, "blocks_put_right": "at every look" if resets else "never",
        **result, "wall_s": round(time.monotonic() - began, 1),
    }
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    return report


def _locks(runtime) -> Path:
    """Where the locks on the GPU are, the same for every folder that is measured into."""
    folder = Path(runtime) / "agent" / "sim"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _block_masks(picture, objects: str, locks: Path):
    """A mask for each object SAM 3 finds in the start picture, and how sure it is of each."""
    import cv2

    if picture is None:
        return None
    with tempfile.TemporaryDirectory(prefix="dfc-masks-") as work:
        cv2.imwrite(f"{work}/start.png", cv2.cvtColor(np.asarray(picture)[..., :3], cv2.COLOR_RGB2BGR))
        with open(locks / ".scoring.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _run([PERCEPTION_PYTHON, BLOCK_MASKS, f"{work}/start.png", f"{work}/masks.npz", "--objects", objects], None)
        with np.load(f"{work}/masks.npz") as found:
            return found["masks"], found["score"]


def frame_overlap(launch: str, *, objects: str, runtime, datasets, out, film_all: bool) -> dict:
    """Film a measured launch's simulated replay and score it against the recording's video: the IoU of
    the masks SAM 3 gives for ``objects`` (a phrase, "wooden block") in the two.

    Scored from the start of the recording to the end of its last skill. Writes ``iou.npz`` (``t``,
    seconds into the rollout, and ``iou``) beside the report. Only the frames it scores are rendered,
    unless ``film_all``: then ``sim.mp4`` has one for each of the video's, from the same camera, to the
    recording's end, for people to watch. Returns what was scored."""
    from dual_flexiv_control.real2sim import fidelity_reports, tower_world

    folder = Path(out) / launch
    report = json.loads((folder / "report.json").read_text())
    shown = fidelity_reports.video(report)
    if shown is None:
        raise ValueError("the recording's video is not there")
    noted = report["recording"]["video"]
    where = find(datasets, runtime, launch)
    parameters, _ = _parameters(runtime, where)
    with np.load(folder / "bodies.npz") as recorded:
        names = [str(name).rsplit("/", 1)[-1] for name in recorded["labels"]]
    blocks = [fidelity.parking(parameters, i) for i in range(sum(name.startswith("block") for name in names))]
    jaws = [side for side in ("left", "right") if f"{side}_tip_a" in names]
    # Every frame of the video that falls inside the rollout, at the rollout's own time.
    fps = float(noted["fps"])
    frames = fidelity_reports.video_frames(report)
    if frames is None:
        raise ValueError("the video does not run through the rollout in one piece")
    first, t = frames
    until = int(np.sum(t <= skill_end(where) - report["recording"]["started"]))
    if until <= 0:
        raise ValueError("the skill ended before the recording's first frame")
    film, scores = folder / "sim.mp4", folder / "iou.npz"
    filmed = film.is_file() and film.stat().st_mtime_ns >= (folder / "bodies.npz").stat().st_mtime_ns
    sparse = not (film_all or filmed)
    with tempfile.TemporaryDirectory(prefix="dfc-film-") as work:
        work = Path(work)
        if sparse:
            film.unlink(missing_ok=True)        # of a replay that is no more
            film, t_drawn = work / "sim.mp4", t[:until:SCORE_EVERY]
        else:
            t_drawn = t
        if not filmed:
            (work / "world.json").write_text(json.dumps(tower_world.world_spec(parameters, blocks, jaws=jaws)))
            (work / "times.json").write_text(json.dumps({"fps": fps, "t": t_drawn.round(4).tolist()}))
            # A film takes a core and 1 GB of the GPU: twenty launches filming at once fill its memory.
            with _one_of(FILMS, _locks(runtime) / ".filming"):
                _run([tower_world.sim_python(), "-m", "dfc_sim_world.film", work / "world.json",
                      (folder / "bodies.npz").resolve(), work / "times.json", film.resolve()], tower_world.sim_env())
        # The real masks are kept from one scoring to the next, and from one simulator's to another's.
        for kept in (folder, fidelity_reports.folder(runtime) / launch):
            if (kept / "masks_real.npz").is_file():
                shutil.copy(kept / "masks_real.npz", work)
                break
        # One SAM 3 at a time however many launches are measured at once: it takes 8 GB of a shared GPU.
        with open(_locks(runtime) / ".scoring.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _run([PERCEPTION_PYTHON, SCORER, shown["path"], film.resolve(), work, "--objects", objects,
                  "--first", first, "--frames", until, "--every", SCORE_EVERY, *(["--sparse"] if sparse else [])], None)
            if METRICS_PYTHON.is_file():
                _run([METRICS_PYTHON, LIKENESS, shown["path"], film.resolve(), work / "dists.npz",
                      "--first", first, "--frames", until, "--every", SCORE_EVERY, *(["--sparse"] if sparse else [])], None)
        with np.load(work / "iou.npz") as scored:
            at, iou = t[scored["frame"]], scored["iou"]
        dists = None
        if (work / "dists.npz").is_file():
            with np.load(work / "dists.npz") as scored:
                dists = scored["dists"]
        for name in ("masks_real.npz", "masks_sim.npz"):
            shutil.move(work / name, folder / name)
    draft = folder / "iou.part.npz"
    np.savez_compressed(draft, t=at.astype(np.float32), iou=iou, objects=objects,
                        **({} if dists is None else {"dists": dists}))
    draft.replace(scores)
    return {"frames": len(iou), "mean": round(float(iou.mean()), 3), "min": round(float(iou.min()), 3),
            "dists": None if dists is None else round(float(dists.mean()), 3)}


@contextlib.contextmanager
def _one_of(places: int, path: Path):
    """Wait for one of ``places`` that every process measuring on this machine shares."""
    while True:
        for place in range(places):
            with open(f"{path}-{place}.lock", "w") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
        time.sleep(.5)


def _run(command: list, env) -> None:
    done = subprocess.run([str(part) for part in command], env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{Path(str(command[2])).name} failed: {(done.stderr or done.stdout).strip()[-500:]}")


def head(trace, n: int):
    """The first ``n`` samples of a trace."""
    n = max(2, min(int(n), trace.n))
    cut = fidelity.Trace(trace.rate_hz, *({side: values[:n] for side, values in part.items()}
                                          for part in (trace.q_cmd, trace.grip_cmd, trace.q, trace.gripper)))
    cut.looks = [look for look in trace.looks if look.t <= (n - 1) / trace.rate_hz + 1e-9]
    return cut


def lines(report: dict) -> list:
    """A report as a few lines a person reads in a terminal."""
    s = report["summary"]
    out = [f"{report['launch'][:8]}  {report['recording']['seconds']:.0f} s  "
           f"grasps with the same outcome: {s['grasps_same_outcome']} of {s['grasps']}"]
    start = report["start"]
    out.append(f"  start: {start['blocks']} of {start['of']} blocks placed, {100 * start['wood_accounted_for']:.0f}% of "
               f"the wood in the picture accounted for"
               + ("" if start["blocks"] == start["of"] else
                  f" (the other {start['of'] - start['blocks']} are "
                  + ("missing from the simulation)" if s["blocks_drifted"] is None else "put in once a look shows them)")))
    rest = s.get("start_at_rest")
    if rest and rest["blocks_moved"]:
        out.append(f"  the start did not rest: in the {rest['after_s']:.0f} s before an arm moved, {rest['blocks_moved']} "
                   f"simulated blocks moved on their own, the furthest {rest['furthest_mm']} mm")
    for side, arm in s["arm"].items():
        behind = arm["behind_targets_ms"]
        out.append(f"  {side} arm: tool point apart {arm['tool_apart_rms_mm']} mm (worst {arm['tool_apart_max_mm']}), "
                   f"behind its targets real {behind['real']} ms, simulated {behind['sim']} ms")
    jaw = s["jaw"]
    out.append("  jaw: " + ", ".join(f"{name} real {jaw[key]['real']} sim {jaw[key]['sim']}" for key, name in
                                     (("close_s", "closes in s"), ("open_s", "opens in s"),
                                      ("width_mm", "stops at mm"), ("force_n", "holds with N"))))
    apart, drift = s["table_apart_blocks"], s["blocks_drifted"]
    out.append(f"  table apart: {apart['start']} blocks at the start, {apart['after_a_span']} after a span "
               f"(worst {apart['worst_after_a_span']}); " + (
                   "the blocks were never put right" if drift is None else
                   f"{drift['blocks']} blocks put right over {drift['spans_with_any']} spans, "
                   f"the furthest {drift['furthest_mm']} mm"))
    for row in report["spans"]:
        if row["kind"] != "grasp":
            continue
        real, sim = row["jaw"]["real"], row["jaw"]["sim"]
        out.append(f"   {row['index']:3d} {row['t0']:7.1f}-{row['t1']:<7.1f} "
                   f"real {real['gripped']:>9}/{real['kept']:<9} {real['width_mm']:5.1f} mm   "
                   f"sim {sim['gripped']:>9}/{sim['kept']:<9} {sim['width_mm']:5.1f} mm   "
                   f"table {row['table']['apart_before_blocks']} -> {row['table']['apart_after_blocks']}"
                   f"{'' if row['table']['drifted'] is None else ' put right ' + str(row['table']['drifted']['blocks'])}"
                   f"{'' if row['same_outcome'] else '   DIFFERS'}")
    return out
