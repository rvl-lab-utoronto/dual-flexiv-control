r"""System orchestrator (Hydra entry point): spawn and supervise every node.

Topology for the bimanual setup::

    FlexivInterface(left)   --\
    FlexivInterface(right)  ---\  shared-memory streams   /-- CollectionNode (teleop+record)
    ZedInterface(wrist_left) --->                         |-- EvalNode (policy rollout)
                                                        \-- BrainNode (home-pose control)
    ZedInterface(wrist_right) -/
    ZedInterface(static)    --/
    FactrInterface          --/   (factr/<side> leader streams)

One process per arm (proprio), one per ZED camera (frames), and one FACTR
producer (the single WebSocket consumer for the leader servers, publishing
``factr/<side>``), plus one consumer selected by ``runtime.phase``: collection,
eval, skill replay, or control-only home-pose recording.

All nodes run as **spawned** processes sharing a single stop ``Event``. The
parent supervises: if any node dies, it signals the rest to unwind, joins them,
escalates to SIGKILL for anything wedged, then unlinks the run's shm segments.

Configuration is composed by Hydra from ``conf/`` (validated against the
structured schema in :mod:`dual_flexiv_control.configs`). Override anything from
the CLI, e.g. ``runtime.sim=true runtime.duration_s=10 control@policy.control=force``.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import threading
import time
import uuid
from dataclasses import replace

import hydra
from omegaconf import DictConfig
from omegaconf import OmegaConf

from .brain import BrainNode
from .brain import default_stream_names
from .collection import CollectionNode
from .configs import Config
from .configs import register_configs
from .interfaces.factr import FactrInterface
from .interfaces.flexiv import FlexivInterface
from .interfaces.realsense import RealSenseInterface
from .interfaces.zed import ZedInterface
from .policy import EvalNode
from .policy.recording import eval_repo_id
from .policy_streams import build_policy_stream_nodes
from .policy_streams import build_run_depth_nodes
from .process import ProcessNode
from .process import run_node
from .skills import SkillNode
from .skills import load_skill
from .skills import skill_replay_repo_id
from .streams.registry import cleanup_run

log = logging.getLogger(__name__)

# Register structured-config schemas with Hydra's ConfigStore at import time so
# they are available when @hydra.main composes (and in spawned children that
# re-import this module).
register_configs()


def make_run_id() -> str:
    """Short, collision-resistant id namespacing this run's shm segments."""
    return f"{os.getpid()}_{uuid.uuid4().hex[:8]}"


def active_coeffs(config: Config):
    """The selected phase's controller coefficients (validates the phase).

    Collection/eval coefficients are per-task templates; home-pose recording uses
    collection's compliant coefficients. Skill replay keeps its own control
    coefficients while using the selected task for recording identity/schema.
    """
    if config.runtime.phase == "skill":
        return config.skill.coeffs
    if config.runtime.phase == "home_pose":
        return config.task.collection.coeffs
    if config.runtime.phase not in ("collection", "eval"):
        raise ValueError(
            f"runtime.phase must be 'collection', 'eval', 'skill' or 'home_pose', "
            f"got {config.runtime.phase!r}"
        )
    return getattr(config.task, config.runtime.phase).coeffs


def build_hardware_nodes(
    config: Config, run_id: str, session_qs: dict | None = None
) -> list[ProcessNode]:
    """The hardware producers: one process per arm, one per camera.

    ``session_qs`` maps ``side -> mp.Queue`` for session-daemon hosting (arms idle
    read-only and enter control per :class:`~.interfaces.flexiv.EnterControl`
    message, with per-run coeffs). Without it (the one-shot CLI), each
    control-enabled arm gets the active phase's coeffs at spawn and runs a single
    control session.
    """
    coeffs = active_coeffs(config)
    nodes: list[ProcessNode] = [
        FlexivInterface(
            side,
            arm,
            config.runtime,
            run_id,
            coeffs=coeffs,
            session_q=(session_qs or {}).get(side),
        )
        for side, arm in config.arms.items()
    ]
    camera_interfaces = {"zed": ZedInterface, "realsense": RealSenseInterface}
    for name, cam in config.cameras.items():
        try:
            interface = camera_interfaces[cam.backend.lower()]
        except KeyError as exc:
            raise ValueError(
                f"camera {name!r} has unknown backend {cam.backend!r}; "
                f"expected one of {tuple(camera_interfaces)}"
            ) from exc
        nodes.append(interface(name, cam, config.runtime, run_id))
    if config.factr.servers:
        # The single FACTR reader: publishes factr/<side> leader streams that the
        # consumers AND the dashboard read (never the HTTP servers directly).
        nodes.append(FactrInterface(config.factr, config.runtime, run_id))
    return nodes


def build_consumer(
    config: Config, run_id: str, *, task_name: str | None = None,
    unavailable_cameras: set[str] | frozenset[str] = frozenset(),
) -> ProcessNode:
    """The phase-selected consumer node: collection runs the recording teleop loop
    (reads FACTR + proprio, commands the arms at the collection frequency, samples
    available cameras software-synchronised, and exports LeRobot demos); eval runs the
    policy rollout (same observation schema, actions from the policy server);
    skill replays a taught joint trajectory; home_pose runs leader control without
    cameras or recording so the dashboard can capture measured follower qpos."""
    active_coeffs(config)  # validate the phase before constructing anything
    missing = unavailable_cameras.intersection(config.cameras)
    cameras = config.cameras
    # LeRobot requires a fixed image schema across all episodes in a dataset.
    # Keep the normal destination unchanged when every camera is available.
    suffix = "__without_" + "__".join(sorted(missing)) if missing else ""
    if missing and config.runtime.phase != "home_pose":
        cameras = {name: cam for name, cam in cameras.items() if name not in missing}
        log.warning("Recording without %s (dataset suffix %s)", sorted(missing), suffix)
    if config.runtime.phase == "skill":
        skill = load_skill(config.skill.root, config.skill.name)
        source_task = str(skill.source.get("task_name") or "")
        reset_for_requested_task = bool(
            task_name and getattr(config.task, "reset_skill", None) == skill.name
        )
        if (
            source_task
            and task_name
            and source_task != task_name
            and not reset_for_requested_task
        ):
            raise ValueError(
                f"skill {skill.name!r} belongs to task {source_task!r}, not "
                f"the requested task {task_name!r}"
            )
        skill_cfg = config.skill
        if missing:
            repo_id = skill_cfg.recording_repo_id or skill_replay_repo_id(config.task, skill)
            skill_cfg = replace(skill_cfg, recording_repo_id=repo_id + suffix)
        return SkillNode(
            skill_cfg,
            config.runtime,
            config.brain,
            run_id,
            config.arms,
            cameras,
            config.task,
            config.recording,
            task_name or source_task or None,
            skill,
            factr=config.factr,
        )
    if config.runtime.phase == "home_pose":
        unsupported = [
            side
            for side, arm in config.arms.items()
            if arm.control_enabled and arm.control.kind != "qpos"
        ]
        if unsupported:
            raise ValueError(
                "home-pose recording requires qpos control for selected arm(s): "
                f"{', '.join(unsupported)}"
            )
        return BrainNode(
            config.brain,
            config.runtime,
            config.factr,
            run_id,
            default_stream_names(config.arms),
            config.arms,
        )
    task = config.task
    if config.runtime.phase == "collection":
        if missing:
            collection = replace(task.collection, repo_id=task.collection.repo_id + suffix)
            task = replace(task, collection=collection)
        return CollectionNode(
            task,
            config.runtime,
            config.factr,
            config.brain,
            config.recording,
            run_id,
            config.arms,
            cameras,
        )
    if missing:
        task = replace(task, eval=replace(task.eval, repo_id=eval_repo_id(task) + suffix))
    return EvalNode(
        task,
        config.runtime,
        config.policy,
        config.brain,
        config.recording,
        run_id,
        config.arms,
        config.cameras,
        factr=config.factr,
        unavailable_cameras=missing,
        workspace_file=workspace_file(config),
        task_name=task_name,
    )


def workspace_file(config: Config) -> str | None:
    """The rig's calibration file, which a stream run's workspace gate is built from."""
    from .scene_depth import scene_calibration_path

    path = scene_calibration_path(config)
    return None if path is None else str(path.absolute())


def build_nodes(config: Config, run_id: str) -> list[ProcessNode]:
    """The set of spawned nodes for a one-shot run: hardware + the phase's consumer.

    Camera streams are produced unconditionally but are not in the brain's default
    subscription (proprio only); subscribe to them via ``brain.subscribe`` (see
    :func:`dual_flexiv_control.cameras.camera_stream_names`).
    """
    return [
        *build_hardware_nodes(config, run_id),
        # The rig's depth this run keeps (``depth.<camera>.during_runs``) or
        # its policy reads (``policy.depth``).
        *build_run_depth_nodes(config, run_id),
        # Streams the selected policy asked for (eval only; usually none).
        *build_policy_stream_nodes(config, run_id),
        build_consumer(config, run_id),
    ]


def run_system(config: Config, run_id: str | None = None) -> None:
    """Launch every node, supervise, and tear everything down cleanly."""
    from .orphans import tag_supervisor

    tag_supervisor()  # children carry our pid: future orphans become provable
    ctx = mp.get_context("spawn")  # never fork: flexivrdk has live threads/services
    run_id = run_id or make_run_id()
    duration_s = config.runtime.duration_s
    log.info(
        "starting run_id=%s sim=%s runtime_dir=%s",
        run_id,
        config.runtime.sim,
        config.runtime.runtime_dir,
    )

    stop_event = ctx.Event()
    nodes = build_nodes(config, run_id)
    procs = [
        ctx.Process(target=run_node, args=(node, stop_event), name=node.name)
        for node in nodes
    ]

    # Repeated signals escalate: the 1st stops cooperatively (the recording node
    # then gets runtime.save_grace_s to finalize its episode video); the 3rd sets
    # ``force`` so _shutdown abandons that wait — the operator's escape hatch from
    # a genuinely wedged save.
    force = threading.Event()
    signal_count = [0]

    def _handle(signum, _frame):  # noqa: ANN001
        signal_count[0] += 1
        if signal_count[0] == 1:
            log.info("orchestrator received signal %s -> stopping "
                     "(saving may take a while; Ctrl-C twice more to abandon it)", signum)
        elif signal_count[0] == 2:
            log.warning("stop already in progress — Ctrl-C once more to abandon the episode save")
        else:
            log.warning("repeated signals -> abandoning the episode save")
            force.set()
        stop_event.set()

    prev_int = signal.signal(signal.SIGINT, _handle)
    prev_term = signal.signal(signal.SIGTERM, _handle)

    deadline = None if duration_s is None else time.monotonic() + duration_s
    crashed_node = None  # (name, exitcode) of the first node to die abnormally, if any
    try:
        for proc in procs:
            proc.start()
        while not stop_event.is_set():
            if deadline is not None and time.monotonic() >= deadline:
                log.info("duration %.1fs elapsed -> stopping", duration_s)
                break
            for proc in procs:
                if not proc.is_alive():
                    # exitcode 0 == a node finished cleanly (e.g. collection hit its
                    # episode target); anything else is a crash we must surface.
                    if proc.exitcode not in (0, None):
                        log.warning(
                            "node %s crashed (exit code %s); stopping system",
                            proc.name,
                            proc.exitcode,
                        )
                        crashed_node = (proc.name, proc.exitcode)
                    else:
                        log.info(
                            "node %s finished (exit code %s); stopping system",
                            proc.name,
                            proc.exitcode,
                        )
                    stop_event.set()
                    break
            time.sleep(0.05)
    finally:
        _shutdown(procs, stop_event, save_grace_s=config.runtime.save_grace_s, force=force)
        n = cleanup_run(config.runtime.runtime_dir, run_id)
        log.info("shutdown complete; unlinked %d shm segment(s)", n)
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
    # Propagate a node crash as a non-zero process exit so the dashboard (which keys
    # its error popup off the exit code) surfaces it instead of reporting "finished".
    if crashed_node is not None:
        name, code = crashed_node
        raise SystemExit(f"node {name!r} crashed (exit code {code}); see log above")


#: Consumer nodes that finalize an episode (a long video encode) on shutdown.
#: The active one gets a far larger cooperative window than hardware nodes.
_RECORDING_NODES = frozenset({"collection", "eval"})
#: Prompt cooperative windows for hardware nodes (close the RDK/ZED handle fast).
_HARDWARE_GRACE_S = 5.0
_TERM_GRACE_S = 2.0


def _shutdown(procs, stop_event, save_grace_s: float = 300.0, force=None) -> None:
    """Cooperative stop -> SIGTERM -> SIGKILL escalation. Leaves no orphans.

    A recording consumer (collection or eval) may be draining a multi-thousand-frame
    video encode as it saves the in-progress episode on shutdown — that legitimately
    takes far longer than a hardware node's teardown. It gets a generous
    ``save_grace_s`` cooperative window so the episode actually commits; the hardware
    nodes keep the short window so a wedged RDK call is force-killed promptly and
    never keeps a live robot connection. The waits return the instant a proc exits,
    so a healthy node never waits out its whole window. Setting ``force`` (a
    ``threading.Event``, from repeated operator signals) abandons the cooperative
    waits and escalates immediately.
    """
    stop_event.set()
    saver = next((p for p in procs if p.name in _RECORDING_NODES), None)
    hardware = [p for p in procs if p is not saver]
    # Hardware nodes first: prompt cooperative unwind then escalation, so a
    # wedged arm is SIGKILLed within seconds regardless of how long the save runs.
    _escalate(hardware, cooperative_s=_HARDWARE_GRACE_S, force=force)
    # Recording consumer: wait out the episode-save video finalize (SIGKILL backstop).
    # Its frames are already buffered, so tearing the hardware down first is safe.
    if saver is not None:
        _escalate([saver], cooperative_s=save_grace_s, force=force)


def _escalate(procs, cooperative_s: float, force=None) -> None:
    """Join cooperatively, SIGTERM stragglers, then SIGKILL the genuinely wedged.

    ``cooperative_s`` bounds the wait for a clean unwind (cut short if ``force`` is
    set); SIGKILL (uncatchable, so no cooperative handler can block it) is the final
    backstop — no orphan survives, so a wedged child never keeps a live robot
    connection.
    """
    deadline = time.monotonic() + cooperative_s
    for proc in procs:
        # Slice the join so repeated operator signals (force) cut the wait short.
        while proc.is_alive() and time.monotonic() < deadline:
            if force is not None and force.is_set():
                break
            proc.join(timeout=0.25)
    for proc in procs:
        if proc.is_alive():
            log.warning("node %s still alive; sending SIGTERM", proc.name)
            proc.terminate()
    for proc in procs:
        if proc.is_alive():
            proc.join(timeout=_TERM_GRACE_S)
    for proc in procs:
        if proc.is_alive():
            log.error("node %s unresponsive; sending SIGKILL", proc.name)
            proc.kill()
            proc.join(timeout=2.0)


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # Convert the validated DictConfig into plain, typed, picklable dataclasses
    # (so nodes survive the spawn boundary unchanged), then resolve the runtime
    # dir to an absolute path against the launch cwd (hydra.job.chdir=false).
    config: Config = OmegaConf.to_object(cfg)
    if not os.path.isabs(config.runtime.runtime_dir):
        config.runtime.runtime_dir = os.path.abspath(config.runtime.runtime_dir)
    log.info("config:\n%s", OmegaConf.to_yaml(cfg))
    run_system(config)


if __name__ == "__main__":
    main()
