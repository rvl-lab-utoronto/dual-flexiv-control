"""Per-episode controller settings and source revisions for replay."""

from __future__ import annotations

from dataclasses import asdict
import logging
import os
import time

from ..configs import ArmCfg, ControlCoeffsCfg, FactrCfg, RecordingCfg, RuntimeCfg
from ..run_reports import arm_control_report, read_report
from .revisions import recording_revisions

log = logging.getLogger(__name__)


class RecordingProvenance:
    """Snapshot the run before publishing control channels, read gains at save.

    Each arm reports once after switching mode. A teleop run can save multiple
    episodes under those same settings. The next consumer gets a new snapshot.
    """

    def __init__(
        self,
        runtime: RuntimeCfg,
        run_id: str,
        recording: RecordingCfg,
        arms: dict[str, ArmCfg],
        coeffs: ControlCoeffsCfg,
        factr: FactrCfg | None = None,
    ):
        self.runtime_dir = runtime.runtime_dir
        self.run_id = run_id
        self.consumer_pid = os.getpid()
        self.started_at = time.time()
        self.control = {
            "phase": runtime.phase,
            "sim": runtime.sim,
            "coeffs": asdict(coeffs),
            "arms": {
                side: {
                    "controller": asdict(arm.control),
                    "rate_hz": arm.rate_hz,
                    "tool_name": arm.tool_name,
                    "wrench_frame": arm.wrench_frame,
                    "gripper": asdict(arm.gripper),
                }
                for side, arm in arms.items()
            },
        }
        factr_workdir = None
        if factr and factr.servers:
            self.control["factr_leaders"] = {
                side: asdict(leader) for side, leader in factr.leaders.items()
                if side in factr.servers
            }
            if factr.launch.enabled and not runtime.sim:
                factr_workdir = factr.launch.workdir
        self.repositories = recording_revisions(
            factr_workdir=factr_workdir, repository_paths=recording.repository_paths
        )

    def annotate(self, episode: dict) -> None:
        arms = {}
        for side, settings in self.control["arms"].items():
            applied = None
            if not self.control["sim"]:
                applied = read_report(
                    self.runtime_dir, self.run_id, arm_control_report(side, self.consumer_pid),
                    since_ts=self.started_at,
                )
                if applied is None:
                    log.warning("No applied control settings reported for %s in this run", side)
            arms[side] = {**settings, "applied": applied}
        episode["control"] = {**self.control, "arms": arms}
        repositories = dict(self.repositories)
        # The skill server can run a pinned commit on a different host.
        server = episode.get("policy", {}).get("server")
        skill = server.get("skill") if isinstance(server, dict) else None
        if isinstance(skill, dict) and skill.get("commit"):
            repositories["skill-library"] = {
                "commit": skill["commit"], "dirty": skill.get("dirty")
            }
        episode["repositories"] = repositories
