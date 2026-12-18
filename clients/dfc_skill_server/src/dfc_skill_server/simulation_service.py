"""Decision-side simulation library. The operator's coding CLI runs separately."""
from __future__ import annotations

import json
import sqlite3
import time

import msgpack

from .preflight import MAX_ROWS, prepare_inputs
from .simulation_store import SimulationStore

_OFFER_LIMIT = 16
_SUMMARY_BYTES = 512


def available_coders(directory):
    """A coding worker advertises one budgeted job at a time, only while idle."""
    try:
        lease = json.loads((directory / "coder.json").read_bytes())
        if (0 <= time.time() - lease["updated"] < 5
                and isinstance(lease["token"], str) and len(lease["token"]) == 32
                and isinstance(lease["agents"], list)
                and set(lease["agents"]) <= {"codex", "fable"}):
            return lease
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"agents": []}


class SimulationService:
    def __init__(self, designs, image):
        self.store = SimulationStore(designs.path.parent, designs.scope)
        self.image = image

    def offer(self, default_jenga):
        context = {"simulation_coders": available_coders(self.store.directory)["agents"],
                   "simulation_default": "jenga" if default_jenga else None}
        try:
            rows = self.store.recent_projects(_OFFER_LIMIT + 1)
        except (sqlite3.Error, OSError, ValueError):
            context["simulations_unavailable"] = True
            return context
        projects = []
        for row in rows[:_OFFER_LIMIT]:
            summary = " ".join(row["summary"].split())
            if len(summary.encode()) > _SUMMARY_BYTES:
                summary = summary.encode()[:_SUMMARY_BYTES - 3].decode(errors="ignore") + "…"
            projects.append({**row, "summary": summary})
        context["simulations"] = projects
        if len(rows) > _OFFER_LIMIT:
            context["simulations_truncated"] = True
        return context

    def select(self, name, revision):
        record = self.store.get(name, revision)
        return record["files"], {k: record[k] for k in ("name", "revision", "digest")}

    def call(self, tool, rollout, **args):
        if tool == "list_simulations":
            return self.store.catalog()
        if tool == "inspect_simulation":
            return self.store.inspect(**args)
        if tool == "simulation_job":
            deadline = time.monotonic() + args.get("wait_s", 0)
            while True:
                job = self.store.job(args["job_id"])
                remaining = deadline - time.monotonic()
                if remaining <= 0 or job["status"] not in ("running", "queued") or rollout.stopped():
                    return job
                time.sleep(min(remaining, .2))
        if rollout.stopped():
            raise ValueError("simulation offer is no longer active")
        if tool == "save_simulation":
            if "template" in args:
                from .simulation_project import template_files

                args["files"] = template_files(args.pop("template"), args.pop("blocks", None))
            return self.store.save(**args)
        if tool != "develop_simulation":
            raise ValueError("unknown simulation tool")
        lease = available_coders(self.store.directory)
        if args["agent"] not in lease["agents"]:
            raise ValueError("coding worker busy or unavailable, check recent jobs")
        if lease.get("image") != self.image:
            raise ValueError("coding worker and rollout use different images, restart the coder "
                             f"with --image {self.image}")
        rig, source, _ = rollout.simulation_inputs(args)
        _, rig_name, entry = rollout.programs
        files = prepare_inputs(rig, rollout.episode, rollout.home, (rig_name, entry),
                               rollout.held, rollout.stopped, source, args.get("rows", MAX_ROWS),
                               {"blocks": args.get("blocks")})
        # Capture exactly once. Experiments get neither a live stream nor a controller connection.
        snapshot = msgpack.packb(files, use_bin_type=True)
        template = args.get("template")
        if "revision" not in args and not template:
            template = "jenga" if rollout.simulate_enabled else "empty"
        if available_coders(self.store.directory).get("token") != lease["token"]:
            raise ValueError("coding worker slot expired while taking the snapshot")
        return self.store.enqueue(args["name"], args["agent"], args["instruction"],
                                  args.get("revision"), template, snapshot,
                                  token=lease["token"], commit_guard=args.get("commit_guard"))
