"""Serve one simulated table: step it in real time, share it with a session, show it in a browser.

    ~/dfc-sim/.venv/bin/python -m dfc_sim_world.server --world <folder> --port 8506 \\
        --randomize "<command printing a layout for {seed}>" --rollout "<command running the skill>"

The folder holds ``world.json`` (written by the rig side) and the shared files
of :mod:`dfc_sim_world.link`. The page is the viser viewer of the scene with a
**Randomize scene** and a **Simulate rollout** button. Both run a command the
rig side supplies, because generating a layout and running a skill are the
platform's business and happen under its interpreter:

- ``--randomize`` prints one JSON object with a ``layout`` (block poses in the
  tabletop frame) on its last line. ``{seed}`` in it is replaced by the seed.
- ``--rollout`` starts a session on this world, runs the skill and exits. Its
  output lines are shown as the status. It is stopped with SIGTERM.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import link

CLOCK = re.compile(r"^\d\d:\d\d:\d\d\s+")
FRAME_S = .04       # between camera frames while a session is attached: 25 Hz
IDLE_FRAME_S = .5   # between camera frames otherwise
SHOW_S = .04        # between draws of the page


class Job:
    """One rig-side command at a time, its newest output line, and how it ended."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.kind = None
        self.proc = None
        self.line = ""
        self.result = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, kind: str, command: list[str]) -> bool:
        with self._lock:
            if self.running:
                return False
            self.kind, self.line, self.result = kind, "starting…", None
            log = (self.folder / f"{kind}.log").open("w")
            self.proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
            threading.Thread(target=self._follow, args=(self.proc, log), daemon=True).start()
            return True

    def _follow(self, proc, log) -> None:
        last = ""
        with log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if line.strip():
                    last = line.strip()
                    self.line = CLOCK.sub("", last)[:300]  # the rig-side scripts stamp their lines
        code = proc.wait()
        self.result = (code, last)

    def take(self):
        """The finished job's kind, exit code and last line, once."""
        with self._lock:
            if self.proc is None or self.result is None:
                return None
            done = (self.kind, *self.result)
            self.proc = self.result = None
            return done

    def stop(self) -> None:
        if self.running:
            os.killpg(self.proc.pid, signal.SIGTERM)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", type=Path, required=True, help="folder holding world.json")
    parser.add_argument("--port", type=int, default=8506, help="where the page is served; 0 serves none")
    parser.add_argument("--randomize", default="", help="command that prints a layout; {seed} is replaced")
    parser.add_argument("--rollout", default="", help="command that runs the skill on this world")
    parser.add_argument("--title", default="DFC simulated table")
    args = parser.parse_args(argv)

    folder = args.world.resolve()
    spec = json.loads((folder / "world.json").read_text())
    if link.server(folder) is not None:
        raise SystemExit(f"another server already serves {folder}")

    from .world import World

    world = World(spec)
    state = link.open_state(folder, world.width)
    joints = link.Joints(folder, create=True)
    frames = link.Frames(folder, spec["parameters"]["image_size"], create=True)
    job = Job(folder)
    wanted = {"randomize": False, "rollout": False, "stop": False, "quit": False}
    signal.signal(signal.SIGTERM, lambda *_: wanted.update(quit=True))

    viewer = status = seed_box = None
    buttons = {}
    if args.port:
        import robosimstudio as rss
        from .world import TABLE_TOP

        viewer = rss.viewer(world.sim, port=args.port, label=args.title)
        viewer.aim_camera((1.1, .9, TABLE_TOP + .9), (0., -.15, TABLE_TOP + .05))
        gui = viewer.gui
        with gui.add_folder("Scene", order=-1.):  # above the simulator's own folders
            status = gui.add_markdown("Idle.")
            seed_box = gui.add_number("Seed", initial_value=int(spec.get("seed", 0)), disabled=True)
            buttons["randomize"] = gui.add_button("Randomize scene", disabled=not args.randomize)
            buttons["rollout"] = gui.add_button("Simulate rollout", disabled=not args.rollout)
            buttons["stop"] = gui.add_button("Stop rollout", disabled=True)
        # A viser callback runs on viser's thread. It only raises a flag; the loop below acts on it.
        for name, button in buttons.items():
            button.on_click(lambda _, name=name: wanted.__setitem__(name, True))
    # Run the loop's three calls a few times so their first-call costs are paid before a session attaches.
    frame_every, show_every = max(1, round(FRAME_S / world.dt)), max(1, round(SHOW_S / world.dt))
    for i in range(round(.5 / world.dt)):
        world.step()
        if i % frame_every == 0:
            world.render()
        if viewer is not None and i % show_every == 0:
            viewer.show()
    # Building the scene leaves about a million Python objects. A full garbage collection over them takes half
    # a second, and one came due some ten seconds into every run: long enough for a skill to find the camera
    # stale. Collect once now and set what is left aside, so later collections only look at what the loop makes.
    gc.collect()
    gc.freeze()
    link.announce(folder, port=args.port)

    def say(text: str) -> None:
        if status is not None and status.content != text:
            status.content = text

    def randomize() -> None:
        seed = int(np.random.default_rng().integers(1, 2**31 - 1))
        if seed_box is not None:
            seed_box.value = seed
        job.start("randomize", shlex.split(args.randomize.replace("{seed}", str(seed))))

    def finished(kind: str, code: int, last: str) -> None:
        if kind == "rollout":
            say(f"Rollout ended. {last}" if code == 0 else f"Rollout failed (exit {code}). {last}")
            return
        try:
            layout = json.loads(last)["layout"]
            if code or not isinstance(layout, list) or not layout:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            say(f"Could not randomize the scene. {last}")
            return
        if len(layout) != world.n:
            # The scene is compiled for a fixed number of objects. Start again with the new one.
            spec["blocks"], spec["seed"] = layout, int(seed_box.value) if seed_box is not None else 0
            (folder / "world.json").write_text(json.dumps(spec))
            say(f"Rebuilding the scene for {len(layout)} objects…")
            wanted["restart"] = True
            return
        world.hold()
        world.set_blocks(layout)
        say(f"New scene from seed {int(seed_box.value) if seed_box is not None else '?'}: {len(layout)} objects.")

    period = world.dt
    due = time.perf_counter()
    step = shown = written = 0
    last_frame = last_log = slowest = 0.
    log = (folder / "blocks.jsonl").open("a")
    try:
        while not wanted["quit"] and not wanted.get("restart"):
            if wanted["randomize"]:
                wanted["randomize"] = False
                if job.running:
                    say("Busy. Wait for the current rollout to end, or stop it.")
                elif args.randomize:
                    randomize()
            if wanted["rollout"]:
                wanted["rollout"] = False
                if not job.running and args.rollout:
                    job.start("rollout", shlex.split(args.rollout))
            if wanted["stop"]:
                wanted["stop"] = False
                job.stop()
            done = job.take()
            if done is not None:
                finished(*done)
            if job.running:
                say(("Rollout: " if job.kind == "rollout" else "Generating a scene: ") + job.line)
            if buttons:
                busy = job.running
                buttons["stop"].disabled = not (busy and job.kind == "rollout")
                buttons["randomize"].disabled = busy or not args.randomize
                buttons["rollout"].disabled = busy or not args.rollout

            began = time.perf_counter()
            if viewer is None or viewer.should_step():
                q = joints.read()
                grip = float(state[0])
                world.step(q, None if np.isnan(grip) else grip)
                step += 1
                width = world.width
                moving = abs(width - getattr(world, "_last_width", width)) > .0005 * period / .02
                world._last_width = width
                state[2:6] = [width, world.grip_force, float(moving), state[5] + 1]
                now = time.time()
                if (q is not None and step % frame_every == 0) or now - last_frame >= IDLE_FRAME_S:
                    last_frame = now
                    picture = world.render()
                    frames.write(picture["left"], picture["right"], picture["depth"])
                    written += 1
                if now - last_log >= 1.:
                    last_log = now
                    blocks = world.blocks
                    if not np.isfinite(blocks).all():
                        say("The simulation became unstable. Randomize the scene to start again.")
                    else:
                        # How the loop kept up over the last second: its slowest pass and the frames it wrote.
                        log.write(json.dumps({"t": round(now, 3), "blocks": blocks.round(5).tolist(),
                                              "width": round(width, 5), "slowest_ms": round(1000 * slowest, 1),
                                              "frames": written}) + "\n")
                        log.flush()
                    slowest, written = 0., 0
            if viewer is not None:
                shown += 1
                if shown % show_every == 0:
                    viewer.show()
            slowest = max(slowest, time.perf_counter() - began)
            due += period
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -.5:
                due = time.perf_counter()  # fell behind: do not try to catch up
    finally:
        job.stop()
        log.close()
        (folder / "server.json").unlink(missing_ok=True)
        if viewer is not None:
            viewer.close()
        world.close()
    if wanted.get("restart"):
        os.execv(sys.executable, [sys.executable, "-m", "dfc_sim_world.server", *(argv or sys.argv[1:])])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
