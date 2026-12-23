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

With ``--replay <folder>`` another page can ask for a recorded run to be shown
instead (:class:`dfc_sim_world.link.Replay`): while it asks, and no session or
rollout uses the table, the scene is drawn as the recording has it at the moment
asked for, seen from the static camera, and the physics waits. Either button
takes the table back until the page asks for another moment.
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
REFRESH_S = 20.     # between looks at which rollouts are on offer
NO_SKILL = "no saved skill"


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


class Rollouts:
    """The rollouts the page offers, as a rig-side command lists them, looked up again every so often."""

    def __init__(self, command: str) -> None:
        self._command = shlex.split(command)
        self._items: dict[str, list[str]] = {}
        self._shown: tuple = ()
        self._lock = threading.Lock()
        if self._command:
            threading.Thread(target=self._watch, daemon=True).start()

    def refresh(self) -> None:
        if not self._command:
            return
        try:
            done = subprocess.run(self._command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            rows = json.loads(done.stdout.strip().splitlines()[-1])
            items = {str(row["label"]): [str(part) for part in row["command"]] for row in rows}
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
            return  # keep what was on offer; the next look may succeed
        with self._lock:
            self._items = items

    def _watch(self) -> None:
        while True:
            time.sleep(REFRESH_S)
            self.refresh()

    @property
    def labels(self) -> tuple:
        with self._lock:
            return tuple(self._items)

    def command(self, label: str):
        with self._lock:
            return self._items.get(label)

    def changed(self) -> bool:
        """Whether the offer differs from the last time this was asked."""
        labels = self.labels
        if labels == self._shown:
            return False
        self._shown = labels
        return True


class Recording:
    """A recorded run of a measurement table (``dfc_sim_world.table``), matched to a world's bodies by name."""

    def __init__(self, path: str, labels: list) -> None:
        with np.load(path) as data:
            self.t, bodies, names = data["t"], data["bodies"], [str(name) for name in data["labels"]]
        if not len(self.t):
            raise ValueError("the recording is empty")
        ours = {name: index for index, name in enumerate(labels)}
        theirs = [index for index, name in enumerate(names) if name in ours]
        self.into = np.array([ours[names[index]] for index in theirs], dtype=int)
        self.bodies = bodies[:, theirs]
        self.unmatched = len(set(names) ^ set(labels))   # bodies only one of the two has: drawn where they are

    def at(self, t: float) -> np.ndarray:
        """Every matched body's pose at the newest recorded frame up to ``t``."""
        return self.bodies[int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 1))]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world", type=Path, required=True, help="folder holding world.json")
    parser.add_argument("--replay", type=Path, default=None,
                        help="folder another page writes its replay requests into (dfc_sim_world.link.Replay)")
    parser.add_argument("--port", type=int, default=8506, help="where the page is served; 0 serves none")
    parser.add_argument("--randomize", default="", help="command that prints a layout; {seed} is replaced")
    parser.add_argument("--rollouts", default="", help="command that prints the rollouts on offer as JSON: "
                        'a list of {"label": text for the dropdown, "command": [program, argument, ...]}')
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

    offered = Rollouts(args.rollouts)
    offered.refresh()
    viewer = status = seed_box = picker = None
    buttons = {}
    if args.port:
        import robosimstudio as rss
        from .world import TABLE_TOP

        viewer = rss.viewer(world.sim, port=args.port, label=args.title)
        # Where the page opens: (eye, look at), over the table from the front right.
        opening = ((1.1, .9, TABLE_TOP + .9), (0., -.15, TABLE_TOP + .05))
        viewer.aim_camera(*opening)
        gui = viewer.gui
        with gui.add_folder("Scene", order=-1.):  # above the simulator's own folders
            status = gui.add_markdown("Idle.")
            seed_box = gui.add_number("Seed", initial_value=int(spec.get("seed", 0)), disabled=True)
            buttons["randomize"] = gui.add_button("Randomize scene", disabled=not args.randomize)
            picker = gui.add_dropdown("Skill", options=offered.labels or (NO_SKILL,))
            buttons["rollout"] = gui.add_button("Simulate rollout", disabled=not offered.labels)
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
            last = CLOCK.sub("", last)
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
        spec["blocks"] = layout  # what a later reset returns to
        say(f"New scene from seed {int(seed_box.value) if seed_box is not None else '?'}: {len(layout)} objects.")

    # A recorded run shown at a page's request (--replay).
    replay = {"link": None, "serial": None, "recording": None, "t": None, "on": False, "dismissed": None}
    camera = np.array(spec["camera_pose"], dtype=float)
    fov = 2 * float(np.arctan(spec["parameters"]["image_size"][1] / 2 / np.array(spec["parameters"]["K"])[1][1]))

    def static_view(client=None) -> None:
        """Look at the scene as the static camera does: where the recording's video was taken from."""
        from .world import TABLE_TOP

        eye = camera[:3, 3] + [0., 0., TABLE_TOP]
        along = camera[:3, 2]
        reach = (eye[2] - TABLE_TOP) / -along[2] if along[2] < -1e-6 else 1.
        viewer.aim_camera(tuple(eye), tuple(eye + reach * along))
        for one in ([client] if client is not None else viewer.server.get_clients().values()):
            one.camera.fov = fov

    def home_view() -> None:
        """Back to the view the page opens on, as wide as it opens."""
        viewer.aim_camera(*opening)
        for one in viewer.server.get_clients().values():
            one.camera.fov = viewer.server.initial_camera.fov

    if viewer is not None and args.replay is not None:
        # A browser that opens the page while a recording is shown starts in the same view.
        viewer.server.on_client_connect(lambda client: static_view(client) if replay["on"] else None)

    def replaying(busy: bool) -> bool:
        """Draw the moment a page asks for, if one does and the table is free. Whether it was drawn."""
        if viewer is None or args.replay is None or busy:
            return False
        if replay["link"] is None:
            if not (args.replay / "replay.f64").exists():
                return False
            replay["link"] = link.Replay(args.replay)
        asked = replay["link"].read()
        if asked is None or asked == replay["dismissed"]:
            return False
        serial, t = asked
        if serial != replay["serial"]:
            replay.update(serial=serial, recording=None, t=None)
            path = replay["link"].path()
            try:
                replay["recording"] = Recording(path, world.body_labels)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                say(f"Cannot show the recorded rollout: {type(exc).__name__}: {exc}")
        recording = replay["recording"]
        if recording is None:
            return False
        if not replay["on"]:
            static_view()
            # The controls fold away so the table is seen whole beside the recording; opening them is one click.
            viewer.server.gui.main_panel.minimize()
            say("Showing a recorded rollout. Randomize scene or Simulate rollout takes the table back."
                + (f" {recording.unmatched} of its bodies are not in this scene." if recording.unmatched else ""))
        if t != replay["t"]:
            world.show_bodies(recording.at(t), recording.into)
            replay["t"] = t
        return True

    period = world.dt
    due = time.perf_counter()
    step = shown = written = 0
    last_frame = last_log = slowest = 0.
    log = (folder / "blocks.jsonl").open("a")
    try:
        while not wanted["quit"] and not wanted.get("restart"):
            if (wanted["randomize"] or wanted["rollout"]) and replay["on"]:
                # A button takes the table back from a recording, until the page asks for another moment.
                replay["dismissed"] = replay["link"].read()
            if wanted["randomize"]:
                wanted["randomize"] = False
                if job.running:
                    say("Busy. Wait for the current rollout to end, or stop it.")
                elif args.randomize:
                    randomize()
            if wanted["rollout"]:
                wanted["rollout"] = False
                command = offered.command(picker.value) if picker is not None else None
                if not job.running and command:
                    job.start("rollout", command)
            if picker is not None and offered.changed():
                # Skills saved since the page was built. Keep the selection when it is still on offer.
                labels = offered.labels or (NO_SKILL,)
                chosen = picker.value
                picker.options = labels
                picker.value = chosen if chosen in labels else labels[0]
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
                buttons["rollout"].disabled = busy or not offered.labels

            began = time.perf_counter()
            if step % 25 == 0 and (token := link.take_reset(folder)) is not None:
                # A rig-side run asks for its starting scene again. The arms stay with the session.
                world.set_blocks(spec["blocks"])
                link.finish_reset(folder, token)
                say("Scene reset to its starting layout.")
            q = joints.read()
            was, replay["on"] = replay["on"], replaying(job.running or q is not None)
            if was and not replay["on"]:
                replay["t"] = None
                viewer.server.gui.main_panel.expand()
                home_view()
                say("Idle.")
            if replay["on"]:
                pass   # the physics waits; what it holds is drawn again once the page stops asking
            elif viewer is None or viewer.should_step():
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
