"""Many tables in one simulator: every trial of a set stepped together on the GPU.

    ~/dfc-sim/.venv/bin/python -m dfc_sim_world.tables <world.json> --worlds 97 --socket <path> [--rates 30,2]

:mod:`dfc_sim_world.table` is one table in one process. This is the same table
many times over in a single model, which a GPU steps in one call that costs
little more for a hundred tables than for one. Each trial connects to the
socket, takes a table of its own and talks to it exactly as it would to
``dfc_sim_world.table`` (``step``, ``frames``, ``close``), after one request the
single table does not have:

- ``attach``: ``blocks``, the layout this trial starts from. The reply is the
  single table's ``ready`` message.

Time still passes for a table only when its trial asks. A step of the model
advances the tables whose trials have named a later moment; every other table
(its program is planning, or looking at a picture) is put back exactly where it
was, so what a trial sees does not depend on what the others are doing or on
how fast the host computes.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import socket
import sys
import threading
import time
from collections import deque

import numpy as np
import warp as wp

from .table import KEEP
from .world import reported_width

GATHER_S = .0003  # how long a step waits for a trial that was just answered to send its next row (longer only idles the GPU: 8 trials ran at 5 ms a step with 2 ms here)


#: What drawing one view gives: the static pair's left picture brings the depth, a wrist camera its own.
VIEW_ARRAYS = {"left": ("left", "depth"), "right": ("right",)}


class Tables:
    """``count`` copies of one world, each with a clock of its own."""

    def __init__(self, spec: dict, count: int, rates, device: str = "cuda") -> None:
        import warp as wp

        from . import robot as rss_robot
        from .world import FINGER_KP, GRIP_FORCE, World

        self._wp = wp
        self.count = int(count)
        self.world = World(spec, cameras=False, device=device, num_worlds=self.count)
        # Pictures come from a one-table copy of the scene: the renderer draws every table of a model
        # at once, which is the wrong price for the one look a trial asks for.
        self.painter = World(spec, cameras=True, device=device)
        sim, model = self.world.sim, self.world.sim.model
        self.sim = sim
        self.dt = self.world.dt
        self.nq = model.joint_coord_count // self.count
        self.nd = model.joint_dof_count // self.count
        self.nb = model.body_count // self.count
        self.sides = list(self.world.start_q)
        self.jaws = list(self.world.jaws)
        self.opening = self.world.opening
        self._kp, self._force = FINGER_KP, GRIP_FORCE
        self._q = {side: np.array([self.world._joint_q[f"{side}_{joint}"] for joint in rss_robot.JOINTS])
                   for side in self.sides}
        self._qd = {side: np.array([self.world._joint_qd[f"{side}_{joint}"] for joint in rss_robot.JOINTS])
                    for side in self.sides}
        self._fingers = {side: np.array([self.world._joint_q[f"{side}_finger_{name}"] for name in "ab"])
                         for side in self.jaws}
        self._blocks = self.world._bodies % self.nb
        self._block_q, self._block_qd = self.world._block_q % self.nq, self.world._block_qd % self.nd
        if max(max(index.max() for index in self._q.values()), self._block_q.max()) >= self.nq:
            raise RuntimeError("the model's first world is not laid out first")

        self.targets = sim.control.joint_target_q.numpy().reshape(self.count, self.nq).copy()
        self._sent = None
        self.steps = np.zeros(self.count, dtype=np.int64)
        # Per jaw, a row a table: the gap it was last sent to, and whether it is moving.
        self.goal = np.array([[self.world.gap(side)] * self.count for side in self.jaws]).reshape(len(self.jaws), -1)
        self.drive = self.world.new_drive(np.stack([self.targets[:, self._q[side]] for side in self.sides], axis=1),
                                          self.goal.T)
        self.moving = np.zeros((len(self.jaws), self.count), dtype=bool)
        self.moments = [{float(rate): deque(maxlen=KEEP) for rate in rates} for _ in range(self.count)]
        self.pictures = [{} for _ in range(self.count)]
        self._rng = [np.random.default_rng(0) for _ in range(self.count)]

        # What a held table is put back to: both of the pipeline's states, kept on the device.
        pipeline = sim.pipeline
        self._states = (pipeline.state_0, pipeline.state_1)
        self._kept = [[wp.clone(array) for array in self._arrays(state)] for state in self._states]
        self._held = wp.zeros(self.count, dtype=wp.int32, device=model.device)
        self._read()
        self._width = self._widths()
        for world in range(self.count):
            self._remember(world)

    @staticmethod
    def _arrays(state):
        return (state.joint_q, state.joint_qd, state.body_q, state.body_qd)

    def _read(self) -> None:
        self.sim.sync()
        state = self.sim.state
        self._jq = state.joint_q.numpy().reshape(self.count, self.nq)
        self._jqd = state.joint_qd.numpy().reshape(self.count, self.nd)
        self._bq = state.body_q.numpy().reshape(self.count, self.nb, 7)
        self._bqd = state.body_qd.numpy().reshape(self.count, self.nb, 6)

    def _widths(self) -> np.ndarray:
        """The gap of every jaw on every table: a row a jaw."""
        return np.array([self._jq[:, self._fingers[side]].sum(axis=1) for side in self.jaws],
                        dtype=float).reshape(len(self.jaws), self.count)

    def _remember(self, world: int) -> None:
        t, bodies = self.steps[world] * self.dt, None
        for rate, kept in self.moments[world].items():
            index = int(np.floor(t * rate + 1e-9))
            if kept and kept[-1][0] >= index:
                continue
            if bodies is None:
                bodies = self._bq[world].copy()
            if len(kept) == kept.maxlen:
                self.pictures[world].pop((rate, kept[0][0]), None)
            kept.append((index, float(t), bodies))

    # One table ----------------------------------------------------------------

    def set_blocks(self, world: int, poses) -> None:
        """Put this table's blocks somewhere, at rest."""
        from .world import _block

        if len(poses) != len(self._blocks):
            raise ValueError(f"these tables were built with {len(self._blocks)} blocks, not {len(poses)}")
        self.sim.pipeline.sync()
        for state in self._states:
            q = state.joint_q.numpy().reshape(self.count, self.nq).copy()
            qd = state.joint_qd.numpy().reshape(self.count, self.nd).copy()
            for i, pose in enumerate(poses):
                at, quat = _block(pose)
                q[world, self._block_q[i]:self._block_q[i] + 7] = (*at, *quat)
                qd[world, self._block_qd[i]:self._block_qd[i] + 6] = 0.
            state.joint_q.assign(q.ravel())
            state.joint_qd.assign(qd.ravel())

    def command(self, world: int, q, grip) -> None:
        for side, target in (q or {}).items():
            self.targets[world, self._q[side]] = target
        if grip is not None:
            for jaw, side in enumerate(self.jaws):  # one number for every jaw, or a side to its number
                value = grip.get(side) if isinstance(grip, dict) else grip
                if value is None:
                    continue
                self.goal[jaw, world] = (1 - float(np.clip(value, 0., 1.))) * self.opening

    def state(self, world: int) -> dict:
        blocks = np.empty((len(self._blocks), 7))
        q = self._bq[world, self._blocks]
        blocks[:, :3] = q[:, :3]
        blocks[:, 2] -= _table_top()
        blocks[:, 3] = q[:, 6]
        blocks[:, 4:] = q[:, 3:6]
        jaws = {}
        for jaw, side in enumerate(self.jaws):
            gap = float(self._width[jaw, world])
            press = float(np.clip(self._kp * (gap - self.drive.gaps[world, jaw]) / 2, 0., self._force))
            jaws[side] = {"width": reported_width(gap, press), "force": press,
                          "moving": bool(self.moving[jaw, world])}
        first = jaws[self.jaws[0]] if self.jaws else {"width": 0., "force": 0., "moving": False}
        return {
            "t": float(self.steps[world] * self.dt), "steps": int(self.steps[world]), "dt": self.dt,
            "substeps": self.world.substeps,
            "q": {side: self._jq[world, self._q[side]].tolist() for side in self.sides},
            "dq": {side: self._jqd[world, self._qd[side]].tolist() for side in self.sides},
            "told": {side: self.drive.arms[world, i].tolist() for i, side in enumerate(self.sides)},
            "width": first["width"], "moving": first["moving"], "force": first["force"], "jaws": jaws,
            "blocks": blocks.tolist(),
            "block_speed": float(np.abs(self._bqd[world, self._blocks]).max()) if len(self._blocks) else 0.,
            "finite": bool(np.isfinite(blocks).all()),
        }

    def frames(self, world: int, rate: float, count: int, draw: bool = True, views=None) -> tuple[dict, dict]:
        kept = self.moments[world].get(float(rate))
        if kept is None:
            raise ValueError(f"no camera runs at {rate:g} Hz here (rates: {sorted(self.moments[world])})")
        chosen = list(kept)[-max(1, int(count)):]
        head = {"t": [t for _, t, _ in chosen], "index": [index for index, _, _ in chosen]}
        painter = self.painter
        views = tuple(view for view in painter.views if views is None or view in views)
        # Where each camera was at each of those moments, on the tabletop: a wrist camera moves with its arm.
        head["poses"] = {view: [painter.camera_pose(view, bodies).tolist() for _, _, bodies in chosen]
                         for view in views}
        if not draw:
            return head, {}
        drawn = []
        for index, _, bodies in chosen:
            picture = self.pictures[world].setdefault((float(rate), index), {})
            missing = tuple(view for view in views if view not in picture)
            if missing:
                painter._rng = self._rng[world]  # each table's camera noise is its own sequence
                picture.update(painter.render(bodies=bodies, views=missing))
            drawn.append(picture)
        names = [name for view in views for name in VIEW_ARRAYS.get(view, (view, f"{view}_depth"))]
        return head, {name: np.stack([picture[name] for picture in drawn]) for name in names}

    # All of them --------------------------------------------------------------

    def step(self, moving) -> None:
        """One control period for the tables in ``moving``; every other table stays exactly as it is."""
        wp = self._wp
        moving = np.asarray(sorted(moving), dtype=int)
        held = np.ones(self.count, dtype=np.int32)
        held[moving] = 0
        # What the motors are told: the commands as the rig's arms and jaws would be following them by now.
        self.drive.step(np.stack([self.targets[:, self._q[side]] for side in self.sides], axis=1), self.goal.T, moving)
        told = self.targets.copy()
        for arm, side in enumerate(self.sides):
            told[:, self._q[side]] = self.drive.arms[:, arm]
        for jaw, side in enumerate(self.jaws):
            told[:, self._fingers[side]] = self.drive.gaps[:, jaw, None] / 2
        if self._sent is None or not np.array_equal(self._sent, told):
            self.sim.control.joint_target_q.assign(told.ravel())
            self._sent = told
        holding = bool(held.any())
        if holding:
            self._held.assign(held)
            for state, kept in zip(self._states, self._kept):
                for array, copy in zip(self._arrays(state), kept):
                    wp.copy(copy, array)
        self.sim.step_teleop()
        if holding:
            for state, kept in zip(self._states, self._kept):
                for array, copy, per, kernel in zip(self._arrays(state), kept, (self.nq, self.nd, self.nb, self.nb),
                                                    _RESTORE):
                    wp.launch(kernel, dim=array.shape[0],
                              inputs=[self._held, per, copy], outputs=[array], device=array.device)
        self._read()
        width = self._widths()
        for world in moving:
            self.steps[world] += 1
            # The same test the real-time server reports to the arm: 0.5 mm in 20 ms.
            self.moving[:, world] = np.abs(width[:, world] - self._width[:, world]) > .0005 * self.dt / .02
            self._remember(world)
        self._width = width

    def close(self) -> None:
        self.painter.close()
        self.world.close()


def _table_top() -> float:
    from .world import TABLE_TOP

    return TABLE_TOP


@wp.kernel
def _restore_scalars(held: wp.array(dtype=wp.int32), per: int, kept: wp.array(dtype=wp.float32),
                     now: wp.array(dtype=wp.float32)):
    i = wp.tid()
    if held[i // per] != 0:
        now[i] = kept[i]


@wp.kernel
def _restore_poses(held: wp.array(dtype=wp.int32), per: int, kept: wp.array(dtype=wp.transform),
                   now: wp.array(dtype=wp.transform)):
    i = wp.tid()
    if held[i // per] != 0:
        now[i] = kept[i]


@wp.kernel
def _restore_twists(held: wp.array(dtype=wp.int32), per: int, kept: wp.array(dtype=wp.spatial_vector),
                    now: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    if held[i // per] != 0:
        now[i] = kept[i]


_RESTORE = (_restore_scalars, _restore_scalars, _restore_poses, _restore_twists)  # as Tables._arrays lists them


# The server --------------------------------------------------------------------


class _Trial:
    def __init__(self, connection) -> None:
        self.connection = connection
        self.inbound = connection.makefile("rb")
        self.outbound = connection.makefile("wb")
        self.world = None
        self.until = None       # the moment a pending ``step`` asked for
        self.answered = 0.      # when the last reply went out
        self.ended = None       # why this trial's table is over, once it is


def serve(tables: Tables, listener, say=lambda *_: None) -> None:
    """Answer trials until the listener is closed and every trial has left."""
    from . import wire

    inbox: queue.Queue = queue.Queue()
    free = list(range(tables.count))[::-1]

    def reader(trial):
        try:
            while True:
                request, _ = wire.read(trial.inbound)
                inbox.put((trial, request))
        except (EOFError, OSError, ValueError):
            inbox.put((trial, {"op": "gone"}))

    def accept():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                inbox.put((None, {"op": "stopped"}))
                return
            trial = _Trial(connection)
            threading.Thread(target=reader, args=(trial,), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    trials: set = set()
    stopped = False

    def reply(trial, header, arrays=None):
        try:
            wire.write(trial.outbound, header, arrays)
        except OSError:
            pass
        except ValueError as exc:
            # One table's physics has blown up (its state is not finite). That trial ends with the reason;
            # the other tables go on.
            say(f"table {trial.world}: {exc}")
            trials.discard(trial)
            trial.until = None
            trial.ended = f"the simulated table's state is not finite ({exc})"
            try:
                wire.write(trial.outbound, {"error": trial.ended})
            except (OSError, ValueError):
                pass
        trial.answered = time.monotonic()

    def handle(trial, request):
        nonlocal stopped
        op = request.get("op")
        if op == "stopped":
            stopped = True
            return
        if op == "gone" or op == "close":
            if op == "close":
                reply(trial, {"closed": True})
            if trial in trials:
                trials.discard(trial)
                # A table is used once: what the next trial needs is a fresh one, and they are cheap.
            try:
                trial.connection.close()
            except OSError:
                pass
            return
        if trial.ended:
            # Its table is over, and it is no longer among the trials that are stepped. Every later request
            # gets the reason at once: a step left unanswered kept its trial waiting for good (the hold
            # after the program, in two trials that then sat for over half an hour each).
            reply(trial, {"error": trial.ended})
            return
        try:
            if op == "attach":
                if trial.world is not None:
                    raise ValueError("this trial has its table already")
                if not free:
                    raise ValueError(f"all {tables.count} tables are taken")
                trial.world = free.pop()
                tables.set_blocks(trial.world, request["blocks"])
                tables._read()
                trials.add(trial)
                reply(trial, {"ready": True, "sides": tables.sides, "jaws": tables.jaws,
                              "views": list(tables.painter.views), "opening": tables.opening,
                              "rates": sorted(tables.moments[trial.world]), "table": trial.world,
                              **tables.state(trial.world)})
            elif trial.world is None:
                raise ValueError("attach first")
            elif op == "step":
                tables.command(trial.world, request.get("q"), request.get("grip"))
                trial.until = float(request["t"])
            elif op == "frames":
                reply(trial, *tables.frames(trial.world, request["rate"], request.get("count", 1),
                                            bool(request.get("draw", True)), request.get("views")))
            else:
                raise ValueError(f"unknown request {op!r}")
        except (ValueError, KeyError, TypeError) as exc:
            reply(trial, {"error": f"{type(exc).__name__}: {exc}"})

    def due(trial) -> bool:
        return (tables.steps[trial.world] + 1) * tables.dt <= trial.until + 1e-9

    stepped = 0
    while not (stopped and not trials):
        waiting = [trial for trial in trials if trial.until is not None]
        try:
            # With rows to step, take only what has already arrived; with none, sleep until something does.
            trial, request = inbox.get(block=not waiting, timeout=None)
            handle(trial, request)
            continue
        except queue.Empty:
            pass
        for trial in [trial for trial in waiting if not due(trial)]:   # already there (a repeated moment)
            trial.until = None
            reply(trial, tables.state(trial.world))
        moving = [trial for trial in waiting if trial.until is not None]
        if not moving:
            continue
        # The trials answered a moment ago are about to send their next row: one step for all of them
        # is cheaper than a step each.
        deadline = time.monotonic() + GATHER_S
        while any(trial.until is None and time.monotonic() - trial.answered < GATHER_S for trial in trials):
            try:
                handle(*inbox.get(timeout=max(0., deadline - time.monotonic())))
            except queue.Empty:
                break
            if time.monotonic() >= deadline:
                break
        moving = [trial for trial in trials if trial.until is not None and due(trial)]
        if not moving:
            continue
        tables.step([trial.world for trial in moving])
        stepped += 1
        for trial in moving:
            if not due(trial):
                trial.until = None
                reply(trial, tables.state(trial.world))
    say(f"{stepped} steps of the model")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("world", help="world.json, as the rig side writes it (its blocks are only a first layout)")
    parser.add_argument("--worlds", type=int, required=True, help="how many tables to hold")
    parser.add_argument("--socket", required=True, help="the Unix socket trials connect to")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rates", default="30,2", help="camera rates in Hz whose moments are remembered")
    args = parser.parse_args(argv)

    from . import wire

    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        with open(args.world) as handle:
            tables = Tables(json.load(handle), args.worlds, [float(rate) for rate in args.rates.split(",")],
                            device=args.device)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(args.socket):
            os.unlink(args.socket)
        listener.bind(args.socket)
        listener.listen(max(8, args.worlds))
    except Exception as exc:  # the other side reads why the tables never came up
        wire.write(out, {"error": f"{type(exc).__name__}: {exc}"})
        return 1
    wire.write(out, {"ready": True, "worlds": tables.count, "socket": args.socket, "dt": tables.dt,
                     "substeps": tables.world.substeps})

    def stop_when_told():   # the launcher closes our stdin when the set is over
        sys.stdin.buffer.read()
        try:
            listener.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        listener.close()

    threading.Thread(target=stop_when_told, daemon=True).start()
    try:
        serve(tables, listener, say=lambda *words: print(*words, file=sys.stderr, flush=True))
    finally:
        tables.close()
        if os.path.exists(args.socket):
            os.unlink(args.socket)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
