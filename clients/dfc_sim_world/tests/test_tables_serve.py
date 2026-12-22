"""The shared simulator's serving loop, with a stand-in for the model (needs the simulator's own Python: Warp)."""

import socket
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("warp")

from dfc_sim_world import tables, wire  # noqa: E402


class Model:
    """Two tables that only count their steps; a table named in ``bad`` reports a state that is not finite."""

    count, sides, jaws, opening, dt = 2, ["right"], ["right"], 0.08, 0.004

    def __init__(self):
        self.steps, self.bad = [0, 0], set()
        self.moments = [{30.: None}, {30.: None}]
        self.painter = SimpleNamespace(views=[])

    def set_blocks(self, world, blocks):
        pass

    def _read(self):
        pass

    def command(self, world, q, grip):
        pass

    def state(self, world):
        return {"t": self.steps[world] * self.dt, "x": float("nan") if world in self.bad else 0.}

    def step(self, worlds):
        for world in worlds:
            self.steps[world] += 1


class Trial:
    def __init__(self, path):
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.socket.settimeout(5.)      # an unanswered request fails the test instead of hanging it
        self.socket.connect(path)
        self.to, self.back = self.socket.makefile("wb"), self.socket.makefile("rb")

    def ask(self, **request):
        wire.write(self.to, request)
        return wire.read(self.back)[0]


@pytest.fixture
def served(tmp_path):
    path = str(tmp_path / "tables.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen()
    model = Model()
    threading.Thread(target=tables.serve, args=(model, listener), daemon=True).start()
    yield model, path
    listener.close()


def test_a_table_that_is_over_answers_every_later_request(served):
    model, path = served
    one, other = Trial(path), Trial(path)
    table = one.ask(op="attach", blocks=[])["table"]
    assert other.ask(op="attach", blocks=[])["table"] != table
    assert one.ask(op="step", t=model.dt)["t"] == pytest.approx(model.dt)

    model.bad.add(table)
    assert "not finite" in one.ask(op="step", t=2 * model.dt)["error"]
    # The trial goes on to hold the scene after its program: these were never answered before.
    assert "not finite" in one.ask(op="step", t=3 * model.dt)["error"]
    assert "not finite" in one.ask(op="frames", rate=30.)["error"]
    assert one.ask(op="close") == {"closed": True}

    # The other table is untouched by it.
    assert other.ask(op="step", t=model.dt)["t"] == pytest.approx(model.dt)
    assert other.ask(op="step", t=2 * model.dt)["t"] == pytest.approx(2 * model.dt)
    assert other.ask(op="close") == {"closed": True}
