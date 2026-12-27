"""A simulated block turns on the table as easily as one that lies on its whole face."""

import json
import subprocess

import numpy as np
import pytest

from dual_flexiv_control.real2sim import tower_world
from test_table_backend import PARAMETERS, needs_simulator

# Two blocks at rest: one sent sliding, the other spinning. Runs in the simulator's own interpreter.
SPIN = """
import json, sys
import numpy as np
from dfc_sim_world.world import World
world = World(json.load(open(sys.argv[1])), cameras=False, device="cpu")
for _ in range(100):
    world.step()
rest = world.blocks[:, 2].tolist()
pipeline = world.sim.pipeline
pipeline.sync()
for state in (pipeline.state_0, pipeline.state_1):
    speed = state.joint_qd.numpy()
    speed[world._block_qd[0]], speed[world._block_qd[1] + 5] = .6, 10.
    state.joint_qd.assign(speed)
seen = []
for _ in range(60):
    world.step()
    world.sim.sync()
    body = world.sim.state.body_qd.numpy()[world._bodies]
    seen.append([float(body[0, 0]), float(body[1, 5])])
print("SPIN" + json.dumps({"dt": world.dt, "rest": rest, "seen": seen}))
world.close()
"""


def slowing(t, speed, low, high):
    chosen = (speed > low) & (speed < high)
    return -np.polyfit(t[chosen], speed[chosen], 1)[0]


@needs_simulator
@pytest.mark.parametrize("crown, radius", [(1, 41.6), (0, 74.)])
def test_a_spun_block_stops_as_one_carried_by_its_whole_face(tmp_path, crown, radius):
    length, width, height = PARAMETERS["block_size_m"]
    spec = tower_world.world_spec(PARAMETERS, [[x, 0., height / 2, 1., 0., 0., 0.] for x in (-.15, .15)],
                                  physics={"block_crown": crown})
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    done = subprocess.run([str(tower_world.sim_python()), "-c", SPIN, str(tmp_path / "spec.json")],
                          env=tower_world.sim_env(), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-500:]
    out = json.loads(next(line for line in done.stdout.splitlines() if line.startswith("SPIN"))[4:])
    assert np.allclose(out["rest"], height / 2, atol=5e-5)             # and is no thicker for it
    seen = np.array(out["seen"])
    t = np.arange(len(seen)) * out["dt"]
    # Friction stops a slide with mu g, and a spin with mu g times the distance its weight stands out at.
    out_mm = 1000 * (length ** 2 + width ** 2) / 12 * slowing(t, seen[:, 1], 1.5, 8.) / slowing(t, seen[:, 0], .1, .5)
    assert out_mm == pytest.approx(radius, abs=2.)
