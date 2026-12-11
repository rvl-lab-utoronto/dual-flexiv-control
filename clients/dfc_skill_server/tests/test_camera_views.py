"""A skill's ``cameras`` list is the one place it says what it looks through.

The catalogue refuses a behaviour that reads a view it does not list; the
control service makes the depth a skill lists from the rig config, and the
skill server hands the skill the images and the depth under names derived
from the same list.
"""

from __future__ import annotations

import subprocess
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dfc_skill_server.catalog import Catalog
from dfc_skill_server.library import load_at, state

LOOKS = '''"""Skills that look."""

LAUNCH = {
    "look_undeclared": {"cameras": ["static/left"]},
    "look_declared": {"cameras": ["static/left", "wrist_right/color"]},
    "feel_undeclared": {"cameras": ["static/left", "static/depth"]},
    "feel_old_name": {"cameras": ["wrist_right/depth"]},
    "look_and_feel": {"cameras": ["wrist_right/color", "wrist_right/depth"],
                      "rate_hz": {"wrist_right/depth": 20.0}},
}


def look_undeclared(robot):
    """Look through the wrist without saying so (through a helper in another file)."""
    yield from skills.glance(robot)


def look_declared(robot):
    """Look through the wrist, saying so."""
    yield from skills.glance(robot)


def feel_undeclared(robot):
    """Read the wrist depth without saying so."""
    _depth(robot)
    yield from robot.hold(0.01)


def _depth(robot):
    return robot.stream_age("wrist_right_depth")


def feel_old_name(robot):
    """Read the wrist depth by its old name."""
    if "wrist_depth" in robot.streams:
        robot.stream("wrist_depth", 1.0)
    yield from robot.hold(0.01)


def look_and_feel(robot):
    """Look through the wrist and read its depth."""
    robot.camera("wrist_right_color")
    robot.stream("wrist_right_depth")
    yield from robot.hold(0.01)
'''

HELPERS = '''"""Helpers."""


def glance(robot):
    """One look through the right wrist."""
    image = robot.camera("wrist_right_color")
    yield from robot.hold(0.01)
    return image
'''


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture
def catalog(tmp_path):
    root = tmp_path / "skills-repo"
    (root / "skills").mkdir(parents=True)
    (root / "skills" / "looks.py").write_text(LOOKS)
    (root / "skills" / "helpers.py").write_text(HELPERS)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "looks")
    skills = load_at(root, state(root).commit)
    return Catalog.build(skills)


def test_a_skill_reading_the_wrist_colour_image_without_declaring_it_is_refused(catalog):
    """2026-12-11: jenga_reset read ``wrist_right_color`` without listing it and
    quietly fell back to the static camera on every look."""
    assert "look_undeclared" not in catalog.entries
    (problem,) = [p for p in catalog.problems if "look_undeclared" in p]
    assert "robot.camera('wrist_right_color')" in problem
    assert "'wrist_right/color'" in problem and "glance" in problem  # found in the helper
    # The same code with the view listed is offered.
    assert catalog.entries["look_declared"].camera_names == ["static_left", "wrist_right_color"]
    # Depth too, through a private helper and stream_age.
    assert "feel_undeclared" not in catalog.entries
    assert any("'wrist_right/depth'" in p and "feel_undeclared" in p for p in catalog.problems)
    # A name skills read before views were declared still stands for its view.
    assert catalog.entries["feel_old_name"].stream_names == {
        "wrist_right_depth": "cam/wrist_right/depth", "wrist_depth": "cam/wrist_right/depth"}


def test_views_are_checked_and_old_streams_requests_are_refused(catalog):
    from dfc_skill_server.catalog import Entry, EntryError

    def behaviour(robot):
        yield

    def declare(**spec):
        return Entry.declare("b", "f.py", "", spec, behaviour)

    assert declare().cameras == ["static/left", "static/right"]
    assert declare(cameras=["cam/static/left"]).cameras == ["static/left"]
    for bad in (["static"], "static/left", ["Static/left"]):
        with pytest.raises(EntryError, match="cameras|camera view"):
            declare(cameras=bad)
    with pytest.raises(EntryError, match="not a '<camera>/depth' view"):
        declare(cameras=["static/left"], rate_hz={"static/left": 10.0})
    with pytest.raises(EntryError, match="positive"):
        declare(cameras=["static/depth"], rate_hz={"static/depth": 0})
    with pytest.raises(EntryError, match="'streams' is gone"):
        declare(streams={"static_depth": {"camera": "static"}})
    entry = catalog.entries["look_and_feel"]
    assert entry.needs["cameras"] == ["wrist_right/color", "wrist_right/depth"]
    assert entry.needs["rate_hz"] == {"wrist_right/depth": 20.0}
    assert "streams" not in entry.needs
    assert entry.images == ["cam/wrist_right/color"]


class _WristCamera:
    """Stands in for the right wrist RealSense: colour, the infrared pair and its
    calibration, written into the session's registry until closed."""

    def __init__(self, runtime_dir, run_id, height=48, width=64):
        from dual_flexiv_control.streams import StreamRegistry, StreamSpec, StreamWriter

        registry = StreamRegistry(runtime_dir, run_id)
        self.writers = {}
        for view, shape in (("color", (height, width, 3)), ("ir_left", (height, width)),
                            ("ir_right", (height, width))):
            spec = StreamSpec(name=f"cam/wrist_right/{view}", dim=int(np.prod(shape)),
                              capacity=4, dtype="uint8", rate_hz=30, sample_shape=shape)
            self.writers[view] = (StreamWriter.create(spec, run_id, registry), shape)
        spec = StreamSpec(name="cam/wrist_right/stereo", dim=2, capacity=4, dtype="float64")
        self.stereo = StreamWriter.create(spec, run_id, registry)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        value = 0
        while not self._stop.is_set():
            t_ns = time.monotonic_ns()
            for writer, shape in self.writers.values():
                writer.write(np.full(int(np.prod(shape)), value % 255, np.uint8), t_ns)
            self.stereo.write(np.array([380.0, 0.05]), t_ns)
            value += 1
            self._stop.wait(1 / 30)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        for writer in [w for w, _ in self.writers.values()] + [self.stereo]:
            writer.close()
            writer.unlink()


def _wait(predicate, timeout_s=30.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value is not None and value is not False:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out")


def test_a_declared_wrist_right_depth_starts_the_producer_and_the_skill_gets_image_and_depth(
        catalog, tmp_path):
    from dfc_policy_client import Streams

    from dfc_skill_server.rig import Rig
    from dfc_skill_server.server import _default_policy_streams
    from dual_flexiv_control.policy_streams import build_depth_node, idle_depth_rates
    from dual_flexiv_control.session import SessionDaemon, _apply_skill, compose_config
    from dual_flexiv_control.streams import StreamRegistry

    entry = catalog.entries["look_and_feel"]
    runtime = tmp_path / "runtime"
    small = ["cameras.wrist_right.width=64", "cameras.wrist_right.height=48",
             "cameras.wrist_left.width=64", "cameras.wrist_left.height=48"]
    overrides = ["rig=bimanual", "runtime.sim=true", f"runtime.runtime_dir={runtime}", *small]
    config = compose_config(overrides)
    daemon = SessionDaemon(config, overrides)
    camera = _WristCamera(str(runtime), daemon.run_id)
    # The rig's own depth producers, as the daemon builds them at start (the
    # static one has no calibration file in this runtime, so it has none).
    for name in ("wrist_left", "wrist_right"):
        daemon.depth_nodes[name] = build_depth_node(config, name, daemon.run_id)
    registry = StreamRegistry(str(runtime), daemon.run_id)
    reader = None
    try:
        daemon._set_depth(idle_depth_rates(config))   # idle: every wrist, at 2 Hz
        assert daemon.state.depth_streams == ["cam/wrist_left/depth", "cam/wrist_right/depth"]
        idle_unit = daemon.depth["wrist_right"]
        assert idle_unit.node.live_rate.value == 2.0

        # The run: the skill's checked needs go through the control service.
        run_config = compose_config([*overrides, "policy=skills", "runtime.phase=eval"])
        resolved = {"skill": entry.name, "arguments": {}, "commit": "0" * 40,
                    "needs": entry.needs}
        _apply_skill(run_config, SimpleNamespace(skill=resolved), "default")
        assert run_config.policy.depth == {"wrist_right": 20.0}
        daemon._set_depth(daemon._depth_for_run(run_config, "eval"))
        # The running producer is kept at the skill's rate, not started twice; the
        # left wrist's, which the skill does not read, stops for the run.
        assert list(daemon.depth) == ["wrist_right"]
        assert daemon.depth["wrist_right"] is idle_unit and idle_unit.proc.is_alive()
        assert idle_unit.node.live_rate.value == 20.0
        assert daemon.state.depth_streams == ["cam/wrist_right/depth"]

        # The skill server's side: the colour image in the observation, the depth
        # by the name the skill reads.
        streams = Streams(registry.dir)
        layout = SimpleNamespace(sides=("right",), action_dof=lambda side: 7)
        rig = Rig(layout, cameras=entry.images, skills=str(tmp_path))
        frames = _wait(lambda: _frames(rig, streams))
        assert frames["cam/wrist_right/color"].shape == (48, 64, 3)
        reader = _default_policy_streams(str(runtime), daemon.run_id, entry.stream_names)
        assert set(reader.keys) == {"wrist_right_depth", "wrist_depth"}  # and its old name
        depth = _wait(lambda: _read(reader, "wrist_right_depth"))
        assert depth.shape == (48, 64) and depth.dtype == np.float32
        assert np.all(depth == 1.0)  # the sim stand-in for the stereo model
        assert np.array_equal(_read(reader, "wrist_depth"), depth)
    finally:
        if reader is not None:
            reader.close()
        daemon._set_depth({})
        camera.close()
    assert daemon.depth == {} and daemon.state.depth_streams == []


def _frames(rig, streams):
    from dfc_skill_server.rig import StaleObservation

    try:
        return rig.frames(streams, max_age_s=1.0)
    except (StaleObservation, KeyError, OSError):
        return None


def _read(reader, name):
    from dual_flexiv_control.policy_streams import PolicyStreamError

    try:
        return reader.read(name, max_age_s=2.0)
    except PolicyStreamError:
        return None
