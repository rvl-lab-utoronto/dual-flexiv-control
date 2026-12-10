"""The arms' last measured joint positions survive a session restart."""

import time
from types import SimpleNamespace

import numpy as np

from dual_flexiv_control import last_seen


def test_last_seen_round_trips_per_side_and_ignores_damage(tmp_path):
    runtime = str(tmp_path)
    assert last_seen.read(runtime) == {}
    last_seen.write(runtime, "right", np.arange(7) * 0.1, t=1000.0)
    last_seen.write(runtime, "left", np.ones(7), t=2000.0)
    entries = last_seen.read(runtime)
    assert entries["right"]["t"] == 1000.0 and entries["left"]["q"] == [1.0] * 7
    np.testing.assert_allclose(entries["right"]["q"], np.arange(7) * 0.1)

    cache = last_seen.Cache(runtime)
    assert set(cache.current()) == {"left", "right"}
    (tmp_path / last_seen.FILE).write_text('{"right": {"q": [1, 2], "t": 5}, "left": "nope"')
    assert last_seen.read(runtime) == {} and cache.current() == {}
    (tmp_path / last_seen.FILE).write_text('{"right": {"q": [1, 2], "t": 5}}')
    assert last_seen.read(runtime) == {}                    # too few joints


def test_age_text_names_the_time_and_how_long_ago():
    now = time.mktime((2026, 12, 9, 5, 0, 0, 0, 0, -1))
    assert last_seen.age_text(now - 30, now) == "04:59 (30 s ago)"
    assert last_seen.age_text(now - 3 * 3600 - 360, now) == "01:54 (3 h ago)"
    assert last_seen.age_text(now - 3 * 86400, now) == "Dec 06 05:00 (3 d ago)"


def test_viewer_draws_a_silent_arm_where_it_was_last_seen():
    from dual_flexiv_control.viser.scene import RobotScene

    class Model:
        def __init__(self):
            self.q, self.visible = None, True

        def update(self, q):
            self.q = np.asarray(q)

    scene = RobotScene.__new__(RobotScene)
    scene.layers, scene._stale_text = {}, {}
    scene.real = {"left": Model(), "right": Model()}
    scene.stale_labels = {side: SimpleNamespace(visible=False, text="") for side in scene.real}
    scene.last_seen = {"right": {"q": [0.5] * 7, "t": time.time() - 7200}}
    scene.update_followers({})
    assert scene.real["right"].q.tolist() == [0.5] * 7 and scene.real["left"].q is None
    assert "last seen" in scene.stale_labels["right"].text and "2 h ago" in scene.stale_labels["right"].text
    assert scene.stale_labels["left"].text == "LEFT · NO LIVE q"

    scene.update_followers({"right": np.zeros(7)})          # live data wins
    assert scene.real["right"].q.tolist() == [0.0] * 7 and not scene.stale_labels["right"].visible
