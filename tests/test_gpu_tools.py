"""No model downloads or device access required. Exercise the actual HTTP and array protocol."""

from contextlib import contextmanager
import threading

import numpy as np
import pytest

from dual_flexiv_control.tools import CuRobo, CuTAMP, Molmo, SAM3, ToolError
from dual_flexiv_control.tools.sam_tracking import _masks
from dual_flexiv_control.tools.server import make_server


@contextmanager
def serving(tool, client, backend):
    with make_server(("127.0.0.1", 0), tool, backend) as server:
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        try:
            yield client(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        finally:
            server.shutdown()
            thread.join()


def test_segment_and_track_cleanup():
    calls = []
    rgb = np.zeros((5, 8, 3), np.uint8)

    def backend(arrays, params):
        op = params["op"]
        calls.append(op)
        if op == "close":
            assert params["tracker_id"] == "session"
            return {}
        if op == "update" and arrays["image"].any():
            raise ValueError("lost session")
        masks = np.zeros((3, 5, 8), bool)
        masks[1, 1:3, 2:5] = True
        masks[2, 3, 2] = True
        result = _masks(masks, [.99, .95, .45])
        if op == "init":
            result["tracker_id"] = "session"
        return result

    with serving("sam3", SAM3, backend) as tool:
        out = tool.segment_point(rgb, 3, 2)
        np.testing.assert_array_equal(out.boxes, [[2, 1, 5, 3], [2, 3, 3, 4]])
        assert tool.segment_box(rgb, [0, 0, 8, 5], point=(1, 2)).masks.shape == (2, 5, 8)
        assert tool.track(iter([rgb, rgb]), "block").masks[0, 1, 2]
        assert calls == ["point", "box", "init", "update", "close"]
        with pytest.raises(ToolError, match="lost session"):
            tool.track([rgb, rgb + 1], box=[0, 0, 8, 5])
        assert calls[-1] == "close"
        with pytest.raises(ValueError):
            tool.track([])


def test_molmo_formats_and_ambiguous_answer():
    rgb = np.zeros((50, 100, 3), np.uint8)
    replies = iter(['<points coords="1 1 250 800">cat</points>', '<point x="12" y="100"/>',
                    "Not visible", "yes.", "possibly", '<points coords="1 1 250 2000"/>'])
    with serving("molmo", Molmo, lambda arrays, params: {"text": next(replies)}) as tool:
        assert tool.point_prompt(rgb, "cat") == (25, 40)
        assert tool.point_prompt(rgb, "cat") == (12, 49)
        assert tool.point_prompt(rgb, "cat") is None
        assert tool.query_yes_no("visible?", rgb)
        with pytest.raises(ToolError):
            tool.query_yes_no("visible?", rgb)
        with pytest.raises(ToolError):
            tool.point_prompt(rgb, "cat")


def test_planner_protocol_and_box_conventions():
    q = np.arange(7) / 10
    box = {"size": [.1, .2, .3], "pose": np.eye(4)}
    attachment = {"spheres": [[0, 0, .3, .05]]}

    def backend(arrays, params):
        assert params["side"] == "right"
        np.testing.assert_allclose(arrays["obstacles"][0], [0, 0, 0, 1, 0, 0, 0, .1, .2, .3])
        if params["tool"] == "cutamp":
            np.testing.assert_array_equal(arrays["goals"], [[0, 0]])
            return {"satisfying": 0}
        if params["op"] == "check_held":
            np.testing.assert_array_equal(arrays["spheres"], attachment["spheres"])
            return {"valid": [False]}
        if params["op"] == "ik":
            return {"q": [q], "feasible": [True]}
        assert params["op"] == "linear" and params["axis"] == [0, 1, 0]
        return {"q": [q, q]}

    with serving("curobo", CuRobo, backend) as tool:
        np.testing.assert_array_equal(tool.solve_ik("right", q, np.eye(4), obstacles=[box]), q)
        assert not tool.validate_joint_trajectory_grasped("right", [q], attachment, obstacles=[box])[0]
        assert tool.plan_directed_linear("right", q, np.eye(4), [0, 1, 0], obstacles=[box])["q"].shape == (2, 7)
        with pytest.raises(ToolError):
            tool.plan_to_pose("right", q, np.zeros((4, 4)), obstacles=[])
    with serving("cutamp", CuTAMP, backend) as tool:
        assert tool.plan("right", q, [box], [box], {0: 0}, obstacles=[box])["satisfying"] == 0
