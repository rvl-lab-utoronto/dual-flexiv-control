"""CPU regression tests for the articulated Jeju cameras and policy routing."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_pusht3d as evaluation
import pusht3d as mesh
from build_pusht3d import lifted

from dual_flexiv_control.real2sim.pusht import geometry


def test_forward_matches_simulated_pusher():
    for q in (mesh.controller.HOME, mesh.controller.HOME + np.linspace(-0.05, 0.1, 7)):
        tip = geometry.forward(q[None], 0.25)[0]
        links = mesh.transforms(q, tip[:2], 0.0)
        np.testing.assert_allclose(links[0], np.eye(4)[:3], atol=1e-12)
        end = links[7, :, :3] @ [0.0, 0.0, mesh.TOOL] + links[7, :, 3]
        np.testing.assert_allclose(end, tip, atol=1e-12)
        np.testing.assert_allclose(
            links[8, :, 3] + links[8, :, 2] * (mesh.TOOL - 0.107), tip, atol=1e-12
        )
        shifted = mesh.transforms(q, np.array([0.44, -0.1]), 0.026)
        np.testing.assert_allclose(
            (shifted[7, :, 3] + shifted[7, :, 2] * mesh.TOOL)[:2],
            [0.44, -0.1],
            atol=1e-12,
        )


def test_calibration_preserves_cap():
    xy = mesh.render.world([0.45, 0.13, 0.3])
    for name in ["nominal", "easy", "medium"]:
        P = mesh.projection(None, name)
        adjusted = lifted(P, P[:, 2] + [20, 74, 0.1])
        xyz = np.c_[xy, np.full(len(xy), mesh.HEIGHT)]
        expected = geometry.project(
            np.array(mesh.camera.TOP[mesh.VIEWS[name]]), xy - mesh.camera.ORIGIN
        )
        np.testing.assert_allclose(
            mesh.project(adjusted, xyz)[:, :2], expected, atol=1e-9
        )


def test_occlusion_and_perspective():
    # The arm is between the front and back edges of the textured triangle.
    tri = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 2.0], [0.0, 10.0, 2.0]])
    arm = tri.copy()
    arm[:, 2] = 1.4
    faces = np.int32([[0, 1, 2]])
    tex = np.zeros((11, 11, 3), np.uint8)
    tex[:, :, 0] = np.arange(11)
    for order in [(1, 0), (0, 1)]:
        img = np.zeros((11, 11, 3), np.uint8)
        depth = np.full((11, 11), np.inf)
        for i in order:
            if i:
                mesh.raster(img, depth, tri, faces, np.float32(tri[:, :2]), tex)
            else:
                mesh.raster(
                    img, depth, arm, faces, np.full((3, 3), 71, np.float32), None
                )
        assert img[1, 4, 0] == 3  # 4 / (2 * (0.5 + 0.5/2)) rounded to 3
        assert img[2, 6, 0] == 71
        assert np.isinf(depth[10, 10])


def test_mesh_scene_routes_current_arm_and_delayed_wrist(monkeypatch):
    calls = []

    class Camera:
        def __init__(self, base, name):
            self.name = name

        def draw(self, pose, tip, goal, **kwargs):
            calls.append(kwargs)

    def fake(model, case, seed, limit):
        return SimpleNamespace(
            env=SimpleNamespace(goal=np.zeros(3), q=np.full(7, seed), frame=100),
            case=case,
        )

    monkeypatch.setattr(evaluation.loop, "Trial", fake)
    monkeypatch.setattr(mesh, "MeshCameras", Camera)
    delayed = (np.ones(3), np.ones(2), np.zeros(7))
    with evaluation.mesh_scene():
        camera = evaluation.loop.Cameras(None, "hard")
        a, b = [
            evaluation.loop.Trial(None, {"position": 3}, seed, None) for seed in [5, 9]
        ]
        for trial in (b, a):
            camera.draw(None, None, trial.env.goal, wrist_state=delayed)
    assert evaluation.loop.Trial is fake
    for call, seed in zip(calls, [9, 5], strict=True):
        np.testing.assert_array_equal(call["q"], np.full(7, seed))
        assert call["wrist_state"] is delayed
        assert call["phase"] == evaluation.december.light_phase(seed, 3, 100)
