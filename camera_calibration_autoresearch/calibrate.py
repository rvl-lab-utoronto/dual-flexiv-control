#!/usr/bin/env python3
"""Offline, depth-backed camera hand-eye calibration experiments.

The experiment deliberately lives outside the runtime camera stack.  It reads the
immutable LeRobot episodes, estimates the three requested rigid transforms, writes
one JSON result per run, and atomically refreshes a small report served by the
machine's existing tailnet-only HTTP service.

Conventions
-----------
``T_A_B`` maps coordinates expressed in frame B into frame A.  The fitted values
are ``T_world_static``, ``T_eef_left_camera``, and
``T_eef_right_camera``.  The world frame and its angled arm mounts are exactly the
ones in ``dual_flexiv_control.visualization.geometry.MOUNTS``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import html
import json
import math
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from dual_flexiv_control.visualization.geometry import MOUNTS


PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "datasets/dfc/replug"
OUTPUT = PROJECT / "outputs/camera_calibration_autoresearch"
PUBLISHED = Path("/home/flexiv/dfc-demonstration-renders/camera-calibration")
CUTOFF = datetime(2026, 8, 20, tzinfo=timezone.utc)
TAILNET_URL = "http://curacao:8766/camera-calibration/"


@dataclasses.dataclass(frozen=True)
class Camera:
    name: str
    feature: str
    width: int
    height: int
    K: np.ndarray
    distortion: np.ndarray
    serial: str


# Factory profiles read from the physical devices on 2026-08-31.  The two D405
# streams are depth-aligned to these color profiles by the recorder.  ZED values
# are the LEFT_CAM_HD section of /usr/local/zed/settings/SN39327923.conf.
CAMERAS = {
    "wrist_left": Camera(
        "wrist_left", "wrist_left", 640, 480,
        np.array([[392.7059631347656, 0.0, 313.7166442871094],
                  [0.0, 392.2643127441406, 251.767822265625],
                  [0.0, 0.0, 1.0]]),
        np.array([-0.05315551161766052, 0.056284669786691666,
                  0.0002129205531673506, 0.0006694188341498375,
                  -0.017708629369735718]),
        "260322274508",
    ),
    "wrist_right": Camera(
        "wrist_right", "wrist_right", 640, 480,
        np.array([[393.8902893066406, 0.0, 320.1050720214844],
                  [0.0, 393.27813720703125, 235.77566528320312],
                  [0.0, 0.0, 1.0]]),
        np.array([-0.052862245589494705, 0.05516814440488815,
                  -0.0001949875004356727, 0.0007657359819859266,
                  -0.018426327034831047]),
        "260322275173",
    ),
    "static": Camera(
        "static", "static_left", 1280, 720,
        np.array([[955.35, 0.0, 670.065],
                  [0.0, 955.805, 329.163],
                  [0.0, 0.0, 1.0]]),
        np.array([-0.0725752, -0.0015808, 0.000323678,
                  0.000291342, -0.0799869]),
        "39327923",
    ),
}


@dataclasses.dataclass(frozen=True)
class Config:
    name: str
    description: str
    temporal_samples: int = 6
    cross_samples: int = 7
    temporal_gap_fraction: float = 0.08
    sift_features: int = 2600
    sift_contrast: float = 0.012
    ratio: float = 0.78
    temporal_ransac_px: float = 2.0
    temporal_3d_ransac_m: float | None = None
    wrist_mask_bottom_fraction: float = 0.0
    cross_ransac_px: float = 5.0
    undistort: bool = False
    pose_shift_frames: int = 0
    robust_loss: str = "soft_l1"
    robust_scale_m: float = 0.025
    ransac_3d_m: float = 0.045
    max_matches_per_pair: int = 100
    seed_count: int = 12
    cross_validate: bool = False
    static_pixel_refine: bool = False
    static_prior_run: int | None = None
    static_solver: str = "kabsch"
    static_sides: tuple[str, ...] = ("left", "right")
    static_pnp_px: float = 5.0
    cross_feature_backend: str = "sift_ratio"
    cross_geometry_model: str = "homography"
    learned_resize: int = 768
    learned_score: float = 0.05
    pose_cluster_rank: int = 0
    joint_cross_refine: bool = False
    global_cross_wrist_refine: bool = False
    cross_wrist_blend: float = 1.0
    left_cross_wrist_blend: float | None = None
    right_cross_wrist_blend: float | None = None
    local_static_refine: bool = False


CONFIGS = {
    "baseline": Config(
        name="baseline",
        description=("Loose SIFT baseline, pinhole rays, recorded-row poses, and "
                     "Huber-like 3D hand-eye fitting."),
        ratio=0.84, temporal_ransac_px=3.0, cross_ransac_px=7.0,
        robust_scale_m=0.04, seed_count=8,
    ),
    "strict": Config(
        name="strict",
        description=("Tighter descriptor/geometric gates and a lower robust scale "
                     "to reject people, robot self-features, and repeated sockets."),
        ratio=0.75, temporal_ransac_px=1.5, cross_ransac_px=4.0,
        robust_scale_m=0.02, ransac_3d_m=0.035, seed_count=14,
    ),
    "distortion": Config(
        name="distortion",
        description=("Rigid RGB-D consensus plus factory lens distortion in ray "
                     "deprojection and reprojection."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        cross_ransac_px=4.0, robust_scale_m=0.015,
        ransac_3d_m=0.035, seed_count=16,
        undistort=True,
    ),
    "rigid_rgbd": Config(
        name="rigid_rgbd",
        description=("Strict 2D gates followed by per-pair 3D rigid-scene RANSAC "
                     "before fitting either wrist hand-eye transform."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        cross_ransac_px=4.0, robust_scale_m=0.015,
        ransac_3d_m=0.035, seed_count=16,
    ),
    "masked_rgbd": Config(
        name="masked_rgbd",
        description=("Rigid RGB-D consensus with the lower 34% of each wrist "
                     "image masked to remove camera-fixed gripper features."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=4.0,
        robust_scale_m=0.015, ransac_3d_m=0.035, seed_count=18,
    ),
    "static_tight": Config(
        name="static_tight",
        description=("Masked wrist solution with cross-camera 3D consensus "
                     "tightened below the spacing of adjacent outlet features."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
    ),
    "static_pnp": Config(
        name="static_pnp",
        description=("Tight cross-camera consensus followed by robust static "
                     "pixel-space pose refinement on accepted world landmarks."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
        static_pixel_refine=True,
    ),
    "lag_minus1": Config(
        name="lag_minus1",
        description=("Best rectified/masked model with EEF telemetry shifted one "
                     "15 Hz row earlier to test camera/robot latency."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
        static_pixel_refine=True, pose_shift_frames=-1,
    ),
    "lag_plus1": Config(
        name="lag_plus1",
        description=("Best rectified/masked model with EEF telemetry shifted one "
                     "15 Hz row later to test camera/robot latency."),
        ratio=0.75, temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
        static_pixel_refine=True, pose_shift_frames=1,
    ),
    "final_cv": Config(
        name="final_cv",
        description=("Best physical model with grouped episode holdouts; every "
                     "episode is evaluated out of sample once, then all are refit."),
        temporal_samples=8, cross_samples=9, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
        static_pixel_refine=True, cross_validate=True,
    ),
    "dense_verified": Config(
        name="dense_verified",
        description=("Dense final fit constrained to the run-8 static-pose basin "
                     "that passes the measured-TCP visibility sanity check."),
        temporal_samples=8, cross_samples=9, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=3.0,
        robust_scale_m=0.015, ransac_3d_m=0.015, seed_count=18,
        static_pixel_refine=True, static_prior_run=8,
    ),
    "world_pnp_both": Config(
        name="world_pnp_both",
        description=("Global visual PnP-RANSAC from pooled wrist RGB-D landmarks "
                     "to static-image pixels, using both wrists and every episode."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=4.0,
        robust_scale_m=0.015, ransac_3d_m=0.035, seed_count=18,
        static_solver="world_pnp", static_pnp_px=5.0,
    ),
    "world_pnp_left": Config(
        name="world_pnp_left",
        description=("Global visual PnP-RANSAC seeded only by left-wrist RGB-D "
                     "landmarks; the right wrist remains an independent check."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=4.0,
        robust_scale_m=0.015, ransac_3d_m=0.035, seed_count=18,
        static_solver="world_pnp", static_sides=("left",), static_pnp_px=5.0,
    ),
    "world_pnp_right": Config(
        name="world_pnp_right",
        description=("Global visual PnP-RANSAC seeded only by right-wrist RGB-D "
                     "landmarks; the left wrist remains an independent check."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=4.0,
        robust_scale_m=0.015, ransac_3d_m=0.035, seed_count=18,
        static_solver="world_pnp", static_sides=("right",), static_pnp_px=5.0,
    ),
    "lightglue_rgbd": Config(
        name="lightglue_rgbd",
        description=("SIFT keypoints with learned LightGlue cross-view matching; "
                     "metric RGB-D RANSAC replaces the planar homography gate."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_fundamental": Config(
        name="lightglue_fundamental",
        description=("SIFT-LightGlue matches followed by fundamental-matrix "
                     "MAGSAC before metric RGB-D static-pose estimation."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, cross_ransac_px=2.0,
        robust_scale_m=0.015, ransac_3d_m=0.030, seed_count=18,
        cross_feature_backend="sift_lightglue", cross_geometry_model="fundamental",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_rgbd_pnp": Config(
        name="lightglue_rgbd_pnp",
        description=("Dense SIFT-LightGlue RGB-D consensus followed by robust "
                     "pixel-space refinement inside the learned metric basin."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18, static_pixel_refine=True,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_pose_cluster": Config(
        name="lightglue_pose_cluster",
        description=("Estimate an independent metric static←wrist transform "
                     "per frame, cluster the implied world←static poses across "
                     "all episodes, then refit only the consistent pose cluster."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster",
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_pose_cluster_2": Config(
        name="lightglue_pose_cluster_2",
        description=("Second-largest disjoint framewise RGB-D pose cluster; an "
                     "explicit test of repeated-pattern mode selection."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_pose_cluster_3": Config(
        name="lightglue_pose_cluster_3",
        description=("Third-largest disjoint framewise RGB-D pose cluster; an "
                     "explicit test of repeated-pattern mode selection."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=2,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_joint_handeye": Config(
        name="lightglue_joint_handeye",
        description=("Seed from the dense-validated left/static pose cluster, "
                     "re-estimate both rigid wrist offsets from framewise RGB-D "
                     "poses plus temporal hand-eye constraints, then refit one "
                     "shared static pose."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        joint_cross_refine=True,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_cross_ransac_handeye": Config(
        name="lightglue_cross_ransac_handeye",
        description=("Freeze the dense-validated left/static gauge and estimate "
                     "each EEF←wrist offset by global learned RGB-D RANSAC under "
                     "physical translation and rotation bounds."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_cross_blend50": Config(
        name="lightglue_cross_blend50",
        description=("Midpoint on SE(3) between temporal hand-eye and global "
                     "learned RGB-D wrist offsets, with the validated static gauge."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True, cross_wrist_blend=0.50,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_cross_blend25": Config(
        name="lightglue_cross_blend25",
        description=("Quarter-step on SE(3) from temporal hand-eye toward global "
                     "learned RGB-D wrist offsets, with the validated static gauge."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True, cross_wrist_blend=0.25,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_balanced_refine": Config(
        name="lightglue_balanced_refine",
        description=("The best 50% temporal/cross wrist blend followed by a "
                     "bounded local static-pose refinement using learned RGB-D "
                     "landmarks from both wrists."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True, cross_wrist_blend=0.50,
        local_static_refine=True,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_asymmetric_blend": Config(
        name="lightglue_asymmetric_blend",
        description=("Per-side dense-validated blend: retain the temporal left "
                     "wrist offset and move the right wrist halfway toward its "
                     "global learned RGB-D estimate."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True,
        left_cross_wrist_blend=0.0, right_cross_wrist_blend=0.50,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_asymmetric_blend55": Config(
        name="lightglue_asymmetric_blend55",
        description=("Narrow refinement of the dense-validated asymmetric model: "
                     "retain temporal left offset and use 55% cross correction "
                     "for the right wrist."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=1,
        global_cross_wrist_refine=True,
        left_cross_wrist_blend=0.0, right_cross_wrist_blend=0.55,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.05,
    ),
    "lightglue_confident_cluster": Config(
        name="lightglue_confident_cluster",
        description=("Raise the SIFT-LightGlue confidence floor from 0.05 to "
                     "0.15 before framewise RGB-D pose clustering to suppress "
                     "ambiguous repeated outlet matches."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=0,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.15,
    ),
    "lightglue_confident_left_cluster": Config(
        name="lightglue_confident_left_cluster",
        description=("Use the left-arm-supported fourth pose mode from the 0.15 "
                     "SIFT-LightGlue confidence sweep instead of the dominant "
                     "right-only repeated-feature mode."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=3,
        cross_feature_backend="sift_lightglue", cross_geometry_model="none",
        learned_resize=768, learned_score=0.15,
    ),
    "superpoint_lightglue_cluster": Config(
        name="superpoint_lightglue_cluster",
        description=("Replace hand-crafted SIFT detections with learned SuperPoint "
                     "features and LightGlue matching before metric RGB-D pose "
                     "clustering across every depth-backed episode."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=0,
        cross_feature_backend="superpoint_lightglue", cross_geometry_model="none",
        learned_resize=640, learned_score=0.05,
    ),
    "aliked_lightglue_cluster": Config(
        name="aliked_lightglue_cluster",
        description=("Use learned ALIKED local features with LightGlue matching "
                     "before metric RGB-D pose clustering across every "
                     "depth-backed episode."),
        temporal_samples=8, cross_samples=10, ratio=0.75,
        temporal_ransac_px=1.5, temporal_3d_ransac_m=0.025,
        wrist_mask_bottom_fraction=0.34, robust_scale_m=0.015,
        ransac_3d_m=0.030, seed_count=18,
        static_solver="relative_pose_cluster", pose_cluster_rank=0,
        cross_feature_backend="aliked_lightglue", cross_geometry_model="none",
        learned_resize=640, learned_score=0.05,
    ),
}


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(value)
    os.replace(tmp, path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def episode_inventory() -> list[int]:
    metadata = json.loads((DATASET / "meta/dfc.json").read_text())
    episodes = []
    for key, value in metadata["episodes"].items():
        index = int(key)
        recorded = datetime.fromisoformat(value["recorded_at"])
        sidecar = DATASET / value["live_visualization"]["path"] / "manifest.json"
        sidecar_dir = sidecar.parent
        data = DATASET / "data/chunk-000" / f"file-{index:03d}.parquet"
        videos = [
            DATASET / "videos" / f"observation.images.{camera.feature}"
            / "chunk-000" / f"file-{index:03d}.mp4"
            for camera in CAMERAS.values()
        ]
        depths = [
            sidecar_dir / f"cam_{name}_depth.uint16_mm.ffv1.mkv"
            for name in CAMERAS
        ]
        if (
            recorded > CUTOFF and sidecar.exists() and data.exists()
            and all(p.exists() for p in videos) and all(p.exists() for p in depths)
        ):
            episodes.append(index)
    return sorted(episodes)


def transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def params_to_transform(params: np.ndarray) -> np.ndarray:
    return transform(Rotation.from_rotvec(params[:3]).as_matrix(), params[3:6])


def transform_to_params(value: np.ndarray) -> np.ndarray:
    return np.r_[Rotation.from_matrix(value[:3, :3]).as_rotvec(), value[:3, 3]]


def apply(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def inverse(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    return transform(R.T, -R.T @ T[:3, 3])


def interpolate_transform(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    delta = Rotation.from_matrix(first[:3, :3].T @ second[:3, :3]).as_rotvec()
    rotation = first[:3, :3] @ Rotation.from_rotvec(delta * fraction).as_matrix()
    translation = first[:3, 3] * (1.0 - fraction) + second[:3, 3] * fraction
    return transform(rotation, translation)


def pose_world_eef(side: str, pose: np.ndarray) -> np.ndarray:
    """RDK [x,y,z,qw,qx,qy,qz] pose to the viewer's angled world."""
    mount_R = np.asarray(MOUNTS[side]["rot"], dtype=float)
    mount_t = np.asarray(MOUNTS[side]["translation"], dtype=float)
    local_R = Rotation.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()
    return transform(mount_R @ local_R, mount_R @ pose[:3] + mount_t)


def decode_selected(path: Path, indices: set[int], fmt: str) -> dict[int, np.ndarray]:
    wanted = set(indices)
    output: dict[int, np.ndarray] = {}
    with av.open(str(path)) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                output[index] = frame.to_ndarray(format=fmt)
                if len(output) == len(wanted):
                    break
    return output


def frame_indices(length: int, count: int, *, margin: float = 0.08) -> list[int]:
    if length < 3:
        return []
    lo, hi = max(0, int(length * margin)), min(length - 1, int(length * (1 - margin)))
    return sorted(set(int(round(x)) for x in np.linspace(lo, hi, count)))


def keypoints(
    image: np.ndarray, cfg: Config, *, mask_bottom_fraction: float = 0.0,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    detector = cv2.SIFT_create(
        nfeatures=cfg.sift_features,
        contrastThreshold=cfg.sift_contrast,
        edgeThreshold=12,
    )
    mask = None
    if mask_bottom_fraction > 0:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        height = int(round(gray.shape[0] * (1.0 - mask_bottom_fraction)))
        mask[:max(1, height)] = 255
    return detector.detectAndCompute(gray, mask)


def depth_at(depth: np.ndarray, uv: np.ndarray) -> float:
    x, y = int(round(float(uv[0]))), int(round(float(uv[1])))
    if not (0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
        return math.nan
    patch = depth[max(0, y - 2): y + 3, max(0, x - 2): x + 3]
    valid = patch[(patch >= 100) & (patch <= 5000)]
    return float(np.median(valid)) / 1000.0 if valid.size >= 3 else math.nan


def rays(camera: Camera, uv: np.ndarray, undistort: bool) -> np.ndarray:
    points = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    if undistort:
        normalized = cv2.undistortPoints(points, camera.K, camera.distortion).reshape(-1, 2)
    else:
        normalized = np.empty((len(points), 2), dtype=np.float64)
        normalized[:, 0] = (points[:, 0, 0] - camera.K[0, 2]) / camera.K[0, 0]
        normalized[:, 1] = (points[:, 0, 1] - camera.K[1, 2]) / camera.K[1, 1]
    return np.c_[normalized, np.ones(len(normalized))]


def deproject(camera: Camera, uv: np.ndarray, depth_m: np.ndarray, undistort: bool) -> np.ndarray:
    return rays(camera, uv, undistort) * np.asarray(depth_m)[:, None]


def rigid_ransac_mask(
    first: np.ndarray, second: np.ndarray, threshold_m: float,
    *, seed: int, iterations: int = 500,
) -> np.ndarray:
    """Select correspondences explained by one camera motion in metric 3D."""
    if len(first) < 6:
        return np.zeros(len(first), dtype=bool)
    rng = np.random.default_rng(seed)
    best = np.zeros(len(first), dtype=bool)
    best_median = math.inf
    for _ in range(iterations):
        chosen = rng.choice(len(first), 3, replace=False)
        if np.linalg.matrix_rank(first[chosen] - first[chosen].mean(0)) < 2:
            continue
        trial = kabsch(first[chosen], second[chosen])
        error = np.linalg.norm(apply(trial, first) - second, axis=1)
        inliers = error < threshold_m
        median = float(np.median(error[inliers])) if inliers.any() else math.inf
        if inliers.sum() > best.sum() or (inliers.sum() == best.sum() and median < best_median):
            best, best_median = inliers, median
    if best.sum() >= 6:
        refined = kabsch(first[best], second[best])
        best = np.linalg.norm(apply(refined, first) - second, axis=1) < threshold_m
    return best


def project(camera: Camera, points: np.ndarray, distorted: bool) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if distorted:
        uv, _ = cv2.projectPoints(
            points, np.zeros(3), np.zeros(3), camera.K, camera.distortion,
        )
        return uv.reshape(-1, 2)
    z = points[:, 2]
    return np.c_[
        camera.K[0, 0] * points[:, 0] / z + camera.K[0, 2],
        camera.K[1, 1] * points[:, 1] / z + camera.K[1, 2],
    ]


_LEARNED_MODELS: dict[str, tuple[Any, Any]] = {}


def learned_feature_candidates(
    first: np.ndarray, second: np.ndarray, cfg: Config,
    first_mask_bottom: float, second_mask_bottom: float,
    backend: str,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Match cross-camera images with official LightGlue feature weights."""
    import torch
    from lightglue import ALIKED, LightGlue, SIFT, SuperPoint
    from lightglue.utils import match_pair, numpy_image_to_torch

    if backend not in {"sift_lightglue", "superpoint_lightglue", "aliked_lightglue"}:
        raise ValueError(f"unknown learned feature backend {backend!r}")

    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(first).data)
    digest.update(np.ascontiguousarray(second).data)
    digest.update(
        f"{backend}-r{cfg.learned_resize}-s{cfg.learned_score}-m{first_mask_bottom:.3f},{second_mask_bottom:.3f}".encode()
    )
    cache = OUTPUT / "learned_match_cache" / f"{digest.hexdigest()}.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["first_uv"], stored["second_uv"], int(stored["n_first"]), int(stored["n_second"])

    key = backend
    if key not in _LEARNED_MODELS:
        torch.set_num_threads(min(24, os.cpu_count() or 1))
        if backend == "sift_lightglue":
            extractor = SIFT(max_num_keypoints=4096, detection_threshold=0.004).eval()
            matcher = LightGlue(features="sift").eval()
        elif backend == "superpoint_lightglue":
            extractor = SuperPoint(max_num_keypoints=2048, detection_threshold=0.0005).eval()
            matcher = LightGlue(features="superpoint").eval()
        else:
            extractor = ALIKED(max_num_keypoints=2048, detection_threshold=0.1).eval()
            matcher = LightGlue(features="aliked").eval()
        _LEARNED_MODELS[key] = (extractor, matcher)
    extractor, matcher = _LEARNED_MODELS[key]

    def prepared(image: np.ndarray, fraction: float) -> np.ndarray:
        rgb = np.ascontiguousarray(image[:, :, ::-1])
        if fraction > 0:
            rgb = rgb.copy()
            cutoff = max(1, int(round(rgb.shape[0] * (1.0 - fraction))))
            # A constant fill suppresses camera-fixed gripper descriptors.
            rgb[cutoff:] = np.median(rgb[:cutoff], axis=(0, 1)).astype(np.uint8)
        return rgb

    features0, features1, matches = match_pair(
        extractor, matcher,
        numpy_image_to_torch(prepared(first, first_mask_bottom)),
        numpy_image_to_torch(prepared(second, second_mask_bottom)),
        device="cpu", resize=cfg.learned_resize,
    )
    pairs = matches["matches"].cpu().numpy()
    scores = matches["scores"].cpu().numpy()
    keep = scores >= cfg.learned_score
    pairs = pairs[keep]
    output = (
        features0["keypoints"][pairs[:, 0]].cpu().numpy().astype(np.float64),
        features1["keypoints"][pairs[:, 1]].cpu().numpy().astype(np.float64),
        len(features0["keypoints"]), len(features1["keypoints"]),
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream, first_uv=output[0], second_uv=output[1],
            n_first=np.asarray(output[2]), n_second=np.asarray(output[3]),
        )
    os.replace(tmp, cache)
    return output


def feature_matches(
    first: np.ndarray,
    second: np.ndarray,
    cfg: Config,
    *,
    cross_camera: bool,
    first_mask_bottom: float = 0.0,
    second_mask_bottom: float = 0.0,
    backend: str = "sift_ratio",
    geometry_model: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    if backend in {"sift_lightglue", "superpoint_lightglue", "aliked_lightglue"}:
        first_uv, second_uv, n_first, n_second = learned_feature_candidates(
            first, second, cfg, first_mask_bottom, second_mask_bottom, backend,
        )
        stats = {"features_first": n_first, "features_second": n_second,
                 "ratio": len(first_uv), "geometry": 0}
    elif backend == "sift_ratio":
        kp1, desc1 = keypoints(first, cfg, mask_bottom_fraction=first_mask_bottom)
        kp2, desc2 = keypoints(second, cfg, mask_bottom_fraction=second_mask_bottom)
        stats = {"features_first": len(kp1), "features_second": len(kp2), "ratio": 0, "geometry": 0}
        if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
            return np.empty((0, 2)), np.empty((0, 2)), stats
        candidates = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
        good = [m for m, n in candidates if m.distance < cfg.ratio * n.distance]
        stats["ratio"] = len(good)
        first_uv = np.float32([kp1[m.queryIdx].pt for m in good])
        second_uv = np.float32([kp2[m.trainIdx].pt for m in good])
    else:
        raise ValueError(f"unknown feature backend {backend!r}")
    if len(first_uv) < 8:
        return np.empty((0, 2)), np.empty((0, 2)), stats
    model = geometry_model or ("homography" if cross_camera else "fundamental")
    if model == "none":
        keep = np.ones(len(first_uv), dtype=bool)
    elif model == "homography":
        _, mask = cv2.findHomography(
            first_uv, second_uv, cv2.USAC_MAGSAC,
            ransacReprojThreshold=cfg.cross_ransac_px,
            confidence=0.999,
        )
        keep = mask.reshape(-1).astype(bool) if mask is not None else np.zeros(len(first_uv), bool)
    elif model == "fundamental":
        _, mask = cv2.findFundamentalMat(
            first_uv, second_uv, cv2.USAC_MAGSAC,
            cfg.cross_ransac_px if cross_camera else cfg.temporal_ransac_px, 0.999,
        )
        keep = mask.reshape(-1).astype(bool) if mask is not None else np.zeros(len(first_uv), bool)
    else:
        raise ValueError(f"unknown geometry model {model!r}")
    first_uv, second_uv = first_uv[keep], second_uv[keep]
    if len(first_uv) > cfg.max_matches_per_pair:
        # Deterministic spatial thinning prevents one highly textured frame from
        # dominating a whole episode or side.
        order = np.argsort(first_uv[:, 0] + first_uv[:, 1] * first.shape[1])
        select = np.linspace(0, len(order) - 1, cfg.max_matches_per_pair).astype(int)
        first_uv, second_uv = first_uv[order[select]], second_uv[order[select]]
    stats["geometry"] = len(first_uv)
    return first_uv.astype(np.float64), second_uv.astype(np.float64), stats


def load_episode(index: int, cfg: Config) -> dict[str, Any]:
    table = pq.read_table(
        DATASET / "data/chunk-000" / f"file-{index:03d}.parquet",
        columns=["viz.left.eef", "viz.right.eef"],
    )
    length = table.num_rows
    poses = {
        side: np.asarray(table[f"viz.{side}.eef"].to_pylist(), dtype=np.float64)
        for side in ("left", "right")
    }
    temporal: dict[str, list[tuple[int, int]]] = {}
    selected: dict[str, set[int]] = {name: set() for name in CAMERAS}
    gap = max(3, int(round(length * cfg.temporal_gap_fraction)))
    for side in ("left", "right"):
        starts = frame_indices(max(2, length - gap), cfg.temporal_samples)
        pairs = [(i, min(length - 1, i + gap)) for i in starts if i + gap < length]
        temporal[side] = pairs
        selected[f"wrist_{side}"].update(x for pair in pairs for x in pair)
    cross = frame_indices(length, cfg.cross_samples)
    selected["static"].update(cross)
    for side in ("left", "right"):
        selected[f"wrist_{side}"].update(cross)

    colors, depths = {}, {}
    sidecar = DATASET / "live_visualization" / f"episode-{index:06d}"
    for name, camera in CAMERAS.items():
        colors[name] = decode_selected(
            DATASET / "videos" / f"observation.images.{camera.feature}"
            / "chunk-000" / f"file-{index:03d}.mp4",
            selected[name], "bgr24",
        )
        depths[name] = decode_selected(
            sidecar / f"cam_{name}_depth.uint16_mm.ffv1.mkv",
            selected[name], "gray16le",
        )
    return {
        "index": index, "length": length, "poses": poses,
        "temporal": temporal, "cross": cross,
        "colors": colors, "depths": depths,
    }


def eef_at(episode: dict[str, Any], side: str, index: int, shift: int) -> np.ndarray:
    i = int(np.clip(index + shift, 0, episode["length"] - 1))
    return pose_world_eef(side, episode["poses"][side][i])


def build_observations(episodes: list[int], cfg: Config) -> tuple[dict[str, list[dict]], list[dict], dict]:
    temporal = {"left": [], "right": []}
    cross: list[dict] = []
    counters: dict[str, int] = defaultdict(int)
    for ordinal, episode_index in enumerate(episodes, 1):
        print(f"[{ordinal}/{len(episodes)}] matching episode {episode_index:03d}", flush=True)
        episode = load_episode(episode_index, cfg)
        for side in ("left", "right"):
            name, camera = f"wrist_{side}", CAMERAS[f"wrist_{side}"]
            for i, j in episode["temporal"][side]:
                if not all(x in episode[k][name] for k in ("colors", "depths") for x in (i, j)):
                    continue
                uv1, uv2, stats = feature_matches(
                    episode["colors"][name][i], episode["colors"][name][j], cfg,
                    cross_camera=False,
                    first_mask_bottom=cfg.wrist_mask_bottom_fraction,
                    second_mask_bottom=cfg.wrist_mask_bottom_fraction,
                )
                counters[f"{side}_temporal_pairs"] += 1
                counters[f"{side}_temporal_ratio"] += stats["ratio"]
                counters[f"{side}_temporal_geometry"] += stats["geometry"]
                d1 = np.array([depth_at(episode["depths"][name][i], p) for p in uv1])
                d2 = np.array([depth_at(episode["depths"][name][j], p) for p in uv2])
                keep = np.isfinite(d1) & np.isfinite(d2)
                if not keep.any():
                    continue
                p1 = deproject(camera, uv1[keep], d1[keep], cfg.undistort)
                p2 = deproject(camera, uv2[keep], d2[keep], cfg.undistort)
                if cfg.temporal_3d_ransac_m is not None:
                    consensus = rigid_ransac_mask(
                        p1, p2, cfg.temporal_3d_ransac_m,
                        seed=episode_index * 10007 + i * 101 + (0 if side == "left" else 1),
                    )
                    counters[f"{side}_temporal_rigid"] += int(consensus.sum())
                    if not consensus.any():
                        continue
                    accepted = np.flatnonzero(keep)[consensus]
                    keep = np.zeros_like(keep)
                    keep[accepted] = True
                    p1, p2 = p1[consensus], p2[consensus]
                temporal[side].append({
                    "episode": episode_index, "i": i, "j": j,
                    "E1": eef_at(episode, side, i, cfg.pose_shift_frames),
                    "E2": eef_at(episode, side, j, cfg.pose_shift_frames),
                    "uv1": uv1[keep], "uv2": uv2[keep],
                    "p1": p1, "p2": p2,
                })
                counters[f"{side}_temporal_depth"] += int(keep.sum())

        static_cam = CAMERAS["static"]
        for side in ("left", "right"):
            name, wrist_cam = f"wrist_{side}", CAMERAS[f"wrist_{side}"]
            for i in episode["cross"]:
                if not all(i in episode[k][n] for k in ("colors", "depths") for n in ("static", name)):
                    continue
                # Match static -> wrist so the homography threshold is expressed
                # in the smaller wrist image's pixels.
                suv, wuv, stats = feature_matches(
                    episode["colors"]["static"][i], episode["colors"][name][i], cfg,
                    cross_camera=True,
                    second_mask_bottom=cfg.wrist_mask_bottom_fraction,
                    backend=cfg.cross_feature_backend,
                    geometry_model=cfg.cross_geometry_model,
                )
                counters[f"{side}_cross_pairs"] += 1
                counters[f"{side}_cross_ratio"] += stats["ratio"]
                counters[f"{side}_cross_geometry"] += stats["geometry"]
                sd = np.array([depth_at(episode["depths"]["static"][i], p) for p in suv])
                wd = np.array([depth_at(episode["depths"][name][i], p) for p in wuv])
                keep = np.isfinite(sd) & np.isfinite(wd)
                if not keep.any():
                    continue
                cross.append({
                    "episode": episode_index, "frame": i, "side": side,
                    "E": eef_at(episode, side, i, cfg.pose_shift_frames),
                    "static_uv": suv[keep], "wrist_uv": wuv[keep],
                    "static_p": deproject(static_cam, suv[keep], sd[keep], cfg.undistort),
                    "wrist_p": deproject(wrist_cam, wuv[keep], wd[keep], cfg.undistort),
                })
                counters[f"{side}_cross_depth"] += int(keep.sum())
    return temporal, cross, dict(counters)


def stack_temporal(records: list[dict], excluded: set[int] | None = None) -> dict[str, np.ndarray]:
    rows = [r for r in records if not excluded or r["episode"] not in excluded]
    if not rows:
        raise RuntimeError("no temporal correspondences remain")
    counts = [len(r["p1"]) for r in rows]
    return {
        "p1": np.concatenate([r["p1"] for r in rows]),
        "p2": np.concatenate([r["p2"] for r in rows]),
        "uv2": np.concatenate([r["uv2"] for r in rows]),
        "E1": np.repeat(np.stack([r["E1"] for r in rows]), counts, axis=0),
        "E2": np.repeat(np.stack([r["E2"] for r in rows]), counts, axis=0),
        "episode": np.concatenate([np.full(n, r["episode"], dtype=int) for r, n in zip(rows, counts)]),
    }


def handeye_residual(params: np.ndarray, data: dict[str, np.ndarray]) -> np.ndarray:
    X = params_to_transform(params)
    first_eef = apply_batch(data["E1"], apply(X, data["p1"]))
    second_eef = apply_batch(data["E2"], apply(X, data["p2"]))
    return (first_eef - second_eef).reshape(-1)


def apply_batch(transforms: np.ndarray, points: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", transforms[:, :3, :3], points) + transforms[:, :3, 3]


def fit_handeye(records: list[dict], cfg: Config, excluded: set[int] | None = None, seed: int = 7) -> np.ndarray:
    data = stack_temporal(records, excluded)
    rng = np.random.default_rng(seed)
    if len(data["p1"]) > 3000:
        select = rng.choice(len(data["p1"]), 3000, replace=False)
        seed_data = {k: v[select] for k, v in data.items()}
    else:
        seed_data = data
    initials = [np.zeros(6)]
    for _ in range(cfg.seed_count - 1):
        value = np.zeros(6)
        value[:3] = Rotation.random(random_state=rng).as_rotvec()
        value[3:] = rng.uniform(-0.12, 0.12, 3)
        initials.append(value)
    candidates = []
    for initial in initials:
        result = least_squares(
            handeye_residual, initial, args=(seed_data,),
            loss=cfg.robust_loss, f_scale=cfg.robust_scale_m,
            max_nfev=120,
        )
        candidates.append((np.mean(np.linalg.norm(handeye_residual(result.x, seed_data).reshape(-1, 3), axis=1)), result.x))
    best = min(candidates, key=lambda item: item[0])[1]
    final = least_squares(
        handeye_residual, best, args=(data,),
        loss=cfg.robust_loss, f_scale=cfg.robust_scale_m,
        max_nfev=300,
    )
    return params_to_transform(final.x)


def kabsch(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    H = (source - source_mean).T @ (target - target_mean)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    return transform(R, target_mean - R @ source_mean)


def cross_arrays(records: list[dict], wrist: dict[str, np.ndarray], excluded: set[int] | None = None) -> dict:
    rows = [r for r in records if not excluded or r["episode"] not in excluded]
    source, target, static_uv, wrist_uv, episodes, sides, E_all, wp_all = [], [], [], [], [], [], [], []
    for row in rows:
        n = len(row["static_p"])
        world = apply(row["E"] @ wrist[row["side"]], row["wrist_p"])
        source.append(row["static_p"]); target.append(world)
        static_uv.append(row["static_uv"]); wrist_uv.append(row["wrist_uv"])
        episodes.append(np.full(n, row["episode"], dtype=int))
        sides.extend([row["side"]] * n)
        E_all.append(np.repeat(row["E"][None], n, axis=0)); wp_all.append(row["wrist_p"])
    if not source:
        raise RuntimeError("no cross-camera correspondences remain")
    return {
        "source": np.concatenate(source), "target": np.concatenate(target),
        "static_uv": np.concatenate(static_uv), "wrist_uv": np.concatenate(wrist_uv),
        "episode": np.concatenate(episodes), "side": np.asarray(sides),
        "E": np.concatenate(E_all), "wrist_p": np.concatenate(wp_all),
    }


def fit_static(
    records: list[dict], wrist: dict[str, np.ndarray], cfg: Config,
    excluded: set[int] | None = None, seed: int = 11,
) -> tuple[np.ndarray, np.ndarray]:
    selected_records = [row for row in records if row["side"] in cfg.static_sides]
    data = cross_arrays(selected_records, wrist, excluded)
    source, target = data["source"], data["target"]
    if len(source) < 6:
        raise RuntimeError(f"only {len(source)} cross-camera depth correspondences")
    if cfg.static_solver == "world_pnp":
        # Each wrist RGB-D landmark is already in the angled world through E@X.
        # Solve world -> static optical globally from its matched static pixels;
        # this avoids using a possibly-wrong 3D static basin as initialization.
        object_points = np.ascontiguousarray(target.astype(np.float64))
        image_points = np.ascontiguousarray(data["static_uv"].astype(np.float64))
        distortion = CAMERAS["static"].distortion if cfg.undistort else None
        solved, rvec, tvec, pnp_inliers = cv2.solvePnPRansac(
            object_points, image_points, CAMERAS["static"].K, distortion,
            iterationsCount=100_000, reprojectionError=cfg.static_pnp_px,
            confidence=0.9999, flags=cv2.SOLVEPNP_AP3P,
        )
        if not solved or pnp_inliers is None or len(pnp_inliers) < 6:
            raise RuntimeError(
                f"global world PnP found {0 if pnp_inliers is None else len(pnp_inliers)} inliers"
            )
        chosen = pnp_inliers.reshape(-1)
        rvec, tvec = cv2.solvePnPRefineLM(
            object_points[chosen], image_points[chosen], CAMERAS["static"].K,
            distortion, rvec, tvec,
        )
        camera_from_world = transform(cv2.Rodrigues(rvec)[0], tvec.reshape(3))
        fitted = inverse(camera_from_world)
        camera_points = apply(camera_from_world, object_points)
        predicted = project(CAMERAS["static"], camera_points, cfg.undistort)
        pixel_error = np.linalg.norm(predicted - image_points, axis=1)
        inliers = (camera_points[:, 2] > 0.05) & (pixel_error < cfg.static_pnp_px)
        return fitted, inliers
    if cfg.static_solver == "relative_pose_cluster":
        candidates = []
        for record_index, row in enumerate(selected_records):
            if excluded and row["episode"] in excluded:
                continue
            if len(row["wrist_p"]) < 6:
                continue
            pair_inliers = rigid_ransac_mask(
                row["wrist_p"], row["static_p"], cfg.ransac_3d_m,
                seed=seed * 100_003 + record_index,
            )
            if pair_inliers.sum() < 6:
                continue
            static_from_wrist = kabsch(
                row["wrist_p"][pair_inliers], row["static_p"][pair_inliers],
            )
            implied_static = row["E"] @ wrist[row["side"]] @ inverse(static_from_wrist)
            pair_error = np.linalg.norm(
                apply(static_from_wrist, row["wrist_p"][pair_inliers])
                - row["static_p"][pair_inliers], axis=1,
            )
            candidates.append({
                "transform": implied_static, "row": row, "inliers": pair_inliers,
                "pair_rmse": float(np.sqrt(np.mean(pair_error ** 2))),
            })
        if len(candidates) < 3:
            raise RuntimeError(f"only {len(candidates)} framewise RGB-D poses")
        translations = np.stack([item["transform"][:3, 3] for item in candidates])
        rotations = [item["transform"][:3, :3] for item in candidates]
        support = np.zeros(len(candidates), dtype=int)
        costs = np.full(len(candidates), math.inf)
        for i in range(len(candidates)):
            td = np.linalg.norm(translations - translations[i], axis=1)
            rd = np.array([
                Rotation.from_matrix(rotations[i].T @ rotation).magnitude()
                for rotation in rotations
            ])
            neighbor = (td < 0.18) & (rd < math.radians(18.0))
            support[i] = int(neighbor.sum())
            if neighbor.any():
                costs[i] = float(np.median(td[neighbor] / 0.18 + rd[neighbor] / math.radians(18.0)))
        remaining = set(range(len(candidates)))
        clusters: list[tuple[int, list[int]]] = []
        while remaining:
            medoid = min(remaining, key=lambda i: (-support[i], costs[i]))
            center = candidates[medoid]["transform"]
            members = []
            for index in remaining:
                item = candidates[index]
                td = np.linalg.norm(item["transform"][:3, 3] - center[:3, 3])
                rd = Rotation.from_matrix(center[:3, :3].T @ item["transform"][:3, :3]).magnitude()
                if td < 0.18 and rd < math.radians(18.0):
                    members.append(index)
            clusters.append((medoid, members))
            remaining.difference_update(members)
        clusters.sort(key=lambda value: (-len(value[1]), costs[value[0]]))
        print("framewise pose clusters:", flush=True)
        for rank, (cluster_medoid, members) in enumerate(clusters[:6], 1):
            candidate = candidates[cluster_medoid]["transform"]
            side_counts = {
                side: sum(candidates[x]["row"]["side"] == side for x in members)
                for side in ("left", "right")
            }
            print(
                f"  #{rank}: n={len(members)} t={np.round(candidate[:3, 3], 3).tolist()} "
                f"pair={np.median([candidates[x]['pair_rmse'] for x in members]) * 1000:.1f}mm "
                f"sides=L{side_counts['left']}/R{side_counts['right']}",
                flush=True,
            )
        if cfg.pose_cluster_rank >= len(clusters):
            raise RuntimeError(
                f"requested pose cluster rank {cfg.pose_cluster_rank + 1}, only {len(clusters)} exist"
            )
        medoid, members = clusters[cfg.pose_cluster_rank]
        accepted = [candidates[index] for index in members]
        if len(accepted) < 3:
            raise RuntimeError(f"largest framewise-pose cluster has only {len(accepted)} members")
        print(
            f"framewise RGB-D poses: {len(candidates)}, accepted cluster: {len(accepted)}, "
            f"median pair RMSE: {np.median([x['pair_rmse'] for x in accepted]) * 1000:.1f} mm",
            flush=True,
        )
        cluster_source, cluster_target = [], []
        for item in accepted:
            row, keep = item["row"], item["inliers"]
            cluster_source.append(row["static_p"][keep])
            cluster_target.append(apply(row["E"] @ wrist[row["side"]], row["wrist_p"][keep]))
        cluster_source = np.concatenate(cluster_source)
        cluster_target = np.concatenate(cluster_target)
        initial = kabsch(cluster_source, cluster_target)

        def cluster_residual(params: np.ndarray) -> np.ndarray:
            return (apply(params_to_transform(params), cluster_source) - cluster_target).reshape(-1)

        refined = least_squares(
            cluster_residual, transform_to_params(initial),
            loss="cauchy", f_scale=cfg.ransac_3d_m / 2, max_nfev=300,
        )
        fitted = params_to_transform(refined.x)
        all_error = np.linalg.norm(apply(fitted, source) - target, axis=1)
        return fitted, all_error < cfg.ransac_3d_m
    if cfg.static_solver != "kabsch":
        raise ValueError(f"unknown static solver {cfg.static_solver!r}")
    rng = np.random.default_rng(seed)
    best = np.zeros(len(source), dtype=bool)
    best_median = math.inf
    prior = None
    if cfg.static_prior_run is not None:
        candidates = sorted((OUTPUT / "experiments").glob(f"{cfg.static_prior_run:02d}-*.json"))
        if not candidates:
            raise RuntimeError(f"static prior run {cfg.static_prior_run} does not exist")
        stored = json.loads(candidates[-1].read_text())["transforms"]["T_world_static"]
        prior = transform(
            np.asarray(stored["rotation_matrix"], dtype=float),
            np.asarray(stored["translation_m"], dtype=float),
        )
        prior_error = np.linalg.norm(apply(prior, source) - target, axis=1)
        best = prior_error < cfg.ransac_3d_m
        best_median = float(np.median(prior_error[best])) if best.any() else math.inf
    iterations = min(12000, max(3000, len(source) * 20))
    for _ in range(iterations):
        chosen = rng.choice(len(source), 3, replace=False)
        if np.linalg.matrix_rank(source[chosen] - source[chosen].mean(0)) < 2:
            continue
        trial = kabsch(source[chosen], target[chosen])
        if prior is not None:
            translation_delta = np.linalg.norm(trial[:3, 3] - prior[:3, 3])
            rotation_delta = Rotation.from_matrix(prior[:3, :3].T @ trial[:3, :3]).magnitude()
            if translation_delta > 0.25 or rotation_delta > 0.5:
                continue
        error = np.linalg.norm(apply(trial, source) - target, axis=1)
        inliers = error < cfg.ransac_3d_m
        median = float(np.median(error[inliers])) if inliers.any() else math.inf
        if inliers.sum() > best.sum() or (inliers.sum() == best.sum() and median < best_median):
            best, best_median = inliers, median
    if best.sum() < 6:
        # Keep the result inspectable even when cross-view matching is weak.
        order = np.argsort(np.linalg.norm(source - source.mean(0), axis=1))
        best[order[:min(max(6, len(source) // 20), len(source))]] = True
    initial = kabsch(source[best], target[best])

    def residual(params: np.ndarray) -> np.ndarray:
        return (apply(params_to_transform(params), source) - target).reshape(-1)

    initial_params = transform_to_params(initial)
    refine_kwargs: dict[str, Any] = {}
    if prior is not None:
        refine_kwargs["bounds"] = (
            initial_params - np.array([0.22, 0.22, 0.22, 0.14, 0.14, 0.14]),
            initial_params + np.array([0.22, 0.22, 0.22, 0.14, 0.14, 0.14]),
        )
    refined = least_squares(
        residual, initial_params,
        loss="cauchy", f_scale=cfg.ransac_3d_m / 2, max_nfev=300,
        **refine_kwargs,
    )
    fitted = params_to_transform(refined.x)
    error = np.linalg.norm(apply(fitted, source) - target, axis=1)
    inliers = error < cfg.ransac_3d_m
    if cfg.static_pixel_refine and inliers.sum() >= 6:
        landmark_world = target[inliers]
        observed_uv = data["static_uv"][inliers]
        static_points = source[inliers]
        initial_params = transform_to_params(fitted)

        def pixel_residual(params: np.ndarray) -> np.ndarray:
            candidate = params_to_transform(params)
            camera_points = apply(inverse(candidate), landmark_world)
            uv = project(CAMERAS["static"], camera_points, cfg.undistort)
            pixel = uv - observed_uv
            pixel[camera_points[:, 2] <= 0.05] = 500.0
            # Planar outlet landmarks admit pixel-only pose degeneracies.  Keep
            # the loss metrically anchored with the two recorded depth views;
            # 1 cm of 3D disagreement contributes roughly three residual pixels.
            metric = (apply(candidate, static_points) - landmark_world) * 300.0
            return np.r_[pixel.reshape(-1), metric.reshape(-1)]

        pixel_fit = least_squares(
            pixel_residual, initial_params,
            bounds=(
                initial_params - np.array([0.18, 0.18, 0.18, 0.08, 0.08, 0.08]),
                initial_params + np.array([0.18, 0.18, 0.18, 0.08, 0.08, 0.08]),
            ),
            loss="cauchy", f_scale=3.0, max_nfev=400,
        )
        fitted = params_to_transform(pixel_fit.x)
        error = np.linalg.norm(apply(fitted, source) - target, axis=1)
        inliers = error < cfg.ransac_3d_m
    return fitted, inliers


def refine_wrist_from_cross(
    side: str, temporal_records: list[dict], cross_records: list[dict],
    current: np.ndarray, static: np.ndarray, cfg: Config, seed: int,
) -> np.ndarray:
    """Refine one rigid EEF←camera offset from clustered per-frame RGB-D poses."""
    candidates = []
    rows = [row for row in cross_records if row["side"] == side and len(row["wrist_p"]) >= 6]
    for record_index, row in enumerate(rows):
        keep = rigid_ransac_mask(
            row["wrist_p"], row["static_p"], cfg.ransac_3d_m,
            seed=seed * 100_003 + record_index,
        )
        if keep.sum() < 6:
            continue
        static_from_wrist = kabsch(row["wrist_p"][keep], row["static_p"][keep])
        implied = inverse(row["E"]) @ static @ static_from_wrist
        # Wrist cameras are physically close to their TCP.  This rejects
        # projective/repeated-pattern transforms with metre-scale lever arms.
        if np.linalg.norm(implied[:3, 3]) <= 0.25:
            candidates.append({"transform": implied, "row": row, "inliers": keep})
    if len(candidates) < 3:
        print(f"{side} joint refinement skipped: {len(candidates)} physical candidates", flush=True)
        return current

    translations = np.stack([item["transform"][:3, 3] for item in candidates])
    rotations = [item["transform"][:3, :3] for item in candidates]
    neighborhoods = []
    for i in range(len(candidates)):
        td = np.linalg.norm(translations - translations[i], axis=1)
        rd = np.array([
            Rotation.from_matrix(rotations[i].T @ rotation).magnitude()
            for rotation in rotations
        ])
        members = np.flatnonzero((td < 0.10) & (rd < math.radians(14.0)))
        prior_t = np.linalg.norm(translations[i] - current[:3, 3]) / 0.10
        prior_r = Rotation.from_matrix(current[:3, :3].T @ rotations[i]).magnitude() / math.radians(14.0)
        # Prefer repeatable modes, using temporal hand-eye only as a soft tie-break.
        neighborhoods.append((len(members), prior_t + prior_r, i, members))
    count, _, medoid, members = min(neighborhoods, key=lambda x: (-x[0], x[1]))
    accepted = [candidates[int(index)] for index in members]
    cross_source, cross_target = [], []
    for item in accepted:
        row, keep = item["row"], item["inliers"]
        cross_source.append(row["wrist_p"][keep])
        cross_target.append(apply(inverse(row["E"]) @ static, row["static_p"][keep]))
    cross_source, cross_target = np.concatenate(cross_source), np.concatenate(cross_target)

    temporal_data = stack_temporal(temporal_records)
    rng = np.random.default_rng(seed)
    if len(temporal_data["p1"]) > 2000:
        chosen = rng.choice(len(temporal_data["p1"]), 2000, replace=False)
        temporal_data = {key: value[chosen] for key, value in temporal_data.items()}
    # Balance the cross-camera and temporal constraints so thousands of temporal
    # pixels cannot drown out the smaller absolute-pose cluster.
    cross_weight = math.sqrt(2000 / max(1, len(cross_source)))
    current_params = transform_to_params(current)

    def residual(params: np.ndarray) -> np.ndarray:
        X = params_to_transform(params)
        first_world = apply_batch(temporal_data["E1"], apply(X, temporal_data["p1"]))
        second_world = apply_batch(temporal_data["E2"], apply(X, temporal_data["p2"]))
        temporal_residual = (first_world - second_world).reshape(-1)
        cross_residual = ((apply(X, cross_source) - cross_target) * cross_weight).reshape(-1)
        prior = (params - current_params) * np.array([0.02, 0.02, 0.02, 0.08, 0.08, 0.08])
        return np.r_[temporal_residual, cross_residual, prior]

    initial = kabsch(cross_source, cross_target)
    # Use the cross-derived solution only when it remains a physical wrist offset;
    # otherwise temporal hand-eye is the safer initialization.
    initial_params = transform_to_params(initial if np.linalg.norm(initial[:3, 3]) <= 0.25 else current)
    fitted = least_squares(
        residual, initial_params, loss="cauchy", f_scale=cfg.robust_scale_m,
        max_nfev=400,
    )
    output = params_to_transform(fitted.x)
    delta_t = np.linalg.norm(output[:3, 3] - current[:3, 3])
    delta_r = Rotation.from_matrix(current[:3, :3].T @ output[:3, :3]).magnitude()
    print(
        f"{side} joint wrist: {len(candidates)} physical poses, cluster {count}, "
        f"points {len(cross_source)}, delta={delta_t * 1000:.1f}mm/{math.degrees(delta_r):.1f}deg",
        flush=True,
    )
    return output


def fit_wrist_cross_ransac(
    side: str, records: list[dict], current: np.ndarray, static: np.ndarray,
    cfg: Config, seed: int,
) -> np.ndarray:
    """Fit EEF←camera directly from static RGB-D landmarks with physical bounds."""
    rows = [row for row in records if row["side"] == side and len(row["wrist_p"])]
    source = np.concatenate([row["wrist_p"] for row in rows])
    target = np.concatenate([
        apply(inverse(row["E"]) @ static, row["static_p"]) for row in rows
    ])
    if len(source) < 6:
        return current
    rng = np.random.default_rng(seed)
    current_error = np.linalg.norm(apply(current, source) - target, axis=1)
    best = current_error < cfg.ransac_3d_m
    best_median = float(np.median(current_error[best])) if best.any() else math.inf
    best_transform = current
    iterations = min(30_000, max(8_000, len(source) * 15))
    for _ in range(iterations):
        chosen = rng.choice(len(source), 3, replace=False)
        if np.linalg.matrix_rank(source[chosen] - source[chosen].mean(0)) < 2:
            continue
        trial = kabsch(source[chosen], target[chosen])
        if np.linalg.norm(trial[:3, 3]) > 0.25:
            continue
        translation_delta = np.linalg.norm(trial[:3, 3] - current[:3, 3])
        rotation_delta = Rotation.from_matrix(current[:3, :3].T @ trial[:3, :3]).magnitude()
        if translation_delta > 0.16 or rotation_delta > math.radians(22.0):
            continue
        error = np.linalg.norm(apply(trial, source) - target, axis=1)
        inliers = error < cfg.ransac_3d_m
        median = float(np.median(error[inliers])) if inliers.any() else math.inf
        if inliers.sum() > best.sum() or (inliers.sum() == best.sum() and median < best_median):
            best, best_median, best_transform = inliers, median, trial
    if best.sum() < 6:
        print(f"{side} global cross RANSAC retained temporal solution ({best.sum()} inliers)", flush=True)
        return current

    initial = transform_to_params(best_transform)

    def residual(params: np.ndarray) -> np.ndarray:
        return (apply(params_to_transform(params), source[best]) - target[best]).reshape(-1)

    refined = least_squares(
        residual, initial, loss="cauchy", f_scale=cfg.ransac_3d_m / 2,
        max_nfev=300,
    )
    output = params_to_transform(refined.x)
    delta_t = np.linalg.norm(output[:3, 3] - current[:3, 3])
    delta_r = Rotation.from_matrix(current[:3, :3].T @ output[:3, :3]).magnitude()
    final_error = np.linalg.norm(apply(output, source) - target, axis=1)
    final_inliers = final_error < cfg.ransac_3d_m
    print(
        f"{side} global cross wrist: {int(final_inliers.sum())}/{len(source)} inliers, "
        f"median={np.median(final_error[final_inliers]) * 1000:.1f}mm, "
        f"delta={delta_t * 1000:.1f}mm/{math.degrees(delta_r):.1f}deg",
        flush=True,
    )
    return output


def refine_static_local(
    records: list[dict], wrist: dict[str, np.ndarray], initial: np.ndarray, cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    data = cross_arrays(records, wrist)
    source, target = data["source"], data["target"]
    initial_error = np.linalg.norm(apply(initial, source) - target, axis=1)
    selected = initial_error < max(0.06, cfg.ransac_3d_m * 2)
    if selected.sum() < 20:
        print(f"local static refinement skipped: {int(selected.sum())} gated landmarks", flush=True)
        return initial, initial_error < cfg.ransac_3d_m
    initial_params = transform_to_params(initial)

    def residual(params: np.ndarray) -> np.ndarray:
        return (apply(params_to_transform(params), source[selected]) - target[selected]).reshape(-1)

    fitted = least_squares(
        residual, initial_params,
        bounds=(
            initial_params - np.array([0.10, 0.10, 0.10, 0.05, 0.05, 0.05]),
            initial_params + np.array([0.10, 0.10, 0.10, 0.05, 0.05, 0.05]),
        ),
        loss="cauchy", f_scale=cfg.ransac_3d_m / 2, max_nfev=400,
    )
    output = params_to_transform(fitted.x)
    delta_t = np.linalg.norm(output[:3, 3] - initial[:3, 3])
    delta_r = Rotation.from_matrix(initial[:3, :3].T @ output[:3, :3]).magnitude()
    error = np.linalg.norm(apply(output, source) - target, axis=1)
    print(
        f"bounded static refinement: {int(selected.sum())} landmarks, "
        f"delta={delta_t * 1000:.1f}mm/{math.degrees(delta_r):.1f}deg, "
        f"inliers={int((error < cfg.ransac_3d_m).sum())}",
        flush=True,
    )
    return output, error < cfg.ransac_3d_m


def percentile_metrics(errors: np.ndarray) -> dict[str, float | int | None]:
    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]
    if not len(errors):
        return {"count": 0, "mean": None, "rmse": None, "median": None, "p90": None, "p95": None}
    return {
        "count": int(len(errors)), "mean": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)),
        "p95": float(np.percentile(errors, 95)),
    }


def temporal_errors(
    records: list[dict], X: np.ndarray, camera: Camera,
    distorted: bool, episodes: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    pixels, metric = [], []
    for row in records:
        if episodes is not None and row["episode"] not in episodes:
            continue
        world = apply(row["E1"] @ X, row["p1"])
        predicted = apply(inverse(row["E2"] @ X), world)
        valid = predicted[:, 2] > 0.05
        if valid.any():
            uv = project(camera, predicted[valid], distorted=distorted)
            pixels.extend(np.linalg.norm(uv - row["uv2"][valid], axis=1))
        metric.extend(np.linalg.norm(world - apply(row["E2"] @ X, row["p2"]), axis=1))
    return np.asarray(pixels), np.asarray(metric)


def cross_errors(
    records: list[dict], wrist: dict[str, np.ndarray], static: np.ndarray,
    cfg: Config, episodes: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, list[float]]]:
    static_px, wrist_px, metric = [], [], []
    by_episode: dict[int, list[float]] = defaultdict(list)
    for row in records:
        if episodes is not None and row["episode"] not in episodes:
            continue
        X, camera = wrist[row["side"]], CAMERAS[f"wrist_{row['side']}"]
        wrist_world = apply(row["E"] @ X, row["wrist_p"])
        static_world = apply(static, row["static_p"])
        distance = np.linalg.norm(wrist_world - static_world, axis=1)
        inlier = distance < cfg.ransac_3d_m
        if not inlier.any():
            continue
        static_pred = apply(inverse(static), wrist_world[inlier])
        wrist_pred = apply(inverse(row["E"] @ X), static_world[inlier])
        sv = static_pred[:, 2] > 0.05
        wv = wrist_pred[:, 2] > 0.05
        if sv.any():
            err = np.linalg.norm(
                project(CAMERAS["static"], static_pred[sv], cfg.undistort)
                - row["static_uv"][inlier][sv], axis=1,
            )
            static_px.extend(err); by_episode[row["episode"]].extend(err.tolist())
        if wv.any():
            wrist_px.extend(np.linalg.norm(
                project(camera, wrist_pred[wv], cfg.undistort)
                - row["wrist_uv"][inlier][wv], axis=1,
            ))
        metric.extend(distance[inlier])
    return np.asarray(static_px), np.asarray(wrist_px), np.asarray(metric), by_episode


def transform_json(T: np.ndarray) -> dict[str, list[float]]:
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()  # x y z w
    return {
        "translation_m": [float(x) for x in T[:3, 3]],
        "quaternion_xyzw": [float(x) for x in quat],
        "rotation_matrix": [[float(x) for x in row] for row in T[:3, :3]],
    }


def grouped_cv(episodes: list[int], temporal: dict[str, list[dict]], cross: list[dict], cfg: Config) -> dict:
    folds = [set(episodes[i::5]) for i in range(5)]
    output = []
    for number, holdout in enumerate(folds):
        print(f"cross-validation fold {number + 1}/5: hold out {sorted(holdout)}", flush=True)
        wrist = {
            side: fit_handeye(temporal[side], cfg, excluded=holdout, seed=100 + number * 7 + i)
            for i, side in enumerate(("left", "right"))
        }
        static, _ = fit_static(cross, wrist, cfg, excluded=holdout, seed=200 + number)
        fold = {"episodes": sorted(holdout), "wrist": {}}
        for side in ("left", "right"):
            px, metres = temporal_errors(
                temporal[side], wrist[side], CAMERAS[f"wrist_{side}"],
                cfg.undistort, holdout,
            )
            fold["wrist"][side] = {
                "reprojection_px": percentile_metrics(px),
                "point_consistency_m": percentile_metrics(metres),
            }
        spx, wpx, metres, _ = cross_errors(cross, wrist, static, cfg, holdout)
        fold["static_reprojection_px"] = percentile_metrics(spx)
        fold["cross_wrist_reprojection_px"] = percentile_metrics(wpx)
        fold["cross_point_consistency_m"] = percentile_metrics(metres)
        output.append(fold)
    values = {
        key: [fold[key]["rmse"] for fold in output if fold[key]["rmse"] is not None]
        for key in ("static_reprojection_px", "cross_wrist_reprojection_px")
    }
    return {
        "folds": output,
        "summary": {
            key: {"fold_rmse_mean": float(np.mean(v)), "fold_rmse_std": float(np.std(v))}
            if v else {"fold_rmse_mean": None, "fold_rmse_std": None}
            for key, v in values.items()
        },
    }


def experiment_number() -> int:
    results = OUTPUT / "experiments"
    results.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in results.glob("[0-9][0-9]-*.json"):
        try:
            numbers.append(int(path.name.split("-", 1)[0]))
        except ValueError:
            pass
    return max(numbers, default=0) + 1


def render_report(active: dict | None = None) -> None:
    files = sorted((OUTPUT / "experiments").glob("[0-9][0-9]-*.json"))
    runs = []
    for path in files:
        try:
            runs.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    if active is not None:
        runs.append(active)

    dense_evaluations: dict[int, dict[str, Any]] = {}
    for path in sorted((OUTPUT / "projections").glob("pcd*/summary.json")):
        try:
            payload = json.loads(path.read_text())
            values, by_target, by_episode = [], defaultdict(list), {}
            for episode, episode_data in payload["episodes"].items():
                episode_values = []
                for target, sources in episode_data["dense_projection"].items():
                    for item in sources.values():
                        value = item.get("within_5cm_fraction")
                        if value is not None:
                            value = float(value)
                            values.append(value); by_target[target].append(value)
                            episode_values.append(value)
                if episode_values:
                    by_episode[episode] = float(np.mean(episode_values))
            if values:
                dense_evaluations[int(payload["source_run"])] = {
                    "agreement_5cm_fraction": float(np.mean(values)),
                    "by_target": {key: float(np.mean(value)) for key, value in by_target.items()},
                    "by_episode": by_episode, "episodes": len(by_episode),
                    "viewer": path.parent.name,
                }
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    def is_valid(run: dict) -> bool:
        fallback = run.get("metrics", {}).get("static_reprojection_px", {}).get("count", 0) >= 20
        return bool(run.get("valid_calibration", fallback))

    complete = [r for r in runs if r.get("status") == "complete" and is_valid(r)]
    dense_complete = [r for r in complete if r.get("number") in dense_evaluations]
    best = max(
        dense_complete,
        key=lambda r: dense_evaluations[r["number"]]["agreement_5cm_fraction"],
        default=None,
    )
    if best is None:
        best = min(
            complete,
            key=lambda r: r.get("metrics", {}).get("combined_reprojection_px", {}).get("rmse") or math.inf,
            default=None,
        )
    cv_run = next((run for run in reversed(runs) if run.get("cross_validation")), None)

    def f(value: Any, digits: int = 2) -> str:
        return "—" if value is None else f"{float(value):.{digits}f}"

    rows = []
    for run in reversed(runs):
        metric = run.get("metrics", {})
        shown_status = run.get("status", "")
        if shown_status == "complete" and not is_valid(run):
            shown_status = "rejected"
        dense = dense_evaluations.get(run.get("number"), {}).get("agreement_5cm_fraction")
        rows.append(
            "<tr>"
            f"<td>{run.get('number', '—')}</td>"
            f"<td><strong>{html.escape(run.get('config', ''))}</strong><br><small>{html.escape(run.get('description', ''))}</small></td>"
            f"<td><span class='status {shown_status}'>{html.escape(shown_status)}</span></td>"
            f"<td>{'—' if dense is None else f'{dense * 100:.1f}%'}</td>"
            f"<td>{f(metric.get('combined_reprojection_px', {}).get('rmse'))}</td>"
            f"<td>{f(metric.get('wrist_left_reprojection_px', {}).get('rmse'))}</td>"
            f"<td>{f(metric.get('wrist_right_reprojection_px', {}).get('rmse'))}</td>"
            f"<td>{f(metric.get('static_reprojection_px', {}).get('rmse'))}</td>"
            f"<td>{run.get('episode_count', '—')}</td>"
            f"<td>{f(run.get('duration_s'), 1)} s</td>"
            "</tr>"
        )
    best_block = "<p>No completed experiment yet.</p>"
    cv_block = ""
    projection_block = (
        "<p class='projection-link'><a href='projections/'>View observed vs predicted sparse projections →</a>"
        "<small>All 17 episodes · static, left wrist, and right wrist montages</small>"
        "<a href='projections/pcd/'>Open full point-cloud overlays →</a>"
        "<small>Interactive shared-world 3D viewer · dense image projections · RGB PLY downloads</small></p>"
        if (PUBLISHED / "projections" / "index.html").exists() else ""
    )
    if best:
        m = best["metrics"]
        dense = dense_evaluations.get(best["number"])
        poses = best["transforms"]
        cards = []
        for label, key in (
            ("Static camera · world ← optical", "T_world_static"),
            ("Left wrist · EEF ← optical", "T_eef_left_camera"),
            ("Right wrist · EEF ← optical", "T_eef_right_camera"),
        ):
            t, q = poses[key]["translation_m"], poses[key]["quaternion_xyzw"]
            cards.append(
                f"<article><h3>{label}</h3>"
                f"<code>t = [{', '.join(f'{x:+.5f}' for x in t)}] m</code>"
                f"<code>q xyzw = [{', '.join(f'{x:+.6f}' for x in q)}]</code></article>"
            )
        best_block = (
            f"<div class='hero'><div><span>Visual incumbent</span><strong>#{best['number']} · {html.escape(best['config'])}</strong></div>"
            f"<div><span>Dense depth agreement ± 5 cm</span><strong>{f(dense['agreement_5cm_fraction'] * 100, 2) if dense else '—'}%</strong></div>"
            f"<div><span>Combined reprojection RMSE</span><strong>{f(m['combined_reprojection_px']['rmse'])} px</strong></div></div>"
            f"<div class='cards'>{''.join(cards)}</div>"
        )
    if cv_run:
        folds = cv_run["cross_validation"]["folds"]
        cv_values = {
            "Left wrist": [x["wrist"]["left"]["reprojection_px"]["rmse"] for x in folds],
            "Right wrist": [x["wrist"]["right"]["reprojection_px"]["rmse"] for x in folds],
            "Static": [x["static_reprojection_px"]["rmse"] for x in folds],
        }
        cv_cards = []
        for label, values in cv_values.items():
            values = [x for x in values if x is not None]
            mean, std = (float(np.mean(values)), float(np.std(values))) if values else (math.nan, math.nan)
            cv_cards.append(
                f"<article><h3>{label} · held out</h3>"
                f"<strong>{f(mean)} ± {f(std)} px RMSE</strong>"
                f"<small>{len(values)} grouped folds</small></article>"
            )
        cv_block = (
            f"<h2>Historical sparse grouped validation</h2><p class='lede'>Run #{cv_run['number']} "
            "holds every episode out once across five groups. This predates the learned-feature and dense-PCD "
            "selection stages and is retained as a sparse reference, not as validation of the visual incumbent.</p>"
            f"<div class='cards'>{''.join(cv_cards)}</div>"
        )
    inventory = ", ".join(f"{x:02d}" for x in episode_inventory())
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30"><title>DFC camera calibration autoresearch</title>
<style>
:root{{--ink:#17202a;--muted:#637083;--paper:#f5f2ea;--card:#fffdf8;--line:#d8d2c5;--accent:#0b6e69;--warm:#c76631}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 ui-sans-serif,system-ui,sans-serif}}
main{{max-width:1240px;margin:auto;padding:42px 26px 70px}} h1{{font:700 clamp(32px,5vw,62px)/1.02 Georgia,serif;margin:8px 0 12px;max-width:900px}}
.eyebrow{{color:var(--accent);font-weight:750;letter-spacing:.12em;text-transform:uppercase}} .lede{{font-size:18px;color:var(--muted);max-width:900px}}
.hero{{display:grid;grid-template-columns:repeat(3,1fr);gap:1px;background:var(--line);border:1px solid var(--line);margin:30px 0}}
.hero div{{background:var(--card);padding:20px}} .hero span{{display:block;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}} .hero strong{{font-size:22px}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}} article{{background:var(--card);border:1px solid var(--line);padding:18px}} h3{{margin:0 0 10px;font-size:15px}} code{{display:block;white-space:nowrap;font-size:12px;margin-top:5px}}
h2{{font:700 26px Georgia,serif;margin:42px 0 12px}} .table-wrap{{overflow:auto;border:1px solid var(--line)}} table{{border-collapse:collapse;width:100%;background:var(--card)}} th,td{{padding:12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top;white-space:nowrap}} th{{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}} th:nth-child(2),td:nth-child(2){{text-align:left;white-space:normal;min-width:310px}} small{{color:var(--muted)}}
.status{{padding:3px 8px;border-radius:99px;background:#eee}} .status.complete{{background:#d9eee7;color:#07584d}} .status.running{{background:#fff0c7;color:#775400}} .status.failed,.status.rejected{{background:#f6dddd;color:#8a2424}}
.method{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} .method div{{border-top:3px solid var(--warm);padding-top:10px}} footer{{margin-top:45px;color:var(--muted)}}
.projection-link{{margin:24px 0;padding:18px 20px;background:var(--accent);border-radius:3px}} .projection-link a{{display:block;color:white;font-weight:750;font-size:18px;text-decoration:none;margin-top:10px}} .projection-link a:first-child{{margin-top:0}} .projection-link small{{display:block;color:#d9f0ed;margin-top:2px}}
@media(max-width:850px){{.hero,.cards,.method{{grid-template-columns:1fr}}}}
</style></head><body><main>
<div class="eyebrow">Curacao · live experiment log</div><h1>Three-camera hand–eye calibration</h1>
<p class="lede">One static ZED pose and two rigid RealSense wrist offsets, fitted from synchronized RGB-D reprojection across every complete post–August 20 episode. The page refreshes every 30 seconds while experiments run.</p>
{best_block}
{projection_block}
{cv_block}
<h2>Experiment ledger</h2><div class="table-wrap"><table><thead><tr><th>Run</th><th>Change</th><th>Status</th><th>Dense ±5 cm</th><th>Combined px</th><th>Left px</th><th>Right px</th><th>Static px</th><th>Episodes</th><th>Runtime</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>Calibration contract</h2><div class="method"><div><strong>Data scope</strong><p>Cutoff: 2026-08-20 UTC. Included episode indices: {inventory}. Every included episode has joint/TCP telemetry, four RGB streams, and lossless millimetre depth sidecars.</p></div><div><strong>Geometry</strong><p>The left/right bases retain the viewer’s −45°/+45° pitch and shared 90° yaw. Temporal RGB-D correspondences fit each EEF→optical transform; cross-camera correspondences then fit world→static optical.</p></div><div><strong>Primary score</strong><p>Mean fraction of depth-comparable projected points agreeing within 5 cm, across all ordered camera pairs and all complete episodes. Learned-feature reprojection RMSE remains a secondary diagnostic.</p></div><div><strong>Frame convention</strong><p><code>T_A_B</code> maps B-frame points into A. Quaternions are reported as <code>[x,y,z,w]</code>; translations are metres.</p></div></div>
<footer>Last published {utc_now()} · source dataset <code>{DATASET}</code> · auto-refresh enabled</footer>
</main></body></html>"""
    atomic_text(OUTPUT / "index.html", page)
    PUBLISHED.mkdir(parents=True, exist_ok=True)
    atomic_text(PUBLISHED / "index.html", page)
    if best:
        calibration = json.dumps({
            "generated_at": best["finished_at"], "source_run": best["number"],
            "config": best["config"], "convention": "T_A_B maps B into A; quaternion xyzw",
            "transforms": best["transforms"], "metrics": best["metrics"],
            "selection_metric": "mean dense depth agreement within 0.05 m across ordered camera pairs",
            "dense_validation": dense_evaluations.get(best["number"]),
            "grouped_validation_reference": (
                {"run": cv_run["number"], "cross_validation": cv_run["cross_validation"]}
                if cv_run else None
            ),
        }, indent=2) + "\n"
        atomic_text(OUTPUT / "best_calibration.json", calibration)
        atomic_text(PUBLISHED / "best_calibration.json", calibration)


def execute(cfg: Config) -> dict:
    episodes = episode_inventory()
    if not episodes:
        raise RuntimeError("no complete post-cutoff episodes found")
    number = experiment_number()
    started = time.monotonic()
    active = {
        "number": number, "config": cfg.name, "description": cfg.description,
        "status": "running", "started_at": utc_now(), "episode_count": len(episodes),
    }
    render_report(active)
    try:
        temporal, cross, observations = build_observations(episodes, cfg)
        wrist = {
            side: fit_handeye(temporal[side], cfg, seed=31 + i)
            for i, side in enumerate(("left", "right"))
        }
        static, static_inlier = fit_static(cross, wrist, cfg)
        if cfg.joint_cross_refine:
            wrist = {
                side: refine_wrist_from_cross(
                    side, temporal[side], cross, wrist[side], static, cfg, seed=71 + i,
                )
                for i, side in enumerate(("left", "right"))
            }
            # Once wrist offsets have been brought into the same visual gauge,
            # the physically correct shared pose should become the dominant mode.
            static, static_inlier = fit_static(
                cross, wrist, dataclasses.replace(cfg, pose_cluster_rank=0), seed=83,
            )
        elif cfg.global_cross_wrist_refine:
            original_wrist = wrist
            cross_wrist = {
                side: fit_wrist_cross_ransac(
                    side, cross, original_wrist[side], static, cfg, seed=97 + i,
                )
                for i, side in enumerate(("left", "right"))
            }
            wrist = {
                side: interpolate_transform(
                    original_wrist[side], cross_wrist[side],
                    (
                        cfg.left_cross_wrist_blend if side == "left"
                        else cfg.right_cross_wrist_blend
                    )
                    if (
                        (side == "left" and cfg.left_cross_wrist_blend is not None)
                        or (side == "right" and cfg.right_cross_wrist_blend is not None)
                    ) else cfg.cross_wrist_blend,
                )
                for side in ("left", "right")
            }
            # Preserve the dense-validated static gauge for this ablation.  Its
            # cross-camera metrics below measure whether wrist agreement improved.
            arrays = cross_arrays(cross, wrist)
            static_inlier = (
                np.linalg.norm(apply(static, arrays["source"]) - arrays["target"], axis=1)
                < cfg.ransac_3d_m
            )
            if cfg.local_static_refine:
                static, static_inlier = refine_static_local(cross, wrist, static, cfg)
        metrics: dict[str, Any] = {}
        all_px = []
        for side in ("left", "right"):
            px, metres = temporal_errors(
                temporal[side], wrist[side], CAMERAS[f"wrist_{side}"], cfg.undistort,
            )
            metrics[f"wrist_{side}_reprojection_px"] = percentile_metrics(px)
            metrics[f"wrist_{side}_point_consistency_m"] = percentile_metrics(metres)
            all_px.extend(px[np.isfinite(px)].tolist())
        spx, wpx, metres, by_episode = cross_errors(cross, wrist, static, cfg)
        metrics["static_reprojection_px"] = percentile_metrics(spx)
        metrics["cross_wrist_reprojection_px"] = percentile_metrics(wpx)
        metrics["cross_point_consistency_m"] = percentile_metrics(metres)
        all_px.extend(spx[np.isfinite(spx)].tolist())
        metrics["combined_reprojection_px"] = percentile_metrics(np.asarray(all_px))
        valid_calibration = (
            metrics["wrist_left_reprojection_px"]["count"] >= 100
            and metrics["wrist_right_reprojection_px"]["count"] >= 100
            and metrics["static_reprojection_px"]["count"] >= 20
        )
        result = {
            **active, "status": "complete" if valid_calibration else "rejected",
            "valid_calibration": valid_calibration, "finished_at": utc_now(),
            "duration_s": time.monotonic() - started, "episodes": episodes,
            "cutoff": CUTOFF.isoformat(), "config_values": dataclasses.asdict(cfg),
            "camera_intrinsics": {
                key: {"serial": cam.serial, "K": cam.K.tolist(), "distortion": cam.distortion.tolist()}
                for key, cam in CAMERAS.items()
            },
            "observations": {**observations, "cross_records": len(cross),
                             "static_ransac_inliers": int(static_inlier.sum())},
            "transforms": {
                "T_world_static": transform_json(static),
                "T_eef_left_camera": transform_json(wrist["left"]),
                "T_eef_right_camera": transform_json(wrist["right"]),
            },
            "metrics": metrics,
            "per_episode_static_reprojection_px": {
                str(ep): percentile_metrics(np.asarray(values)) for ep, values in sorted(by_episode.items())
            },
        }
        if cfg.cross_validate:
            result["cross_validation"] = grouped_cv(episodes, temporal, cross, cfg)
    except Exception as exc:
        result = {
            **active, "status": "failed", "finished_at": utc_now(),
            "duration_s": time.monotonic() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }
        path = OUTPUT / "experiments" / f"{number:02d}-{cfg.name}.json"
        atomic_text(path, json.dumps(result, indent=2) + "\n")
        render_report()
        raise
    path = OUTPUT / "experiments" / f"{number:02d}-{cfg.name}.json"
    atomic_text(path, json.dumps(result, indent=2) + "\n")
    render_report()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", choices=sorted(CONFIGS))
    parser.add_argument("--show-url", action="store_true")
    args = parser.parse_args()
    result = execute(CONFIGS[args.config])
    metric = result["metrics"]["combined_reprojection_px"]
    print(json.dumps({
        "run": result["number"], "config": result["config"],
        "combined_reprojection_rmse_px": metric["rmse"],
        "tailnet_url": TAILNET_URL,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
