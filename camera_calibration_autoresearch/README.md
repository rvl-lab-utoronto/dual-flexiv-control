# Camera calibration autoresearch

This experiment estimates `T_world_static` and one `T_eef_camera` rigid offset
for each wrist from all complete `dfc/replug` RGB-D episodes recorded after
2026-08-20. It uses the same angled arm mounts as the live viewer and scores
every fit in pixels by depth-backed reprojection.

Run one registered experiment with:

```bash
.venv/bin/python camera_calibration_autoresearch/calibrate.py static_pnp
```

Every invocation creates an immutable JSON ledger entry beneath
`outputs/camera_calibration_autoresearch/` and atomically republishes the report
to the existing tailnet-only server at:

```text
http://curacao:8766/camera-calibration/
```

Transform convention: `T_A_B` maps B-frame coordinates into A-frame
coordinates. Quaternions in result JSON are `[x, y, z, w]`; translations are
metres.

The ledger contains the loose baseline, strict 2D matching, rigid RGB-D
consensus, factory-distortion, gripper-mask, static-gate, pixel-refinement,
±1-frame latency, grouped validation, global PnP, SIFT-LightGlue,
SuperPoint-LightGlue, ALIKED-LightGlue, confidence sweeps, framewise RGB-D pose
clustering, and joint/asymmetric hand-eye experiments. Learned match coordinates
are cached beneath `outputs/camera_calibration_autoresearch/` so estimator
ablations reuse identical observations.

Candidate calibrations are rendered as full RGB point clouds in one shared
world frame. The selected calibration maximizes the mean fraction of
depth-comparable projected points agreeing within 5 cm across all ordered
camera pairs and complete episodes; sparse reprojection RMSE remains a secondary
diagnostic. This prevents visually wrong single-arm feature modes from winning
only because they lower the sparse residual. `best_calibration.json` records
both metrics and the earlier grouped-holdout reference. Episodes 17–20 currently
remain outside depth-backed fitting because their static-depth sidecars were not
recorded.
