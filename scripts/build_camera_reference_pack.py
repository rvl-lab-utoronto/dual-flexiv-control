"""Export reviewed, measured robot poses and matching recorded camera images.

Offline only: this script never connects to a robot. The selected snapshots are
references for a future camera repeatability check, not a validated trajectory.
"""

import csv
import hashlib
import json
from pathlib import Path
import shutil

import av
import numpy as np
import pyarrow.parquet as pq
from camera_reference_motion import COLUMNS, CRITERIA, check_window

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/dfc/replug"
OUTPUT = ROOT / "outputs/replug_camera_reference"
SITE = ROOT / "sites/replug-first-frames/dist"
SELECTION = [
    (29, 177, "Charger grasp · higher", "Visible wrist and fingers holding the charger at the outlet; possible contact."),
    (29, 206, "Charger grasp · lower", "Lower wrist position in the same demo; charger appears seated at the outlet."),
    (36, 207, "Charger grasp · upright", "Visible wrist housing and nearly vertical gripper; charger at the outlet."),
    (42, 132, "Charger grasp · wrist angle", "Slight wrist-angle variation; gripper holding the charger at the outlet."),
    (68, 268, "Charger grasp · least drift", "Smallest measured TCP drift of these candidates; charger held at the outlet."),
]
VIEWS = ["static_left", "static_right", "wrist_right"]


def main():
    OUTPUT.mkdir(exist_ok=True)
    assets = SITE / "assets/references"
    assets.mkdir(parents=True, exist_ok=True)
    info = json.loads((DATASET / "meta/info.json").read_text())
    columns = ["episode_index", "length", "data/chunk_index", "data/file_index"] + [
        f"videos/observation.images.{view}/{field}"
        for view in VIEWS for field in ("chunk_index", "file_index", "from_timestamp")
    ]
    metadata = {}
    for path in sorted((DATASET / "meta/episodes").rglob("*.parquet")):
        for row in pq.read_table(path, columns=columns).to_pylist():
            metadata[row["episode_index"]] = row
    poses = []
    for number, (episode, frame_index, title, reason) in enumerate(SELECTION, start=1):
        meta = metadata[episode]
        data_path = DATASET / info["data_path"].format(
            chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
        frames = pq.read_table(data_path, columns=COLUMNS, filters=[("episode_index", "=", episode)]).to_pylist()
        frames.sort(key=lambda row: row["frame_index"])
        index = next(i for i, row in enumerate(frames) if row["frame_index"] == frame_index)
        row = frames[index]
        motion = check_window(frames, index, info["fps"])
        if motion is None:
            raise ValueError(f"Reference {episode}/{frame_index} fails sustained-motion criteria")
        q_right = row["observation.state"][7:14]
        pose = {
            "id": f"pose_{number:02d}", "title": title, "selection_reason": reason,
            "episode_index": episode, "frame_index": frame_index,
            "recorded_timestamp_s": row["timestamp"],
            "data_path": str(data_path.relative_to(DATASET)),
            "right_q_rad": q_right,
            "right_q_deg": np.degrees(q_right).tolist(),
            "left_q_rad_context_only": row["observation.state"][:7],
            "right_q_sample_timestamp_ns": row["viz_meta.right.q.timestamp_ns"],
            "right_tcp_pose_xyz_wxyz": row["viz.right.eef"],
            "right_tcp_pose_frame": "Historical RDK reported world frame; not re-calibrated here",
            "right_gripper_width_m": row["viz.right.gripper"][0],
            "right_gripper_force_n": row["viz.right.gripper"][1],
            "right_gripper_is_moving": bool(row["viz.right.gripper"][2]),
            "right_measured_dq_rad_s": row["viz.right.dq"],
            "motion_check": motion,
            "status": "historical_contact_reference_only",
            "gripper_condition": "Holding charger at outlet; 16 mm opening and approximately 50 N recorded grip force",
            "motion_execution_ready": False,
            "views": {},
        }
        for view in VIEWS:
            key = f"observation.images.{view}"
            prefix = f"videos/{key}/"
            video = DATASET / info["video_path"].format(video_key=key,
                chunk_index=meta[prefix+"chunk_index"], file_index=meta[prefix+"file_index"])
            target = meta[prefix+"from_timestamp"] + float(row["timestamp"])
            with av.open(str(video)) as container:
                stream = container.streams.video[0]; stream.thread_count = 1
                container.seek(int(target/stream.time_base), stream=stream, backward=True)
                for frame in container.decode(stream):
                    actual = float(frame.time)
                    if actual >= target-.5/info["fps"]:
                        assert abs(actual-target) <= .5/info["fps"]
                        image = frame.to_image()
                        break
                else:
                    raise ValueError(f"Missing video frame: {video} at {target}")
            filename = f"{pose['id']}_{view}.png"
            image.save(OUTPUT / filename)
            shutil.copy2(OUTPUT / filename, assets / filename)
            crop = (600, 0, 1230, 500) if view == "static_left" else (350, 0, 980, 500)
            if view.startswith("static_"):
                image.crop(crop).save(assets / filename.replace(".png", "_detail.webp"), lossless=True)
            pose["views"][view] = {
                "image": f"assets/references/{filename}",
                "video_path": str(video.relative_to(DATASET)),
                "requested_video_time_s": target, "decoded_video_time_s": actual,
                "resolution": list(image.size),
                "sha256": hashlib.sha256((OUTPUT / filename).read_bytes()).hexdigest(),
            }
        poses.append(pose)
    pack = {
        "schema_version": 2, "dataset": "dfc/replug", "dataset_episode_scope": [0, 69],
        "active_arm": "right", "robot_serial": "Rizon4s-062837",
        "joint_order": [f"J{i}" for i in range(1, 8)], "joint_units": "radians",
        "joint_source": "Measured observation.state[7:14], cross-checked against viz.right.q; not action targets",
        "selection": {"episodes_scanned": 70, "poses_selected": len(poses),
                      "status": "No usable open, unloaded reference passed the speed and visibility checks",
                      "previous_five_references": "Rejected: failed sustained-motion thresholds"},
        "motion_criteria": CRITERIA,
        "limitations": [
            "All selected frames show a charger grasp at the outlet, with potential contact. These are historical comparison candidates, not free-space motion targets.",
            "Grip force is gripper telemetry, not measured outlet contact force. Matching joint positions alone does not reproduce contact deflection or payload.",
            "Thresholds bound 15 Hz recorded samples over 0.53 seconds; they do not prove zero motion or bound inter-sample peaks.",
            "Static views show wrist/gripper and part of the distal arm; most links are outside the image.",
            "Recorded poses have residual motion. Image/telemetry sampling uncertainty must be assessed during live validation.",
            "Images are original, unwarped references. Frames span different demos with small historical camera shifts.",
            "Pose selection is not a collision-checked path or authorization to execute robot motion.",
            "No historical camera-to-robot extrinsic calibration is assumed.",
        ],
        "poses": poses,
    }
    for path in (OUTPUT / "reference_poses.json", assets / "reference_poses.json"):
        path.write_text(json.dumps(pack, indent=2)+"\n")
    with (OUTPUT / "reference_poses.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pose", "episode", "frame", "time_s", "gripper_width_m", "tcp_peak_mm_s", "tcp_angular_peak_deg_s", "joint_peak_deg_s", "status"]+[f"right_J{i}_rad" for i in range(1, 8)])
        for p in poses:
            writer.writerow([p["id"], p["episode_index"], p["frame_index"], p["recorded_timestamp_s"], p["right_gripper_width_m"], p["motion_check"]["tcp_linear_peak_mm_s"], p["motion_check"]["tcp_angular_peak_deg_s"], p["motion_check"]["joint_peak_deg_s"], p["status"]]+p["right_q_rad"])
    shutil.copy2(OUTPUT / "reference_poses.csv", assets / "reference_poses.csv")
    (SITE / "reference-poses-data.js").write_text("window.REFERENCE_POSES = "+json.dumps(pack)+";\n")
    print(f"Exported {len(poses)} poses, {len(poses)*len(VIEWS)} matched original images, JSON and CSV.")


if __name__ == "__main__":
    main()
