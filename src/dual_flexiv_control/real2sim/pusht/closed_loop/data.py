"""Join Jeju episodes to the recorded policy contract and calibration videos."""

import json
from pathlib import Path


def groups(manifest, camera):
    result = {}
    for name in sorted({e["id"].split("/")[0] for e in manifest["episodes"]}):
        records = json.loads((camera / name / "meta/dfc.json").read_text())["episodes"]
        # Some checkpoints were also hosted on other machines under different paths.
        local = {}
        for record in records.values():
            server = record["policy"]["server"]
            path = Path(server["checkpoint"])
            if (path / "model.safetensors").exists() and Path(
                server["normalization"]
            ).exists():
                local[path.name] = server
        for e in manifest["episodes"]:
            if not e["id"].startswith(name + "/"):
                continue
            idx = int(Path(e["id"]).stem[2:])
            row = records[str(idx)]
            policy = row["policy"]
            server = policy["server"]
            ckpt = Path(server["checkpoint"]).name
            cond = "nominal" if e["condition"] == "default" else e["condition"]
            key = (name, cond)
            settings = {
                "checkpoint": ckpt,
                "prompt": row["task"]["instruction"],
                "camera": policy["camera_slots"]["static"].split("/")[1],
            }
            if (
                server["prediction_horizon"] != 16
                or server["inference_mode"] != "rtc_guided"
                or policy["rtc_qvel_anchor"] != "commanded"
                or policy["action_frequency_hz"] != 15
                or server["output_space"] != "qvel"
                or policy["camera_slots"]["left"] != "cam/wrist/color"
            ):
                raise ValueError(f"unsupported control contract for {e['id']}")
            g = result.setdefault(
                key, {"settings": settings, "server": local.get(ckpt), "cases": []}
            )
            if settings != g["settings"]:
                raise ValueError((key, settings, g["settings"]))
            # Dashboard posture regulation follows the condition-specific
            # reset reference, even after the first command has been sent.
            homes = [
                item["config"]["start_qpos"]["left"]
                for item in row["rollout"]["conditions"]
                if "start_qpos" in item["config"]
            ]
            if len(homes) > 1:
                raise ValueError("conflicting arm posture references")
            g["cases"].append(
                dict(
                    e,
                    budget=row["rollout"]["target_timesteps"],
                    home=homes[0] if homes else None,
                )
            )
    for key, g in result.items():
        if sorted(e["position"] for e in g["cases"]) != list(range(20)):
            raise ValueError(f"incomplete cell {key}")
        g["cases"].sort(key=lambda e: e["position"])
    return result


def video_files(camera, name):
    import pyarrow.parquet as pq

    d = camera / name
    cols = ["episode_index"] + [
        f"videos/observation.images.{k}_left/file_index" for k in ("static", "wrist")
    ]
    rows = pq.read_table(
        sorted((d / "meta/episodes").glob("*/*.parquet")), columns=cols
    ).to_pylist()
    return {
        r[cols[0]]: tuple(
            d / c.removesuffix("/file_index") / "chunk-000" / f"file-{int(r[c]):03}.mp4"
            for c in cols[1:]
        )
        for r in rows
    }
