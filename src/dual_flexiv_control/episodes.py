"""Export a local DFC LeRobot v3 episode window for offline policy diagnosis."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import re
from pathlib import Path

from .collection.dataset_metadata import read_dataset_metadata
from .datasets.model import EpisodeRef


def _reference(selector: str, datasets: Path) -> EpisodeRef:
    repo, _, index = selector.rpartition("#")
    if not repo or not index.isdecimal():
        raise ValueError("expected '<repository or local dataset path>#<episode index>'")
    path = Path(repo).expanduser()
    if (path / "meta/info.json").is_file():
        path = path.resolve()
        root = datasets.resolve()
        repo = str(path.relative_to(root)) if path.is_relative_to(root) else path.name
    else:
        path = datasets / repo
    return EpisodeRef(path.resolve(), repo, int(index))


def _asset(root, info, row, camera=None):
    prefix = "data/" if camera is None else f"videos/{camera}/"
    template = info["data_path" if camera is None else "video_path"]
    path = root / template.format(
        chunk_index=row[prefix + "chunk_index"], file_index=row[prefix + "file_index"],
        video_key=camera,
    )
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"asset outside the dataset: {path}")
    return path


def _clean(value):
    """Missing readings can be NaNs in parquet. Keep validity flags and use JSON null."""
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _ages(sample):
    tick = sample.get("viz.tick_timestamp_ns")
    ages = {}
    for field, stamp in sample.items():
        if field.startswith("viz_meta.") and field.endswith(".timestamp_ns"):
            prefix = field.removesuffix(".timestamp_ns")
            valid = sample.get(prefix + ".valid") == 1 and tick is not None and stamp is not None
            ages[prefix.removeprefix("viz_meta.")] = (tick - stamp) / 1e6 if valid else None
    return ages


def _images(video, offset, fps, frames, folder, files):
    """Match presentation times on the nominal recording clock, including shared MP4s."""
    import av

    with av.open(str(video), format="mp4") as container:
        if not container.streams.video:
            raise ValueError("No video track")
        stream = container.streams.video[0]
        start = offset + frames[0] / fps
        container.seek(int(start / stream.time_base), stream=stream)
        for image in container.decode(stream):
            if image.time is None:
                continue
            index = round((image.time - offset) * fps)
            if index > frames[-1]:
                break
            if index in frames and index not in files:
                destination = folder / f"{index:06d}.jpg"
                image.to_image().save(destination, quality=95)
                files[index] = str(destination.relative_to(folder.parent))


def _skill_report(runtime_dir, episode, skill, out, images, gaps):
    """Join one launch, never the latest ledger entry for the session."""
    launch = skill.get("launch_id")
    if not launch:
        gaps.append("No unique launch ID. No external report was joined by run_id.")
        return None
    if not isinstance(launch, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", launch):
        gaps.append("Invalid launch ID. No external report was joined.")
        return None
    identity = {"launch_id": launch, "run_id": episode.get("run_id"),
                "commit": skill.get("commit")}
    continuous = skill.get("agent_mode") == "continuous"
    if continuous:
        # The profile defines the approved library and streams. The skills
        # actually attempted can change several times within this launch.
        identity.update(agent_mode="continuous", profile=skill.get("profile"))
    else:
        identity["skill"] = skill.get("name")
    path = runtime_dir.expanduser().resolve() / "skill_runs" / launch / "report.json"
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError("report must be a regular file without symbolic links")
        raw = path.read_bytes()
        report = json.loads(raw)
        if not isinstance(report, dict):
            raise ValueError("invalid report")
        for field, value in identity.items():
            if not isinstance(value, str) or not value or report.get(field) != value:
                raise ValueError(f"missing or mismatched {field}")
        if continuous != (report.get("agent_mode") == "continuous"):
            raise ValueError("mismatched rollout mode")
        if continuous:
            attempts = report.get("attempts", [])
            if (report.get("skill") is not None or not isinstance(attempts, list)
                    or report.get("attempt_count", len(attempts)) != len(attempts)
                    or any(not isinstance(a, dict) or not isinstance(a.get("skill"), str)
                           or not a["skill"] for a in attempts)):
                raise ValueError("invalid attempt log or mismatched continuous report")
        decisions = report.get("decisions", [])
        if not isinstance(decisions, list) or any(
            not isinstance(d, dict) or d.get("run_id", launch) != launch
            or not isinstance(d.get("images", {}), dict) for d in decisions
        ):
            raise ValueError("invalid decision log or mismatched launch")
    except (OSError, ValueError, RuntimeError) as exc:
        gaps.append(f"Skill report unavailable for launch {launch}: {exc}")
        return None

    # Camera labels may come from the skill. Never use them as filenames.
    for index, decision in enumerate(decisions):
        encoded = decision.pop("images", {})
        if images:
            decision["image_files"] = {}
            for view, (name, data) in enumerate(encoded.items()):
                filename = f"decision-{index:04d}-view-{view:02d}.jpg"
                try:
                    jpeg = base64.b64decode(data, validate=True)
                except (TypeError, ValueError):
                    gaps.append(f"Invalid image in decision {index}, view {view}.")
                    continue
                with (out / filename).open("xb") as file:
                    file.write(jpeg)
                decision["image_files"][name] = filename
    with (out / "skill_report.json").open("x") as file:
        json.dump(_clean(report), file, indent=2, allow_nan=False)
    return {"path": "skill_report.json", "source": str(path), "matched": identity,
            **({"attempt_count": len(attempts)} if continuous else {}),
            "source_sha256": hashlib.sha256(raw).hexdigest(), "decision_count": len(decisions)}


def inspect_episode(selector: str, out: Path, *, datasets=Path("datasets"), frame=None,
                    radius_s=5.0, images=True, runtime_dir=Path("runtime")) -> dict:
    """Read only committed frames. A reused session run_id cannot identify a launch."""
    import pyarrow.dataset as ds

    ref = _reference(selector, datasets)
    root = ref.dataset_path
    info = json.loads((root / "meta/info.json").read_text())
    fps = float(info["fps"])
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(radius_s) or radius_s < 0:
        raise ValueError("expected positive fps and a finite, nonnegative radius")
    sidecar = read_dataset_metadata(root)
    episode = sidecar.get("episodes", {}).get(str(ref.episode_index), {})
    matches = ds.field("episode_index") == ref.episode_index
    episodes = ds.dataset(root / "meta/episodes", format="parquet")
    keys = [k for k in episodes.schema.names if not k.startswith("stats/")]
    rows = episodes.to_table(columns=keys, filter=matches).to_pylist()
    if len(rows) != 1:
        raise ValueError(f"{ref.label}: expected one episode row, found {len(rows)}")
    row = rows[0]
    length = row["length"]
    center = length - 1 if frame is None else frame
    if not 0 <= center < length:
        raise ValueError(f"{ref.label}: frame must be between 0 and {length - 1}")
    radius = int(radius_s * fps)
    first, last = max(0, center - radius), min(length - 1, center + radius)
    data = ds.dataset(_asset(root, info, row), format="parquet")
    columns = [k for k in data.schema.names if not k.startswith("observation.images.")]
    idx = ds.field("frame_index")
    window = data.to_table(columns=columns, filter=matches & (idx >= first) & (idx <= last))
    if window["frame_index"].to_pylist() != list(range(first, last + 1)):
        raise ValueError(f"{ref.label}: incomplete or out-of-order frame window")

    server = (episode.get("policy") or {}).get("server") or {}
    skill = server.get("skill") or {}
    stream = server.get("stream") or {}
    metrics = episode.get("metrics") or {}
    gaps = []
    if not episode:
        gaps.append("No DFC metadata for this episode.")
    if not skill.get("parameters_sha256"):
        gaps.append("The exact skill parameters and rig calibration cannot be verified.")
    if "viz.tick_timestamp_ns" not in columns:
        gaps.append("No recorder clock to recover sensor ages.")
    if metrics.get("success") is not None and not metrics.get("success_source"):
        gaps.append("The stored label does not identify the reviewer or policy.")
    if (episode.get("rollout") or {}).get("recorded_timesteps", length) != length:
        raise ValueError(f"{ref.label}: DFC and LeRobot episode lengths differ")

    if out.resolve().is_relative_to(root):
        raise ValueError("choose an evidence directory outside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"refusing to mix evidence into a nonempty directory: {out}")
    digest = hashlib.sha256()
    with (out / "signals.jsonl").open("xb") as file:
        for sample in window.to_pylist():
            sample = _clean(sample)
            sample["age_ms"] = _ages(sample)
            line = (json.dumps(sample, allow_nan=False, sort_keys=True) + "\n").encode()
            digest.update(line)
            file.write(line)

    cameras = {}
    frames = sorted({first, center, last})
    if images:
        for key, feature in info["features"].items():
            if feature["dtype"] != "video":
                continue
            files = cameras[key] = {}
            folder = out / f"view-{len(cameras)}"
            try:
                video = _asset(root, info, row, key)
                offset = float(row[f"videos/{key}/from_timestamp"])
                folder.mkdir()
                _images(video, offset, fps, frames, folder, files)
            except (OSError, ValueError, KeyError, ImportError, TypeError) as exc:
                gaps.append(f"{key}: {exc}")
            else:
                if len(files) != len(frames):
                    gaps.append(f"{key}: missing frames {sorted(set(frames) - files.keys())}")
        if not cameras:
            gaps.append("No recorded video features.")

    manifest = {
        "episode": ref.to_dict(), "launch_id": skill.get("launch_id"),
        "skill_report": _skill_report(runtime_dir, episode, skill, out, images, gaps),
        "metadata": episode, "lerobot": row,
        "outcome": {"success": metrics.get("success"),
                    "source": metrics.get("success_source") or "unknown",
                    "policy_reported_success": stream.get("reported_success")},
        "window": {"first": first, "center": center, "last": last, "fps": fps,
                   "anchor": "last recorded frame" if frame is None else "specified frame"},
        "features": info["features"], "signals_sha256": digest.hexdigest(),
        "stream_map": (sidecar.get("dataset") or {}).get("live_visualization"),
        "camera_frames": cameras, "gaps": gaps,
        "limits": ("Samples are aligned to recorded frames and may miss policy decisions. "
                   "Ages use the recorder tick, in milliseconds. Null denotes missing or invalid "
                   "data. Stop replay at the first different action."),
    }
    manifest = _clean(manifest)
    (out / "manifest.json").write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="dfc episodes", description=__doc__)
    inspect = parser.add_subparsers(required=True).add_parser("inspect", help=__doc__)
    inspect.add_argument("selector", metavar="DATASET#EPISODE")
    inspect.add_argument("--out", required=True, type=Path, help="new or empty directory")
    inspect.add_argument("--datasets", type=Path, default=Path("datasets"))
    inspect.add_argument("--runtime-dir", type=Path, default=Path("runtime"),
                         help="skill report root (default runtime)")
    inspect.add_argument("--frame", type=int, help="zero-based center frame (default last)")
    inspect.add_argument("--radius-s", type=float, default=5.0, help="seconds on each side (default 5)")
    inspect.add_argument("--no-images", dest="images", action="store_false")
    args = parser.parse_args(argv)
    try:
        manifest = inspect_episode(**vars(args))
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print(args.out / "manifest.json")
    for gap in manifest["gaps"]:
        print(f"Evidence gap: {gap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
