"""Extract the first recorded video frame of each local LeRobot v3 episode.

Uses episode metadata for both video paths and start timestamps: video file
indices need not equal episode indices, and files can contain multiple episodes.
Writes original-resolution PNGs, a provenance CSV, and static-camera sheets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import av
from PIL import Image, ImageDraw
import pyarrow.parquet as pq


def extract(dataset: Path, output: Path, info: dict, row: dict, key: str) -> dict:
    prefix = f"videos/{key}/"
    video = dataset / info["video_path"].format(
        video_key=key,
        chunk_index=int(row[prefix + "chunk_index"]),
        file_index=int(row[prefix + "file_index"]),
    )
    timestamp = float(row[prefix + "from_timestamp"])
    episode = int(row["episode_index"])
    destination = output / key / f"episode_{episode:06d}.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        container.seek(int(timestamp / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            actual = float(frame.time)
            # Metadata timestamps can have floating-point rounding error.
            if actual < timestamp - 0.5 / info["fps"]:
                continue
            if abs(actual - timestamp) > 0.5 / info["fps"]:
                raise ValueError(f"{video}: no frame at episode start {timestamp}, got {actual}")
            frame.to_image().save(destination)
            return {
                "episode_index": episode,
                "camera": key,
                "video": str(video.resolve()),
                "episode_start_s": timestamp,
                "decoded_timestamp_s": actual,
                "image": str(destination.relative_to(output)),
                "width": frame.width,
                "height": frame.height,
            }
    raise ValueError(f"{video}: no frame decoded at {timestamp}")


def sheets(output: Path, records: list[dict], key: str, crop: tuple | None) -> None:
    selected = sorted(
        (r for r in records if r["camera"] == key), key=lambda r: r["episode_index"]
    )
    tile_w, tile_h = (260, 340) if crop else (320, 180)
    columns, per_page, label_h = 4, 20, 25
    for start in range(0, len(selected), per_page):
        page = selected[start : start + per_page]
        canvas = Image.new("RGB", (columns * tile_w, 5 * (tile_h + label_h)), "#202020")
        draw = ImageDraw.Draw(canvas)
        for i, record in enumerate(page):
            with Image.open(output / record["image"]) as source:
                image = source.crop(crop) if crop else source.copy()
                image.thumbnail((tile_w, tile_h))
                x, y = (i % columns) * tile_w, (i // columns) * (tile_h + label_h)
                canvas.paste(image, (x, y + label_h))
                draw.text((x + 6, y + 5), f"Episode {record['episode_index']:03d}", fill="white")
        suffix = "crop" if crop else "full"
        name = f"{key.split('.')[-1]}_{suffix}_{start // per_page + 1:02d}.jpg"
        canvas.save(output / name, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--static-camera", default="observation.images.static_left")
    parser.add_argument("--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    args = parser.parse_args()
    info = json.loads((args.dataset / "meta/info.json").read_text())
    keys = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]
    columns = ["episode_index"] + [
        f"videos/{key}/{field}"
        for key in keys
        for field in ("chunk_index", "file_index", "from_timestamp")
    ]
    rows = []
    for path in sorted((args.dataset / "meta/episodes").rglob("*.parquet")):
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    rows.sort(key=lambda row: row["episode_index"])
    if len(rows) != info["total_episodes"] or len({r["episode_index"] for r in rows}) != len(rows):
        raise ValueError("Episode metadata count/uniqueness does not match dataset info")
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(row, key) for row in rows for key in keys]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda job: extract(args.dataset, args.output, info, *job), jobs))
    with (args.output / "frames.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sheets(args.output, records, args.static_camera, None)
    if args.crop:
        sheets(args.output, records, args.static_camera, tuple(args.crop))
    print(f"Extracted {len(records)} frames from {len(rows)} episodes to {args.output}")


if __name__ == "__main__":
    main()
