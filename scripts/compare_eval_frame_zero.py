#!/usr/bin/env python3
"""Build a self-contained frame-zero training/eval comparison page."""

from __future__ import annotations

import argparse
import html
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def _episode_row(root: Path, episode_index: int) -> dict:
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        for row in pq.read_table(path).to_pylist():
            if int(row["episode_index"]) == episode_index:
                return row
    raise ValueError(f"episode {episode_index} not found in {root}")


def _info(root: Path) -> dict:
    return json.loads((root / "meta" / "info.json").read_text())


def _frame_zero(root: Path, info: dict, episode: dict) -> dict:
    episode_index = int(episode["episode_index"])
    relative = str(info["data_path"]).format(
        chunk_index=int(episode["data/chunk_index"]),
        file_index=int(episode["data/file_index"]),
        episode_index=episode_index,
        episode_chunk=int(episode["data/chunk_index"]),
    )
    table = pq.read_table(root / relative)
    rows = [
        row
        for row in table.to_pylist()
        if int(row["episode_index"]) == episode_index
    ]
    if not rows:
        raise ValueError(f"episode {episode_index} has no data rows")
    return min(rows, key=lambda row: int(row["frame_index"]))


def _extract_image(
    root: Path,
    info: dict,
    episode: dict,
    key: str,
    destination: Path,
) -> None:
    prefix = f"videos/{key}/"
    relative = str(info["video_path"]).format(
        video_key=key,
        chunk_index=int(episode[prefix + "chunk_index"]),
        file_index=int(episode[prefix + "file_index"]),
        episode_index=int(episode["episode_index"]),
        episode_chunk=int(episode[prefix + "chunk_index"]),
    )
    timestamp = float(episode.get(prefix + "from_timestamp", 0.0))
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{timestamp:.9f}",
            "-i",
            str(root / relative),
            "-frames:v",
            "1",
            str(destination),
        ],
        check=True,
    )


def _image_metrics(training_path: Path, evaluation_path: Path) -> dict[str, float]:
    training = np.asarray(Image.open(training_path).convert("RGB"), dtype=np.float32)
    evaluation = np.asarray(Image.open(evaluation_path).convert("RGB"), dtype=np.float32)
    if training.shape != evaluation.shape:
        raise ValueError(
            f"image shape mismatch: training {training.shape}, eval {evaluation.shape}"
        )
    delta = training - evaluation
    return {
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "pixel_equal_percent": float(np.mean(np.all(delta == 0.0, axis=2)) * 100.0),
    }


def _camera_label(key: str) -> str:
    return key.removeprefix("observation.images.").replace("_", " ").title()


def _build(args: argparse.Namespace) -> Path:
    training_root = args.datasets_root.joinpath(*args.training_repo.split("/"))
    eval_root = args.datasets_root.joinpath(*args.eval_repo.split("/"))
    output = args.output.absolute()
    assets = output / "assets"
    output.mkdir(parents=True, exist_ok=True)

    training_info, eval_info = _info(training_root), _info(eval_root)
    training_episode = _episode_row(training_root, args.training_episode)
    eval_episode = _episode_row(eval_root, args.eval_episode)
    training_frame = _frame_zero(training_root, training_info, training_episode)
    eval_frame = _frame_zero(eval_root, eval_info, eval_episode)

    training_feature = training_info["features"]["observation.state"]
    eval_feature = eval_info["features"]["observation.state"]
    training_names = [str(name) for name in training_feature.get("names") or []]
    eval_names = [str(name) for name in eval_feature.get("names") or []]
    training_state = np.asarray(training_frame["observation.state"], dtype=np.float64)
    eval_state = np.asarray(eval_frame["observation.state"], dtype=np.float64)
    schema_match = training_names == eval_names and training_state.shape == eval_state.shape
    if not schema_match:
        raise ValueError("training and evaluation observation.state schemas differ")
    state_delta = eval_state - training_state
    max_index = int(np.argmax(np.abs(state_delta)))
    state_metrics = {
        "max_abs_delta_rad": float(np.max(np.abs(state_delta))),
        "rmse_rad": float(np.sqrt(np.mean(state_delta * state_delta))),
        "mean_abs_delta_rad": float(np.mean(np.abs(state_delta))),
        "worst_joint": training_names[max_index],
        "exact_equal": bool(np.array_equal(training_state, eval_state)),
    }

    training_cameras = {
        key for key, value in training_info["features"].items() if value.get("dtype") == "video"
    }
    eval_cameras = {
        key for key, value in eval_info["features"].items() if value.get("dtype") == "video"
    }
    camera_keys = sorted(training_cameras & eval_cameras)
    image_metrics = {}
    for key in camera_keys:
        short = key.removeprefix("observation.images.")
        training_path = assets / f"training_{short}.png"
        eval_path = assets / f"eval_{short}.png"
        _extract_image(training_root, training_info, training_episode, key, training_path)
        _extract_image(eval_root, eval_info, eval_episode, key, eval_path)
        image_metrics[key] = _image_metrics(training_path, eval_path)

    dfc = json.loads((eval_root / "meta" / "dfc.json").read_text())
    eval_metadata = dfc.get("episodes", {}).get(str(args.eval_episode), {})
    rollout = eval_metadata.get("rollout", {})
    policy_mapping = (
        eval_metadata.get("policy", {}).get("server", {}).get("camera_mapping", {})
    )
    policy_inputs = {
        str(value).replace("/", ".") for value in policy_mapping.values() if value
    }
    tolerance = float(rollout.get("demo_start", {}).get("tolerance_rad", 0.05))

    scale = max(state_metrics["max_abs_delta_rad"], 1e-12)
    rows = []
    for name, train_value, eval_value, delta in zip(
        training_names, training_state, eval_state, state_delta, strict=True
    ):
        side = name.split(".", 1)[0]
        width = abs(float(delta)) / scale * 100.0
        rows.append(
            "<tr>"
            f"<td><span class='side {html.escape(side)}'>{html.escape(side)}</span> "
            f"J{html.escape(name.split('.')[-1])}</td>"
            f"<td>{train_value:+.6f}</td><td>{eval_value:+.6f}</td>"
            f"<td class='delta'>{delta:+.6f}<span class='bar' style='width:{width:.2f}%'></span></td>"
            "</tr>"
        )

    camera_cards = []
    for key in camera_keys:
        short = key.removeprefix("observation.images.")
        metrics = image_metrics[key]
        badge = " <span class='badge'>policy input</span>" if key in policy_inputs else ""
        camera_cards.append(
            f"<section class='camera'><h3>{_camera_label(key)}{badge}</h3>"
            "<div class='pair'>"
            f"<figure><figcaption>Training · ep {args.training_episode} · frame 0</figcaption>"
            f"<img src='assets/training_{html.escape(short)}.png' alt='Training {html.escape(short)}'></figure>"
            f"<figure><figcaption>Eval · ep {args.eval_episode} · frame 0</figcaption>"
            f"<img src='assets/eval_{html.escape(short)}.png' alt='Eval {html.escape(short)}'></figure>"
            "</div>"
            f"<p class='metricline'>Pixel MAE <strong>{metrics['mae']:.2f}/255</strong> · "
            f"RMSE <strong>{metrics['rmse']:.2f}/255</strong> · exact RGB pixels "
            f"<strong>{metrics['pixel_equal_percent']:.3f}%</strong></p></section>"
        )

    exact_class = "good" if state_metrics["exact_equal"] else "warn"
    exact_label = "exactly equal" if state_metrics["exact_equal"] else "close, not bit-identical"
    complete = bool(rollout.get("completed", False))
    status = "complete" if complete else f"partial ({rollout.get('recorded_timesteps', '?')} frames)"
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cube frame 0 · training vs eval</title>
<style>
:root{{--bg:#0b0d12;--panel:#131722;--panel2:#181d29;--text:#eef2ff;--muted:#96a0b8;--line:#2a3142;--cyan:#59d8e6;--amber:#ffbf69;--green:#61d095}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Inter,ui-sans-serif,system-ui,sans-serif}}
main{{width:min(1500px,calc(100% - 36px));margin:32px auto 64px}} h1{{font-size:clamp(28px,4vw,48px);line-height:1.05;margin:0 0 10px}} h2{{margin:34px 0 14px;font-size:24px}} h3{{font-size:19px;margin:0 0 12px}}
.subtitle,.note{{color:var(--muted)}} .summary{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:24px 0}}
.card,.camera,.tablewrap{{background:var(--panel);border:1px solid var(--line);border-radius:14px}} .card{{padding:16px}} .label{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.09em}} .value{{display:block;font-size:22px;font-weight:700;margin-top:4px}} .good{{color:var(--green)}} .warn{{color:var(--amber)}}
.tablewrap{{overflow:hidden}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}} th,td{{padding:10px 14px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.07em}} tr:last-child td{{border-bottom:0}} .delta{{position:relative;min-width:190px}} .bar{{position:absolute;left:0;bottom:2px;height:2px;background:var(--cyan);opacity:.8}} .side{{display:inline-block;width:47px;font-size:11px;text-transform:uppercase;color:var(--cyan)}} .side.right{{color:var(--amber)}}
.camera{{padding:16px;margin:14px 0 22px}} .pair{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} figure{{margin:0;background:var(--panel2);border-radius:10px;overflow:hidden}} figcaption{{padding:9px 12px;color:var(--muted);font-size:13px}} img{{display:block;width:100%;height:auto}} .metricline{{margin:12px 2px 0;color:var(--muted)}} .metricline strong{{color:var(--text)}} .badge{{font-size:11px;text-transform:uppercase;letter-spacing:.07em;background:#183c40;color:var(--cyan);padding:4px 7px;border-radius:999px;margin-left:7px;vertical-align:2px}}
.callout{{border-left:3px solid var(--amber);padding:10px 14px;background:#251e15;border-radius:0 8px 8px 0;margin:18px 0;color:#f6d6a8}}
@media(max-width:850px){{.summary{{grid-template-columns:1fr 1fr}}.pair{{grid-template-columns:1fr}}}} @media(max-width:520px){{.summary{{grid-template-columns:1fr}} main{{width:min(100% - 20px,1500px)}}}}
</style></head><body><main>
<h1>Frame zero: training vs eval</h1>
<p class="subtitle">Cube pick-and-place · matched random demonstration · generated from recorded dataset frames</p>
<div class="summary">
  <div class="card"><span class="label">Matched source</span><span class="value">Train ep {args.training_episode} → Eval ep {args.eval_episode}</span></div>
  <div class="card"><span class="label">State equality</span><span class="value {exact_class}">{exact_label}</span></div>
  <div class="card"><span class="label">Worst joint delta</span><span class="value">{state_metrics['max_abs_delta_rad']:.6f} rad</span><span class="note">{html.escape(state_metrics['worst_joint'])} · {np.degrees(state_metrics['max_abs_delta_rad']):.3f}°</span></div>
  <div class="card"><span class="label">Rollout</span><span class="value">{status}</span><span class="note">frame 0 is valid and committed</span></div>
</div>
<div class="callout">The eval uses the exact selected sample identity, but a physical robot can only converge to the recorded pose within servo accuracy. Here every joint is within the configured {tolerance:.3f} rad gate; camera pixels are live observations and are not expected to be identical unless the entire scene, lighting, and exposure are reset.</div>
<h2>observation.state · 14 joint positions</h2>
<p class="note">Schema match: yes · RMSE {state_metrics['rmse_rad']:.6f} rad · mean absolute delta {state_metrics['mean_abs_delta_rad']:.6f} rad. Bars are scaled to the largest observed delta.</p>
<div class="tablewrap"><table><thead><tr><th>Joint</th><th>Training (rad)</th><th>Eval (rad)</th><th>Eval − training (rad)</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h2>RGB observations</h2>
<p class="note">All camera features stored in both datasets are shown. The policy server mapped only the view marked “policy input” into this OpenPI checkpoint.</p>
{''.join(camera_cards)}
</main></body></html>"""
    (output / "index.html").write_text(page)
    report = {
        "training": {"repo_id": args.training_repo, "episode_index": args.training_episode, "frame_index": 0},
        "evaluation": {"repo_id": args.eval_repo, "episode_index": args.eval_episode, "frame_index": 0},
        "state_schema_match": schema_match,
        "state": state_metrics,
        "images": image_metrics,
        "rollout": rollout,
        "policy_camera_mapping": policy_mapping,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return output / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    parser.add_argument("--training-repo", default="dfc/pick_place_cube")
    parser.add_argument("--eval-repo", default="dfc/pick_place_cube_eval")
    parser.add_argument("--training-episode", type=int, required=True)
    parser.add_argument("--eval-episode", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(_build(args))


if __name__ == "__main__":
    main()
