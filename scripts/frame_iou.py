"""IoU of an object's masks between a recording's video and a film of its simulated replay.

Runs in the perception environment (``~/dfc-perception/venv``), where SAM 3 is::

    python scripts/frame_iou.py real.mp4 sim.mp4 folder --objects "wooden block" --first 0 --frames 6447 --every 8

SAM 3 finds everything ``--objects`` names in both pictures, the same way, and the frame's score is
the overlap of the two sets of pixels over their union: 1 is every object where it was, 0 is none.
What the arm hides is hidden in both. Frame ``i`` of the film (``dfc_sim_world.film``) goes with frame
``first + i`` of the video; every ``--every``-th is scored.

Writes ``masks_real.npz``, ``masks_sim.npz`` and ``iou.npz`` into ``folder``. The real masks are used
again as long as they are of the same frames and words: they do not change with the simulator.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

CHECKPOINT = Path.home() / "dfc-perception" / "weights" / "sam3" / "sam3.pt"
PICTURE = (720, 1280)
MASK = (360, 640)       # the size masks are kept and compared at
CONFIDENCE = .5         # SAM 3's own
BATCH = 4
MEMORY_GB = 10.         # what the machine's SAM 3 server is allowed too: the GPU is shared


def frames(path: str, first: int, count: int, every: int):
    """Every ``every``-th picture of ``count`` frames of a video from its ``first``."""
    wanted = len(range(0, count, every))
    reader = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-vf", f"select=gte(n\\,{first})*not(mod(n-{first}\\,{every}))",
         "-vsync", "0", "-frames:v", str(wanted), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = PICTURE[0] * PICTURE[1] * 3
    try:
        for index in range(wanted):
            data = reader.stdout.read(size)
            if len(data) != size:
                raise RuntimeError(f"{path} ended after {index} of {wanted} pictures")
            yield np.frombuffer(data, dtype=np.uint8).reshape(*PICTURE, 3)
    finally:
        reader.stdout.close()
        reader.wait()


def _at(raw, size) -> np.ndarray:
    """The model's raw masks at a picture's size."""
    if not len(raw):
        return np.zeros((0, *size), dtype=bool)
    with torch.inference_mode():
        return (torch.nn.functional.interpolate(raw.float()[None], size=tuple(size), mode="bilinear")[0] > 0).cpu().numpy()


class Finder:
    """SAM 3 with one phrase, on several pictures at a time."""

    def __init__(self, words: str) -> None:
        from sam3.model.data_misc import FindStage
        from sam3.model_builder import build_sam3_image_model

        torch.set_float32_matmul_precision("high")
        torch.cuda.set_per_process_memory_fraction(MEMORY_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
        self.model = build_sam3_image_model(checkpoint_path=str(CHECKPOINT), device="cuda", load_from_HF=False).eval()
        self.stage = FindStage
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            self.words = self.model.backbone.forward_text([words], device="cuda")

    def _found(self, pictures: list) -> tuple:
        """What the model finds in each picture, and how sure it is of each: ``(raw masks, scores)``."""
        n = len(pictures)
        resize = torch.nn.functional.interpolate
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.from_numpy(np.stack(pictures)).cuda().permute(0, 3, 1, 2).float() / 255
            x = (resize(x, size=(1008, 1008), mode="bilinear", antialias=True) - .5) / .5
            found = self.model.forward_grounding(
                backbone_out={**self.model.backbone.forward_image(x), **self.words},
                find_input=self.stage(
                    img_ids=torch.arange(n, device="cuda"), text_ids=torch.zeros(n, device="cuda", dtype=torch.long),
                    input_boxes=None, input_boxes_mask=None, input_boxes_label=None, input_points=None,
                    input_points_mask=None),
                geometric_prompt=self.model._get_dummy_prompt(n), find_target=None)
            return found["pred_masks"], (found["pred_logits"].sigmoid().squeeze(-1)
                                         * found["presence_logit_dec"].sigmoid().reshape(n, 1))

    def __call__(self, pictures: list) -> np.ndarray:
        """For each picture, the pixels that belong to any object found."""
        out = np.zeros((len(pictures), *MASK), dtype=bool)
        raw, score = self._found(pictures)
        for i in range(len(pictures)):
            if (sure := score[i] > CONFIDENCE).any():
                out[i] = _at(raw[i][sure], MASK).any(0)
        return out

    def each(self, picture: np.ndarray, least: float) -> tuple:
        """Every object found in one picture with a score of ``least`` or more: masks of the picture's size, scores."""
        raw, score = self._found([picture])
        sure = score[0] >= least
        return _at(raw[0][sure], picture.shape[:2]), score[0][sure].float().cpu().numpy()

    def video(self, path: str, first: int, count: int, every: int) -> np.ndarray:
        out, batch = [], []
        for picture in frames(path, first, count, every):
            batch.append(picture)
            if len(batch) == BATCH:
                out.append(self(batch))
                batch = []
        if batch:
            out.append(self(batch))
        return np.concatenate(out)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per picture; 1 where neither shows the object."""
    both, either = (a & b).sum(axis=(1, 2)), (a | b).sum(axis=(1, 2))
    return np.where(either > 0, both / np.maximum(either, 1), 1.).astype(np.float32)


def load(path: Path, of: dict):
    """Kept masks, if they are of what is asked for, or of the same and more or closer frames."""
    try:
        with np.load(path) as kept:
            had = json.loads(str(kept["of"]))
            same = {**had, "frames": 0, "every": 0} == {**of, "frames": 0, "every": 0}
            if same and had["frames"] >= of["frames"] and of["every"] % had["every"] == 0:
                count = len(range(0, of["frames"], of["every"]))
                return np.unpackbits(kept["masks"][::of["every"] // had["every"]][:count], axis=-1).astype(bool)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def save(path: Path, masks: np.ndarray, of: dict) -> None:
    draft = path.with_suffix(".part.npz")
    np.savez_compressed(draft, masks=np.packbits(masks, axis=-1), of=json.dumps(of, sort_keys=True))
    draft.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("real")
    parser.add_argument("sim")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--objects", required=True, help="what to find, as SAM 3 is told it")
    parser.add_argument("--first", type=int, required=True, help="the video's frame that the film starts on")
    parser.add_argument("--frames", type=int, required=True, help="how many frames to score")
    parser.add_argument("--every", type=int, required=True)
    parser.add_argument("--sparse", action="store_true", help="the film holds only the frames to be scored")
    args = parser.parse_args()

    began, finder = time.perf_counter(), Finder(args.objects)
    asked = {"objects": args.objects, "frames": args.frames, "every": args.every}
    of = {**asked, "video": args.real, "first": args.first}
    real = load(args.folder / "masks_real.npz", of)
    if real is None:
        real = finder.video(args.real, args.first, args.frames, args.every)
        save(args.folder / "masks_real.npz", real, of)
    sim = (finder.video(args.sim, 0, len(range(0, args.frames, args.every)), 1) if args.sparse
           else finder.video(args.sim, 0, args.frames, args.every))
    save(args.folder / "masks_sim.npz", sim, asked)
    scores = iou(real, sim)
    draft = args.folder / "iou.part.npz"
    np.savez_compressed(draft, frame=np.arange(0, args.frames, args.every), iou=scores)
    draft.replace(args.folder / "iou.npz")
    print(json.dumps({"scored": len(scores), "mean": round(float(scores.mean()), 4),
                      "seconds": round(time.perf_counter() - began, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
