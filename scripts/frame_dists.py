"""DISTS between a recording's video and a film of its simulated replay, frame by frame.

Runs in the image-metric environment, not the rig's (``~/dfc-sim/metrics/.venv``: torch, av and the
DISTS authors' ``dists-pytorch``)::

    python scripts/frame_dists.py real.mp4 sim.mp4 out.npz --first 0 --frames 6447 --every 8

Frame ``i`` of the film (``dfc_sim_world.film``) is scored against frame ``first + i`` of the video.
DISTS (Ding et al., 2020) compares the texture and the structure of VGG features: 0 is identical,
larger is further apart. Pictures are scored at its authors' size, 256 pixels on the short side.

``--shift N`` scores each simulated frame against the real one N frames later instead: a check that
the number notices the wrong moment.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import av
import numpy as np
import torch
import torch.nn.functional as F
from DISTS_pytorch import DISTS

SHORT_SIDE = 256
MEMORY_GB = 4.      # the GPU is shared with the perception servers and the simulator's viewer


def frames(path: str, first: int = 0, every: int = 1):
    """Every ``every``-th RGB picture of a video from its ``first`` frame on."""
    with av.open(path) as file:
        stream = file.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in itertools.islice(file.decode(stream), first, None, every):
            yield frame.to_ndarray(format="rgb24")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("real")
    parser.add_argument("sim")
    parser.add_argument("out")
    parser.add_argument("--first", type=int, required=True, help="the video's frame that the film starts on")
    parser.add_argument("--frames", type=int, help="how many of the film's frames to go through (default: all)")
    parser.add_argument("--every", type=int, default=1, help="score every n-th of them")
    parser.add_argument("--sparse", action="store_true", help="the film holds only the frames to be scored")
    parser.add_argument("--shift", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    torch.cuda.set_per_process_memory_fraction(MEMORY_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    metric = DISTS().cuda().eval()

    def picture(batch):
        x = torch.from_numpy(np.stack(batch)).cuda().permute(0, 3, 1, 2).float() / 255
        height, width = x.shape[2:]
        scale = SHORT_SIDE / min(height, width)
        return F.interpolate(x, size=(round(height * scale), round(width * scale)), mode="bilinear",
                             antialias=True, align_corners=False)

    began, scores = time.perf_counter(), []
    count = None if args.frames is None else len(range(0, args.frames, args.every))
    pairs = itertools.islice(zip(frames(args.sim, 0, 1 if args.sparse else args.every),
                                 frames(args.real, args.first + args.shift, args.every)), count)
    with torch.no_grad():
        while batch := list(itertools.islice(pairs, args.batch)):
            sim, real = zip(*batch)
            scores.append(metric(picture(real), picture(sim)).reshape(-1).cpu().numpy())
    scores = np.concatenate(scores).astype(np.float32)
    np.savez_compressed(args.out, dists=scores)
    print(json.dumps({"frames": len(scores), "mean": round(float(scores.mean()), 4),
                      "min": round(float(scores.min()), 4), "max": round(float(scores.max()), 4),
                      "frames_a_second": round(len(scores) / (time.perf_counter() - began), 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
