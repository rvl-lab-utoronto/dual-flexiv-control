"""Film a recorded run: ``python -m dfc_sim_world.film world.json bodies.npz times.json out.mp4``.

Draws the run a measurement table recorded (``bodies.npz``) as the static camera's left imager would
have seen it, one frame for each of ``times.json``'s ``t`` (seconds into the run) at its ``fps``. No
physics: every body is put where the recording has it. Prints one JSON line: frames, frames a second,
and how many bodies the recording and this world do not share.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

STILL = 5e-5        # metres, and quaternion parts: a twentieth of a pixel


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "bodies", "times", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)

    from .server import Recording
    from .world import World

    spec, times = json.loads(args.world.read_text()), json.loads(args.times.read_text())
    world = World(spec, views=("left",))
    recording = Recording(str(args.bodies), world.body_labels)
    bodies = world.bodies().copy()
    width, height = (int(v) for v in spec["parameters"]["image_size"])
    draft = args.out.with_suffix(".part.mp4")
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(times["fps"]), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-threads", "4",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(draft)], stdin=subprocess.PIPE)
    began, drawn = time.perf_counter(), 0
    try:
        shown, picture = None, None
        for t in times["t"]:
            bodies[recording.into] = recording.at(t)
            if shown is None or np.abs(bodies - shown).max() > STILL:     # else the picture before still holds
                shown, picture = bodies.copy(), world.render(noise=False, bodies=bodies)["left"].tobytes()
                drawn += 1
            encoder.stdin.write(picture)
    finally:
        encoder.stdin.close()
        failed = encoder.wait()
        world.close()
    if failed:
        raise RuntimeError(f"ffmpeg ended with {failed}")
    draft.replace(args.out)
    print(json.dumps({"frames": len(times["t"]), "drawn": drawn, "unmatched": recording.unmatched,
                      "frames_a_second": round(len(times["t"]) / (time.perf_counter() - began), 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
