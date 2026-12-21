"""Drop layouts on the simulated table once, with no page and no session.

    ~/dfc-sim/.venv/bin/python -m dfc_sim_world.sample <request.json> <reply.json>

The request holds ``spec`` (as ``world.json``), ``layouts`` (each a list of
block poses in the tabletop frame) and ``picture``. The reply holds one entry
per layout: the resting ``blocks``, a ``report``, and with ``picture`` the left
camera's view as a JPEG file beside the reply. A layout that cannot come to
rest gets ``error`` instead.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    request_path, reply_path = (Path(p) for p in (argv or sys.argv[1:]))
    request = json.loads(request_path.read_text())
    spec = request["spec"]

    from .world import World

    worlds: dict[int, World] = {}
    reply = []
    try:
        for i, layout in enumerate(request["layouts"]):
            world = worlds.get(len(layout))
            if world is None:
                # The scene is compiled for a fixed number of objects.
                world = worlds[len(layout)] = World({**spec, "blocks": layout}, cameras=bool(request.get("picture")),
                                                    device=request.get("device", "auto"))
            try:
                blocks, report = world.settle(layout)
            except ValueError as exc:
                reply.append({"error": str(exc)})
                continue
            entry = {"blocks": blocks, "report": report}
            if request.get("picture"):
                from PIL import Image

                path = reply_path.with_name(f"{reply_path.stem}_{i}.jpg")
                Image.fromarray(world.render(noise=False)["left"]).save(path, quality=88)
                entry["jpeg"] = path.name
            reply.append(entry)
    finally:
        for world in worlds.values():
            world.close()
    reply_path.write_text(json.dumps(reply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
