#!/usr/bin/env python3
"""A mask for every object of a kind in one picture, by SAM 3.

    ~/dfc-perception/venv/bin/python scripts/block_masks.py start.png out.npz --objects "wooden block"

Writes ``masks`` (one picture-sized mask each) and ``score``. Runs in the perception environment, like
``frame_iou.py``, whose model it uses.
"""

import argparse
import json

import cv2
import numpy as np

import frame_iou

LEAST = .3          # an object half hidden scores low; which masks to believe is for whoever fits blocks to them


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("picture")
    parser.add_argument("out")
    parser.add_argument("--objects", required=True, help="what to find, in a word or two")
    args = parser.parse_args()
    picture = cv2.imread(args.picture)
    if picture is None:
        parser.error(f"no picture at {args.picture}")
    masks, score = frame_iou.Finder(args.objects).each(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB), LEAST)
    np.savez_compressed(args.out, masks=masks, score=score)
    print(json.dumps({"objects": len(masks), "score": np.sort(score)[::-1].round(2).tolist()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
