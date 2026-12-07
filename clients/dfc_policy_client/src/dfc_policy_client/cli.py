"""``dfc-streams``: list or watch the live streams of a running session.

    dfc-streams ~/dual-flexiv-control/runtime              # every stream, with age
    dfc-streams ~/dual-flexiv-control/runtime right/q      # print one stream live

Read-only: it never connects to the policy socket and cannot move the robot.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from .streams import StreamNotFound
from .streams import Streams


def _list(streams: Streams) -> int:
    names = streams.names()
    if not names:
        print(f"no streams published under {streams.streams_dir}", file=sys.stderr)
        return 1
    width = max(len(n) for n in names)
    print(f"{'stream':<{width}}  {'shape':<16} {'dtype':<8} {'rate':>8}  {'age':>9}")
    for name in names:
        try:
            info = streams.info(name)
            latest = streams.latest(name)
            hz = streams.rate_hz(name)
        except (StreamNotFound, ValueError) as exc:
            print(f"{name:<{width}}  unavailable: {exc}")
            continue
        shape = "x".join(str(x) for x in info.sample_shape)
        rate = "-" if hz is None else f"{hz:.1f} Hz"
        age = "no data" if not latest.n else f"{latest.age_s() * 1e3:.1f} ms"
        print(f"{name:<{width}}  {shape:<16} {info.dtype:<8} {rate:>8}  {age:>9}")
    return 0


def _watch(streams: Streams, name: str, hz: float) -> int:
    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    period = 1.0 / hz
    try:
        while True:
            try:
                latest = streams.latest(name)
            except StreamNotFound as exc:
                print(exc)
            else:
                if not latest.n:
                    print(f"{name}: no data yet")
                elif latest.newest.size > 32:
                    shape = streams.info(name).sample_shape
                    print(f"{name}: frame {shape}, mean {latest.newest.mean():.1f}, "
                          f"age {latest.age_s() * 1e3:.1f} ms")
                else:
                    print(f"{latest.age_s() * 1e3:7.1f} ms  {latest.newest}")
            time.sleep(period)
    except KeyboardInterrupt:
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dfc-streams", description=__doc__.splitlines()[0])
    parser.add_argument(
        "runtime_dir", nargs="?", default=os.environ.get("DFC_RUNTIME_DIR", "runtime"),
        help="the control service's runtime directory (default: $DFC_RUNTIME_DIR or ./runtime)",
    )
    parser.add_argument("stream", nargs="?", help="print this stream's newest sample repeatedly")
    parser.add_argument("--hz", type=float, default=5.0, help="print rate when watching")
    args = parser.parse_args(argv)
    try:
        streams = Streams.open(args.runtime_dir)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    with streams:
        if args.stream:
            return _watch(streams, args.stream, args.hz)
        return _list(streams)


if __name__ == "__main__":
    raise SystemExit(main())
