"""``dfc-program-server``: start the program server (the operator does this)."""

from __future__ import annotations

import argparse
import logging
import os
import signal

from .http import DEFAULT_PORT, serve
from .server import ProgramServer


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir", default=os.environ.get("DFC_RUNTIME_DIR", "runtime"),
                   help="the control service's runtime directory")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--rig", default=None,
                   help="rig config name when no session is running (else the session's rig)")
    p.add_argument("--sides", nargs="+", default=["right"],
                   help="arms an entry drives when it declares none and its parameters name no side")
    p.add_argument("--program-dir", action="append", default=None,
                   help="extra programs folder (default: <runtime>/programs)")
    p.add_argument("--sam3-url", default="http://127.0.0.1:28091")
    p.add_argument("--stereo-url", default="http://127.0.0.1:28092")
    p.add_argument("--stereo-fast-url", default="http://127.0.0.1:28093")
    for tool in ("molmo", "curobo", "cutamp"):
        p.add_argument(f"--{tool}-url", default="", help=f"DFC service URL (default DFC_{tool.upper()}_URL)")
    p.add_argument("--tool-timeout-s", type=float, default=120.0)
    p.add_argument("--rate-hz", type=float, default=100.0, help="rate targets are sent at")
    p.add_argument("--max-joint-vel", type=float, default=1.0,
                   help="joint speed [rad/s] preflight checks against")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = ProgramServer(
        args.runtime_dir, rig=args.rig, sides=args.sides, program_dirs=args.program_dir,
        tools={"sam3_url": args.sam3_url, "stereo_url": args.stereo_url,
               "molmo_url": args.molmo_url, "curobo_url": args.curobo_url, "cutamp_url": args.cutamp_url,
               "stereo_fast_url": args.stereo_fast_url, "tool_timeout_s": args.tool_timeout_s},
        rate_hz=args.rate_hz, max_joint_vel=args.max_joint_vel,
    )
    for problem in server.catalog.problems:
        logging.warning("catalog: %s", problem)
    logging.info("program server on 127.0.0.1:%d, runtime %s, %d entries", args.port,
                 server.runtime_dir, len(server.catalog.entries))
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        serve(server, port=args.port)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
