"""``dfc-skill-server``: serve the skill repository on 127.0.0.1 (a boot service)."""

from __future__ import annotations

import argparse
import logging
import os
import signal

from .server import DEFAULT_PORT, SkillServer, serve


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-dir", default=os.environ.get("DFC_RUNTIME_DIR", "runtime"),
                   help="the control service's runtime directory")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--skills-dir", default=None,
                   help="the skill repository's skills directory (default: DFC_SKILLS_DIR, "
                        "else ~/cijntje-skills/skills)")
    p.add_argument("--rig", default=None,
                   help="rig config name when no session is running (else the session's rig)")
    p.add_argument("--sides", nargs="+", default=["right"],
                   help="arms a skill drives when it declares none and its parameters name no side")
    p.add_argument("--sam3-url", default="http://127.0.0.1:28091")
    p.add_argument("--stereo-url", default="http://127.0.0.1:28092")
    p.add_argument("--stereo-fast-url", default="http://127.0.0.1:28093")
    for tool in ("molmo", "curobo", "cutamp"):
        p.add_argument(f"--{tool}-url", default="", help=f"DFC service URL (default DFC_{tool.upper()}_URL)")
    p.add_argument("--tool-timeout-s", type=float, default=120.0)
    p.add_argument("--rate-hz", type=float, default=100.0, help="rate targets are sent at")
    p.add_argument("--max-joint-vel", type=float, default=1.0,
                   help="joint speed [rad/s] offline checks use")
    p.add_argument("--poll-s", type=float, default=2.0,
                   help="how often the repository's HEAD is checked")
    p.add_argument("--worker-image", help="run catalogue loading and skills inside this Docker image")
    p.add_argument("--agent-image", default=os.environ.get("DFC_AGENT_IMAGE"),
                   help="enable Python analysis and checked programs in this local Docker image")
    p.add_argument("--agent-socket", help="path in a private directory, default runtime/agent/agent.sock")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # The catalog and status GETs are answered in the handshake, which websockets
    # logs as "connection rejected (200 OK)" for every poll: keep that out of the log.
    logging.getLogger("websockets.server").setLevel(logging.WARNING)
    server = SkillServer(
        args.runtime_dir, worker_image=args.worker_image, agent_image=args.agent_image,
        agent_socket=args.agent_socket,
        skills_dir=args.skills_dir, rig=args.rig, sides=args.sides,
        tools={"sam3_url": args.sam3_url, "stereo_url": args.stereo_url,
               "molmo_url": args.molmo_url, "curobo_url": args.curobo_url, "cutamp_url": args.cutamp_url,
               "stereo_fast_url": args.stereo_fast_url, "tool_timeout_s": args.tool_timeout_s},
        rate_hz=args.rate_hz, max_joint_vel=args.max_joint_vel, poll_s=args.poll_s,
    )
    logging.info("skill server on 127.0.0.1:%d (websocket + HTTP), library %s, runtime %s",
                 args.port, server.repo, server.runtime_dir)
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
