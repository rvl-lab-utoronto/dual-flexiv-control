"""Serve one perception model per process: ``python -m ...tools.server --help``."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import threading

from .transport import MAX_BYTES, ToolError, decode, encode

log = logging.getLogger(__name__)


def make_server(address: tuple[str, int], tool: str, backend) -> ThreadingHTTPServer:
    """Create a server with an already-loaded model (also usable in integration tests)."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(60)

        def log_message(self, fmt, *args):
            log.info(fmt, *args)

        def send_body(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            self.send_body(200, json.dumps({"tool": tool, "ready": True, "version": 1}).encode())

        def do_POST(self):
            if self.path != "/infer":
                self.send_error(404)
                return
            try:
                if self.headers.get("Content-Type") != "application/x-npz":
                    raise ToolError("expected Content-Type: application/x-npz")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BYTES:
                    raise ToolError("invalid or excessive Content-Length")
                arrays, parameters = decode(self.rfile.read(length))
                if parameters.get("tool") != tool:
                    raise ToolError(f"this server serves {tool}")
                # Model processors have mutable state. Reject overlapping calls
                # instead of accumulating a stale queue of camera frames.
                if not lock.acquire(blocking=False):
                    self.send_body(503, b'{"error":"model is busy"}')
                    return
                try:
                    result = backend(arrays, parameters)
                finally:
                    lock.release()
                payload = encode(result, {"tool": tool})
            except (ToolError, ValueError, KeyError, TypeError) as exc:
                self.send_body(400, json.dumps({"error": str(exc)}).encode())
                return
            except Exception:
                log.exception("%s inference failed", tool)
                self.send_body(500, b'{"error":"model inference failed; see server log"}')
                return
            self.send_body(200, payload, "application/x-npz")

    return ThreadingHTTPServer(address, Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", choices=("sam3", "foundationstereo"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--repo", help="upstream FoundationStereo checkout")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iters", type=int, default=32, help="FoundationStereo refinement iterations")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    from .backends import FoundationStereoBackend, SAM3Backend

    if args.tool == "sam3":
        backend = SAM3Backend(args.checkpoint, device=args.device)
    else:
        if not args.repo:
            parser.error("--repo is required for FoundationStereo")
        backend = FoundationStereoBackend(
            args.checkpoint, repo=args.repo, device=args.device, iters=args.iters,
        )
    with make_server((args.host, args.port), args.tool, backend) as server:
        log.info("%s ready on %s:%d", args.tool, *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
