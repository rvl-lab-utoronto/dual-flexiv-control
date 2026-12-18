"""Serve one perception or planning backend per process: ``python -m ...tools.server --help``."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing.connection import Connection
import json
import logging
import threading

from .transport import MAX_BYTES, ToolError, decode, encode

log = logging.getLogger(__name__)


class ToolServer(ThreadingHTTPServer):
    """``model`` is the one thread every inference runs on (see ``make_server``)."""

    model: ThreadPoolExecutor

    def server_close(self):
        super().server_close()
        self.model.shutdown(wait=False)


def make_server(address: tuple[str, int], tool: str, backend, *, managed=False) -> ToolServer:
    """Serve a standalone model or a managed backend with health and warmup hooks."""
    lock = threading.Lock()
    # Every request gets a new handler thread, and the GPU libraries set
    # themselves up afresh in each thread that uses them: run from the handler,
    # a 25 ms model took 700 ms a call. One long-lived thread runs the model.
    model = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"{tool}-model")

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
            info = {"tool": tool, "ready": True, "version": 1}
            if managed:
                info.update(backend.status())
            self.send_body(200, json.dumps(info).encode())

        def do_POST(self):
            if managed and self.path == "/warmup":
                try:
                    backend.warmup()
                    self.send_body(200, json.dumps(backend.status()).encode())
                except ToolError as exc:
                    self.send_body(409, json.dumps({"error": str(exc)}).encode())
                return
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
                    result = model.submit(backend, arrays, parameters).result()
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

    try:
        server = ToolServer(address, Handler)
    except BaseException:
        model.shutdown(wait=False)
        raise
    server.model = model
    return server


def serve_pipe(fd, tool, backend):
    """A managed child has one private connection. Only send NPZ bytes, never pickles."""
    with Connection(fd) as pipe:
        pipe.send_bytes(b"ready")
        while True:
            try:
                request = pipe.recv_bytes(MAX_BYTES)
            except EOFError:
                return
            try:
                arrays, params = decode(request)
                if params.get("tool") != tool:
                    raise ToolError("wrong backend")
                response = encode(backend(arrays, params), {"tool": tool})
            except (ToolError, ValueError, KeyError, TypeError) as exc:
                response = encode({}, {"error": str(exc)[:1000]})
            except Exception:
                log.exception("%s inference failed", tool)
                # A fatal CUDA error can poison the process. Discard the worker.
                return
            pipe.send_bytes(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", choices=("sam3", "foundationstereo", "foundationstereo_fast", "molmo", "curobo", "cutamp"), required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--robot-model", help="host Rizon JSON generated by scripts/build_rizon_curobo.py")
    parser.add_argument("--molmo-base-url", default="http://127.0.0.1:8122/v1")
    parser.add_argument("--molmo-model", default="allenai/Molmo2-8B")
    parser.add_argument("--repo", help="upstream FoundationStereo or Fast-FoundationStereo checkout")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory-fraction", type=float, help="optional PyTorch allocation limit")
    parser.add_argument("--iters", type=int,
                        help="stereo refinement iterations (default 32; 8 for foundationstereo_fast)")
    parser.add_argument("--max-disp", type=int,
                        help="foundationstereo_fast: largest disparity, in pixels of the scaled image "
                             "(default: the checkpoint's own)")
    parser.add_argument("--scale", type=float, default=1.0,
                        help="foundationstereo_fast: shrink the pair by this factor before matching")
    parser.add_argument("--warmup", metavar="HEIGHTxWIDTH",
                        help="stereo tools: match one blank pair of this size before serving, so "
                             "the first real call does not pay the model's start-up cost")
    parser.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    from .backends import FastFoundationStereoBackend, FoundationStereoBackend, SAM3Backend

    if args.gpu_memory_fraction is not None:
        import torch
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)

    stereo = args.tool.startswith("foundationstereo")
    if (stereo or args.tool == "sam3") and not args.checkpoint:
        parser.error("--checkpoint is required for image segmentation and stereo")
    if stereo and not args.repo:
        parser.error(f"--repo is required for {args.tool}")
    if args.tool == "molmo":
        from .molmo import LocalMolmoBackend, MolmoBackend
        if args.checkpoint:
            backend = LocalMolmoBackend(args.checkpoint, args.device)
        else:
            backend = MolmoBackend(args.molmo_base_url, args.molmo_model)
    elif args.tool in ("curobo", "cutamp"):
        if not args.robot_model:
            parser.error("--robot-model is required for GPU planning")
        from .cuda_backend import CuRoboBackend, CuTAMPBackend
        backend = (CuRoboBackend if args.tool == "curobo" else CuTAMPBackend)(args.robot_model)
    elif args.tool == "sam3":
        backend = SAM3Backend(args.checkpoint, device=args.device)
    elif args.tool == "foundationstereo":
        backend = FoundationStereoBackend(
            args.checkpoint, repo=args.repo, device=args.device, iters=args.iters or 32,
        )
    else:
        backend = FastFoundationStereoBackend(
            args.checkpoint, repo=args.repo, device=args.device, iters=args.iters or 8,
            max_disp=args.max_disp, scale=args.scale,
        )
    if args.warmup:
        if not stereo:
            parser.error("--warmup applies to the stereo tools")
        import numpy as np

        try:
            height, width = (int(value) for value in args.warmup.lower().split("x"))
        except ValueError:
            parser.error("--warmup takes HEIGHTxWIDTH, for example 720x1280")
        blank = np.zeros((height, width, 3), dtype=np.uint8)
    if args.worker_fd is not None:
        if args.warmup:
            backend({"left": blank, "right": blank}, {})
        serve_pipe(args.worker_fd, args.tool, backend)
        return
    with make_server((args.host, args.port), args.tool, backend) as server:
        if args.warmup:
            server.model.submit(backend, {"left": blank, "right": blank}, {}).result()
        log.info("%s ready on %s:%d", args.tool, *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
