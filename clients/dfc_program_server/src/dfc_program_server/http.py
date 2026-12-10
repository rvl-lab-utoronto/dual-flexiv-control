"""HTTP and JSON in front of :class:`~.server.ProgramServer`, on localhost only.

No endpoint starts an eval or moves the arm. Errors come back as
``{"error": "..."}`` with 400 (bad request), 404 (unknown path) or 409 (not
possible in the current state).
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .catalog import EntryError
from .server import ProgramServer, Refused

log = logging.getLogger("dfc_program_server.http")

DEFAULT_PORT = 28100
MAX_BODY = 1 << 20


def make_handler(server: ProgramServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet: the dashboard polls status every second
            log.debug("%s %s", self.address_string(), fmt % args)

        def _reply(self, code: int, body) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise EntryError("request too large")
            if not length:
                return {}
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise EntryError("the request body must be a JSON object")
            return value

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            path, query = url.path.rstrip("/") or "/", parse_qs(url.query)
            try:
                if method == "GET" and path == "/status":
                    return self._reply(200, server.status())
                if method == "GET" and path == "/catalog":
                    return self._reply(200, server.catalog.to_json())
                if method == "GET" and path == "/log":
                    since = int((query.get("since") or ["0"])[0])
                    return self._reply(200, {"lines": server.log.since(since)})
                if method == "GET" and path.startswith("/runs/"):
                    return self._reply(200, server.run_report(path[len("/runs/"):]))
                if method == "POST":
                    body = self._body()
                    if path == "/select":
                        return self._reply(200, server.select(
                            str(body.get("entry") or ""), body.get("arguments") or {},
                            body.get("parameters_file") or None, body.get("sides") or None))
                    if path == "/deselect":
                        return self._reply(200, server.deselect())
                    if path == "/preflight":
                        return self._reply(200, server.preflight(full=bool(body.get("full"))))
                    if path == "/cancel":
                        return self._reply(200, server.cancel())
                    if path == "/programs":
                        return self._reply(200, server.submit(str(body.get("name") or ""),
                                                              str(body.get("source") or "")))
                    if path == "/reload":
                        return self._reply(200, server.reload())
                return self._reply(404, {"error": f"no endpoint {method} {path}"})
            except Refused as exc:
                return self._reply(409, {"error": str(exc)})
            except (EntryError, ValueError, json.JSONDecodeError) as exc:
                return self._reply(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - answer, never drop the connection
                log.exception("request failed")
                return self._reply(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):  # noqa: N802
            self._route("GET")

        def do_POST(self):  # noqa: N802
            self._route("POST")

    return Handler


def serve(server: ProgramServer, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
          *, background: bool = False) -> ThreadingHTTPServer:
    """Serve ``server``; with ``background`` in a daemon thread (returned httpd)."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("the program server listens on localhost only")
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    httpd.daemon_threads = True
    if background:
        threading.Thread(target=httpd.serve_forever, name="dfc-program-server-http",
                         daemon=True).start()
    else:
        httpd.serve_forever()
    return httpd
