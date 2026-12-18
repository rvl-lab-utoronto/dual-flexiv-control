"""Private MCP transport between a coding CLI and a single in-memory training workspace.

The CLI runs this file as a plain Python stdio server. Only the parent process
holds the experiment state, enforces budgets and talks to the container runtime.
"""

import base64
import json
import socket
import socketserver
import sqlite3
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path


def _tool(name, description, args=(), optional=()):
    return {
        "name": name, "description": description,
        "inputSchema": {
            "type": "object", "additionalProperties": False,
            "properties": {arg: {"type": "string"} for arg in (*args, *optional)},
            "required": list(args),
        },
    }


TOOLS = [
    _tool("status", "List the private source files, remaining budgets and best training score."),
    _tool("read_source", "Read an editable Python source file by its basename.", ("filename",)),
    _tool("edit_source", "Write Python text to filename. Omit old to create or overwrite a whole file. "
          "With old, replace that exact unique substring with text. Does not spend a replay.",
          ("filename", "text"), ("old",)),
    _tool("run_experiment", "Run Python against the current source in an isolated worker with training "
          "inputs only. Import the module by name. Set result to a small JSON dict of aggregate "
          "findings. Prints are discarded. Changes are temporary. Costs one experiment.", ("program",)),
    _tool("replay", "Score current edits on the fixed training replay. Saves the exact source. "
          "Costs one attempt even on runtime failure. The host keeps the best valid attempt."),
]

PROJECT_TOOLS = [
    _tool("status", "List project files, replay and experiment budgets, and current digest."),
    _tool("read_source", "Read a project file or read-only trial/skill.py.", ("filename",)),
    _tool("edit_source", "Write a text asset or Python module. With old, replace a unique substring.",
          ("filename", "text"), ("old",)),
    _tool("delete_file", "Remove a file other than simulator.py.", ("filename",)),
    _tool("run_experiment", "Run scratch Python using sim, rig, obs, np. Set result to a small JSON dict.",
          ("program",)),
    _tool("replay", "Run a skill or preview with frozen inputs. Returns diagnostics, not an accuracy score."),
]

_LIMIT = 2 * 1024 * 1024


def _forward(address, params):
    with socket.socket(socket.AF_UNIX) as client:
        client.connect(address)
        client.sendall(json.dumps(params, allow_nan=False).encode() + b"\n")
        with client.makefile("rb") as stream:
            return json.loads(stream.readline(_LIMIT))


def _respond(request, address):
    if not isinstance(request, dict) or "id" not in request:
        return None
    response = {"jsonrpc": "2.0", "id": request["id"]}
    method = request.get("method")
    params = request.get("params", {})
    if method == "initialize":
        result = {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "sysid", "version": "1.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        result = _forward(address, params)
    elif method in ("resources/list", "resources/templates/list", "prompts/list"):
        key = "resourceTemplates" if method == "resources/templates/list" else method.split("/")[0]
        result = {key: []}
    else:
        return {**response, "error": {"code": -32601, "message": "Unknown method"}}
    return {**response, "result": result}


def main(address):
    while line := sys.stdin.buffer.readline(_LIMIT):
        if not line.endswith(b"\n"):
            break
        try:
            response = _respond(json.loads(line), address)
        except (ValueError, OSError, RecursionError, TypeError, AttributeError):
            response = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Bad request"}}
        if response is not None:
            print(json.dumps(response, allow_nan=False), flush=True)


def _call(workspace, request):
    args = request.get("arguments", {})
    name = request.get("name")
    spec = next((tool["inputSchema"] for tool in getattr(workspace, "tools", TOOLS) if tool["name"] == name), None)
    if (spec is None or not isinstance(args, dict) or not args.keys() <= spec["properties"].keys()
            or not set(spec["required"]) <= args.keys() or any(not isinstance(v, str) for v in args.values())):
        raise ValueError("Invalid tool or arguments. Check tools/list.")
    value = workspace.call(name, **args)
    if isinstance(value, bytes):
        if len(value) > (_LIMIT - 1024) * 3 // 4:
            raise ValueError("Image too large for this transport.")
        return value
    return value if isinstance(value, str) else json.dumps(value, allow_nan=False)


@contextmanager
def server(workspace, *, project=False):
    """Serialize all tool calls, including parallel calls by one agent."""
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.request.settimeout(5)
            error = False
            try:
                text = _call(workspace, json.loads(self.rfile.readline(_LIMIT)))
            except (ValueError, TypeError, ArithmeticError, RecursionError, AttributeError) as exc:
                error, text = True, str(exc)[:3000]
            except (OSError, RuntimeError, LookupError, sqlite3.Error):
                # Avoid forwarding host paths, CLI arguments, or other private state.
                error, text = True, "Worker or requested data unavailable"
            content = ({"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(text).decode()}
                       if isinstance(text, bytes) else {"type": "text", "text": text})
            result = {"isError": error, "content": [content]}
            try:
                self.wfile.write(json.dumps(result).encode() + b"\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    with tempfile.TemporaryDirectory(prefix="dfc-mcp-") as temp:
        address = str(Path(temp) / "training.sock")
        with socketserver.UnixStreamServer(address, Handler) as listener:
            thread = threading.Thread(target=listener.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            try:
                command = [sys.executable, "-I", "-B", "-u", str(Path(__file__).resolve()), address]
                if project:
                    command.append("project")
                elif hasattr(workspace, "tools"):
                    # Static tool descriptions only. All episode data stays behind the socket.
                    command.extend(["tools", json.dumps(workspace.tools)])
                yield command
            finally:
                listener.shutdown()
                thread.join()


if __name__ == "__main__":
    if sys.argv[2:] == ["project"]:
        TOOLS = PROJECT_TOOLS
    elif sys.argv[2:3] == ["tools"]:
        TOOLS = json.loads(sys.argv[3])
    main(sys.argv[1])
