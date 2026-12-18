"""Read-only model queries routed to the arm process owning the joint stream.

The host derives the endpoint from the trusted q ring's name. Linux abstract
sockets are local to the network namespace and disappear on close. Check peer
UIDs at both ends. No listener, registry or robot handle enters the sandbox.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import socket
import struct
import threading

from .models import NativeModels
from .models import validate_request

log = logging.getLogger(__name__)
_REQUEST_BYTES = 4096
_REPLY_BYTES = 16384
_TIMEOUT_S = 0.5


def _address(q_shm_name: str) -> str:
    if not isinstance(q_shm_name, str) or not q_shm_name.strip("/"):
        raise ValueError("missing joint stream identity")
    key = hashlib.sha256(q_shm_name.removeprefix("/").encode()).hexdigest()
    return f"\0dfc-model-{os.getuid()}-{key}"


def _check_peer(sock: socket.socket) -> None:
    credentials = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII"))
    _, uid, _ = struct.unpack("iII", credentials)
    if uid != os.getuid():
        raise PermissionError("model service requires the same user")


def _encode(message: dict, limit: int) -> bytes:
    data = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > limit:
        raise ValueError("oversized model message")
    return data


def _receive(sock: socket.socket, limit: int) -> dict:
    data = sock.recv(limit + 1)
    if not data or len(data) > limit:
        raise ValueError("missing or oversized model message")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("malformed model message")
    return result


def query_model(q_shm_name: str, request: dict) -> dict:
    """One bounded, side-specific request. Never connect to an RDK device here."""
    validate_request(request)
    return _exchange(_address(q_shm_name), request)


def _exchange(address: str, request: dict) -> dict:
    """Use a trusted host address, never one supplied by a policy."""
    data = _encode(request, _REQUEST_BYTES)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
            sock.settimeout(_TIMEOUT_S)
            sock.connect(address)
            _check_peer(sock)
            sock.sendall(data)
            reply = _receive(sock, _REPLY_BYTES)
    except (OSError, ValueError, RecursionError) as exc:
        raise RuntimeError(f"Flexiv model service unavailable: {exc}") from exc
    if "error" in reply:
        raise RuntimeError(str(reply["error"]))
    if not isinstance(reply.get("result"), dict):
        raise RuntimeError("invalid Flexiv model service response")
    return reply["result"]


class ModelService:
    """One serial responder per arm, independent of the telemetry and control loop."""

    @classmethod
    def start(cls, q_shm_name, backend):
        try:
            return cls(q_shm_name, backend)
        except (OSError, RuntimeError, ValueError):
            log.exception("Flexiv model service unavailable for %s", q_shm_name)
            return None

    def __init__(self, q_shm_name, backend, *, address=None):
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self._listener.bind(_address(q_shm_name) if address is None else address)
            self._listener.listen(4)
            self._thread = threading.Thread(
                target=self._serve, args=(backend,), name="flexiv-model", daemon=True
            )
            self._thread.start()
        except BaseException:
            self._listener.close()
            raise

    def _serve(self, backend) -> None:
        while True:
            try:
                client, _ = self._listener.accept()
            except OSError:
                return  # shutdown
            with client:
                try:
                    _check_peer(client)
                    client.settimeout(0.05)
                    try:
                        request = _receive(client, _REQUEST_BYTES)
                        result = backend.query(request)  # validated again by the owner
                        reply = _encode({"result": result}, _REPLY_BYTES)
                    except Exception as exc:
                        reply = _encode({"error": str(exc)[:500]}, _REPLY_BYTES)
                    client.sendall(reply)
                except OSError:
                    pass  # disconnected, wrong user or timed out

    def close(self) -> None:
        # The RDK model must be released *before* disconnecting or changing tools.
        with contextlib.suppress(OSError):
            self._listener.shutdown(socket.SHUT_RDWR)
        self._thread.join()
        self._listener.close()


@contextlib.contextmanager
def native_model_channel(q_shm_name: str):
    """Keep the public endpoint in the arm process during native control."""
    try:
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    except OSError:
        log.exception("Could not open the native model channel")
        yield None
        return
    with parent, child:
        parent.settimeout(0.4)
        service = ModelService.start(q_shm_name, NativeModels(parent))
        try:
            yield child if service is not None else None
        finally:
            if service is not None:
                service.close()
