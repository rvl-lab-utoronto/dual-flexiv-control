"""Same-user read-only model bridge to an isolated Elements Studio instance.

A filesystem socket works across network namespaces. Only the trusted host
opens this socket. A sandbox worker can send numerical RPCs to its host.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import signal
import threading

from .model_service import ModelService, _exchange
from .models import _links, _result, validate_request


def _path():
    return Path(os.environ.get("DFC_STUDIO_SOCKET", Path.home() / ".cache/dfc/studio/model.sock"))


def _validate(side, request):
    if side not in ("left", "right"):
        raise ValueError("expected left or right Studio model")
    validate_request(request)


def query_studio(side, request):
    """A strict Studio query. No connection to a physical controller or substitute."""
    _validate(side, request)
    try:
        result = _exchange(str(_path()), {"side": side, "request": request})
    except RuntimeError as exc:
        raise RuntimeError(f"Elements Studio: {exc}") from exc
    if request["op"] == "link_names":
        return {"link_names": _links(result.get("link_names"))}
    return {field: _result(field, result.get(field)) for field in request["fields"]}


def model_router(sides, live=None):
    """Bind allowed arms and the default provider on the host, outside the worker."""
    def query(side, request):
        if type(side) is not str or side not in ("left", "right") or side not in sides:
            raise ValueError("model arm is outside this launch")
        if isinstance(request, dict) and request.get("source") == "studio":
            request = request.copy()
            del request["source"]
            return query_studio(side, request)
        if live is None:
            return query_studio(side, request)
        validate_request(request)
        return live(side, request)

    return query


class _Studio:
    def __init__(self, query):
        self._query = query

    def query(self, packet):
        if set(packet) != {"side", "request"}:
            raise ValueError("invalid Studio model message")
        side, request = packet["side"], packet["request"]
        _validate(side, request)
        return self._query(side, request)


@contextmanager
def serve(query):
    """Bind inside a private directory. Only the lock owner may clear a stale socket."""
    path = _path()
    if not path.is_absolute():
        raise ValueError("DFC_STUDIO_SOCKET must be an absolute path")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = path.parent.stat()
    if folder.st_uid != os.getuid() or folder.st_mode & 0o077:
        raise PermissionError("Studio socket directory must be private and owned by this user")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket() and not path.is_symlink():
            path.unlink()
        service = ModelService(None, _Studio(query), address=str(path))
        try:
            path.chmod(0o600)
            yield
        finally:
            service.close()
            path.unlink(missing_ok=True)


def main():
    from .studio_backend import open_studio_models

    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    serial = os.environ.get("DFC_STUDIO_SERIAL")
    with open_studio_models(serial) as query, serve(query):
        print(f"Studio RDK model ready for both arms on {_path()}", flush=True)
        stop.wait()


if __name__ == "__main__":
    main()
