"""Stream large dashboard downloads without buffering them in Streamlit.

Episode downloads contain Parquet data plus several finalized MP4 files and can
be hundreds of megabytes. ``st.download_button`` retains its payload in the
Streamlit process while the user is connected, so this process-local HTTP server
builds ``.tar.gz`` episode archives directly onto the response stream.

The server is intentionally read-only:

* callers register exact existing file paths and safe in-archive names;
* public URLs contain an unguessable token, never a filesystem path; and
* the request handler can only resolve tokens already present in that registry.
"""

from __future__ import annotations

import atexit
import hashlib
import io
import logging
import mimetypes
import os
import re
import secrets
import tarfile
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from pathlib import PurePosixPath
from typing import BinaryIO
from typing import Mapping
from urllib.parse import quote
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

DEFAULT_DOWNLOAD_PORT = 9092
_CHUNK_BYTES = 1024 * 1024
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class _PublishedFile:
    path: str
    filename: str
    content_type: str


@dataclass(frozen=True)
class _ArchiveEntry:
    name: str
    path: str | None = None
    data: bytes | None = None


@dataclass(frozen=True)
class _PublishedArchive:
    entries: tuple[_ArchiveEntry, ...]
    filename: str
    content_type: str = "application/gzip"


class _DownloadHTTPServer(ThreadingHTTPServer):
    """Thread-per-download server whose workers cannot hold process shutdown."""

    daemon_threads = True
    allow_reuse_address = True


class DownloadServer:
    """A localhost-addressed, externally-bindable registry of streamed files."""

    def __init__(self, port: int) -> None:
        self.port = int(port)
        self._lock = threading.Lock()
        self._by_token: dict[str, _PublishedFile | _PublishedArchive] = {}
        self._token_by_file: dict[tuple[str, str], str] = {}
        self._token_by_archive: dict[tuple, str] = {}

        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_HEAD(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                self._serve(send_body=False)

            def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
                self._serve(send_body=True)

            def _serve(self, *, send_body: bool) -> None:
                parts = urlsplit(self.path).path.strip("/").split("/")
                token = (
                    parts[1]
                    if len(parts) >= 2 and parts[0] == "download"
                    else ""
                )
                item = owner._resolve(token)
                if item is None:
                    self.send_error(404, "download not found")
                    return
                if isinstance(item, _PublishedArchive):
                    self._serve_archive(item, send_body=send_body)
                    return
                try:
                    size = os.path.getsize(item.path)
                    stream = open(item.path, "rb")
                except OSError:
                    self.send_error(404, "download no longer exists")
                    return

                with stream:
                    self.send_response(200)
                    self.send_header("Content-Type", item.content_type)
                    self.send_header("Content-Length", str(size))
                    self.send_header(
                        "Content-Disposition",
                        f'attachment; filename="{item.filename}"',
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    if not send_body:
                        return
                    try:
                        while chunk := stream.read(_CHUNK_BYTES):
                            self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        # A cancelled browser download is routine, not an app error.
                        pass

            def _serve_archive(
                self, item: _PublishedArchive, *, send_body: bool
            ) -> None:
                # Resolve every source before sending 200: a dataset edited after
                # its link was rendered should fail cleanly as 404, not truncate a
                # seemingly successful archive halfway through.
                if any(
                    entry.path is not None and not os.path.isfile(entry.path)
                    for entry in item.entries
                ):
                    self.send_error(404, "episode files no longer exist")
                    return
                self.send_response(200)
                self.send_header("Content-Type", item.content_type)
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="{item.filename}"',
                )
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                # A streaming tarball has no size until its footer is written.
                # Closing the connection is the HTTP/1.1 body delimiter and avoids
                # buffering the archive merely to calculate Content-Length.
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                if not send_body:
                    return
                try:
                    _write_archive(self.wfile, item)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    # A cancelled browser download is routine, not an app error.
                    pass

            def log_message(self, fmt: str, *args) -> None:
                log.debug("download server: " + fmt, *args)

        # Bind all interfaces so browsers using the dashboard over LAN/Tailscale
        # can reach this port. URLs still use loopback and app._browser_url rewrites
        # that host to the one serving Streamlit.
        self._httpd = _DownloadHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="dfc-download-server",
            daemon=True,
        )
        self._thread.start()

    def register(
        self,
        path: str | os.PathLike[str],
        filename: str,
        *,
        content_type: str | None = None,
    ) -> str:
        """Publish one exact file and return its browser-facing loopback URL."""
        resolved = str(Path(path).resolve(strict=True))
        if not os.path.isfile(resolved):
            raise ValueError(f"download is not a regular file: {resolved}")
        safe_name = _safe_filename(filename)
        key = (resolved, safe_name)
        with self._lock:
            token = self._token_by_file.get(key)
            if token is None:
                token = secrets.token_urlsafe(24)
                item = _PublishedFile(
                    path=resolved,
                    filename=safe_name,
                    content_type=(
                        content_type
                        or mimetypes.guess_type(safe_name)[0]
                        or "application/octet-stream"
                    ),
                )
                self._token_by_file[key] = token
                self._by_token[token] = item
        return (
            f"http://127.0.0.1:{self.port}/download/{token}/"
            f"{quote(safe_name, safe='')}"
        )

    def register_archive(
        self,
        filename: str,
        *,
        files: Mapping[str, str | os.PathLike[str]],
        generated_files: Mapping[str, bytes] | None = None,
    ) -> str:
        """Publish a streamed tar.gz assembled from exact files and byte payloads.

        Mapping keys are POSIX paths inside the archive. Registration validates
        all paths up front and is stable across Streamlit reruns while the source
        file identities and generated content remain unchanged.
        """
        safe_name = _safe_filename(filename)
        if not safe_name.endswith(".tar.gz"):
            safe_name += ".tar.gz"

        entries = []
        key_parts = []
        names = set()
        for archive_name, source in files.items():
            name = _safe_archive_path(archive_name)
            if name in names:
                raise ValueError(f"duplicate archive path: {name}")
            names.add(name)
            resolved = str(Path(source).resolve(strict=True))
            if not os.path.isfile(resolved):
                raise ValueError(f"download is not a regular file: {resolved}")
            stat = os.stat(resolved)
            entries.append(_ArchiveEntry(name=name, path=resolved))
            key_parts.append((name, resolved, stat.st_size, stat.st_mtime_ns))

        generated_key = []
        for archive_name, raw in (generated_files or {}).items():
            name = _safe_archive_path(archive_name)
            if name in names:
                raise ValueError(f"duplicate archive path: {name}")
            names.add(name)
            data = bytes(raw)
            entries.append(_ArchiveEntry(name=name, data=data))
            generated_key.append((name, hashlib.sha256(data).digest()))
        if not entries:
            raise ValueError("an archive must contain at least one entry")

        key = (safe_name, tuple(key_parts), tuple(generated_key))
        with self._lock:
            token = self._token_by_archive.get(key)
            if token is None:
                token = secrets.token_urlsafe(24)
                self._token_by_archive[key] = token
                self._by_token[token] = _PublishedArchive(
                    entries=tuple(entries), filename=safe_name
                )
        return (
            f"http://127.0.0.1:{self.port}/download/{token}/"
            f"{quote(safe_name, safe='')}"
        )

    def _resolve(self, token: str) -> _PublishedFile | _PublishedArchive | None:
        with self._lock:
            return self._by_token.get(token)

    def close(self) -> None:
        """Stop accepting downloads and release the port."""
        self._httpd.shutdown()
        self._httpd.server_close()


def _safe_filename(filename: str) -> str:
    """One portable ASCII filename suitable for Content-Disposition."""
    name = Path(str(filename)).name
    name = _SAFE_NAME_RE.sub("-", name).strip(".-")
    name = re.sub(r"-+\.", ".", name)
    return name or "download"


def _safe_archive_path(value: str) -> str:
    """Validate a relative POSIX archive path without silently rewriting it."""
    raw = str(value)
    path = PurePosixPath(raw)
    if (
        path.is_absolute()
        or not path.parts
        or any(part in ("", ".", "..") for part in raw.split("/"))
        or "\\" in raw
    ):
        raise ValueError(f"unsafe archive path: {value!r}")
    return path.as_posix()


def _write_archive(stream: BinaryIO, item: _PublishedArchive) -> None:
    """Write one deterministic-metadata tar.gz directly to ``stream``."""

    def normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""
        info.mtime = 0
        info.mode = 0o644
        return info

    with tarfile.open(fileobj=stream, mode="w|gz", compresslevel=1) as archive:
        for entry in item.entries:
            if entry.path is not None:
                archive.add(
                    entry.path,
                    arcname=entry.name,
                    recursive=False,
                    filter=normalize,
                )
                continue
            data = entry.data or b""
            info = normalize(tarfile.TarInfo(entry.name))
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


_LOCK = threading.Lock()
_SERVER: DownloadServer | None = None


def port_from_env() -> int:
    """Download port, honoring ``DFC_DOWNLOAD_PORT``."""
    return int(os.environ.get("DFC_DOWNLOAD_PORT", DEFAULT_DOWNLOAD_PORT))


def start_server(port: int | None = None) -> DownloadServer:
    """Start the process-global download server once and return it."""
    global _SERVER
    with _LOCK:
        wanted = int(port if port is not None else port_from_env())
        if _SERVER is not None:
            if _SERVER.port != wanted:
                raise RuntimeError(
                    f"download server already uses port {_SERVER.port}, not {wanted}"
                )
            return _SERVER
        _SERVER = DownloadServer(wanted)
        atexit.register(_SERVER.close)
        return _SERVER
