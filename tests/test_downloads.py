"""Tests for the Storage-tab streaming download registry."""

from __future__ import annotations

import io
import os
import tarfile
import threading

import pytest

from dual_flexiv_control.dashboard.downloads import DownloadServer
from dual_flexiv_control.dashboard.downloads import _safe_archive_path
from dual_flexiv_control.dashboard.downloads import _safe_filename
from dual_flexiv_control.dashboard.downloads import _write_archive


def test_safe_filename_strips_paths_and_unsafe_characters():
    assert _safe_filename("../../my camera (left).mp4") == "my-camera-left.mp4"
    assert _safe_filename("...") == "download"


def test_register_is_stable_and_never_exposes_the_source_path(tmp_path, monkeypatch):
    video = tmp_path / "private source.mp4"
    video.write_bytes(b"mp4")

    server = object.__new__(DownloadServer)
    server.port = 19092
    server._lock = threading.Lock()
    server._by_token = {}
    server._token_by_file = {}
    monkeypatch.setattr("secrets.token_urlsafe", lambda _n: "opaque-token")

    first = server.register(video, "episode 1.mp4", content_type="video/mp4")
    second = server.register(video, "episode 1.mp4", content_type="video/mp4")

    assert first == second
    assert first.endswith("/download/opaque-token/episode-1.mp4")
    assert str(tmp_path) not in first
    item = server._resolve("opaque-token")
    assert item is not None
    assert item.path == os.path.realpath(video)
    assert item.content_type == "video/mp4"


def test_register_rejects_a_missing_file(tmp_path):
    server = object.__new__(DownloadServer)
    server.port = 19092
    server._lock = threading.Lock()
    server._by_token = {}
    server._token_by_file = {}
    with pytest.raises(FileNotFoundError):
        server.register(tmp_path / "missing.mp4", "missing.mp4")


def _bare_server():
    server = object.__new__(DownloadServer)
    server.port = 19092
    server._lock = threading.Lock()
    server._by_token = {}
    server._token_by_file = {}
    server._token_by_archive = {}
    return server


def test_register_archive_is_stable_and_streams_all_entries(tmp_path, monkeypatch):
    parquet = tmp_path / "private episode.parquet"
    video = tmp_path / "private camera.mp4"
    parquet.write_bytes(b"parquet-data")
    video.write_bytes(b"mp4-data")
    manifest = b'{"episode": 7}\n'
    server = _bare_server()
    monkeypatch.setattr("secrets.token_urlsafe", lambda _n: "episode-token")

    kwargs = {
        "files": {
            "dataset-episode-0007/data/episode.parquet": parquet,
            "dataset-episode-0007/videos/camera.mp4": video,
        },
        "generated_files": {
            "dataset-episode-0007/manifest.json": manifest,
        },
    }
    first = server.register_archive("dataset episode 7.tar.gz", **kwargs)
    second = server.register_archive("dataset episode 7.tar.gz", **kwargs)

    assert first == second
    assert first.endswith("/download/episode-token/dataset-episode-7.tar.gz")
    assert str(tmp_path) not in first
    item = server._resolve("episode-token")
    assert item is not None

    output = io.BytesIO()
    _write_archive(output, item)
    output.seek(0)
    with tarfile.open(fileobj=output, mode="r:gz") as archive:
        assert archive.getnames() == [
            "dataset-episode-0007/data/episode.parquet",
            "dataset-episode-0007/videos/camera.mp4",
            "dataset-episode-0007/manifest.json",
        ]
        assert archive.extractfile(
            "dataset-episode-0007/data/episode.parquet"
        ).read() == b"parquet-data"
        assert archive.extractfile(
            "dataset-episode-0007/manifest.json"
        ).read() == manifest


@pytest.mark.parametrize(
    "name",
    ["/absolute", "../escape", "root/../escape", "root//file", r"root\file"],
)
def test_archive_paths_must_be_safe_relative_posix_paths(name):
    with pytest.raises(ValueError, match="unsafe archive path"):
        _safe_archive_path(name)


def test_register_archive_rejects_missing_sources(tmp_path):
    server = _bare_server()
    with pytest.raises(FileNotFoundError):
        server.register_archive(
            "episode.tar.gz",
            files={"episode/data.parquet": tmp_path / "missing.parquet"},
        )
