"""Compressed append-only disk history for the Plotly Dash viewer."""

from __future__ import annotations

import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..streams.registry import sanitize


_SCHEMA_VERSION = "1"


class PlotHistoryArchive:
    """Persist sampled plot vectors as independently queryable compressed chunks.

    One SQLite file belongs to one shared-memory run. Appends stay in small
    per-series lists until :meth:`flush` writes every list in one transaction.
    The Plotly consumer calls it once per second, keeping both write amplification
    and the amount lost to an abrupt power failure small.
    """

    def __init__(self, root: str | Path, run_id: str) -> None:
        self.run_id = str(run_id)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / f"{sanitize(self.run_id)}.sqlite3"
        self._db = sqlite3.connect(self.path, timeout=10.0, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._create_schema()
        self._pending: dict[str, list[tuple[int, float, np.ndarray]]] = defaultdict(list)
        self._bounds: dict[str, tuple[float, float, int]] = {
            str(key): (float(start), float(end), int(version))
            for key, start, end, version in self._db.execute(
                "SELECT series_key, t_start, t_end, version_end FROM series_state"
            )
        }
        raw_origin = self._metadata("origin_t_ns")
        self.origin_t_ns = int(raw_origin) if raw_origin is not None else None

    def _create_schema(self) -> None:
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                series_key TEXT NOT NULL,
                version_start INTEGER NOT NULL,
                version_end INTEGER NOT NULL,
                t_start REAL NOT NULL,
                t_end REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                dim INTEGER NOT NULL,
                x_blob BLOB NOT NULL,
                y_blob BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chunks_series_time
                ON chunks(series_key, t_end, t_start);
            CREATE TABLE IF NOT EXISTS series_state (
                series_key TEXT PRIMARY KEY,
                t_start REAL NOT NULL,
                t_end REAL NOT NULL,
                version_end INTEGER NOT NULL
            );
            """
        )
        schema = self._metadata("schema_version")
        if schema is not None and schema != _SCHEMA_VERSION:
            raise RuntimeError(
                f"unsupported Plotly history schema {schema!r} in {self.path}"
            )
        stored_run = self._metadata("run_id")
        if stored_run is not None and stored_run != self.run_id:
            raise RuntimeError(
                f"Plotly history {self.path} belongs to run {stored_run!r}"
            )
        self._db.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (("schema_version", _SCHEMA_VERSION), ("run_id", self.run_id)),
        )
        self._db.commit()

    def _metadata(self, key: str) -> str | None:
        row = self._db.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row[0])

    def set_origin(self, t_ns: int) -> int:
        if self.origin_t_ns is None:
            self.origin_t_ns = int(t_ns)
            self._db.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                ("origin_t_ns", str(self.origin_t_ns)),
            )
            self._db.commit()
        return self.origin_t_ns

    def last_version(self, key: str) -> int:
        state = self._bounds.get(key)
        return 0 if state is None else state[2]

    def append(
        self,
        key: str,
        version: int,
        timestamp: float,
        value: np.ndarray,
    ) -> None:
        point = (int(version), float(timestamp), np.asarray(value, dtype=np.float64).copy())
        self._pending[key].append(point)
        state = self._bounds.get(key)
        if state is None:
            self._bounds[key] = (point[1], point[1], point[0])
        else:
            self._bounds[key] = (
                min(state[0], point[1]),
                max(state[1], point[1]),
                max(state[2], point[0]),
            )

    @staticmethod
    def _compressed(array: np.ndarray) -> sqlite3.Binary:
        contiguous = np.ascontiguousarray(array)
        return sqlite3.Binary(zlib.compress(contiguous.tobytes(), level=1))

    def flush(self) -> None:
        rows = []
        flushed_keys = []
        for key, points in self._pending.items():
            if not points:
                continue
            versions = np.asarray([point[0] for point in points], dtype=np.int64)
            x_values = np.asarray([point[1] for point in points], dtype=np.float64)
            y_values = np.stack([point[2] for point in points]).astype(
                np.float64, copy=False
            )
            rows.append((
                key,
                int(versions[0]),
                int(versions[-1]),
                float(x_values.min()),
                float(x_values.max()),
                int(x_values.size),
                int(y_values.shape[1]),
                self._compressed(x_values),
                self._compressed(y_values),
            ))
            flushed_keys.append(key)
        if not rows:
            return
        try:
            self._db.execute("BEGIN")
            self._db.executemany(
                """
                INSERT INTO chunks(
                    series_key, version_start, version_end, t_start, t_end,
                    sample_count, dim, x_blob, y_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._db.executemany(
                """
                INSERT INTO series_state(series_key, t_start, t_end, version_end)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(series_key) DO UPDATE SET
                    t_start = excluded.t_start,
                    t_end = excluded.t_end,
                    version_end = excluded.version_end
                """,
                [
                    (key, *self._bounds[key])
                    for key in flushed_keys
                ],
            )
            self._db.commit()
        except Exception:
            self._db.rollback()
            raise
        for key in flushed_keys:
            self._pending[key].clear()

    def bounds(self, keys: set[str] | None = None) -> dict | None:
        states = [
            state for key, state in self._bounds.items()
            if keys is None or key in keys
        ]
        if not states:
            return None
        return {
            "min": min(state[0] for state in states),
            "max": max(state[1] for state in states),
        }

    def available(self) -> set[str]:
        return set(self._bounds)

    @staticmethod
    def _decoded(blob: bytes, *, shape: tuple[int, ...]) -> np.ndarray:
        return np.frombuffer(zlib.decompress(blob), dtype=np.float64).reshape(shape)

    def window(
        self,
        key: str,
        start: float,
        end: float,
        *,
        max_points: int,
    ) -> list[tuple[int, float, np.ndarray]]:
        points: list[tuple[int, float, np.ndarray]] = []
        rows = self._db.execute(
            """
            SELECT version_start, sample_count, dim, x_blob, y_blob
            FROM chunks
            WHERE series_key = ? AND t_end >= ? AND t_start <= ?
            ORDER BY id
            """,
            (key, float(start), float(end)),
        )
        for version_start, count, dim, x_blob, y_blob in rows:
            count, dim = int(count), int(dim)
            x_values = self._decoded(x_blob, shape=(count,))
            y_values = self._decoded(y_blob, shape=(count, dim))
            selected = np.flatnonzero((x_values >= start) & (x_values <= end))
            points.extend(
                (
                    int(version_start) + int(index),
                    float(x_values[index]),
                    y_values[index].copy(),
                )
                for index in selected
            )
        points.extend(
            point for point in self._pending.get(key, ())
            if start <= point[1] <= end
        )
        points.sort(key=lambda point: point[0])
        if len(points) > max_points:
            indices = np.linspace(0, len(points) - 1, max_points, dtype=np.int64)
            points = [points[int(index)] for index in indices]
        return points

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._db.close()
