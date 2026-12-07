"""Cross-process exclusion between recording and destructive storage mutations."""

from __future__ import annotations

import fcntl
from pathlib import Path


class DatasetLock:
    """Hold a nonblocking lease outside the dataset tree so renames keep it valid."""

    def __init__(self, dataset_path):
        path = Path(dataset_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = (path.parent / f".{path.name}.recording.lock").open("a+")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.close()
            raise RuntimeError(
                f"dataset is busy recording or being edited: {path}"
            ) from exc

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
