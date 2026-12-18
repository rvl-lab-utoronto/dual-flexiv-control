"""Local LeRobot I/O with projected v3 episode metadata and lazy imports."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path

log = logging.getLogger(__name__)


def load_projected_episodes(local_dir):
    """Read the same non-stats fields as LeRobot's load_episodes, in shard order.

    LeRobot normally builds a Hugging Face dataset of thousands of per-feature
    statistics columns before discarding them. Project at the Parquet scan.
    Full-statistics readers used to reindex and merge datasets are independent.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset

    episode_dir = Path(local_dir) / "meta" / "episodes"
    paths = sorted(episode_dir.glob("*/*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"Provided directory does not contain any parquet file: {episode_dir}"
        )

    started = time.perf_counter()
    with pq.ParquetFile(paths[0]) as first:
        names = first.schema_arrow.names
        columns = [name for name in names if not name.startswith("stats/")]
        table = first.read(columns=columns)

    def read_shard(path):
        with pq.ParquetFile(path) as shard:
            return shard.read(columns=columns)

    # A merged dataset often has just one shard. Appended recordings can have
    # hundreds, so keep the parallel reads used by the recorder on Jeju.
    if len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(16, len(paths) - 1)) as pool:
            table = pa.concat_tables([table, *pool.map(read_shard, paths[1:])])
    episodes = Dataset(table)
    log.info(
        "loaded %d LeRobot episode route(s), %d/%d metadata columns in %.3fs",
        len(episodes), len(columns), len(names), time.perf_counter() - started,
    )
    return episodes


# The environment and LeRobot's imported functions are process-wide. Nesting
# and overlapping dashboard jobs must restore them only on the last exit.
_lock = threading.Lock()
_users = 0
_saved_env = {}
_original_loaders = {}
_local = ContextVar("dfc_local_lerobot", default=False)


def _project_module(module):
    """Intercept a module's imported load_episodes alias for local calls only."""
    if module is None or not hasattr(module, "load_episodes"):
        return
    with _lock:
        if module in _original_loaders:
            return
        original = module.load_episodes

        def load_episodes(local_dir):
            if _local.get():
                return load_projected_episodes(local_dir)
            return original(local_dir)

        _original_loaders[module] = original
        module.load_episodes = load_episodes


@contextlib.contextmanager
def local_lerobot(dataset_class=None):
    """Yield a checked local opener and cover any LeRobot-internal reopens.

    Pass the recorder's dataset class for compatibility with older releases.
    Imports stay lazy so the dashboard can start without the collection extras.
    """
    global _users
    with _lock:
        if _users == 0:
            for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE"):
                _saved_env[key] = os.environ.get(key)
                os.environ[key] = "1"
        _users += 1
    token = _local.set(True)
    try:
        if dataset_class is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            dataset_class = LeRobotDataset
        # LeRobot has both constructor-based and classmethod-based variants.
        # The writer also imports its own alias for batch video finalization.
        for method in (dataset_class.__init__, getattr(dataset_class, "resume", None)):
            namespace = getattr(getattr(method, "__func__", method), "__globals__", {})
            for name in ("LeRobotDatasetMetadata", "DatasetWriter"):
                _project_module(inspect.getmodule(namespace.get(name)))

        def open_dataset(repo_id, *, root):
            # Even the read constructor mkdirs a missing root, which can block
            # the next recording after a move. Reject stale references first.
            info = Path(root) / "meta" / "info.json"
            if not info.is_file():
                raise FileNotFoundError(f"LeRobot dataset {repo_id!r} has no metadata at {info}")
            return dataset_class(repo_id, root=root)

        yield open_dataset
    finally:
        _local.reset(token)
        with _lock:
            _users -= 1
            if _users == 0:
                for module, loader in _original_loaders.items():
                    module.load_episodes = loader
                _original_loaders.clear()
                for key, value in _saved_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                _saved_env.clear()


@contextlib.contextmanager
def local_dataset_tools():
    """Include LeRobot's internal delete, merge and output validation reads."""
    with local_lerobot() as open_dataset:
        from lerobot.datasets import dataset_tools

        _project_module(dataset_tools)
        yield open_dataset, dataset_tools
