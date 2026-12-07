"""Recording and destructive Storage mutations exclude each other."""

from types import SimpleNamespace

import pytest

from dual_flexiv_control.collection.dataset_lock import DatasetLock
from dual_flexiv_control.dashboard import storage


def test_second_lease_on_a_dataset_is_refused(tmp_path):
    with DatasetLock(tmp_path / "task" / "ds"):
        with pytest.raises(RuntimeError, match="busy recording"):
            DatasetLock(tmp_path / "task" / "ds")
    DatasetLock(tmp_path / "task" / "ds").close()


def test_storage_delete_refuses_a_dataset_being_recorded(tmp_path):
    path = tmp_path / "task" / "ds"
    path.mkdir(parents=True)
    ds = SimpleNamespace(path=str(path), repo_id="task/ds", num_episodes=2)
    with DatasetLock(path):
        with pytest.raises(RuntimeError, match="busy recording"):
            storage.delete_dataset(ds)
        with pytest.raises(RuntimeError, match="busy recording"):
            storage.delete_episodes(ds, [0])
    assert path.is_dir()
    storage.delete_dataset(ds)
    assert not path.exists()
