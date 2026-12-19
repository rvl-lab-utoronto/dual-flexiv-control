"""A spawned arm or camera node must not start a thread per core at import."""
import multiprocessing as mp
import os

from dual_flexiv_control import session

# Exit code: the child's thread count after importing numpy and scipy's BLAS.
_CHILD = "import os, sys, numpy, scipy.linalg; sys.exit(len(os.listdir('/proc/self/task')))"


def _threads(env):
    proc = mp.get_context("spawn").Process(target=exec, args=(_CHILD,))
    session._start(proc, env)
    proc.join(60)
    return proc.exitcode


def test_node_spawn_is_single_threaded_and_leaves_the_daemon_environment_alone(monkeypatch):
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert _threads(session._NODE_SPAWN_ENV) == 1
    assert "OPENBLAS_NUM_THREADS" not in os.environ


def test_operator_setting_wins(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    assert _threads(session._NODE_SPAWN_ENV) > 1
    assert os.environ["OPENBLAS_NUM_THREADS"] == "3"
