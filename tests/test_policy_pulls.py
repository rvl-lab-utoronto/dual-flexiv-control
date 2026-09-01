"""Concurrency tests for background policy-checkpoint transfers."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from dual_flexiv_control.dashboard import policy_pulls


def test_distinct_policy_pulls_run_in_parallel_and_report_progress():
    release = threading.Event()
    first_started = threading.Event()
    second_started = threading.Event()

    def pull(started, checkpoint):
        def run(progress):
            progress(
                SimpleNamespace(
                    transferred_bytes=512,
                    fraction=0.5,
                    rate="2MB/s",
                    elapsed="0:00:01",
                )
            )
            started.set()
            if not release.wait(2):
                raise TimeoutError("test transfer was not released")
            return SimpleNamespace(checkpoint=checkpoint)

        return run

    policy_pulls.start("parallel-first", pull(first_started, "/checkpoints/1000"))
    policy_pulls.start("parallel-second", pull(second_started, "/checkpoints/2000"))
    try:
        assert first_started.wait(1)
        assert second_started.wait(1)
        first = policy_pulls.status("parallel-first")
        second = policy_pulls.status("parallel-second")
        assert first is not None and first.running
        assert second is not None and second.running
        assert first.fraction == second.fraction == 0.5
        assert first.transferred_bytes == second.transferred_bytes == 512
    finally:
        release.set()

    first = policy_pulls.wait("parallel-first", 2)
    second = policy_pulls.wait("parallel-second", 2)
    assert first is not None and first.state == "succeeded"
    assert second is not None and second.state == "succeeded"
    assert first.checkpoint == "/checkpoints/1000"
    assert second.checkpoint == "/checkpoints/2000"


def test_repeated_active_pull_for_same_job_is_deduplicated():
    release = threading.Event()
    started = threading.Event()
    calls = []

    def pull(_progress):
        calls.append(True)
        started.set()
        if not release.wait(2):
            raise TimeoutError("test transfer was not released")
        return SimpleNamespace(checkpoint="/checkpoints/3000")

    first = policy_pulls.start("deduplicated", pull)
    assert started.wait(1)
    second = policy_pulls.start("deduplicated", pull)
    release.set()
    finished = policy_pulls.wait("deduplicated", 2)

    assert first == second
    assert calls == [True]
    assert finished is not None and finished.state == "succeeded"
