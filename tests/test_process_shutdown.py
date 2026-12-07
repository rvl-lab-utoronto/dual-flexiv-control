"""Shutdown must remain cooperative when a signal interrupts event locking."""
from __future__ import annotations

import multiprocessing as mp
import os
import signal

from dual_flexiv_control.process import ProcessNode, run_node


class SignalWhileEventLocked(ProcessNode):
    name = "signal-while-event-locked"

    def __init__(self, cleaned):
        self.cleaned = cleaned

    def run(self, stop_event):
        # A deterministic version of SIGTERM interrupting Event.wait/is_set.
        with stop_event._cond:
            os.kill(os.getpid(), signal.SIGTERM)
        assert stop_event.wait(2.0)

    def cleanup(self):
        self.cleaned.set()


def test_sigterm_during_event_lock_exits_and_cleans_up():
    ctx = mp.get_context("spawn")
    stop, cleaned = ctx.Event(), ctx.Event()
    process = ctx.Process(target=run_node, args=(SignalWhileEventLocked(cleaned), stop))
    process.start()
    try:
        process.join(timeout=5.0)
        assert not process.is_alive(), "SIGTERM deadlocked on the event lock"
        assert process.exitcode == 0
        assert cleaned.is_set()
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=2.0)
