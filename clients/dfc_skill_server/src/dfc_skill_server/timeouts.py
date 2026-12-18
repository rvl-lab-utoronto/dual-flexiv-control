"""Host-side time budgets for continuous rollouts."""

import os
from threading import TIMEOUT_MAX


def timeout_setting(name: str, default: float) -> float:
    try:
        seconds = float(os.environ.get(name, default))
        if 1e-9 <= seconds <= TIMEOUT_MAX:
            return seconds
    except ValueError:
        pass
    raise ValueError(f"{name} must be a finite timeout between 1e-9 and {TIMEOUT_MAX:g} seconds")
