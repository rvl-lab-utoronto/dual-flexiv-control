from types import SimpleNamespace

import numpy as np
import pytest


class _PrefixObserved(Exception):
    pass


def test_rtc_guidance_exposes_previous_actions_to_input_transforms():
    pytest.importorskip("flax")
    from deploy.openpi_dfc.rtc_policy import OpenPITestTimeRTCPolicy

    previous = np.arange(3 * 16, dtype=np.float32).reshape(3, 16)
    calls = 0

    def input_transform(observation):
        nonlocal calls
        calls += 1
        if calls == 2:
            np.testing.assert_array_equal(observation["actions"][:3], previous)
            np.testing.assert_array_equal(observation["actions"][3:], 0.0)
            raise _PrefixObserved
        return {"state": np.zeros(14, dtype=np.float32)}

    wrapped = object.__new__(OpenPITestTimeRTCPolicy)
    object.__setattr__(
        wrapped,
        "policy",
        SimpleNamespace(
            _model=SimpleNamespace(action_horizon=5),
            _input_transform=input_transform,
        ),
    )

    with pytest.raises(_PrefixObserved):
        wrapped._infer_guided({}, previous, inference_delay=0)

    assert calls == 2
