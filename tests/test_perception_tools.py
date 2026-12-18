"""The perception tool clients, wire format and server, with stand-in models."""

from io import BytesIO
import threading
import time

import numpy as np
import pytest

from dual_flexiv_control.configs import PolicyToolsCfg
from dual_flexiv_control.tools import ToolError, ToolUnavailable, build_tools
from dual_flexiv_control.tools.perception import FastFoundationStereo, FoundationStereo
from dual_flexiv_control.tools.server import make_server
from dual_flexiv_control.tools.transport import decode, encode


class Stereo:
    """Stands in for a stereo model: disparity is the left image's red channel."""

    def __init__(self):
        self.threads = []

    def __call__(self, arrays, parameters):
        self.threads.append(threading.current_thread().name)
        assert arrays["left"].shape == arrays["right"].shape
        return {"disparity": arrays["left"][..., 0].astype(np.float32)}


@pytest.fixture
def served():
    """Start servers for stand-in models; yields a function tool-name -> (url, model)."""
    running = []

    def start(tool, model=None):
        model = model or Stereo()
        server = make_server(("127.0.0.1", 0), tool, model)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        running.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}", model

    yield start
    for server, thread in running:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def pair(width=64, height=48):
    left = np.zeros((height, width, 3), np.uint8)
    left[..., 0] = np.arange(width, dtype=np.uint8)[None, :] // 2     # disparity 0 .. 31 px
    return left, left.copy()


def test_the_fast_stereo_tool_gives_the_same_kind_of_result_as_the_full_one(served):
    left, right = pair()
    results = []
    for tool, client in (("foundationstereo", FoundationStereo), ("foundationstereo_fast", FastFoundationStereo)):
        url, _ = served(tool)
        results.append(client(url)(left, right, focal_length_px=100.0, baseline_m=0.1))
    full, fast = results
    assert np.array_equal(full.disparity, fast.disparity) and fast.disparity.shape == (48, 64)
    assert np.array_equal(full.valid, fast.valid) and not fast.valid[:, 0].any() and fast.valid[:, -1].all()
    # depth = focal length x baseline / disparity, and NaN where there is none.
    assert fast.depth_m[0, 62] == pytest.approx(100.0 * 0.1 / 31)
    assert np.isnan(fast.depth_m[~fast.valid]).all()


def test_each_stereo_tool_only_talks_to_its_own_server(served):
    left, right = pair()
    url, _ = served("foundationstereo")
    with pytest.raises(ToolError, match="this server serves foundationstereo"):
        FastFoundationStereo(url)(left, right)


def test_policy_programs_get_all_tools_and_a_clear_message_for_an_unset_one():
    cfg = PolicyToolsCfg()
    assert cfg.foundationstereo_fast_url == ""
    tools = build_tools(cfg)
    assert tools.names == ("sam3", "foundationstereo", "foundationstereo_fast", "molmo", "curobo", "cutamp")
    with pytest.raises(ToolUnavailable, match="foundationstereo_fast_url"):
        tools.foundationstereo_fast(*pair())


def test_every_call_runs_the_model_on_the_same_thread(served):
    # Handler threads are new for each request; GPU libraries start up again in each
    # thread that uses them, so the model must not run on them.
    url, model = served("foundationstereo_fast")
    tool = FastFoundationStereo(url)
    for _ in range(3):
        tool(*pair())
    assert len(model.threads) == 3 and len(set(model.threads)) == 1
    assert model.threads[0].startswith("foundationstereo_fast-model")


def test_a_second_call_while_the_model_is_working_is_turned_away(served):
    started, release = threading.Event(), threading.Event()

    class Slow(Stereo):
        def __call__(self, arrays, parameters):
            started.set()
            assert release.wait(10)
            return super().__call__(arrays, parameters)

    url, _ = served("foundationstereo_fast", Slow())
    tool = FastFoundationStereo(url)
    outcome = []
    first = threading.Thread(target=lambda: outcome.append(tool(*pair())))
    first.start()
    try:
        assert started.wait(10)
        with pytest.raises(ToolError, match="model is busy"):
            tool(*pair())
        # A caller that is willing to wait gets its turn when the model is free.
        patient = FastFoundationStereo(url)
        patient._endpoint.busy_wait_s = 10.0
        second = threading.Thread(target=lambda: outcome.append(patient(*pair())))
        second.start()
        time.sleep(0.2)
        assert second.is_alive() and not outcome
    finally:
        release.set()
        first.join(timeout=10)
    second.join(timeout=10)
    assert len(outcome) == 2 and all(r.disparity.shape == (48, 64) for r in outcome)


def test_payloads_are_sent_uncompressed_and_older_compressed_ones_still_read():
    left, right = pair(1280, 720)
    data = encode({"left": left, "right": right}, {"tool": "foundationstereo_fast"})
    # Stored: a little larger than the pixels, never the cost of deflating them.
    assert left.nbytes * 2 <= len(data) < left.nbytes * 2 + 4096
    arrays, metadata = decode(data)
    assert np.array_equal(arrays["left"], left) and metadata["tool"] == "foundationstereo_fast"
    buffer = BytesIO()
    np.savez_compressed(buffer, left=left, __metadata__=np.asarray('{"tool": "x", "version": 1}'))
    arrays, metadata = decode(buffer.getvalue())
    assert np.array_equal(arrays["left"], left) and metadata["tool"] == "x"


def test_the_agent_layers_rig_passes_the_fast_stereo_address_through():
    pytest.importorskip("dfc_agent")
    from dfc_agent.rig import Rig

    rig = Rig.from_config("right_wrist", ["right"], stereo_fast_url="http://127.0.0.1:28093")
    assert "foundationstereo_fast" in rig.tools.names
    assert rig.tools.foundationstereo_fast._endpoint.url == "http://127.0.0.1:28093"
