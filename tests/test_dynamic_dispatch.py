"""Controller protocol, acknowledgment and expiry checks with a synthetic clock."""

from types import SimpleNamespace

import numpy as np
import pytest

from dual_flexiv_control.control.dynamic import (
    APPLIED, FORCE, JOINT, REQUEST, controller_specs, decode_request, encode_request, validate_profile,
)
from dual_flexiv_control.policy import controller_dispatch
from dual_flexiv_control.policy.client import PolicyUnavailable
from dual_flexiv_control.policy.stream_gateway import StreamGateway, StreamTarget


CONTACT = {"mode": FORCE, "wrench": [0, 0, 2, 0, 0, 0]}
SCALED = {"mode": JOINT, "stiffness_scale": [0.5] * 7}


def test_recorded_nominal_rates_follow_the_two_producers():
    streams = controller_specs("left", 100, arm_rate_hz=200)
    assert streams[REQUEST].rate_hz == 100
    assert streams[APPLIED].rate_hz == 200


@pytest.mark.parametrize("profile", [
    CONTACT, SCALED, {**SCALED, "damping_ratio": 0.3},
    {"mode": FORCE, "axes": [True, True] + [False] * 4, "wrench": [6, -8, 0, 0, 0, 0]},
])
def test_codec_roundtrip(profile):
    normalized = validate_profile(profile)
    assert decode_request(encode_request(7, normalized)) == (7, normalized)


@pytest.mark.parametrize("profile", [
    {"mode": "unknown"}, {**CONTACT, "stiffness_scale": 0.5},
    {**CONTACT, "wrench": [1, 0, 0, 0, 0, 0]}, {**CONTACT, "axes": [True] * 6},
    {**CONTACT, "wrench": [0, 0, float("nan"), 0, 0, 0]},
    {**CONTACT, "axes": [True] * 3 + [False] * 3, "wrench": [7, 8, 0, 0, 0, 0]},
    {**CONTACT, "stiffness": [2000] * 6}, {**SCALED, "stiffness_scale": 1.01},
    {**SCALED, "damping_ratio": 0.81}, {**SCALED, "stiffness_scale": True},
])
def test_invalid_controller_rejected_at_gateway(profile):
    gateway = StreamGateway("", sides=["left"], dof={"left": 7}, dynamic_control=True)
    message = {"t_ns": 2, "q": {"left": [0] * 7}, "controllers": {"left": profile}}
    assert "invalid controller" in gateway._parse(message, 2)


@pytest.fixture
def rig(monkeypatch):
    r = SimpleNamespace(now=1_000_000_000, sent={}, feedback={}, measured=np.full(7, 0.4))
    monkeypatch.setattr(controller_dispatch, "time", SimpleNamespace(monotonic_ns=lambda: r.now))
    layout = SimpleNamespace(sides=["left", "right"],
                             primary_slice={"left": slice(0, 7), "right": slice(8, 15)}.get)
    r.gateway = StreamGateway("", sides=layout.sides, dof=dict(left=7, right=7),
                              max_age_ms=50, dynamic_control=True)
    brain = SimpleNamespace(
        applied_controller=lambda s: r.feedback.get(s, SimpleNamespace(n=0)),
        request_controller=lambda s, row: r.sent.update({s: row.copy()}),
    )
    dispatch = controller_dispatch.ControllerDispatch(brain, layout, r.gateway,
                                                      lambda _: r.measured, 0.01)
    r.dispatch = dispatch

    def ack(side="left"):
        row = np.r_[r.sent[side], np.zeros(7)]
        r.feedback[side] = SimpleNamespace(n=1, newest_t_ns=r.now, newest=row)
        return row

    def tick(profile=None, *, stamp=None):
        target = None
        if profile is not None:
            controllers = {"left": validate_profile(profile)} if profile else {}
            target = StreamTarget(1, {"left": np.zeros(7)}, {}, stamp or r.now, r.now,
                                  controllers=controllers)
        result = dispatch.prepare(np.zeros(16), target)
        dispatch.publish()
        return result

    r.tick, r.ack = tick, ack
    return r


def test_no_wrench_before_ack_or_after_stale_program_row(rig):
    r = rig
    row = r.tick(CONTACT)
    np.testing.assert_array_equal(row[:7], r.measured)
    np.testing.assert_array_equal(row[8:15], 0)
    assert not r.gateway.controllers and not r.sent["left"][22:].any()
    r.now += 20_000_000
    r.ack()
    r.tick(CONTACT, stamp=r.now - 1)
    assert "wrench" not in r.gateway.controllers["left"]
    assert not r.sent["left"][22:].any()
    r.tick(CONTACT)
    assert r.sent["left"][24] == 2
    r.now += 50_000_000
    r.tick()
    assert r.sent["left"][24] == 0
    r.tick(CONTACT)
    r.tick({})
    assert r.sent["left"][24] == 0
    r.now += 200_000_000
    with pytest.raises(PolicyUnavailable, match="stale controller"):
        r.tick()


def test_reentry_stays_bounded_during_another_gain_update(rig):
    r = rig
    r.tick(CONTACT)
    r.ack()
    assert r.tick(SCALED)[0] == 0.4
    r.ack()
    assert r.tick(SCALED)[0] == pytest.approx(0.39)
    assert r.tick(dict(SCALED, damping_ratio=0.6))[0] == pytest.approx(0.38)
    r.ack()
    assert r.tick()[0] == pytest.approx(0.37)
    assert r.sent["left"][0] == 3


def test_reject_unconfirmed_profile_change_and_timeout(rig):
    rig.tick(CONTACT)
    with pytest.raises(PolicyUnavailable, match="before acknowledgement"):
        rig.tick(SCALED)
    rig.now += 3_100_000_000
    with pytest.raises(PolicyUnavailable, match="timed out"):
        rig.tick()


def test_bad_applied_profile_cannot_enable_wrench(rig):
    rig.tick(CONTACT)
    rig.ack()[2] = 10
    with pytest.raises(PolicyUnavailable, match="unexpected applied"):
        rig.tick(CONTACT)
    assert not rig.gateway.controllers
    assert not rig.sent["left"][22:].any()


def test_measured_pose_checked_against_workspace_during_contact(rig):
    rig.gateway.workspace_gate = SimpleNamespace(
        check=lambda q, prev: "outside workspace" if q["left"][0] > 0.3 else None,
    )
    with pytest.raises(PolicyUnavailable, match="outside workspace"):
        rig.tick(CONTACT)
    assert not rig.sent


def test_invalidated_motion_clears_effort_before_deadline(rig):
    rig.tick(CONTACT)
    rig.ack()
    rig.tick(CONTACT)
    assert rig.sent["left"][24] == 2
    rig.dispatch.cancel_wrenches()
    rig.tick()
    assert not rig.sent["left"][22:].any()
