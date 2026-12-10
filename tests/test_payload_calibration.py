"""Hardware-free tests for tool-payload calibration from raw wrist F/T readings."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from dual_flexiv_control.base_pose_calibration import STANDARD_GRAVITY_M_S2
from dual_flexiv_control.payload_calibration import DEFAULT_WRIST_OFFSETS_DEG
from dual_flexiv_control.payload_calibration import fit_payload
from dual_flexiv_control.payload_calibration import fit_weight_vector
from dual_flexiv_control.payload_calibration import generate_wrist_calibration_poses
from dual_flexiv_control.payload_calibration import payload_uncertainty
from dual_flexiv_control.payload_calibration import quaternion_wxyz_to_rotation

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "flexiv_payload_calibrate.py"

# A base tilted 45 degrees about X, like the rig: gravity in the RDK world frame.
_DOWN = np.array([0.0, -math.sqrt(0.5), -math.sqrt(0.5)])
_MASS = 1.47
_COM = np.array([-0.004, 0.011, 0.061])
_FORCE_OFFSET = np.array([3.9, 4.5, 4.8])
_MOMENT_OFFSET = np.array([-0.30, 0.20, 0.05])


def _rot(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis].astype(np.float64)


def _wrist_rotation(q: np.ndarray) -> np.ndarray:
    """A stand-in wrist: joints 5, 6, 7 turn the flange about x, y, z."""
    return _rot("x", q[4]) @ _rot("y", q[5]) @ _rot("z", q[6])


def _rotation_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    w = math.sqrt(max(0.0, 1.0 + np.trace(rotation))) / 2.0
    assert w > 1e-3, "test postures stay well away from a half turn"
    return np.array(
        [
            w,
            (rotation[2, 1] - rotation[1, 2]) / (4 * w),
            (rotation[0, 2] - rotation[2, 0]) / (4 * w),
            (rotation[1, 0] - rotation[0, 1]) / (4 * w),
        ]
    )


def _raw_wrench(rotation: np.ndarray, mass: float = _MASS) -> np.ndarray:
    weight_flange = rotation.T @ (mass * STANDARD_GRAVITY_M_S2 * _DOWN)
    return np.concatenate(
        [weight_flange + _FORCE_OFFSET, np.cross(_COM, weight_flange) + _MOMENT_OFFSET]
    )


def _varied_rotations() -> np.ndarray:
    offsets = np.radians(DEFAULT_WRIST_OFFSETS_DEG)
    return np.stack([_wrist_rotation(q) for q in offsets])


def test_quaternion_round_trip_matches_rotation():
    rotation = _rot("x", 0.4) @ _rot("y", -0.7) @ _rot("z", 1.1)
    assert np.allclose(quaternion_wxyz_to_rotation(_rotation_to_wxyz(rotation)), rotation)
    # Not assumed normalised.
    assert np.allclose(
        quaternion_wxyz_to_rotation(3.0 * _rotation_to_wxyz(rotation)), rotation
    )
    with pytest.raises(ValueError):
        quaternion_wxyz_to_rotation(np.zeros(4))


def test_fit_recovers_mass_centre_of_mass_and_sensor_offsets():
    rng = np.random.default_rng(7)
    rotations = _varied_rotations()
    wrenches = np.stack([_raw_wrench(r) for r in rotations])
    wrenches[:, :3] += rng.normal(scale=0.05, size=(len(rotations), 3))
    wrenches[:, 3:] += rng.normal(scale=0.003, size=(len(rotations), 3))

    fit = fit_payload(rotations, wrenches)

    assert fit.mass_kg == pytest.approx(_MASS, abs=0.01)
    assert np.allclose(fit.center_of_mass_flange_m, _COM, atol=0.002)
    assert np.allclose(fit.force_offset_n, _FORCE_OFFSET, atol=0.1)
    assert np.allclose(fit.moment_offset_nm, _MOMENT_OFFSET, atol=0.01)
    # Down is found, not assumed.
    assert np.degrees(np.arccos(fit.gravity_direction_world @ _DOWN)) < 0.5
    assert fit.tilt_span_deg > 60.0
    assert fit.force_condition < 5.0 and fit.moment_condition < 5.0
    assert fit.force_rms_n < 0.15 and fit.moment_rms_nm < 0.01

    uncertainty = payload_uncertainty(rotations, wrenches)
    assert uncertainty.mass_kg < 0.01
    assert np.all(uncertainty.center_of_mass_flange_m < 0.002)
    assert uncertainty.gravity_direction_deg < 0.5


def test_one_touched_posture_does_not_drag_the_estimate():
    rotations = _varied_rotations()
    wrenches = np.stack([_raw_wrench(r) for r in rotations])
    wrenches[5, :3] += np.array([0.0, 6.0, -8.0])  # a hand resting on the tool

    fit = fit_payload(rotations, wrenches)

    assert fit.mass_kg == pytest.approx(_MASS, abs=0.03)
    worst = int(np.argmax(np.linalg.norm(fit.force_residuals_n, axis=1)))
    assert worst == 5


def test_postures_that_never_tilt_cannot_separate_weight_from_offset():
    # Rolling about the vertical tool axis alone: the weight never changes
    # direction in the sensor frame.
    down_aligned = _rot("x", -math.pi / 4)  # flange z along gravity
    rolled = np.stack([down_aligned @ _rot("z", a) for a in np.linspace(-1, 1, 8)])
    with pytest.raises(ValueError, match="rank deficient"):
        fit_payload(rolled, np.stack([_raw_wrench(r) for r in rolled]))

    # A couple of degrees of tilt makes the fit solvable but leaves it no
    # leverage, and it says so: this is what a day of gripper-down logs gives.
    barely = np.stack(
        [
            down_aligned @ _rot("x", math.radians(a)) @ _rot("y", math.radians(b)) @ _rot("z", c)
            for a, b, c in [(0, 0, 0), (2, 0, 0.5), (-2, 0, -0.5), (0, 2, 1.0), (0, -2, -1.0), (1, 1, 0.2)]
        ]
    )
    fit = fit_payload(barely, np.stack([_raw_wrench(r) for r in barely]))
    assert fit.tilt_span_deg < 5.0
    assert fit.force_condition > 20.0


def test_weight_the_controller_removes_is_recovered_from_raw_minus_external():
    rotations = _varied_rotations()
    modelled = 1.294 * STANDARD_GRAVITY_M_S2 * _DOWN
    removed = np.einsum("pji,j->pi", rotations, modelled)
    fit = fit_weight_vector(rotations, removed)
    assert np.allclose(fit.gravity, modelled, atol=1e-6)
    assert np.allclose(fit.channel_bias, 0.0, atol=1e-6)


def test_input_validation():
    rotations = _varied_rotations()
    wrenches = np.stack([_raw_wrench(r) for r in rotations])
    with pytest.raises(ValueError):
        fit_payload(rotations[:3], wrenches[:3])
    with pytest.raises(ValueError):
        fit_payload(rotations, wrenches[:, :5])
    with pytest.raises(ValueError):
        fit_payload(2.0 * rotations, wrenches)
    with pytest.raises(ValueError):
        fit_payload(rotations, np.zeros_like(wrenches))  # nothing mounted, no offsets


def test_default_postures_move_only_the_wrist_and_respect_limits():
    start = np.array([0.55, -0.70, 0.02, 1.87, -0.88, 0.67, 0.0])
    q_min = np.array([-2.79, -2.27, -2.97, -1.87, -2.97, -1.40, -2.97])
    q_max = np.array([2.79, 2.27, 2.97, 2.69, 2.97, 4.54, 2.97])

    poses, scales = generate_wrist_calibration_poses(start, q_min, q_max)

    assert len(poses) == len(DEFAULT_WRIST_OFFSETS_DEG)
    assert np.allclose(poses[:, :4], start[:4])
    assert np.allclose(poses[0], start)
    assert np.all(scales == 1.0)
    margin = math.radians(2.0)
    assert np.all(poses >= q_min + margin) and np.all(poses <= q_max - margin)

    # Near a wrist limit the offsets shrink instead of leaving the range.
    tight_max = q_max.copy()
    tight_max[5] = start[5] + math.radians(20.0)
    poses, scales = generate_wrist_calibration_poses(start, q_min, tight_max)
    assert np.all(poses[:, 5] <= tight_max[5] - margin + 1e-12)
    assert scales.min() < 1.0

    with pytest.raises(ValueError):
        generate_wrist_calibration_poses(start[:6], q_min[:6], q_max[:6])


# ---------------------------------------------------------------------------
# The robot-facing script, driven end to end against a stand-in RDK.


def _load_script():
    spec = importlib.util.spec_from_file_location("flexiv_payload_calibrate", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeToolParams:
    def __init__(self):
        self.mass = 1.294
        self.CoM = [-0.005175, 8.3e-05, 0.057584]
        self.inertia = [0.003, 0.003, 0.001, 0.0, 0.0, 0.0]
        self.tcp_location = [0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0]


class _FakeRdk(types.ModuleType):
    """Just enough of flexivrdk for the calibration flow, with a 1.47 kg payload.

    Like the real controller, it compensates with the values it loaded when the
    tool was selected: ``Tool.Update`` alone changes the stored profile only.
    ``reload_on_switch=False`` stands in for a controller that never reloads.
    """

    def __init__(
        self, *, true_mass: float = _MASS, estop_released: bool = True,
        reload_on_switch: bool = True,
    ):
        super().__init__("flexivrdk")
        rdk = self
        self.calls: list[tuple] = []
        flange = _FakeToolParams()
        flange.mass, flange.CoM = 0.0, [0.0, 0.0, 0.0]
        self.tools = {"Flange": flange, "Flexiv-GN01": _FakeToolParams()}
        self.active_tool = "Flexiv-GN01"
        self.loaded_mass = self.tools["Flexiv-GN01"].mass
        self.Mode = types.SimpleNamespace(
            IDLE="IDLE", NRT_PRIMITIVE_EXECUTION="NRT_PRIMITIVE_EXECUTION"
        )
        self.JPos = lambda q_deg: list(q_deg)
        self.ToolParams = _FakeToolParams

        class Robot:
            def __init__(self, serial, verbose=False):
                self.serial = serial
                self._q = np.array([0.55, -0.70, 0.02, 1.87, -0.88, 0.67, 0.0])
                self._mode = rdk.Mode.IDLE
                self._tick = 0
                self._primitive = ""
                self._ft_zero = np.zeros(6)

            def info(self):
                return types.SimpleNamespace(
                    DoF=7, DoF_e=0, DoF_m=7, model_name="Rizon4s", software_ver="fake",
                    has_FT_sensor=True,
                    q_min=[-2.79, -2.27, -2.97, -1.87, -2.97, -1.40, -2.97],
                    q_max=[2.79, 2.27, 2.97, 2.69, 2.97, 4.54, 2.97],
                )

            def states(self):
                self._tick += 1
                rotation = _wrist_rotation(self._q)
                raw = _raw_wrench(rotation, true_mass)
                modelled = rotation.T @ (rdk.loaded_mass * STANDARD_GRAVITY_M_S2 * _DOWN)
                external_flange = raw[:3] - modelled - self._ft_zero[:3]
                pose = [0.5, 0.0, 0.4, *_rotation_to_wxyz(rotation)]
                return types.SimpleNamespace(
                    timestamp=self._tick,
                    q=self._q.copy(), dq=np.zeros(7),
                    ft_sensor_raw=raw, flange_pose=pose, tcp_pose=pose,
                    ext_wrench_in_tcp=np.concatenate([external_flange, np.zeros(3)]),
                    ext_wrench_in_world=np.concatenate(
                        [rotation @ external_flange, np.zeros(3)]
                    ),
                    tau_ext=np.zeros(7),
                )

            def mode(self):
                return self._mode

            def fault(self):
                return False

            def ClearFault(self):
                return True

            def estop_released(self):
                return estop_released

            def Enable(self):
                rdk.calls.append(("Enable",))

            def operational(self):
                return True

            def SwitchMode(self, mode):
                rdk.calls.append(("SwitchMode", mode))
                self._mode = mode

            def SetVelocityScale(self, scale):
                rdk.calls.append(("SetVelocityScale", scale))

            def ExecutePrimitive(self, name, params, block_until_started=True):
                rdk.calls.append(("ExecutePrimitive", name))
                self._primitive = name
                if name == "MoveJ":
                    self._q = np.radians(np.asarray(params["target"], dtype=np.float64))
                elif name == "ZeroFTSensor":
                    rotation = _wrist_rotation(self._q)
                    modelled = rotation.T @ (rdk.loaded_mass * STANDARD_GRAVITY_M_S2 * _DOWN)
                    self._ft_zero[:3] = _raw_wrench(rotation, true_mass)[:3] - modelled

            def primitive_states(self):
                return {"reachedTarget": 1, "terminated": 1}

            def Stop(self):
                rdk.calls.append(("Stop",))
                self._mode = rdk.Mode.IDLE

        class Tool:
            def __init__(self, robot):
                self._robot = robot

            def name(self):
                return rdk.active_tool

            def list(self):
                return list(rdk.tools)

            def exist(self, name):
                return name in rdk.tools

            def params(self, name=None):
                return rdk.tools[name or rdk.active_tool]

            def Switch(self, name):
                assert self._robot.mode() == rdk.Mode.IDLE, "Tool.Switch needs IDLE"
                rdk.calls.append(("Tool.Switch", name))
                rdk.active_tool = name
                if reload_on_switch:
                    rdk.loaded_mass = rdk.tools[name].mass

            def Update(self, name, params):
                assert self._robot.mode() == rdk.Mode.IDLE, "Tool.Update needs IDLE"
                rdk.calls.append(("Tool.Update", name))
                rdk.tools[name] = params

            def Add(self, name, params):
                assert self._robot.mode() == rdk.Mode.IDLE, "Tool.Add needs IDLE"
                assert name not in rdk.tools
                rdk.calls.append(("Tool.Add", name))
                rdk.tools[name] = params

        self.Robot = Robot
        self.Tool = Tool


_FAST = ["--settle-seconds", "0", "--sample-seconds", "0.2", "--rate", "400"]


@pytest.fixture
def script():
    return _load_script()


def _run(script, monkeypatch, tmp_path, rdk, *extra):
    monkeypatch.setitem(sys.modules, "flexivrdk", rdk)
    out = tmp_path / "run"
    code = script.main(
        ["--serial", "Rizon4s-000000", "--output-dir", str(out), "--yes", *_FAST, *extra]
    )
    return code, out


def test_script_measures_and_reports_without_changing_the_robot(
    script, monkeypatch, tmp_path
):
    rdk = _FakeRdk()
    code, out = _run(script, monkeypatch, tmp_path, rdk)

    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert report["fit"]["mass_kg"] == pytest.approx(_MASS, abs=0.005)
    assert np.allclose(report["fit"]["center_of_mass_flange_m"], _COM, atol=1e-3)
    assert np.allclose(report["fit"]["force_offset_n"], _FORCE_OFFSET, atol=0.05)
    assert report["controller"]["removed_mass_kg"] == pytest.approx(1.294, abs=1e-3)
    assert report["proposed_tool"]["mass_kg"] == pytest.approx(_MASS, abs=0.005)
    # Not identifiable from static postures: carried over unchanged.
    assert report["proposed_tool"]["inertia_kg_m2"] == _FakeToolParams().inertia
    assert report["proposed_tool"]["tcp_location"] == _FakeToolParams().tcp_location
    assert report["quality"]["passed"] is True
    assert report["applied"] is None
    assert (out / "samples.npz").exists()

    names = [call[0] for call in rdk.calls]
    assert "Tool.Update" not in names and "Tool.Add" not in names
    assert ("ExecutePrimitive", "ZeroFTSensor") not in rdk.calls
    assert names[-1] == "Stop"
    assert rdk.tools["Flexiv-GN01"].mass == 1.294


def test_script_apply_updates_the_tool_in_idle_and_can_zero_the_sensor(
    script, monkeypatch, tmp_path
):
    rdk = _FakeRdk()
    code, out = _run(script, monkeypatch, tmp_path, rdk, "--apply", "--zero-ft-sensor")

    assert code == 0
    assert rdk.tools["Flexiv-GN01"].mass == pytest.approx(_MASS, abs=0.005)
    assert np.allclose(rdk.tools["Flexiv-GN01"].CoM, _COM, atol=1e-3)
    assert rdk.tools["Flexiv-GN01"].tcp_location == _FakeToolParams().tcp_location
    report = json.loads((out / "report.json").read_text())
    assert report["applied"]["tool"] == "Flexiv-GN01"
    assert report["applied"]["action"] == "updated"
    assert report["previous_tool"]["mass_kg"] == pytest.approx(1.294)
    # The update alone is not enough: the tool is re-selected so the controller
    # loads it, the rest force moves by the weight of the change, and only then
    # is the sensor zeroed.
    update = rdk.calls.index(("Tool.Update", "Flexiv-GN01"))
    away = rdk.calls.index(("Tool.Switch", "Flange"))
    back = rdk.calls.index(("Tool.Switch", "Flexiv-GN01"))
    zero = rdk.calls.index(("ExecutePrimitive", "ZeroFTSensor"))
    assert update < away < back < zero
    assert rdk.active_tool == "Flexiv-GN01"
    assert rdk.loaded_mass == pytest.approx(_MASS, abs=0.005)
    activation = report["applied"]["activation"]
    assert activation["active"] is True and activation["reselected_via"] == "Flange"
    assert activation["rest_force_shift_n"] == pytest.approx(
        (_MASS - 1.294) * STANDARD_GRAVITY_M_S2, abs=0.05
    )
    assert report["zeroed"]["rest_force_after_n"] < 0.1
    assert rdk.calls[-1] == ("Stop",)


def test_script_apply_as_adds_a_new_profile_and_keeps_the_original(
    script, monkeypatch, tmp_path
):
    rdk = _FakeRdk()
    code, out = _run(script, monkeypatch, tmp_path, rdk, "--apply-as", "Flexiv-GN01-cal")

    assert code == 0
    assert rdk.tools["Flexiv-GN01"].mass == 1.294
    assert rdk.tools["Flexiv-GN01-cal"].mass == pytest.approx(_MASS, abs=0.005)
    applied = json.loads((out / "report.json").read_text())["applied"]
    assert applied["action"] == "added" and applied["activation"] is None
    # The new profile is stored only: the original stays selected and loaded.
    assert rdk.active_tool == "Flexiv-GN01" and rdk.loaded_mass == 1.294
    assert not any(call[0] == "Tool.Switch" for call in rdk.calls)


def test_script_does_not_zero_when_the_controller_ignores_the_new_profile(
    script, monkeypatch, tmp_path
):
    rdk = _FakeRdk(reload_on_switch=False)
    code, out = _run(script, monkeypatch, tmp_path, rdk, "--apply", "--zero-ft-sensor")

    assert code == 3
    report = json.loads((out / "report.json").read_text())
    assert report["applied"]["activation"]["active"] is False
    assert report["applied"]["activation"]["rest_force_shift_n"] < 0.1
    assert report["zeroed"] is None
    assert ("ExecutePrimitive", "ZeroFTSensor") not in rdk.calls
    assert rdk.calls[-1] == ("Stop",)


def test_script_refuses_to_apply_when_the_fit_fails_quality(
    script, monkeypatch, tmp_path
):
    rdk = _FakeRdk()
    # An unreachable tilt requirement stands in for a measurement that cannot be trusted.
    code, out = _run(
        script, monkeypatch, tmp_path, rdk, "--apply", "--min-tilt-span-deg", "179"
    )

    assert code == 2
    assert rdk.tools["Flexiv-GN01"].mass == 1.294
    report = json.loads((out / "report.json").read_text())
    assert report["quality"]["passed"] is False and report["applied"] is None
    assert not any(call[0] == "Tool.Update" for call in rdk.calls)


def test_script_dry_run_and_pressed_estop_do_not_move(script, monkeypatch, tmp_path):
    rdk = _FakeRdk()
    monkeypatch.setitem(sys.modules, "flexivrdk", rdk)
    assert script.main(["--serial", "Rizon4s-000000", "--dry-run"]) == 0
    assert rdk.calls == []

    rdk = _FakeRdk(estop_released=False)
    code, out = _run(script, monkeypatch, tmp_path, rdk)
    assert code == 1
    assert not any(call[0] in {"Enable", "ExecutePrimitive"} for call in rdk.calls)


def test_script_refits_a_saved_run_without_a_robot(script, monkeypatch, tmp_path):
    rdk = _FakeRdk()
    code, out = _run(script, monkeypatch, tmp_path, rdk)
    assert code == 0
    first = json.loads((out / "report.json").read_text())

    monkeypatch.delitem(sys.modules, "flexivrdk")
    assert script.main(["--refit", str(out), *_FAST]) == 0
    again = json.loads((out / "refit.json").read_text())
    assert again["fit"]["mass_kg"] == pytest.approx(first["fit"]["mass_kg"], abs=1e-9)
