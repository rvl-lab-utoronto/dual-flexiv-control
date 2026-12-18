"""Equation models run on synthetic signals only."""

import numpy as np
import pytest

from dual_flexiv_control.real2sim.sysid.equations import Equation


def test_batch_causality_and_state():
    equation = Equation("""
s0 = s0 + gain * dx
s7 = s7 + s0
feature_2 = x_max
feature_0 = s0
feature_1 = s7
feature_3 = f0 - f_prev + center + slot + above
feature_4 = t
feature_5 = x - x_prev
feature_6 = dt
""", ["gain"])
    prefix = np.array([[9, 8, 7, 6], [8, 7, 6, 9]])
    scalars = np.zeros((2, 22))
    scalars[:, :2] = [[1, 0], [3, -1]]
    scalars[:, 2:5] = 100  # earlier than touch, ignored by x_max
    scalars[:, 5:] = [10 - np.arange(17), -5 + 2 * np.arange(17)]
    expected = np.diff(scalars[:, 5:])
    result = equation.run({"gain": 0.5}, prefix, scalars)
    assert result.shape == (2, 16, 7)
    np.testing.assert_allclose(result[:, :, 0], (0.5 * expected).cumsum(axis=1))
    np.testing.assert_allclose(result[:, :, 1], result[:, :, 0].cumsum(axis=1))
    np.testing.assert_allclose(result[:, :, 2], np.maximum.accumulate(scalars[:, 5:], axis=1)[:, 1:])
    np.testing.assert_allclose(result[:, :, 3], np.repeat([[1], [5]], 16, axis=1))
    np.testing.assert_allclose(result[0, :, 4], np.arange(1, 17) / 15)
    np.testing.assert_allclose(result[:, :, 5], expected)
    np.testing.assert_allclose(result[:, :, 6], 1 / 15)
    scalars[0, 14:] += 1000
    changed = equation.run({"gain": 0.5}, prefix, scalars)
    np.testing.assert_array_equal(changed[:, :8], result[:, :8])
    np.testing.assert_array_equal(changed[1], result[1])
    assert changed[0, 8, 0] != result[0, 8, 0]


def test_static_model_and_elementwise_functions():
    equation = Equation("""
k = where(center == 1, ratio, 1)
feature_0 = clip(k * f0, 0, 1)
feature_1 = max(0.02, min(abs(-above), 2)) + s0 + x
feature_2 = sqrt(4) + tanh(0) + log(exp(+1))
feature_3 = -(above > 0)
""", ["ratio"])
    signal = {"above": np.array([0, 3]), "center": np.array([True, False]), "f0": np.array([0.6, 0.3])}
    np.testing.assert_allclose(equation.static({"ratio": 2}, signal), [[1, 0.02, 3, 0], [0.3, 2, 3, -1]])


@pytest.mark.parametrize("source", [
    "import math", "while x: pass", "s0 += 1", "x = 3", "gain = 2", "s8 = 2",
    "abs = 2", "a = b = 0", "x[0] = 0", "s0.real = 1", "a = a + 1",
    "a = x[0]", "a = x.real", "a = __import__('os')", "a = [x for x in x]",
    "a = min(1)", "a = exp(x, out=x)", "a = 2**x", "a = True", "a = 1e999",
    "a = 1000000001", "a = 0 < x < 1", "a = lambda: x", "feature_0 = 0", "feature_2 = x",
    "feature_16 = x", "a = (", "a = " + "-" * 24 + "1", "a = 1\n" * 48,
    "a = " + " " * 4096 + "0", ("a = " + " + ".join(["x"] * 10) + "\n") * 20,
])
def test_unsupported_code_and_limits(source):
    with pytest.raises(ValueError):
        Equation(source + "\nfeature_0 = x", ["gain"])


@pytest.mark.parametrize("names", [["s1"], ["slot"], ["gain", "gain"], ["feature_0"], ["min"], ["a.b"]])
def test_bad_names(names):
    with pytest.raises(ValueError):
        Equation("feature_0 = 1", names)


@pytest.mark.parametrize("expr", ["1 / dx", "exp(1000)", "sqrt(-1)", "log(0)", "1e9 * 1e9"])
def test_numerical_failure(expr):
    equation = Equation(f"feature_0 = {expr}", [])
    with pytest.raises(ValueError):
        equation.run({}, np.zeros((1, 4)), np.zeros((1, 22)))


def test_validate_inputs_and_work_limit():
    equation = Equation("feature_0 = gain * x", ["gain"])
    for params in ({}, {"gain": np.inf}, {"gain": True}, {"gain": 1, "x": 2}):
        with pytest.raises(ValueError):
            equation.run(params, np.zeros((1, 4)), np.zeros((1, 22)))
    for invalid in (np.zeros((2, 22)), np.zeros((1, 23)), np.full((1, 22), np.nan)):
        with pytest.raises(ValueError):
            equation.run({"gain": 1}, np.zeros((1, 4)), invalid)
    for signals in ({}, {"gain": [1]}, {"x": [[1]]}, {"slot": [0], "x": [2, 3]}, {"x": [np.inf]}):
        with pytest.raises(ValueError):
            equation.static({"gain": 1}, signals)
    large = Equation("a = x\n" * 47 + "feature_0 = a", [])
    with pytest.raises(ValueError, match="work"):
        large.run({}, np.zeros((30_000, 4)), np.zeros((30_000, 22)))
