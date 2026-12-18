"""Small, causal numerical language for batch contact models."""

import ast
import keyword
import re
from operator import itemgetter

import numpy as np

GUIDE = """Write straight-line assignments (name = expression), evaluated in order.
Assign 1–16 outputs exactly once each, named feature_0, feature_1, ... without gaps.
States s0..s7 start at zero per case. Each assignment takes effect immediately and states
persist to the next sample. Other temporaries must be defined before use on each step.
For static models, evaluate once per row with task-specific inputs, omitted signals zero.
For force models, evaluate at each of 16 samples after touch. Read-only signals include
above, slot, center (slot == 0), f0 and f_prev (fixed touch and prior
force in N), x and x_prev (current and previous travel in mm), dx = x - x_prev,
x_max (maximum travel from touch through now), dt = 1/15 and t (seconds since touch).
Use named parameters, numbers, + - * /, unary +/-, single comparisons (< <= == != >= >),
abs/sqrt/exp/log/tanh(a), min/max(a,b), clip(a,lo,hi), where(condition,yes,no).
All arguments evaluate eagerly. Parameters are read-only. Use ASCII identifiers starting
with a letter, max 32 chars. Use up to 32 parameters. Limit the source to
4096 ASCII characters, 48 assignments, 512 syntax nodes, expression
depth 24, literals and parameters within ±1e9, assigned values within ±1e12."""

_INPUTS = {"above", "slot", "center", "f0", "f_prev", "x", "x_prev", "dx", "x_max", "dt", "t"}
_STATES = {f"s{i}" for i in range(8)}
_FEATURES = [f"feature_{i}" for i in range(16)]
_CALLS = {
    "abs": (np.abs, 1), "sqrt": (np.sqrt, 1), "log": (np.log, 1),
    "exp": (np.exp, 1), "tanh": (np.tanh, 1),
    "min": (np.minimum, 2), "max": (np.maximum, 2),
    "clip": (np.clip, 3), "where": (np.where, 3),
}
_ARITH = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
    ast.UAdd: np.positive, ast.USub: np.negative,
}
_COMPARE = {
    ast.Lt: np.less, ast.LtE: np.less_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal,
    ast.GtE: np.greater_equal, ast.Gt: np.greater,
}


def _name(name):
    if (not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,31}", name)
            or keyword.iskeyword(name) or name in _INPUTS or name in _CALLS
            or name.startswith("feature_") or re.fullmatch(r"s[0-9]+", name)):
        raise ValueError(f"invalid or reserved variable name: {name!r}")
    return name


def _number(value):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not -1e9 <= value <= 1e9):
        raise ValueError("expected a finite number within ±1e9")
    return np.float64(value)


def _expression(node, known, depth=1):
    """Build only lookups and calls to a fixed set of elementwise operations."""
    if depth > 24:
        raise ValueError("expression too deep")
    if isinstance(node, ast.Name) and node.id in known:
        return itemgetter(node.id)
    if isinstance(node, ast.Constant):
        value = _number(node.value)
        return lambda env: value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ARITH:
        fn, args = _ARITH[type(node.op)], [node.operand]
    elif isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
        fn, args = _ARITH[type(node.op)], [node.left, node.right]
    elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        fn, args = _COMPARE[type(node.ops[0])], [node.left, node.comparators[0]]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALLS:
        fn, arity = _CALLS[node.func.id]
        if node.keywords or len(node.args) != arity:
            raise ValueError(f"{node.func.id} requires {arity} positional arguments")
        args = node.args
    else:
        raise ValueError(f"unknown name or unsupported expression at line {node.lineno}")
    parts = [_expression(arg, known, depth + 1) for arg in args]
    if isinstance(node, ast.Compare):
        return lambda env: fn(parts[0](env), parts[1](env)).astype(float)
    return lambda env: fn(*(part(env) for part in parts))


class Equation:
    def __init__(self, source: str, parameter_names: list[str]):
        if not isinstance(source, str) or len(source) > 4096 or not source.isascii():
            raise ValueError("expected up to 4096 ASCII characters")
        if not isinstance(parameter_names, list) or len(parameter_names) > 32:
            raise ValueError("expected a list of up to 32 parameter names")
        self._parameters = {_name(name) for name in parameter_names}
        if len(self._parameters) != len(parameter_names):
            raise ValueError("duplicate parameter names")
        try:
            tree = ast.parse(source)
        except (SyntaxError, RecursionError, ValueError) as exc:
            raise ValueError("invalid equation syntax") from exc
        self._nodes = sum(1 for _ in ast.walk(tree))
        if self._nodes > 512 or len(tree.body) > 48:
            raise ValueError("equation too large")
        known = self._parameters | _INPUTS | _STATES
        self._steps = []
        for line in tree.body:
            if (not isinstance(line, ast.Assign) or len(line.targets) != 1
                    or not isinstance(line.targets[0], ast.Name)):
                raise ValueError("only simple assignments are allowed")
            target = line.targets[0].id
            if target in self._parameters or (target in _FEATURES and target in known):
                raise ValueError(f"cannot overwrite {target}")
            if target not in _FEATURES and target not in _STATES:
                _name(target)
            self._steps.append((target, _expression(line.value, known)))
            known.add(target)
        features = [f for f in _FEATURES if f in known]
        self.n_features = len(features)
        if not features or features != _FEATURES[:self.n_features]:
            raise ValueError("expected consecutive features starting at feature_0")

    def _environment(self, parameters, rows, samples):
        if not isinstance(parameters, dict) or parameters.keys() != self._parameters:
            raise ValueError("parameters must match the equation")
        if rows > 65_536 or self._nodes * rows * samples > 100_000_000:
            raise ValueError("batch exceeds equation work limit")
        return {k: _number(v) for k, v in parameters.items()}

    def _step(self, env, out):
        for name, expr in self._steps:
            value = expr(env)
            if not np.all(np.abs(value) <= 1e12):
                raise ValueError(f"invalid or excessive value for {name}")
            env[name] = value
        for j in range(self.n_features):
            out[:, j] = env[_FEATURES[j]]

    def static(self, parameters: dict, signals: dict[str, np.ndarray]) -> np.ndarray:
        """One independent evaluation per row. Omitted input signals and states are zero."""
        if not isinstance(signals, dict) or not signals or not signals.keys() <= _INPUTS:
            raise ValueError("expected a nonempty mapping of known input signals")
        arrays = {k: np.asarray(v) for k, v in signals.items()}
        rows = next(iter(arrays.values())).size
        env = self._environment(parameters, rows, 1)
        if not rows or any(a.shape != (rows,) or a.dtype.kind not in "iufb"
                           or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("expected matching finite signal vectors")
        env.update(dict.fromkeys(_INPUTS | _STATES, 0.0))
        result = np.empty((rows, self.n_features))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                env.update({k: a.astype(float) for k, a in arrays.items()})
                self._step(env, result)
        except ArithmeticError as exc:
            raise ValueError("invalid equation arithmetic") from exc
        return result

    def run(self, parameters: dict[str, float], prefix: np.ndarray, scalars: np.ndarray) -> np.ndarray:
        prefix, scalars = np.asarray(prefix), np.asarray(scalars)
        if (prefix.ndim != 2 or not prefix.size or prefix.shape[1] != 4
                or scalars.shape != (len(prefix), 22)):
            raise ValueError("expected prefix [B,4] and scalars [B,22]")
        base = self._environment(parameters, len(prefix), 16)
        if any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (prefix, scalars)):
            raise ValueError("expected finite real inputs")
        state = dict.fromkeys(_STATES, 0.0)
        out = np.empty((len(prefix), 16, self.n_features))
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                above, slot = scalars[:, :2].astype(float).T
                f_prev, f0 = prefix[:, -2:].astype(float).T
                base.update(above=above, slot=slot, center=(slot == 0).astype(float),
                            f_prev=f_prev, f0=f0, dt=1 / 15)
                travel = scalars[:, 5:].astype(float)
                x_max = travel[:, 0]
                for i, x in enumerate(travel[:, 1:].T):
                    prev = travel[:, i]
                    x_max = np.maximum(x_max, x)
                    env = dict(base, **state, x=x, x_prev=prev, dx=x - prev, x_max=x_max, t=base["dt"] * (i + 1))
                    self._step(env, out[:, i])
                    state = {s: env[s] for s in _STATES}
        except ArithmeticError as exc:
            raise ValueError("invalid equation arithmetic") from exc
        return out
