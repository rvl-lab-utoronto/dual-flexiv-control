"""What the program server can run: entries, and how each declares its arguments.

An **entry** is one thing an operator can pick for an eval run:

* ``program`` — a ``run(robot)`` file in the package's ``policy/programs/`` or in
  an extra programs folder (``<runtime>/programs/``). Every program is an entry,
  with or without a declaration.
* ``skill`` — a skill-library function declared runnable with ``ENTRY`` in its
  skill file. The server runs it as ``yield from skills.<name>(robot, **arguments)``.
* ``submitted`` — program source handed to the server (by ``dfc_agent``); not
  reviewed, never written into the library.

A file declares entries with a plain dict literal (read with :func:`ast.literal_eval`,
never executed to list it)::

    ENTRY = {
        "jenga_round": {
            "summary": "Find a loose block and take it out",
            "task": "jenga_take_block",       # eval task it is meant for (checked)
            "policy": "stream",               # stream policy config (checked, gives its streams)
            "sides": ["right"],
            "cameras": ["cam/static/left", "cam/static/right"],  # the default
            "parameters_file": "jenga_take_block",  # <runtime>/calibrations/<name>.parameters.json
            "success_status": ["removed"],    # results status that counts as success
            "arguments": {
                "side": {"from": "literal", "value": "right"},
                "calibration": {"from": "parameters", "key": "*"},
                "block_size_m": {"from": "parameters", "key": "block_size_m"},
                "max_attempts": {"type": "int", "default": 4, "min": 1, "max": 8},
            },
        },
    }

An argument comes from a ``literal``, from the parameters file (``key`` is a
dotted path; ``*`` is the whole file), or from the operator (a ``type`` of
``int``, ``float``, ``bool``, ``str`` or ``choice``, with ``default``, ``min``,
``max``, ``unit``, ``choices`` and ``doc``). A program's arguments are written
into ``robot.parameters`` at ``key`` (a dotted path; default: the argument's
name). A skill's are its keyword arguments.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

OPERATOR_TYPES = ("int", "float", "bool", "str", "choice")
SOURCES = ("literal", "parameters")
_NAME = re.compile(r"^[A-Za-z0-9_]+$")


class EntryError(ValueError):
    """A declaration or an operator's arguments are not valid."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _literal_entry(source: str, filename: str):
    """``(ENTRY dict or None, module docstring)`` without executing the file."""
    try:
        tree = ast.parse(source, filename)
    except SyntaxError as exc:
        raise EntryError(f"{filename}: {exc}") from exc
    entry = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "ENTRY"):
            try:
                entry = ast.literal_eval(node.value)
            except ValueError as exc:
                raise EntryError(f"{filename}: ENTRY must be a plain literal dict ({exc})") from exc
            if not isinstance(entry, dict):
                raise EntryError(f"{filename}: ENTRY must be a dict")
    return entry, ast.get_docstring(tree) or ""


def _get(tree, path: str):
    if path == "*":
        return tree
    value = tree
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(path)
        value = value[part]
    return value


def _set(tree: dict, path: str, value) -> None:
    parts = path.split(".")
    node = tree
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        if not isinstance(child, dict):
            raise EntryError(f"cannot set {path}: {part} is not a section of the parameters")
        node = child
    node[parts[-1]] = value


@dataclass
class Argument:
    name: str
    spec: dict

    def __post_init__(self) -> None:
        spec, where = self.spec, f"argument {self.name!r}"
        if not isinstance(spec, dict):
            raise EntryError(f"{where} must be a dict")
        source = spec.get("from")
        if source is not None:
            if source not in SOURCES:
                raise EntryError(f"{where}: 'from' must be one of {SOURCES}")
            if source == "literal" and "value" not in spec:
                raise EntryError(f"{where}: a literal needs 'value'")
            if source == "parameters" and not isinstance(spec.get("key"), str):
                raise EntryError(f"{where}: a parameters argument needs 'key'")
            return
        kind = spec.get("type")
        if kind not in OPERATOR_TYPES:
            raise EntryError(f"{where}: needs 'from' or a 'type' among {OPERATOR_TYPES}")
        if kind == "choice" and not spec.get("choices"):
            raise EntryError(f"{where}: a choice needs 'choices'")
        if "default" in spec:
            self.check(spec["default"])

    @property
    def operator(self) -> bool:
        return "from" not in self.spec

    @property
    def required(self) -> bool:
        return self.operator and "default" not in self.spec

    def check(self, value):
        """``value`` converted to the declared type, or EntryError."""
        spec, kind, where = self.spec, self.spec.get("type"), f"{self.name}"
        try:
            if kind == "bool":
                if not isinstance(value, bool):
                    raise TypeError("expected true or false")
                return value
            if kind == "int":
                if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
                    raise TypeError("expected a whole number")
                value = int(value)
            elif kind == "float":
                if isinstance(value, bool):
                    raise TypeError("expected a number")
                value = float(value)
                if not math.isfinite(value):
                    raise TypeError("expected a finite number")
            elif kind == "str":
                if not isinstance(value, str):
                    raise TypeError("expected text")
            elif kind == "choice":
                if value not in spec["choices"]:
                    raise TypeError(f"expected one of {spec['choices']}")
                return value
        except (TypeError, ValueError) as exc:
            raise EntryError(f"{where}: {exc} (got {value!r})") from None
        if kind in ("int", "float"):
            low, high = spec.get("min"), spec.get("max")
            if (low is not None and value < low) or (high is not None and value > high):
                unit = f" {spec['unit']}" if spec.get("unit") else ""
                raise EntryError(f"{where}: {value}{unit} is outside [{low}, {high}]")
        return value

    def to_json(self) -> dict:
        return {"name": self.name, **copy.deepcopy(self.spec),
                "operator": self.operator, "required": self.required}


@dataclass
class Entry:
    name: str
    kind: str  # program | skill | submitted
    filename: str
    source: str
    summary: str = ""
    doc: str = ""
    task: str | None = None
    policy: str | None = None
    sides: list = field(default_factory=list)
    cameras: list = field(default_factory=list)
    parameters_file: str | None = None
    success_status: list = field(default_factory=list)
    arguments: dict = field(default_factory=dict)
    wants_report: bool = False  # skill entries: the function takes ``report=``

    @classmethod
    def declare(cls, name: str, kind: str, filename: str, source: str, spec: dict | None,
                doc: str = "") -> "Entry":
        spec = dict(spec or {})
        known = {"summary", "task", "policy", "sides", "cameras", "parameters_file",
                 "success_status", "arguments"}
        unknown = sorted(set(spec) - known)
        if unknown:
            raise EntryError(f"entry {name!r}: unknown keys {unknown}")
        if not _NAME.match(name):
            raise EntryError(f"entry name {name!r} must be letters, digits and _")
        arguments = spec.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise EntryError(f"entry {name!r}: arguments must be a dict")
        sides = list(spec.get("sides") or [])
        status = spec.get("success_status") or []
        status = [status] if isinstance(status, str) else list(status)
        entry = cls(
            name=name, kind=kind, filename=filename, source=source,
            summary=str(spec.get("summary") or (doc.strip().splitlines() or [""])[0]),
            doc=doc, task=spec.get("task"), policy=spec.get("policy"), sides=sides,
            cameras=list(spec.get("cameras") or []),
            parameters_file=spec.get("parameters_file"), success_status=status,
            arguments={key: Argument(key, value) for key, value in arguments.items()},
        )
        if kind != "skill":
            for argument in entry.arguments.values():
                if argument.spec.get("from") == "parameters":
                    raise EntryError(f"entry {name!r}: a program reads its parameters itself; "
                                     f"argument {argument.name!r} cannot come from them")
        return entry

    @property
    def source_sha(self) -> str:
        return sha(self.source)

    def to_json(self) -> dict:
        return {
            "name": self.name, "kind": self.kind, "summary": self.summary, "doc": self.doc,
            "task": self.task, "policy": self.policy, "sides": list(self.sides),
            "cameras": list(self.cameras),
            "parameters_file": self.parameters_file, "success_status": list(self.success_status),
            "arguments": [argument.to_json() for argument in self.arguments.values()],
            "source_sha": self.source_sha, "filename": self.filename,
        }

    # -- running it ------------------------------------------------------------

    def resolve(self, given: dict | None, parameters: dict) -> tuple[dict, dict]:
        """``(robot.parameters, operator values)`` for one run, checked.

        ``given`` is what the operator typed; unknown names and out-of-range
        values are refused. A missing one keeps the parameters file's value (for
        a program) or takes its default.
        """
        given = dict(given or {})
        unset = object()
        unknown = sorted(name for name in given
                         if name not in self.arguments or not self.arguments[name].operator)
        if unknown:
            raise EntryError(f"{self.name} takes no operator argument {unknown}")
        values = {}
        for argument in self.arguments.values():
            if not argument.operator:
                continue
            if argument.name in given:
                values[argument.name] = argument.check(given[argument.name])
                continue
            # A program option the operator left alone keeps what the parameters
            # file already says (a calibrated value); the default fills a gap.
            filed = unset
            if self.kind != "skill":
                try:
                    filed = _get(parameters, str(argument.spec.get("key") or argument.name))
                except KeyError:
                    pass
            if filed is not unset:
                values[argument.name] = argument.check(filed)
            elif argument.required:
                raise EntryError(f"{self.name} needs a value for {argument.name}")
            else:
                values[argument.name] = argument.spec["default"]
        program_parameters = copy.deepcopy(parameters)
        if self.kind == "skill":
            call = {}
            for argument in self.arguments.values():
                spec = argument.spec
                if argument.operator:
                    call[argument.name] = values[argument.name]
                elif spec["from"] == "literal":
                    call[argument.name] = copy.deepcopy(spec["value"])
                else:
                    try:
                        call[argument.name] = copy.deepcopy(_get(parameters, spec["key"]))
                    except KeyError:
                        raise EntryError(f"{self.name}: the parameters file has no "
                                         f"{spec['key']!r} (for {argument.name})") from None
            program_parameters["_entry_arguments"] = call
        else:
            for argument in self.arguments.values():
                value = values[argument.name] if argument.operator else copy.deepcopy(argument.spec["value"])
                _set(program_parameters, str(argument.spec.get("key") or argument.name), value)
        return program_parameters, values

    def program(self) -> tuple[str, str]:
        """``(source, filename)`` of the ``run(robot)`` program for this entry."""
        if self.kind != "skill":
            return self.source, self.filename
        report = (f'    arguments.setdefault("report", robot.results.setdefault("{self.name}", {{}}))\n'
                  if self.wants_report else "")
        source = (
            f'"""Run the skill {self.name} as one eval (generated by the program server)."""\n\n\n'
            "def run(robot):\n"
            '    arguments = dict(robot.parameters["_entry_arguments"])\n'
            f"{report}"
            f"    returned = yield from skills.{self.name}(robot, **arguments)\n"
            "    if returned is not None:\n"
            f'        robot.results.setdefault("{self.name}", {{}})["returned"] = returned\n'
        )
        return source, f"<skill entry {self.name}>"

    def judge(self, report: dict) -> bool | None:
        """Success from the run report: the program finished and reported a
        status in ``success_status``. None (the operator judges) without one."""
        if not self.success_status:
            return None
        if report.get("error") or not report.get("finished"):
            return False
        return status_of(report.get("results") or {}) in self.success_status


def status_of(results: dict):
    """A program's status: the first ``results`` section that reports one."""
    for value in results.values():
        if isinstance(value, dict) and "status" in value:
            return value["status"]
    return None


class Catalog:
    """Every entry, loaded from disk (and submissions) at one moment."""

    def __init__(self, entries: dict[str, Entry], skills, problems: list[str]):
        self.entries = entries
        self.skills = skills
        self.problems = problems

    @classmethod
    def load(cls, program_dirs=(), skills_dir=None, submitted: dict | None = None) -> "Catalog":
        """Programs from the package and ``program_dirs``, skill entries from the
        library, and ``submitted`` ``{name: source}``. A file with a bad
        declaration is left out and named in ``problems``."""
        from dual_flexiv_control.policy.code import PROGRAMS_DIR, load_skill_library

        skills = load_skill_library(skills_dir)
        entries: dict[str, Entry] = {}
        problems: list[str] = []

        def add(entry: Entry) -> None:
            if entry.name in entries:
                problems.append(f"{entry.filename}: entry {entry.name!r} is also defined in "
                                f"{entries[entry.name].filename}; kept the first")
                return
            entries[entry.name] = entry

        for directory in [PROGRAMS_DIR, *map(Path, program_dirs)]:
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.py")):
                if path.stem.startswith("_"):
                    continue
                source = path.read_text()
                try:
                    declared, doc = _literal_entry(source, str(path))
                    spec = (declared or {}).get(path.stem)
                    if declared and set(declared) != {path.stem}:
                        raise EntryError(f"{path}: a program's ENTRY has one key, its own name "
                                         f"{path.stem!r}")
                    add(Entry.declare(path.stem, "program", str(path), source, spec, doc))
                except EntryError as exc:
                    problems.append(str(exc))
        for filename, source in sorted(skills.files().items()):
            try:
                declared, _doc = _literal_entry(source, filename)
                for name, spec in (declared or {}).items():
                    function = getattr(skills, name, None)
                    if function is None:
                        raise EntryError(f"{filename}: ENTRY names {name!r}, not a public "
                                         "function of this file")
                    if not inspect.isgeneratorfunction(function):
                        raise EntryError(f"{filename}: skill {name!r} is not a generator; "
                                         "only motion skills can be entries")
                    entry = Entry.declare(name, "skill", filename, source, spec,
                                          inspect.getdoc(function) or "")
                    parameters = inspect.signature(function).parameters
                    missing = [p for p, info in parameters.items()
                               if p not in ("robot", "report") and p not in entry.arguments
                               and info.default is inspect.Parameter.empty]
                    if missing:
                        raise EntryError(f"{filename}: entry {name!r} gives no value for {missing}")
                    extra = [a for a in entry.arguments if a not in parameters]
                    if extra:
                        raise EntryError(f"{filename}: skill {name!r} has no argument {extra}")
                    entry.wants_report = "report" in parameters and "report" not in entry.arguments
                    add(entry)
            except EntryError as exc:
                problems.append(str(exc))
        for name, source in sorted((submitted or {}).items()):
            try:
                declared, doc = _literal_entry(source, f"<submitted {name}>")
                spec = (declared or {}).get(name)
                add(Entry.declare(name, "submitted", f"<submitted {name}>", source, spec, doc))
            except EntryError as exc:
                problems.append(str(exc))
        return cls(entries, skills, problems)

    def get(self, name: str) -> Entry:
        try:
            return self.entries[name]
        except KeyError:
            raise EntryError(f"no entry {name!r}; there are {sorted(self.entries)}") from None

    def to_json(self) -> dict:
        return {"entries": [entry.to_json() for entry in self.entries.values()],
                "skill_library_sha": self.skills.digest(), "problems": list(self.problems)}


def load_parameters(name: str | None, runtime_dir: str | Path) -> tuple[dict, str | None]:
    """``(parameters, path)``: a name in ``<runtime>/calibrations/`` or a path."""
    if not name:
        return {}, None
    text = str(name)
    path = Path(text).expanduser()
    if not (text.endswith(".json") or "/" in text):
        path = Path(runtime_dir) / "calibrations" / f"{text}.parameters.json"
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise EntryError(f"cannot read parameters {path}: {exc}") from None
    if not isinstance(value, dict):
        raise EntryError(f"parameters {path} must be a JSON object")
    return value, str(path)
