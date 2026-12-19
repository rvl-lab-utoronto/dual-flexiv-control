"""What the skill server offers: the launchable behaviours of one library commit.

A **behaviour** is a public skill function that takes ``robot`` first and
yields joint targets. It is launchable when its file lists it in ``LAUNCH``, a
plain dict literal read with :func:`ast.literal_eval` (never executed to list)::

    LAUNCH = {
        "wooden_jenga": {
            "summary": "Feel every reachable block, then take the loosest out",
            "task": "wooden_jenga",            # optional: home pose and dataset
            "sides": ["right"],
            "parameters_file": "jenga_take_block",  # <runtime>/calibrations/<name>.parameters.json
            "cameras": ["static/left", "static/depth", "wrist_right/color"],
            "rate_hz": {"static/depth": 10.0},  # optional: a depth faster than the rig's
            "success_status": ["removed"],     # results status that counts as success
            "arguments": {
                "calibration": {"from": "parameters", "key": "*"},
                "side": {"from": "literal", "value": "right"},
                "poke_only": {"type": "bool", "default": False},
            },
        },
    }

An argument comes from a ``literal``, from the parameters file (``key`` is a
dotted path; ``*`` is the whole file), or from the operator (a ``type`` of
``int``, ``float``, ``bool``, ``str`` or ``choice``, with ``default``, ``min``,
``max``, ``unit``, ``choices`` and ``doc``). The server runs a behaviour as
``yield from skills.<name>(robot, **arguments)``.

``cameras`` lists every view the behaviour looks through, as
``<camera>/<view>`` (default: ``static/left`` and ``static/right``), and is the
only place it says so:

- an image view (``static/left``, ``wrist_right/color``) is in every
  observation, read as ``robot.camera("<camera>_<view>")``;
- ``<camera>/depth`` is the rig's metric depth of that camera, read as
  ``robot.stream("<camera>_depth")``. How it is made (stereo pair, model,
  server, calibration) is the rig config's ``depth.<camera>``, never the
  skill's; the control service starts or keeps that producer for the run, at
  ``rate_hz[view]`` when given, else the rig's rate.

A behaviour whose code (its own function and every library function it calls)
passes a literal name to ``robot.camera``, ``robot.stream`` or
``robot.stream_age`` that its ``cameras`` do not cover is refused.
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
DEFAULT_CAMERAS = ("static/left", "static/right")
DEPTH_VIEW = "depth"
#: Stream names skills written before views were declared read; each stands for
#: the depth view it names. Keep until no skill reads them.
LEGACY_STREAMS = {"wrist_depth": "wrist_right/depth"}
_NAME = re.compile(r"^[A-Za-z0-9_]+$")
_VIEW = re.compile(r"^[a-z][a-z0-9_]*/[a-z][a-z0-9_]*$")
_KNOWN = {"summary", "task", "sides", "cameras", "rate_hz", "parameters_file",
          "success_status", "arguments", "rollout_group", "declaration"}


class EntryError(ValueError):
    """A declaration or an operator's arguments are not valid."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def literal_launch(source: str, filename: str) -> dict | None:
    """The file's ``LAUNCH`` dict, or None, without executing the file."""
    try:
        tree = ast.parse(source, filename)
    except SyntaxError as exc:
        raise EntryError(f"{filename}: {exc}") from exc
    launch = None
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "LAUNCH"):
            try:
                launch = ast.literal_eval(node.value)
            except ValueError as exc:
                raise EntryError(f"{filename}: LAUNCH must be a plain literal dict ({exc})") from exc
            if not isinstance(launch, dict):
                raise EntryError(f"{filename}: LAUNCH must be a dict")
    return launch


def _get(tree, path: str):
    if path == "*":
        return tree
    value = tree
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            raise KeyError(path)
        value = value[part]
    return value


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
    """One launchable behaviour and its contract."""

    name: str
    filename: str
    source: str
    summary: str = ""
    doc: str = ""
    task: str | None = None
    sides: list = field(default_factory=list)
    cameras: list = field(default_factory=list)
    rate_hz: dict = field(default_factory=dict)
    parameters_file: str | None = None
    success_status: list = field(default_factory=list)
    arguments: dict = field(default_factory=dict)
    signature: str = ""
    rollout_group: str | None = None
    declaration: dict | None = None

    @classmethod
    def profile(cls, name: str, filename: str, spec: dict) -> "Entry":
        """Describe the task and its resources without requiring executable code."""
        if not isinstance(spec, dict):
            raise EntryError(f"{filename}: LAUNCH[{name!r}] must be a dict")
        if "streams" in spec:
            raise EntryError(f"{filename}: {name}: 'streams' is gone: list the depth it reads "
                             "as '<camera>/depth' under cameras (the rig config says how depth "
                             "is made), with an optional rate_hz")
        unknown = sorted(set(spec) - _KNOWN)
        if unknown:
            raise EntryError(f"{filename}: {name}: unknown keys {unknown}")
        if not _NAME.match(name):
            raise EntryError(f"{filename}: {name!r} must be letters, digits and _")
        arguments = spec.get("arguments") or {}
        if not isinstance(arguments, dict):
            raise EntryError(f"{filename}: {name}: arguments must be a dict")
        cameras = _views(name, filename, spec.get("cameras"))
        rate_hz = _rates(name, filename, spec.get("rate_hz"), cameras)
        status = spec.get("success_status") or []
        status = [status] if isinstance(status, str) else list(status)
        group = spec.get("rollout_group")
        if group is not None and (not isinstance(group, str) or not _NAME.fullmatch(group)):
            raise EntryError(f"{filename}: {name}: invalid rollout_group")
        declaration = None
        if "declaration" in spec:
            from dfc_policy_client.declarations import normalize

            try:
                declaration = normalize(spec["declaration"])
            except ValueError as exc:
                raise EntryError(f"{filename}: {name}: {exc}") from exc
        return cls(
            name=name, filename=filename, source="",
            declaration=declaration,
            summary=str(spec.get("summary") or ""),
            task=spec.get("task"), sides=list(spec.get("sides") or []),
            cameras=cameras, rate_hz=rate_hz,
            parameters_file=spec.get("parameters_file"),
            rollout_group=group,
            success_status=status,
            arguments={key: Argument(key, value) for key, value in arguments.items()},
        )

    @classmethod
    def declare(cls, name: str, filename: str, source: str, spec: dict, function) -> "Entry":
        entry = cls.profile(name, filename, spec)
        if function is None:
            raise EntryError(f"{filename}: LAUNCH names {name!r}, not a public function of the library")
        if not inspect.isgeneratorfunction(function):
            raise EntryError(f"{filename}: {name} does not yield joint targets; only "
                             "behaviours (generators taking robot first) can be launched")
        parameters = inspect.signature(function).parameters
        if next(iter(parameters), None) != "robot":
            raise EntryError(f"{filename}: {name} must take robot as its first argument")
        entry.source = source
        entry.doc = inspect.getdoc(function) or ""
        entry.summary = entry.summary or _first_line(entry.doc)
        entry.signature = f"{name}{inspect.signature(function)}"
        missing = [p for p, info in parameters.items()
                   if p != "robot" and p not in entry.arguments
                   and info.default is inspect.Parameter.empty]
        if missing:
            raise EntryError(f"{filename}: {name}: LAUNCH gives no value for {missing}")
        extra = [a for a in entry.arguments if a not in parameters]
        if extra:
            raise EntryError(f"{filename}: {name} has no argument {extra}")
        return entry

    @property
    def source_sha(self) -> str:
        return sha(self.source)

    @property
    def images(self) -> list[str]:
        """The image streams every observation carries (``cam/<camera>/<view>``)."""
        return [f"cam/{view}" for view in self.cameras
                if view.rpartition("/")[2] != DEPTH_VIEW]

    @property
    def stream_names(self) -> dict[str, str]:
        """``robot.stream`` name -> registry name, for each depth view."""
        names = {}
        for view in self.cameras:
            if view.rpartition("/")[2] == DEPTH_VIEW:
                names[view.replace("/", "_")] = f"cam/{view}"
        for legacy, view in LEGACY_STREAMS.items():
            if view in self.cameras:
                names[legacy] = f"cam/{view}"
        return names

    @property
    def camera_names(self) -> list[str]:
        """The names ``robot.camera`` takes, one per image view."""
        return [view.replace("/", "_") for view in self.cameras
                if view.rpartition("/")[2] != DEPTH_VIEW]

    def check_reads(self, reads: dict) -> None:
        """Refuse literal ``robot.camera``/``robot.stream`` names the views do not cover.

        ``reads`` is ``{"camera": {name: where}, "stream": {name: where}}``, every
        literal read in the behaviour and the library functions it calls.
        """
        allowed = {"camera": set(self.camera_names), "stream": set(self.stream_names)}
        for kind, names in reads.items():
            for literal, where in sorted(names.items()):
                if literal in allowed[kind]:
                    continue
                view = LEGACY_STREAMS.get(literal) or _as_view(literal)
                raise EntryError(
                    f"{self.filename}: {self.name} reads robot.{kind}({literal!r}) in {where} "
                    f"but does not list {view!r} under cameras (it lists {self.cameras})")

    @property
    def needs(self) -> dict:
        return {"task": self.task, "sides": list(self.sides), "cameras": list(self.cameras),
                "rate_hz": dict(self.rate_hz), "parameters_file": self.parameters_file}

    def to_json(self) -> dict:
        return {
            "name": self.name, "summary": self.summary, "doc": self.doc,
            **({"declaration": self.declaration} if self.declaration else {}),
            "rollout_group": self.rollout_group,
            "signature": self.signature, "file": Path(self.filename).name, **self.needs,
            "success_status": list(self.success_status),
            "arguments": [argument.to_json() for argument in self.arguments.values()
                          if argument.operator],
            "source_sha": self.source_sha,
        }

    def resolve(self, given: dict | None, parameters: dict) -> tuple[dict, dict]:
        """``(call keyword arguments, operator values)`` for one run, checked.

        ``given`` is what the operator typed; unknown names and out-of-range
        values are refused, and a missing one takes its default.
        """
        given = dict(given or {})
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
            elif argument.required:
                raise EntryError(f"{self.name} needs a value for {argument.name}")
            else:
                values[argument.name] = argument.spec["default"]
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
        return call, values

    def program(self) -> tuple[str, str]:
        """``(source, filename)`` of the ``run(robot)`` that launches this behaviour."""
        source = (
            f'"""Launch the behaviour {self.name} (generated by the skill server)."""\n\n\n'
            "def run(robot):\n"
            '    arguments = dict(robot.parameters["_launch_arguments"])\n'
            f"    returned = yield from skills.{self.name}(robot, **arguments)\n"
            "    if returned is not None:\n"
            f'        robot.results.setdefault("{self.name}", {{}})["returned"] = returned\n'
        )
        return source, f"<launch {self.name}>"

    def judge(self, report: dict) -> bool | None:
        """Success from the run report: finished and reported a status in
        ``success_status``. None (the operator judges) without one."""
        if not self.success_status:
            return None
        if report.get("error") or not report.get("finished"):
            return False
        return status_of(report.get("results") or {}) in self.success_status


def _as_view(name: str) -> str:
    """``wrist_right_color`` -> ``wrist_right/color``: the view a read name stands for."""
    camera, _, view = name.rpartition("_")
    return f"{camera}/{view}" if camera else name


def _views(name: str, filename: str, cameras) -> list[str]:
    if cameras is None:
        return list(DEFAULT_CAMERAS)
    if isinstance(cameras, str) or not isinstance(cameras, (list, tuple)):
        raise EntryError(f"{filename}: {name}: cameras must be a list of '<camera>/<view>'")
    out = []
    for view in cameras:
        text = str(view)
        text = text[4:] if text.startswith("cam/") else text
        if not _VIEW.match(text):
            raise EntryError(f"{filename}: {name}: camera view {view!r} is not "
                             "'<camera>/<view>' (e.g. 'static/left', 'wrist_right/depth')")
        if text not in out:
            out.append(text)
    return out


def _rates(name: str, filename: str, rates, cameras: list) -> dict:
    if not rates:
        return {}
    if not isinstance(rates, dict):
        raise EntryError(f"{filename}: {name}: rate_hz must map a depth view to a rate")
    out = {}
    for view, rate in rates.items():
        if view not in cameras or str(view).rpartition("/")[2] != DEPTH_VIEW:
            raise EntryError(f"{filename}: {name}: rate_hz names {view!r}, which is not a "
                             "'<camera>/depth' view under cameras")
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) \
                or not math.isfinite(rate) or rate <= 0:
            raise EntryError(f"{filename}: {name}: rate_hz[{view!r}] must be a positive number")
        out[str(view)] = float(rate)
    return out


#: ``robot.<method>("<literal>")`` calls the catalogue checks, by kind.
_READS = {"camera": "camera", "stream": "stream", "stream_age": "stream"}


def library_reads(files: dict[str, str]) -> dict:
    """What each top-level function of the library reads and calls.

    ``{(filename, function): (reads, calls)}``: ``reads`` is
    ``{"camera": {name: where}, "stream": {...}}`` for literal ``robot.camera``,
    ``robot.stream`` and ``robot.stream_age`` arguments in its body; ``calls``
    the names it refers to (bare, or as ``skills.<name>``).
    """
    out = {}
    for filename, source in files.items():
        try:
            tree = ast.parse(source, filename)
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            reads: dict = {"camera": {}, "stream": {}}
            calls = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    calls.add(sub.id)
                elif (isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name)
                      and sub.value.id == "skills"):
                    calls.add(sub.attr)
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr in _READS and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "robot" and sub.args
                        and isinstance(sub.args[0], ast.Constant)
                        and isinstance(sub.args[0].value, str)):
                    where = f"{node.name} ({Path(filename).name}:{sub.lineno})"
                    reads[_READS[sub.func.attr]].setdefault(sub.args[0].value, where)
            out[(filename, node.name)] = (reads, calls)
    return out


def reads_of(index: dict, filename: str, function: str) -> dict:
    """Every literal read of ``function`` and the library functions it reaches.

    A bare name resolves in its own file first, then among the library's
    public functions; ``skills.<name>`` among the public functions.
    """
    public = {}
    for (file, name) in index:
        if not name.startswith("_"):
            public.setdefault(name, (file, name))
    reads: dict = {"camera": {}, "stream": {}}
    seen, todo = set(), [(filename, function)]
    while todo:
        key = todo.pop()
        if key in seen or key not in index:
            continue
        seen.add(key)
        found, calls = index[key]
        for kind, names in found.items():
            for literal, where in names.items():
                reads[kind].setdefault(literal, where)
        for name in calls:
            target = (key[0], name) if (key[0], name) in index else public.get(name)
            if target is not None:
                todo.append(target)
    return reads


def status_of(results: dict):
    """A behaviour's status: the first ``results`` section that reports one."""
    for value in results.values():
        if isinstance(value, dict) and "status" in value:
            return value["status"]
    return None


def _first_line(text: str) -> str:
    return (text.strip().splitlines() or [""])[0]


class Catalog:
    """Every launchable behaviour of one library, plus the helpers by name."""

    def __init__(self, entries: dict[str, Entry], skills, problems: list[str]):
        self.entries = entries
        self.profiles: dict[str, Entry] = {}
        self.profile_sources: dict[str, str] = {}
        self.skills = skills
        self.problems = problems

    @property
    def launches(self) -> dict[str, Entry]:
        """Both kinds can configure a run. Only entries can execute as skills."""
        return self.entries | self.profiles

    def add_profiles(self, specs: dict) -> None:
        for name, spec in specs.items():
            if name in self.entries:
                raise EntryError(f"profiles.json: {name} already names a launchable skill")
            profile = Entry.profile(name, "profiles.json", spec)
            if any(arg.spec.get("from") == "parameters" for arg in profile.arguments.values()):
                raise EntryError(f"profiles.json: {name}: use operator or literal task arguments")
            self.profiles[name] = profile
            # Keep the committed declaration, including literals omitted from the operator form.
            self.profile_sources[name] = json.dumps({name: spec}, indent=2, ensure_ascii=False)

    @classmethod
    def build(cls, skills) -> "Catalog":
        """From a loaded :class:`SkillLibrary`. A bad declaration is left out and
        named in ``problems``; the rest of the file still loads."""
        entries: dict[str, Entry] = {}
        problems: list[str] = []
        files = skills.files()
        index = library_reads(files)
        for filename, source in sorted(files.items()):
            try:
                declared = literal_launch(source, filename) or {}
            except EntryError as exc:
                problems.append(str(exc))
                continue
            for name, spec in declared.items():
                try:
                    entry = Entry.declare(name, filename, source, spec,
                                          getattr(skills, str(name), None))
                    entry.check_reads(reads_of(index, filename, entry.name))
                except EntryError as exc:
                    problems.append(str(exc))
                    continue
                if entry.name in entries:
                    problems.append(f"{filename}: {name} is also launched from "
                                    f"{entries[name].filename}; kept the first")
                    continue
                entries[entry.name] = entry
        return cls(entries, skills, problems)

    def get(self, name: str) -> Entry:
        try:
            return self.entries[name]
        except KeyError:
            raise EntryError(f"no launchable skill {name!r}; there are {sorted(self.entries)}") from None

    def helpers(self) -> list[dict]:
        out = []
        for name in self.skills.names():
            if name in self.entries:
                continue
            function = getattr(self.skills, name)
            out.append({"name": name, "signature": f"{name}{inspect.signature(function)}",
                        "summary": _first_line(inspect.getdoc(function) or ""),
                        "file": Path(function.__code__.co_filename).name,
                        "behaviour": inspect.isgeneratorfunction(function)})
        return out

    def digest(self) -> str:
        return sha(json.dumps([entry.to_json() for entry in self.launches.values()], sort_keys=True,
                              default=str))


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
