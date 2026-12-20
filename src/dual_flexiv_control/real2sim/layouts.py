"""Starting layouts for the simulated table, written by the sim agent from real rollouts.

One generator per task: Python source with ``generate(rng, scene, enabled)`` and a
list of the axes it varies. The source is untrusted and only ever runs in the
offline code sandbox. The simulator drops what it returns under gravity and
uses the settled poses as the starting scene.

Everything lives under ``<runtime>/agent/sim``:

- ``rollouts/<launch>/``: the first frames of one real rollout and what the agent made of them;
- ``generators/<task>/``: the current generator, its revisions and a few rendered samples.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np

MAX_OBJECTS = 64
MAX_AXES = 24
MAX_SOURCE = 64 << 10
SAMPLE_SEEDS = (0, 1, 2, 3)
AXIS_FIELDS = ("name", "varies", "range", "reasoning")
FINAL = {"completed", "failed"}
_AXIS = re.compile(r"[a-z][a-z0-9_]{0,39}")
_TASK = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_LAUNCH = re.compile(r"[0-9a-f]{32}")
_CAMERA = re.compile(r"[a-z][a-z0-9_]{0,39}")

_PROGRAM = """
import numpy as np
import generator
rng = np.random.default_rng(inputs["seed"])
layout = [[float(x) for x in pose] for pose in generator.generate(rng, inputs["scene"], list(inputs["enabled"]))]
if not all(x == x and abs(x) != float("inf") for pose in layout for x in pose):
    raise ValueError("generate returned a number that is not finite")
result = {"layout": layout}
"""


class WorldUnavailable(ValueError):
    """The launch's parameters do not describe a table the simulator can build."""


def _private(path: Path) -> Path:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if path.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("the sim agent's store must be a private local directory")
    return path


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _write(path: Path, data) -> None:
    payload = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as draft:
        draft.write(payload)
    os.chmod(draft.name, 0o600)
    os.replace(draft.name, path)


def _jpeg(rgb, width=None) -> bytes:
    import cv2

    rgb = np.ascontiguousarray(rgb)
    if width and rgb.shape[1] > width:
        rgb = cv2.resize(rgb, (width, round(rgb.shape[0] * width / rgb.shape[1])), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("cannot encode the image")
    return data.tobytes()


def scene_facts(parameters: dict) -> dict:
    """What the rig knows about the table, for the agent and for ``generate``."""
    from . import tower_world

    try:
        size = [float(x) for x in parameters["table"]["size"][:2]]
        block = [float(x) for x in parameters["block_size_m"]]
        bases = tower_world.bases(parameters)
        origin = tower_world.site(parameters, 0., 0.)
        camera = bases[parameters["side"]] @ np.array(parameters["T_base_camera"], dtype=float)
        facts = {
            "frame": "tabletop: origin at the centre of the table top, u and v along its edges, "
                     "height above the surface, metres and radians",
            "table_size_uv_m": size,
            "object_size_m": block,
            "arm_base_uv": {side: pose[:2, 3].round(4).tolist() for side, pose in bases.items()},
            "mount_frame": {
                "origin_uv": origin.round(4).tolist(),
                "x_axis_uv": (tower_world.site(parameters, 1., 0.) - origin).round(4).tolist(),
                "y_axis_uv": (tower_world.site(parameters, 0., 1.) - origin).round(4).tolist(),
            },
            "static_camera": {
                "position_uvh": camera[:3, 3].round(4).tolist(),
                "image_size": [int(x) for x in parameters["image_size"]],
                "K": np.array(parameters["K"], dtype=float).round(3).tolist(),
                "T_tabletop_camera": camera.round(5).tolist(),
            },
        }
        json.dumps(facts, allow_nan=False)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise WorldUnavailable("this task's parameters do not describe a table the simulator can build") from exc
    return facts


def check_layout(layout) -> list[list[float]]:
    if not isinstance(layout, list) or not 1 <= len(layout) <= MAX_OBJECTS:
        raise ValueError(f"generate must return 1 to {MAX_OBJECTS} poses")
    poses = []
    for pose in layout:
        if not isinstance(pose, list) or len(pose) not in (4, 7) or not np.isfinite(pose).all():
            raise ValueError("each pose is [u, v, height, yaw] or [u, v, height, qw, qx, qy, qz], all finite")
        pose = [float(x) for x in pose]
        if len(pose) == 7:
            norm = float(np.linalg.norm(pose[3:]))
            if norm < 1e-6:
                raise ValueError("a pose has a zero quaternion")
            pose[3:] = [x / norm for x in pose[3:]]
        poses.append(pose)
    return poses


def run_generator(image: str, source: str, scene: dict, seed: int, enabled) -> list[list[float]]:
    """One call of the untrusted generator in a fresh offline container."""
    from .sysid import codebox

    if not isinstance(source, str) or not source.strip() or len(source.encode()) > MAX_SOURCE:
        raise ValueError(f"generator source must be 1 to {MAX_SOURCE} bytes of Python")
    reply = codebox.execute(image, {"generator.py": source}, _PROGRAM,
                            {"seed": int(seed), "scene": scene, "enabled": sorted(enabled)}, timeout_s=30)
    return check_layout(reply.get("layout"))


def _corners(pose, size) -> tuple[np.ndarray, np.ndarray]:
    """A block's centre and its three axes, each scaled to half the block."""
    if len(pose) == 4:
        c, s_ = np.cos(pose[3]), np.sin(pose[3])
        rotation = np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])
    else:
        w, x, y, z = pose[3:]
        rotation = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                             [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                             [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return np.array(pose[:3], dtype=float), rotation * (np.asarray(size, dtype=float) / 2)


def overlap(first, second, size) -> float:
    """How far two blocks reach into each other, metres. Zero or less when they are apart."""
    (a, u), (b, v) = _corners(first, size), _corners(second, size)
    axes = [*u.T, *v.T, *(np.cross(i, j) for i in u.T for j in v.T)]
    depth = np.inf
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-12:
            continue  # parallel edges give no new direction
        axis = axis / norm
        reach = np.abs(axis @ u).sum() + np.abs(axis @ v).sum()
        depth = min(depth, reach - abs(axis @ (b - a)))
    return float(depth)


def check_overlaps(parameters: dict, layout) -> None:
    """Refuse a layout whose blocks start inside each other or inside the table."""
    size = parameters["block_size_m"]
    for i, first in enumerate(layout):
        if _corners(first, size)[0][2] - np.abs(_corners(first, size)[1][2]).sum() < -.0005:
            raise ValueError(f"initial overlap of block{i} and the table; correct blocks")
        for j in range(i):
            depth = overlap(layout[j], first, size)
            if depth > .0005:
                raise ValueError(f"initial overlap of block{j} and block{i} by {1000 * depth:.2f} mm; correct blocks")


def settle(parameters: dict, layout):
    """Drop a layout under gravity in the simulator. Returns the resting poses and what happened."""
    return _dropped(parameters, layout, picture=False)[:2]


def _dropped(parameters: dict, layout, *, picture: bool):
    from . import tower_world

    layout = check_layout(layout)
    check_overlaps(parameters, layout)
    row = tower_world.drop(parameters, [layout], picture=picture)[0]
    if "error" in row:
        raise ValueError(row["error"])
    return row["blocks"], row["report"], row.get("jpeg")


def sample(image: str, source: str, parameters: dict, seed: int, enabled, *, picture: bool = True) -> dict:
    """Generate, settle and optionally render one starting scene."""
    blocks, report, jpeg = _dropped(parameters, run_generator(image, source, scene_facts(parameters), seed, enabled),
                                    picture=picture)
    result = {"seed": int(seed), "blocks": blocks, "report": report}
    if picture:
        result["jpeg"] = jpeg
    return result


def check_axes(axes) -> list[dict]:
    if not isinstance(axes, list) or not 1 <= len(axes) <= MAX_AXES:
        raise ValueError(f"axes must be a list of 1 to {MAX_AXES} entries")
    seen, rows = set(), []
    for axis in axes:
        if not isinstance(axis, dict) or set(axis) != set(AXIS_FIELDS):
            raise ValueError("each axis needs exactly: " + ", ".join(AXIS_FIELDS))
        row = {}
        for field in AXIS_FIELDS:
            value = axis[field]
            if not isinstance(value, str) or not value.strip() or len(value) > 2000 or "\x00" in value:
                raise ValueError(f"axis {field} must be 1 to 2000 characters of text")
            row[field] = value.strip()
        if not _AXIS.fullmatch(row["name"]) or row["name"] in seen:
            raise ValueError("axis names are unique, lowercase letters, digits and underscores")
        seen.add(row["name"])
        rows.append(row)
    return rows


class Store:
    """The sim agent's files under one runtime directory."""

    def __init__(self, runtime):
        agent = _private(Path(runtime) / "agent")
        self.root = _private(agent / "sim")
        self.rollouts = _private(self.root / "rollouts")
        self.generators = _private(self.root / "generators")

    # Rollouts ------------------------------------------------------------

    def rollout(self, launch: str) -> Path:
        if not isinstance(launch, str) or not _LAUNCH.fullmatch(launch):
            raise ValueError("invalid launch")
        return self.rollouts / launch

    def write_rollout(self, launch: str, meta: dict, images: dict, depth_m=None) -> Path:
        """Called once at the start of a real rollout. ``launch.json`` is written last."""
        folder = self.rollout(launch)
        folder.mkdir(mode=0o700)
        cameras = []
        for name, frame in sorted(images.items()):
            if not _CAMERA.fullmatch(name):
                continue
            frame = np.asarray(frame)
            if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                continue
            _write(folder / f"{name}.jpg", _jpeg(frame))
            cameras.append(name)
        if depth_m is not None:
            import cv2

            depth = np.nan_to_num(np.asarray(depth_m, dtype=np.float32), nan=0., posinf=0., neginf=0.)
            ok, data = cv2.imencode(".png", np.clip(depth * 1000, 0, 65535).astype(np.uint16))
            if ok:
                _write(folder / "depth_mm.png", data.tobytes())
        if not cameras:
            raise ValueError("the rollout has no camera frames")
        _write(folder / "launch.json", {**meta, "launch_id": launch, "cameras": cameras,
                                        "depth": (folder / "depth_mm.png").exists()})
        return folder

    def launch(self, launch: str) -> dict:
        meta = _read(self.rollout(launch) / "launch.json")
        if meta.get("launch_id") != launch or not _TASK.fullmatch(str(meta.get("task") or "")):
            raise ValueError("inconsistent rollout record")
        return meta

    def frame(self, launch: str, camera: str) -> bytes:
        folder = self.rollout(launch)
        if camera == "depth":
            import cv2

            path = folder / "depth_mm.png"
            if not path.is_file() or path.is_symlink():
                raise ValueError("this rollout has no depth frame")
            depth = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
            valid = depth > 0
            if not valid.any():
                raise ValueError("the depth frame is empty")
            near, far = np.percentile(depth[valid], [1, 99])
            shade = np.where(valid, 255 - 215 * np.clip((depth - near) / max(far - near, 1.), 0, 1), 0)
            return _jpeg(np.repeat(shade.astype(np.uint8)[..., None], 3, axis=2))
        if not isinstance(camera, str) or not _CAMERA.fullmatch(camera):
            raise ValueError("unknown camera")
        path = folder / f"{camera}.jpg"
        if not path.is_file() or path.is_symlink():
            raise ValueError("unknown camera")
        return path.read_bytes()

    def status(self, launch: str) -> dict:
        try:
            return _read(self.rollout(launch) / "status.json")
        except (FileNotFoundError, ValueError):
            return {}

    def set_status(self, launch: str, **fields) -> dict:
        row = {"launch_id": launch, "updated_at": time.time(), **fields}
        _write(self.rollout(launch) / "status.json", row)
        return row

    def pending(self, since: float) -> list[str]:
        """Rollouts recorded after ``since`` that the agent has not finished, oldest first."""
        rows = []
        for path in self.rollouts.glob("*/launch.json"):
            launch = path.parent.name
            try:
                meta = self.launch(launch)
            except (OSError, ValueError):
                continue
            if meta.get("started", 0) >= since and self.status(launch).get("status") not in FINAL:
                rows.append((meta["started"], launch))
        return [launch for _, launch in sorted(rows)]

    def earlier(self, launch: str) -> list[str]:
        """Rollouts of the same task that started before this one, oldest first."""
        meta = self.launch(launch)
        rows = []
        for path in self.rollouts.glob("*/launch.json"):
            try:
                other = self.launch(path.parent.name)
            except (OSError, ValueError):
                continue
            if other["task"] == meta["task"] and other.get("started", 0) < meta.get("started", 0):
                rows.append((other["started"], other["launch_id"]))
        return [name for _, name in sorted(rows)]

    def recent(self, limit: int = 30) -> list[dict]:
        rows = []
        for path in self.rollouts.glob("*/launch.json"):
            try:
                meta = self.launch(path.parent.name)
            except (OSError, ValueError):
                continue
            rows.append({k: meta.get(k) for k in ("launch_id", "task", "started", "cameras")}
                        | {"status": self.status(meta["launch_id"])})
        return sorted(rows, key=lambda row: -(row["started"] or 0))[:limit]

    # Generators ----------------------------------------------------------

    def _task(self, task: str) -> Path:
        if not isinstance(task, str) or not _TASK.fullmatch(task):
            raise ValueError("invalid task")
        return self.generators / task

    def tasks(self) -> list[str]:
        return sorted(p.parent.name for p in self.generators.glob("*/current.json") if _TASK.fullmatch(p.parent.name))

    def generator(self, task: str) -> dict | None:
        try:
            return _read(self._task(task) / "current.json")
        except FileNotFoundError:
            return None

    def enabled(self, task: str) -> list[str]:
        current = self.generator(task)
        return [axis["name"] for axis in (current or {}).get("axes", []) if axis.get("enabled", True)]

    def save(self, task: str, source: str, axes: list[dict], launch: str, summary: str) -> dict:
        """A new revision from the agent. An axis the operator switched off stays off."""
        folder = _private(self._task(task))
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.generator(task) or {"revision": 0, "axes": []}
            before = {axis["name"]: axis for axis in current["axes"]}
            revision = current["revision"] + 1
            rows = []
            for axis in check_axes(axes):
                old = before.pop(axis["name"], None)
                rows.append({**axis, "launch_id": old["launch_id"] if old else launch,
                             "revision": old["revision"] if old else revision,
                             "enabled": old["enabled"] if old else True})
            # Keep the operator's refusals on record when the agent drops or renames an axis.
            rows.extend(axis for axis in before.values() if not axis["enabled"])
            record = {"task": task, "revision": revision, "source": source, "axes": rows,
                      "launch_id": launch, "summary": summary, "updated_at": time.time()}
            _write(folder / f"r{revision}.json", record)
            _write(folder / "current.json", record)
        return record

    def set_enabled(self, task: str, name: str, enabled: bool) -> None:
        """The operator's switch. The generator source is unchanged; it is told what is on."""
        folder = self._task(task)
        with (folder / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current = self.generator(task)
            axis = next((a for a in (current or {}).get("axes", []) if a["name"] == name), None)
            if axis is None:
                raise ValueError("unknown axis")
            axis["enabled"] = bool(enabled)
            _write(folder / "current.json", current)

    def save_samples(self, task: str, revision: int, pictures: dict[int, bytes]) -> None:
        folder = _private(self._task(task) / "samples")
        for seed, jpeg in pictures.items():
            _write(folder / f"r{int(revision)}_s{int(seed)}.jpg", jpeg)

    def samples(self, task: str, revision: int) -> list[Path]:
        folder = self._task(task) / "samples"
        return sorted(p for p in folder.glob(f"r{int(revision)}_s*.jpg") if p.is_file() and not p.is_symlink())


def thumbnail(jpeg: bytes, width: int = 480) -> bytes:
    import cv2

    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("not an image")
    return _jpeg(image[..., ::-1], width)


def main(argv=None) -> int:
    """Print one unsettled layout from a task's saved generator, as JSON on the last line."""
    import argparse

    from . import tower_world
    from .sysid import codebox

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--parameters", default="wooden_jenga_right", help="the task's parameters file")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    saved = Store(args.runtime).generator(args.task)
    if saved is None:
        print(json.dumps({"error": f"The sim agent has saved no generator for {args.task}."}))
        return 1
    parameters = tower_world.rig_parameters(args.runtime, args.parameters)
    enabled = [axis["name"] for axis in saved["axes"] if axis.get("enabled", True)]
    image = codebox.resolve_image(os.environ.get("DFC_AGENT_IMAGE", "dfc-policy:agent"))
    try:
        layout = run_generator(image, saved["source"], scene_facts(parameters), args.seed, enabled)
        check_overlaps(parameters, layout)
    except ValueError as exc:
        print(json.dumps({"error": f"The generator's layout for seed {args.seed} was refused: {exc}"}))
        return 1
    print(json.dumps({"layout": layout, "seed": args.seed, "revision": saved["revision"], "enabled": enabled}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
