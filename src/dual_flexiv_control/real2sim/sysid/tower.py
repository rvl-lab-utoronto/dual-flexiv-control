"""Identify MuJoCo tower contact parameters using recorded pushes and wrist labels."""

import hashlib
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np

from .. import pipeline, scene, validation
from .core import Knob
from .probes import manifest_from


def _replay(task):
    xml, config, motion, camera = task
    poses = scene.replay(xml, config, motion)
    return validation.protrusion_mm(poses, camera, config["block_size"])


class Tower:
    title = "Jenga MuJoCo final block protrusion"
    unit = "mm"
    knobs: ClassVar[dict[str, Knob]] = {
        "friction_scale": Knob(1.0, 0.5, 1.5, "Multiplier on wood friction coefficients"),
        "slot_weight": Knob(1.0, 0.0, 1.0, "Blend from global (0) to per-slot (1) wood friction"),
        "contact_time_s": Knob(0.010, 0.005, 0.025, "MuJoCo contact time constant in seconds"),
    }

    def __init__(self, snapshot: Path, jobs: int):
        manifest = manifest_from(snapshot)
        self.jobs = jobs
        self.config = manifest["config"]
        self.friction = manifest["model"]["friction"]
        self.slots = manifest["model"]["by_slot"]
        self.probes = {"train": [], "val": []}
        self.layouts = {}
        records = []
        for info in manifest["probes"]:
            split = info["split"]
            if split == "test" or info.get("camera") is None:
                continue
            name, camera = info["name"], info["camera"]
            path = snapshot / f"{name}.npz"
            if not re.fullmatch(r"probe_[0-9]+", name) or path.is_symlink() or not path.is_file():
                raise ValueError(f"invalid or missing probe file for {name}")
            layers, gap = info["layers"], info.get("gap_m", 0.0)
            layer = camera.get("layer")
            if (
                type(layer) is not int or not 1 < layer < layers or layer % 2
                or type(camera.get("slot")) is not int or camera["slot"] not in (-1, 0, 1)
                or type(camera.get("out_mm")) not in (int, float) or not np.isfinite(camera["out_mm"])
            ):
                raise ValueError(f"invalid camera label for {name}")
            layout = scene.tower_file(layers, gap)
            if self.layouts.setdefault(layout, (layers, gap)) != (layers, gap):
                raise ValueError(f"conflicting tower geometries for {layout}")
            # Freeze just the recorded motion used by replay. No test trajectories or wrench data.
            with np.load(path, allow_pickle=False) as data:
                motion = {k: data[k] for k in ("times", "tip")}
            times, tip = motion["times"], motion["tip"]
            if (
                times.ndim != 1 or times.size < 2 or tip.shape != (times.size, 3)
                or not np.isfinite(tip).all() or not np.isfinite(times).all()
                or not np.all(np.diff(times) > 0)
            ):
                raise ValueError(f"invalid probe motion for {name}")
            self.probes[split].append((layout, motion, camera))
            records.append((info, {
                k: (a.dtype.str, a.shape, hashlib.sha256(a.tobytes()).hexdigest())
                for k, a in motion.items()
            }))
        for split, probes in self.probes.items():
            if not probes:
                raise ValueError(f"no camera labels for {split}")
        self.fingerprint = pipeline.digest({
            "config": self.config,
            "friction": self.friction,
            "by_slot": self.slots,
            "probes": records,
            "mujoco": mujoco.__version__,
            "source": [pipeline.source_hash(p) for p in (__file__, scene.__file__, validation.__file__)],
        })

    def _models(self, parameters: dict[str, float]) -> dict[str, str]:
        scale, weight = parameters["friction_scale"], parameters["slot_weight"]
        slots = {
            k: scale * (weight * mu + (1 - weight) * self.friction) for k, mu in self.slots.items()
        }
        models = {}
        for name, (layers, gap) in self.layouts.items():
            xml = scene.build_xml(self.config, layers, scale * self.friction, slots, gap_m=gap)
            if parameters["contact_time_s"] != self.knobs["contact_time_s"].default:
                root = ET.fromstring(xml)
                root.find("default/geom").set("solref", f"{parameters['contact_time_s']} 1")
                xml = ET.tostring(root, encoding="unicode")
            models[name] = xml
        return models

    def evaluate(self, parameters: dict[str, float], split: str) -> tuple[np.ndarray, np.ndarray]:
        if split not in self.probes:
            raise ValueError("tower split must be train or val")
        models = self._models(parameters)
        probes = self.probes[split]
        tasks = [(models[name], self.config, motion, camera) for name, motion, camera in probes]
        if self.jobs > 1 and len(tasks) > 1:
            # The parent can already have native NumPy threads running.
            workers = min(self.jobs, len(tasks))
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                predictions = list(pool.map(_replay, tasks))
        else:
            predictions = list(map(_replay, tasks))
        return np.array([camera["out_mm"] for _, _, camera in probes], float), np.array(predictions)

    def export(self, parameters: dict[str, float], folder: Path) -> None:
        for name, xml in self._models(parameters).items():
            (folder / name).write_text(xml)
