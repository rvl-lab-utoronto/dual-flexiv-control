"""Apply a static equation to each wood block before the standard tower replay."""

import xml.etree.ElementTree as ET

import numpy as np

from .. import scene
from .core import normalize
from .equations import Equation
from .tower import Tower

SOURCE = """feature_0 = f0
feature_1 = 0.010
feature_2 = 1"""

GUIDE = """Evaluate once per wood block before simulation. Inputs are above (number
of layers above the block), slot (-1, 0, 1), center (1 if slot is 0, else 0),
and f0 (nominal sliding friction including any slot override). Other signals are zero.
Assign exactly three outputs within inclusive bounds for every block.
feature_0 is sliding friction [0.01, 1.0], feature_1 is solref time in seconds
[0.005, 0.025], and feature_2 is solref damping ratio [0.1, 3.0].
The table, fingers and MuJoCo contact priorities stay fixed."""


class DesignedTower(Tower):
    equation = Equation(SOURCE, [])

    def _models(self, parameters: dict[str, float]) -> dict[str, str]:
        if self.equation.n_features != 3:
            raise ValueError("tower equation requires exactly three features")
        models = super()._models(normalize(self.knobs, {}))
        for name, (layers, _) in self.layouts.items():
            root = ET.fromstring(models[name])
            default = root.find("default/geom")
            levels = np.repeat(np.arange(1, layers + 1), 3)
            slots = np.tile([-1, 0, 1], layers)
            blocks = []
            for layer, slot in zip(levels, slots, strict=True):
                body = scene.block_name(layer, slot)
                geom = root.find(f"worldbody/body[@name='{body}']/geom")
                friction = geom.get("friction", default.get("friction")).split()
                blocks.append((geom, friction))

            signals = {
                "above": layers - levels,
                "slot": slots,
                "center": slots == 0,
                "f0": np.array([float(f[0]) for _, f in blocks]),
            }
            values = self.equation.static(parameters, signals)
            if not np.all((values >= [0.01, 0.005, 0.1]) & (values <= [1.0, 0.025, 3.0])):
                raise ValueError("tower friction, contact time or damping ratio out of bounds")
            for (geom, friction), (mu, time, damping) in zip(blocks, values, strict=True):
                if mu != float(friction[0]):
                    geom.set("friction", " ".join([str(mu), *friction[1:]]))
                solref = geom.get("solref", default.get("solref"))
                if (time, damping) != tuple(map(float, solref.split())):
                    geom.set("solref", f"{time} {damping}")
            models[name] = ET.tostring(root, encoding="unicode")
        return models
