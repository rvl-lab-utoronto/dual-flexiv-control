"""Native SakanaAI/AutoSim application. DFC stages immutable data per revision."""

import json
import os
from pathlib import Path

NAME = "dfc-jenga"


def problems(registry):
    root = Path(os.environ["DFC_JENGA_SNAPSHOT"])
    counts = json.loads((root / "manifest.json").read_text())["contact_counts"]
    yield registry.ProblemSpec(
        problem_id="jenga_probe",
        data_root=str(root),
        access_file="access/probes.py",
        physics_tags=["contact", "friction", "robotics"],
        field_names=["axial_load_n"],
        scalar_names=["layers_above", "slot"],
        forcing_scalar_names=["commanded_travel"],
        forcing_scalar_units=["mm"],
        n_steps_input=4,
        rollout_horizon=16,
        max_horizon=16,
        n_train=counts["train"],
        n_val=counts["val"],
        n_test=counts["test"],
        n_ood=0,
        description_text=(
            "Predict 16 samples of baseline-subtracted compressive wrist load (N) at 15 Hz "
            "after contact with a 150 x 50 x 30 mm wooden Jenga block. The four inputs end "
            "at the first detected touch. Scalars are layers above, slot (-1, 0, 1), then "
            "the four past and sixteen future commanded axial tip positions in mm relative "
            "to touch. Motion is prescribed, including force-limited withdrawals. Fit a "
            "causal contact law using only the prefix and command history up to each step. "
            "Examine tight blocks, slip plateaux, and unloading. Compare to persistence. "
            "These are conditional replays, not predictions of which move a policy chooses."
        ),
    )
