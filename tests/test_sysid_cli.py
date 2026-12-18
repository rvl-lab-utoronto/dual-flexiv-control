"""Drive the DFC CLI and an actual local child process, with no model service."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")

from dual_flexiv_control import cli
from dual_flexiv_control.real2sim.candidates import compliant
from dual_flexiv_control.real2sim.sysid.compliance import Compliant, forecast
from dual_flexiv_control.real2sim.sysid.core import normalize
from dual_flexiv_control.real2sim.sysid.force import Force, predict


@pytest.fixture
def fixture(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    manifest = {"events": {}, "probes": []}
    arrays = {}
    for i, split in enumerate(("train", "val")):
        event = {"probe": f"probe_{i:03}", "episode": f"private#id{i}"}
        manifest["events"][split] = [event]
        manifest["probes"].append({"name": event["probe"], "episode": event["episode"], "split": split})
        # A contact at t=3, one step onto the sliding plateau, then a hold.
        arrays[f"{split}_scalars"] = np.array([[1, -1, 0, 0, 0, 0] + [2] * 16])
        arrays[f"{split}_force"] = np.array([[0, 0, 0, 0.25] + [0.3] * 16])
    np.savez(snapshot / "probes.npz", **arrays)
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    return snapshot


def call(capsys, fixture, *args):
    assert cli.main(["sysid", "--snapshot", str(fixture), "--output", str(fixture.parent / "out"),
                     "--task", "force", *args]) == 0
    return json.loads(capsys.readouterr().out)


def test_force_replay_and_validation(capsys, fixture):
    data = call(capsys, fixture, "describe")
    assert data["trials"] == 0
    report = call(capsys, fixture, "trial", "--params", '{"load_n":0.1}')
    folder = Path(report["folder"]) / report["trial"]["id"]
    params = json.loads((folder / "force_model.json").read_text())
    assert report["trials"] == 2
    assert report["trial"]["train"]["mae"] == pytest.approx(0.0)
    assert call(capsys, fixture, "validate")["improved"]
    task = Force(fixture)
    with pytest.raises(ValueError):
        task.evaluate(params, "test")
    init, command = task.data["train"]
    nominal = predict(params, init[:, 3], command)
    command[:, -1] -= 1
    changed = predict(params, init[:, 3], command)
    assert changed[0, -1] < nominal[0, -1]
    np.testing.assert_array_equal(changed[:, :-1], nominal[:, :-1])


def test_cli_two_claude_steps(capsys, fixture, monkeypatch):
    # Only this executable is on PATH. A bad setup cannot reach the real CLI.
    stub = fixture.parent / "claude"
    stub.write_text(f"#!{sys.executable}\n" + """
import json, sys
ctx = json.load(sys.stdin)
assert 'private' not in json.dumps(ctx) and 'val' not in ctx
params = ctx["best"]["parameters"]
if len(ctx["recent"]) == 1:
    params["load_n"] = 0.15
else:
    assert params["load_n"] == 0.15
    params["load_n"] = 0.10
print(json.dumps({"subtype": "success", "structured_output": {
    "parameters": params, "reason": "Reduce positive force bias"}}))
""")
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(stub.parent))
    report = call(capsys, fixture, "claude", "--steps", "2")
    assert report["trials"] == 3
    assert report["best"]["parameters"]["load_n"] == 0.1
    assert all("val" not in t for t in report["proposals"])
    assert call(capsys, fixture, "validate")["improved"]


def test_bad_partition(fixture):
    path = fixture / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["events"]["val"] = manifest["events"]["train"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="misassigned"):
        Force(fixture)


def test_compliant_matches_existing_and_never_fits_on_validation(fixture, tmp_path, monkeypatch):
    monkeypatch.setattr(compliant, "coefficients", None)
    task = Compliant(fixture)
    params = normalize(task.knobs, {})
    forces, inputs = task.data["train"]
    train = [{"data_in": forces[0, :4, None], "data_out": forces[0, 4:, None],
              "dt": 1 / 15, "scalars": inputs[0]}]
    expected = compliant.fit(train)["coefficients"]
    np.testing.assert_allclose(task.model(params)["coefficients"], expected)
    task.export(params, tmp_path)
    exported = json.loads((tmp_path / "compliant.json").read_text())
    val, scalars = task.data["val"]
    predicted = forecast(exported, val[:, :4], scalars)
    val[:, 4:] += 100
    np.testing.assert_allclose(task.evaluate(params, "val")[1], predicted)
    assert not np.allclose(task.evaluate(dict(params, stroke_scale=2.0), "val")[1], predicted)
