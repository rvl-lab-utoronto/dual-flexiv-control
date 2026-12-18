"""Isolation contract. Normal tests run a fake Docker CLI and never execute submitted code."""

import json
import os
import sys

import pytest

from dual_flexiv_control.real2sim.sysid import codebox

IMAGE = "sha256:" + "c" * 64

# Record the command and emulate only the wire protocol.
FAKE = """
import json, sys, time
from pathlib import Path
root = Path(sys.argv[0]).parent
with (root / "log").open("a") as out:
    out.write(json.dumps(sys.argv[1:]) + "\\n")
op = sys.argv[3]
if op == "image":
    print("sha256:" + "c" * 64)
elif op == "run":
    request = json.load(sys.stdin)
    mode = request["inputs"]["mode"]
    if mode == "sleep":
        time.sleep(30)
    elif mode == "error":
        print("x"*4000 + "exception message", file=sys.stderr)
        sys.exit(1)
    elif mode == "flood":
        print("x"*200000, file=sys.stderr)
    elif mode == "null":
        print("null")
    elif mode == "inf":
        print('{"x":1e309}')
    else:
        print(json.dumps(request))
"""


@pytest.fixture
def cli(tmp_path, monkeypatch):
    exe = tmp_path / "docker"
    exe.write_text(f"#!{sys.executable}\n" + FAKE)
    exe.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))

    def commands():
        return [json.loads(r) for r in (tmp_path / "log").read_text().splitlines()]

    return commands


def test_command_and_json_only(cli):
    image = codebox.resolve_image()
    assert image == IMAGE
    sources = {"simulator.py": "print('only-in-stdin')"}
    inputs = {"mode": "echo", "value": "é" * 200_000}
    request = codebox.execute(image, sources, "result = inputs", inputs)
    assert request == {"sources": sources, "program": "result = inputs", "inputs": inputs}
    inspect, run = cli()
    assert inspect[-1] == "dfc-policy:agent"
    assert {"--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL", "--memory=2g",
            "--pull=never", "--security-opt=no-new-privileges", "--log-driver=none",
            "--rm", "--cpus=2", "--pids-limit=64", IMAGE} <= set(run)
    assert not set(run).intersection({"--mount", "--privileged", "-v", "--volume", "--device"})
    assert "only-in-stdin" not in str(run)


@pytest.mark.parametrize("name", ["../host.py", "/host.py", ".env", "sub/model.py", "a.py\n", "π.py"])
def test_reject_paths(name):
    with pytest.raises(ValueError, match="filenames"):
        codebox.execute(IMAGE, {name: ""}, "", {})


def test_pinned_id_and_timeout_required():
    with pytest.raises(ValueError, match="pin"):
        codebox.execute("dfc-policy:agent", {}, "", {})
    with pytest.raises(ValueError, match="timeout"):
        codebox.execute(IMAGE, {}, "", {}, timeout_s=float("nan"))


@pytest.mark.parametrize(("mode", "expected"), [
    ("null", "JSON object"), ("inf", "JSON object"), ("flood", "exceeded"), ("error", "exception message"),
])
def test_bounded_errors(cli, mode, expected):
    with pytest.raises(ValueError, match=expected) as error:
        codebox.execute(IMAGE, {}, "", {"mode": mode})
    assert len(str(error.value)) < 3100


def test_remove_only_own_worker_on_timeout(cli):
    with pytest.raises(ValueError, match="timed out"):
        codebox.execute(IMAGE, {}, "", {"mode": "sleep"}, timeout_s=0.3)
    run, cleanup = cli()
    assert cleanup[-3:] == ["rm", "-f", run[run.index("--name") + 1]]


@pytest.mark.skipif(os.environ.get("DFC_TEST_SYSID_DOCKER") != "1", reason="requires local Docker image")
def test_real_container(monkeypatch):
    monkeypatch.setenv("DFC_CODEBOX_MARKER", "private")
    image = codebox.resolve_image()
    program = """
import os, numpy, mujoco, scipy
from simulator import predict
assert os.getuid() == 65534
assert "DFC_CODEBOX_MARKER" not in os.environ
assert not os.path.exists("/var/run/docker.sock")
assert os.listdir("/sys/class/net") == ["lo"]
print("diagnostics do not corrupt the reply")
result = {"prediction": [predict(x) for x in inputs["x"]]}
"""
    sources = {"simulator.py": "from scene import k\ndef predict(x): return k*x", "scene.py": "k = 2"}
    assert codebox.execute(image, sources, program, {"x": [1, 2]}) == {"prediction": [2, 4]}
    with pytest.raises(ValueError, match="Read-only file system"):
        codebox.execute(image, {}, 'open("/tmp-other", "w")', {})
    with pytest.raises(ValueError, match="timed out"):
        codebox.execute(image, {}, "import time; time.sleep(10)", {}, timeout_s=1)
