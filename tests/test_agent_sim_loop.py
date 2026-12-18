"""Opt-in closed-loop simulation with real DFC services and a local Responses endpoint."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, suppress
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
IMAGE = os.getenv("DFC_TEST_WORKER_IMAGE")
CLIENT = ROOT / "clients/dfc_stirrup/.venv/bin/dfc-stirrup"
PROFILE = """
LAUNCH = {"probe": {"summary": "Hold", "task": "default", "sides": ["right"],
                    "cameras": ["static/left"], "arguments": {}}}

def probe(robot):
    "Hold the right arm still."
    yield from robot.hold(0.1)
"""
JUMP = """
def run(robot):
    yield robot.action({"right": np.ones(7)})
"""


def move(goal):
    return f"""
def run(robot):
    start = robot.target("right").copy()
    goal = start.copy()
    goal[5] = {goal}
    for i in range(1, 101):
        s = (1 - math.cos(math.pi * i / 100)) / 2
        yield robot.action({{"right": start + s * (goal - start)}})
    yield from robot.hold(0.2)
"""


def script(samples, native):
    # Each choice must trigger a fresh checkpoint. Observe the actual result
    # through the agent before sending the next command.
    def pose(prompt):
        assert prompt["image_order"]
        result = yield "inspect", {"code": "robot.q('right').tolist()"}
        q = np.array(json.loads(result["output"]))
        if not native:
            np.testing.assert_allclose(q, prompt["context"]["q"]["right"], atol=0.001)
        samples.append(q)
        return q

    opening = yield
    if native:
        result = yield (
            "plan",
            {
                "priority": "correctness",
                "strategy": "Probe joint 6 and return.",
                "verification": "Read the measured joint at every checkpoint.",
            },
        )
        assert result["plan_recorded"]
    start = yield from pose(opening)
    result = yield "design", {"name": "sweep", "source": JUMP}
    assert result["ok"] and result["revision"] == 1, result
    refused = yield "choose", {"choice": "sweep"}
    assert "jumps from held position" in refused.get("context", refused)["check_error"], refused
    np.testing.assert_allclose((yield from pose(refused)), start, atol=0.001)
    result = yield "design", {"name": "sweep", "revision": 1, "source": move(start[5] + 0.06)}
    assert result["ok"] and result["revision"] == 2, result
    result = yield "check", {"choice": "sweep", "rows": 150}
    assert result["ok"] and result["revision"] == 2, result
    moved = yield from pose((yield "choose", {"choice": "sweep"}))
    assert moved[5] - start[5] == pytest.approx(0.06, abs=0.003)
    result = yield "design", {"name": "restore", "source": move(start[5])}
    assert result["ok"], result
    result = yield "check", {"choice": "restore", "rows": 150}
    assert result["ok"], result
    returned = yield from pose((yield "choose", {"choice": "restore"}))
    np.testing.assert_allclose(returned, start, atol=0.003)
    yield "choose", {"choice": "hold"}


def endpoint(stack, samples, errors, native):
    steps = script(samples, native)
    next(steps)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                assert self.path == "/v1/responses"
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert data["parallel_tool_calls"] is False
                last = data["input"][-1]
                if last.get("role") == "user":
                    content = last["content"]
                    assert any(
                        c["type"] == "input_image" and c["image_url"].startswith("data:image/")
                        for c in content
                    )
                    arg = next(
                        c["text"]
                        for c in content
                        if c["type"] == "input_text" and "image_order" in c["text"]
                    )
                else:
                    assert last["call_id"] == f"call_{len(calls)}"
                    arg = last["output"]
                    if isinstance(arg, list):
                        arg = arg[0]["text"]
                name, params = steps.send(json.loads(arg))
                assert name in {tool["name"] for tool in data["tools"]}
                calls.append(name)
                i = len(calls)
                body = json.dumps(
                    {
                        "id": f"resp_{i}",
                        "object": "response",
                        "status": "completed",
                        "model": data["model"],
                        "created_at": int(time.time()),
                        "output": [
                            {
                                "type": "function_call",
                                "id": f"fc_{i}",
                                "call_id": f"call_{i}",
                                "name": name,
                                "arguments": json.dumps(params),
                                "status": "completed",
                            }
                        ],
                        "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
                    }
                ).encode()
            except Exception as exc:  # noqa: BLE001 - propagate handler failures to pytest
                errors.append(exc)
                self.send_error(400)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stack.callback(thread.join)
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}/v1", calls


def prepare(root):
    from dual_flexiv_control.tools.rig_model import base_in_mount

    calibration = root / "runtime/calibrations/static_stereo.json"
    calibration.parent.mkdir(parents=True)
    table, camera = np.eye(4), np.diag([1.0, -1.0, -1.0, 1.0])
    table[:3, 3] = [0.0, 0.65, -0.213]
    camera[:3, 3] = [0.0, 0.65, 0.8]
    base = np.linalg.inv(base_in_mount("right"))
    calibration.write_text(
        json.dumps(
            {
                "side": "right",
                "table": {"pose": (base @ table).tolist(), "size": [1.6, 0.96, 0.1]},
                "T_base_camera": (base @ camera).tolist(),
                "image_size": [64, 48],
                "baseline_m": 0.12,
                "K": [[50, 0, 32], [0, 50, 24], [0, 0, 1]],
                "T_flange_tcp": np.eye(4).tolist(),
            }
        )
    )
    repo = root / "library"
    (repo / "skills").mkdir(parents=True)
    (repo / "skills/probe.py").write_text(PROFILE)
    for args in (["init", "-q", "-b", "main"], ["add", "."], ["commit", "-qm", "simulation"]):
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.org",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=repo,
            check=True,
        )


def shutdown(owner, daemon):
    with suppress(Exception):
        owner.request({"cmd": "shutdown"})
    owner.close()
    with suppress(subprocess.TimeoutExpired):
        daemon.wait(timeout=15)


def terminate(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest.mark.slow
@pytest.mark.skipif(not IMAGE, reason="requires a local Docker worker and installed Stirrup client")
@pytest.mark.parametrize("native", [False, True], ids=["stirrup", "dfc"])
def test_agent_sim_loop(tmp_path, monkeypatch, native):
    if native and not os.getenv("DFC_TEST_AGENT"):
        pytest.skip("set DFC_TEST_AGENT to the installed dfc-agent executable")
    if not native and not CLIENT.exists():
        pytest.skip("install dfc-stirrup first")
    clients = [
        ROOT / "clients" / name / "src"
        for name in ("dfc_policy_client", "dfc_skill_server", "dfc_program_server")
    ]
    monkeypatch.syspath_prepend(str(clients[0]))
    from dfc_policy_client import Streams

    from dual_flexiv_control.harbor.verifier import launch_report, recording, scores
    from dual_flexiv_control.session_socket import SessionClient

    executable = Path(os.environ["DFC_TEST_AGENT"]) if native else CLIENT
    assert executable.is_file()
    with tempfile.TemporaryDirectory(prefix="dfc-loop-") as temp, ExitStack() as stack:
        root = Path(temp)
        runtime = root / "runtime"
        prepare(root)
        samples, errors = [], []
        url, calls = endpoint(stack, samples, errors, native)
        base_env = {
            "PATH": os.environ["PATH"],
            "HOME": str(root),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        if "XDG_RUNTIME_DIR" in os.environ:
            base_env["XDG_RUNTIME_DIR"] = os.environ["XDG_RUNTIME_DIR"]
        env = dict(
            base_env,
            PYTHONPATH=os.pathsep.join(map(str, [ROOT / "src", *clients])),
            DFC_SKILLS_DIR=str(root / "library/skills"),
            DFC_STUDIO_SOCKET=str(root / "unused"),
        )

        def start(name, args, environment=env):
            log = tmp_path / f"{name}.log"
            with log.open("w") as f:
                proc = subprocess.Popen(
                    args, env=environment, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT
                )
            stack.callback(terminate, proc)
            return proc

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = start(
            "skills",
            [
                sys.executable,
                "-m",
                "dfc_skill_server.cli",
                "--port",
                str(port),
                "--rig",
                "bimanual",
                "--runtime-dir",
                runtime,
                "--agent-image",
                IMAGE,
                "--sam3-url",
                "",
                "--stereo-url",
                "",
                "--stereo-fast-url",
                "",
            ],
        )
        daemon = start(
            "daemon",
            [
                sys.executable,
                "-m",
                "dual_flexiv_control.session",
                "--detached",
                "--on-orphan=shutdown",
                "rig=bimanual",
                "runtime.sim=true",
                f"runtime.runtime_dir={runtime}",
                f"recording.root={tmp_path / 'datasets'}",
                f"skill.root={root / 'skills'}",
                "runtime.save_grace_s=60",
                "arms.left.rate_hz=200",
                "arms.right.rate_hz=200",
                "arms.right.control_enabled=true",
                "arms.left.control_attach_timeout_s=5",
                "arms.right.control_attach_timeout_s=5",
                "policy.stream.ready_timeout_s=30",
                "task.eval.num_timesteps=2700",
                *(
                    f"cameras.{cam}.{param}"
                    for cam in ("wrist_left", "wrist_right", "static")
                    for param in ("width=64", "height=48")
                ),
            ],
        )

        def wait_for(fn, timeout=90):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if errors:
                    raise errors[0]
                for name, proc in (("skills", server), ("daemon", daemon)):
                    assert proc.poll() is None, (tmp_path / f"{name}.log").read_text()[-2000:]
                if value := fn():
                    return value
                time.sleep(0.1)
            pytest.fail(f"timeout waiting for {fn}, logs in {tmp_path}")

        owner = SessionClient(runtime, owner=True, ping_period_s=0.5)
        wait_for(owner.connect)
        stack.callback(shutdown, owner, daemon)
        assert owner.wait_state(lambda s: s.get("state") == "viewing", 90)
        streams = stack.enter_context(Streams.open(runtime))
        streams.wait_for(["right/q", "cam/static/left"], timeout_s=30)

        def status():
            conn = HTTPConnection("127.0.0.1", port, timeout=3)
            try:
                conn.request("GET", "/inspection")
                return json.loads(conn.getresponse().read())
            except ConnectionRefusedError:
                return None
            finally:
                conn.close()

        wait_for(status)
        assert owner.wait_state(lambda s: s["sim"] and not s["arms_down"] and not s["cameras_down"], 30)
        owner.request(
            {
                "cmd": "start",
                "phase": "eval",
                "task": "default",
                "policy": "skills",
                "host": "127.0.0.1",
                "port": port,
                "launch": {"skill": "probe", "arguments": {}, "continuous": True},
            },
            timeout_s=30,
        )

        def active():
            assert not owner.state["last_outcome"], owner.state
            return status()["current"]

        current = wait_for(active, 15)
        launch = current["launch_id"]
        trace = tmp_path / "trajectory.atif.jsonl"
        args = (
            ["attach", "--agent", "astra63"]
            if native
            else ["--model", "openai:local-test", "--context-tokens", "200000", "--trajectory", trace]
        )
        client = start(
            "client",
            [
                executable,
                *args,
                "--socket",
                runtime / "agent/agent.sock",
                "--launch-id",
                launch,
                "--send-images",
            ],
            dict(base_env, OPENAI_BASE_URL=url, OPENAI_API_KEY="fake"),
        )

        def finished():
            assert client.poll() is None, (tmp_path / "client.log").read_text()
            assert owner.state["state"] == "eval", owner.state.get("last_outcome")
            decisions = status()["current"]["decisions"]
            return (
                len(decisions) == 4
                and decisions[-1]["status"] == "accepted"
                and decisions[-1]["selected"] == "hold"
            )

        wait_for(finished, 150)
        np.testing.assert_allclose(streams.value("right/q"), samples[0], atol=0.003)
        owner.request({"cmd": "stop"})
        state = owner.wait_state(lambda s: s.get("state") == "viewing", 90)
        assert state["last_outcome"]["exitcode"] == 0
        assert state["last_outcome"]["outcome"] == "stopped"
        assert client.wait(timeout=15) == 0, (tmp_path / "client.log").read_text()
        report = launch_report(runtime, launch)
        (tmp_path / "report.json").write_text(json.dumps(report, indent=2))

        assert [(a["skill"], a["design_revision"], a["outcome"]) for a in report["attempts"]] == [
            ("sweep", 2, "returned"),
            ("restore", 1, "returned"),
        ]
        episode = recording(tmp_path / "datasets", report)
        assert episode and episode["episode_index"] == 0
        verify_motion(tmp_path, report, episode, samples)
        assert scores(runtime, launch) == ({}, "no review")
        if native:
            from dual_flexiv_control.harbor.cli import main

            archive = tmp_path / "archive"
            common = [
                "--runtime-dir",
                str(runtime),
                "--launch",
                launch,
                "--datasets",
                str(tmp_path / "datasets"),
            ]
            assert main(["export", *common, "--out", str(archive)]) == 0
            assert (
                main(
                    [
                        "trajectory",
                        *common,
                        "--atif-version",
                        "1",
                        "--out",
                        str(tmp_path / "trajectory.json"),
                    ]
                )
                == 0
            )
            trace = archive / "agent/trajectory.atif.jsonl"
            assert not (archive / "verifier/reward.json").exists()
            manifest = json.loads((archive / "manifest.json").read_text())
            assert manifest["recording"] == episode
            for path, digest in manifest["sha256"].items():
                assert hashlib.sha256((archive / path).read_bytes()).hexdigest() == digest
        verify_trace(trace, report, calls, native)


def verify_motion(tmp_path, report, episode, samples):
    import pyarrow.parquet as pq

    dataset = tmp_path / "datasets" / episode["dataset"]
    decisions = report["decisions"]
    assert [d["selected"] for d in decisions] == ["sweep", "sweep", "restore", "hold"]
    assert all(d["status"] == "accepted" for d in decisions)
    assert [(a["start_row"], a["end_row"]) for a in report["attempts"]] == [(0, 120), (120, 240)]
    # Bound the full-rate samples to the active control interval. The sim
    # source resumes its idle sinusoid the instant control is released.
    table = pq.read_table(
        dataset / "full_rate_proprio/episode_000000/samples.parquet",
        filters=[
            ("stream", "=", "right/q"),
            ("timestamp_ns", ">=", decisions[0]["t_ns"]),
            ("timestamp_ns", "<=", decisions[-1]["t_ns"]),
        ],
    )
    times = table["timestamp_ns"].to_numpy()
    q = np.array(table["values"].to_pylist())
    assert len(q) > 400 and np.all(np.diff(times) > 0)
    first, second = report["attempts"]
    start = samples[0]
    for mask, goal in [
        (times < first["started_ns"], start),
        ((times >= first["ended_ns"]) & (times < second["started_ns"]), samples[2]),
        (times >= second["ended_ns"], start),
    ]:
        assert mask.any()
        assert np.max(np.abs(q[mask] - goal)) < 0.001
    np.testing.assert_allclose(np.ptp(q, axis=0), [0, 0, 0, 0, 0, 0.06, 0], atol=0.001)
    assert np.max(np.abs(np.diff(q[:, 5]))) < 0.005

    # Check the recorded target path independently of the tool outputs.
    data = pq.read_table(dataset / "data", columns=["action", "observation.state"])
    features = json.loads((dataset / "meta/info.json").read_text())["features"]
    target = np.array(data["action"].to_pylist())[:, features["action"]["names"].index("right.q_d.5")]
    measured = np.array(data["observation.state"].to_pylist())[
        :, features["observation.state"]["names"].index("right.q.5")
    ]
    for path in (target, measured):
        assert path.max() - start[5] == pytest.approx(0.06, abs=0.001)
        assert path.min() == pytest.approx(start[5], abs=0.001)
        assert path[-1] == pytest.approx(start[5], abs=0.001)
    metrics = {
        "launch": report["launch_id"],
        "samples": len(q),
        "excursion_rad": float(samples[2][5] - start[5]),
        "return_error_rad": float(np.max(np.abs(samples[-1] - start))),
        "peak_recorded_tracking_error_rad": float(np.max(np.abs(target - measured))),
    }
    assert metrics["peak_recorded_tracking_error_rad"] < 0.01
    (tmp_path / "measurements.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


def verify_trace(path, report, calls, native):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(row["session_id"] == report["launch_id"] for row in rows[1:])
    steps = [r["step"] for r in rows if r["type"] == "step"]
    assert [s["step_id"] for s in steps] == list(range(1, len(steps) + 1))
    assert sum(s["source"] == "user" for s in steps) == 4
    actions = [
        (s["extensions"]["org.dfc.robotics"]["decision"], a) for s in steps for a in s.get("actions", [])
    ]
    assert [a["name"] for _, a in actions] == calls
    assert all(a["errored"] is False for _, a in actions)
    choices = [(key, a) for key, a in actions if a["name"] == "choose"]
    assert [(key, a["arguments"]["choice"]) for key, a in choices] == [
        (d["id"], d["selected"]) for d in report["decisions"]
    ]
    if native:
        executions = [
            a.get("extensions", {}).get("org.dfc.robotics", {}).get("attempts", []) for _, a in choices
        ]
        assert [[at["program_sha256"] for at in attempts] for attempts in executions] == [
            [],
            [report["attempts"][0]["program_sha256"]],
            [report["attempts"][1]["program_sha256"]],
            [],
        ]
    assert "data:image" not in path.read_text() and "def run(robot)" not in path.read_text()
