"""Run the same run(robot) program through an existing DFC stream-policy session.

Requires the repository's dfc_policy_client on PYTHONPATH. --preflight reads live
telemetry/perception and plans up to the first action without sending commands.
Without it, waits for a stream eval. Motion samples and sending both run at 100 Hz.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from dfc_policy_client import PolicyClient
from dfc_policy_client.streams import Streams
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.policy.code import CodePolicy, Robot, compile_program, resolve_program
from dual_flexiv_control.session import compose_config
from dual_flexiv_control.tools import build_tools


COMMAND_RATE_HZ = 100.0

def observation(streams, side):
    q = streams.value(f"{side}/q", max_age_s=0.2)
    if q is None:
        raise RuntimeError("joint telemetry is stale")
    out = {"observation.state": q}
    names = ("cam/static/left", "cam/static/right")
    frames = [streams.latest(name) for name in names]
    # The ZED publishes both views with the same capture timestamp, but writes
    # their rings separately. Reading across publication must use the newest
    # complete pair, rather than mixing captures or aborting the episode.
    if all(frame.n for frame in frames) and frames[0].t_ns[-1] == frames[1].t_ns[-1]:
        indices = (-1, -1)
    else:
        frames = [streams.last(name, 4) for name in names]
        common, left, right = np.intersect1d(
            frames[0].t_ns, frames[1].t_ns, return_indices=True)
        if not common.size:
            raise RuntimeError("no matching stereo capture in camera history")
        indices = (int(left[-1]), int(right[-1]))
    now_ns = time.monotonic_ns()
    for view, name, frame, index in zip(("left", "right"), names, frames, indices):
        if now_ns - int(frame.t_ns[index]) > 250_000_000:
            raise RuntimeError(f"camera {name} is stale")
        out[f"observation.images.static_{view}"] = frame.data[index].reshape(streams.info(name).sample_shape)
    return out


def make_policy(args):
    cfg = compose_config(["rig=right_wrist", "policy=pick_orange_sponge", "task=pick_orange_sponge"])
    cfg.policy.code.tools.sam3_url = args.sam3_url
    cfg.policy.code.tools.foundationstereo_url = args.stereo_url
    cfg.policy.code.tools.foundationstereo_fast_url = args.stereo_fast_url
    cfg.policy.code.tools.timeout_s = 120
    layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, COMMAND_RATE_HZ,
                  tools=build_tools(cfg.policy.code.tools))
    robot.parameters = json.loads(Path(args.parameters).read_text())
    path = resolve_program(args.program)
    return CodePolicy(compile_program(path.read_text(), str(path)), robot, chunk_steps=1, name=args.program)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_dir")
    parser.add_argument("parameters")
    parser.add_argument("--program", default="pick_orange_sponge")
    parser.add_argument("--sam3-url", default="http://127.0.0.1:28091")
    parser.add_argument("--stereo-url", default="http://127.0.0.1:28092")
    parser.add_argument("--stereo-fast-url", default="http://127.0.0.1:28093")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--report", default="/tmp/sponge-policy-result.json")
    args = parser.parse_args()
    if args.preflight:
        with Streams.open(args.runtime_dir) as streams:
            policy = make_policy(args)
            row = policy.infer(observation(streams, "right"))
            print(json.dumps({"preflight": "passed", "first_action": row.tolist(), "results": policy.robot.results}), flush=True)
        return
    client = PolicyClient(args.runtime_dir, name=args.program)
    for episode in client.episodes():
        if episode.sides != ["right"] or episode.dof("right") != 7:
            episode.done(success=False, note="policy requires exactly the seven-DOF right arm")
            break
        policy = make_policy(args)
        held = {"q": episode.wait_q("right"), "grip": None}
        lock, stop = threading.Lock(), threading.Event()
        failures = []
        # Repost only the last accepted program target while perception/planning
        # runs. Stop on stale telemetry or transport rejection.
        def sender():
            rate = episode.rate(COMMAND_RATE_HZ)
            try:
                while episode.active and not stop.is_set():
                    with lock:
                        q, grip = held["q"].copy(), held["grip"]
                    episode.q("right", max_age_s=0.2)  # require live telemetry
                    if episode.rejected:
                        raise RuntimeError(f"target rejected: {episode.status}")
                    episode.command({"right": q}, None if grip is None else {"right": grip})
                    rate.sleep()
            except Exception as exc:
                failures.append(str(exc))
                stop.set()
        thread = threading.Thread(target=sender, daemon=True)
        thread.start()
        error = None
        try:
            rate, stage = episode.rate(COMMAND_RATE_HZ), None
            while episode.active and not stop.is_set():
                row = policy.infer(observation(episode.streams, "right"))[0]
                if not episode.active or stop.is_set():
                    break
                with lock:
                    held["q"], held["grip"] = row[:7].copy(), float(row[7])
                current = policy.robot.results.get("sponge_pick", {}).get("status")
                if current != stage:
                    stage = current
                    print(json.dumps(policy.robot.results), flush=True)
                if policy.finished:
                    break
                rate.sleep()
            if failures:
                raise RuntimeError(failures[0])
        except Exception as exc:
            error = str(exc)
            print("POLICY_ERROR", error, flush=True)
        finally:
            stop.set()
            thread.join(timeout=2)
            result = {"results": policy.robot.results, "error": error, "stream_status": episode.status,
                      "finished": policy.finished, "dry_run": episode.dry_run, "time": time.time()}
            Path(args.report).write_text(json.dumps(result, indent=2))
            success = error is None and policy.robot.results.get("sponge_pick", {}).get("status") == "lift_verified"
            if episode.active:
                episode.done(success=success, note=error or json.dumps(policy.robot.results))
            print(json.dumps(result), flush=True)
        break


if __name__ == "__main__":
    main()
