"""Run the same run(robot) program through an existing DFC stream-policy session.

Requires the repository's dfc_policy_client on PYTHONPATH. --preflight reads live
telemetry/perception and plans up to the first action without sending commands.
Without it, waits for a stream eval. Motion samples and sending both run at 100 Hz.

--policy names the policy config the eval is started with, when that policy asks
for extra streams (policy.streams, e.g. wooden_jenga's depth streams): the
program then reads them with robot.stream(). They exist only during the run, so
a --preflight never has them.
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from dfc_policy_client import PolicyClient
from dfc_policy_client.streams import Streams
from dual_flexiv_control.configs import PolicyToolsCfg
from dual_flexiv_control.layout import DFCStateActionLayout
from dual_flexiv_control.scene_depth import resting_depth_shot
from dual_flexiv_control.policy.code import CodePolicy, Robot, compile_program, resolve_program
from dual_flexiv_control.policy_streams import PolicyStreamReader, policy_stream_names
from dual_flexiv_control.session import compose_config, read_state
from dual_flexiv_control.tools import build_tools


COMMAND_RATE_HZ = 100.0
#: results[...]["status"] that counts as success, per program.
SUCCESS_STATUS = {"wooden_jenga": "removed", "wooden_jenga_right": "pushed", "wooden_jenga_sweep": "pushed","jenga_take_block": "removed",
                  "wrist_camera_poses": "done"}


def status(results):
    """The program's current status: the first results entry that reports one."""
    for value in results.values():
        if isinstance(value, dict) and "status" in value:
            return value["status"]
    return None

def observation(streams, side):
    q = streams.value(f"{side}/q", max_age_s=0.2)
    if q is None:
        raise RuntimeError("joint telemetry is stale")
    out = {"observation.state": q}
    if streams.has(f"{side}/wrench_world"):
        wrench = streams.value(f"{side}/wrench_world", max_age_s=0.2)
        if wrench is not None:  # a program that needs it stops if it is missing
            out[f"observation.wrench.{side}"] = wrench
    if streams.has(f"{side}/gripper"):
        gripper = streams.value(f"{side}/gripper", max_age_s=0.5)
        if gripper is not None:  # measured finger opening [m]
            out[f"observation.gripper.{side}"] = float(gripper[0])
    names =("cam/static/left", "cam/static/right")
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
    # The rig's own stereo depth, read only if the program asks for it and only
    # handed over when its frame shows the arm where it stands now.
    out["scene_depth"] = lambda: resting_depth_shot(streams, [side])
    return out


def make_policy(args, live=False):
    cfg = compose_config(["rig=right_wrist", "policy=stream", "task=pick_orange_sponge"])
    tools = PolicyToolsCfg(sam3_url=args.sam3_url, foundationstereo_url=args.stereo_url,
                           foundationstereo_fast_url=args.stereo_fast_url, timeout_s=120)
    layout = DFCStateActionLayout.from_arms(cfg.arms, ["q"], ["right"])
    robot = Robot(layout, {"right": layout.state_slice("right", "q")}, {}, COMMAND_RATE_HZ,
                  tools=build_tools(tools))
    robot.parameters = json.loads(Path(args.parameters).read_text())
    if live and args.policy:
        # The streams this run's policy asked for, by the names in its config.
        names = policy_stream_names(compose_config(["rig=right_wrist", f"policy={args.policy}"]).policy)
        state = read_state(args.runtime_dir)
        if names and state is not None:
            robot._policy_streams = PolicyStreamReader(args.runtime_dir, state["run_id"], names)
    path = resolve_program(args.program)
    return CodePolicy(compile_program(path.read_text(), str(path)), robot, chunk_steps=1, name=args.program)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_dir")
    parser.add_argument("parameters")
    parser.add_argument("--program", default="pick_orange_sponge")
    parser.add_argument("--policy", default="",
                        help="the eval's policy config, if it asks for extra streams")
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
        policy = make_policy(args, live=True)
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
                current = status(policy.robot.results)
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
            expected = SUCCESS_STATUS.get(args.program, "lift_verified")
            if args.program == "wooden_jenga" and policy.robot.parameters.get("jenga", {}).get("poke_only", False):
                expected = "pushed"
            success = error is None and policy.finished and status(policy.robot.results) == expected
            if episode.active:
                episode.done(success=success, note=error or json.dumps(policy.robot.results))
            print(json.dumps(result), flush=True)
        break


if __name__ == "__main__":
    main()
