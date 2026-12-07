#!/usr/bin/env python3
"""Command measured Replug qpos, settle, and capture the static stereo camera.

Preview (no hardware):
  .venv/bin/python scripts/capture_camera_reference.py --poses pose_01
Move and capture one pose:
  .venv/bin/python scripts/capture_camera_reference.py --poses pose_01 --execute
Move and capture all five:
  .venv/bin/python scripts/capture_camera_reference.py --poses all --execute

Stop the existing robot/camera session first. Check clearance to each target:
these recorded poses place the gripper near the outlet. This is a bounded joint
move, not a collision planner. The gripper moves to the recorded measured width
after the arm settles. Ctrl-C stops both; completion also stops without returning home.

Uses the installed RDK 1.8 four-argument SendJointPosition, in radians:
https://www.flexiv.com/software/rdk/api/classflexiv_1_1rdk_1_1_robot.html
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK = ROOT / 'outputs/replug_camera_reference/reference_poses.json'


@dataclass(frozen=True)
class Limits:
    joint_speed_deg_s: float = 2.0
    joint_accel_deg_s2: float = 2.0
    joint_tolerance_deg: float = .1
    # Idle RDK dq noise was measured up to 0.30 deg/s while q varied <0.0007 deg.
    # Require position stability as well as this noise-tolerant velocity gate.
    settled_joint_speed_deg_s: float = .5
    settled_joint_range_deg: float = .02
    settled_tcp_speed_mm_s: float = 1.0
    settled_tcp_rotation_deg_s: float = .2
    settle_seconds: float = 1.0
    move_timeout_seconds: float = 180.0
    gripper_speed_m_s: float = .01
    gripper_force_n: float = 25.0
    gripper_tolerance_m: float = .0002
    gripper_settle_seconds: float = .5
    gripper_timeout_seconds: float = 15.0
    # Observed-state abort thresholds, not controller/cartesian speed limits.
    abort_joint_speed_deg_s: float = 3.0
    abort_tcp_speed_mm_s: float = 50.0
    abort_force_n: float = 20.0
    abort_torque_nm: float = 3.0


def vector(value, length, name):
    arr = np.asarray(value, dtype=float)
    if arr.shape != (length,) or not np.isfinite(arr).all():
        raise ValueError(f'{name} must contain {length} finite values')
    return arr


def load_poses(path, requested):
    pack = json.loads(path.read_text())
    if pack.get('active_arm') != 'right' or pack.get('joint_units') != 'radians':
        raise ValueError('Expected right-arm measured positions in radians')
    if pack.get('robot_serial') != 'Rizon4s-062837':
        raise ValueError('Reference pack is not for the right Flexiv Rizon4s-062837')
    if pack.get('joint_order') != [f'J{i}' for i in range(1,8)]:
        raise ValueError('Expected J1–J7 joint order')
    by_id = {p['id']: p for p in pack['poses']}
    ids = list(by_id) if requested == ['all'] else requested
    if not ids or len(ids) != len(set(ids)) or any(i not in by_id for i in ids):
        raise ValueError(f'Choose unique pose IDs from {list(by_id)}, or all')
    poses = [by_id[i] for i in ids]
    for pose in poses:
        vector(pose['right_q_rad'], 7, 'recorded qpos')
        width = vector([pose['right_gripper_width_m']],1,'recorded gripper width')[0]
        if width < 0:
            raise ValueError('Recorded gripper width must be nonnegative')
        for view in ('static_left', 'static_right'):
            source = path.parent / Path(pose['views'][view]['image']).name
            if hashlib.sha256(source.read_bytes()).hexdigest() != pose['views'][view]['sha256']:
                raise ValueError(f'Reference image checksum mismatch: {source}')
    return pack, poses


def snapshot(robot):
    state = robot.states()
    stamp = state.timestamp
    ns = int(stamp[0])*1_000_000_000 + int(stamp[1])
    if ns <= 0:
        raise RuntimeError('Robot timestamp unavailable')
    return dict(host_monotonic_ns=time.monotonic_ns(), robot_timestamp_ns=ns,
                q_rad=vector(state.q,7,'q').tolist(), dq_rad_s=vector(state.dq,7,'dq').tolist(),
                tcp_pose=vector(state.tcp_pose,7,'TCP pose').tolist(),
                tcp_vel=vector(state.tcp_vel,6,'TCP velocity').tolist(),
                external_wrench=vector(state.ext_wrench_in_world,6,'external wrench').tolist())


def check_robot(robot):
    if not robot.connected() or robot.fault() or not robot.estop_released() or robot.recovery():
        raise RuntimeError('Robot disconnected, faulted, in recovery, or E-stop pressed')


def check_motion(sample, limits):
    if np.max(np.abs(np.degrees(sample['dq_rad_s']))) > limits.abort_joint_speed_deg_s:
        raise RuntimeError('Measured joint speed exceeded abort threshold')
    if np.linalg.norm(sample['tcp_vel'][:3])*1000 > limits.abort_tcp_speed_mm_s:
        raise RuntimeError('Measured TCP speed exceeded abort threshold')
    wrench = sample['external_wrench']
    if np.linalg.norm(wrench[:3]) > limits.abort_force_n or np.linalg.norm(wrench[3:]) > limits.abort_torque_nm:
        raise RuntimeError('Measured external wrench exceeded abort threshold')


def settled(sample, target, limits):
    return bool(
        (target is None or np.max(np.abs(np.degrees(np.asarray(sample['q_rad'])-target))) <= limits.joint_tolerance_deg)
        and np.max(np.abs(np.degrees(sample['dq_rad_s']))) <= limits.settled_joint_speed_deg_s
        and np.linalg.norm(sample['tcp_vel'][:3])*1000 <= limits.settled_tcp_speed_mm_s
        and np.degrees(np.linalg.norm(sample['tcp_vel'][3:])) <= limits.settled_tcp_rotation_deg_s)


class QuietWindow:
    """Require sustained low speed AND small measured position range."""
    def __init__(self, limits):
        self.limits = limits
        self.reset()

    def reset(self):
        self.since = None
        self.low = self.high = None

    def update(self, sample, target, now):
        if not settled(sample, target, self.limits):
            self.reset()
            return False
        q = np.asarray(sample['q_rad'])
        if self.since is None:
            self.since, self.low, self.high = now, q.copy(), q.copy()
        self.low = np.minimum(self.low, q)
        self.high = np.maximum(self.high, q)
        if np.max(np.degrees(self.high-self.low)) > self.limits.settled_joint_range_deg:
            self.since, self.low, self.high = now, q.copy(), q.copy()
        return now-self.since >= self.limits.settle_seconds


def wait_for_idle_stability(robot, idle_mode, limits, trace, *, clock=time.monotonic, sleep=time.sleep):
    """Read-only startup check; never enable or stop another controller."""
    quiet = QuietWindow(limits)
    begin = last_fresh = clock()
    previous_stamp = None
    sample = None
    while clock()-begin < 10:
        check_robot(robot)
        if robot.mode() != idle_mode:
            raise RuntimeError('Robot left IDLE during startup; stop the existing controller first')
        sample = snapshot(robot)
        trace.append(sample)
        check_motion(sample, limits)
        now = clock()
        stamp = sample['robot_timestamp_ns']
        if previous_stamp is not None and stamp < previous_stamp:
            raise RuntimeError('Robot timestamp went backwards during startup')
        if stamp != previous_stamp:
            if now-last_fresh > .1:
                quiet.reset()
            previous_stamp, last_fresh = stamp, now
            if quiet.update(sample, None, now):
                return sample
        elif now-last_fresh > .2:
            raise RuntimeError('Robot telemetry has stopped updating during startup')
        sleep(.01)
    speed = float(np.max(np.abs(np.degrees(sample['dq_rad_s']))))
    raise TimeoutError(f'Robot did not become stable in IDLE within 10 s: latest peak |dq|={speed:.3f} deg/s; '
                       f'requires <= {limits.settled_joint_speed_deg_s:g} deg/s and joint range '
                       f'<= {limits.settled_joint_range_deg:g} deg for {limits.settle_seconds:g} s. See startup_trace.json.')


def validate_targets(robot, poses):
    info = robot.info()
    if info.serial_num != 'Rizon4s-062837' or int(info.DoF) != 7 or int(info.DoF_e) != 0:
        raise RuntimeError('Unexpected robot identity or joint count')
    low, high = vector(info.q_min,7,'lower limits'), vector(info.q_max,7,'upper limits')
    if np.any(low >= high):
        raise RuntimeError('Invalid live joint limits')
    for p in poses:
        q = vector(p['right_q_rad'],7,'target')
        if np.any(q < low+np.radians(1)) or np.any(q > high-np.radians(1)):
            raise ValueError(f'{p["id"]} violates live joint limits with 1° margin; target is not clipped')
    return info


def move_and_settle(robot, target, limits, trace, *, clock=time.monotonic, sleep=time.sleep):
    """One discrete bounded target. Do not repeatedly replan the same movement."""
    check_robot(robot)
    check_motion(snapshot(robot), limits)
    active_mode = robot.mode()
    robot.SendJointPosition(target.tolist(), [0.0]*7,
                            [float(np.radians(limits.joint_speed_deg_s))]*7,
                            [float(np.radians(limits.joint_accel_deg_s2))]*7)
    begin = last_fresh = clock()
    quiet = QuietWindow(limits)
    previous_stamp = None
    last_poll = begin
    while clock()-begin < limits.move_timeout_seconds:
        now = clock()
        if now-last_poll > .25:
            raise RuntimeError('Robot monitor stalled for more than 250 ms')
        last_poll = now
        check_robot(robot)
        if not robot.operational() or robot.mode() != active_mode:
            raise RuntimeError('Robot stopped being operational or control mode changed')
        sample = snapshot(robot)
        trace.append(sample)
        check_motion(sample, limits)
        stamp = sample['robot_timestamp_ns']
        if previous_stamp is not None and stamp < previous_stamp:
            raise RuntimeError('Robot timestamp went backwards')
        if stamp != previous_stamp:
            # A long telemetry gap cannot count toward the settled window.
            if now-last_fresh > .1:
                quiet.reset()
            previous_stamp, last_fresh = stamp, now
            if quiet.update(sample, target, now):
                return sample
        elif now-last_fresh > .2:
            raise RuntimeError('Robot telemetry has stopped updating')
        sleep(.01)
    raise TimeoutError('Target did not settle before timeout; no capture accepted')


class StaticCamera:
    """Existing rectified ZED RGB source, with native image timestamp metadata."""
    def __init__(self, serial=None):
        self.serial = serial
        self.source = None
        self.last_stamp = 0

    def open(self):
        import pyzed.sl as sl
        from dual_flexiv_control.configs import CameraCfg
        from dual_flexiv_control.interfaces.zed.source import ZedSource
        devices = sl.Camera.get_device_list()
        serials = [int(d.serial_number) for d in devices]
        if not serials:
            raise RuntimeError(
                'No ZED camera is visible to the SDK. Connect the static ZED to this '
                'machine over USB 3 and check its power/cable. --camera-serial only '
                'selects a detected camera; it cannot fix an empty device list. '
                'The robot has not been enabled by this script.'
            )
        if self.serial is None:
            if len(serials) != 1:
                raise RuntimeError(f'Expected one static ZED; connected serials: {serials}. Pass --camera-serial.')
            self.serial = serials[0]
        if self.serial not in serials:
            raise RuntimeError(f'ZED {self.serial} is not connected')
        self.source = ZedSource(CameraCfg(model='zed2', placement='static', serial=str(self.serial),
            auto_serial=False, resolution='HD720', width=1280, height=720, fps=30., depth_mode='NONE', views=['left','right']))
        self.source.open()
        info = self.source._cam.get_camera_information()
        cfg = info.camera_configuration
        self.metadata = dict(serial=int(info.serial_number), model=str(info.camera_model),
                             resolution=[1280,720], fps=float(cfg.fps), rectified=True, color_order='RGB')
        self.metadata['intrinsics'] = {}
        for side in ('left','right'):
            c = getattr(cfg.calibration_parameters, side+'_cam')
            self.metadata['intrinsics'][side] = {k:float(getattr(c,k)) for k in ('fx','fy','cx','cy')}
        # Validate image delivery and allow exposure to stabilize before enabling.
        for _ in range(15):
            self.read()

    def read(self):
        deadline = time.monotonic()+3
        while time.monotonic()<deadline:
            start = time.monotonic_ns()
            frames = self.source.read()
            if frames is not None:
                stamp = int(self.source._cam.get_timestamp(self.source._sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
                if stamp <= self.last_stamp:
                    continue
                self.last_stamp = stamp
                if any(frames[v].shape != (720,1280,3) or frames[v].dtype != np.uint8 for v in ('left','right')):
                    raise RuntimeError('Unexpected camera frame format')
                return frames, dict(sdk_image_timestamp_ns=stamp, host_grab_start_ns=start, host_grab_end_ns=time.monotonic_ns())
            time.sleep(.005)
        raise TimeoutError('No fresh static stereo frame')

    def close(self):
        if self.source is not None:
            self.source.close()


def gripper_snapshot(gripper):
    state = gripper.states()
    width, force = vector([state.width,state.force],2,'gripper telemetry')
    if width < 0:
        raise RuntimeError('Negative measured gripper width')
    return dict(host_monotonic_ns=time.monotonic_ns(),width_m=float(width),force_n=float(force),
                is_moving=bool(state.is_moving))


def gripper_matches(sample, width, limits):
    return not sample['is_moving'] and abs(sample['width_m']-width) <= limits.gripper_tolerance_m


def validate_gripper(gripper, poses, limits):
    params = gripper.params()
    result = {k:float(getattr(params,k)) for k in ('min_width','max_width','min_vel','max_vel','min_force','max_force')}
    if not np.isfinite(list(result.values())).all():
        raise RuntimeError('Invalid gripper device limits')
    for lo,hi in (('min_width','max_width'),('min_vel','max_vel'),('min_force','max_force')):
        if result[lo] > result[hi]:
            raise RuntimeError('Invalid gripper device limit ordering')
    for pose in poses:
        width = vector([pose['right_gripper_width_m']],1,'gripper target')[0]
        if not params.min_width <= width <= params.max_width:
            raise ValueError(f'{pose["id"]}: recorded gripper width {width:g} m outside device limits; not clipped')
    for name,value,lo,hi in [('speed',limits.gripper_speed_m_s,params.min_vel,params.max_vel),
                              ('force',limits.gripper_force_n,params.min_force,params.max_force)]:
        if not lo <= value <= hi:
            raise ValueError(f'Gripper {name} {value:g} outside device limits [{lo:g}, {hi:g}]')
    return result


def move_gripper_and_settle(robot, gripper, width, target, limits, trace, *, clock=time.monotonic, sleep=time.sleep):
    check_robot(robot)
    active_mode = robot.mode()
    gripper.Move(float(width),limits.gripper_speed_m_s,limits.gripper_force_n)
    begin = last_fresh = last_poll = clock()
    previous_stamp = None
    quiet = QuietWindow(limits)
    grip_since = None
    while clock()-begin < limits.gripper_timeout_seconds:
        now = clock()
        if now-last_poll > .25:
            raise RuntimeError('Robot monitor stalled during gripper movement')
        last_poll = now
        check_robot(robot)
        if not robot.operational() or robot.mode() != active_mode:
            raise RuntimeError('Robot control mode changed during gripper movement')
        arm = snapshot(robot)
        grip = gripper_snapshot(gripper)
        trace.append(dict(**arm,gripper=grip,phase='gripper_settle'))
        check_motion(arm,limits)
        stamp = arm['robot_timestamp_ns']
        if previous_stamp is not None and stamp < previous_stamp:
            raise RuntimeError('Robot timestamp went backwards during gripper movement')
        if stamp != previous_stamp:
            if now-last_fresh > .1:
                quiet.reset()
                grip_since = None
            previous_stamp, last_fresh = stamp, now
            arm_ready = quiet.update(arm,target,now)
            grip_since = (now if grip_since is None else grip_since) if gripper_matches(grip,width,limits) else None
            if arm_ready and grip_since is not None and now-grip_since >= limits.gripper_settle_seconds:
                return grip
        elif now-last_fresh > .2:
            raise RuntimeError('Robot telemetry stopped during gripper movement')
        sleep(.02)
    raise TimeoutError(f'Gripper/arm did not settle: requested {width*1000:.2f} mm, '
                       f'measured {grip["width_m"]*1000:.2f} mm, moving={grip["is_moving"]}')


def capture_settled(robot, camera, target, limits, *, gripper=None, gripper_width=None):
    # Discard two newly grabbed pairs after settling, then bracket the accepted
    # stereo pair with measured robot states. This is software, not hardware sync.
    active_mode = robot.mode()
    for _ in range(3):
        check_robot(robot)
        if not robot.operational() or robot.mode() != active_mode:
            raise RuntimeError('Robot control mode changed before capture')
        before = snapshot(robot)
        check_motion(before,limits)
        if not settled(before,target,limits):
            raise RuntimeError('Robot left target before capture')
        grip_before = gripper_snapshot(gripper) if gripper is not None else None
        if grip_before is not None and not gripper_matches(grip_before,gripper_width,limits):
            raise RuntimeError('Gripper left target before capture')
        frames, timing = camera.read()
        after = snapshot(robot)
        grip_after = gripper_snapshot(gripper) if gripper is not None else None
        if grip_after is not None and not gripper_matches(grip_after,gripper_width,limits):
            raise RuntimeError('Gripper moved or left target during capture')
        check_robot(robot)
        if not robot.operational() or robot.mode() != active_mode:
            raise RuntimeError('Robot control mode changed during capture')
        check_motion(after,limits)
        if not settled(after,target,limits) or after['robot_timestamp_ns'] <= before['robot_timestamp_ns']:
            raise RuntimeError('Robot moved or telemetry stalled during capture')
        if (after['host_monotonic_ns']-before['host_monotonic_ns'])/1e9 > .25:
            raise RuntimeError('Camera capture took >250 ms; image/state association rejected')
    return frames, dict(camera_timing=timing, robot_before=before, robot_after=after,
                        gripper_before=grip_before,gripper_after=grip_after,
                        max_bracketing_joint_error_deg=float(max(np.max(np.abs(np.degrees(np.asarray(s['q_rad'])-target))) for s in (before,after))))


def save_images(output, pose, frames, pack_path):
    from PIL import Image
    images = {}
    for side, array in frames.items():
        view = 'static_'+side
        image = Image.fromarray(array)
        image.save(output/f'{view}.png')
        ref_path = pack_path.parent/Path(pose['views'][view]['image']).name
        with Image.open(ref_path) as ref:
            reference = ref.convert('RGB')
            if image.size != reference.size:
                raise ValueError('Live and reference resolution differ')
            reference.save(output/f'{view}_reference.png')
            Image.blend(reference,image,.5).save(output/f'{view}_overlay.png')
        images[view] = dict(live=f'{view}.png', reference=f'{view}_reference.png', overlay=f'{view}_overlay.png',
                            sha256=hashlib.sha256((output/f'{view}.png').read_bytes()).hexdigest())
    return images


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def execute(robot, rdk, camera, poses, pack_path, output, limits):
    """Own only this arm; always Stop after attempting Enable, including failures."""
    report = dict(status='starting', robot_serial='Rizon4s-062837', limits=asdict(limits), captures=[],
                  gripper='match recorded measured width; 25 N Move force setting, not recorded grasp force',
                  synchronization='Software-bracketed states; no hardware trigger',
                  reference_pack_sha256=hashlib.sha256(pack_path.read_bytes()).hexdigest())
    claimed = False
    gripper = None
    trace = []
    startup_trace = []
    try:
        info = validate_targets(robot,poses)
        check_robot(robot)
        if robot.mode() != rdk.Mode.IDLE:
            raise RuntimeError('Robot is not IDLE; stop the existing controller first')
        initial = snapshot(robot)
        report['initial_state'] = initial
        check_motion(initial, limits)
        print('Waiting for stable measured joints in IDLE ...',flush=True)
        report['stable_startup_state'] = wait_for_idle_stability(robot,rdk.Mode.IDLE,limits,startup_trace)
        tool = rdk.Tool(robot)
        if tool.name() != 'Flexiv-GN01':
            raise RuntimeError('Expected active Elements tool Flexiv-GN01; verify payload profile first')
        params = tool.params()
        values = np.asarray([params.mass,*params.CoM,*params.inertia,*params.tcp_location],dtype=float)
        if not np.isfinite(values).all() or params.mass < 0:
            raise RuntimeError('Invalid active tool parameters')
        report['tool'] = dict(name=tool.name(), mass_kg=float(params.mass), tcp_location=list(params.tcp_location))
        camera.open()  # Fail before enabling if the camera is absent/busy.
        report['camera'] = camera.metadata
        check_robot(robot)
        if robot.mode() != rdk.Mode.IDLE:
            raise RuntimeError('Another controller changed mode during camera startup')
        report['before_enable_state'] = wait_for_idle_stability(robot,rdk.Mode.IDLE,limits,startup_trace)
        claimed = True
        robot.Enable()
        deadline = time.monotonic()+30
        while not robot.operational():
            check_robot(robot)
            if time.monotonic()>deadline:
                raise TimeoutError('Robot did not become operational')
            time.sleep(.02)
        gripper = rdk.Gripper(robot)
        gripper.Enable('Flexiv-GN01')
        report['gripper_device_limits'] = validate_gripper(gripper,poses,limits)
        report['initial_gripper_state'] = gripper_snapshot(gripper)
        robot.SwitchMode(rdk.Mode.NRT_JOINT_IMPEDANCE)
        if robot.mode() != rdk.Mode.NRT_JOINT_IMPEDANCE:
            raise RuntimeError('Robot did not enter joint impedance mode')
        robot.SetJointImpedance((.4*vector(info.K_q_nom,7,'nominal stiffness')).tolist(),[.8]*7)
        for pose in poses:
            target = vector(pose['right_q_rad'],7,'target')
            folder = output/pose['id']
            folder.mkdir()
            print(f'{pose["id"]}: commanding measured qpos; joint limit 2°/s',flush=True)
            first = len(trace)
            settled_state = move_and_settle(robot,target,limits,trace)
            width = float(pose['right_gripper_width_m'])
            print(f'{pose["id"]}: matching recorded gripper opening {width*1000:.2f} mm',flush=True)
            grip_state = move_gripper_and_settle(robot,gripper,width,target,limits,trace)
            frames, capture = capture_settled(robot,camera,target,limits,gripper=gripper,gripper_width=width)
            capture.update(pose_id=pose['id'], episode_index=pose['episode_index'], frame_index=pose['frame_index'],
                           target_q_rad=target.tolist(), settled_state=settled_state,
                           target_gripper_width_m=width,settled_gripper_state=grip_state,
                           reference_gripper_force_n=pose.get('right_gripper_force_n'),
                           images=save_images(folder,pose,frames,pack_path))
            write_json(folder/'capture.json',capture)
            report['captures'].append(capture)
            write_json(folder/'motion_trace.json',trace[first:])
            write_json(output/'run.json',report)
            print(f'{pose["id"]}: captured; joint error {capture["max_bracketing_joint_error_deg"]:.4f}°',flush=True)
        report['status'] = 'completed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        try:
            if claimed:
                robot.Stop()
        except Exception as exc:
            report['status'] = 'failed'
            report['stop_error'] = str(exc)
            raise
        finally:
            try:
                if gripper is not None:
                    try:
                        gripper.Stop()
                    except Exception as exc:
                        report['status'] = 'failed'
                        report['gripper_stop_error'] = str(exc)
                        raise
            finally:
                try:
                    camera.close()
                finally:
                    write_json(output/'run.json',report)
                    write_json(output/'motion_trace.json',trace)
                    write_json(output/'startup_trace.json',startup_trace)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--poses',nargs='+',default=['pose_01'],help='Pose IDs in movement order, or all (default: pose_01)')
    parser.add_argument('--reference-pack',type=Path,default=DEFAULT_PACK)
    parser.add_argument('--camera-serial',type=int,help='Static ZED serial; required if several ZEDs are connected')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--execute',action='store_true',help='Enable and move the right arm; otherwise only preview offline')
    args = parser.parse_args(argv)
    pack, poses = load_poses(args.reference_pack,args.poses)
    for p in poses:
        print(f'{p["id"]}: demo {p["episode_index"]}, frame {p["frame_index"]}, measured radians {p["right_q_rad"]}; gripper {p["right_gripper_width_m"]*1000:.2f} mm')
    print('Right arm Rizon4s-062837. Joint speed ≤2°/s, acceleration ≤2°/s². Gripper: recorded width, 10 mm/s, 25 N.')
    if not args.execute:
        print('Offline preview only. Add --execute to move and capture.')
        return 0
    import flexivrdk
    output = args.output_dir or ROOT/'outputs/replug_camera_live'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output.mkdir(parents=True,exist_ok=False)
    print(f'Output: {output}',flush=True)
    def interrupt(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous = signal.signal(signal.SIGTERM,interrupt)
    try:
        robot = flexivrdk.Robot(pack['robot_serial'])
        execute(robot,flexivrdk,StaticCamera(args.camera_serial),poses,args.reference_pack,output,Limits())
    finally:
        signal.signal(signal.SIGTERM,previous)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
