#!/usr/bin/env python3
"""Read-only ZED stream and Flexiv pose telemetry for the localhost overlay.

No Enable, Stop, mode changes, joint commands, or gripper commands are issued.
The viewer is a visual aid, not a robot power-isolation or mechanical-safety system.
Run after stopping other ZED consumers; Ctrl-C closes only this camera connection.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import multiprocessing
import queue
import time

import cv2
import numpy as np

from capture_camera_reference import ROOT, DEFAULT_PACK, StaticCamera, load_poses

SITE=ROOT/'sites/replug-first-frames/dist'
OUTPUT=SITE/'assets/live-overlay'
RUNTIME=ROOT/'outputs/replug_camera_live/live_overlay'


def atomic_write(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path, data):
    atomic_write(path,(json.dumps(data,allow_nan=False)+'\n').encode())


def read_robot_status(robot, target):
    state=robot.states()
    q=np.asarray(state.q,dtype=float)
    if q.shape!=(7,) or not np.isfinite(q).all():
        raise RuntimeError('Invalid joint telemetry')
    timestamp=state.timestamp
    return dict(status='connected',sampled_at=time.time(),q_rad=q.tolist(),
        robot_timestamp_ns=int(timestamp[0])*1_000_000_000+int(timestamp[1]),
        max_joint_error_deg=float(np.degrees(abs(q-target)).max()),
        mode=str(robot.mode()),operational=bool(robot.operational()),
        stopped=bool(robot.stopped()),fault=bool(robot.fault()))


def build_config(pose):
    # Freeze a mount-only reference transform from the latest completed capture.
    # Never track the gripper or silently refit while someone is changing it.
    latest=None
    for path in sorted((ROOT/'outputs/replug_camera_live').glob('*/run.json')):
        run=json.loads(path.read_text())
        if run['status']=='completed' and any(c['pose_id']==pose['id'] for c in run['captures']):
            latest=path.parent.name
    transforms={}
    for view in ('static_left','static_right'):
        path=ROOT/'outputs/replug_camera_live/mount_hypothesis'/str(latest)/pose['id']/f'{pose["id"]}_{view}_measurements.json'
        fit=json.loads(path.read_text()) if path.exists() else {}
        transforms[view]=dict(available=bool(fit.get('available',False)),
            matrix=fit.get('reference_to_live_matrix'),confidence=fit.get('confidence','unavailable'),
            source_run=latest,inliers=fit.get('inliers',0))
    return dict(pose_id=pose['id'],episode_index=pose['episode_index'],frame_index=pose['frame_index'],
        target_q_rad=pose['right_q_rad'],target_gripper_width_m=pose['right_gripper_width_m'],
        references={v:'assets/references/'+Path(pose['views'][v]['image']).name for v in ('static_left','static_right')},
        transforms=transforms,camera_serial=39327923,width=1280,height=720,
        commands_enabled=False,pose_tolerance_deg=.1)


def telemetry_worker(serial,target,stop,readings):
    """Separate process: a disconnected RDK client must not block camera frames."""
    import flexivrdk
    robot=None;last_stamp=None;last_change=time.monotonic()
    while not stop.is_set():
        try:
            if robot is None:
                robot=flexivrdk.Robot(serial);last_stamp=None;last_change=time.monotonic()
            if not robot.connected():raise RuntimeError('Robot disconnected')
            reading=read_robot_status(robot,np.asarray(target))
            stamp=reading['robot_timestamp_ns']
            if stamp!=last_stamp:last_stamp=stamp;last_change=time.monotonic()
            if time.monotonic()-last_change>.5:reading['status']='stale'
            delay=.2
        except Exception as exc:
            reading={'status':'unavailable','error':str(exc),'sampled_at':time.time()}
            robot=None;delay=5.
        try:
            readings.put_nowait(reading)
        except queue.Full:
            try:readings.get_nowait()
            except queue.Empty:pass
            try:readings.put_nowait(reading)
            except queue.Full:pass
        stop.wait(delay)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pose',default='pose_05')
    parser.add_argument('--camera-serial',type=int,default=39327923)
    parser.add_argument('--fps',type=float,default=5.)
    args=parser.parse_args(argv)
    if not 1 <= args.fps <= 10:parser.error('--fps must be between 1 and 10')
    pack,poses=load_poses(DEFAULT_PACK,[args.pose]);pose=poses[0]
    OUTPUT.mkdir(parents=True,exist_ok=True);RUNTIME.mkdir(parents=True,exist_ok=True)
    lock=(RUNTIME/'worker.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUNTIME/'worker.pid').write_text(str(os.getpid())+'\n')
    config=build_config(pose);config['camera_serial']=args.camera_serial
    write_json(OUTPUT/'config.json',config)
    context=multiprocessing.get_context('spawn');stop=context.Event();robot_status={'status':'connecting'}
    def on_signal(signum,frame):stop.set()
    signal.signal(signal.SIGINT,on_signal);signal.signal(signal.SIGTERM,on_signal)
    readings=context.Queue(maxsize=1)
    monitor=context.Process(target=telemetry_worker,args=(pack['robot_serial'],pose['right_q_rad'],stop,readings),daemon=True)
    monitor.start()
    camera=StaticCamera(args.camera_serial);seq=0;phase='starting';last_error=None
    write_json(OUTPUT/'status.json',dict(status=phase,sequence=0,published_at=time.time(),commands_enabled=False))
    try:
        camera.open();phase='live'
        print(f'Read-only overlay: {args.pose}; http://127.0.0.1:8768/live-overlay.html',flush=True)
        while not stop.is_set():
            start=time.monotonic()
            images,timing=camera.read()
            stereo=np.concatenate([images['left'],images['right']],axis=0)
            ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(stereo,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
            if not ok:raise RuntimeError('JPEG encoding failed')
            seq+=1;name=f'frame_{seq%20:02d}.jpg'
            atomic_write(OUTPUT/name,jpeg.tobytes())
            while True:
                try:robot_status=readings.get_nowait()
                except queue.Empty:break
            reading=robot_status.copy()
            # These two side-by-side-in-time views come from a single ZED grab;
            # one stacked JPEG keeps them together in the browser.
            write_json(OUTPUT/'status.json',dict(status='live',sequence=seq,published_at=time.time(),
                frame='assets/live-overlay/'+name,robot=reading,timing=timing,commands_enabled=False))
            stop.wait(max(0,1/args.fps-(time.monotonic()-start)))
    except Exception as exc:
        phase='error';last_error=str(exc)
        raise
    finally:
        stop.set()
        try:camera.close()
        finally:
            write_json(OUTPUT/'status.json',dict(status='error' if phase=='error' else 'stopped',
                error=last_error,sequence=seq,published_at=time.time(),commands_enabled=False))
            (RUNTIME/'worker.pid').unlink(missing_ok=True)
            monitor.join(timeout=1.)
            if monitor.is_alive():
                monitor.terminate()
                monitor.join(timeout=1.)
            readings.close()
            lock.close()


if __name__=='__main__':main()
