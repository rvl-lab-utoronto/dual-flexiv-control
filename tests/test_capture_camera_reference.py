"""Hardware-free checks of measured-qpos command, settle, capture, and cleanup."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('capture_camera_reference',Path(__file__).resolve().parents[1]/'scripts/capture_camera_reference.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class Clock:
    t = 0.
    def now(self): return self.t
    def sleep(self,dt): self.t += dt


class Robot:
    def __init__(self):
        self.q = [0.]*7
        self.dq = [0.]*7
        self.commands = []
        self.calls = []
        self.tick = 0
        self.frozen = False
        self.active_mode = 'IDLE'
    def connected(self): return True
    def fault(self): return False
    def estop_released(self): return True
    def recovery(self): return False
    def operational(self): return True
    def mode(self): return self.active_mode
    def states(self):
        self.tick += 0 if self.frozen else 1
        return NS(timestamp=(1,self.tick*1_000_000),q=self.q.copy(),dq=self.dq.copy(),tcp_pose=[0,0,0,1,0,0,0],tcp_vel=[0.]*6,ext_wrench_in_world=[0.]*6)
    def SendJointPosition(self,*args):
        self.commands.append(args)
        self.q=list(args[0])
    def info(self):
        return NS(serial_num='Rizon4s-062837',DoF=7,DoF_e=0,q_min=[-3.]*7,q_max=[3.]*7,K_q_nom=[100.]*7)
    def Enable(self): self.calls.append('enable')
    def SwitchMode(self,mode): self.calls.append('mode'); self.active_mode=mode
    def SetJointImpedance(self,*args): self.calls.append('impedance')
    def Stop(self): self.calls.append('stop')


class Camera:
    metadata={'serial':123,'simulation':True}
    def __init__(self,fail=False): self.closed=False; self.fail=fail; self.count=0
    def open(self):
        if self.fail: raise RuntimeError('camera unavailable')
    def read(self):
        self.count+=1
        return {v:np.zeros((720,1280,3),dtype=np.uint8) for v in ('left','right')}, {'sdk_image_timestamp_ns':self.count}
    def close(self): self.closed=True


class Gripper:
    def __init__(self,robot=None):
        self.width=0.;self.moving=False;self.commands=[];self.stopped=False;self.enabled=None
        if robot is not None: robot.gripper=self
    def Enable(self,name): self.enabled=name
    def params(self):
        return NS(min_width=0.,max_width=.1,min_vel=.001,max_vel=.1,min_force=5.,max_force=100.)
    def states(self): return NS(width=self.width,force=0.,is_moving=self.moving)
    def Move(self,*args): self.commands.append(args);self.width=args[0]
    def Stop(self): self.stopped=True


RDK = NS(Gripper=Gripper,Mode=NS(IDLE='IDLE',NRT_JOINT_IMPEDANCE='IMPEDANCE'),Tool=lambda r:NS(name=lambda:'Flexiv-GN01',params=lambda:NS(mass=.5,CoM=[0]*3,inertia=[0]*6,tcp_location=[0,0,.1,1,0,0,0])))


def test_single_command_has_exact_target_radians_and_explicit_limits():
    robot=Robot(); clock=Clock(); target=np.array([.2,-1,.3,1.5,-.5,.2,.1]); trace=[]
    m.move_and_settle(robot,target,m.Limits(),trace,clock=clock.now,sleep=clock.sleep)
    assert len(robot.commands)==1
    q,dq,v,a=robot.commands[0]
    assert q==target.tolist()
    assert dq==[0.]*7
    assert v==pytest.approx([np.radians(2)]*7)
    assert a==pytest.approx([np.radians(2)]*7)
    assert clock.t >= 1


def test_brief_motion_restarts_settle_window():
    robot=Robot(); clock=Clock(); original=robot.states
    def states():
        s=original()
        if .4<clock.t<.6: s.dq=[.01]*7
        return s
    robot.states=states
    m.move_and_settle(robot,np.zeros(7),m.Limits(),[],clock=clock.now,sleep=clock.sleep)
    assert clock.t>=1.6


def test_frozen_state_cannot_settle():
    robot=Robot(); robot.frozen=True; clock=Clock()
    with pytest.raises(RuntimeError,match='stopped updating'):
        m.move_and_settle(robot,np.zeros(7),m.Limits(),[],clock=clock.now,sleep=clock.sleep)


def test_timeout_if_target_never_reached():
    robot=Robot(); clock=Clock()
    robot.SendJointPosition=lambda *args:None
    with pytest.raises(TimeoutError):
        m.move_and_settle(robot,np.ones(7),replace(m.Limits(),move_timeout_seconds=.1),[],clock=clock.now,sleep=clock.sleep)


@pytest.mark.parametrize('problem',['speed','force','nan'])
def test_bad_motion_rejected(problem):
    s=m.snapshot(Robot())
    if problem=='speed': s['dq_rad_s'][0]=.1
    if problem=='force': s['external_wrench'][0]=21
    if problem=='nan':
        with pytest.raises(ValueError): m.vector([float('nan')]*7,7,'q')
        return
    with pytest.raises(RuntimeError): m.check_motion(s,m.Limits())


def test_no_target_clipping():
    with pytest.raises(ValueError,match='not clipped'):
        m.validate_targets(Robot(),[{'id':'pose_01','right_q_rad':[3.]*7}])


def test_capture_rejects_drift_during_grab():
    robot=Robot(); camera=Camera(); original=camera.read
    def read():
        robot.q[0]=.1
        return original()
    camera.read=read
    with pytest.raises(RuntimeError,match='moved'):
        m.capture_settled(robot,camera,np.zeros(7),m.Limits())


def pack_file(tmp_path):
    # Generate tiny metadata with actual HD reference images for full output test.
    from PIL import Image
    import hashlib
    poses=[dict(id='pose_01',episode_index=29,frame_index=177,right_q_rad=[.1]*7,right_gripper_width_m=.01648,right_gripper_force_n=49.88,views={})]
    for view in ('static_left','static_right'):
        p=tmp_path/f'{view}.png';Image.new('RGB',(1280,720),(100,0,0)).save(p)
        poses[0]['views'][view]=dict(image=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    payload=dict(active_arm='right',robot_serial='Rizon4s-062837',joint_units='radians',joint_order=[f'J{i}' for i in range(1,8)],poses=poses)
    path=tmp_path/'pack.json';path.write_text(json.dumps(payload))
    return path,poses


def test_full_mock_run_saves_images_states_and_stops(tmp_path):
    path,poses=pack_file(tmp_path); output=tmp_path/'run';output.mkdir()
    robot=Robot();camera=Camera()
    m.execute(robot,RDK,camera,poses,path,output,replace(m.Limits(),settle_seconds=.02))
    report=json.loads((output/'run.json').read_text())
    assert report['status']=='completed'
    assert len(robot.commands)==1 and robot.calls[-1]=='stop' and camera.closed
    assert len(list((output/'pose_01').glob('*.png')))==6
    assert report['captures'][0]['target_q_rad']==[.1]*7
    assert report['captures'][0]['max_bracketing_joint_error_deg']==0
    assert robot.gripper.commands==[(.01648,.01,25.)] and robot.gripper.stopped
    assert report['captures'][0]['gripper_after']['width_m']==.01648
    assert report['captures'][0]['target_gripper_width_m']==.01648


def test_missing_camera_fails_before_enable(tmp_path):
    path,poses=pack_file(tmp_path);output=tmp_path/'run';output.mkdir()
    robot=Robot();camera=Camera(fail=True)
    with pytest.raises(RuntimeError,match='camera unavailable'):
        m.execute(robot,RDK,camera,poses,path,output,m.Limits())
    assert not robot.calls and not robot.commands and camera.closed


def test_exception_after_enable_stops_robot(tmp_path,monkeypatch):
    path,poses=pack_file(tmp_path);output=tmp_path/'run';output.mkdir()
    robot=Robot();camera=Camera()
    def fail(*args,**kwargs): raise KeyboardInterrupt()
    monkeypatch.setattr(m,'move_and_settle',fail)
    with pytest.raises(KeyboardInterrupt):
        m.execute(robot,RDK,camera,poses,path,output,m.Limits())
    assert robot.calls[-1]=='stop' and camera.closed and robot.gripper.stopped
    assert json.loads((output/'run.json').read_text())['status']=='failed'


def test_preview_does_not_connect(tmp_path,monkeypatch):
    path,_=pack_file(tmp_path)
    def fail(*args,**kwargs): raise AssertionError('hardware call')
    monkeypatch.setattr(m,'execute',fail)
    assert m.main(['--reference-pack',str(path)])==0


def test_control_mode_change_aborts_motion():
    robot=Robot(); clock=Clock(); original=robot.states
    def states():
        if clock.t > .1: robot.active_mode='OTHER'
        return original()
    robot.states=states
    with pytest.raises(RuntimeError,match='mode changed'):
        m.move_and_settle(robot,np.zeros(7),m.Limits(),[],clock=clock.now,sleep=clock.sleep)


def test_reference_checksum_failure_rejected(tmp_path):
    path,_=pack_file(tmp_path)
    (tmp_path/'static_left.png').write_bytes(b'wrong image')
    with pytest.raises(ValueError,match='checksum'):
        m.load_poses(path,['pose_01'])


def test_idle_velocity_noise_with_stable_positions_passes():
    robot=Robot(); clock=Clock(); robot.dq=[np.radians(.3)]*7; trace=[]
    m.wait_for_idle_stability(robot,'IDLE',m.Limits(),trace,clock=clock.now,sleep=clock.sleep)
    assert clock.t >= 1 and not robot.calls and not robot.commands


def test_slow_actual_drift_fails_despite_low_dq():
    robot=Robot(); clock=Clock(); original=robot.states
    def states():
        s=original();s.q=[np.radians(.1*clock.t)]*7;s.dq=[np.radians(.1)]*7
        return s
    robot.states=states
    with pytest.raises(TimeoutError,match='joint range'):
        m.wait_for_idle_stability(robot,'IDLE',m.Limits(),[],clock=clock.now,sleep=clock.sleep)
    assert not robot.commands and not robot.calls


def test_frozen_startup_telemetry_cannot_pass():
    robot=Robot();robot.frozen=True;clock=Clock()
    with pytest.raises(RuntimeError,match='stopped updating'):
        m.wait_for_idle_stability(robot,'IDLE',m.Limits(),[],clock=clock.now,sleep=clock.sleep)


def test_startup_rejects_other_controller():
    robot=Robot();robot.active_mode='OTHER';clock=Clock()
    with pytest.raises(RuntimeError,match='left IDLE'):
        m.wait_for_idle_stability(robot,'IDLE',m.Limits(),[],clock=clock.now,sleep=clock.sleep)
    assert not robot.calls


def test_final_settle_uses_position_range_too():
    quiet=m.QuietWindow(m.Limits())
    s=m.snapshot(Robot())
    for i in range(200):
        s['q_rad']=[np.radians(.05*i/100)]*7
        assert not quiet.update(s,np.zeros(7),i/100)


def test_gripper_commands_measured_width_and_waits():
    robot=Robot();gripper=Gripper();clock=Clock();trace=[]
    s=m.move_gripper_and_settle(robot,gripper,.01648,np.zeros(7),m.Limits(),trace,clock=clock.now,sleep=clock.sleep)
    assert gripper.commands==[(.01648,.01,25.)]
    assert s['width_m']==.01648 and clock.t >= 1
    assert trace[-1]['gripper']['width_m']==.01648


@pytest.mark.parametrize('problem',['blocked','moving','nan'])
def test_gripper_cannot_pass_with_bad_feedback(problem):
    robot=Robot();gripper=Gripper();clock=Clock()
    if problem=='blocked': gripper.Move=lambda *args:None
    if problem=='moving': gripper.moving=True
    if problem=='nan': gripper.states=lambda:NS(width=float('nan'),force=0.,is_moving=False)
    with pytest.raises((TimeoutError,ValueError)):
        m.move_gripper_and_settle(robot,gripper,.01648,np.zeros(7),replace(m.Limits(),gripper_timeout_seconds=.1),[],clock=clock.now,sleep=clock.sleep)


def test_gripper_width_outside_device_limits_not_clipped():
    with pytest.raises(ValueError,match='not clipped'):
        m.validate_gripper(Gripper(),[{'id':'pose_01','right_gripper_width_m':.15}],m.Limits())


def test_gripper_motion_during_exposure_rejected():
    robot=Robot();camera=Camera();gripper=Gripper();gripper.width=.01648;original=camera.read
    def read():
        gripper.width=.02
        return original()
    camera.read=read
    with pytest.raises(RuntimeError,match='Gripper moved'):
        m.capture_settled(robot,camera,np.zeros(7),m.Limits(),gripper=gripper,gripper_width=.01648)


def test_gripper_failure_stops_both_and_saves_no_capture(tmp_path,monkeypatch):
    path,poses=pack_file(tmp_path);output=tmp_path/'run';output.mkdir()
    robot=Robot();camera=Camera()
    def fail(*args,**kwargs): raise TimeoutError('gripper blocked')
    monkeypatch.setattr(m,'move_gripper_and_settle',fail)
    with pytest.raises(TimeoutError,match='gripper blocked'):
        m.execute(robot,RDK,camera,poses,path,output,replace(m.Limits(),settle_seconds=.02))
    assert robot.calls[-1]=='stop' and robot.gripper.stopped and camera.closed
    assert json.loads((output/'run.json').read_text())['captures']==[]
    assert not list(output.rglob('static_left.png'))
